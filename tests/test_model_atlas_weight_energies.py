from __future__ import annotations

import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

import model_atlas
from model_atlas import (
    EmbeddingAtlas,
    _compute_weight_energies,
    build_or_load_embedding_atlas,
    query_embedding_atlas,
)


class _TransferTracker:
    """Tracks simulated H2D and D2H transfers and forbids weight .cpu() / .float() copies."""

    def __init__(self) -> None:
        self.h2d_shapes: list[tuple[tuple[int, ...], torch.dtype, int]] = []
        self.d2h_shapes: list[tuple[tuple[int, ...], torch.dtype, int]] = []
        self.weight_cpu_calls: int = 0
        self.weight_float_casts: int = 0


class _FakeCudaTensor:
    """Lightweight CUDA tensor proxy for verifying GPU-resident math on CPU-only machines."""

    def __init__(
        self,
        data: torch.Tensor,
        tracker: _TransferTracker,
        *,
        is_weight: bool = False,
        device_str: str = "cuda:0",
    ) -> None:
        self._data = data
        self._tracker = tracker
        self._is_weight = is_weight
        self.device = torch.device(device_str)

    @property
    def dtype(self) -> torch.dtype:
        return self._data.dtype

    @property
    def shape(self) -> torch.Size:
        return self._data.shape

    def detach(self) -> _FakeCudaTensor:
        return self

    @property
    def T(self) -> _FakeCudaTensor:
        return _FakeCudaTensor(
            self._data.T,
            self._tracker,
            is_weight=self._is_weight,
            device_str=str(self.device),
        )

    def float(self) -> _FakeCudaTensor:
        if self._is_weight and self._data.dtype != torch.float32:
            self._tracker.weight_float_casts += 1
            raise AssertionError("Must not allocate float32 copies of fp16/bf16 weights on CUDA")
        return _FakeCudaTensor(
            self._data.float(),
            self._tracker,
            is_weight=self._is_weight,
            device_str=str(self.device),
        )

    def cpu(self) -> torch.Tensor:
        if self._is_weight:
            self._tracker.weight_cpu_calls += 1
            raise AssertionError("Must not call .cpu() on CUDA cross-attention weight matrices")
        nbytes = self._data.numel() * self._data.element_size()
        self._tracker.d2h_shapes.append((tuple(self._data.shape), self._data.dtype, nbytes))
        return self._data.clone()

    def __matmul__(self, other: _FakeCudaTensor) -> _FakeCudaTensor:
        assert isinstance(other, _FakeCudaTensor), f"Expected _FakeCudaTensor, got {type(other)}"
        assert self.device == other.device, f"Device mismatch: {self.device} vs {other.device}"
        assert self.dtype == other.dtype, f"Dtype mismatch: {self.dtype} vs {other.dtype}"
        # Compute in native dtype on CPU when supported, or via fp32 -> target dtype for fp16
        if self.dtype == torch.float16:
            out = (self._data.float() @ other._data.float()).to(dtype=torch.float16)
        else:
            out = self._data @ other._data
        return _FakeCudaTensor(out, self._tracker, is_weight=False, device_str=str(self.device))

    def norm(self, dim: int = -1) -> _FakeCudaTensor:
        return _FakeCudaTensor(
            self._data.norm(dim=dim),
            self._tracker,
            is_weight=False,
            device_str=str(self.device),
        )

    def __add__(self, other: _FakeCudaTensor) -> _FakeCudaTensor:
        assert isinstance(other, _FakeCudaTensor)
        assert self.device == other.device
        return _FakeCudaTensor(
            self._data + other._data,
            self._tracker,
            is_weight=False,
            device_str=str(self.device),
        )


def _baseline_compute_weight_energies(layers: list[Any], raw_mat: torch.Tensor) -> np.ndarray:
    """Exact pre-fix reference implementation (CPU float32)."""
    n, d = raw_mat.shape
    if len(layers) > 8:
        stride = max(1, len(layers) // 8)
        chosen = layers[::stride][:8]
    else:
        chosen = layers
    mean_vec = raw_mat.mean(dim=0, keepdim=True)
    delta = (raw_mat - mean_vec).float().cpu()
    acc = torch.zeros(n, dtype=torch.float32)
    used = 0
    for layer in chosen:
        if layer.in_features != d:
            continue
        wk = layer.to_k.weight.detach().float().cpu()
        wv = layer.to_v.weight.detach().float().cpu()
        acc += (delta @ wk.T).norm(dim=-1) + (delta @ wv.T).norm(dim=-1)
        used += 1
    raw_e = (acc / float(used)).numpy().astype(np.float32)
    lo = float(np.percentile(raw_e, 5))
    hi = float(np.percentile(raw_e, 98))
    return np.clip((raw_e - lo) / max(hi - lo, 1e-6), 0.0, 1.0).astype(np.float32)


def _make_cpu_layers(
    num_layers: int = 10,
    in_features: int = 64,
    out_features: int = 96,
    dtype: torch.dtype = torch.float32,
    seed: int = 123,
) -> list[Any]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    layers: list[Any] = []
    for i in range(num_layers):
        wk = torch.randn((out_features, in_features), generator=g, dtype=torch.float32).to(dtype=dtype)
        wv = torch.randn((out_features, in_features), generator=g, dtype=torch.float32).to(dtype=dtype)
        layers.append(
            types.SimpleNamespace(
                index=i,
                name=f"block.{i}.cross_attn",
                in_features=in_features,
                out_features=out_features,
                to_k=types.SimpleNamespace(weight=wk),
                to_v=types.SimpleNamespace(weight=wv),
            )
        )
    return layers


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_compute_weight_energies_cpu_numerical_parity(
    monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype
) -> None:
    torch.manual_seed(7)
    n, d = 64, 48
    raw_mat = torch.randn((n, d), dtype=torch.float32)
    layers = _make_cpu_layers(num_layers=12, in_features=d, out_features=64, dtype=dtype, seed=42)
    monkeypatch.setattr(model_atlas, "discover_cross_attn_layers", lambda pipe, text_dim=None: layers)

    expected = _baseline_compute_weight_energies(layers, raw_mat)
    actual, bounds = _compute_weight_energies(object(), raw_mat, return_bounds=True)

    assert actual.dtype == np.float32
    assert actual.shape == (n,)
    assert float(actual.min()) >= 0.0
    assert float(actual.max()) <= 1.0
    assert bounds is not None and bounds[1] > bounds[0]
    np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(
    ("dtype", "atol"),
    [
        (torch.float32, 1e-5),
        (torch.float16, 1e-2),
        (torch.bfloat16, 2e-2),
    ],
)
def test_compute_weight_energies_cuda_device_resident_zero_weight_copies(
    monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype, atol: float
) -> None:
    torch.manual_seed(19)
    n, d, out_dim = 48, 64, 96
    raw_mat = torch.randn((n, d), dtype=torch.float32)
    cpu_layers = _make_cpu_layers(num_layers=10, in_features=d, out_features=out_dim, dtype=dtype, seed=99)
    expected = _baseline_compute_weight_energies(cpu_layers, raw_mat)

    tracker = _TransferTracker()
    cuda_layers = [
        types.SimpleNamespace(
            index=lyr.index,
            name=lyr.name,
            in_features=lyr.in_features,
            out_features=lyr.out_features,
            to_k=types.SimpleNamespace(weight=_FakeCudaTensor(lyr.to_k.weight, tracker, is_weight=True)),
            to_v=types.SimpleNamespace(weight=_FakeCudaTensor(lyr.to_v.weight, tracker, is_weight=True)),
        )
        for lyr in cpu_layers
    ]
    monkeypatch.setattr(model_atlas, "discover_cross_attn_layers", lambda pipe, text_dim=None: cuda_layers)

    orig_to = torch.Tensor.to

    def _intercept_to(self: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        dev = kwargs.get("device")
        dt = kwargs.get("dtype")
        if dev is None and args and isinstance(args[0], (torch.device, str)):
            dev = args[0]
        if dev is not None and torch.device(dev).type == "cuda":
            target_dt = dt if dt is not None else self.dtype
            casted = orig_to(self, dtype=target_dt)
            nbytes = casted.numel() * casted.element_size()
            tracker.h2d_shapes.append((tuple(casted.shape), target_dt, nbytes))
            return _FakeCudaTensor(casted, tracker, is_weight=False, device_str=str(dev))
        return orig_to(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", _intercept_to)

    actual, bounds = _compute_weight_energies(object(), raw_mat, return_bounds=True)

    # Zero GPU->CPU weight copies and zero fp32 weight casts on CUDA
    assert tracker.weight_cpu_calls == 0
    assert tracker.weight_float_casts == 0
    # Only the compact [N, D] delta tensor is moved H2D (cached once across all 8 sampled layers)
    assert len(tracker.h2d_shapes) == 1
    assert tracker.h2d_shapes[0][0] == (n, d)
    assert tracker.h2d_shapes[0][1] == dtype
    # Only 1D [N] norm vectors are copied D2H (one per sampled layer = 8)
    assert len(tracker.d2h_shapes) == 8
    assert all(shape == (n,) and dt == torch.float32 for shape, dt, _ in tracker.d2h_shapes)
    # Numerical parity within dtype tolerance
    assert bounds is not None and bounds[1] > bounds[0]
    assert actual.dtype == np.float32
    assert float(actual.min()) >= 0.0 and float(actual.max()) <= 1.0
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=1e-2)


def test_single_row_without_reference_mean_skips_weight_reads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _fail_discover(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("discover_cross_attn_layers should not be called for N=1 without mean_vec")

    monkeypatch.setattr(model_atlas, "discover_cross_attn_layers", _fail_discover)

    raw_single = torch.randn((1, 64), dtype=torch.float32)
    res = _compute_weight_energies(object(), raw_single)
    assert res.shape == (1,)
    assert res.dtype == np.float32
    assert float(res[0]) == pytest.approx(0.5)

    res2, bounds = _compute_weight_energies(object(), raw_single, return_bounds=True)
    assert float(res2[0]) == pytest.approx(0.5)
    assert bounds is None


def test_unseen_query_produces_nonzero_atlas_scaled_energy(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    torch.manual_seed(31)
    d = 32
    words = [f"concept_{i:02d}" for i in range(40)]
    # Create distinct raw embeddings with varied norms so weight energies span [0, 1]
    scales = torch.linspace(0.4, 2.5, len(words)).unsqueeze(1)
    raw_bank = torch.randn((len(words), d), dtype=torch.float32) * scales + 1.5
    layers = _make_cpu_layers(num_layers=6, in_features=d, out_features=48, dtype=torch.float32, seed=55)

    monkeypatch.setattr(model_atlas, "ATLAS_CACHE_DIR", tmp_path)
    monkeypatch.setattr(model_atlas, "build_extended_concept_list", lambda: list(words))
    monkeypatch.setattr(
        model_atlas, "_encode_concept_bank_raw", lambda pipe, w, device="cuda", status_cb=None: (list(w), raw_bank)
    )
    monkeypatch.setattr(model_atlas, "discover_cross_attn_layers", lambda pipe, text_dim=None: layers)

    atlas = build_or_load_embedding_atlas(types.SimpleNamespace(encode_prompt=lambda *a, **kw: None), model_key="test-model", device="cpu")
    assert atlas.energy_bounds is not None
    lo, hi = atlas.energy_bounds
    assert hi > lo > 0.0

    # Query an unseen word with the exact raw vector of an existing high-energy concept:
    # its live-scored weight energy must match that concept's precomputed atlas weight energy!
    ref_idx = int(np.argmax(atlas.weight_energy))
    ref_vec = raw_bank[ref_idx].clone()
    monkeypatch.setattr(model_atlas, "_encode_single_word_raw", lambda pipe, word, device="cuda": ref_vec)

    result = query_embedding_atlas(object(), atlas, "unseen_nebula_crystal", mode="combined", device="cpu")
    q_idx = result["query_idx"]
    assert q_idx == len(words)
    live_energy = float(atlas.weight_energy[q_idx])
    assert live_energy > 0.0
    assert live_energy == pytest.approx(float(atlas.weight_energy[ref_idx]), abs=1e-5)


def test_atlas_cache_persists_bounds_and_loads_legacy_cache(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    torch.manual_seed(77)
    d = 32
    words = [f"word_{i:02d}" for i in range(24)]
    raw_bank = torch.randn((len(words), d), dtype=torch.float32)
    layers = _make_cpu_layers(num_layers=4, in_features=d, out_features=48, dtype=torch.float32, seed=12)

    monkeypatch.setattr(model_atlas, "ATLAS_CACHE_DIR", tmp_path)
    monkeypatch.setattr(model_atlas, "build_extended_concept_list", lambda: list(words))
    monkeypatch.setattr(
        model_atlas, "_encode_concept_bank_raw", lambda pipe, w, device="cuda", status_cb=None: (list(w), raw_bank)
    )
    monkeypatch.setattr(model_atlas, "discover_cross_attn_layers", lambda pipe, text_dim=None: layers)

    # 1) Build fresh atlas and verify cache file persists energy_bounds
    atlas_fresh = build_or_load_embedding_atlas(types.SimpleNamespace(encode_prompt=lambda *a, **kw: None), model_key="cache-test", device="cpu")
    assert atlas_fresh.energy_bounds is not None
    cache_files = list(tmp_path.glob("atlas_*.pt"))
    assert len(cache_files) == 1
    saved_blob = torch.load(str(cache_files[0]), map_location="cpu", weights_only=False)
    assert "energy_bounds" in saved_blob
    assert tuple(saved_blob["energy_bounds"]) == pytest.approx(atlas_fresh.energy_bounds)

    # 2) Reload from new cache without calling _encode_concept_bank_raw
    monkeypatch.setattr(
        model_atlas,
        "_encode_concept_bank_raw",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("Should load from disk cache")),
    )
    atlas_loaded = build_or_load_embedding_atlas(types.SimpleNamespace(encode_prompt=lambda *a, **kw: None), model_key="cache-test", device="cpu")
    assert atlas_loaded.energy_bounds == pytest.approx(atlas_fresh.energy_bounds)
    np.testing.assert_allclose(atlas_loaded.weight_energy, atlas_fresh.weight_energy, atol=1e-6)

    # 3) Write a legacy cache file omitting "energy_bounds" and verify backward-compatible load + live query
    legacy_blob = {k: v for k, v in saved_blob.items() if k != "energy_bounds"}
    torch.save(legacy_blob, str(cache_files[0]))

    atlas_legacy = build_or_load_embedding_atlas(types.SimpleNamespace(encode_prompt=lambda *a, **kw: None), model_key="cache-test", device="cpu")
    assert atlas_legacy.energy_bounds is None
    assert len(atlas_legacy.words) == len(words)

    unseen_vec = torch.randn((d,), dtype=torch.float32) * 2.0
    monkeypatch.setattr(model_atlas, "_encode_single_word_raw", lambda pipe, word, device="cuda": unseen_vec)
    res = query_embedding_atlas(object(), atlas_legacy, "legacy_unseen_word", mode="combined", device="cpu")
    legacy_live_energy = float(atlas_legacy.weight_energy[res["query_idx"]])
    assert 0.0 < legacy_live_energy < 1.0


def test_query_embedding_atlas_cuda_unseen_query_moves_only_single_delta(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    torch.manual_seed(202)
    d, out_dim = 48, 64
    words = [f"item_{i:02d}" for i in range(32)]
    scales = torch.linspace(0.5, 2.0, len(words)).unsqueeze(1)
    raw_bank = torch.randn((len(words), d), dtype=torch.float32) * scales
    cpu_layers = _make_cpu_layers(num_layers=8, in_features=d, out_features=out_dim, dtype=torch.bfloat16, seed=88)

    tracker = _TransferTracker()
    cuda_layers = [
        types.SimpleNamespace(
            index=lyr.index,
            name=lyr.name,
            in_features=lyr.in_features,
            out_features=lyr.out_features,
            to_k=types.SimpleNamespace(weight=_FakeCudaTensor(lyr.to_k.weight, tracker, is_weight=True)),
            to_v=types.SimpleNamespace(weight=_FakeCudaTensor(lyr.to_v.weight, tracker, is_weight=True)),
        )
        for lyr in cpu_layers
    ]

    monkeypatch.setattr(model_atlas, "ATLAS_CACHE_DIR", tmp_path)
    monkeypatch.setattr(model_atlas, "build_extended_concept_list", lambda: list(words))
    monkeypatch.setattr(
        model_atlas, "_encode_concept_bank_raw", lambda pipe, w, device="cuda", status_cb=None: (list(w), raw_bank)
    )
    monkeypatch.setattr(model_atlas, "discover_cross_attn_layers", lambda pipe, text_dim=None: cuda_layers)

    orig_to = torch.Tensor.to

    def _intercept_to(self: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        dev = kwargs.get("device")
        dt = kwargs.get("dtype")
        if dev is None and args and isinstance(args[0], (torch.device, str)):
            dev = args[0]
        if dev is not None and torch.device(dev).type == "cuda":
            target_dt = dt if dt is not None else self.dtype
            casted = orig_to(self, dtype=target_dt)
            nbytes = casted.numel() * casted.element_size()
            tracker.h2d_shapes.append((tuple(casted.shape), target_dt, nbytes))
            return _FakeCudaTensor(casted, tracker, is_weight=False, device_str=str(dev))
        return orig_to(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", _intercept_to)

    atlas = build_or_load_embedding_atlas(types.SimpleNamespace(encode_prompt=lambda *a, **kw: None), model_key="cuda-live-test", device="cuda")
    # Reset tracker before unseen query
    tracker.h2d_shapes.clear()
    tracker.d2h_shapes.clear()

    unseen_vec = raw_bank[len(words) // 2].clone()
    monkeypatch.setattr(model_atlas, "_encode_single_word_raw", lambda pipe, word, device="cuda": unseen_vec)

    res = query_embedding_atlas(object(), atlas, "unseen_cuda_word", mode="combined", device="cuda")
    q_idx = res["query_idx"]
    live_energy = float(atlas.weight_energy[q_idx])

    assert tracker.weight_cpu_calls == 0
    assert tracker.weight_float_casts == 0
    assert tracker.h2d_shapes == [((1, d), torch.bfloat16, d * 2)]
    assert len(tracker.d2h_shapes) == 8
    assert all(shape == (1,) and dt == torch.float32 for shape, dt, _ in tracker.d2h_shapes)
    assert 0.0 < live_energy <= 1.0
    assert live_energy == pytest.approx(float(atlas.weight_energy[len(words) // 2]), abs=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Real CUDA device not available")
def test_compute_weight_energies_real_cuda_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(101)
    n, d, out_dim = 64, 128, 128
    raw_mat = torch.randn((n, d), dtype=torch.float32)
    cpu_layers = _make_cpu_layers(num_layers=8, in_features=d, out_features=out_dim, dtype=torch.bfloat16, seed=3)
    expected = _baseline_compute_weight_energies(cpu_layers, raw_mat)

    gpu_layers = [
        types.SimpleNamespace(
            index=lyr.index,
            name=lyr.name,
            in_features=lyr.in_features,
            out_features=lyr.out_features,
            to_k=types.SimpleNamespace(weight=lyr.to_k.weight.to("cuda")),
            to_v=types.SimpleNamespace(weight=lyr.to_v.weight.to("cuda")),
        )
        for lyr in cpu_layers
    ]
    monkeypatch.setattr(model_atlas, "discover_cross_attn_layers", lambda pipe, text_dim=None: gpu_layers)
    actual, bounds = _compute_weight_energies(object(), raw_mat, return_bounds=True)
    assert bounds is not None and bounds[1] > bounds[0]
    np.testing.assert_allclose(actual, expected, atol=2e-2, rtol=2e-2)
