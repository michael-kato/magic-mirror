from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import reverse_lens
from reverse_lens import (
    AxisDecoding,
    HeadDictionaryEntry,
    ModelDictionaryResult,
    compute_3d_galaxy_layout,
    decode_model_dictionary,
)
from xray import discover_cross_attn_layers


class _SyntheticCrossAttn(nn.Module):
    def __init__(self, num_heads: int, head_dim: int, in_features: int, seed: int = 0) -> None:
        super().__init__()
        self.heads = num_heads
        out_features = num_heads * head_dim
        self.to_k = nn.Linear(in_features, out_features, bias=False)
        self.to_v = nn.Linear(in_features, out_features, bias=False)
        g = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            self.to_k.weight.copy_(torch.randn(out_features, in_features, generator=g))
            self.to_v.weight.copy_(torch.randn(out_features, in_features, generator=g))


class _SyntheticBlock(nn.Module):
    def __init__(self, num_heads: int, head_dim: int, in_features: int, seed: int = 0) -> None:
        super().__init__()
        self.attn2 = _SyntheticCrossAttn(num_heads, head_dim, in_features, seed=seed)


class _SyntheticDenoiser(nn.Module):
    def __init__(self, num_layers: int, num_heads: int, head_dim: int, in_features: int, seed: int = 0) -> None:
        super().__init__()
        self.transformer_blocks = nn.ModuleList(
            [_SyntheticBlock(num_heads, head_dim, in_features, seed=seed + i * 17) for i in range(num_layers)]
        )


class _SyntheticPipe:
    def __init__(
        self,
        num_layers: int,
        num_heads: int,
        head_dim: int,
        in_features: int,
        seed: int = 42,
    ) -> None:
        self.transformer = _SyntheticDenoiser(num_layers, num_heads, head_dim, in_features, seed=seed)
        self._in_features = in_features
        self._seed = seed

    def encode_concept_batch(self, words: list[str]) -> tuple[torch.Tensor, None]:
        g = torch.Generator().manual_seed(self._seed + 999)
        mat = torch.randn(len(words), self._in_features, generator=g, dtype=torch.float32)
        return mat, None


@torch.inference_mode()
def _reference_decode_model_dictionary_svd(
    pipe: Any,
    model_key: str,
    mode: str = "concept_atlas",
    top_axes: int = 3,
    top_words: int = 6,
    device: str = "cpu",
) -> ModelDictionaryResult:
    """Reference implementation matching the original sequential CPU torch.linalg.svd loop."""
    layers = discover_cross_attn_layers(pipe)
    target_dim = layers[0].in_features
    actual_mode, words, vocab_mat = reverse_lens._LENS_CACHE.get_matrix(
        pipe, model_key=model_key, mode=mode, target_dim=target_dim, device=device
    )
    vocab_mat_t = vocab_mat.T.contiguous()

    entries: list[HeadDictionaryEntry] = []
    entry_map: dict[tuple[int, int], HeadDictionaryEntry] = {}

    for layer in layers:
        if layer.in_features != target_dim:
            continue
        Wk = layer.to_k.weight.detach().float().cpu()
        Wv = layer.to_v.weight.detach().float().cpu()

        for hi in range(layer.num_heads):
            r0 = hi * layer.head_dim
            r1 = (hi + 1) * layer.head_dim
            M = torch.cat([Wk[r0:r1, :], Wv[r0:r1, :]], dim=0)
            _, S, Vh = torch.linalg.svd(M, full_matrices=False)
            total_energy = float((S**2).sum().item()) + 1e-8
            k = min(top_axes, Vh.shape[0])

            axes: list[AxisDecoding] = []
            for ai in range(k):
                v = Vh[ai]
                v_unit = v / v.norm().clamp(min=1e-6)
                sims = torch.matmul(v_unit, vocab_mat_t)

                pos_vals, pos_idx = torch.topk(sims, k=min(top_words, sims.shape[0]), largest=True)
                neg_vals, neg_idx = torch.topk(sims, k=min(top_words, sims.shape[0]), largest=False)

                pos_list = [(words[int(i)], float(val)) for i, val in zip(pos_idx, pos_vals)]
                neg_list = [(words[int(i)], float(-val)) for i, val in zip(neg_idx, neg_vals)]

                axes.append(
                    AxisDecoding(
                        axis_idx=ai,
                        singular_value=float(S[ai].item()),
                        energy_fraction=float((S[ai].item() ** 2) / total_energy),
                        pos_words=pos_list,
                        neg_words=neg_list,
                        vector=v_unit.numpy().astype(np.float32),
                    )
                )

            entry = HeadDictionaryEntry(
                layer_idx=layer.index,
                layer_name=layer.name,
                head_idx=hi,
                total_energy=math.sqrt(total_energy),
                axes=axes,
            )
            entries.append(entry)
            entry_map[(layer.index, hi)] = entry

    return ModelDictionaryResult(
        mode=actual_mode,
        vocab_size=len(words),
        text_dim=target_dim,
        layer_names=[l.name for l in layers if l.in_features == target_dim],
        layer_heads=[l.num_heads for l in layers if l.in_features == target_dim],
        entries=entries,
        entry_map=entry_map,
    )


def _assert_dictionary_equivalent(
    actual: ModelDictionaryResult,
    expected: ModelDictionaryResult,
    atol: float = 1e-4,
) -> None:
    assert actual.mode == expected.mode
    assert actual.vocab_size == expected.vocab_size
    assert actual.text_dim == expected.text_dim
    assert actual.layer_names == expected.layer_names
    assert actual.layer_heads == expected.layer_heads
    assert len(actual.entries) == len(expected.entries)

    for act_e, exp_e in zip(actual.entries, expected.entries):
        assert act_e.layer_idx == exp_e.layer_idx
        assert act_e.layer_name == exp_e.layer_name
        assert act_e.head_idx == exp_e.head_idx
        assert act_e.total_energy == pytest.approx(exp_e.total_energy, abs=atol, rel=atol)
        assert len(act_e.axes) == len(exp_e.axes)

        for act_ax, exp_ax in zip(act_e.axes, exp_e.axes):
            assert act_ax.axis_idx == exp_ax.axis_idx
            assert act_ax.singular_value == pytest.approx(exp_ax.singular_value, abs=atol, rel=atol)
            assert act_ax.energy_fraction == pytest.approx(exp_ax.energy_fraction, abs=atol, rel=atol)
            assert act_ax.vector.shape == exp_ax.vector.shape
            assert act_ax.vector.dtype == np.float32
            assert np.all(np.isfinite(act_ax.vector))

            # Only compare singular vector direction & top words for non-zero singular values
            if exp_ax.singular_value > 1e-3:
                v_act = act_ax.vector.astype(np.float64)
                v_exp = exp_ax.vector.astype(np.float64)
                cos_sim = float(np.dot(v_act, v_exp) / (np.linalg.norm(v_act) * np.linalg.norm(v_exp)))
                assert abs(cos_sim) >= 1.0 - atol, f"cos_sim={cos_sim} for layer={act_e.layer_idx}, head={act_e.head_idx}, axis={act_ax.axis_idx}"

                act_pos_words = [w for w, _ in act_ax.pos_words]
                act_neg_words = [w for w, _ in act_ax.neg_words]
                exp_pos_words = [w for w, _ in exp_ax.pos_words]
                exp_neg_words = [w for w, _ in exp_ax.neg_words]
                assert {frozenset(act_pos_words), frozenset(act_neg_words)} == {
                    frozenset(exp_pos_words),
                    frozenset(exp_neg_words),
                }


@pytest.fixture(autouse=True)
def _clear_lens_cache() -> None:
    reverse_lens._LENS_CACHE.clear()


@pytest.mark.parametrize(
    "case_name,num_layers,num_heads,head_dim,in_features,top_axes,top_words",
    [
        # m = 2*16 = 32 <= D = 64
        ("m_le_D", 2, 4, 16, 64, 3, 5),
        # m = 2*20 = 40 > D = 24
        ("m_gt_D", 2, 4, 20, 24, 3, 5),
        # top_axes > min(m, D) when m <= D (m = 4, D = 16, top_axes = 10)
        ("top_axes_gt_m", 1, 3, 2, 16, 10, 4),
        # top_axes > min(m, D) when m > D (m = 16, D = 6, top_axes = 10)
        ("top_axes_gt_D", 1, 3, 8, 6, 10, 4),
    ],
)
def test_equivalence_against_reference_svd(
    case_name: str,
    num_layers: int,
    num_heads: int,
    head_dim: int,
    in_features: int,
    top_axes: int,
    top_words: int,
) -> None:
    pipe = _SyntheticPipe(
        num_layers=num_layers,
        num_heads=num_heads,
        head_dim=head_dim,
        in_features=in_features,
        seed=100 + len(case_name),
    )
    model_key = f"test_{case_name}"
    expected = _reference_decode_model_dictionary_svd(
        pipe, model_key=model_key, top_axes=top_axes, top_words=top_words, device="cpu"
    )
    actual = decode_model_dictionary(
        pipe, model_key=model_key, top_axes=top_axes, top_words=top_words, device="cpu"
    )
    _assert_dictionary_equivalent(actual, expected, atol=1e-4)

    # Also verify downstream 3D galaxy layout consumes the result cleanly
    galaxy = compute_3d_galaxy_layout(pipe, actual, model_key=model_key, device="cpu", max_stars=32)
    assert len(galaxy.heads) == len(actual.entries)
    assert len(galaxy.stars) > 0


@pytest.mark.parametrize("head_dim,in_features", [(8, 32), (16, 12)])
def test_zero_weight_heads_no_nan(head_dim: int, in_features: int) -> None:
    pipe = _SyntheticPipe(num_layers=1, num_heads=4, head_dim=head_dim, in_features=in_features, seed=7)
    # Zero out heads 0 and 2 completely while keeping heads 1 and 3 random
    attn = pipe.transformer.transformer_blocks[0].attn2
    with torch.no_grad():
        for hi in (0, 2):
            r0, r1 = hi * head_dim, (hi + 1) * head_dim
            attn.to_k.weight[r0:r1].zero_()
            attn.to_v.weight[r0:r1].zero_()

    model_key = f"test_zero_{head_dim}_{in_features}"
    expected = _reference_decode_model_dictionary_svd(
        pipe, model_key=model_key, top_axes=3, top_words=5, device="cpu"
    )
    actual = decode_model_dictionary(
        pipe, model_key=model_key, top_axes=3, top_words=5, device="cpu"
    )
    _assert_dictionary_equivalent(actual, expected, atol=1e-4)

    for hi in (0, 2):
        entry = actual.entry_map[(0, hi)]
        assert entry.total_energy == pytest.approx(math.sqrt(1e-8), abs=1e-6)
        for ax in entry.axes:
            assert ax.singular_value == pytest.approx(0.0, abs=1e-6)
            assert ax.energy_fraction == pytest.approx(0.0, abs=1e-6)
            assert np.all(np.isfinite(ax.vector))
            assert all(math.isfinite(s) for _, s in ax.pos_words)
            assert all(math.isfinite(s) for _, s in ax.neg_words)


def test_regression_no_svd_called(monkeypatch: pytest.MonkeyPatch) -> None:
    pipe = _SyntheticPipe(num_layers=2, num_heads=4, head_dim=8, in_features=32, seed=123)

    def _forbid_svd(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("torch.linalg.svd must not be called during decode_model_dictionary")

    monkeypatch.setattr(torch.linalg, "svd", _forbid_svd)

    res = decode_model_dictionary(pipe, model_key="test_no_svd", top_axes=3, top_words=5, device="cpu")
    assert len(res.entries) == 8
    assert all(len(e.axes) == 3 for e in res.entries)


def test_per_layer_gpu_runtime_error_falls_back_to_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    pipe = _SyntheticPipe(num_layers=2, num_heads=4, head_dim=8, in_features=32, seed=55)
    expected = _reference_decode_model_dictionary_svd(
        pipe, model_key="test_fallback", top_axes=3, top_words=5, device="cpu"
    )

    real_decode_layer = reverse_lens._decode_layer_batched
    empty_cache_calls: list[int] = []
    gpu_attempts: list[int] = []

    fake_cuda = torch.device("cuda", 0)
    monkeypatch.setattr(reverse_lens, "_resolve_compute_device", lambda _d: fake_cuda)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: empty_cache_calls.append(1))

    # Avoid actually moving vocab_mat_t to a non-existent CUDA device in CPU-only environments
    orig_to = torch.Tensor.to

    def _patched_to(self: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        dev = kwargs.get("device", args[0] if args else None)
        if isinstance(dev, torch.device) and dev.type == "cuda":
            return self.float()
        return orig_to(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", _patched_to)

    def _flaky_decode_layer(
        layer: Any,
        target_dim: int,
        vocab_mat_t: torch.Tensor,
        top_axes: int,
        top_words: int,
        compute_device: torch.device,
    ) -> Any:
        if compute_device.type != "cpu":
            gpu_attempts.append(layer.index)
            if layer.index == 0:
                raise RuntimeError("Simulated CUDA OOM / solver error")
            return real_decode_layer(layer, target_dim, vocab_mat_t, top_axes, top_words, torch.device("cpu"))
        return real_decode_layer(layer, target_dim, vocab_mat_t, top_axes, top_words, compute_device)

    monkeypatch.setattr(reverse_lens, "_decode_layer_batched", _flaky_decode_layer)

    actual = decode_model_dictionary(pipe, model_key="test_fallback", top_axes=3, top_words=5, device="cuda")
    assert gpu_attempts == [0, 1]
    assert len(empty_cache_calls) == 1
    _assert_dictionary_equivalent(actual, expected, atol=1e-4)


def run_synthetic_benchmark(
    num_layers: int = 28,
    num_heads: int = 32,
    head_dim: int = 64,
    in_features: int = 2048,
    top_axes: int = 3,
    top_words: int = 5,
) -> dict[str, float]:
    """
    Repeatable before-and-after benchmark on a synthetic 28-layer, 32-head
    (896 heads, head_dim=64, in_features=2048) cross-attention model.
    """
    pipe = _SyntheticPipe(
        num_layers=num_layers,
        num_heads=num_heads,
        head_dim=head_dim,
        in_features=in_features,
        seed=2025,
    )
    model_key = f"bench_{num_layers}x{num_heads}x{head_dim}x{in_features}"

    # Warm up concept atlas cache so we benchmark strictly the SVD vs batched Gram decode path
    reverse_lens._LENS_CACHE.clear()
    layers = discover_cross_attn_layers(pipe)
    reverse_lens._LENS_CACHE.get_matrix(
        pipe, model_key=model_key, mode="concept_atlas", target_dim=layers[0].in_features, device="cpu"
    )

    t0 = time.perf_counter()
    ref_res = _reference_decode_model_dictionary_svd(
        pipe, model_key=model_key, top_axes=top_axes, top_words=top_words, device="cpu"
    )
    baseline_cpu_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    batched_cpu_res = decode_model_dictionary(
        pipe, model_key=model_key, top_axes=top_axes, top_words=top_words, device="cpu"
    )
    batched_cpu_s = time.perf_counter() - t0

    assert len(ref_res.entries) == num_layers * num_heads
    assert len(batched_cpu_res.entries) == num_layers * num_heads

    results: dict[str, float] = {
        "baseline_svd_cpu_s": baseline_cpu_s,
        "batched_gram_cpu_s": batched_cpu_s,
        "cpu_speedup": baseline_cpu_s / max(batched_cpu_s, 1e-9),
    }

    if torch.cuda.is_available():
        # Warm up CUDA context & kernels
        decode_model_dictionary(pipe, model_key=model_key, top_axes=top_axes, top_words=top_words, device="cuda")
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        decode_model_dictionary(pipe, model_key=model_key, top_axes=top_axes, top_words=top_words, device="cuda")
        torch.cuda.synchronize()
        batched_gpu_s = time.perf_counter() - t0
        results["batched_gram_gpu_s"] = batched_gpu_s
        results["gpu_speedup_vs_baseline_cpu"] = baseline_cpu_s / max(batched_gpu_s, 1e-9)

    return results


def test_benchmark_batched_gram_faster_than_svd() -> None:
    # Fast representative smoke benchmark for pytest (4 layers x 16 heads = 64 heads, d_h=64, D=1024)
    metrics = run_synthetic_benchmark(num_layers=4, num_heads=16, head_dim=64, in_features=1024)
    assert metrics["batched_gram_cpu_s"] < metrics["baseline_svd_cpu_s"], (
        f"Expected batched Gram ({metrics['batched_gram_cpu_s']:.3f}s) to beat "
        f"sequential SVD ({metrics['baseline_svd_cpu_s']:.3f}s)"
    )


class _DummyTokenizer:
    model_max_length = 77
    all_special_ids = [0, 99]

    def __call__(
        self,
        chunk: list[str],
        padding: bool = True,
        truncation: bool = True,
        max_length: int = 32,
        return_tensors: str = "pt",
    ) -> dict[str, torch.Tensor]:
        # Each word maps to [BOS=0, word_id, EOS=99]
        rows = [[0, (abs(hash(w)) % 50) + 1, 99] for w in chunk]
        return {"input_ids": torch.tensor(rows, dtype=torch.long)}


class _DummyTextEncoder(nn.Module):
    def __init__(self, dim: int = 8) -> None:
        super().__init__()
        self.emb = nn.Embedding(100, dim)
        with torch.no_grad():
            for i in range(100):
                self.emb.weight[i].fill_(float(i))
        self.calls: int = 0

    def forward(self, input_ids: torch.Tensor) -> tuple[torch.Tensor]:
        self.calls += 1
        return (self.emb(input_ids),)


def test_encode_concept_bank_raw_prefers_native_batch_over_clip(monkeypatch: pytest.MonkeyPatch) -> None:
    te = _DummyTextEncoder(dim=6)
    status_msgs: list[str] = []

    class _DualCapablePipe:
        tokenizer = _DummyTokenizer()
        text_encoder = te
        text_encoder_2 = None

        def encode_concept_batch(self, words: list[str]) -> tuple[torch.Tensor, None]:
            return torch.full((len(words), 6), 42.0, dtype=torch.float32), None

    def _forbid_single_word(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("encode_text_embeddings should not be called when native batch succeeds")

    monkeypatch.setattr(reverse_lens, "encode_text_embeddings", _forbid_single_word)

    words, mat = reverse_lens.encode_concept_bank_raw(
        _DualCapablePipe(),
        ["red", "blue", "green"],
        device="cpu",
        status_cb=status_msgs.append,
    )
    assert words == ["red", "blue", "green"]
    assert mat.shape == (3, 6)
    assert mat.dtype == torch.float32
    assert torch.allclose(mat, torch.full((3, 6), 42.0))
    assert te.calls == 0
    assert len(status_msgs) == 1


@pytest.mark.parametrize("failure_mode", ["exception", "wrong_rows", "wrong_ndim", "video_model"])
def test_encode_concept_bank_raw_falls_through_native_to_clip(
    failure_mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    te = _DummyTextEncoder(dim=6)

    class _FallbackPipe:
        tokenizer = _DummyTokenizer()
        text_encoder = te
        text_encoder_2 = None
        is_video_model = failure_mode == "video_model"

        def encode_concept_batch(self, words: list[str]) -> tuple[torch.Tensor, None]:
            if failure_mode == "exception":
                raise RuntimeError("native encoder failed")
            if failure_mode == "wrong_rows":
                return torch.zeros((len(words) + 1, 6)), None
            if failure_mode == "wrong_ndim":
                return torch.zeros((len(words), 1, 6)), None
            raise AssertionError("encode_concept_batch must not be called for video models")

    def _forbid_single_word(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("encode_text_embeddings should not be called when CLIP succeeds")

    monkeypatch.setattr(reverse_lens, "encode_text_embeddings", _forbid_single_word)

    words, mat = reverse_lens.encode_concept_bank_raw(
        _FallbackPipe(),
        ["red", "blue"],
        device="cpu",
    )
    assert words == ["red", "blue"]
    assert mat.shape == (2, 6)
    assert te.calls == 1
    # Special token IDs (0 and 99) must be filtered out; each word vector equals its non-special token ID
    assert torch.all(mat > 0.0) and torch.all(mat < 99.0)


def test_encode_concept_bank_raw_single_word_fallback_respects_cap_and_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    encoded_words: list[str] = []
    status_msgs: list[str] = []

    class _DualEncoderPipe:
        # Having text_encoder_2 forces Path 3 (single-word fallback)
        tokenizer = _DummyTokenizer()
        text_encoder = _DummyTextEncoder(dim=8)
        text_encoder_2 = object()

    def _fake_encode_text_embeddings(pipe: Any, word: str, device: str = "cpu") -> tuple[torch.Tensor, list[str], list[bool]]:
        encoded_words.append(word)
        idx = float(len(encoded_words))
        emb = torch.tensor([[[0.0] * 8, [idx] * 8, [999.0] * 8]], dtype=torch.float32)
        return emb, ["<bos>", word, "<eos>"], [False, True, False]

    monkeypatch.setattr(reverse_lens, "encode_text_embeddings", _fake_encode_text_embeddings)

    input_words = [f"word_{i}" for i in range(40)]
    words, mat = reverse_lens.encode_concept_bank_raw(
        _DualEncoderPipe(),
        input_words,
        device="cpu",
        fallback_cap=18,
        status_cb=status_msgs.append,
    )
    assert len(words) == 18
    assert encoded_words == words
    assert mat.shape == (18, 8)
    # idx 0 and idx 16 trigger status_cb
    assert len(status_msgs) == 2


def test_build_concept_atlas_embeddings_caps_at_64_and_normalizes(monkeypatch: pytest.MonkeyPatch) -> None:
    call_count = 0

    class _FallbackOnlyPipe:
        pass

    def _fake_encode_text_embeddings(pipe: Any, word: str, device: str = "cpu") -> tuple[torch.Tensor, list[str], list[bool]]:
        nonlocal call_count
        call_count += 1
        g = torch.Generator().manual_seed(call_count)
        emb = torch.randn((1, 3, 12), generator=g, dtype=torch.float32) + 5.0
        return emb, ["<bos>", word, "<eos>"], [False, True, False]

    monkeypatch.setattr(reverse_lens, "encode_text_embeddings", _fake_encode_text_embeddings)

    words, mat = reverse_lens._build_concept_atlas_embeddings(_FallbackOnlyPipe(), device="cpu")
    assert len(words) == 64
    assert call_count == 64
    assert mat.shape == (64, 12)
    # Output must be L2-normalized per row
    norms = mat.norm(dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)


@pytest.mark.parametrize("is_video_model,expected_cap", [(True, 72), (False, 128)])
def test_model_atlas_passes_expected_fallback_cap(
    is_video_model: bool,
    expected_cap: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import model_atlas

    monkeypatch.setattr(model_atlas, "ATLAS_CACHE_DIR", tmp_path)

    captured: dict[str, Any] = {}

    def _spy_encode_concept_bank_raw(
        pipe: Any,
        words: list[str],
        device: str = "cuda",
        fallback_cap: int | None = 64,
        status_cb: Any = None,
    ) -> tuple[list[str], torch.Tensor]:
        captured["fallback_cap"] = fallback_cap
        subset = words[:8]
        g = torch.Generator().manual_seed(7)
        return subset, torch.randn((len(subset), 16), generator=g, dtype=torch.float32)

    monkeypatch.setattr(model_atlas, "encode_concept_bank_raw", _spy_encode_concept_bank_raw)

    pipe = _SyntheticPipe(num_layers=1, num_heads=2, head_dim=4, in_features=16, seed=11)
    pipe.is_video_model = is_video_model  # type: ignore[attr-defined]

    atlas = model_atlas.build_or_load_embedding_atlas(
        pipe,
        model_key=f"test_cap_{is_video_model}",
        device="cpu",
    )
    assert captured["fallback_cap"] == expected_cap
    assert len(atlas.words) == 8


def test_visual_concept_atlas_and_categories_parity() -> None:
    atlas = reverse_lens.VISUAL_CONCEPT_ATLAS
    assert len(atlas) == 391
    assert len(set(atlas)) == 391

    # Every word in VISUAL_CONCEPT_ATLAS must map to a known category (never "other")
    seen_categories: set[str] = set()
    for word in atlas:
        cat = reverse_lens.categorize_concept_word(word)
        assert cat != "other", f"Unexpected uncategorized atlas word: {word!r}"
        seen_categories.add(cat)
    assert seen_categories == {"color", "light", "material", "nature", "place", "style", "artifact"}

    # Category sets must be pairwise disjoint and their union must equal VISUAL_CONCEPT_ATLAS
    cat_sets = list(reverse_lens._CATEGORY_WORDS.values())
    assert sum(len(s) for s in cat_sets) == len(atlas)
    assert set().union(*cat_sets) == set(atlas)

    # Whitespace/casing normalization and unknown fallback
    assert reverse_lens.categorize_concept_word("  Crimson ") == "color"
    assert reverse_lens.categorize_concept_word("Jpeg Artifact") == "artifact"
    assert reverse_lens.categorize_concept_word("nonexistent_concept_xyz") == "other"


if __name__ == "__main__":
    stats = run_synthetic_benchmark()
    print("Synthetic 28-layer x 32-head (896 heads, head_dim=64, in_features=2048) benchmark:")
    for k, v in stats.items():
        print(f"  {k}: {v:.4f}")
