"""Regression tests for two-phase DiT/VAE residency in NativeLocalPipelineFacade.render_snippets and SnippetResolver."""
from __future__ import annotations

import gc
import hashlib
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from PIL import Image

import model_atlas
from forensics_contract import ForensicsBackendAdapter, ForensicsCapabilities
from model_atlas import SnippetResolver
from native_runtime.backend import NativeLocalPipelineFacade
from resource_guard import MemorySafetyError


class _FakeLatentFmt:
    def process_out(self, latent: torch.Tensor) -> torch.Tensor:
        return latent * 0.5 + 0.1


class _FakeVAE:
    def __init__(self, event_log: list[str], *, upsample: int = 8, on_decode: Any = None) -> None:
        self.event_log = event_log
        self.upsample = upsample
        self.on_decode = on_decode
        self.decode_calls = 0
        self.seen_shapes: list[tuple[int, ...]] = []

    def decode_2d(self, z_4d: torch.Tensor) -> torch.Tensor:
        assert z_4d.ndim == 4, f"Expected 4D tensor (B, C, H, W), got {z_4d.shape}"
        self.decode_calls += 1
        self.seen_shapes.append(tuple(z_4d.shape))
        self.event_log.append(f"vae_decode:{self.decode_calls}")
        if self.on_decode is not None:
            self.on_decode(self.decode_calls)
        b, _, lh, lw = z_4d.shape
        rgb_low = z_4d[:, :3, :, :].float().tanh()
        return torch.nn.functional.interpolate(
            rgb_low, size=(lh * self.upsample, lw * self.upsample), mode="nearest"
        )


class _FakeTAE:
    def __init__(self, event_log: list[str]) -> None:
        self.event_log = event_log
        self.decode_calls = 0

    def decode_to_uint8_gpu(self, x: torch.Tensor) -> torch.Tensor:
        self.decode_calls += 1
        self.event_log.append(f"tae_decode:{self.decode_calls}")
        b, _, _, lh, lw = x.shape
        return torch.full((b, lh * 8, lw * 8, 3), 128, dtype=torch.uint8)


class _FakeGuard:
    def __init__(self, emergency: bool = False) -> None:
        self.emergency = emergency

    def is_emergency(self) -> bool:
        return self.emergency


def _make_test_native_facade(
    *,
    tae: Any = None,
    has_vae: bool = True,
    is_video_model: bool = False,
    on_dit_call: Any = None,
    on_vae_decode: Any = None,
) -> NativeLocalPipelineFacade:
    facade = NativeLocalPipelineFacade.__new__(NativeLocalPipelineFacade)
    facade.is_native_local = True
    facade.device = torch.device("cpu")
    facade.dtype = torch.float32
    facade.is_video_model = is_video_model
    facade.is_wan22_video = is_video_model
    facade.tae = tae
    facade.text_encoder = None
    facade.tokenizer = None
    facade.latent_fmt = _FakeLatentFmt()  # type: ignore[assignment]
    facade._cond_cache = {}
    facade.move_calls = []  # type: ignore[attr-defined]
    facade.event_log = []  # type: ignore[attr-defined]
    facade.dit_calls = 0  # type: ignore[attr-defined]
    facade.dit_shapes = []  # type: ignore[attr-defined]
    facade.vae = (
        _FakeVAE(
            facade.event_log,  # type: ignore[attr-defined]
            upsample=16 if is_video_model else 8,
            on_decode=on_vae_decode,
        )
        if has_vae
        else None
    )  # type: ignore[assignment]

    def _fake_move_only(active: str) -> None:
        facade.move_calls.append(active)  # type: ignore[attr-defined]
        facade.event_log.append(f"move:{active}")  # type: ignore[attr-defined]

    def _fake_encode_prompt_cached(text: str) -> torch.Tensor:
        h = int(hashlib.sha1(text.encode("utf-8")).hexdigest()[:8], 16)
        g = torch.Generator(device="cpu").manual_seed(h % (2**31 - 1))
        return torch.randn((1, 4, 8), dtype=torch.float32, generator=g)

    def _fake_dit(x: torch.Tensor, t_vec: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        facade.dit_calls += 1  # type: ignore[attr-defined]
        facade.dit_shapes.append(tuple(x.shape))  # type: ignore[attr-defined]
        facade.event_log.append(f"dit:{facade.dit_calls}")  # type: ignore[attr-defined]
        if on_dit_call is not None:
            on_dit_call(facade.dit_calls)  # type: ignore[attr-defined]
        scale = cond.mean(dim=(1, 2)).view(-1, 1, 1, 1, 1) * 0.05
        t_scale = t_vec.reshape(-1, 1, 1, 1, 1) * 0.1
        return x * (0.2 + t_scale) + scale

    facade._move_only = _fake_move_only  # type: ignore[method-assign]
    facade.encode_prompt_cached = _fake_encode_prompt_cached  # type: ignore[method-assign]
    facade.dit = _fake_dit  # type: ignore[assignment]
    facade.transformer = _fake_dit  # type: ignore[assignment]
    facade.unet = None
    assert isinstance(facade, ForensicsBackendAdapter)
    return facade


def _make_items(keys: list[str]) -> list[dict[str, Any]]:
    return [{"key": k, "prompt": f"a photo of {k}", "blend": None} for k in keys]


@pytest.mark.parametrize("is_video_model", [False, True])
def test_crisp_batch_four_uses_two_residency_phases_and_preserves_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, is_video_model: bool
) -> None:
    monkeypatch.setattr(model_atlas, "SNIPPET_CACHE_DIR", tmp_path / "snippets")

    facade = _make_test_native_facade(tae=None, has_vae=True, is_video_model=is_video_model)
    caps = facade.capabilities()
    assert caps == ForensicsCapabilities(
        supports_weight_inspection=True,
        supports_text_encoding=False,
        supports_vocab_embeddings=False,
        supports_native_snippets=True,
        supports_concept_batch=False,
        is_video=is_video_model,
        is_hosted=False,
        latent_channels=48 if is_video_model else 16,
        latent_downsample=16 if is_video_model else 8,
        backend_name="NativeLocalPipelineFacade",
    )
    engine = SimpleNamespace(pipe=facade, model_id="wan22-test" if is_video_model else "cosmos-no-tae")
    resolver = SnippetResolver()

    items = _make_items(["Aurora", "Volcano", "Glacier", "Nebula"])
    emitted: list[tuple[str, str, Image.Image, int]] = []

    results = resolver.resolve_items(
        engine,
        items=items,
        tier="crisp",
        on_snippet=lambda k, t, im, ms: emitted.append((k, t, im, ms)),
    )

    # Exactly 2 _move_only calls ("dit", then "vae") instead of 2*N + 1 = 9
    assert facade.move_calls == ["dit", "vae"]

    # All DiT calls (4 items * 6 steps * 1 batched CFG pass = 24) happen before _move_only("vae") and any VAE decode
    vae_move_idx = facade.event_log.index("move:vae")
    dit_indices = [i for i, ev in enumerate(facade.event_log) if ev.startswith("dit:")]
    vae_decode_indices = [i for i, ev in enumerate(facade.event_log) if ev.startswith("vae_decode:")]
    assert len(dit_indices) == 4 * 6
    assert len(vae_decode_indices) == 4
    assert max(dit_indices) < vae_move_idx < min(vae_decode_indices)

    # Output order, tier, image dimensions, callback delivery, and disk cache
    expected_keys = ["aurora", "volcano", "glacier", "nebula"]
    assert [k for k, _, _ in results] == expected_keys
    assert [t for _, t, _ in results] == ["crisp"] * 4
    assert [k for k, _, _, _ in emitted] == expected_keys
    assert [t for _, t, _, _ in emitted] == ["crisp"] * 4

    cdir = model_atlas.snippet_cache_dir_for_model(engine.model_id)
    for (k, tier, im), (_, _, em_im, elapsed_ms) in zip(results, emitted, strict=True):
        assert tier == "crisp"
        assert im.mode == "RGB"
        assert im.size == (256, 256)
        assert em_im.size == (256, 256)
        assert elapsed_ms >= 0
        cached = resolver.get_cached(engine.model_id, k, want_tier="crisp")
        assert cached is not None and cached[0] == "crisp"
        assert (cdir / f"{model_atlas._slug(k)}_crisp.png").is_file()

    # Verify architecture-specific batched CFG latent shapes: (2, 48, 1, 16, 16) for Wan 2.2 vs (2, 16, 1, 32, 32) for Cosmos
    expected_shape = (2, 48, 1, 16, 16) if is_video_model else (2, 16, 1, 32, 32)
    assert all(shape == expected_shape for shape in facade.dit_shapes)  # type: ignore[attr-defined]

    # Deterministic bit-for-bit parity with single-item resolution
    single_facade = _make_test_native_facade(tae=None, has_vae=True, is_video_model=is_video_model)
    single_engine = SimpleNamespace(pipe=single_facade, model_id=f"{engine.model_id}-single")
    single_resolver = SnippetResolver()
    single_res = single_resolver.resolve_items(single_engine, items=[items[2]], tier="crisp")
    assert np.array_equal(np.asarray(results[2][2]), np.asarray(single_res[0][2]))


def test_crisp_single_item_omits_trailing_dit_reload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(model_atlas, "SNIPPET_CACHE_DIR", tmp_path / "snippets")

    facade = _make_test_native_facade(tae=None, has_vae=True)
    engine = SimpleNamespace(pipe=facade, model_id="cosmos-single")
    resolver = SnippetResolver()

    results = resolver.resolve_items(engine, items=_make_items(["comet"]), tier="crisp")

    assert len(results) == 1
    assert results[0][0] == "comet"
    assert results[0][1] == "crisp"
    assert results[0][2].size == (256, 256)
    assert facade.move_calls == ["dit", "vae"]


def test_cancel_mid_denoise_first_item_skips_incomplete_latent_and_vae_move(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(model_atlas, "SNIPPET_CACHE_DIR", tmp_path / "snippets")
    cancel_ev = threading.Event()

    def _cancel_on_third_dit_call(call_num: int) -> None:
        if call_num == 3:
            cancel_ev.set()

    facade = _make_test_native_facade(tae=None, has_vae=True, on_dit_call=_cancel_on_third_dit_call)
    engine = SimpleNamespace(pipe=facade, model_id="cancel-denoise")
    resolver = SnippetResolver()
    emitted: list[Any] = []

    results = resolver.resolve_items(
        engine,
        items=_make_items(["a", "b", "c"]),
        tier="crisp",
        cancel_event=cancel_ev,
        on_snippet=lambda *args: emitted.append(args),
    )

    assert results == []
    assert emitted == []
    assert facade.move_calls == ["dit"]
    assert facade.vae is not None and facade.vae.decode_calls == 0
    # Step 0 ran 1 batched CFG call, step 1 ran 1, step 2 ran 1 (call 3 set cancel_ev), step 3 stopped before running
    assert facade.dit_calls == 3


def test_guard_emergency_mid_denoise_skips_incomplete_latent_and_vae_move(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(model_atlas, "SNIPPET_CACHE_DIR", tmp_path / "snippets")
    guard = _FakeGuard(emergency=False)

    def _trip_emergency(call_num: int) -> None:
        if call_num == 2:
            guard.emergency = True

    facade = _make_test_native_facade(tae=None, has_vae=True, on_dit_call=_trip_emergency)
    engine = SimpleNamespace(pipe=facade, model_id="guard-denoise")
    resolver = SnippetResolver()

    results = resolver.resolve_items(
        engine,
        items=_make_items(["a", "b"]),
        tier="crisp",
        guard=guard,
    )

    assert results == []
    assert facade.move_calls == ["dit"]
    assert facade.vae is not None and facade.vae.decode_calls == 0
    assert facade.dit_calls == 2


def test_cancel_mid_decode_stops_remaining_staged_latents(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(model_atlas, "SNIPPET_CACHE_DIR", tmp_path / "snippets")
    cancel_ev = threading.Event()

    facade = _make_test_native_facade(tae=None, has_vae=True)
    engine = SimpleNamespace(pipe=facade, model_id="cancel-decode")
    resolver = SnippetResolver()
    emitted: list[str] = []

    def _on_snippet(key: str, tier: str, im: Image.Image, elapsed_ms: int) -> None:
        emitted.append(key)
        if len(emitted) == 2:
            cancel_ev.set()

    results = resolver.resolve_items(
        engine,
        items=_make_items(["one", "two", "three", "four"]),
        tier="crisp",
        cancel_event=cancel_ev,
        on_snippet=_on_snippet,
    )

    assert facade.move_calls == ["dit", "vae"]
    assert facade.vae is not None and facade.vae.decode_calls == 2
    assert emitted == ["one", "two"]
    assert [k for k, _, _ in results] == ["one", "two"]


def test_guard_emergency_mid_decode_stops_remaining_staged_latents(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(model_atlas, "SNIPPET_CACHE_DIR", tmp_path / "snippets")
    guard = _FakeGuard(emergency=False)

    def _trip_on_first_decode(decode_num: int) -> None:
        if decode_num == 1:
            guard.emergency = True

    facade = _make_test_native_facade(tae=None, has_vae=True, on_vae_decode=_trip_on_first_decode)
    engine = SimpleNamespace(pipe=facade, model_id="guard-decode")
    resolver = SnippetResolver()

    results = resolver.resolve_items(
        engine,
        items=_make_items(["one", "two", "three"]),
        tier="crisp",
        guard=guard,
    )

    assert facade.move_calls == ["dit", "vae"]
    assert facade.vae is not None and facade.vae.decode_calls == 1
    assert [k for k, _, _ in results] == ["one"]


def test_fast_tae_and_glimpse_fallback_paths_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(model_atlas, "SNIPPET_CACHE_DIR", tmp_path / "snippets")

    # 1) Fast TAEW2.1 path stays single-phase with only ["dit"]
    tae_log: list[str] = []
    tae = _FakeTAE(tae_log)
    facade_tae = _make_test_native_facade(tae=tae, has_vae=True)
    engine_tae = SimpleNamespace(pipe=facade_tae, model_id="cosmos-tae")
    res_tae = SnippetResolver().resolve_items(engine_tae, items=_make_items(["alpha", "beta"]), tier="crisp")

    assert [k for k, _, _ in res_tae] == ["alpha", "beta"]
    assert facade_tae.move_calls == ["dit"]
    assert tae.decode_calls == 2
    assert facade_tae.vae is not None and facade_tae.vae.decode_calls == 0

    # 2) Glimpse fallback (tier != "crisp", tae is None) stays single-phase with only ["dit"]
    facade_glimpse = _make_test_native_facade(tae=None, has_vae=True)
    engine_glimpse = SimpleNamespace(pipe=facade_glimpse, model_id="wan22-glimpse")
    res_glimpse = SnippetResolver().resolve_items(
        engine_glimpse, items=_make_items(["gamma", "delta"]), tier="glimpse"
    )

    assert [k for k, _, _ in res_glimpse] == ["gamma", "delta"]
    assert facade_glimpse.move_calls == ["dit"]
    assert facade_glimpse.vae is not None and facade_glimpse.vae.decode_calls == 0


@pytest.mark.parametrize("is_video_model", [False, True])
def test_batched_cfg_matches_sequential_cfg_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, is_video_model: bool
) -> None:
    monkeypatch.setattr(model_atlas, "SNIPPET_CACHE_DIR", tmp_path / "snippets")

    items = _make_items(["Aurora", "Volcano"])

    batched_facade = _make_test_native_facade(tae=None, has_vae=True, is_video_model=is_video_model)
    batched_res = batched_facade.render_snippets(items, tier="crisp")

    seq_facade = _make_test_native_facade(tae=None, has_vae=True, is_video_model=is_video_model)
    orig_dit = seq_facade.dit

    def _force_sequential_dit(x: torch.Tensor, t_vec: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        if x.shape[0] > 1:
            raise torch.cuda.OutOfMemoryError("force sequential reference")
        return orig_dit(x, t_vec, cond)

    seq_facade.dit = _force_sequential_dit  # type: ignore[assignment]
    seq_res = seq_facade.render_snippets(items, tier="crisp")

    assert len(batched_res) == len(seq_res) == 2
    for (bk, bt, bim), (sk, st, sim) in zip(batched_res, seq_res, strict=True):
        assert bk == sk
        assert bt == st == "crisp"
        assert np.array_equal(np.asarray(bim), np.asarray(sim))

    # Wan 2.2 glimpse mode uses cfg=1.0 (single unguided pass, no CFG batch doubling)
    if is_video_model:
        wan_glimpse = _make_test_native_facade(tae=None, has_vae=True, is_video_model=True)
        glimpse_res = wan_glimpse.render_snippets(items, tier="glimpse")
        assert [k for k, _, _ in glimpse_res] == ["aurora", "volcano"]
        assert wan_glimpse.dit_calls == 2 * 2  # type: ignore[attr-defined]
        assert wan_glimpse.dit_shapes == [(1, 48, 1, 16, 16)] * 4  # type: ignore[attr-defined]


def test_cosmos_glimpse_batches_cfg_to_batch_size_four(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(model_atlas, "SNIPPET_CACHE_DIR", tmp_path / "snippets")

    # 4 items -> 2 chunks of batch_max=2 -> each step doubles to batch=4 (2 steps * 2 chunks = 4 calls)
    facade_four = _make_test_native_facade(tae=None, has_vae=True, is_video_model=False)
    res_four = facade_four.render_snippets(_make_items(["a", "b", "c", "d"]), tier="glimpse")
    assert [k for k, _, _ in res_four] == ["a", "b", "c", "d"]
    assert facade_four.dit_calls == 4  # type: ignore[attr-defined]
    assert facade_four.dit_shapes == [(4, 16, 1, 32, 32)] * 4  # type: ignore[attr-defined]

    # 3 items -> chunk 1 has b=2 (batch=4), chunk 2 has b=1 (batch=2)
    facade_three = _make_test_native_facade(tae=None, has_vae=True, is_video_model=False)
    res_three = facade_three.render_snippets(_make_items(["a", "b", "c"]), tier="glimpse")
    assert [k for k, _, _ in res_three] == ["a", "b", "c"]
    assert facade_three.dit_calls == 4  # type: ignore[attr-defined]
    assert facade_three.dit_shapes == [  # type: ignore[attr-defined]
        (4, 16, 1, 32, 32),
        (4, 16, 1, 32, 32),
        (2, 16, 1, 32, 32),
        (2, 16, 1, 32, 32),
    ]


@pytest.mark.parametrize(
    "exc",
    [
        torch.cuda.OutOfMemoryError("simulated CUDA OOM"),
        MemorySafetyError("simulated VRAM low"),
    ],
)
def test_batched_cfg_oom_fallback_disables_batching_and_matches_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, exc: Exception
) -> None:
    monkeypatch.setattr(model_atlas, "SNIPPET_CACHE_DIR", tmp_path / "snippets")
    items = _make_items(["Aurora", "Volcano"])

    ref_facade = _make_test_native_facade(tae=None, has_vae=True, is_video_model=False)
    ref_res = ref_facade.render_snippets(items, tier="crisp")

    oom_facade = _make_test_native_facade(tae=None, has_vae=True, is_video_model=False)
    orig_dit = oom_facade.dit
    attempted_batches: list[int] = []

    def _oom_on_batched_dit(x: torch.Tensor, t_vec: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        attempted_batches.append(int(x.shape[0]))
        if x.shape[0] > 1:
            raise exc
        return orig_dit(x, t_vec, cond)

    oom_facade.dit = _oom_on_batched_dit  # type: ignore[assignment]

    gc_calls = 0
    orig_gc_collect = gc.collect

    def _counting_gc_collect(*args: Any, **kwargs: Any) -> int:
        nonlocal gc_calls
        gc_calls += 1
        return orig_gc_collect(*args, **kwargs)

    monkeypatch.setattr(gc, "collect", _counting_gc_collect)

    oom_res = oom_facade.render_snippets(items, tier="crisp")

    # Step 0 of item 0 tries batch=2 (fails), retries sequentially [1, 1];
    # remaining 5 steps of item 0 and all 6 steps of item 1 stay sequential [1, 1]
    assert attempted_batches == [2] + [1] * (2 * 6 * 2)
    assert gc_calls == 1
    assert len(oom_res) == len(ref_res) == 2
    for (rk, rt, rim), (ok, ot, oim) in zip(ref_res, oom_res, strict=True):
        assert rk == ok
        assert rt == ot == "crisp"
        assert np.array_equal(np.asarray(rim), np.asarray(oim))
