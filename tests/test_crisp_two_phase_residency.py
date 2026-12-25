"""Regression tests for two-phase DiT/VAE residency in SnippetResolver._resolve_native."""
from __future__ import annotations

import hashlib
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import model_atlas
from model_atlas import SnippetResolver


class _FakeLatentFmt:
    def process_out(self, latent: torch.Tensor) -> torch.Tensor:
        return latent * 0.5 + 0.1


class _FakeVAE:
    def __init__(self, event_log: list[str], on_decode: Any = None) -> None:
        self.event_log = event_log
        self.on_decode = on_decode
        self.decode_calls = 0

    def decode_2d(self, z_4d: torch.Tensor) -> torch.Tensor:
        assert z_4d.ndim == 4, f"Expected 4D tensor (B, C, H, W), got {z_4d.shape}"
        self.decode_calls += 1
        self.event_log.append(f"vae_decode:{self.decode_calls}")
        if self.on_decode is not None:
            self.on_decode(self.decode_calls)
        b, _, lh, lw = z_4d.shape
        # Deterministic 256x256 (8x upsample) RGB output in [-1, 1] derived from latent
        rgb_low = z_4d[:, :3, :, :].float().tanh()
        return torch.nn.functional.interpolate(
            rgb_low, size=(lh * 8, lw * 8), mode="nearest"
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


class _FakeNativeFacade:
    def __init__(
        self,
        *,
        tae: Any = None,
        has_vae: bool = True,
        is_video_model: bool = False,
        on_dit_call: Any = None,
        on_vae_decode: Any = None,
    ) -> None:
        self.is_native_local = True
        self.device = torch.device("cpu")
        self.dtype = torch.float32
        self.is_video_model = is_video_model
        self.tae = tae
        self.text_encoder = None
        self.latent_fmt = _FakeLatentFmt()
        self.move_calls: list[str] = []
        self.event_log: list[str] = []
        self.dit_calls = 0
        self._on_dit_call = on_dit_call
        self.vae = _FakeVAE(self.event_log, on_decode=on_vae_decode) if has_vae else None

    def _module_on_gpu(self, _mod: Any) -> bool:
        return False

    def _move_only(self, active: str) -> None:
        self.move_calls.append(active)
        self.event_log.append(f"move:{active}")

    def encode_prompt_cached(self, text: str) -> torch.Tensor:
        h = int(hashlib.sha1(text.encode("utf-8")).hexdigest()[:8], 16)
        g = torch.Generator(device="cpu").manual_seed(h % (2**31 - 1))
        return torch.randn((1, 4, 8), dtype=torch.float32, generator=g)

    def dit(self, x: torch.Tensor, t_vec: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        self.dit_calls += 1
        self.event_log.append(f"dit:{self.dit_calls}")
        if self._on_dit_call is not None:
            self._on_dit_call(self.dit_calls)
        scale = cond.mean(dim=(1, 2)).view(-1, 1, 1, 1, 1) * 0.05
        t_scale = t_vec.reshape(-1, 1, 1, 1, 1) * 0.1
        return x * (0.2 + t_scale) + scale


def _make_items(keys: list[str]) -> list[dict[str, Any]]:
    return [{"key": k, "prompt": f"a photo of {k}", "blend": None} for k in keys]


@pytest.mark.parametrize("is_video_model", [False, True])
def test_crisp_batch_four_uses_two_residency_phases_and_preserves_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, is_video_model: bool
) -> None:
    monkeypatch.setattr(model_atlas, "SNIPPET_CACHE_DIR", tmp_path / "snippets")

    facade = _FakeNativeFacade(tae=None, has_vae=True, is_video_model=is_video_model)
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

    # All DiT calls (4 items * 6 steps * 2 CFG passes = 48) happen before _move_only("vae") and any VAE decode
    vae_move_idx = facade.event_log.index("move:vae")
    dit_indices = [i for i, ev in enumerate(facade.event_log) if ev.startswith("dit:")]
    vae_decode_indices = [i for i, ev in enumerate(facade.event_log) if ev.startswith("vae_decode:")]
    assert len(dit_indices) == 4 * 6 * 2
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

    # Deterministic bit-for-bit parity with single-item resolution
    single_facade = _FakeNativeFacade(tae=None, has_vae=True, is_video_model=is_video_model)
    single_engine = SimpleNamespace(pipe=single_facade, model_id=f"{engine.model_id}-single")
    single_resolver = SnippetResolver()
    single_res = single_resolver.resolve_items(single_engine, items=[items[2]], tier="crisp")
    assert np.array_equal(np.asarray(results[2][2]), np.asarray(single_res[0][2]))


def test_crisp_single_item_omits_trailing_dit_reload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(model_atlas, "SNIPPET_CACHE_DIR", tmp_path / "snippets")

    facade = _FakeNativeFacade(tae=None, has_vae=True)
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

    facade = _FakeNativeFacade(tae=None, has_vae=True, on_dit_call=_cancel_on_third_dit_call)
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
    # Step 0 ran 2 CFG calls, step 1 ran 2 CFG calls (call 3 set cancel_ev), step 2 stopped before running
    assert facade.dit_calls == 4


def test_guard_emergency_mid_denoise_skips_incomplete_latent_and_vae_move(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(model_atlas, "SNIPPET_CACHE_DIR", tmp_path / "snippets")
    guard = _FakeGuard(emergency=False)

    def _trip_emergency(call_num: int) -> None:
        if call_num == 2:
            guard.emergency = True

    facade = _FakeNativeFacade(tae=None, has_vae=True, on_dit_call=_trip_emergency)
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

    facade = _FakeNativeFacade(tae=None, has_vae=True)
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

    facade = _FakeNativeFacade(tae=None, has_vae=True, on_vae_decode=_trip_on_first_decode)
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
    facade_tae = _FakeNativeFacade(tae=tae, has_vae=True)
    engine_tae = SimpleNamespace(pipe=facade_tae, model_id="cosmos-tae")
    res_tae = SnippetResolver().resolve_items(engine_tae, items=_make_items(["alpha", "beta"]), tier="crisp")

    assert [k for k, _, _ in res_tae] == ["alpha", "beta"]
    assert facade_tae.move_calls == ["dit"]
    assert tae.decode_calls == 2
    assert facade_tae.vae is not None and facade_tae.vae.decode_calls == 0

    # 2) Glimpse fallback (tier != "crisp", tae is None) stays single-phase with only ["dit"]
    facade_glimpse = _FakeNativeFacade(tae=None, has_vae=True)
    engine_glimpse = SimpleNamespace(pipe=facade_glimpse, model_id="wan22-glimpse")
    res_glimpse = SnippetResolver().resolve_items(
        engine_glimpse, items=_make_items(["gamma", "delta"]), tier="glimpse"
    )

    assert [k for k, _, _ in res_glimpse] == ["gamma", "delta"]
    assert facade_glimpse.move_calls == ["dit"]
    assert facade_glimpse.vae is not None and facade_glimpse.vae.decode_calls == 0
