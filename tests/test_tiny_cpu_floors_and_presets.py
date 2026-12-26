"""Unit & headless Qt tests for lowered spatial/frame floors and CPU-tiny presets."""
from __future__ import annotations

import os
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
import torch
from PIL import Image
from PySide6.QtWidgets import QApplication

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import engine as engine_mod
import ext_backend
from native_runtime import backend as backend_mod
from native_runtime.consistent_char import run_consistent_cosmos_panels
from native_runtime.cosmos_dit import CosmosImageDiT
from native_runtime.tiny_cpu_decode import TieredTinyCPUDecoder
from native_runtime.wan22_dit import Wan22TI2VDiT, sample_wan22_video_streaming
from resource_guard import (
    ResourceGuard,
    ResourceSnapshot,
    compute_video_token_count,
)
from tabs.comic_tab import ComicTab
from tabs.common import MAGIC_MIRROR_STYLE
from tabs.image_tab import ImageGenTab
from tabs.video_tab import VideoGenTab


def _find_combo_data(combo: Any, target: Any) -> int:
    for i in range(combo.count()):
        if combo.itemData(i) == target:
            return i
    return -1


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    app.setStyleSheet(MAGIC_MIRROR_STYLE)
    return app


def test_native_cosmos_64x64_image_without_256_clamp() -> None:
    """Native Cosmos image generation runs at 64x64 without clamping up to 256px."""
    img_facade = SimpleNamespace(
        is_wan22_video=False,
        is_video_model=False,
        device=torch.device("cpu"),
        dtype=torch.float32,
        dit=torch.nn.Identity(),
        text_encoder=torch.nn.Identity(),
        vae=None,
        tae=None,
        tae_path=None,
        cpu_decode_default=True,
        cpu_decoder=TieredTinyCPUDecoder(family="wan21", tier="micro"),
        latent_fmt=SimpleNamespace(process_in=lambda x: x, process_out=lambda x: x),
        encode_prompt_cached=lambda _p: torch.zeros((1, 4, 8), dtype=torch.float32),
        _move_only=lambda _k: None,
        _module_on_gpu=lambda _m: False,
    )

    seen_dims: list[tuple[int, int]] = []

    def _fake_img_sampler(**kwargs: Any) -> torch.Tensor:
        cfg = kwargs.get("config")
        w = int(cfg.width if cfg is not None else kwargs["width"])
        h = int(cfg.height if cfg is not None else kwargs["height"])
        seen_dims.append((w, h))
        lat = torch.randn((1, 16, 1, h // 8, w // 8), dtype=torch.float32)
        kwargs["emit_preview"](lat, 1, "x0", w, h)
        return lat

    events: list[dict[str, Any]] = []
    req = SimpleNamespace(
        run_id="tiny-img-64",
        steps=2,
        guidance_scale=3.0,
        scheduler="euler",
        negative_prompt="",
        half_step_cfg=False,
        teacache=False,
        liteca_mode="off",
        crisp_stages=False,
        preview_stage="x0",
        preview_decoder="tiny_cpu",
        step_delay_ms=0,
        strength=0.75,
    )
    with patch.object(backend_mod, "sample_flow_streaming", side_effect=_fake_img_sampler):
        pils, steps_done = backend_mod.run_native_stream(
            facade=img_facade,  # type: ignore[arg-type]
            caps={},
            req=req,
            prompts=["tiny apple"],
            labels=["Seed 1"],
            seeds=[1],
            width=64,
            height=64,
            input_pil=None,
            mask_pil=None,
            cancel_event=threading.Event(),
            emit=events.append,
        )

    assert steps_done == 2
    assert seen_dims == [(64, 64)]
    assert len(pils) == 1
    assert pils[0].size == (64, 64)


def test_native_wan22_128x192_1_frame_video_without_clamp() -> None:
    """Wan 2.2 sampler and stream run at 128x192 and 1 frame without clamping to 256px or 5 frames."""
    class _StubWan22DiT(Wan22TI2VDiT):
        def __init__(self) -> None:
            torch.nn.Module.__init__(self)

        def forward(self, x: torch.Tensor, timestep: torch.Tensor, context: torch.Tensor, **_kw: Any) -> torch.Tensor:
            return torch.zeros_like(x)

    stub_dit = _StubWan22DiT()

    # 1) Direct sampler test: 128x192, 1 frame -> latent (1, 48, 1, 12, 8)
    preview_shapes: list[tuple[tuple[int, ...], int, int]] = []

    def _capture_preview(lat: torch.Tensor, _step: float, _stage: str, cw: int, ch: int) -> None:
        preview_shapes.append((tuple(lat.shape), cw, ch))

    out_lat = sample_wan22_video_streaming(
        dit=stub_dit,
        cond_pos=torch.zeros((1, 4, 8), dtype=torch.float32),
        cond_neg=torch.zeros((1, 4, 8), dtype=torch.float32),
        seeds=[42],
        width=128,
        height=192,
        num_frames=1,
        steps=1,
        cfg=1.0,
        half_step_cfg=False,
        device=torch.device("cpu"),
        dtype=torch.float32,
        cancel_event=threading.Event(),
        emit_video_preview=_capture_preview,
    )
    assert tuple(out_lat.shape) == (1, 48, 1, 12, 8)
    assert preview_shapes
    assert preview_shapes[0] == ((1, 48, 1, 12, 8), 128, 192)

    # 2) Full _run_wan22_video_stream with tiny_cpu decode
    vid_facade = SimpleNamespace(
        is_wan22_video=True,
        is_video_model=True,
        device=torch.device("cpu"),
        dtype=torch.float32,
        dit=stub_dit,
        vae=None,
        tae=None,
        cpu_decode_default=True,
        cpu_decoder=TieredTinyCPUDecoder(family="wan22", tier="micro"),
        latent_fmt=SimpleNamespace(process_in=lambda x: x, process_out=lambda x: x),
        encode_prompt_cached=lambda _p: torch.zeros((1, 4, 8), dtype=torch.float32),
        _move_only=lambda _k: None,
    )

    vid_events: list[dict[str, Any]] = []
    vid_req = SimpleNamespace(
        run_id="tiny-vid-1f",
        steps=1,
        num_frames=1,
        guidance_scale=1.0,
        half_step_cfg=False,
        negative_prompt="",
        scheduler="euler",
        preview_decoder="tiny_cpu",
    )
    with patch.object(backend_mod, "protect_host_from_oom", return_value=True):
        vids, vid_steps = backend_mod._run_wan22_video_stream(
            facade=vid_facade,  # type: ignore[arg-type]
            caps={},
            req=vid_req,
            prompts=["calm lake"],
            labels=["Seed 7"],
            seeds=[7],
            width=128,
            height=192,
            input_pil=None,
            cancel_event=threading.Event(),
            emit=vid_events.append,
        )

    assert vid_steps == 1
    assert len(vids) == 1
    assert len(vids[0]) == 1
    assert vids[0][0].size == (128, 192)


def test_consistent_char_128x128_single_panel_without_clamp() -> None:
    """Consistent character panel generation runs at 128x128 (1 panel, 4 steps) without clamping to 256px."""
    class _StubCosmosDiT(CosmosImageDiT):
        def __init__(self) -> None:
            torch.nn.Module.__init__(self)
            blk = torch.nn.Module()
            blk.self_attn = SimpleNamespace(_shared_kv=None)  # type: ignore[attr-defined]
            self.blocks = torch.nn.ModuleList([blk])
            self.seen_shapes: list[tuple[int, ...]] = []

        def forward(self, x: torch.Tensor, timesteps: torch.Tensor, context: torch.Tensor, **_kw: Any) -> torch.Tensor:
            self.seen_shapes.append(tuple(x.shape))
            return torch.zeros_like(x)

    stub_dit = _StubCosmosDiT()
    facade = SimpleNamespace(
        dit=stub_dit,
        text_encoder=torch.nn.Identity(),
        vae=None,
        tae=None,
        tae_path=None,
        device=torch.device("cpu"),
        dtype=torch.float32,
        cpu_decode_default=True,
        cpu_decoder=TieredTinyCPUDecoder(family="wan21", tier="micro"),
        latent_fmt=SimpleNamespace(process_in=lambda x: x, process_out=lambda x: x),
        encode_prompt_cached=lambda _p: torch.zeros((1, 4, 8), dtype=torch.float32),
        _move_only=lambda _k: None,
        _module_on_gpu=lambda _m: False,
    )

    pils = run_consistent_cosmos_panels(
        facade=facade,  # type: ignore[arg-type]
        character_prompt="red scarf girl",
        panel_prompts=["standing in snow"],
        negative_prompt="",
        seeds=[11],
        width=128,
        height=128,
        steps=4,
        cfg=1.0,
        consistency=0.0,
    )

    assert len(pils) == 1
    assert pils[0].size == (128, 128)
    # 128x128 with 8x VAE downscale -> 16x16 latent (not 32x32 from 256px clamp)
    assert stub_dit.seen_shapes
    assert all(s == (1, 16, 1, 16, 16) for s in stub_dit.seen_shapes)


def test_engine_diffusers_and_native_floors_and_ext_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    """Engine native/Diffusers paths and ext_backend preserve tiny dimensions and 1-frame video."""
    # 1) Diffusers video path allows 128x192 and 1 frame
    eng = engine_mod.DiffusionEngine()
    captured_kwargs: dict[str, Any] = {}

    class _FakeDiffusersVideoPipe:
        def __init__(self) -> None:
            self.scheduler = SimpleNamespace(step=lambda *a, **k: None, timesteps=[1])

        def __call__(
            self,
            prompt: Any = None,
            width: int = 512,
            height: int = 512,
            num_frames: int = 25,
            num_inference_steps: int = 4,
            guidance_scale: float = 1.0,
            generator: Any = None,
            callback_on_step_end: Any = None,
            callback_on_step_end_tensor_inputs: Any = None,
        ) -> Any:
            captured_kwargs["width"] = width
            captured_kwargs["height"] = height
            captured_kwargs["num_frames"] = num_frames
            return SimpleNamespace(frames=[[Image.new("RGB", (width, height), (10, 20, 30)) for _ in range(num_frames)]])

    eng.pipe = _FakeDiffusersVideoPipe()
    eng.model_id = "fake-diffusers-vid"
    eng.capabilities = {"is_video": True, "arch": "DiffusersVideo"}

    events: list[dict[str, Any]] = []
    req = engine_mod.GenerateRequest(
        run_id="diff-vid-1f",
        prompt="a tiny boat",
        width=128,
        height=192,
        num_frames=1,
        steps=2,
        guidance_scale=1.0,
        grid=1,
        seed=5,
    )
    eng.generate_stream(req, events.append)
    assert captured_kwargs == {"width": 128, "height": 192, "num_frames": 1}

    # 2) External backend preserves 64x64 without clamping to 256
    captured_ext_shape: list[tuple[int, ...]] = []

    class _FakeInterrupt(Exception):
        pass

    def _fake_ext_sample(_model: Any, noise: torch.Tensor, *_args: Any, **_kwargs: Any) -> torch.Tensor:
        captured_ext_shape.append(tuple(noise.shape))
        return noise

    fake_sample = SimpleNamespace(sample=_fake_ext_sample)
    fake_samplers = SimpleNamespace(calc_cond_batch=lambda *a, **k: [torch.zeros((1, 16, 8, 8))])
    fake_mm = SimpleNamespace(InterruptProcessingException=_FakeInterrupt)

    class _FakePatcher:
        def __init__(self) -> None:
            self.model = SimpleNamespace(latent_format=None)
            self.model_options: dict[str, Any] = {}

        def clone(self) -> "_FakePatcher":
            return self

    fake_ext_facade = SimpleNamespace(
        model_patcher=_FakePatcher(),
        clip=SimpleNamespace(
            tokenize=lambda t: t,
            encode_from_tokens_scheduled=lambda t: [[torch.zeros((1, 4, 8)), {}]],
        ),
        vae=SimpleNamespace(
            downscale_ratio=8,
            latent_dim=3,
            decode=lambda x: torch.zeros((x.shape[0], x.shape[-2] * 8, x.shape[-1] * 8, 3)),
        ),
        meta={"family": "cosmos_image"},
    )
    ext_req = SimpleNamespace(
        run_id="ext-64",
        steps=1,
        guidance_scale=1.0,
        scheduler="euler",
        negative_prompt="",
        half_step_cfg=False,
        capture_spatial_attn=False,
        preview_stage="x0",
        preview_decoder="latent_rgb",
        step_delay_ms=0,
        strength=1.0,
    )
    with patch.object(
        ext_backend,
        "_ensure_external_imported",
        return_value=(None, fake_sample, fake_samplers, fake_mm, None, REPO_ROOT),
    ):
        pils, _ = ext_backend.run_external_stream(
            facade=fake_ext_facade,
            caps={"latent_channels": 16, "is_5d_latent": True},
            req=ext_req,
            prompts=["tiny"],
            labels=["Seed 1"],
            seeds=[1],
            width=64,
            height=64,
            input_pil=None,
            mask_pil=None,
            cancel_event=threading.Event(),
            emit=lambda _ev: None,
        )
    assert captured_ext_shape == [(1, 16, 1, 8, 8)]
    assert len(pils) == 1
    assert pils[0].size == (64, 64)


def test_resource_guard_preflight_and_token_count_tiny_floors() -> None:
    """ResourceGuard preflight and token counts accurately reflect 64px images and 1-frame tiny videos."""
    assert compute_video_token_count(128, 192, 1, spatial_stride=32) == 1 * (192 // 32) * (128 // 32)
    assert compute_video_token_count(64, 64, 1, spatial_stride=32) == 1 * 2 * 2
    assert compute_video_token_count(64, 64, 1, spatial_stride=16) == 1 * 4 * 4

    guard = ResourceGuard()
    snap = ResourceSnapshot(
        timestamp=0.0,
        vram_total_gb=16.0,
        vram_used_gb=4.0,
        vram_free_gb=12.0,
        gpu_busy_pct=0,
        gpu_temp_c=45.0,
        ram_total_gb=32.0,
        ram_avail_gb=24.0,
        ram_used_gb=8.0,
    )

    with patch.object(guard, "sample_now", return_value=snap):
        dec_img_64 = guard.check_preflight("image_gen", model_loaded=True, width=64, height=64, grid=1)
        dec_img_256 = guard.check_preflight("image_gen", model_loaded=True, width=256, height=256, grid=1)
        assert dec_img_64.allowed is True
        assert dec_img_64.estimated_vram_gb < dec_img_256.estimated_vram_gb

        dec_vid_tiny = guard.check_preflight(
            "video_gen", model_loaded=True, width=128, height=192, num_frames=1, is_video=True, spatial_stride=32
        )
        dec_vid_256_5f = guard.check_preflight(
            "video_gen", model_loaded=True, width=256, height=256, num_frames=5, is_video=True, spatial_stride=32
        )
        assert dec_vid_tiny.allowed is True
        assert dec_vid_tiny.estimated_vram_gb < dec_vid_256_5f.estimated_vram_gb


def test_image_tab_tiny_presets_slider_sync_and_cpu_defaults(qapp: QApplication) -> None:
    """ImageGenTab exposes sub-256px sizes, syncs 640x640, preserves tiny_cpu on presets, and applies CPU defaults."""
    from tabs.settings_store import AppSettingsStore

    fake_engine = SimpleNamespace(capabilities={})
    settings_store = AppSettingsStore.in_memory()
    tab = ImageGenTab(fake_engine, {"models": [], "text_encoders": [], "vaes": []}, settings_store)

    # Sub-256px steps and resolutions exist, and GPU defaults remain unchanged
    for sz in (64, 96, 128, 192, 640):
        assert sz in tab._SIZE_STEPS
        assert _find_combo_data(tab.combo_res, (sz, sz)) >= 0
    assert tab.combo_res.currentData() == (768, 768)
    assert tab.spin_steps.value() == 24

    # Moving slider_size to 640 updates combo_res to 640 x 640
    idx_640 = tab._SIZE_STEPS.index(640)
    tab.slider_size.setValue(idx_640)
    assert tab.combo_res.currentData() == (640, 640)
    assert tab.lbl_size_val.text() == "Size: 640"

    # GPU model load leaves defaults untouched
    tab.on_model_loaded({"model_id": "gpu-model", "cpu_decode_default": False})
    assert tab.combo_res.currentData() == (640, 640)
    assert tab.spin_steps.value() == 24
    assert tab.combo_decoder.currentData() == "latent_rgb"

    # CPU-only model load auto-selects tiny resolution, low steps, and tiny_cpu decoder
    tab.on_model_loaded({"model_id": "cpu-model", "cpu_decode_default": True})
    assert tab.combo_res.currentData() == (128, 128)
    assert tab.spin_steps.value() == 6
    assert tab.combo_decoder.currentData() == "tiny_cpu"
    assert tab.combo_fast_dec.currentData() == "tiny_cpu"

    # Clicking Draft workflow preset on CPU-only host preserves tiny_cpu instead of switching to latent_rgb
    tab.apply_preset_index(0)  # Draft
    assert tab.combo_res.currentData() == (512, 512)
    assert tab.spin_steps.value() == 8
    assert tab.combo_decoder.currentData() == "tiny_cpu"
    assert tab.combo_fast_dec.currentData() == "tiny_cpu"

    # Tiny CPU 64px preset exists and selects 64x64 + tiny_cpu
    preset_labels = [lbl for lbl, _ in tab._WORKFLOW_PRESETS]
    assert any("Tiny CPU" in lbl for lbl in preset_labels)
    assert any("Micro CPU" in lbl for lbl in preset_labels)
    tiny_idx = next(i for i, (lbl, _) in enumerate(tab._WORKFLOW_PRESETS) if "Tiny CPU" in lbl)
    tab.apply_preset_index(tiny_idx)
    assert tab.combo_res.currentData() == (64, 64)
    assert tab.spin_steps.value() == 4
    assert tab.combo_decoder.currentData() == "tiny_cpu"

    # Saved per-model overrides take precedence over automatic CPU-tiny defaults
    settings_store.set_model_settings("saved-cpu-model", {"width": 512, "height": 512, "steps": 14, "decoder": "vae"})
    tab.combo_res.setCurrentIndex(_find_combo_data(tab.combo_res, (512, 512)))
    tab.spin_steps.setValue(14)
    tab.combo_decoder.setCurrentIndex(tab.combo_decoder.findData("vae"))
    tab.on_model_loaded({"model_id": "saved-cpu-model", "cpu_decode_default": True})
    assert tab.combo_res.currentData() == (512, 512)
    assert tab.spin_steps.value() == 14
    assert tab.combo_decoder.currentData() == "vae"


def test_video_and_comic_tabs_tiny_presets_and_cpu_defaults(qapp: QApplication) -> None:
    """VideoGenTab and ComicTab expose tiny options and apply CPU defaults without clobbering saved settings."""
    from tabs.settings_store import AppSettingsStore

    fake_engine = SimpleNamespace(capabilities={})
    vid_store = AppSettingsStore.in_memory()
    vid_tab = VideoGenTab(fake_engine, {"models": [], "text_encoders": [], "vaes": []}, vid_store)

    for res in ((128, 128), (128, 192), (192, 128), (256, 160), (256, 256)):
        assert _find_combo_data(vid_tab.combo_res, res) >= 0
    assert vid_tab.spin_frames.minimum() == 1
    # GPU defaults remain unchanged
    assert vid_tab.combo_res.currentData() == (832, 480)
    assert vid_tab.spin_frames.value() == 25
    assert vid_tab.spin_steps.value() == 24

    # CPU-only model load applies tiny video defaults
    vid_tab.on_model_loaded({"model_id": "wan-cpu", "cpu_decode_default": True})
    assert vid_tab.combo_res.currentData() == (128, 192)
    assert vid_tab.spin_frames.value() == 1
    assert vid_tab.spin_steps.value() == 6
    assert vid_tab.combo_decoder.currentData() == "tiny_cpu"

    # Saved per-model overrides take precedence on Video tab
    vid_store.set_model_settings("wan-saved", {"width": 640, "height": 384, "num_frames": 17, "steps": 12, "decoder": "vae"})
    vid_tab.combo_res.setCurrentIndex(_find_combo_data(vid_tab.combo_res, (640, 384)))
    vid_tab.spin_frames.setValue(17)
    vid_tab.spin_steps.setValue(12)
    vid_tab.combo_decoder.setCurrentIndex(vid_tab.combo_decoder.findData("vae"))
    vid_tab.on_model_loaded({"model_id": "wan-saved", "cpu_decode_default": True})
    assert vid_tab.combo_res.currentData() == (640, 384)
    assert vid_tab.spin_frames.value() == 17
    assert vid_tab.spin_steps.value() == 12
    assert vid_tab.combo_decoder.currentData() == "vae"

    # Comic tab
    comic_store = AppSettingsStore.in_memory()
    comic_tab = ComicTab(fake_engine, {"models": []}, comic_store)
    for res in ((128, 128), (192, 192), (256, 256)):
        assert _find_combo_data(comic_tab.combo_res, res) >= 0
    assert comic_tab.combo_count.findData(1) >= 0
    assert comic_tab.spin_steps.minimum() == 4
    # GPU defaults remain unchanged
    assert comic_tab.combo_res.currentData() == (512, 512)
    assert comic_tab.combo_count.currentData() == 4
    assert comic_tab.spin_steps.value() == 16

    # CPU-only model load applies tiny comic defaults (1 panel, 128x128, 4 steps)
    comic_tab.on_model_loaded({"model_id": "cosmos-cpu", "cpu_decode_default": True})
    assert comic_tab.combo_res.currentData() == (128, 128)
    assert comic_tab.combo_count.currentData() == 1
    assert comic_tab.spin_steps.value() == 4
    assert len(comic_tab._panel_edits) == 1
    assert len(comic_tab._tiles) == 1

    # Saved per-model overrides take precedence on Comic tab
    comic_store.set_model_settings("cosmos-saved", {"width": 512, "height": 512, "steps": 12, "panels": 2})
    comic_tab.combo_res.setCurrentIndex(_find_combo_data(comic_tab.combo_res, (512, 512)))
    comic_tab.spin_steps.setValue(12)
    comic_tab.combo_count.setCurrentIndex(comic_tab.combo_count.findData(2))
    comic_tab.on_model_loaded({"model_id": "cosmos-saved", "cpu_decode_default": True})
    assert comic_tab.combo_res.currentData() == (512, 512)
    assert comic_tab.spin_steps.value() == 12
    assert comic_tab.combo_count.currentData() == 2
