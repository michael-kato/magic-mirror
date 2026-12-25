"""Tests for native latent-space inpainting, capability reporting, and ImageGenTab mask gating."""
from __future__ import annotations

import os
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw
from PySide6.QtWidgets import QApplication

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from native_runtime import backend as backend_mod
from native_runtime.sampler import (
    _make_seeded_noise,
    build_flow_sigmas,
    sample_flow_streaming,
)
from native_runtime.tiny_cpu_decode import TieredTinyCPUDecoder
from tabs.common import MAGIC_MIRROR_STYLE
from tabs.image_tab import ImageGenTab


class _TargetDiT:
    """Deterministic toy DiT whose flow velocity drives x toward a constant target_x0."""

    def __init__(self, target_x0: float = 3.5, *, with_liteca_attrs: bool = False) -> None:
        self.target_x0 = float(target_x0)
        self.cache_flags: list[bool] = []
        if with_liteca_attrs:
            self.t_embedder = object()
            self.blocks = [object()]

    def __call__(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        cond: torch.Tensor,
        *,
        cache_state: Any = None,
        use_cache: bool = False,
        step_idx: int | None = None,
        record_anchor: bool = False,
    ) -> torch.Tensor:
        self.cache_flags.append(bool(use_cache))
        # In CONST flow matching: x0 = x - sigma * v  =>  v = (x - target_x0) / sigma
        sigma = t.view(-1, 1, 1, 1, 1).clamp(min=1e-4)
        return (x.float() - self.target_x0) / sigma


@pytest.mark.parametrize("sampler_name", ["euler", "euler_a", "dpmpp_2m", "er_sde", "ddim"])
def test_sample_flow_streaming_blends_unmasked_latents_for_all_samplers(sampler_name: str) -> None:
    width, height = 256, 256
    lh, lw = height // 8, width // 8
    steps = 5
    seeds = [42]
    dit = _TargetDiT(target_x0=4.0)
    cond_pos = torch.zeros((1, 4, 8), dtype=torch.float32)
    cond_neg = torch.zeros((1, 4, 8), dtype=torch.float32)
    cancel = threading.Event()

    # Distinct constant base latent (-2.0) vs DiT target (+4.0)
    base_latent = torch.full((1, 16, 1, lh, lw), -2.0, dtype=torch.float32)
    # Left half kept (0.0), right half inpainted (1.0)
    latent_mask = torch.zeros((1, 1, 1, lh, lw), dtype=torch.float32)
    latent_mask[:, :, :, :, lw // 2 :] = 1.0

    # Expected initial noise for seed 42
    init_noise = _make_seeded_noise((1, 16, 1, lh, lw), seeds, offset=0)
    schedule = "karras" if sampler_name == "dpmpp_2m" else "simple"
    sigmas = build_flow_sigmas(steps, shift=3.0, schedule=schedule)

    previews: list[tuple[float, str, torch.Tensor]] = []
    crisp_previews: list[tuple[float, str, torch.Tensor]] = []

    def _emit_prev(lat: torch.Tensor, step_num: float, stage: str, _w: int, _h: int) -> None:
        previews.append((step_num, stage, lat.detach().clone()))

    def _emit_crisp(lat: torch.Tensor, step_num: float, stage: str, _w: int, _h: int) -> None:
        crisp_previews.append((step_num, stage, lat.detach().clone()))

    # 1) Test xt previews + half-step cfg½ previews
    final_lat = sample_flow_streaming(
        dit=dit,
        cond_pos=cond_pos,
        cond_neg=cond_neg,
        seeds=seeds,
        width=width,
        height=height,
        steps=steps,
        cfg=3.0,
        sampler_name=sampler_name,
        half_step_cfg=True,
        preview_stage="xt",
        step_delay_ms=0,
        device=torch.device("cpu"),
        dtype=torch.float32,
        cancel_event=cancel,
        emit_preview=_emit_prev,
        emit_crisp_stage=None,
        base_latent_in=base_latent,
        denoise_strength=1.0,
        latent_mask=latent_mask,
    )

    # Final output: unmasked half == lat0 (-2.0), masked half updated toward +4.0
    torch.testing.assert_close(final_lat[:, :, :, :, : lw // 2], base_latent[:, :, :, :, : lw // 2], atol=1e-5, rtol=1e-5)
    assert float(final_lat[:, :, :, :, lw // 2 :].mean()) > 2.5

    # Half-step cfg½ previews: unmasked half == lat0
    cfg_half_previews = [p for p in previews if p[1] == "cfg½"]
    assert len(cfg_half_previews) == steps
    for _step_num, _stage, lat in cfg_half_previews:
        torch.testing.assert_close(lat[:, :, :, :, : lw // 2], base_latent[:, :, :, :, : lw // 2], atol=1e-5, rtol=1e-5)

    # Intermediate xt previews: unmasked half == sigma_next * init_noise + (1 - sigma_next) * lat0
    xt_previews = [p for p in previews if p[1] == "xt"]
    assert len(xt_previews) == steps - 1
    for step_num, _stage, lat in xt_previews:
        sigma_next = float(sigmas[int(step_num)])
        expected_unmasked = sigma_next * init_noise[:, :, :, :, : lw // 2] + (1.0 - sigma_next) * base_latent[:, :, :, :, : lw // 2]
        torch.testing.assert_close(lat[:, :, :, :, : lw // 2], expected_unmasked, atol=1e-5, rtol=1e-5)

    # 2) Test x0 previews + crisp previews (>= 512px)
    previews.clear()
    crisp_previews.clear()
    width_512, height_512 = 512, 512
    lh5, lw5 = height_512 // 8, width_512 // 8
    base_512 = torch.full((1, 16, 1, lh5, lw5), -1.5, dtype=torch.float32)
    mask_512 = torch.zeros((1, 1, 1, lh5, lw5), dtype=torch.float32)
    mask_512[:, :, :, :, lw5 // 2 :] = 1.0

    final_512 = sample_flow_streaming(
        dit=dit,
        cond_pos=cond_pos,
        cond_neg=cond_neg,
        seeds=seeds,
        width=width_512,
        height=height_512,
        steps=3,
        cfg=1.0,
        sampler_name=sampler_name,
        half_step_cfg=False,
        preview_stage="x0",
        step_delay_ms=0,
        device=torch.device("cpu"),
        dtype=torch.float32,
        cancel_event=cancel,
        emit_preview=_emit_prev,
        emit_crisp_stage=_emit_crisp,
        base_latent_in=base_512,
        denoise_strength=1.0,
        latent_mask=mask_512,
    )
    assert len(crisp_previews) == 2
    for _step_num, _stage, lat in crisp_previews:
        torch.testing.assert_close(lat[:, :, :, :, : lw5 // 2], base_512[:, :, :, :, : lw5 // 2], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(final_512[:, :, :, :, : lw5 // 2], base_512[:, :, :, :, : lw5 // 2], atol=1e-5, rtol=1e-5)


def test_sample_flow_streaming_preserves_unmasked_behavior_and_bypasses_liteca() -> None:
    width, height = 256, 256
    lh, lw = height // 8, width // 8
    cond = torch.zeros((1, 4, 8), dtype=torch.float32)
    cancel = threading.Event()
    noop = lambda *_a, **_k: None

    # txt2img (base_latent_in=None) must ignore latent_mask and stay identical
    mask = torch.zeros((1, 1, 1, lh, lw), dtype=torch.float32)
    out_txt_no_mask = sample_flow_streaming(
        dit=_TargetDiT(2.0),
        cond_pos=cond,
        cond_neg=cond,
        seeds=[7],
        width=width,
        height=height,
        steps=3,
        cfg=1.0,
        sampler_name="euler",
        half_step_cfg=False,
        preview_stage="x0",
        step_delay_ms=0,
        device=torch.device("cpu"),
        dtype=torch.float32,
        cancel_event=cancel,
        emit_preview=noop,
        base_latent_in=None,
        latent_mask=None,
    )
    out_txt_with_mask = sample_flow_streaming(
        dit=_TargetDiT(2.0),
        cond_pos=cond,
        cond_neg=cond,
        seeds=[7],
        width=width,
        height=height,
        steps=3,
        cfg=1.0,
        sampler_name="euler",
        half_step_cfg=False,
        preview_stage="x0",
        step_delay_ms=0,
        device=torch.device("cpu"),
        dtype=torch.float32,
        cancel_event=cancel,
        emit_preview=noop,
        base_latent_in=None,
        latent_mask=mask,
    )
    torch.testing.assert_close(out_txt_no_mask, out_txt_with_mask, atol=0.0, rtol=0.0)

    # LiteCa must be bypassed when latent_mask is active
    dit_lc = _TargetDiT(2.0, with_liteca_attrs=True)
    base = torch.zeros((1, 16, 1, lh, lw), dtype=torch.float32)
    with patch("native_runtime.sampler.LiteCaSchedule.from_dit", side_effect=AssertionError("LiteCa must not run during inpainting")):
        sample_flow_streaming(
            dit=dit_lc,
            cond_pos=cond,
            cond_neg=cond,
            seeds=[7],
            width=width,
            height=height,
            steps=4,
            cfg=1.0,
            sampler_name="euler",
            half_step_cfg=False,
            preview_stage="x0",
            step_delay_ms=0,
            device=torch.device("cpu"),
            dtype=torch.float32,
            cancel_event=cancel,
            emit_preview=noop,
            use_teacache=True,
            liteca_mode="aggressive",
            base_latent_in=base,
            latent_mask=mask,
        )
    assert dit_lc.cache_flags and all(flag is False for flag in dit_lc.cache_flags)


class _DummyLatentFmt:
    def process_in(self, z: torch.Tensor) -> torch.Tensor:
        return z

    def process_out(self, z: torch.Tensor) -> torch.Tensor:
        return z


class _DummyVAE:
    def encode(self, img_t: torch.Tensor) -> torch.Tensor:
        b, _c, t, h, w = img_t.shape
        return torch.full((b, 16, t, h // 8, w // 8), -0.5, dtype=torch.float32)

    def decode_2d(self, lat: torch.Tensor) -> torch.Tensor:
        b, _c, h, w = lat.shape
        return torch.zeros((b, 3, h * 8, w * 8), dtype=torch.float32)


class _DummyFacade:
    def __init__(self, *, cpu_decode_default: bool) -> None:
        self.is_wan22_video = False
        self.device = torch.device("cpu")
        self.dtype = torch.float32
        self.dit = _TargetDiT(1.0)
        self.text_encoder = object()
        self.vae = _DummyVAE()
        self.tae = None
        self.tae_path = None
        self.latent_fmt = _DummyLatentFmt()
        self.cpu_decode_default = cpu_decode_default
        self.cpu_decoder = TieredTinyCPUDecoder(family="wan21", tier="micro", lazy_tae=True)

    def encode_prompt_cached(self, _prompt: str) -> torch.Tensor:
        return torch.zeros((1, 4, 8), dtype=torch.float32)

    def _move_only(self, _name: str) -> None:
        pass

    def _module_on_gpu(self, _mod: Any) -> bool:
        return False

    def ensure_vae_loaded(self, emit: Any = None) -> Any:
        return self.vae


@pytest.mark.parametrize("preview_decoder", ["vae", "tiny_cpu"])
def test_run_native_stream_converts_and_forwards_mask_pil(preview_decoder: str) -> None:
    facade = _DummyFacade(cpu_decode_default=(preview_decoder == "tiny_cpu"))
    req = SimpleNamespace(
        run_id="r1",
        steps=3,
        guidance_scale=1.0,
        scheduler="euler",
        negative_prompt="",
        strength=0.8,
        preview_decoder=preview_decoder,
        preview_stage="x0",
        step_delay_ms=0,
        half_step_cfg=False,
        teacache=False,
        liteca_mode="off",
        crisp_stages=False,
    )
    input_pil = Image.new("RGB", (256, 256), (40, 80, 120))
    # Mask: left half 0 (keep), right half 255 (inpaint)
    mask_pil = Image.new("L", (256, 256), 0)
    ImageDraw.Draw(mask_pil).rectangle([128, 0, 255, 255], fill=255)

    captured: dict[str, Any] = {}

    def _spy_sampler(**kwargs: Any) -> torch.Tensor:
        captured.update(kwargs)
        return sample_flow_streaming(**kwargs)

    with patch.object(backend_mod, "sample_flow_streaming", side_effect=_spy_sampler):
        pils, steps = backend_mod.run_native_stream(
            facade=facade,  # type: ignore[arg-type]
            caps={},
            req=req,
            prompts=["a red apple"],
            labels=["Seed 1"],
            seeds=[1],
            width=256,
            height=256,
            input_pil=input_pil,
            mask_pil=mask_pil,
            cancel_event=threading.Event(),
            emit=lambda _ev: None,
        )

    assert steps == 3
    assert len(pils) == 1
    lm = captured["latent_mask"]
    assert isinstance(lm, torch.Tensor)
    assert lm.dtype == torch.float32
    assert tuple(lm.shape) == (1, 1, 1, 32, 32)
    assert float(lm.min()) >= 0.0 and float(lm.max()) <= 1.0
    assert float(lm[:, :, :, :, :14].max()) == 0.0
    assert float(lm[:, :, :, :, 18:].min()) == 1.0

    # When input_pil is None (txt2img), latent_mask must stay None even if mask_pil is supplied
    captured.clear()
    with patch.object(backend_mod, "sample_flow_streaming", side_effect=_spy_sampler):
        backend_mod.run_native_stream(
            facade=facade,  # type: ignore[arg-type]
            caps={},
            req=req,
            prompts=["a red apple"],
            labels=["Seed 1"],
            seeds=[1],
            width=256,
            height=256,
            input_pil=None,
            mask_pil=mask_pil,
            cancel_event=threading.Event(),
            emit=lambda _ev: None,
        )
    assert captured["latent_mask"] is None


def test_load_native_local_model_capabilities_for_cosmos_vs_wan22(tmp_path: Path) -> None:
    cosmos_ckpt = tmp_path / "cosmos_predict2_2b_image.safetensors"
    cosmos_ckpt.write_bytes(b"")
    te_qwen = tmp_path / "qwen_3_06b_base.safetensors"
    te_qwen.write_bytes(b"")

    wan_ckpt = tmp_path / "wan2.2_ti2v_5b.gguf"
    wan_ckpt.write_bytes(b"")
    te_umt5 = tmp_path / "umt5_xxl_fp8.safetensors"
    te_umt5.write_bytes(b"")

    with (
        patch.object(backend_mod, "assert_memory_safe"),
        patch.object(backend_mod, "should_use_tiny_cpu_decode", return_value=True),
        patch.object(backend_mod, "load_cosmos_image_dit", return_value=object()),
        patch.object(backend_mod, "load_qwen3_encoder", return_value=object()),
        patch.object(backend_mod, "classify_local_model", return_value={"family": "cosmos_image", "default_size": 768}),
    ):
        _facade, cosmos_caps = backend_mod.load_native_local_model(
            str(cosmos_ckpt),
            text_encoder_path=str(te_qwen),
        )
    assert cosmos_caps["supports_mask"] is True
    assert "mask" in cosmos_caps["call_params"]

    with (
        patch.object(backend_mod, "assert_memory_safe"),
        patch.object(backend_mod, "should_use_tiny_cpu_decode", return_value=True),
        patch.object(backend_mod, "load_wan22_ti2v_dit", return_value=object()),
        patch.object(backend_mod, "load_umt5_xxl", return_value=object()),
        patch.object(backend_mod, "classify_local_model", return_value={"family": "wan22_video", "default_size": 768}),
    ):
        _facade, wan_caps = backend_mod.load_native_local_model(
            str(wan_ckpt),
            text_encoder_path=str(te_umt5),
        )
    assert wan_caps["supports_mask"] is False
    assert "mask" not in wan_caps["call_params"]


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    app.setStyleSheet(MAGIC_MIRROR_STYLE)
    return app


def _flush(qapp: QApplication, rounds: int = 3) -> None:
    for _ in range(rounds):
        qapp.sendPostedEvents()
        qapp.processEvents()


def test_image_tab_capability_gating_and_drawer_toggle_sync(qapp: QApplication) -> None:
    tab = ImageGenTab(engine=None, local_assets={}, model_settings={}, save_settings_cb=lambda: None)
    tab.resize(1100, 720)
    tab.show()
    _flush(qapp)

    try:
        # Prepare a reference image with a painted mask stroke
        img = Image.new("RGB", (256, 256), (50, 100, 150))
        tab._input_pil = img
        tab.mask_canvas.set_image(img)
        assert tab.mask_canvas.mask_pil is not None
        ImageDraw.Draw(tab.mask_canvas.mask_pil).rectangle([64, 64, 192, 192], fill=255)
        tab.mask_canvas._mask_dirty = True
        assert tab.mask_canvas.get_mask_pil() is not None

        # 1) Open mask painter via btn_inpaint_mask
        tab.btn_inpaint_mask.click()
        _flush(qapp)
        assert tab.btn_inpaint_mask.isChecked() is True
        assert tab.drawer.isVisible() is True
        assert tab.mask_panel.isVisible() is True

        # 2) Collapse drawer via btn_more -> btn_inpaint_mask must uncheck & mask_panel hide
        tab.btn_more.click()
        _flush(qapp)
        assert tab.drawer.isVisible() is False
        assert tab.btn_inpaint_mask.isChecked() is False
        assert tab.mask_panel.isHidden() is True

        # 3) One click on btn_inpaint_mask must immediately reopen drawer & mask_panel
        tab.btn_inpaint_mask.click()
        _flush(qapp)
        assert tab.btn_inpaint_mask.isChecked() is True
        assert tab.drawer.isVisible() is True
        assert tab.mask_panel.isVisible() is True

        # 4) Load a model with supports_mask=False
        tab.btn_paint_mask.setChecked(True)
        tab.on_model_loaded({"capabilities": {"supports_mask": False}, "cpu_decode_default": False})
        _flush(qapp)

        assert tab.btn_inpaint_mask.isEnabled() is False
        assert tab.btn_inpaint_mask.isChecked() is False
        assert tab.mask_panel.isHidden() is True
        assert "not support inpainting" in tab.btn_inpaint_mask.toolTip().lower()
        for ctrl in (tab.btn_paint_mask, tab.btn_clear_mask, tab.mask_canvas, tab.slider_mask_brush):
            assert ctrl.isEnabled() is False
        assert tab.mask_canvas.paint_enabled is False

        # Request kwargs must omit mask_image_pil even though strokes are present
        req_kwargs = tab._build_req_kwargs()
        assert req_kwargs["mask_image_pil"] is None

        # 5) Switch back to a model with supports_mask=True
        tab.on_model_loaded({"capabilities": {"supports_mask": True}, "cpu_decode_default": False})
        _flush(qapp)

        assert tab.btn_inpaint_mask.isEnabled() is True
        assert tab.btn_inpaint_mask.toolTip() == ImageGenTab._MASK_TOOLTIP_ENABLED
        for ctrl in (tab.btn_paint_mask, tab.btn_clear_mask, tab.mask_canvas, tab.slider_mask_brush):
            assert ctrl.isEnabled() is True
        req_kwargs_supported = tab._build_req_kwargs()
        assert req_kwargs_supported["mask_image_pil"] is not None
    finally:
        tab.close()
        _flush(qapp)
