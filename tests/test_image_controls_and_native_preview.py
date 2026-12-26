"""Regression tests for ImageGenTab control sync and native runtime preview decoder/stage handling."""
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
from PIL import Image
from PySide6.QtWidgets import QApplication

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from native_runtime import backend as backend_mod
from native_runtime import wan_vae as wan_vae_mod
from native_runtime.sampler import sample_flow_streaming
from native_runtime.tiny_cpu_decode import TieredTinyCPUDecoder
from tabs.image_tab import ImageGenTab


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _make_image_tab(qapp: QApplication) -> ImageGenTab:
    tab = ImageGenTab(
        engine=SimpleNamespace(),
        local_assets={},
        model_settings={},
        save_settings_cb=lambda: None,
    )
    return tab


def test_image_tab_startup_size_and_decoder_options(qapp: QApplication) -> None:
    tab = _make_image_tab(qapp)
    try:
        # Startup defaults: slider_size, lbl_size_val, and combo_res all agree on 768x768
        assert tab._SIZE_STEPS[tab.slider_size.value()] == 768
        assert tab.lbl_size_val.text() == "Size: 768"
        assert tab.combo_res.currentData() == (768, 768)

        # (640, 640) is present in combo_res
        res_values = [tab.combo_res.itemData(i) for i in range(tab.combo_res.count())]
        assert (640, 640) in res_values

        # Both decoder dropdowns expose the exact same four options
        fast_decs = [tab.combo_fast_dec.itemData(i) for i in range(tab.combo_fast_dec.count())]
        drawer_decs = [tab.combo_decoder.itemData(i) for i in range(tab.combo_decoder.count())]
        assert fast_decs == ["latent_rgb", "tiny_cpu", "taesd", "vae"]
        assert drawer_decs == ["latent_rgb", "tiny_cpu", "taesd", "vae"]
    finally:
        tab.close()


def test_slider_size_syncs_combo_res_across_all_steps(qapp: QApplication) -> None:
    tab = _make_image_tab(qapp)
    try:
        res_signals = 0

        def _count_res(_idx: int) -> None:
            nonlocal res_signals
            res_signals += 1

        tab.combo_res.currentIndexChanged.connect(_count_res)
        for idx, sz in enumerate(tab._SIZE_STEPS):
            tab.slider_size.setValue(idx)
            assert tab.lbl_size_val.text() == f"Size: {sz}"
            assert tab.combo_res.currentData() == (sz, sz)
        # Programmatic updates to combo_res from slider_size must block feedback signals
        assert res_signals == 0
    finally:
        tab.close()


def test_combo_res_syncs_label_and_slider_without_signal_loops(qapp: QApplication) -> None:
    tab = _make_image_tab(qapp)
    try:
        slider_signals = 0

        def _count_slider(_val: int) -> None:
            nonlocal slider_signals
            slider_signals += 1

        tab.slider_size.valueChanged.connect(_count_slider)

        for i in range(tab.combo_res.count()):
            tab.combo_res.setCurrentIndex(i)
            w, h = tab.combo_res.itemData(i)
            expected_label = f"Size: {w}" if w == h else f"Size: {w}×{h}"
            expected_idx = min(range(len(tab._SIZE_STEPS)), key=lambda j: abs(tab._SIZE_STEPS[j] - max(w, h)))
            assert tab.combo_res.currentData() == (w, h)
            assert tab.lbl_size_val.text() == expected_label
            assert tab.slider_size.value() == expected_idx

        # Widescreen preset specifically: 832x480 -> nearest step 768 (index 3), exact label
        idx_wide = next(
            (i for i in range(tab.combo_res.count()) if tab.combo_res.itemData(i) == (832, 480)),
            -1,
        )
        assert idx_wide >= 0
        tab.combo_res.setCurrentIndex(idx_wide)
        assert tab.combo_res.currentData() == (832, 480)
        assert tab.lbl_size_val.text() == "Size: 832×480"
        assert tab._SIZE_STEPS[tab.slider_size.value()] == 768

        # Programmatic updates to slider_size from combo_res must block feedback signals
        assert slider_signals == 0
    finally:
        tab.close()


def test_decoder_dropdowns_stay_bidirectionally_synced(qapp: QApplication) -> None:
    tab = _make_image_tab(qapp)
    try:
        for dec in ("tiny_cpu", "taesd", "vae", "latent_rgb"):
            idx = tab.combo_fast_dec.findData(dec)
            assert idx >= 0
            tab.combo_fast_dec.setCurrentIndex(idx)
            assert tab.combo_decoder.currentData() == dec

        for dec in ("vae", "taesd", "tiny_cpu", "latent_rgb"):
            idx = tab.combo_decoder.findData(dec)
            assert idx >= 0
            tab.combo_decoder.setCurrentIndex(idx)
            assert tab.combo_fast_dec.currentData() == dec

        # Applying widescreen + taesd via _apply_settings_dict preserves both without feedback overwrite
        tab._apply_settings_dict({"width": 832, "height": 480, "decoder": "taesd"})
        assert tab.combo_res.currentData() == (832, 480)
        assert tab.lbl_size_val.text() == "Size: 832×480"
        assert tab.combo_decoder.currentData() == "taesd"
        assert tab.combo_fast_dec.currentData() == "taesd"
    finally:
        tab.close()


class _FakeTAE:
    def __init__(self) -> None:
        self.calls = 0

    def decode_to_uint8_gpu(self, lat: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        b = lat.shape[0]
        return torch.zeros((b, 64, 64, 3), dtype=torch.uint8)


class _FakeVAE:
    def __init__(self) -> None:
        self.calls = 0

    def decode_2d(self, z: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        b = z.shape[0]
        return torch.zeros((b, 3, 64, 64), dtype=torch.float32)


def _make_stub_facade(*, with_tae: bool = True, with_vae: bool = True, cpu_default: bool = False) -> SimpleNamespace:
    return SimpleNamespace(
        is_wan22_video=False,
        is_video_model=False,
        device=torch.device("cpu"),
        dtype=torch.float32,
        dit=torch.nn.Identity(),
        text_encoder=torch.nn.Identity(),
        vae=_FakeVAE() if with_vae else None,
        tae=_FakeTAE() if with_tae else None,
        tae_path=None,
        cpu_decode_default=cpu_default,
        cpu_decoder=TieredTinyCPUDecoder(family="wan21", tier="micro"),
        latent_fmt=SimpleNamespace(process_in=lambda x: x, process_out=lambda x: x),
        encode_prompt_cached=lambda _p: torch.zeros((1, 4, 8), dtype=torch.float32),
        _move_only=lambda _k: None,
        _module_on_gpu=lambda _m: False,
    )


def _make_native_req(preview_decoder: str, *, crisp_stages: bool = True, preview_stage: str = "x0") -> SimpleNamespace:
    return SimpleNamespace(
        run_id=f"test-{preview_decoder}",
        steps=2,
        guidance_scale=4.0,
        scheduler="euler",
        negative_prompt="",
        half_step_cfg=False,
        teacache=False,
        liteca_mode="off",
        crisp_stages=crisp_stages,
        preview_stage=preview_stage,
        preview_decoder=preview_decoder,
        step_delay_ms=0,
        strength=0.75,
    )


@pytest.mark.parametrize(
    ("preview_decoder", "expected_prefix"),
    [
        ("latent_rgb", "latent_rgb"),
        ("tiny_cpu", "tiny_cpu_"),
        ("taesd", "taew21"),
        ("vae", "vae"),
    ],
)
def test_run_native_stream_dispatches_all_preview_decoders(
    monkeypatch: pytest.MonkeyPatch, preview_decoder: str, expected_prefix: str
) -> None:
    monkeypatch.delenv("MAGIC_MIRROR_CPU_DECODE", raising=False)
    facade = _make_stub_facade(with_tae=True, with_vae=True, cpu_default=False)

    def _fake_sampler(**kwargs: Any) -> torch.Tensor:
        lat = torch.randn((1, 16, 1, 32, 32), dtype=torch.float32)
        kwargs["emit_preview"](lat, 0, "noise", 512, 512)
        assert kwargs["emit_crisp_stage"] is not None
        kwargs["emit_crisp_stage"](lat, 1, "stage", 512, 512)
        return lat

    events: list[dict[str, Any]] = []
    req = _make_native_req(preview_decoder, crisp_stages=True)
    with patch.object(backend_mod, "sample_flow_streaming", side_effect=_fake_sampler):
        pils, steps_done = backend_mod.run_native_stream(
            facade=facade,  # type: ignore[arg-type]
            caps={},
            req=req,
            prompts=["sunset"],
            labels=["Seed 1"],
            seeds=[1],
            width=512,
            height=512,
            input_pil=None,
            mask_pil=None,
            cancel_event=threading.Event(),
            emit=events.append,
        )

    assert steps_done == 2
    assert len(pils) == 1
    assert len(events) == 2
    for ev in events:
        assert ev["type"] == "step"
        assert str(ev["decoder"]).startswith(expected_prefix), f"Expected {expected_prefix}*, got {ev['decoder']}"


def test_run_native_stream_taesd_falls_back_to_latent_rgb_without_tae(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MAGIC_MIRROR_CPU_DECODE", raising=False)
    facade = _make_stub_facade(with_tae=False, with_vae=True, cpu_default=False)

    def _fake_sampler(**kwargs: Any) -> torch.Tensor:
        lat = torch.randn((1, 16, 1, 32, 32), dtype=torch.float32)
        kwargs["emit_preview"](lat, 0, "noise", 512, 512)
        kwargs["emit_crisp_stage"](lat, 1, "stage", 512, 512)
        return lat

    events: list[dict[str, Any]] = []
    req = _make_native_req("taesd", crisp_stages=True)
    with patch.object(backend_mod, "sample_flow_streaming", side_effect=_fake_sampler):
        backend_mod.run_native_stream(
            facade=facade,  # type: ignore[arg-type]
            caps={},
            req=req,
            prompts=["sunset"],
            labels=["Seed 1"],
            seeds=[1],
            width=512,
            height=512,
            input_pil=None,
            mask_pil=None,
            cancel_event=threading.Event(),
            emit=events.append,
        )

    assert len(events) == 2
    assert all(ev["decoder"] == "latent_rgb" for ev in events)


def test_run_native_stream_preserves_gpu_less_tiny_cpu_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MAGIC_MIRROR_CPU_DECODE", raising=False)
    facade = _make_stub_facade(with_tae=False, with_vae=False, cpu_default=True)

    def _fake_sampler(**kwargs: Any) -> torch.Tensor:
        lat = torch.randn((1, 16, 1, 32, 32), dtype=torch.float32)
        kwargs["emit_preview"](lat, 0, "noise", 512, 512)
        kwargs["emit_crisp_stage"](lat, 1, "stage", 512, 512)
        return lat

    events: list[dict[str, Any]] = []
    req = _make_native_req("latent_rgb", crisp_stages=True)
    with patch.object(backend_mod, "sample_flow_streaming", side_effect=_fake_sampler):
        backend_mod.run_native_stream(
            facade=facade,  # type: ignore[arg-type]
            caps={},
            req=req,
            prompts=["sunset"],
            labels=["Seed 1"],
            seeds=[1],
            width=512,
            height=512,
            input_pil=None,
            mask_pil=None,
            cancel_event=threading.Event(),
            emit=events.append,
        )

    assert len(events) == 2
    assert all(str(ev["decoder"]).startswith("tiny_cpu_") for ev in events)


def test_sample_flow_streaming_xt_passes_noisy_x_at_512px_and_larger() -> None:
    """When preview_stage='xt', emit_crisp_stage at >=512px must receive noisy x, not denoised x0."""

    class _ConstVelocityDiT(torch.nn.Module):
        def forward(self, x: torch.Tensor, t: torch.Tensor, cond: torch.Tensor, **_kwargs: Any) -> torch.Tensor:
            # Constant velocity v = 1.0 makes denoised (x - sigma) clearly distinct from stepped x
            return torch.ones_like(x)

    dit = _ConstVelocityDiT()
    cond = torch.zeros((1, 4, 8), dtype=torch.float32)

    crisp_x0: list[tuple[torch.Tensor, str]] = []
    crisp_xt: list[tuple[torch.Tensor, str]] = []
    preview_xt_small: list[tuple[torch.Tensor, str]] = []

    sample_flow_streaming(
        dit=dit,
        cond_pos=cond,
        cond_neg=cond,
        seeds=[42],
        width=512,
        height=512,
        steps=3,
        cfg=1.0,
        sampler_name="euler",
        half_step_cfg=False,
        preview_stage="x0",
        step_delay_ms=0,
        device=torch.device("cpu"),
        dtype=torch.float32,
        cancel_event=threading.Event(),
        emit_preview=lambda *_a: None,
        emit_crisp_stage=lambda lat, _step, stage, _w, _h: crisp_x0.append((lat.detach().clone(), stage)),
        has_fast_tae=True,
    )

    sample_flow_streaming(
        dit=dit,
        cond_pos=cond,
        cond_neg=cond,
        seeds=[42],
        width=512,
        height=512,
        steps=3,
        cfg=1.0,
        sampler_name="euler",
        half_step_cfg=False,
        preview_stage="xt",
        step_delay_ms=0,
        device=torch.device("cpu"),
        dtype=torch.float32,
        cancel_event=threading.Event(),
        emit_preview=lambda *_a: None,
        emit_crisp_stage=lambda lat, _step, stage, _w, _h: crisp_xt.append((lat.detach().clone(), stage)),
        has_fast_tae=True,
    )

    assert len(crisp_x0) == 2
    assert len(crisp_xt) == 2
    for (lat_x0, st_x0), (lat_xt, st_xt) in zip(crisp_x0, crisp_xt, strict=True):
        assert "x0" in st_x0
        assert "xt" in st_xt
        # For constant v=1, denoised = x_prev - sigma, while stepped x = x_prev + (sigma_next - sigma);
        # they differ by sigma_next > 0 on every intermediate step!
        assert not torch.allclose(lat_x0, lat_xt), "preview_stage='xt' must pass noisy x, not denoised x0"

    # Also verify <512px uses emit_preview with stage="xt"
    sample_flow_streaming(
        dit=dit,
        cond_pos=cond,
        cond_neg=cond,
        seeds=[42],
        width=256,
        height=256,
        steps=3,
        cfg=1.0,
        sampler_name="euler",
        half_step_cfg=False,
        preview_stage="xt",
        step_delay_ms=0,
        device=torch.device("cpu"),
        dtype=torch.float32,
        cancel_event=threading.Event(),
        emit_preview=lambda lat, step, stage, _w, _h: preview_xt_small.append((lat.detach().clone(), stage))
        if step > 0
        else None,
        emit_crisp_stage=lambda *_a: pytest.fail("emit_crisp_stage should not run below 512px"),
        has_fast_tae=True,
    )
    assert len(preview_xt_small) == 2
    assert all(stage == "xt" for _, stage in preview_xt_small)


@pytest.mark.parametrize(
    ("preview_decoder", "with_tae"),
    [
        ("latent_rgb", True),
        ("taesd", False),
        ("", False),
    ],
)
def test_run_native_stream_latent_rgb_and_no_tae_fallback_use_submit_gpu_uint8(
    monkeypatch: pytest.MonkeyPatch, preview_decoder: str, with_tae: bool
) -> None:
    """latent_rgb and no-TAE fallback must route through submit_gpu_uint8 without calling latent_to_rgb_pils."""
    monkeypatch.delenv("MAGIC_MIRROR_CPU_DECODE", raising=False)
    assert not hasattr(backend_mod, "latent_to_rgb_pils")

    facade = _make_stub_facade(with_tae=with_tae, with_vae=True, cpu_default=False)
    torch.manual_seed(7)
    fixed_lat = torch.randn((1, 16, 1, 32, 32), dtype=torch.float32)
    expected_rgb = wan_vae_mod.latent_to_rgb_uint8_gpu(fixed_lat, 512, 512, max_preview_side=256).numpy()

    def _fake_sampler(**kwargs: Any) -> torch.Tensor:
        kwargs["emit_preview"](fixed_lat, 0, "noise", 512, 512)
        assert kwargs["emit_crisp_stage"] is not None
        kwargs["emit_crisp_stage"](fixed_lat, 1, "stage", 512, 512)
        return fixed_lat

    gpu_submissions: list[tuple[torch.Tensor, dict[str, Any]]] = []
    pil_submissions: list[tuple[list[Image.Image], dict[str, Any]]] = []
    orig_submit_gpu = backend_mod._AsyncFramePresenter.submit_gpu_uint8
    orig_submit_pils = backend_mod._AsyncFramePresenter.submit_pils

    def _spy_submit_gpu(self: Any, u8_gpu: torch.Tensor, ev_meta: dict[str, Any]) -> None:
        gpu_submissions.append((u8_gpu, dict(ev_meta)))
        orig_submit_gpu(self, u8_gpu, ev_meta)

    def _spy_submit_pils(self: Any, pils: list[Image.Image], ev_meta: dict[str, Any]) -> None:
        pil_submissions.append((pils, dict(ev_meta)))
        orig_submit_pils(self, pils, ev_meta)

    events: list[dict[str, Any]] = []
    req = _make_native_req(preview_decoder, crisp_stages=True)
    with (
        patch.object(backend_mod, "sample_flow_streaming", side_effect=_fake_sampler),
        patch.object(
            wan_vae_mod,
            "latent_to_rgb_pils",
            side_effect=AssertionError("latent_to_rgb_pils must not be called in run_native_stream"),
        ),
        patch.object(backend_mod._AsyncFramePresenter, "submit_gpu_uint8", _spy_submit_gpu),
        patch.object(backend_mod._AsyncFramePresenter, "submit_pils", _spy_submit_pils),
    ):
        backend_mod.run_native_stream(
            facade=facade,  # type: ignore[arg-type]
            caps={},
            req=req,
            prompts=["sunset"],
            labels=["Seed 1"],
            seeds=[1],
            width=512,
            height=512,
            input_pil=None,
            mask_pil=None,
            cancel_event=threading.Event(),
            emit=events.append,
        )

    assert len(pil_submissions) == 0
    assert len(gpu_submissions) == 2
    for u8_gpu, ev_meta in gpu_submissions:
        assert isinstance(u8_gpu, torch.Tensor)
        assert u8_gpu.dtype == torch.uint8
        assert u8_gpu.is_contiguous()
        assert u8_gpu.shape == (1, 256, 256, 3)
        assert ev_meta["decoder"] == "latent_rgb"

    assert len(events) == 2
    for ev in events:
        assert ev["decoder"] == "latent_rgb"
        assert len(ev["pil_images"]) == 1
        np.testing.assert_array_equal(np.asarray(ev["pil_images"][0]), expected_rgb[0])


def test_run_native_stream_latent_rgb_cuda_non_blocking_async_presenter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CUDA latent_rgb previews must use pinned non_blocking=True copy and CUDA Event sync off the sampling thread."""
    monkeypatch.delenv("MAGIC_MIRROR_CPU_DECODE", raising=False)

    class _FakeDevice:
        def __init__(self, dev_type: str) -> None:
            self.type = dev_type

    class _FakeCudaTensor:
        def __init__(self, data: torch.Tensor) -> None:
            self._data = data.contiguous()
            self.device = _FakeDevice("cuda")
            self.shape = self._data.shape
            self.dtype = self._data.dtype

        def cpu(self) -> torch.Tensor:
            raise AssertionError("Synchronous .cpu() called on CUDA latent_rgb preview tensor!")

        def numpy(self) -> np.ndarray:
            raise AssertionError("Synchronous .numpy() called on CUDA latent_rgb preview tensor!")

    orig_torch_empty = torch.empty

    class _FakePinnedBuffer(torch.Tensor):
        @staticmethod
        def __new__(cls, shape: tuple[int, ...]) -> "_FakePinnedBuffer":
            obj = orig_torch_empty(shape, dtype=torch.uint8).as_subclass(cls)
            obj.copy_calls = []  # type: ignore[attr-defined]
            return obj

        def copy_(self, src: Any, non_blocking: bool = False) -> "_FakePinnedBuffer":  # type: ignore[override]
            self.copy_calls.append(non_blocking)  # type: ignore[attr-defined]
            if isinstance(src, _FakeCudaTensor):
                super().copy_(src._data, non_blocking=False)
            else:
                super().copy_(src, non_blocking=non_blocking)
            return self

    event_log: list[tuple[str, int]] = []

    class _FakeCudaEvent:
        def record(self) -> None:
            event_log.append(("record", threading.get_ident()))

        def synchronize(self) -> None:
            event_log.append(("synchronize", threading.get_ident()))

    created_bufs: list[_FakePinnedBuffer] = []

    def _fake_empty(shape: tuple[int, ...], *, dtype: Any = None, pin_memory: bool = False) -> _FakePinnedBuffer:
        assert dtype == torch.uint8
        assert pin_memory is True
        buf = _FakePinnedBuffer(shape)
        created_bufs.append(buf)
        return buf

    class _TinyDiT(torch.nn.Module):
        def forward(self, x: torch.Tensor, t: torch.Tensor, cond: torch.Tensor, **_kwargs: Any) -> torch.Tensor:
            return x * 0.05

    facade = _make_stub_facade(with_tae=False, with_vae=True, cpu_default=False)
    facade.dit = _TinyDiT()
    req = _make_native_req("latent_rgb", crisp_stages=True)
    req.steps = 3
    req.half_step_cfg = True

    orig_u8 = backend_mod.latent_to_rgb_uint8_gpu

    def _fake_latent_u8(*args: Any, **kwargs: Any) -> _FakeCudaTensor:
        return _FakeCudaTensor(orig_u8(*args, **kwargs))

    emitted: list[dict[str, Any]] = []
    emit_tids: list[int] = []

    def _emit(ev: dict[str, Any]) -> None:
        emit_tids.append(threading.get_ident())
        emitted.append(ev)

    sampling_tid = threading.get_ident()
    with (
        patch.object(backend_mod, "latent_to_rgb_uint8_gpu", side_effect=_fake_latent_u8),
        patch.object(backend_mod.torch, "empty", side_effect=_fake_empty),
        patch.object(backend_mod.torch.cuda, "Event", side_effect=_FakeCudaEvent),
    ):
        pils, steps_done = backend_mod.run_native_stream(
            facade=facade,  # type: ignore[arg-type]
            caps={},
            req=req,
            prompts=["sunset"],
            labels=["Seed 1"],
            seeds=[11],
            width=512,
            height=512,
            input_pil=None,
            mask_pil=None,
            cancel_event=threading.Event(),
            emit=_emit,
        )

    assert steps_done == 3
    assert len(pils) == 1
    assert len(emitted) >= 3  # noise + intermediate steps / half-steps

    # All emit() calls ran off the sampling thread
    assert all(tid != sampling_tid for tid in emit_tids)

    # All CUDA D2H copies used pinned buffers with non_blocking=True
    assert len(created_bufs) > 0
    assert all(all(nb is True for nb in buf.copy_calls) for buf in created_bufs)

    # CUDA events were recorded on the sampling thread and synchronized on the presenter thread
    record_tids = [tid for kind, tid in event_log if kind == "record"]
    sync_tids = [tid for kind, tid in event_log if kind == "synchronize"]
    assert len(record_tids) == len(emitted)
    assert len(sync_tids) == len(emitted)
    assert all(tid == sampling_tid for tid in record_tids)
    assert all(tid != sampling_tid for tid in sync_tids)

    expected_keys = {
        "type",
        "run_id",
        "step",
        "total_steps",
        "stage",
        "decoder",
        "elapsed_ms",
        "step_ms",
        "is_video",
        "pil_images",
    }
    for ev in emitted:
        assert set(ev.keys()) == expected_keys
        assert ev["type"] == "step"
        assert ev["decoder"] == "latent_rgb"
        assert ev["is_video"] is False
        assert len(ev["pil_images"]) == 1
        assert isinstance(ev["pil_images"][0], Image.Image)
        assert ev["pil_images"][0].size == (256, 256)
