"""
Unit, integration, and regression tests for asynchronous pinned-memory Diffusers
preview presentation in engine.py and native_runtime/async_presenter.py.
"""
from __future__ import annotations

import threading
import time
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
import torch
from PIL import Image

import engine as engine_mod
from engine import DiffusionEngine, GenerateRequest, _LATENT_RGB_MAX_PREVIEW_SIDE
from native_runtime import async_presenter as presenter_mod
from native_runtime.async_presenter import _AsyncFramePresenter, _AsyncVideoFramePresenter


# ---------------------------------------------------------------------------
# Helpers for simulating CUDA tensors / events / pinned memory on CPU hosts
# ---------------------------------------------------------------------------


class _FakeCudaDevice:
    type = "cuda"

    def __str__(self) -> str:
        return "cuda:0"


class _FakeMpsDevice:
    type = "mps"

    def __str__(self) -> str:
        return "mps:0"


class _FakeCudaTensor:
    """
    Lightweight proxy around a CPU uint8 tensor that reports device.type == 'cuda'
    and fails loudly if .cpu() or .numpy() is called synchronously on it.
    """

    def __init__(self, data: torch.Tensor, *, forbid_cpu: bool = True) -> None:
        self._data = data.contiguous()
        self.device = _FakeCudaDevice()
        self.shape = self._data.shape
        self.ndim = self._data.ndim
        self.dtype = self._data.dtype
        self._forbid_cpu = forbid_cpu
        self.cpu_called = False

    def is_contiguous(self) -> bool:
        return True

    def contiguous(self) -> "_FakeCudaTensor":
        return self

    def cpu(self) -> torch.Tensor:
        self.cpu_called = True
        if self._forbid_cpu:
            raise AssertionError("Synchronous .cpu() called on CUDA preview tensor on denoising thread!")
        return self._data

    def numpy(self) -> np.ndarray:
        raise AssertionError("Direct .numpy() called on CUDA preview tensor!")


class _FakeMpsTensor(torch.Tensor):
    """CPU tensor subclass reporting device.type == 'mps' to verify non-CUDA fallback."""

    @staticmethod
    def __new__(cls, data: torch.Tensor) -> "_FakeMpsTensor":
        return data.contiguous().as_subclass(cls)

    @property
    def device(self) -> Any:  # type: ignore[override]
        return _FakeMpsDevice()

    def cpu(self, *args: Any, **kwargs: Any) -> torch.Tensor:  # type: ignore[override]
        return self.as_subclass(torch.Tensor)


_ORIG_TORCH_EMPTY = torch.empty


class _FakePinnedBuffer(torch.Tensor):
    """
    CPU uint8 tensor subclass that records non_blocking copy_ calls from _FakeCudaTensor
    and tracks allocation / recycling without requiring a physical CUDA device.
    """

    @staticmethod
    def __new__(cls, shape: tuple[int, ...], *, alloc_log: list[tuple[int, ...]] | None = None):
        base = _ORIG_TORCH_EMPTY(shape, dtype=torch.uint8)
        obj = base.as_subclass(cls)
        obj.copy_calls = []  # type: ignore[attr-defined]
        if alloc_log is not None:
            alloc_log.append(tuple(shape))
        return obj

    def copy_(self, src: Any, non_blocking: bool = False) -> "_FakePinnedBuffer":  # type: ignore[override]
        self.copy_calls.append(non_blocking)  # type: ignore[attr-defined]
        if isinstance(src, _FakeCudaTensor):
            super().copy_(src._data, non_blocking=False)
        else:
            super().copy_(src, non_blocking=non_blocking)
        return self


class _FakeCudaEvent:
    def __init__(self, log: list[tuple[str, int]]) -> None:
        self._log = log
        self.recorded = False
        self.synchronized = False

    def record(self) -> None:
        self.recorded = True
        self._log.append(("record", threading.get_ident()))

    def synchronize(self) -> None:
        self.synchronized = True
        self._log.append(("synchronize", threading.get_ident()))


# ---------------------------------------------------------------------------
# Minimal fake Diffusers pipelines for end-to-end generate_stream tests
# ---------------------------------------------------------------------------


class _FakeDenoiser(torch.nn.Module):
    def forward(self, sample: torch.Tensor) -> torch.Tensor:
        return sample * 0.5


class _FakeScheduler:
    def __init__(self, num_steps: int) -> None:
        self.timesteps = torch.arange(num_steps, 0, -1)
        self.config = SimpleNamespace(prediction_type="epsilon")

    def step(
        self,
        model_output: torch.Tensor,
        timestep: Any,
        sample: torch.Tensor,
        return_dict: bool = True,
    ) -> Any:
        prev_sample = sample - 0.1 * model_output
        pred_x0 = sample - 0.2 * model_output
        if return_dict:
            return SimpleNamespace(prev_sample=prev_sample, pred_original_sample=pred_x0)
        return (prev_sample,)


class _FakeDiffusersImagePipe:
    def __init__(
        self,
        *,
        steps: int = 5,
        channels: int = 4,
        final_size: tuple[int, int] = (1024, 1024),
        on_denoising_done: threading.Event | None = None,
    ) -> None:
        self.unet = _FakeDenoiser()
        self.scheduler = _FakeScheduler(steps)
        self.vae = SimpleNamespace(config=SimpleNamespace(scaling_factor=0.18215, shift_factor=0.0))
        self._channels = channels
        self._final_size = final_size
        self._on_denoising_done = on_denoising_done
        self.denoising_elapsed_s: float = 0.0

    def __call__(
        self,
        prompt: Any = None,
        num_inference_steps: int = 5,
        width: int = 1024,
        height: int = 1024,
        num_images_per_prompt: int = 1,
        **kwargs: Any,
    ) -> Any:
        self.scheduler.timesteps = torch.arange(num_inference_steps, 0, -1)
        batch = num_images_per_prompt if isinstance(prompt, str) else len(prompt)
        latents = torch.randn(batch, self._channels, 8, 8, dtype=torch.float32)

        t0 = time.perf_counter()
        try:
            for t in self.scheduler.timesteps:
                model_out = self.unet(latents)
                out = self.scheduler.step(model_out, t, latents, return_dict=True)
                latents = out.prev_sample
        finally:
            self.denoising_elapsed_s = time.perf_counter() - t0
            if self._on_denoising_done is not None:
                self._on_denoising_done.set()

        fw, fh = self._final_size
        images = [Image.new("RGB", (fw, fh), (10 + i, 20, 30)) for i in range(batch)]
        return SimpleNamespace(images=images)


class _FakeDiffusersVideoPipe:
    def __init__(
        self,
        *,
        steps: int = 4,
        num_frames: int = 5,
        cancel_after_step: int | None = None,
        cancel_event: threading.Event | None = None,
        raise_after_step: int | None = None,
    ) -> None:
        self.transformer = _FakeDenoiser()
        self.scheduler = _FakeScheduler(steps)
        self.vae = SimpleNamespace(config=SimpleNamespace(scaling_factor=1.0, shift_factor=0.0))
        self._num_frames = num_frames
        self._cancel_after_step = cancel_after_step
        self._cancel_event = cancel_event
        self._raise_after_step = raise_after_step

    def __call__(
        self,
        prompt: Any = None,
        num_inference_steps: int = 4,
        width: int = 512,
        height: int = 384,
        num_frames: int = 5,
        num_videos_per_prompt: int = 1,
        **kwargs: Any,
    ) -> Any:
        self.scheduler.timesteps = torch.arange(num_inference_steps, 0, -1)
        batch = num_videos_per_prompt if isinstance(prompt, str) else len(prompt)
        latents = torch.randn(batch, 16, num_frames, 4, 4, dtype=torch.float32)

        for idx, t in enumerate(self.scheduler.timesteps):
            model_out = self.transformer(latents)
            out = self.scheduler.step(model_out, t, latents, return_dict=True)
            latents = out.prev_sample
            if self._cancel_after_step is not None and idx + 1 == self._cancel_after_step:
                assert self._cancel_event is not None
                self._cancel_event.set()
            if self._raise_after_step is not None and idx + 1 == self._raise_after_step:
                raise RuntimeError("simulated video pipeline error")

        frames = [
            [Image.new("RGB", (width, height), (50, 60, 70 + fi)) for fi in range(num_frames)]
            for _ in range(batch)
        ]
        return SimpleNamespace(frames=frames)


def _make_engine(pipe: Any, *, family: str = "sdxl", is_video: bool = False) -> DiffusionEngine:
    eng = DiffusionEngine()
    eng.device = "cpu"
    eng.dtype = torch.float32
    eng.pipe = pipe
    eng.model_id = "test/fake-model"
    eng.family = family
    eng.capabilities = {
        "arch": "Video DiT" if is_video else "UNet",
        "is_video": is_video,
        "default_size": 512,
        "default_width": 512,
        "default_height": 384,
    }
    return eng


# ---------------------------------------------------------------------------
# 1. _get_latent_rgb_matrix caching tests
# ---------------------------------------------------------------------------


def test_get_latent_rgb_matrix_caches_4ch_16ch_and_fallback() -> None:
    eng = DiffusionEngine()
    cpu = torch.device("cpu")

    # 4-channel SD1.5 vs SDXL
    eng.family = "sd15"
    m_sd15_a = eng._get_latent_rgb_matrix(4, cpu)
    m_sd15_b = eng._get_latent_rgb_matrix(4, cpu)
    assert m_sd15_a is m_sd15_b

    eng.family = "sdxl"
    m_sdxl_a = eng._get_latent_rgb_matrix(4, cpu)
    m_sdxl_b = eng._get_latent_rgb_matrix(4, cpu)
    assert m_sdxl_a is m_sdxl_b
    assert m_sdxl_a is not m_sd15_a
    assert not torch.allclose(m_sdxl_a, m_sd15_a)

    # Switching back to sd15 hits the cache without reallocating
    eng.family = "sd15"
    assert eng._get_latent_rgb_matrix(4, cpu) is m_sd15_a

    # 16-channel SD3 vs FLUX
    eng.family = "sd3"
    m_sd3_a = eng._get_latent_rgb_matrix(16, cpu)
    m_sd3_b = eng._get_latent_rgb_matrix(16, cpu)
    assert m_sd3_a is m_sd3_b

    eng.family = "flux"
    m_flux_a = eng._get_latent_rgb_matrix(16, cpu)
    m_flux_b = eng._get_latent_rgb_matrix(16, cpu)
    assert m_flux_a is m_flux_b
    assert m_flux_a is not m_sd3_a
    assert not torch.allclose(m_flux_a, m_sd3_a)

    # Fallback channel count (e.g. 32-ch Sana DC-AE)
    m_32_a = eng._get_latent_rgb_matrix(32, cpu)
    m_32_b = eng._get_latent_rgb_matrix(32, cpu)
    assert m_32_a is m_32_b
    assert m_32_a.shape == (32, 3)


# ---------------------------------------------------------------------------
# 2. _decode_preview & _decode_video_preview bounded sizing & uint8 tensors
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "width,height,expected_h,expected_w",
    [
        (1024, 1024, 256, 256),
        (1024, 512, 128, 256),
        (768, 1024, 256, 192),
        (128, 128, 128, 128),
    ],
)
def test_decode_preview_latent_rgb_caps_dimensions_and_preserves_aspect(
    width: int, height: int, expected_h: int, expected_w: int
) -> None:
    eng = DiffusionEngine()
    eng.family = "sdxl"
    latents = torch.randn(9, 4, 16, 16, dtype=torch.float32)
    pipe = SimpleNamespace(vae=object())

    u8 = eng._decode_preview(pipe, latents, "latent_rgb", width, height)

    assert isinstance(u8, torch.Tensor)
    assert u8.dtype == torch.uint8
    assert u8.is_contiguous()
    assert u8.shape == (9, expected_h, expected_w, 3)
    assert max(u8.shape[1], u8.shape[2]) <= _LATENT_RGB_MAX_PREVIEW_SIDE

    if width == 1024 and height == 1024:
        # 3x3 1024x1024 grid must drop from 28.3 MB/step to under 2 MB/step
        nbytes = u8.numel() * u8.element_size()
        assert nbytes < 2_000_000, f"Expected < 2 MB, got {nbytes} bytes"


def test_decode_video_preview_returns_contiguous_5d_uint8() -> None:
    eng = DiffusionEngine()
    eng.family = "wan"
    latents = torch.randn(2, 16, 5, 8, 8, dtype=torch.float32)
    pipe = SimpleNamespace(vae=None)

    u8 = eng._decode_video_preview(pipe, latents, "latent_rgb", 704, 480)
    assert isinstance(u8, torch.Tensor)
    assert u8.dtype == torch.uint8
    assert u8.is_contiguous()
    assert u8.ndim == 5
    assert u8.shape[0] == 2
    assert u8.shape[1] == 5
    assert u8.shape[4] == 3
    assert max(u8.shape[2], u8.shape[3]) <= 384


# ---------------------------------------------------------------------------
# 3. _AsyncFramePresenter FIFO ordering, CUDA pool bounds, cancellation, MPS
# ---------------------------------------------------------------------------


def test_async_frame_presenter_fifo_zero_missing_steps_and_cuda_pool_bounds() -> None:
    emitted: list[dict[str, Any]] = []
    event_log: list[tuple[str, int]] = []
    alloc_log: list[tuple[int, ...]] = []
    created_bufs: list[_FakePinnedBuffer] = []

    def _fake_empty(shape: tuple[int, ...], *, dtype: Any = None, pin_memory: bool = False) -> _FakePinnedBuffer:
        assert dtype == torch.uint8
        assert pin_memory is True
        buf = _FakePinnedBuffer(shape, alloc_log=alloc_log)
        created_bufs.append(buf)
        return buf

    presenter = _AsyncFramePresenter(emit_fn=emitted.append)
    main_tid = threading.get_ident()

    with (
        patch.object(presenter_mod.torch, "empty", side_effect=_fake_empty),
        patch.object(presenter_mod.torch.cuda, "Event", side_effect=lambda: _FakeCudaEvent(event_log)),
    ):
        # Submit 3 distinct shapes to verify shape cap <= 2
        shapes = [(1, 16, 16, 3), (1, 24, 24, 3), (1, 32, 32, 3)]
        for idx, shp in enumerate(shapes):
            raw = torch.full(shp, idx * 30, dtype=torch.uint8)
            presenter.submit_gpu_uint8(_FakeCudaTensor(raw), {"type": "step", "step": idx})  # type: ignore[arg-type]
            deadline = time.perf_counter() + 2.0
            while len(emitted) < idx + 1 and time.perf_counter() < deadline:
                time.sleep(0.005)
            with presenter._pool_lock:
                assert len(presenter._pinned_pool) <= _AsyncFramePresenter._MAX_POOL_SHAPES
                assert presenter._pool_bytes <= _AsyncFramePresenter._MAX_POOL_BYTES

        # Burst 6 steps of the same shape — ALL 6 must arrive in exact FIFO order!
        for step in range(3, 9):
            raw = torch.full(shapes[-1], step * 10, dtype=torch.uint8)
            presenter.submit_gpu_uint8(_FakeCudaTensor(raw), {"type": "step", "step": step})  # type: ignore[arg-type]

        presenter.flush()

    assert [ev["step"] for ev in emitted] == list(range(9))
    assert len(presenter._pinned_pool) == 0
    assert all(all(nb is True for nb in b.copy_calls) for b in created_bufs)
    rec_tids = [tid for kind, tid in event_log if kind == "record"]
    sync_tids = [tid for kind, tid in event_log if kind == "synchronize"]
    assert len(rec_tids) == 9
    assert len(sync_tids) == 9
    assert all(tid == main_tid for tid in rec_tids)
    assert all(tid != main_tid for tid in sync_tids)


def test_async_frame_presenter_drop_pending_syncs_events_and_cancels_cleanly() -> None:
    emitted: list[dict[str, Any]] = []
    cancel_event = threading.Event()
    step0_started = threading.Event()
    release_step0 = threading.Event()
    events: list[_FakeCudaEvent] = []

    def _slow_emit(ev: dict[str, Any]) -> None:
        if ev["step"] == 0:
            step0_started.set()
            release_step0.wait(timeout=5.0)
        emitted.append(ev)

    def _make_ev() -> _FakeCudaEvent:
        e = _FakeCudaEvent([])
        events.append(e)
        return e

    presenter = _AsyncFramePresenter(emit_fn=_slow_emit, cancel_event=cancel_event)
    shape = (1, 16, 16, 3)

    with (
        patch.object(presenter_mod.torch, "empty", side_effect=lambda s, **kw: _FakePinnedBuffer(s)),
        patch.object(presenter_mod.torch.cuda, "Event", side_effect=_make_ev),
    ):
        presenter.submit_gpu_uint8(_FakeCudaTensor(torch.full(shape, 0, dtype=torch.uint8)), {"step": 0})  # type: ignore[arg-type]
        assert step0_started.wait(timeout=2.0)

        presenter.submit_gpu_uint8(_FakeCudaTensor(torch.full(shape, 1, dtype=torch.uint8)), {"step": 1})  # type: ignore[arg-type]
        presenter.submit_gpu_uint8(_FakeCudaTensor(torch.full(shape, 2, dtype=torch.uint8)), {"step": 2})  # type: ignore[arg-type]

        cancel_event.set()
        release_step0.set()
        presenter.flush(drop_pending=True)

    # All recorded events (including dropped steps 1 and 2) MUST be synchronized before recycling
    assert all(e.synchronized for e in events)
    assert [ev["step"] for ev in emitted] == [0]
    assert len(presenter._pinned_pool) == 0


def test_async_presenters_cpu_and_mps_fallback_never_call_cuda_event() -> None:
    img_emitted: list[dict[str, Any]] = []
    vid_emitted: list[dict[str, Any]] = []

    def _forbid_cuda_event(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("torch.cuda.Event must not be called on CPU/MPS devices!")

    with patch.object(presenter_mod.torch.cuda, "Event", side_effect=_forbid_cuda_event):
        img_p = _AsyncFramePresenter(emit_fn=img_emitted.append)
        img_p.submit_gpu_uint8(torch.full((2, 16, 16, 3), 42, dtype=torch.uint8), {"step": 0})
        img_p.submit_gpu_uint8(_FakeMpsTensor(torch.full((2, 16, 16, 3), 84, dtype=torch.uint8)), {"step": 1})
        img_p.flush()

        vid_p = _AsyncVideoFramePresenter(emit_fn=vid_emitted.append)
        vid_p.submit_gpu_uint8(_FakeMpsTensor(torch.full((1, 3, 16, 16, 3), 99, dtype=torch.uint8)), {"step": 0})
        vid_p.flush()

    assert [e["step"] for e in img_emitted] == [0, 1]
    assert np.asarray(img_emitted[1]["pil_images"][0])[0, 0, 0] == 84
    assert len(vid_emitted) == 1
    assert np.asarray(vid_emitted[0]["pil_videos"][0][0])[0, 0, 0] == 99


# ---------------------------------------------------------------------------
# 4. End-to-end DiffusionEngine.generate_stream tests (Image & Video)
# ---------------------------------------------------------------------------


def test_generate_stream_image_async_cuda_no_sync_cpu_and_strict_ordering() -> None:
    """
    Verify Diffusers image pipeline:
      - No blocking .cpu() or Image.fromarray on the denoising thread on CUDA
      - Strict event ordering: run_start -> step 0..N-1 -> final full-res step N -> run_complete -> status
      - Zero missing timeline steps and exact viewer.py step payload schema
    """
    steps = 5
    pipe = _FakeDiffusersImagePipe(steps=steps, channels=4, final_size=(1024, 1024))
    eng = _make_engine(pipe, family="sdxl", is_video=False)

    fake_cuda_outputs: list[_FakeCudaTensor] = []
    denoising_tid = threading.get_ident()
    fromarray_tids: list[int] = []
    orig_fromarray = Image.fromarray

    def _tracked_fromarray(*args: Any, **kwargs: Any) -> Image.Image:
        fromarray_tids.append(threading.get_ident())
        return orig_fromarray(*args, **kwargs)

    orig_decode = eng._decode_preview

    def _cuda_decode(*args: Any, **kwargs: Any) -> Any:
        u8 = orig_decode(*args, **kwargs)
        ft = _FakeCudaTensor(u8, forbid_cpu=True)
        fake_cuda_outputs.append(ft)
        return ft

    events: list[dict[str, Any]] = []
    req = GenerateRequest(
        run_id="img-run-1",
        prompt="a lighthouse at sunset",
        grid=1,
        steps=steps,
        width=1024,
        height=1024,
        preview_decoder="latent_rgb",
        preview_stage="x0",
    )

    with (
        patch.object(eng, "_decode_preview", side_effect=_cuda_decode),
        patch.object(presenter_mod.torch, "empty", side_effect=lambda s, **kw: _FakePinnedBuffer(s)),
        patch.object(presenter_mod.torch.cuda, "Event", side_effect=lambda: _FakeCudaEvent([])),
        patch.object(presenter_mod.Image, "fromarray", side_effect=_tracked_fromarray),
    ):
        eng.generate_stream(req, events.append)

    # Step 0 + steps 1..4 = 5 preview decodes, ZERO synchronous .cpu() calls
    assert len(fake_cuda_outputs) == steps
    assert all(not ft.cpu_called for ft in fake_cuda_outputs)
    # Every Image.fromarray call ran on the presenter background thread, never on the denoising thread
    assert len(fromarray_tids) == steps
    assert all(tid != denoising_tid for tid in fromarray_tids)

    types = [ev["type"] for ev in events]
    assert types[0] == "run_start"
    assert types[-2] == "run_complete"
    assert types[-1] == "status"

    step_events = [ev for ev in events if ev["type"] == "step"]
    assert [ev["step"] for ev in step_events] == list(range(steps + 1))
    assert step_events[0]["stage"] == "noise"
    assert step_events[-1]["stage"] == "final"
    assert step_events[-1]["decoder"] == "vae"
    # Final output remains at full requested resolution (1024x1024), while previews are capped at 256x256
    assert step_events[-1]["pil_images"][0].size == (1024, 1024)
    assert step_events[0]["pil_images"][0].size == (256, 256)

    required_keys = {
        "type", "run_id", "step", "total_steps", "stage",
        "decoder", "step_ms", "elapsed_ms", "is_video", "pil_images",
    }
    for ev in step_events:
        assert required_keys.issubset(ev.keys())
        assert ev["is_video"] is False


def test_generate_stream_video_async_cuda_no_sync_cpu_and_strict_ordering() -> None:
    """
    Verify Diffusers 5D video pipeline:
      - No blocking .cpu() or Image.fromarray on the denoising thread on CUDA
      - Strict event ordering: run_start -> step 0 .. -> final full-res video step -> run_complete -> status
      - Final video frames stay at full requested resolution with exact pil_videos schema
    """
    steps = 4
    num_frames = 5
    pipe = _FakeDiffusersVideoPipe(steps=steps, num_frames=num_frames)
    eng = _make_engine(pipe, family="wan", is_video=True)

    fake_cuda_outputs: list[_FakeCudaTensor] = []
    denoising_tid = threading.get_ident()
    fromarray_tids: list[int] = []
    orig_fromarray = Image.fromarray

    def _tracked_fromarray(*args: Any, **kwargs: Any) -> Image.Image:
        fromarray_tids.append(threading.get_ident())
        return orig_fromarray(*args, **kwargs)

    orig_decode_vid = eng._decode_video_preview

    def _cuda_decode_vid(*args: Any, **kwargs: Any) -> Any:
        u8 = orig_decode_vid(*args, **kwargs)
        ft = _FakeCudaTensor(u8, forbid_cpu=True)
        fake_cuda_outputs.append(ft)
        return ft

    events: list[dict[str, Any]] = []
    req = GenerateRequest(
        run_id="vid-run-1",
        prompt="a comet streaking across the night sky",
        grid=1,
        steps=steps,
        width=512,
        height=384,
        num_frames=num_frames,
        preview_decoder="latent_rgb",
    )

    with (
        patch.object(eng, "_decode_video_preview", side_effect=_cuda_decode_vid),
        patch.object(presenter_mod.torch, "empty", side_effect=lambda s, **kw: _FakePinnedBuffer(s)),
        patch.object(presenter_mod.torch.cuda, "Event", side_effect=lambda: _FakeCudaEvent([])),
        patch.object(presenter_mod.Image, "fromarray", side_effect=_tracked_fromarray),
    ):
        eng.generate_stream(req, events.append)

    assert len(fake_cuda_outputs) == steps
    assert all(not ft.cpu_called for ft in fake_cuda_outputs)
    assert len(fromarray_tids) >= num_frames
    assert all(tid != denoising_tid for tid in fromarray_tids)

    types = [ev["type"] for ev in events]
    assert types[0] == "run_start"
    assert types[-2] == "run_complete"
    assert types[-1] == "status"

    step_events = [ev for ev in events if ev["type"] == "step"]
    assert step_events[-1]["stage"] == "final"
    assert step_events[-1]["step"] == steps
    assert step_events[-1]["decoder"] == "vae"
    assert len(step_events[-1]["pil_videos"]) == 1
    assert len(step_events[-1]["pil_videos"][0]) == num_frames
    assert step_events[-1]["pil_videos"][0][0].size == (512, 384)

    required_keys = {
        "type", "run_id", "step", "total_steps", "stage",
        "decoder", "step_ms", "elapsed_ms", "is_video", "pil_videos",
    }
    for ev in step_events:
        assert required_keys.issubset(ev.keys())
        assert ev["is_video"] is True


def test_generate_stream_video_cancellation_emits_no_stale_steps() -> None:
    events: list[dict[str, Any]] = []
    step0_entered = threading.Event()
    release_step0 = threading.Event()

    pipe = _FakeDiffusersVideoPipe(steps=5, num_frames=4)
    eng = _make_engine(pipe, family="wan", is_video=True)
    pipe._cancel_after_step = 2
    pipe._cancel_event = eng._cancel_event

    def _emit(ev: dict[str, Any]) -> None:
        if ev.get("type") == "step" and ev.get("step") == 0:
            step0_entered.set()
            release_step0.wait(timeout=1.0)
        events.append(ev)

    # Release step0 shortly after cancellation so presenter finishes cleanly
    orig_cancel_wait = pipe.scheduler.step

    def _step_wrapper(*args: Any, **kwargs: Any) -> Any:
        res = orig_cancel_wait(*args, **kwargs)
        if eng._cancel_event.is_set():
            release_step0.set()
        return res

    pipe.scheduler.step = _step_wrapper  # type: ignore[method-assign]

    req = GenerateRequest(
        run_id="vid-cancel-1",
        prompt="ocean waves",
        grid=1,
        steps=5,
        width=512,
        height=384,
        num_frames=4,
        preview_decoder="latent_rgb",
    )

    eng.generate_stream(req, _emit)

    types = [ev["type"] for ev in events]
    assert "cancelled" in types
    assert "run_complete" not in types
    cancel_idx = types.index("cancelled")
    # Zero step events may arrive after cancelled!
    assert all(t != "step" for t in types[cancel_idx + 1 :])
    assert types[-1] == "status"


def test_generate_stream_error_flushes_before_error_event() -> None:
    events: list[dict[str, Any]] = []
    pipe = _FakeDiffusersVideoPipe(steps=4, num_frames=3, raise_after_step=2)
    eng = _make_engine(pipe, family="wan", is_video=True)

    req = GenerateRequest(
        run_id="vid-err-1",
        prompt="storm clouds",
        grid=1,
        steps=4,
        width=512,
        height=384,
        num_frames=3,
        preview_decoder="latent_rgb",
    )
    eng.generate_stream(req, events.append)

    types = [ev["type"] for ev in events]
    assert "error" in types
    err_idx = types.index("error")
    assert all(t != "step" for t in types[err_idx + 1 :])
    assert types[-1] == "status"


# ---------------------------------------------------------------------------
# 5. Regression benchmark: denoising thread must not stall on slow emit/PIL
# ---------------------------------------------------------------------------


def test_denoising_thread_overhead_stays_low_under_slow_emit() -> None:
    """
    Regression test verifying that the denoising thread does not block on PIL conversion
    or UI emit callbacks. Reverting to synchronous _tensor_to_pils + emit on the denoising
    thread would stall inside active_pipe until the gate times out and fail this assertion.
    """
    steps = 6
    denoising_done = threading.Event()
    gate_timed_out = False

    pipe = _FakeDiffusersImagePipe(
        steps=steps, channels=4, final_size=(256, 256), on_denoising_done=denoising_done
    )
    eng = _make_engine(pipe, family="sdxl", is_video=False)

    events: list[dict[str, Any]] = []

    def _slow_emit(ev: dict[str, Any]) -> None:
        nonlocal gate_timed_out
        if ev.get("type") == "step" and ev.get("step") == 0:
            # Block step 0's UI callback until the entire denoising loop has finished.
            # Async presenter runs this off-thread so denoising completes immediately;
            # synchronous emit on the denoising thread would block here until timeout!
            if not denoising_done.wait(timeout=1.0):
                gate_timed_out = True
        events.append(ev)

    req = GenerateRequest(
        run_id="bench-run-1",
        prompt="benchmark scene",
        grid=1,
        steps=steps,
        width=1024,
        height=1024,
        preview_decoder="latent_rgb",
    )

    eng.generate_stream(req, _slow_emit)

    assert not gate_timed_out, "Denoising thread blocked waiting on synchronous emit!"
    assert pipe.denoising_elapsed_s < 0.5, (
        f"Denoising loop took {pipe.denoising_elapsed_s * 1000:.1f} ms — expected non-blocking submission"
    )
    # All 7 steps (0..6) must still be emitted in exact order
    step_nums = [ev["step"] for ev in events if ev["type"] == "step"]
    assert step_nums == list(range(steps + 1))
