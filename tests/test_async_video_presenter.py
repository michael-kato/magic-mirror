"""
Unit and regression tests for TAEW21Decoder.decode_video_to_uint8_gpu,
_AsyncVideoFramePresenter, and _run_cosmos_video_stream async preview pipeline.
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

from native_runtime import backend as backend_mod
from native_runtime.backend import (
    _AsyncFramePresenter,
    _AsyncVideoFramePresenter,
    _run_cosmos_video_stream,
    _run_wan22_video_stream,
)
from native_runtime.cosmos_video import CosmosPredict2VideoDiT
from native_runtime.sampler import CancelledError
from native_runtime.taew21 import TAEW21Decoder
from native_runtime.wan22_dit import Wan22TI2VDiT


# ---------------------------------------------------------------------------
# Helpers for simulating CUDA tensors / events / pinned memory on CPU hosts
# ---------------------------------------------------------------------------


class _FakeCudaDevice:
    type = "cuda"


class _FakeCudaTensor:
    """
    Lightweight proxy around a CPU uint8 tensor that reports device.type == 'cuda'
    and fails loudly if .cpu() is called on it synchronously.
    """

    def __init__(self, data: torch.Tensor, *, forbid_cpu: bool = True) -> None:
        self._data = data.contiguous()
        self.device = _FakeCudaDevice()
        self.shape = self._data.shape
        self.dtype = self._data.dtype
        self._forbid_cpu = forbid_cpu
        self.cpu_called = False

    def cpu(self) -> torch.Tensor:
        self.cpu_called = True
        if self._forbid_cpu:
            raise AssertionError("Synchronous .cpu() called on CUDA preview tensor on denoising thread!")
        return self._data

    def numpy(self) -> np.ndarray:
        raise AssertionError("Direct .numpy() called on CUDA preview tensor!")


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
# 1. TAEW21Decoder.decode_video_to_uint8_gpu parity tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("t_lat,expected_t_out", [(1, 1), (2, 5), (3, 9)])
def test_decode_video_to_uint8_gpu_exact_parity(t_lat: int, expected_t_out: int) -> None:
    torch.manual_seed(42)
    dec = TAEW21Decoder(latent_channels=16).eval()
    z = torch.randn(2, 16, t_lat, 4, 4, dtype=torch.float32)

    u8 = dec.decode_video_to_uint8_gpu(z)
    pils = dec.decode_video_to_pils(z)

    assert u8.dtype == torch.uint8
    assert u8.is_contiguous()
    assert u8.shape == (2, expected_t_out, 32, 32, 3)
    assert len(pils) == 2
    assert all(len(v) == expected_t_out for v in pils)

    u8_np = u8.numpy()
    for bi in range(2):
        for fi in range(expected_t_out):
            pil_np = np.asarray(pils[bi][fi])
            np.testing.assert_array_equal(u8_np[bi, fi], pil_np)


def test_decode_video_to_uint8_gpu_4d_input_parity() -> None:
    torch.manual_seed(7)
    dec = TAEW21Decoder(latent_channels=16).eval()
    z_4d = torch.randn(1, 16, 4, 4, dtype=torch.float32)

    u8 = dec.decode_video_to_uint8_gpu(z_4d)
    pils = dec.decode_video_to_pils(z_4d)

    assert u8.shape == (1, 1, 32, 32, 3)
    assert u8.dtype == torch.uint8
    assert u8.is_contiguous()
    np.testing.assert_array_equal(u8[0, 0].numpy(), np.asarray(pils[0][0]))


# ---------------------------------------------------------------------------
# 2. _AsyncVideoFramePresenter CPU, JPEG, CUDA, pool-cap, coalescing tests
# ---------------------------------------------------------------------------


def test_presenter_cpu_tensor_emit_pil() -> None:
    emitted_pil: list[dict[str, Any]] = []
    presenter_pil = _AsyncVideoFramePresenter(emit_fn=emitted_pil.append)
    arr = torch.randint(0, 256, (2, 3, 16, 24, 3), dtype=torch.uint8)
    presenter_pil.submit_gpu_uint8(arr, {"type": "step", "step": 1, "is_video": True})
    presenter_pil.flush()

    assert len(emitted_pil) == 1
    ev = emitted_pil[0]
    assert "pil_videos" in ev and "videos" not in ev
    assert len(ev["pil_videos"]) == 2
    assert len(ev["pil_videos"][0]) == 3
    np.testing.assert_array_equal(np.asarray(ev["pil_videos"][1][2]), arr[1, 2].numpy())


def test_presenter_cuda_non_blocking_copy_event_and_pool_bounds() -> None:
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

    presenter = _AsyncVideoFramePresenter(emit_fn=emitted.append)

    main_tid = threading.get_ident()
    with (
        patch.object(backend_mod.torch, "empty", side_effect=_fake_empty),
        patch.object(backend_mod.torch.cuda, "Event", side_effect=lambda: _FakeCudaEvent(event_log)),
    ):
        # Submit 3 distinct shapes (41-frame, 25-frame, 17-frame) to verify pool shape cap <= 2
        shapes = [
            (1, 41, 8, 8, 3),
            (1, 25, 8, 8, 3),
            (1, 17, 8, 8, 3),
        ]
        for idx, shp in enumerate(shapes):
            raw = torch.full(shp, idx * 40, dtype=torch.uint8)
            fake_gpu = _FakeCudaTensor(raw)
            presenter.submit_gpu_uint8(fake_gpu, {"type": "step", "step": idx + 1})  # type: ignore[arg-type]
            # Wait briefly so worker processes and recycles each buffer into the pool
            deadline = time.perf_counter() + 2.0
            while len(emitted) < idx + 1 and time.perf_counter() < deadline:
                time.sleep(0.005)
            with presenter._pool_lock:
                assert len(presenter._pinned_pool) <= 2
                for bufs in presenter._pinned_pool.values():
                    assert len(bufs) <= 2

        # Submit same shape repeatedly to verify buffer reuse (no extra allocations)
        before_allocs = len(alloc_log)
        for rep in range(3):
            raw = torch.full(shapes[-1], 200 + rep, dtype=torch.uint8)
            presenter.submit_gpu_uint8(_FakeCudaTensor(raw), {"type": "step", "step": 10 + rep})  # type: ignore[arg-type]
            deadline = time.perf_counter() + 2.0
            while len(emitted) < 3 + rep + 1 and time.perf_counter() < deadline:
                time.sleep(0.005)
        assert len(alloc_log) == before_allocs

    presenter.flush()

    # Pool must be cleared on flush
    assert len(presenter._pinned_pool) == 0
    # Every pinned copy must have used non_blocking=True
    assert all(all(nb is True for nb in b.copy_calls) for b in created_bufs)
    # Events must be recorded on main thread and synchronized on worker thread
    rec_tids = [tid for kind, tid in event_log if kind == "record"]
    sync_tids = [tid for kind, tid in event_log if kind == "synchronize"]
    assert len(rec_tids) == 6
    assert len(sync_tids) == 6
    assert all(tid == main_tid for tid in rec_tids)
    assert all(tid != main_tid for tid in sync_tids)


def test_presenter_coalescing_drops_stale_and_recycles_pinned_buffers() -> None:
    emitted: list[dict[str, Any]] = []
    first_emit_started = threading.Event()
    release_first_emit = threading.Event()
    alloc_log: list[tuple[int, ...]] = []

    def _slow_emit(ev: dict[str, Any]) -> None:
        if ev["step"] == 1:
            first_emit_started.set()
            release_first_emit.wait(timeout=5.0)
        emitted.append(ev)

    def _fake_empty(shape: tuple[int, ...], *, dtype: Any = None, pin_memory: bool = False) -> _FakePinnedBuffer:
        return _FakePinnedBuffer(shape, alloc_log=alloc_log)

    presenter = _AsyncVideoFramePresenter(emit_fn=_slow_emit)

    shape = (1, 5, 8, 8, 3)
    with (
        patch.object(backend_mod.torch, "empty", side_effect=_fake_empty),
        patch.object(backend_mod.torch.cuda, "Event", side_effect=lambda: _FakeCudaEvent([])),
    ):
        # Step 1 enters worker and blocks inside _slow_emit
        presenter.submit_gpu_uint8(_FakeCudaTensor(torch.full(shape, 1, dtype=torch.uint8)), {"step": 1})  # type: ignore[arg-type]
        assert first_emit_started.wait(timeout=2.0)

        # While worker is busy on step 1, burst steps 2..10; steps 2..9 must be coalesced away
        # and their pinned buffers recycled without unbounded allocations!
        for step in range(2, 11):
            presenter.submit_gpu_uint8(
                _FakeCudaTensor(torch.full(shape, step, dtype=torch.uint8)),  # type: ignore[arg-type]
                {"step": step},
            )

        # Total pinned buffers allocated across 10 submissions must stay tightly bounded (<= 2)
        assert len(alloc_log) <= 2

        release_first_emit.set()
        presenter.flush()

    steps_emitted = [ev["step"] for ev in emitted]
    assert steps_emitted[0] == 1
    assert steps_emitted[-1] == 10
    assert len(steps_emitted) == 2
    # Verify pixel content of final coalesced step matches step 10
    assert np.asarray(emitted[-1]["pil_videos"][0][0])[0, 0, 0] == 10
    assert len(presenter._pinned_pool) == 0


# ---------------------------------------------------------------------------
# 3. _run_cosmos_video_stream integration & regression tests
# ---------------------------------------------------------------------------


class _DummyVideoDiT(CosmosPredict2VideoDiT):
    """Minimal subclass satisfying isinstance(facade.dit, CosmosPredict2VideoDiT)."""

    def __init__(self) -> None:
        torch.nn.Module.__init__(self)


class _DummyLatentFmt:
    def process_in(self, x: torch.Tensor) -> torch.Tensor:
        return x

    def process_out(self, x: torch.Tensor) -> torch.Tensor:
        return x


class _DummyWanVAE:
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        # Deterministic decode: (B, 16, T_lat, H, W) -> (B, 3, T_lat, 8H, 8W) in [-1, 1]
        b, _c, t_l, h, w = z.shape
        out = torch.zeros((b, 3, t_l, h * 8, w * 8), dtype=torch.float32)
        out[:, 0] = z[:, 0].clamp(-1.0, 1.0).repeat_interleave(8, dim=-2).repeat_interleave(8, dim=-1)
        return out


class _DummyFacade:
    def __init__(self, *, tae: Any, device: Any = None) -> None:
        self.is_video_model = True
        self.device = device if device is not None else torch.device("cpu")
        self.dtype = torch.float32
        self.dit = _DummyVideoDiT()
        self.vae = _DummyWanVAE()
        self.tae = tae
        self.latent_fmt = _DummyLatentFmt()

    def encode_prompt_cached(self, prompt: str) -> torch.Tensor:
        return torch.zeros((1, 4, 8), dtype=torch.float32)

    def _move_only(self, name: str) -> None:
        pass


def test_presenter_coalescing_syncs_dropped_events() -> None:
    emitted: list[dict[str, Any]] = []
    first_emit_started = threading.Event()
    release_first_emit = threading.Event()
    events: list[_FakeCudaEvent] = []

    def _slow_emit(ev: dict[str, Any]) -> None:
        if ev["step"] == 1:
            first_emit_started.set()
            release_first_emit.wait(timeout=5.0)
        emitted.append(ev)

    def _make_ev() -> _FakeCudaEvent:
        e = _FakeCudaEvent([])
        events.append(e)
        return e

    presenter = _AsyncVideoFramePresenter(emit_fn=_slow_emit)
    shape = (1, 2, 8, 8, 3)
    with (
        patch.object(backend_mod.torch, "empty", side_effect=lambda s, **kw: _FakePinnedBuffer(s)),
        patch.object(backend_mod.torch.cuda, "Event", side_effect=_make_ev),
    ):
        presenter.submit_gpu_uint8(_FakeCudaTensor(torch.full(shape, 1, dtype=torch.uint8)), {"step": 1})  # type: ignore[arg-type]
        assert first_emit_started.wait(timeout=2.0)
        presenter.submit_gpu_uint8(_FakeCudaTensor(torch.full(shape, 2, dtype=torch.uint8)), {"step": 2})  # type: ignore[arg-type]
        presenter.submit_gpu_uint8(_FakeCudaTensor(torch.full(shape, 3, dtype=torch.uint8)), {"step": 3})  # type: ignore[arg-type]
        assert events[1].synchronized is True
        release_first_emit.set()
        presenter.flush()
    assert [e["step"] for e in emitted] == [1, 3]


def _make_req(*, steps: int = 3, num_frames: int = 9) -> SimpleNamespace:
    return SimpleNamespace(
        run_id="run-test-1",
        steps=steps,
        num_frames=num_frames,
        guidance_scale=3.0,
        half_step_cfg=True,
        teacache=False,
        liteca_mode="off",
        negative_prompt="",
        scheduler="res_multistep",
    )


def test_run_cosmos_video_stream_async_no_sync_cpu_on_denoising_thread() -> None:
    """
    Regression test: when tae is present on CUDA, _emit_video_preview must NOT call
    .cpu() synchronously on the denoising thread.
    """
    emitted: list[dict[str, Any]] = []
    fake_tensors: list[_FakeCudaTensor] = []

    class _FakeCudaTAE:
        def decode_video_to_uint8_gpu(self, z_5d: torch.Tensor) -> _FakeCudaTensor:
            b, _c, t_l, h, w = z_5d.shape
            t_out = max(1, 4 * t_l - 3)
            raw = torch.full((b, t_out, h * 8, w * 8, 3), 123, dtype=torch.uint8)
            ft = _FakeCudaTensor(raw, forbid_cpu=True)
            fake_tensors.append(ft)
            return ft

        def decode_video_to_pils(self, z_5d: torch.Tensor) -> list[list[Image.Image]]:
            raise AssertionError("Synchronous decode_video_to_pils must not be called!")

    class _FakeCudaTensorInput(torch.Tensor):
        """Tensor whose .to(device=cuda) stays on CPU while preserving requested dtype."""

        def to(self, *args: Any, **kwargs: Any) -> torch.Tensor:  # type: ignore[override]
            kwargs.pop("device", None)
            if args and isinstance(args[0], _FakeCudaDevice):
                args = args[1:]
            return super().to(*args, **kwargs)

    facade = _DummyFacade(tae=_FakeCudaTAE(), device=_FakeCudaDevice())
    facade.encode_prompt_cached = lambda p: torch.zeros((1, 4, 8), dtype=torch.float32).as_subclass(_FakeCudaTensorInput)  # type: ignore[assignment]
    facade.dit.to = lambda *a, **kw: facade.dit  # type: ignore[assignment]

    def _fake_sampler(**kwargs: Any) -> torch.Tensor:
        emit_cb = kwargs["emit_video_preview"]
        lat = torch.zeros((1, 16, 2, 4, 4), dtype=torch.float32).as_subclass(_FakeCudaTensorInput)
        emit_cb(lat, 0, "noise", 32, 32)
        emit_cb(lat, 0.5, "vid·½", 32, 32)
        emit_cb(lat, 1, "vid·tae", 32, 32)
        return torch.full((1, 16, 2, 4, 4), 0.5, dtype=torch.float32).as_subclass(_FakeCudaTensorInput)

    def _fake_empty(shape: tuple[int, ...], *, dtype: Any = None, pin_memory: bool = False) -> _FakePinnedBuffer:
        return _FakePinnedBuffer(shape)

    cancel_event = threading.Event()
    req = _make_req(steps=2, num_frames=9)

    with (
        patch.object(backend_mod, "apply_safe_vram_ceiling"),
        patch.object(backend_mod, "protect_host_from_oom", return_value=True),
        patch.object(backend_mod, "ResourceGuard") as mock_guard,
        patch.object(backend_mod, "sample_cosmos_video_streaming", side_effect=_fake_sampler),
        patch.object(backend_mod.torch, "empty", side_effect=_fake_empty),
        patch.object(backend_mod.torch.cuda, "Event", side_effect=lambda: _FakeCudaEvent([])),
        patch.object(backend_mod.torch.cuda, "empty_cache"),
    ):
        mock_guard.return_value.check_preflight.return_value = SimpleNamespace(allowed=True, reason="", suggestion="")
        final_videos, done_steps = _run_cosmos_video_stream(
            facade=facade,  # type: ignore[arg-type]
            caps={},
            req=req,
            prompts=["a test prompt"],
            labels=["a"],
            seeds=[123],
            width=256,
            height=256,
            input_pil=None,
            cancel_event=cancel_event,
            emit=emitted.append,
        )

    assert done_steps == 2
    assert len(final_videos) == 1
    assert len(final_videos[0]) == 2
    assert len(fake_tensors) == 2
    assert all(not ft.cpu_called for ft in fake_tensors)
    assert len(emitted) >= 1
    required_keys = {"type", "run_id", "step", "total_steps", "stage", "decoder", "elapsed_ms", "step_ms", "is_video", "pil_videos"}
    for ev in emitted:
        assert required_keys.issubset(ev.keys())
        assert ev["type"] == "step"
        assert ev["run_id"] == "run-test-1"
        assert ev["is_video"] is True


def test_run_cosmos_video_stream_cancellation_flushes_cleanly_and_emits_no_stale() -> None:
    emitted: list[dict[str, Any]] = []
    cancel_event = threading.Event()
    gate = threading.Event()
    step0_entered = threading.Event()

    def _emit_fn(ev: dict[str, Any]) -> None:
        if ev["step"] == 0:
            step0_entered.set()
            gate.wait(timeout=5.0)
        emitted.append(ev)

    dec = TAEW21Decoder(latent_channels=16).eval()
    facade = _DummyFacade(tae=dec, device=torch.device("cpu"))

    def _cancelling_sampler(**kwargs: Any) -> torch.Tensor:
        emit_cb = kwargs["emit_video_preview"]
        lat = torch.randn((1, 16, 2, 4, 4), dtype=torch.float32)
        emit_cb(lat, 0, "noise", 32, 32)
        assert step0_entered.wait(timeout=2.0)
        emit_cb(lat, 0.5, "vid·½", 32, 32)
        cancel_event.set()
        gate.set()
        raise CancelledError("Cancelled")

    req = _make_req(steps=4, num_frames=9)
    with (
        patch.object(backend_mod, "protect_host_from_oom", return_value=True),
        patch.object(backend_mod, "sample_cosmos_video_streaming", side_effect=_cancelling_sampler),
    ):
        final_videos, done_steps = _run_cosmos_video_stream(
            facade=facade,  # type: ignore[arg-type]
            caps={},
            req=req,
            prompts=["a test prompt"],
            labels=["a"],
            seeds=[123],
            width=256,
            height=256,
            input_pil=None,
            cancel_event=cancel_event,
            emit=_emit_fn,
        )

    assert final_videos == []
    assert done_steps == 0
    assert all(ev["step"] != 0.5 for ev in emitted)


def test_presenter_double_flush_and_submit_after_flush() -> None:
    emitted: list[dict[str, Any]] = []
    presenter = _AsyncVideoFramePresenter(emit_fn=emitted.append)
    presenter.flush()
    presenter.flush()  # idempotent
    presenter.submit_gpu_uint8(torch.zeros((1, 2, 8, 8, 3), dtype=torch.uint8), {"step": 1})
    presenter.submit_pil_videos([[Image.new("RGB", (8, 8))]], {"step": 2})
    assert emitted == []
    assert len(presenter._pinned_pool) == 0


def test_run_cosmos_video_stream_final_wanvae_output_bit_exact() -> None:
    torch.manual_seed(99)
    final_latent = torch.randn((1, 16, 2, 4, 4), dtype=torch.float32)

    facade = _DummyFacade(tae=TAEW21Decoder(latent_channels=16).eval(), device=torch.device("cpu"))
    baseline_dec = facade.vae.decode(facade.latent_fmt.process_out(final_latent))
    baseline_videos = backend_mod._vae_video_to_pils(baseline_dec)

    def _fake_sampler(**kwargs: Any) -> torch.Tensor:
        emit_cb = kwargs["emit_video_preview"]
        emit_cb(final_latent, 0, "noise", 32, 32)
        emit_cb(final_latent, 1, "vid·tae", 32, 32)
        return final_latent.clone()

    emitted: list[dict[str, Any]] = []
    with (
        patch.object(backend_mod, "protect_host_from_oom", return_value=True),
        patch.object(backend_mod, "sample_cosmos_video_streaming", side_effect=_fake_sampler),
    ):
        actual_videos, done_steps = _run_cosmos_video_stream(
            facade=facade,  # type: ignore[arg-type]
            caps={},
            req=_make_req(steps=2, num_frames=9),
            prompts=["prompt"],
            labels=["p"],
            seeds=[7],
            width=256,
            height=256,
            input_pil=None,
            cancel_event=threading.Event(),
            emit=emitted.append,
        )

    assert done_steps == 2
    assert len(actual_videos) == len(baseline_videos)
    for bv, av in zip(baseline_videos, actual_videos):
        assert len(bv) == len(av)
        for bi, ai in zip(bv, av):
            np.testing.assert_array_equal(np.asarray(bi), np.asarray(ai))


# ---------------------------------------------------------------------------
# 4. _AsyncFramePresenter FIFO, byte-bounded pool, copy_ cleanup, cancel tests
# ---------------------------------------------------------------------------


def test_async_frame_presenter_fifo_pil_images_and_byte_bounded_pool() -> None:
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
    # Cap pool bytes to hold at most 2 buffers of shape (1, 8, 8, 3) = 192 bytes each
    single_buf_bytes = 1 * 8 * 8 * 3
    presenter._MAX_POOL_BYTES = 2 * single_buf_bytes

    main_tid = threading.get_ident()
    with (
        patch.object(backend_mod.torch, "empty", side_effect=_fake_empty),
        patch.object(backend_mod.torch.cuda, "Event", side_effect=lambda: _FakeCudaEvent(event_log)),
    ):
        shapes = [
            (1, 8, 8, 3),
            (1, 8, 12, 3),
            (1, 8, 16, 3),
        ]
        for idx, shp in enumerate(shapes):
            raw = torch.full(shp, 30 + idx * 40, dtype=torch.uint8)
            presenter.submit_gpu_uint8(_FakeCudaTensor(raw), {"type": "step", "step": idx + 1})  # type: ignore[arg-type]
            deadline = time.perf_counter() + 2.0
            while len(emitted) < idx + 1 and time.perf_counter() < deadline:
                time.sleep(0.005)
            with presenter._pool_lock:
                assert presenter._pool_bytes <= presenter._MAX_POOL_BYTES
                assert len(presenter._pinned_pool) <= presenter._MAX_POOL_SHAPES

        # Repeated submissions of the last shape should reuse the pooled buffer without new allocations
        before_allocs = len(alloc_log)
        for rep in range(3):
            raw = torch.full(shapes[-1], 180 + rep, dtype=torch.uint8)
            presenter.submit_gpu_uint8(_FakeCudaTensor(raw), {"type": "step", "step": 10 + rep})  # type: ignore[arg-type]
            deadline = time.perf_counter() + 2.0
            while len(emitted) < 3 + rep + 1 and time.perf_counter() < deadline:
                time.sleep(0.005)
        assert len(alloc_log) == before_allocs

    presenter.flush()

    assert [ev["step"] for ev in emitted] == [1, 2, 3, 10, 11, 12]
    for ev in emitted:
        assert "pil_images" in ev and "pil_videos" not in ev
        assert len(ev["pil_images"]) == 1
    assert np.asarray(emitted[0]["pil_images"][0])[0, 0, 0] == 30
    assert np.asarray(emitted[-1]["pil_images"][0])[0, 0, 0] == 182
    assert len(presenter._pinned_pool) == 0
    assert presenter._pool_bytes == 0
    assert all(all(nb is True for nb in b.copy_calls) for b in created_bufs)
    rec_tids = [tid for kind, tid in event_log if kind == "record"]
    sync_tids = [tid for kind, tid in event_log if kind == "synchronize"]
    assert len(rec_tids) == 6 and len(sync_tids) == 6
    assert all(tid == main_tid for tid in rec_tids)
    assert all(tid != main_tid for tid in sync_tids)


def test_async_frame_presenter_copy_failure_releases_pinned_buffer() -> None:
    emitted: list[dict[str, Any]] = []
    alloc_log: list[tuple[int, ...]] = []
    fail_once = {"flag": True}

    class _FailingOncePinnedBuffer(_FakePinnedBuffer):
        def copy_(self, src: Any, non_blocking: bool = False) -> "_FailingOncePinnedBuffer":  # type: ignore[override]
            if fail_once["flag"]:
                fail_once["flag"] = False
                raise RuntimeError("simulated D2H copy failure")
            super().copy_(src, non_blocking=non_blocking)
            return self

    def _fake_empty(shape: tuple[int, ...], *, dtype: Any = None, pin_memory: bool = False) -> _FailingOncePinnedBuffer:
        return _FailingOncePinnedBuffer(shape, alloc_log=alloc_log)

    presenter = _AsyncFramePresenter(emit_fn=emitted.append)
    shape = (1, 8, 8, 3)

    with (
        patch.object(backend_mod.torch, "empty", side_effect=_fake_empty),
        patch.object(backend_mod.torch.cuda, "Event", side_effect=lambda: _FakeCudaEvent([])),
    ):
        with pytest.raises(RuntimeError, match="simulated D2H copy failure"):
            presenter.submit_gpu_uint8(
                _FakeCudaTensor(torch.full(shape, 77, dtype=torch.uint8)),  # type: ignore[arg-type]
                {"type": "step", "step": 1},
            )
        # Failed copy_ must have returned the pinned buffer to the pool immediately
        with presenter._pool_lock:
            assert len(presenter._pinned_pool.get(shape, [])) == 1
            assert presenter._pool_bytes == 1 * 8 * 8 * 3

        # Next submission of the same shape reuses the released buffer without allocating another
        presenter.submit_gpu_uint8(
            _FakeCudaTensor(torch.full(shape, 99, dtype=torch.uint8)),  # type: ignore[arg-type]
            {"type": "step", "step": 2},
        )
        presenter.flush()

    assert len(alloc_log) == 1
    assert [ev["step"] for ev in emitted] == [2]
    assert np.asarray(emitted[0]["pil_images"][0])[0, 0, 0] == 99
    assert len(presenter._pinned_pool) == 0


def test_async_frame_presenter_cancel_event_short_circuits() -> None:
    emitted: list[dict[str, Any]] = []
    cancel_event = threading.Event()
    step1_entered = threading.Event()
    release_step1 = threading.Event()
    alloc_log: list[tuple[int, ...]] = []

    def _emit_fn(ev: dict[str, Any]) -> None:
        if ev["step"] == 1:
            step1_entered.set()
            release_step1.wait(timeout=5.0)
        emitted.append(ev)

    presenter = _AsyncFramePresenter(emit_fn=_emit_fn, cancel_event=cancel_event)
    shape = (1, 8, 8, 3)
    with (
        patch.object(backend_mod.torch, "empty", side_effect=lambda s, **kw: _FakePinnedBuffer(s, alloc_log=alloc_log)),
        patch.object(backend_mod.torch.cuda, "Event", side_effect=lambda: _FakeCudaEvent([])),
    ):
        presenter.submit_gpu_uint8(_FakeCudaTensor(torch.full(shape, 1, dtype=torch.uint8)), {"step": 1})  # type: ignore[arg-type]
        assert step1_entered.wait(timeout=2.0)
        presenter.submit_gpu_uint8(_FakeCudaTensor(torch.full(shape, 2, dtype=torch.uint8)), {"step": 2})  # type: ignore[arg-type]
        cancel_event.set()
        allocs_before_post_cancel = len(alloc_log)
        presenter.submit_gpu_uint8(_FakeCudaTensor(torch.full(shape, 3, dtype=torch.uint8)), {"step": 3})  # type: ignore[arg-type]
        assert len(alloc_log) == allocs_before_post_cancel
        release_step1.set()
        presenter.flush(drop_pending=True)

    assert [ev["step"] for ev in emitted] == [1]
    assert len(presenter._pinned_pool) == 0


# ---------------------------------------------------------------------------
# 5. _run_wan22_video_stream cancellation, VAE parity, and explicit offload
# ---------------------------------------------------------------------------


class _DummyWan22DiT(Wan22TI2VDiT):
    """Minimal subclass satisfying isinstance(facade.dit, Wan22TI2VDiT)."""

    def __init__(self) -> None:
        torch.nn.Module.__init__(self)


class _DummyWan22VAE:
    def __init__(self) -> None:
        self.to_calls: list[Any] = []

    def to(self, *args: Any, **kwargs: Any) -> "_DummyWan22VAE":
        self.to_calls.append(args[0] if args else kwargs.get("device"))
        return self

    def encode(self, img_t: torch.Tensor) -> torch.Tensor:
        b, _c, t_l, h, w = img_t.shape
        return torch.zeros((b, 48, t_l, max(1, h // 16), max(1, w // 16)), dtype=torch.float32)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        # Deterministic decode: (B, 48, T_lat, H, W) -> (B, 3, T_lat, 8H, 8W) in [-1, 1]
        b, _c, t_l, h, w = z.shape
        out = torch.zeros((b, 3, t_l, h * 8, w * 8), dtype=torch.float32)
        out[:, 0] = z[:, 0].clamp(-1.0, 1.0).repeat_interleave(8, dim=-2).repeat_interleave(8, dim=-1)
        out[:, 1] = z[:, 1].clamp(-1.0, 1.0).repeat_interleave(8, dim=-2).repeat_interleave(8, dim=-1)
        return out


class _DummyWan22Facade:
    def __init__(self, *, device: Any = None) -> None:
        self.is_video_model = True
        self.is_wan22_video = True
        self.device = device if device is not None else torch.device("cpu")
        self.dtype = torch.float32
        self.dit = _DummyWan22DiT()
        self.vae = _DummyWan22VAE()
        self.tae = None
        self.latent_fmt = _DummyLatentFmt()
        self.move_only_calls: list[str] = []

    def encode_prompt_cached(self, prompt: str) -> torch.Tensor:
        return torch.zeros((1, 4, 8), dtype=torch.float32)

    def _module_on_gpu(self, mod: Any) -> bool:
        return self.device.type == "cuda"

    def _move_only(self, name: str) -> None:
        self.move_only_calls.append(name)


def test_run_wan22_video_stream_cancellation_flushes_cleanly_and_emits_no_stale() -> None:
    emitted: list[dict[str, Any]] = []
    cancel_event = threading.Event()
    gate = threading.Event()
    step0_entered = threading.Event()

    def _emit_fn(ev: dict[str, Any]) -> None:
        if ev["step"] == 0:
            step0_entered.set()
            gate.wait(timeout=5.0)
        emitted.append(ev)

    facade = _DummyWan22Facade(device=torch.device("cpu"))

    def _cancelling_sampler(**kwargs: Any) -> torch.Tensor:
        emit_cb = kwargs["emit_video_preview"]
        lat = torch.randn((1, 48, 2, 4, 4), dtype=torch.float32)
        emit_cb(lat, 0, "noise", 64, 64)
        assert step0_entered.wait(timeout=2.0)
        emit_cb(lat, 0.5, "vid·½", 64, 64)
        cancel_event.set()
        gate.set()
        raise CancelledError("Cancelled")

    req = _make_req(steps=4, num_frames=9)
    with (
        patch.object(backend_mod, "protect_host_from_oom", return_value=True),
        patch.object(backend_mod, "sample_wan22_video_streaming", side_effect=_cancelling_sampler),
    ):
        final_videos, done_steps = _run_wan22_video_stream(
            facade=facade,  # type: ignore[arg-type]
            caps={},
            req=req,
            prompts=["a test prompt"],
            labels=["a"],
            seeds=[123],
            width=256,
            height=256,
            input_pil=None,
            cancel_event=cancel_event,
            emit=_emit_fn,
        )

    assert final_videos == []
    assert done_steps == 0
    assert all(ev["step"] != 0.5 for ev in emitted)


def test_run_wan22_video_stream_final_vae_output_bit_exact() -> None:
    torch.manual_seed(101)
    final_latent = torch.randn((1, 48, 2, 4, 4), dtype=torch.float32)

    facade = _DummyWan22Facade(device=torch.device("cpu"))
    baseline_dec = facade.vae.decode(facade.latent_fmt.process_out(final_latent))
    baseline_videos = backend_mod._vae_video_to_pils(baseline_dec)

    def _fake_sampler(**kwargs: Any) -> torch.Tensor:
        emit_cb = kwargs["emit_video_preview"]
        emit_cb(final_latent, 0, "noise", 64, 64)
        emit_cb(final_latent, 1, "vid·rgb", 64, 64)
        return final_latent.clone()

    emitted: list[dict[str, Any]] = []
    with (
        patch.object(backend_mod, "protect_host_from_oom", return_value=True),
        patch.object(backend_mod, "sample_wan22_video_streaming", side_effect=_fake_sampler),
    ):
        actual_videos, done_steps = _run_wan22_video_stream(
            facade=facade,  # type: ignore[arg-type]
            caps={},
            req=_make_req(steps=2, num_frames=9),
            prompts=["prompt"],
            labels=["p"],
            seeds=[7],
            width=256,
            height=256,
            input_pil=None,
            cancel_event=threading.Event(),
            emit=emitted.append,
        )

    assert done_steps == 2
    assert len(actual_videos) == len(baseline_videos)
    for bv, av in zip(baseline_videos, actual_videos):
        assert len(bv) == len(av)
        for bi, ai in zip(bv, av):
            np.testing.assert_array_equal(np.asarray(bi), np.asarray(ai))
    assert len(emitted) >= 1
    required_keys = {"type", "run_id", "step", "total_steps", "stage", "decoder", "elapsed_ms", "step_ms", "is_video", "pil_videos"}
    for ev in emitted:
        assert required_keys.issubset(ev.keys())
        assert ev["decoder"] == "latent_rgb"
        assert ev["is_video"] is True


def test_run_wan22_video_stream_input_pil_explicit_offload_and_preflight() -> None:
    class _FakeCudaTensorInput(torch.Tensor):
        def to(self, *args: Any, **kwargs: Any) -> torch.Tensor:  # type: ignore[override]
            kwargs.pop("device", None)
            if args and isinstance(args[0], _FakeCudaDevice):
                args = args[1:]
            return super().to(*args, **kwargs)

    facade = _DummyWan22Facade(device=_FakeCudaDevice())
    dit_to_calls: list[Any] = []
    facade.dit.to = lambda *a, **kw: (dit_to_calls.append(a[0] if a else kw.get("device")), facade.dit)[1]  # type: ignore[assignment]
    facade.encode_prompt_cached = lambda p: torch.zeros((1, 4, 8), dtype=torch.float32).as_subclass(_FakeCudaTensorInput)  # type: ignore[assignment]

    orig_from_numpy = backend_mod.torch.from_numpy

    def _fake_from_numpy(arr: np.ndarray) -> torch.Tensor:
        return orig_from_numpy(arr).as_subclass(_FakeCudaTensorInput)

    captured_frame0: list[torch.Tensor | None] = []

    def _fake_sampler(**kwargs: Any) -> torch.Tensor:
        captured_frame0.append(kwargs["cond_frame0_lat_in"])
        return torch.zeros((1, 48, 2, 4, 4), dtype=torch.float32).as_subclass(_FakeCudaTensorInput)

    with (
        patch.object(backend_mod, "apply_safe_vram_ceiling") as mock_ceiling,
        patch.object(backend_mod, "protect_host_from_oom", return_value=True),
        patch.object(backend_mod, "ResourceGuard") as mock_guard,
        patch.object(backend_mod, "sample_wan22_video_streaming", side_effect=_fake_sampler),
        patch.object(backend_mod.torch, "from_numpy", side_effect=_fake_from_numpy),
        patch.object(backend_mod.torch.cuda, "empty_cache"),
    ):
        mock_guard.return_value.check_preflight.return_value = SimpleNamespace(allowed=True, reason="", suggestion="")
        final_videos, done_steps = _run_wan22_video_stream(
            facade=facade,  # type: ignore[arg-type]
            caps={},
            req=_make_req(steps=2, num_frames=9),
            prompts=["prompt"],
            labels=["p"],
            seeds=[7],
            width=256,
            height=256,
            input_pil=Image.new("RGB", (64, 64), (100, 120, 140)),
            cancel_event=threading.Event(),
            emit=lambda _ev: None,
        )

    assert done_steps == 2
    assert len(final_videos) == 1
    assert captured_frame0[0] is not None
    # Explicit VRAM preflight ceiling and spatial_stride=32
    mock_ceiling.assert_called_once_with(0.78, reserve_gb=2.2)
    mock_guard.return_value.check_preflight.assert_called_once_with(
        "video_gen",
        model_loaded=True,
        width=256,
        height=256,
        num_frames=9,
        is_video=True,
        spatial_stride=32,
    )
    # Explicit DiT and VAE CPU offloads: once around input_pil encode, once around final 3D VAE decode
    assert dit_to_calls == ["cpu", "cpu"]
    assert facade.vae.to_calls == ["cpu", "cpu"]

