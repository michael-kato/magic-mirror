"""
Unit and regression tests for _AsyncFramePresenter integration in
native_runtime/consistent_char.py (run_consistent_cosmos_panels).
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
from native_runtime import consistent_char as cc_mod
from native_runtime.backend import _AsyncFramePresenter
from native_runtime.consistent_char import run_consistent_cosmos_panels
from native_runtime.cosmos_dit import CosmosImageDiT
from native_runtime.sampler import CancelledError
from native_runtime.taew21 import TAEW21Decoder
from native_runtime.tiny_cpu_decode import TieredTinyCPUDecoder


# ---------------------------------------------------------------------------
# Helpers for simulating CUDA tensors / events / pinned memory on CPU hosts
# ---------------------------------------------------------------------------


class _FakeCudaDevice:
    type = "cuda"


class _FakeCudaTensor:
    """
    Lightweight proxy around a CPU uint8 tensor that reports device.type == 'cuda'
    and fails loudly if .cpu() or .numpy() is called synchronously on it.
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
    and tracks pinned allocation count without requiring a physical CUDA device.
    """

    @staticmethod
    def __new__(cls, shape: tuple[int, ...], *, alloc_log: list[tuple[int, ...]] | None = None):
        base = _ORIG_TORCH_EMPTY(shape, dtype=torch.uint8)
        obj = base.as_subclass(cls)
        obj.copy_calls = []  # type: ignore[attr-defined]
        if alloc_log is not None:
            alloc_log.append(tuple(shape))
        return obj

    def copy_(self, src: Any, non_blocking: bool = False) -> _FakePinnedBuffer:  # type: ignore[override]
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


class _StubCosmosDiT(CosmosImageDiT):
    """Fast deterministic CosmosImageDiT stub."""

    def __init__(self, num_blocks: int = 6) -> None:
        torch.nn.Module.__init__(self)
        self.blocks = [SimpleNamespace(self_attn=SimpleNamespace(_shared_kv=None)) for _ in range(num_blocks)]

    def forward(self, x: torch.Tensor, t: torch.Tensor, context: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        return torch.zeros_like(x)


class _StubVAE:
    def decode_2d(self, z: torch.Tensor) -> torch.Tensor:
        b, _c, lh, lw = z.shape
        return torch.zeros((b, 3, lh * 8, lw * 8), dtype=torch.float32)


def _make_stub_facade(
    *,
    tae: Any = None,
    vae: Any = None,
    cpu_decode_default: bool = False,
) -> SimpleNamespace:
    return SimpleNamespace(
        device=torch.device("cpu"),
        dtype=torch.float32,
        dit=_StubCosmosDiT(),
        text_encoder=torch.nn.Identity(),
        vae=vae if vae is not None else _StubVAE(),
        tae=tae,
        tae_path=None,
        cpu_decode_default=cpu_decode_default,
        cpu_decoder=TieredTinyCPUDecoder(family="wan21", tier="micro"),
        latent_fmt=SimpleNamespace(process_in=lambda x: x, process_out=lambda x: x),
        encode_prompt_cached=lambda _p: torch.zeros((1, 4, 8), dtype=torch.float32),
        _move_only=lambda _k: None,
        _module_on_gpu=lambda _m: False,
    )


EXPECTED_STEP_EVENT_KEYS = {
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


# ---------------------------------------------------------------------------
# 1. Fake CUDA tensor tests for taew21 and latent_rgb preview paths
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_tae", [True, False])
def test_cuda_step_previews_use_non_blocking_copy_and_worker_event_sync(
    use_tae: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Fake CUDA preview tensors must never have .cpu()/.numpy() called on the denoising thread,
    must copy into pooled pinned buffers with non_blocking=True, and must record CUDA events on
    the denoising thread and synchronize them on the presenter worker thread.
    """
    monkeypatch.delenv("MAGIC_MIRROR_CPU_DECODE", raising=False)
    steps = 5
    n_panels = 3
    main_tid = threading.get_ident()
    event_log: list[tuple[str, int]] = []
    alloc_log: list[tuple[int, ...]] = []
    created_bufs: list[_FakePinnedBuffer] = []
    tae_gpu_calls: list[bool] = []
    rgb_gpu_calls = 0
    created_presenters: list[_AsyncFramePresenter] = []
    expected_rgb_payloads: list[torch.Tensor] = []
    expected_tae_payloads: list[torch.Tensor] = []

    class _FakeGpuTAE:
        def decode_to_uint8_gpu(self, z: torch.Tensor) -> _FakeCudaTensor:
            tae_gpu_calls.append(not torch.is_grad_enabled())
            val = (len(tae_gpu_calls) * 31) % 256
            raw = torch.full((z.shape[0], 32, 32, 3), val, dtype=torch.uint8)
            expected_tae_payloads.append(raw)
            return _FakeCudaTensor(raw)

        def decode_to_pils(self, _z: torch.Tensor) -> list[Image.Image]:
            raise AssertionError("decode_to_pils must not be called when decode_to_uint8_gpu is available")

    def _fake_latent_to_rgb_uint8_gpu(
        latents: torch.Tensor, target_w: int, target_h: int, max_preview_side: int = 256
    ) -> _FakeCudaTensor:
        nonlocal rgb_gpu_calls
        rgb_gpu_calls += 1
        val = (rgb_gpu_calls * 19) % 256
        raw = torch.full((latents.shape[0], 32, 32, 3), val, dtype=torch.uint8)
        expected_rgb_payloads.append(raw)
        return _FakeCudaTensor(raw)

    def _fake_empty(shape: tuple[int, ...], *, dtype: Any = None, pin_memory: bool = False) -> _FakePinnedBuffer:
        assert dtype == torch.uint8
        assert pin_memory is True
        buf = _FakePinnedBuffer(shape, alloc_log=alloc_log)
        created_bufs.append(buf)
        return buf

    orig_presenter_cls = _AsyncFramePresenter

    class _SpyPresenter(orig_presenter_cls):
        def __init__(self, emit_fn: Any) -> None:
            super().__init__(emit_fn)
            created_presenters.append(self)

    facade = _make_stub_facade(tae=_FakeGpuTAE() if use_tae else None, cpu_decode_default=False)
    emitted: list[dict[str, Any]] = []
    emit_tids: list[int] = []

    def _emit(ev: dict[str, Any]) -> None:
        emit_tids.append(threading.get_ident())
        emitted.append(ev)

    with (
        patch.object(cc_mod, "_AsyncFramePresenter", _SpyPresenter),
        patch.object(cc_mod, "latent_to_rgb_uint8_gpu", side_effect=_fake_latent_to_rgb_uint8_gpu),
        patch.object(backend_mod.torch, "empty", side_effect=_fake_empty),
        patch.object(backend_mod.torch.cuda, "Event", side_effect=lambda: _FakeCudaEvent(event_log)),
    ):
        pils = run_consistent_cosmos_panels(
            facade,
            panel_prompts=[f"panel {i}" for i in range(n_panels)],
            character_prompt="hero",
            negative_prompt="",
            seeds=[1, 2, 3],
            width=256,
            height=256,
            steps=steps,
            cfg=1.0,
            consistency=0.65,
            layout_steps=1,
            preview_decoder="vae",
            emit=_emit,
            run_id="cuda-async-test",
        )

    assert len(pils) == n_panels
    assert len(created_presenters) == 1
    presenter = created_presenters[0]
    # Presenter thread exited cleanly and pinned pool was cleared on flush
    assert not presenter._thread.is_alive()
    assert len(presenter._pinned_pool) == 0

    # Steps emitted: step 0 ("noise") + steps 1..(steps-1) -> total `steps` events
    assert len(emitted) == steps
    assert [ev["step"] for ev in emitted] == list(range(steps))
    for ev in emitted:
        assert set(ev.keys()) == EXPECTED_STEP_EVENT_KEYS
        assert ev["type"] == "step"
        assert ev["run_id"] == "cuda-async-test"
        assert ev["total_steps"] == steps
        assert ev["is_video"] is False
        assert len(ev["pil_images"]) == n_panels

    if use_tae:
        # Step 0 uses latent_rgb, steps 1..steps-1 use taew21 under inference_mode
        assert rgb_gpu_calls == 1
        assert len(tae_gpu_calls) == steps - 1
        assert all(tae_gpu_calls)
        assert emitted[0]["decoder"] == "latent_rgb"
        assert all(ev["decoder"] == "taew21" for ev in emitted[1:])
        np.testing.assert_array_equal(np.asarray(emitted[0]["pil_images"][0]), expected_rgb_payloads[0][0].numpy())
        for idx in range(1, steps):
            np.testing.assert_array_equal(
                np.asarray(emitted[idx]["pil_images"][0]), expected_tae_payloads[idx - 1][0].numpy()
            )
    else:
        assert rgb_gpu_calls == steps
        assert len(tae_gpu_calls) == 0
        assert all(ev["decoder"] == "latent_rgb" for ev in emitted)
        for idx in range(steps):
            np.testing.assert_array_equal(
                np.asarray(emitted[idx]["pil_images"][0]), expected_rgb_payloads[idx][0].numpy()
            )

    # Every pinned host copy used non_blocking=True
    assert created_bufs
    assert all(all(nb is True for nb in b.copy_calls) for b in created_bufs)

    # CUDA events recorded on denoising thread, synchronized on presenter worker thread
    rec_tids = [tid for kind, tid in event_log if kind == "record"]
    sync_tids = [tid for kind, tid in event_log if kind == "synchronize"]
    assert len(rec_tids) == steps
    assert len(sync_tids) == steps
    assert all(tid == main_tid for tid in rec_tids)
    assert all(tid != main_tid for tid in sync_tids)
    # UI emit ran on background presenter thread, never the denoising thread
    assert all(tid != main_tid for tid in emit_tids)


# ---------------------------------------------------------------------------
# 2. Delivery-before-return, event ordering, and flush on normal / cancel / error
# ---------------------------------------------------------------------------


def test_all_queued_previews_delivered_before_return_with_slow_emit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Slow emit callback must finish draining all queued step previews before run_consistent_cosmos_panels returns."""
    monkeypatch.delenv("MAGIC_MIRROR_CPU_DECODE", raising=False)
    facade = _make_stub_facade(tae=None, cpu_decode_default=False)
    emitted_steps: list[float] = []
    flush_calls = 0
    orig_flush = _AsyncFramePresenter.flush

    def _spy_flush(self: _AsyncFramePresenter) -> None:
        nonlocal flush_calls
        flush_calls += 1
        orig_flush(self)

    def _slow_emit(ev: dict[str, Any]) -> None:
        time.sleep(0.015)
        emitted_steps.append(ev["step"])

    with patch.object(_AsyncFramePresenter, "flush", _spy_flush):
        pils = run_consistent_cosmos_panels(
            facade,
            panel_prompts=["p0", "p1"],
            character_prompt="hero",
            negative_prompt="",
            seeds=[10, 20],
            width=128,
            height=128,
            steps=5,
            cfg=1.0,
            consistency=0.5,
            emit=_slow_emit,
            run_id="slow-emit-order",
        )

    assert len(pils) == 2
    assert flush_calls == 1
    assert emitted_steps == [0, 1, 2, 3, 4]


def test_presenter_flushed_and_thread_stopped_on_cancelled_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CancelledError mid-run must still flush the presenter in finally and stop the background thread."""
    monkeypatch.delenv("MAGIC_MIRROR_CPU_DECODE", raising=False)
    facade = _make_stub_facade(tae=None, cpu_decode_default=False)
    cancel_ev = threading.Event()
    emitted: list[dict[str, Any]] = []
    created_presenters: list[_AsyncFramePresenter] = []
    flush_calls = 0
    orig_flush = _AsyncFramePresenter.flush
    orig_forward = facade.dit.forward
    fwd_count = 0

    def _cancelling_forward(x: torch.Tensor, t: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        nonlocal fwd_count
        fwd_count += 1
        if fwd_count >= 2:
            cancel_ev.set()
        return orig_forward(x, t, context)

    class _SpyPresenter(_AsyncFramePresenter):
        def __init__(self, emit_fn: Any) -> None:
            super().__init__(emit_fn)
            created_presenters.append(self)

        def flush(self) -> None:
            nonlocal flush_calls
            flush_calls += 1
            orig_flush(self)

    with (
        patch.object(cc_mod, "_AsyncFramePresenter", _SpyPresenter),
        patch.object(facade.dit, "forward", side_effect=_cancelling_forward),
    ):
        with pytest.raises(CancelledError):
            run_consistent_cosmos_panels(
                facade,
                panel_prompts=["p0", "p1"],
                character_prompt="hero",
                negative_prompt="",
                seeds=[1, 2],
                width=128,
                height=128,
                steps=6,
                cfg=1.0,
                cancel_event=cancel_ev,
                emit=emitted.append,
                run_id="cancel-flush",
            )

    assert len(created_presenters) == 1
    assert flush_calls == 1
    assert not created_presenters[0]._thread.is_alive()
    assert len(created_presenters[0]._pinned_pool) == 0
    # Step 0 was queued before cancellation and must have been drained cleanly
    assert len(emitted) >= 1
    assert emitted[0]["step"] == 0


def test_presenter_flushed_on_unexpected_exception(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unexpected exceptions during denoising must also flush the presenter without leaking threads."""
    monkeypatch.delenv("MAGIC_MIRROR_CPU_DECODE", raising=False)
    facade = _make_stub_facade(tae=None, cpu_decode_default=False)
    created_presenters: list[_AsyncFramePresenter] = []
    flush_calls = 0
    orig_flush = _AsyncFramePresenter.flush

    class _SpyPresenter(_AsyncFramePresenter):
        def __init__(self, emit_fn: Any) -> None:
            super().__init__(emit_fn)
            created_presenters.append(self)

        def flush(self) -> None:
            nonlocal flush_calls
            flush_calls += 1
            orig_flush(self)

    with (
        patch.object(cc_mod, "_AsyncFramePresenter", _SpyPresenter),
        patch.object(facade.dit, "forward", side_effect=RuntimeError("boom")),
    ):
        with pytest.raises(RuntimeError, match="boom"):
            run_consistent_cosmos_panels(
                facade,
                panel_prompts=["p0", "p1"],
                character_prompt="hero",
                negative_prompt="",
                seeds=[1, 2],
                width=128,
                height=128,
                steps=4,
                cfg=1.0,
                emit=lambda _ev: None,
                run_id="err-flush",
            )

    assert len(created_presenters) == 1
    assert flush_calls == 1
    assert not created_presenters[0]._thread.is_alive()


# ---------------------------------------------------------------------------
# 3. tiny_cpu path, emit=None, and real TAEW21Decoder parity
# ---------------------------------------------------------------------------


def test_tiny_cpu_routes_through_submit_pils(monkeypatch: pytest.MonkeyPatch) -> None:
    """tiny_cpu mode must call cpu_decoder.decode_preview and submit PILs via presenter.submit_pils."""
    monkeypatch.delenv("MAGIC_MIRROR_CPU_DECODE", raising=False)
    facade = _make_stub_facade(tae=None, cpu_decode_default=True)
    submit_pils_calls = 0
    submit_gpu_calls = 0
    orig_submit_pils = _AsyncFramePresenter.submit_pils
    orig_submit_gpu = _AsyncFramePresenter.submit_gpu_uint8

    def _spy_pils(self: _AsyncFramePresenter, pils: list[Image.Image], ev_meta: dict[str, Any]) -> None:
        nonlocal submit_pils_calls
        submit_pils_calls += 1
        orig_submit_pils(self, pils, ev_meta)

    def _spy_gpu(self: _AsyncFramePresenter, u8: torch.Tensor, ev_meta: dict[str, Any]) -> None:
        nonlocal submit_gpu_calls
        submit_gpu_calls += 1
        orig_submit_gpu(self, u8, ev_meta)

    emitted: list[dict[str, Any]] = []
    with (
        patch.object(_AsyncFramePresenter, "submit_pils", _spy_pils),
        patch.object(_AsyncFramePresenter, "submit_gpu_uint8", _spy_gpu),
    ):
        pils = run_consistent_cosmos_panels(
            facade,
            panel_prompts=["p0", "p1"],
            character_prompt="hero",
            negative_prompt="",
            seeds=[1, 2],
            width=128,
            height=128,
            steps=4,
            cfg=1.0,
            preview_decoder="tiny_cpu",
            emit=emitted.append,
            run_id="tiny-cpu-async",
        )

    assert len(pils) == 2
    assert submit_pils_calls == 4
    assert submit_gpu_calls == 0
    assert len(emitted) == 4
    assert all(set(ev.keys()) == EXPECTED_STEP_EVENT_KEYS for ev in emitted)
    assert all(ev["decoder"] == "tiny_cpu_micro" for ev in emitted)


def test_emit_none_does_not_instantiate_presenter(monkeypatch: pytest.MonkeyPatch) -> None:
    """When emit is None, _AsyncFramePresenter must not be instantiated."""
    monkeypatch.delenv("MAGIC_MIRROR_CPU_DECODE", raising=False)
    facade = _make_stub_facade(tae=None, cpu_decode_default=False)
    with patch.object(cc_mod, "_AsyncFramePresenter") as mock_presenter:
        pils = run_consistent_cosmos_panels(
            facade,
            panel_prompts=["p0", "p1"],
            character_prompt="hero",
            negative_prompt="",
            seeds=[1, 2],
            width=128,
            height=128,
            steps=4,
            cfg=1.0,
            emit=None,
        )
    assert len(pils) == 2
    mock_presenter.assert_not_called()


def test_real_taew21_async_preview_matches_decode_to_pils_and_preserves_final_outputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real TAEW21Decoder uses decode_to_uint8_gpu -> submit_gpu_uint8 with exact PIL parity and identical final outputs."""
    monkeypatch.delenv("MAGIC_MIRROR_CPU_DECODE", raising=False)
    torch.manual_seed(0)
    tae = TAEW21Decoder(latent_channels=16).eval()
    facade_with_emit = _make_stub_facade(tae=tae, cpu_decode_default=False)
    facade_no_emit = _make_stub_facade(tae=tae, cpu_decode_default=False)
    emitted: list[dict[str, Any]] = []

    kwargs: dict[str, Any] = dict(
        panel_prompts=["p0", "p1"],
        character_prompt="hero",
        negative_prompt="",
        seeds=[41, 42],
        width=64,
        height=64,
        steps=4,
        cfg=1.0,
        consistency=0.65,
        layout_steps=1,
        preview_decoder="vae",
    )

    with patch.object(tae, "decode_to_pils", side_effect=AssertionError("decode_to_pils should not be called")):
        pils_emit = run_consistent_cosmos_panels(facade_with_emit, emit=emitted.append, **kwargs)
    pils_no_emit = run_consistent_cosmos_panels(facade_no_emit, emit=None, **kwargs)

    assert len(emitted) == 4
    assert emitted[0]["decoder"] == "latent_rgb"
    assert [ev["decoder"] for ev in emitted[1:]] == ["taew21", "taew21", "taew21"]
    assert len(pils_emit) == len(pils_no_emit) == 2
    for im_a, im_b in zip(pils_emit, pils_no_emit, strict=True):
        np.testing.assert_array_equal(np.asarray(im_a), np.asarray(im_b))
