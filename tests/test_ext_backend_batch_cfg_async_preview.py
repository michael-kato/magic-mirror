"""
Unit and regression tests for batched CFG when half_step_cfg is off and
asynchronous preview offloading via _AsyncFramePresenter in ext_backend.py.
"""
from __future__ import annotations

import inspect
import threading
import time
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
import torch
from PIL import Image

import ext_backend
from native_runtime import backend as backend_mod
from native_runtime.backend import _AsyncFramePresenter
from native_runtime.wan_vae import latent_to_rgb_pils, latent_to_rgb_uint8_gpu


# ---------------------------------------------------------------------------
# Helpers for simulating CUDA / MPS tensors and external backend stubs
# ---------------------------------------------------------------------------


class _FakeInterrupt(Exception):
    pass


class _FakeDevice:
    def __init__(self, dev_type: str) -> None:
        self.type = dev_type

    def __str__(self) -> str:
        return self.type


class _FakeCudaTensor:
    """
    Proxy around a CPU uint8 tensor that reports device.type == 'cuda' and
    fails loudly if .cpu() or .numpy() is called synchronously on it.
    """

    def __init__(self, data: torch.Tensor) -> None:
        self._data = data.contiguous()
        self.device = _FakeDevice("cuda")
        self.shape = self._data.shape
        self.dtype = self._data.dtype

    def cpu(self) -> torch.Tensor:
        raise AssertionError("Synchronous .cpu() called on CUDA preview tensor on sampling thread!")

    def numpy(self) -> np.ndarray:
        raise AssertionError("Direct .numpy() called on CUDA preview tensor on sampling thread!")


class _FakeMpsTensor(torch.Tensor):
    """
    Tensor subclass that reports device.type == 'mps' and tracks .cpu() calls
    so we can verify MPS fallback works off the sampling thread without pinned CUDA memory.
    """

    @staticmethod
    def __new__(cls, data: torch.Tensor):
        obj = data.contiguous().as_subclass(cls)
        obj._cpu_call_tids = []  # type: ignore[attr-defined]
        return obj

    @property
    def device(self) -> Any:  # type: ignore[override]
        return _FakeDevice("mps")

    def cpu(self, *args: Any, **kwargs: Any) -> torch.Tensor:  # type: ignore[override]
        self._cpu_call_tids.append(threading.get_ident())  # type: ignore[attr-defined]
        return torch.Tensor(self.as_subclass(torch.Tensor))


_ORIG_TORCH_EMPTY = torch.empty


class _FakePinnedBuffer(torch.Tensor):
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

    def record(self) -> None:
        self._log.append(("record", threading.get_ident()))

    def synchronize(self) -> None:
        self._log.append(("synchronize", threading.get_ident()))


def _make_stub_external_env(
    *,
    cancel_on_step: int | None = None,
    raise_on_step: int | None = None,
    calc_cond_delay_s: float = 0.0,
) -> tuple[Any, dict[str, Any], SimpleNamespace, list[dict[str, Any]]]:
    """
    Build deterministic stubs for (_sd, sample, cs, mm, _utils, _root) and facade/caps/req
    so run_external_stream can be exercised end-to-end without an external checkout.
    """
    calc_calls: list[dict[str, Any]] = []

    class _FakeModelPatcher:
        def __init__(self) -> None:
            self.model = SimpleNamespace(latent_format=None)
            self.model_options: dict[str, Any] = {}

        def clone(self) -> "_FakeModelPatcher":
            cloned = _FakeModelPatcher()
            cloned.model = self.model
            cloned.model_options = dict(self.model_options)
            return cloned

    class _FakeClip:
        def tokenize(self, text: str) -> str:
            return text

        def encode_from_tokens_scheduled(self, text: str) -> list[Any]:
            val = 1.0 if text else -0.5
            return [[torch.full((1, 4, 8), val, dtype=torch.float32), {"tag": text or "neg"}]]

    class _FakeVae:
        downscale_ratio = 8
        latent_dim = 2

        def decode(self, z: torch.Tensor) -> torch.Tensor:
            # Deterministic BHWC image in [0, 1] from latent z
            b, _c, h, w = z.shape
            base = z[:, :3].float().sigmoid().permute(0, 2, 3, 1)
            return torch.nn.functional.interpolate(
                base.permute(0, 3, 1, 2), size=(h * 2, w * 2), mode="nearest"
            ).permute(0, 2, 3, 1).contiguous()

    def _calc_cond_batch(model: Any, conds: list[Any], x_in: torch.Tensor, sigma: float, m_opts: Any) -> list[torch.Tensor]:
        if calc_cond_delay_s > 0:
            time.sleep(calc_cond_delay_s)
        tags = [c[0][1]["tag"] for c in conds]
        calc_calls.append({"tags": tags, "count": len(conds), "sigma": float(sigma)})
        outs = []
        for c in conds:
            bias = float(c[0][0].mean().item())
            outs.append(x_in * (0.9 - 0.05 * float(sigma)) + bias * 0.1)
        return outs

    def _sample(
        model_patcher: Any,
        noise: torch.Tensor,
        steps: int,
        cfg: float,
        sampler_name: str,
        scheduler: str,
        positive: Any,
        negative: Any,
        latent_image: torch.Tensor,
        *,
        callback: Any = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        calc_fn = model_patcher.model_options["sampler_calc_cond_batch_function"]
        cfg_fn = model_patcher.model_options["sampler_cfg_function"]
        x = latent_image + noise
        for step in range(steps):
            if raise_on_step is not None and step == raise_on_step:
                raise RuntimeError("boom in sampler")
            sigma = float(steps - step) / float(steps)
            cond_pred, uncond_pred = calc_fn(
                {
                    "model": model_patcher.model,
                    "conds": [positive, negative],
                    "input": x,
                    "sigma": sigma,
                    "model_options": model_patcher.model_options,
                }
            )
            denoised = cfg_fn({"cond": cond_pred, "uncond": uncond_pred, "cond_scale": cfg})
            x = 0.5 * x + 0.5 * denoised
            if callback is not None:
                callback(step, denoised, x, steps)
            if cancel_on_step is not None and step == cancel_on_step:
                # Signal cancel before next step
                kwargs_cancel = model_patcher.model_options.get("_test_cancel_event")
                if kwargs_cancel is not None:
                    kwargs_cancel.set()
        return x

    mm = SimpleNamespace(InterruptProcessingException=_FakeInterrupt)
    cs = SimpleNamespace(calc_cond_batch=_calc_cond_batch)
    sample_mod = SimpleNamespace(sample=_sample)
    ext_tuple = (None, sample_mod, cs, mm, None, None)

    facade = SimpleNamespace(
        model_patcher=_FakeModelPatcher(),
        clip=_FakeClip(),
        vae=_FakeVae(),
        meta={"family": "krea2"},
    )
    caps = {"latent_channels": 16, "is_5d_latent": False}
    return ext_tuple, caps, facade, calc_calls


def _make_req(
    *,
    steps: int = 4,
    cfg: float = 5.0,
    half_step_cfg: bool = False,
    capture_spatial_attn: bool = False,
    preview_decoder: str = "latent_rgb",
    preview_stage: str = "x0",
) -> SimpleNamespace:
    return SimpleNamespace(
        run_id="test_run_01",
        steps=steps,
        guidance_scale=cfg,
        half_step_cfg=half_step_cfg,
        capture_spatial_attn=capture_spatial_attn,
        negative_prompt="blurry",
        preview_decoder=preview_decoder,
        preview_stage=preview_stage,
        scheduler="euler",
        strength=1.0,
        step_delay_ms=0,
    )


# ---------------------------------------------------------------------------
# 1. GPU uint8 helper parity tests
# ---------------------------------------------------------------------------


def test_latent_to_rgb_uint8_gpu_exact_parity_4d_and_5d() -> None:
    torch.manual_seed(0)
    z4 = torch.randn(2, 16, 16, 16)
    u8_4 = latent_to_rgb_uint8_gpu(z4, 256, 256)
    pils_4 = latent_to_rgb_pils(z4, 256, 256)
    assert u8_4.dtype == torch.uint8
    assert u8_4.is_contiguous()
    assert u8_4.shape == (2, 256, 256, 3)
    for i, im in enumerate(pils_4):
        np.testing.assert_array_equal(u8_4[i].numpy(), np.asarray(im))

    z5 = torch.randn(1, 16, 3, 12, 16)
    u8_5 = latent_to_rgb_uint8_gpu(z5, 320, 240, max_preview_side=128)
    pils_5 = latent_to_rgb_pils(z5, 320, 240, max_preview_side=128)
    assert u8_5.dtype == torch.uint8
    assert u8_5.is_contiguous()
    np.testing.assert_array_equal(u8_5[0].numpy(), np.asarray(pils_5[0]))


@pytest.mark.parametrize(
    "shape",
    [
        (2, 32, 48, 3),
        (2, 32, 48, 4),
        (32, 48, 3),
        (2, 3, 32, 48, 3),
    ],
)
def test_ext_image_to_uint8_gpu_exact_parity(shape: tuple[int, ...]) -> None:
    torch.manual_seed(1)
    t = torch.randn(*shape)
    u8 = ext_backend._ext_image_to_uint8_gpu(t)
    pils = ext_backend._ext_image_to_pils(t)
    assert u8.dtype == torch.uint8
    assert u8.is_contiguous()
    assert u8.ndim == 4 and u8.shape[-1] == 3
    assert len(pils) == u8.shape[0]
    for i, im in enumerate(pils):
        np.testing.assert_array_equal(u8[i].numpy(), np.asarray(im))


def test_latent_rgb_preview_uint8_gpu_exact_parity_all_branches() -> None:
    torch.manual_seed(2)
    # 16-ch default (delegates to latent_to_rgb_uint8_gpu)
    z16 = torch.randn(2, 16, 8, 8)
    u8_16 = ext_backend._latent_rgb_preview_uint8_gpu(z16, 256, 256)
    pils_16 = ext_backend._latent_rgb_preview(z16, 256, 256)
    for i, im in enumerate(pils_16):
        np.testing.assert_array_equal(u8_16[i].numpy(), np.asarray(im))

    # 4-ch SDXL
    z4 = torch.randn(1, 4, 8, 8)
    u8_4 = ext_backend._latent_rgb_preview_uint8_gpu(z4, 256, 256)
    pils_4 = ext_backend._latent_rgb_preview(z4, 256, 256)
    np.testing.assert_array_equal(u8_4[0].numpy(), np.asarray(pils_4[0]))

    # Custom latent_rgb_factors
    custom_fmt = SimpleNamespace(
        latent_rgb_factors=[(0.2, -0.1, 0.3)] * 4,
        latent_rgb_factors_bias=(0.05, -0.05, 0.1),
    )
    u8_c = ext_backend._latent_rgb_preview_uint8_gpu(z4, 256, 256, latent_fmt=custom_fmt)
    pils_c = ext_backend._latent_rgb_preview(z4, 256, 256, latent_fmt=custom_fmt)
    np.testing.assert_array_equal(u8_c[0].numpy(), np.asarray(pils_c[0]))

    # Non-4D fallback
    z_bad = torch.randn(2, 16)
    u8_bad = ext_backend._latent_rgb_preview_uint8_gpu(z_bad, 256, 256, max_preview_side=64)
    pils_bad = ext_backend._latent_rgb_preview(z_bad, 256, 256, max_preview_side=64)
    assert u8_bad.shape == (2, 64, 64, 3)
    for i, im in enumerate(pils_bad):
        np.testing.assert_array_equal(u8_bad[i].numpy(), np.asarray(im))


# ---------------------------------------------------------------------------
# 2. Batched CFG & SpatialAttentionCapture ordering tests
# ---------------------------------------------------------------------------


def test_batched_cfg_single_call_when_half_step_off_and_numerical_parity() -> None:
    # Run 1: half_step_cfg=False (batched CFG)
    ext_b, caps_b, facade_b, calls_b = _make_stub_external_env()
    events_b: list[dict[str, Any]] = []
    req_b = _make_req(steps=4, cfg=6.0, half_step_cfg=False, capture_spatial_attn=False)

    with patch.object(ext_backend, "_ensure_external_imported", return_value=ext_b):
        pils_b, steps_b = ext_backend.run_external_stream(
            facade_b, caps_b, req_b, ["a cat"], ["a cat"], [42], 256, 256, None, None, threading.Event(), events_b.append
        )

    assert steps_b == 4
    # Single cs.calc_cond_batch call per step with both cond_pos and cond_neg
    assert len(calls_b) == 4
    assert all(c["count"] == 2 and c["tags"] == ["a cat", "blurry"] for c in calls_b)
    # No cfg½ previews emitted when half_step_cfg=False
    assert all(ev["stage"] != "cfg½" for ev in events_b)

    # Run 2: half_step_cfg=True (split CFG)
    ext_s, caps_s, facade_s, calls_s = _make_stub_external_env()
    events_s: list[dict[str, Any]] = []
    req_s = _make_req(steps=4, cfg=6.0, half_step_cfg=True, capture_spatial_attn=False)

    with patch.object(ext_backend, "_ensure_external_imported", return_value=ext_s):
        pils_s, steps_s = ext_backend.run_external_stream(
            facade_s, caps_s, req_s, ["a cat"], ["a cat"], [42], 256, 256, None, None, threading.Event(), events_s.append
        )

    assert steps_s == 4
    # Two cs.calc_cond_batch calls per step when half_step_cfg=True
    assert len(calls_s) == 8
    assert [c["tags"] for c in calls_s[:2]] == [["a cat"], ["blurry"]]
    # cfg½ previews emitted at 0.5, 1.5, 2.5, 3.5
    half_events = [ev for ev in events_s if ev["stage"] == "cfg½"]
    assert [ev["step"] for ev in half_events] == [0.5, 1.5, 2.5, 3.5]

    # Bit-identical final outputs between batched CFG and split CFG
    assert len(pils_b) == len(pils_s) == 1
    np.testing.assert_array_equal(np.asarray(pils_b[0]), np.asarray(pils_s[0]))


def test_batched_cfg_spatial_attn_places_cond_pos_trailing_and_preserves_output() -> None:
    ext_a, caps_a, facade_a, calls_a = _make_stub_external_env()
    events_a: list[dict[str, Any]] = []
    req_a = _make_req(steps=3, cfg=5.5, half_step_cfg=False, capture_spatial_attn=True)

    with patch.object(ext_backend, "_ensure_external_imported", return_value=ext_a):
        pils_a, _ = ext_backend.run_external_stream(
            facade_a, caps_a, req_a, ["a fox"], ["a fox"], [7], 256, 256, None, None, threading.Event(), events_a.append
        )

    # Single call per step, with [cond_neg, cond_pos] so SpatialAttentionCapture's trailing slice captures cond_pos
    assert len(calls_a) == 3
    assert all(c["count"] == 2 and c["tags"] == ["blurry", "a fox"] for c in calls_a)

    # Numerically identical to capture_spatial_attn=False
    ext_b, caps_b, facade_b, _ = _make_stub_external_env()
    req_b = _make_req(steps=3, cfg=5.5, half_step_cfg=False, capture_spatial_attn=False)
    with patch.object(ext_backend, "_ensure_external_imported", return_value=ext_b):
        pils_b, _ = ext_backend.run_external_stream(
            facade_b, caps_b, req_b, ["a fox"], ["a fox"], [7], 256, 256, None, None, threading.Event(), lambda _ev: None
        )
    np.testing.assert_array_equal(np.asarray(pils_a[0]), np.asarray(pils_b[0]))


def test_in_cond_pass_removed_and_engine_default_preserved() -> None:
    src = inspect.getsource(ext_backend)
    assert "in_cond_pass" not in src

    import engine

    assert engine.GenerateRequest(run_id="r", prompt="p").half_step_cfg is True


# ---------------------------------------------------------------------------
# 3. Async preview offloading: zero sync .cpu().numpy() on sampling thread
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("preview_decoder", ["latent_rgb", "vae"])
@pytest.mark.parametrize("half_step_cfg", [False, True])
def test_async_preview_cuda_zero_sync_cpu_and_exact_payload(
    preview_decoder: str,
    half_step_cfg: bool,
) -> None:
    ext_tuple, caps, facade, _ = _make_stub_external_env()
    req = _make_req(steps=3, cfg=5.0, half_step_cfg=half_step_cfg, preview_decoder=preview_decoder)

    emitted: list[dict[str, Any]] = []
    emit_tids: list[int] = []
    event_log: list[tuple[str, int]] = []
    alloc_log: list[tuple[int, ...]] = []
    created_bufs: list[_FakePinnedBuffer] = []

    def _emit(ev: dict[str, Any]) -> None:
        emit_tids.append(threading.get_ident())
        emitted.append(ev)

    def _fake_empty(shape: tuple[int, ...], *, dtype: Any = None, pin_memory: bool = False) -> _FakePinnedBuffer:
        assert dtype == torch.uint8
        assert pin_memory is True
        buf = _FakePinnedBuffer(shape, alloc_log=alloc_log)
        created_bufs.append(buf)
        return buf

    orig_latent_u8 = ext_backend._latent_rgb_preview_uint8_gpu
    orig_vae_u8 = ext_backend._ext_image_to_uint8_gpu
    orig_sample = ext_tuple[1].sample
    sampling_done = False

    def _wrapped_sample(*args: Any, **kwargs: Any) -> torch.Tensor:
        nonlocal sampling_done
        try:
            return orig_sample(*args, **kwargs)
        finally:
            sampling_done = True

    ext_tuple[1].sample = _wrapped_sample

    def _fake_latent_u8(*args: Any, **kwargs: Any) -> Any:
        out = orig_latent_u8(*args, **kwargs)
        return out if sampling_done else _FakeCudaTensor(out)

    def _fake_vae_u8(*args: Any, **kwargs: Any) -> Any:
        out = orig_vae_u8(*args, **kwargs)
        return out if sampling_done else _FakeCudaTensor(out)

    sampling_tid = threading.get_ident()
    with (
        patch.object(ext_backend, "_ensure_external_imported", return_value=ext_tuple),
        patch.object(ext_backend, "_latent_rgb_preview_uint8_gpu", side_effect=_fake_latent_u8),
        patch.object(ext_backend, "_ext_image_to_uint8_gpu", side_effect=_fake_vae_u8),
        patch.object(backend_mod.torch, "empty", side_effect=_fake_empty),
        patch.object(backend_mod.torch.cuda, "Event", side_effect=lambda: _FakeCudaEvent(event_log)),
    ):
        pils, steps = ext_backend.run_external_stream(
            facade, caps, req, ["a dog"], ["a dog"], [11], 256, 256, None, None, threading.Event(), _emit
        )

    assert steps == 3
    assert len(pils) == 1
    assert len(emitted) >= 3  # noise + step 1 + step 2 (+ cfg½ if half_step_cfg)

    # All emit() calls happened off the sampling thread
    assert all(tid != sampling_tid for tid in emit_tids)

    # All CUDA copies used non_blocking=True and events recorded on sampling thread / synced on worker thread
    assert len(created_bufs) > 0
    assert all(all(nb is True for nb in b.copy_calls) for b in created_bufs)
    record_tids = [tid for kind, tid in event_log if kind == "record"]
    sync_tids = [tid for kind, tid in event_log if kind == "synchronize"]
    assert len(record_tids) == len(emitted)
    assert len(sync_tids) == len(emitted)
    assert all(tid == sampling_tid for tid in record_tids)
    assert all(tid != sampling_tid for tid in sync_tids)

    # Exact step event payload schema check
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
        assert ev["run_id"] == "test_run_01"
        assert ev["total_steps"] == 3
        assert ev["is_video"] is False
        assert isinstance(ev["pil_images"], list) and len(ev["pil_images"]) == 1
        assert isinstance(ev["pil_images"][0], Image.Image)

    if preview_decoder == "vae":
        step_evs = [ev for ev in emitted if ev["stage"] in ("x0", "xt")]
        assert len(step_evs) == 2
        assert all(ev["decoder"] == "vae" for ev in step_evs)


def test_presenter_mps_fallback_without_pinned_cuda() -> None:
    emitted: list[dict[str, Any]] = []
    presenter = _AsyncFramePresenter(emitted.append)
    main_tid = threading.get_ident()

    raw = torch.randint(0, 256, (1, 16, 16, 3), dtype=torch.uint8)
    mps_tensor = _FakeMpsTensor(raw)

    with patch.object(backend_mod.torch, "empty", side_effect=AssertionError("Should not allocate pinned CUDA memory for MPS")):
        presenter.submit_gpu_uint8(mps_tensor, {"type": "step", "step": 1})
        presenter.flush()

    assert len(emitted) == 1
    assert isinstance(emitted[0]["pil_images"][0], Image.Image)
    np.testing.assert_array_equal(np.asarray(emitted[0]["pil_images"][0]), raw[0].numpy())
    # .cpu() ran on the background presenter thread, not the sampling thread
    assert len(mps_tensor._cpu_call_tids) == 1
    assert mps_tensor._cpu_call_tids[0] != main_tid


# ---------------------------------------------------------------------------
# 4. Presenter flush & cleanup on cancel and error
# ---------------------------------------------------------------------------


def test_presenter_flushed_on_cancel() -> None:
    ext_tuple, caps, facade, _ = _make_stub_external_env(cancel_on_step=0)
    cancel_ev = threading.Event()
    facade.model_patcher.model_options["_test_cancel_event"] = cancel_ev
    req = _make_req(steps=4, cfg=5.0, half_step_cfg=False)

    created_presenters: list[_AsyncFramePresenter] = []
    flush_calls = 0

    class _TrackingPresenter(_AsyncFramePresenter):
        def __init__(self, emit_fn: Any) -> None:
            super().__init__(emit_fn)
            created_presenters.append(self)

        def flush(self) -> None:
            nonlocal flush_calls
            flush_calls += 1
            super().flush()

    with (
        patch.object(ext_backend, "_ensure_external_imported", return_value=ext_tuple),
        patch.object(ext_backend, "_AsyncFramePresenter", _TrackingPresenter),
    ):
        with pytest.raises(_FakeInterrupt):
            ext_backend.run_external_stream(
                facade, caps, req, ["a cat"], ["a cat"], [1], 256, 256, None, None, cancel_ev, lambda _ev: None
            )

    assert flush_calls == 1
    assert len(created_presenters) == 1
    assert not created_presenters[0]._thread.is_alive()
    assert len(created_presenters[0]._pinned_pool) == 0


def test_presenter_flushed_on_sampler_error() -> None:
    ext_tuple, caps, facade, _ = _make_stub_external_env(raise_on_step=1)
    req = _make_req(steps=4, cfg=5.0, half_step_cfg=False)

    created_presenters: list[_AsyncFramePresenter] = []
    flush_calls = 0

    class _TrackingPresenter(_AsyncFramePresenter):
        def __init__(self, emit_fn: Any) -> None:
            super().__init__(emit_fn)
            created_presenters.append(self)

        def flush(self) -> None:
            nonlocal flush_calls
            flush_calls += 1
            super().flush()

    with (
        patch.object(ext_backend, "_ensure_external_imported", return_value=ext_tuple),
        patch.object(ext_backend, "_AsyncFramePresenter", _TrackingPresenter),
    ):
        with pytest.raises(RuntimeError, match="boom in sampler"):
            ext_backend.run_external_stream(
                facade, caps, req, ["a cat"], ["a cat"], [1], 256, 256, None, None, threading.Event(), lambda _ev: None
            )

    assert flush_calls == 1
    assert len(created_presenters) == 1
    assert not created_presenters[0]._thread.is_alive()
    assert len(created_presenters[0]._pinned_pool) == 0
