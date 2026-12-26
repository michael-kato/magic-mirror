"""Tests for Compare A/B error abort, cancellation handling, and recovery UI."""
from __future__ import annotations

import importlib.util
import sys
import types
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image


# Allow running tests in lightweight environments without torch/diffusers installed.
def _install_optional_ml_stubs() -> None:
    if "torch" not in sys.modules and importlib.util.find_spec("torch") is None:
        torch_stub = types.ModuleType("torch")
        torch_stub.cuda = types.SimpleNamespace(
            is_available=lambda: False,
            set_per_process_memory_fraction=lambda *_a, **_kw: None,
            empty_cache=lambda: None,
        )
        torch_stub.backends = types.SimpleNamespace(
            cuda=types.SimpleNamespace(matmul=types.SimpleNamespace(allow_tf32=False)),
            cudnn=types.SimpleNamespace(allow_tf32=False, benchmark=False),
        )
        torch_stub.set_float32_matmul_precision = lambda *_a, **_kw: None
        torch_stub.no_grad = lambda: (lambda fn: fn)
        torch_stub.inference_mode = lambda: (lambda fn: fn)
        torch_stub.Tensor = object
        torch_stub.dtype = object
        torch_stub.float16 = "float16"
        torch_stub.bfloat16 = "bfloat16"
        torch_stub.float32 = "float32"
        torch_stub.device = lambda d="cpu": d

        class _NNStub(types.ModuleType):
            def __getattr__(self, name: str) -> Any:
                if name.startswith("__") and name.endswith("__"):
                    raise AttributeError(name)
                return object

        nn_stub = _NNStub("torch.nn")
        f_stub = types.ModuleType("torch.nn.functional")
        nn_stub.functional = f_stub
        torch_stub.nn = nn_stub
        sys.modules["torch"] = torch_stub
        sys.modules["torch.nn"] = nn_stub
        sys.modules["torch.nn.functional"] = f_stub

    class _AnyAttrModule(types.ModuleType):
        def __getattr__(self, name: str) -> Any:
            if name.startswith("__") and name.endswith("__"):
                raise AttributeError(name)
            return object

    for mod_name in ("diffusers", "transformers"):
        if mod_name not in sys.modules and importlib.util.find_spec(mod_name) is None:
            sys.modules[mod_name] = _AnyAttrModule(mod_name)

    if "safetensors" not in sys.modules and importlib.util.find_spec("safetensors") is None:
        st_mod = types.ModuleType("safetensors")
        st_torch = types.ModuleType("safetensors.torch")
        st_torch.load_file = lambda *_a, **_kw: {}
        st_torch.save_file = lambda *_a, **_kw: None
        st_mod.torch = st_torch
        sys.modules["safetensors"] = st_mod
        sys.modules["safetensors.torch"] = st_torch


_install_optional_ml_stubs()

from PySide6.QtWidgets import QApplication

import logging_utils
import magic_mirror
from error_recovery import RecoveryInfo
from tabs.common import MAGIC_MIRROR_STYLE
from tabs.image_tab import ImageGenTab


@pytest.fixture(scope="session")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    app.setStyleSheet(MAGIC_MIRROR_STYLE)
    return app


@pytest.fixture(autouse=True)
def clean_diagnostics() -> Any:
    logging_utils.clear_diagnostic_entries()
    logging_utils.register_ui_error_callback(None)
    yield
    logging_utils.register_ui_error_callback(None)
    logging_utils.clear_diagnostic_entries()


def _make_mock_engine(pipe: Any = None) -> MagicMock:
    eng = MagicMock()
    eng.pipe = pipe if pipe is not None else object()
    eng.model_id = "sdxl-turbo-fp16.safetensors"
    eng.device = "cpu"
    eng.capabilities = {"arch": "sdxl"}
    eng.list_local_assets.return_value = {
        "models": [
            {
                "id": eng.model_id,
                "name": "SDXL Turbo",
                "family": "sdxl",
                "arch": "sdxl",
                "input_kind": "text",
                "is_video": False,
            }
        ],
        "text_encoders": [],
        "vaes": [],
    }
    eng.get_status.return_value = {
        "model_id": eng.model_id,
        "family": "sdxl",
        "capabilities": eng.capabilities,
        "vram_used_gb": 2.0,
        "vram_total_gb": 16.0,
    }
    eng.sculptor = MagicMock()
    eng.sculptor.rules = []
    eng.sculptor.head_scales = {}
    eng.sculptor.global_lora_scale = 1.0
    return eng


# ---------------------------------------------------------------------------
# 1. MirrorWorker.compare_ab
# ---------------------------------------------------------------------------


def test_worker_compare_ab_aborts_pass_b_on_pass_a_error(qapp: QApplication) -> None:
    eng = _make_mock_engine()

    def _fake_stream(req: Any, emit: Any) -> None:
        emit({"type": "error", "run_id": req.run_id, "message": "Pipeline execution failed"})
        emit({"type": "status", "message": "Ready — sdxl", "status": eng.get_status()})

    eng.generate_stream.side_effect = _fake_stream
    worker = magic_mirror.MirrorWorker(eng, MagicMock())

    ab_events: list[tuple[str, dict[str, Any]]] = []
    ab_done_results: list[dict[str, Any]] = []
    errors: list[RecoveryInfo] = []
    busy_done: list[bool] = []

    worker.ab_ev.connect(lambda side, ev: ab_events.append((side, ev)))
    worker.ab_done.connect(lambda res: ab_done_results.append(res))
    worker.error.connect(lambda info: errors.append(info))
    worker.busy_done.connect(lambda: busy_done.append(True))

    worker.compare_ab({"prompt": "a glowing fox"})

    assert eng.generate_stream.call_count == 1
    assert len(errors) == 1
    assert isinstance(errors[0], RecoveryInfo)
    assert errors[0].operation == "compare_ab"
    assert errors[0].title == "Compare run paused"
    assert len(ab_done_results) == 1
    assert ab_done_results[0]["status"] == "error"
    assert ab_done_results[0]["side"] == "base"
    assert "Pipeline execution failed" in ab_done_results[0]["message"]
    assert busy_done == [True]
    assert any(side == "base" and ev.get("type") == "error" for side, ev in ab_events)
    assert not any(side == "edited" for side, _ in ab_events)

    diags = logging_utils.get_diagnostic_entries()
    assert any(d["source"] == "worker:compare_ab" and d["level"] == "error" for d in diags)


def test_worker_compare_ab_no_duplicate_recovery_when_emit_error_and_raise(qapp: QApplication) -> None:
    eng = _make_mock_engine()

    def _fake_stream_emit_and_raise(req: Any, emit: Any) -> None:
        emit({"type": "error", "run_id": req.run_id, "message": "Stream failure"})
        raise RuntimeError("Stream failure")

    eng.generate_stream.side_effect = _fake_stream_emit_and_raise
    worker = magic_mirror.MirrorWorker(eng, MagicMock())

    ab_done_results: list[dict[str, Any]] = []
    errors: list[RecoveryInfo] = []
    busy_done: list[bool] = []

    worker.ab_done.connect(lambda res: ab_done_results.append(res))
    worker.error.connect(lambda info: errors.append(info))
    worker.busy_done.connect(lambda: busy_done.append(True))

    worker.compare_ab({"prompt": "a glowing fox"})

    assert eng.generate_stream.call_count == 1
    assert len(errors) == 1
    assert len(ab_done_results) == 1
    assert ab_done_results[0]["status"] == "error"
    assert busy_done == [True]


def test_worker_compare_ab_pass_b_error_emits_recovery_and_error_done(qapp: QApplication) -> None:
    eng = _make_mock_engine()
    img_a = Image.new("RGB", (32, 32), (40, 80, 120))
    call_idx = 0

    def _fake_stream(req: Any, emit: Any) -> None:
        nonlocal call_idx
        call_idx += 1
        if call_idx == 1:
            emit({"type": "step", "step": 1, "total_steps": 1, "pil_images": [img_a]})
            emit({"type": "status", "message": "Ready — sdxl", "status": eng.get_status()})
        else:
            emit({"type": "error", "run_id": req.run_id, "message": "CUDA out of memory"})
            emit({"type": "status", "message": "Ready — sdxl", "status": eng.get_status()})

    eng.generate_stream.side_effect = _fake_stream
    worker = magic_mirror.MirrorWorker(eng, MagicMock())

    ab_done_results: list[dict[str, Any]] = []
    errors: list[RecoveryInfo] = []
    busy_done: list[bool] = []

    worker.ab_done.connect(lambda res: ab_done_results.append(res))
    worker.error.connect(lambda info: errors.append(info))
    worker.busy_done.connect(lambda: busy_done.append(True))

    worker.compare_ab({"prompt": "a glowing fox"})

    assert eng.generate_stream.call_count == 2
    assert len(errors) == 1
    assert errors[0].operation == "compare_ab"
    assert errors[0].category == "vram"
    assert len(ab_done_results) == 1
    assert ab_done_results[0] == {"status": "error", "side": "edited", "message": "CUDA out of memory"}
    assert busy_done == [True]


def test_worker_compare_ab_pass_a_cancel_skips_pass_b_without_error(qapp: QApplication) -> None:
    eng = _make_mock_engine()

    def _fake_stream(req: Any, emit: Any) -> None:
        emit({"type": "cancelled", "run_id": req.run_id, "elapsed_ms": 12})
        emit({"type": "status", "message": "Ready — sdxl", "status": eng.get_status()})

    eng.generate_stream.side_effect = _fake_stream
    worker = magic_mirror.MirrorWorker(eng, MagicMock())

    ab_done_results: list[dict[str, Any]] = []
    errors: list[RecoveryInfo] = []
    busy_done: list[bool] = []

    worker.ab_done.connect(lambda res: ab_done_results.append(res))
    worker.error.connect(lambda info: errors.append(info))
    worker.busy_done.connect(lambda: busy_done.append(True))

    worker.compare_ab({"prompt": "a glowing fox"})

    assert eng.generate_stream.call_count == 1
    assert errors == []
    assert ab_done_results == [{"status": "cancelled", "side": "base", "message": ""}]
    assert busy_done == [True]


def test_worker_compare_ab_full_success(qapp: QApplication) -> None:
    eng = _make_mock_engine()
    img_a = Image.new("RGB", (32, 32), (10, 20, 30))
    img_b = Image.new("RGB", (32, 32), (30, 20, 10))
    call_idx = 0

    def _fake_stream(req: Any, emit: Any) -> None:
        nonlocal call_idx
        call_idx += 1
        img = img_a if call_idx == 1 else img_b
        emit({"type": "step", "step": 1, "total_steps": 1, "pil_images": [img]})
        emit({"type": "status", "message": "Ready — sdxl", "status": eng.get_status()})

    eng.generate_stream.side_effect = _fake_stream
    worker = magic_mirror.MirrorWorker(eng, MagicMock())

    ab_done_results: list[dict[str, Any]] = []
    errors: list[RecoveryInfo] = []
    busy_done: list[bool] = []

    worker.ab_done.connect(lambda res: ab_done_results.append(res))
    worker.error.connect(lambda info: errors.append(info))
    worker.busy_done.connect(lambda: busy_done.append(True))

    worker.compare_ab({"prompt": "a glowing fox"})

    assert eng.generate_stream.call_count == 2
    assert errors == []
    assert ab_done_results == [{"status": "ok", "side": None, "message": ""}]
    assert busy_done == [True]


# ---------------------------------------------------------------------------
# 2. ImageGenTab.handle_ab_event
# ---------------------------------------------------------------------------


def test_image_tab_handle_ab_event_error_and_cancelled_placeholders(qapp: QApplication) -> None:
    eng = _make_mock_engine()
    tab = ImageGenTab(eng, {"models": [], "text_encoders": [], "vaes": []}, {}, lambda: None)
    img_a = Image.new("RGB", (32, 32), (100, 140, 200))

    # Pass A error updates both tiles (even if a partial step image was set)
    tab._rebuild_tiles(1, ab_mode=True)
    tab.handle_ab_event("base", {"type": "step", "step": 1, "total_steps": 4, "pil_images": [img_a]})
    assert tab.tiles[0]._pix is not None
    tab.handle_ab_event("base", {"type": "error", "message": "boom"})
    assert tab.tiles[0]._pix is None
    assert "failed" in tab.tiles[0]._placeholder.lower()
    assert "waiting" not in tab.tiles[0]._placeholder.lower()
    assert "waiting" not in tab.tiles[1]._placeholder.lower()
    assert "skipped" in tab.tiles[1]._placeholder.lower() or "failed" in tab.tiles[1]._placeholder.lower()

    # Pass B error keeps Original image and updates Sculpted placeholder
    tab._rebuild_tiles(1, ab_mode=True)
    tab.handle_ab_event("base", {"type": "step", "step": 1, "total_steps": 1, "pil_images": [img_a]})
    tab.handle_ab_event("edited", {"type": "error", "message": "oom"})
    assert tab.tiles[0]._pix is not None
    assert tab.tiles[1]._pix is None
    assert "failed" in tab.tiles[1]._placeholder.lower()
    assert "waiting" not in tab.tiles[1]._placeholder.lower()

    # Pass A cancelled updates both tiles to cancelled
    tab._rebuild_tiles(1, ab_mode=True)
    tab.handle_ab_event("base", {"type": "cancelled"})
    assert "cancelled" in tab.tiles[0]._placeholder.lower()
    assert "cancelled" in tab.tiles[1]._placeholder.lower()

    # Pass B cancelled keeps Original image and marks Sculpted cancelled
    tab._rebuild_tiles(1, ab_mode=True)
    tab.handle_ab_event("base", {"type": "step", "step": 1, "total_steps": 1, "pil_images": [img_a]})
    tab.handle_ab_event("edited", {"type": "cancelled"})
    assert tab.tiles[0]._pix is not None
    assert tab.tiles[1]._pix is None
    assert "cancelled" in tab.tiles[1]._placeholder.lower()


# ---------------------------------------------------------------------------
# 3. MagicMirrorWindow End-to-End Compare A/B Wiring
# ---------------------------------------------------------------------------


def _make_window(eng: MagicMock) -> magic_mirror.MagicMirrorWindow:
    with (
        patch.object(magic_mirror, "DiffusionEngine", return_value=eng),
        patch.object(magic_mirror, "apply_safe_vram_ceiling"),
        patch.object(magic_mirror.ResourceGuard, "start_polling"),
        patch.object(magic_mirror.ResourceGuard, "stop_polling"),
    ):
        win = magic_mirror.MagicMirrorWindow()
    win.guard.check_preflight = lambda *_a, **_kw: types.SimpleNamespace(allowed=True, reason="", suggestion="")
    return win


def test_main_window_compare_ab_pass_a_error_and_retry(qapp: QApplication) -> None:
    eng = _make_mock_engine()
    win = _make_window(eng)
    try:
        win.show()
        qapp.processEvents()

        # Intercept sig_compare so we can drive worker synchronously and count retries
        dispatched: list[dict[str, Any]] = []
        win.sig_compare.disconnect()
        win.sig_compare.connect(lambda kw: dispatched.append(kw))

        win.image_tab.edit_prompt.setText("neon cyberpunk fox")
        win.image_tab.trigger_compare()
        assert len(dispatched) == 1
        assert win._last_operation == "compare_ab"
        assert win._last_retry_cb == win.image_tab.trigger_compare

        # Run a synchronous worker connected to window slots simulating Pass A error
        def _fail_pass_a(req: Any, emit: Any) -> None:
            emit({"type": "error", "run_id": req.run_id, "message": "Runtime failure in UNet"})
            emit({"type": "status", "message": "Ready — sdxl", "status": eng.get_status()})

        eng.generate_stream.side_effect = _fail_pass_a
        sync_worker = magic_mirror.MirrorWorker(eng, win.guard)
        sync_worker.ab_ev.connect(win._on_ab_ev)
        sync_worker.ab_done.connect(win._on_ab_done)
        sync_worker.error.connect(win._on_error)
        sync_worker.busy_done.connect(win._on_busy_done)

        sync_worker.compare_ab(dispatched[0])
        qapp.processEvents()

        assert eng.generate_stream.call_count == 1
        assert win.recovery_banner.isVisible()
        assert win.recovery_banner.current_info is not None
        assert win.recovery_banner.current_info.operation == "compare_ab"
        assert win.recovery_banner.current_info.title == "Compare run paused"
        assert "Compare complete" not in win.pill_status.text()
        assert "Compare failed" in win.pill_status.text()
        assert win.pill_status.property("error") is True
        assert "failed" in win.image_tab.tiles[0]._placeholder.lower()
        assert "waiting" not in win.image_tab.tiles[1]._placeholder.lower()

        # One-click retry from RecoveryBanner re-triggers Compare A/B
        win.recovery_banner.btn_retry.click()
        qapp.processEvents()
        assert not win.recovery_banner.isVisible()
        assert len(dispatched) == 2
    finally:
        win.close()


def test_main_window_compare_ab_pass_b_error_cancel_and_success(qapp: QApplication) -> None:
    eng = _make_mock_engine()
    win = _make_window(eng)
    img_a = Image.new("RGB", (32, 32), (20, 120, 220))
    img_b = Image.new("RGB", (32, 32), (220, 120, 20))
    try:
        win.show()
        qapp.processEvents()

        dispatched: list[dict[str, Any]] = []
        win.sig_compare.disconnect()
        win.sig_compare.connect(lambda kw: dispatched.append(kw))

        sync_worker = magic_mirror.MirrorWorker(eng, win.guard)
        sync_worker.ab_ev.connect(win._on_ab_ev)
        sync_worker.ab_done.connect(win._on_ab_done)
        sync_worker.error.connect(win._on_error)
        sync_worker.busy_done.connect(win._on_busy_done)

        # 1) Pass B error: Original retains image, Sculpted shows error, RecoveryBanner visible
        win.image_tab.edit_prompt.setText("a porcelain teapot")
        win.image_tab.trigger_compare()
        pass_idx = 0

        def _fail_pass_b(req: Any, emit: Any) -> None:
            nonlocal pass_idx
            pass_idx += 1
            if pass_idx == 1:
                emit({"type": "step", "step": 1, "total_steps": 1, "pil_images": [img_a]})
                emit({"type": "status", "message": "Pass A done", "status": eng.get_status()})
            else:
                emit({"type": "error", "run_id": req.run_id, "message": "Sculptor hook error"})
                emit({"type": "status", "message": "Ready — sdxl", "status": eng.get_status()})

        eng.generate_stream.reset_mock()
        eng.generate_stream.side_effect = _fail_pass_b
        sync_worker.compare_ab(dispatched[-1])
        qapp.processEvents()

        assert eng.generate_stream.call_count == 2
        assert win.image_tab.tiles[0]._pix is not None
        assert win.image_tab.tiles[1]._pix is None
        assert "failed" in win.image_tab.tiles[1]._placeholder.lower()
        assert win.recovery_banner.isVisible()
        assert "Compare complete" not in win.pill_status.text()
        assert "Compare failed" in win.pill_status.text()

        # 2) Pass A cancelled: Pass B skipped, no RecoveryBanner, no completion text
        win.image_tab.trigger_compare()
        eng.generate_stream.reset_mock()
        eng.generate_stream.side_effect = lambda req, emit: (
            emit({"type": "cancelled", "run_id": req.run_id, "elapsed_ms": 5}),
            emit({"type": "status", "message": "Ready — sdxl", "status": eng.get_status()}),
        )
        sync_worker.compare_ab(dispatched[-1])
        qapp.processEvents()

        assert eng.generate_stream.call_count == 1
        assert not win.recovery_banner.isVisible()
        assert "Compare complete" not in win.pill_status.text()
        assert "cancelled" in win.pill_status.text().lower()
        assert "cancelled" in win.image_tab.tiles[0]._placeholder.lower()
        assert "cancelled" in win.image_tab.tiles[1]._placeholder.lower()

        # 3) Pass B cancelled: Original retains image, Sculpted shows cancelled, no RecoveryBanner
        win.image_tab.trigger_compare()
        eng.generate_stream.reset_mock()
        cancel_b_idx = 0

        def _cancel_pass_b(req: Any, emit: Any) -> None:
            nonlocal cancel_b_idx
            cancel_b_idx += 1
            if cancel_b_idx == 1:
                emit({"type": "step", "step": 1, "total_steps": 1, "pil_images": [img_a]})
                emit({"type": "status", "message": "Pass A finished", "status": eng.get_status()})
            else:
                emit({"type": "cancelled", "run_id": req.run_id, "elapsed_ms": 8})
                emit({"type": "status", "message": "Ready — sdxl", "status": eng.get_status()})

        eng.generate_stream.side_effect = _cancel_pass_b
        sync_worker.compare_ab(dispatched[-1])
        qapp.processEvents()

        assert eng.generate_stream.call_count == 2
        assert not win.recovery_banner.isVisible()
        assert "Compare complete" not in win.pill_status.text()
        assert "cancelled" in win.pill_status.text().lower()
        assert win.image_tab.tiles[0]._pix is not None
        assert win.image_tab.tiles[1]._pix is None
        assert "cancelled" in win.image_tab.tiles[1]._placeholder.lower()

        # 4) Status event forwarding in _on_ab_ev updates status text and refreshes hw pill
        with (
            patch.object(win, "_set_status_text", wraps=win._set_status_text) as mock_set_status,
            patch.object(win, "_refresh_hw_pill", wraps=win._refresh_hw_pill) as mock_refresh_hw,
        ):
            hw_status = {"model_id": "sdxl-turbo", "family": "sdxl", "capabilities": {"arch": "sdxl"}}
            win._on_ab_ev("base", {"type": "status", "message": "Denoising Original…", "status": hw_status})
            mock_set_status.assert_called_once_with("Denoising Original…")
            mock_refresh_hw.assert_called_once_with(hw_status)

        # 5) Full success: both tiles rendered, completion status shown, no RecoveryBanner
        win.image_tab.trigger_compare()
        eng.generate_stream.reset_mock()
        ok_idx = 0

        def _both_ok(req: Any, emit: Any) -> None:
            nonlocal ok_idx
            ok_idx += 1
            emit({"type": "step", "step": 1, "total_steps": 1, "pil_images": [img_a if ok_idx == 1 else img_b]})
            emit({"type": "status", "message": "Ready — sdxl", "status": eng.get_status()})

        eng.generate_stream.side_effect = _both_ok
        sync_worker.compare_ab(dispatched[-1])
        qapp.processEvents()

        assert eng.generate_stream.call_count == 2
        assert not win.recovery_banner.isVisible()
        assert win.pill_status.text() == "Compare complete — Original vs Sculpted"
        assert win.image_tab.tiles[0]._pix is not None
        assert win.image_tab.tiles[1]._pix is not None
    finally:
        win.close()
