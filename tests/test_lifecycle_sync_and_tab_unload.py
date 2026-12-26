"""Tests for unified lifecycle sync, pre-load cleanup, pre-check device switches, and tab unload contract."""

from __future__ import annotations

import os
import time
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
import torch
from PySide6.QtWidgets import QApplication

import engine as engine_mod
import magic_mirror
from app_worker import MirrorWorker
from engine import DiffusionEngine
from engine_core.loader import set_engine_device
from hosted_backend import HostedPipelineFacade
from resource_guard import GuardPolicy, ResourceGuard
from tabs.guard_dialog import SystemGuardDialog


def _wait_until(qapp: QApplication, predicate: Any, timeout_s: float = 5.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        qapp.processEvents()
        if predicate():
            return
        time.sleep(0.01)
    qapp.processEvents()
    assert predicate(), "Timed out waiting for Qt condition"


def _make_window(monkeypatch: pytest.MonkeyPatch, eng: DiffusionEngine) -> magic_mirror.MagicMirrorWindow:
    with (
        patch.object(magic_mirror, "DiffusionEngine", return_value=eng),
        patch.object(magic_mirror, "apply_safe_vram_ceiling"),
        patch.object(magic_mirror.ResourceGuard, "start_polling"),
        patch.object(magic_mirror.ResourceGuard, "stop_polling"),
        patch.object(eng, "list_local_assets", return_value={"models": [], "text_encoders": [], "vaes": []}),
    ):
        return magic_mirror.MagicMirrorWindow(device=eng.device)


def _assert_all_tabs_unlocked(win: magic_mirror.MagicMirrorWindow) -> None:
    # ImageGenTab
    assert win.image_tab._is_hosted is False
    assert win.image_tab._supports_mask is True
    assert win.image_tab._supports_image is True
    assert win.image_tab._supports_strength is True
    assert win.image_tab._supports_compare is True
    assert win.image_tab.btn_inpaint_mask.isEnabled() is True
    assert win.image_tab.btn_pick_img.isEnabled() is True
    assert win.image_tab.slider_strength.isEnabled() is True
    assert win.image_tab.btn_compare.isEnabled() is True

    # VideoGenTab
    assert win.video_tab._is_hosted is False
    assert win.video_tab.spin_frames.isEnabled() is True
    assert win.video_tab.spin_fps.isEnabled() is True
    assert win.video_tab.btn_pick_i2v.isEnabled() is True
    assert win.video_tab.btn_grab_img.isEnabled() is True
    assert win.video_tab.btn_gen.isEnabled() is True
    assert win.video_tab.btn_next.isEnabled() is True

    # ComicSheetTab
    assert win.comic_tab._is_hosted is False
    assert win.comic_tab.btn_gen.isEnabled() is True
    assert "Load any native Cosmos Image checkpoint" in win.comic_tab.lbl_status.text()

    # ModelViewer3DTab
    assert win.viewer_tab._is_hosted is False
    assert win.viewer_tab._atlas is None
    assert win.viewer_tab._dict_res is None
    assert win.viewer_tab.btn_scan.isEnabled() is True
    assert win.viewer_tab.btn_search.isEnabled() is True
    assert win.viewer_tab.btn_xray_scan.isEnabled() is True
    assert win.viewer_tab.btn_dict_decode.isEnabled() is True

    # NegativeSculptTab
    assert win.sculpt_tab._is_hosted is False
    assert win.sculpt_tab.btn_add.isEnabled() is True
    assert win.sculpt_tab.btn_rebuild.isEnabled() is True
    assert win.sculpt_tab.btn_load.isEnabled() is True
    assert win.sculpt_tab.btn_save.isEnabled() is True
    assert win.sculpt_tab.btn_compare.isEnabled() is True


# ---------------------------------------------------------------------------
# 1. Failed load cleanup in engine_core/loader.py
# ---------------------------------------------------------------------------


def test_failed_load_clears_engine_metadata_and_caches(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(engine_mod, "_detect_device", lambda *a, **kw: ("cpu", torch.float32, False, "Mock CPU"))
    eng = DiffusionEngine(device="cpu")

    # Seed engine with an active valid model and populated metadata/caches
    unloaded_calls: list[bool] = []
    eng.pipe = SimpleNamespace(unload=lambda: unloaded_calls.append(True))
    eng._img2img_pipe = object()
    eng._inpaint_pipe = object()
    eng._i2v_pipe = object()
    eng.taesd = object()
    eng.taesd_id = "madebyollin/taesd"
    eng.model_id = "/models/valid_model.safetensors"
    eng.family = "cosmos_image"
    eng.text_encoder_path = "/models/te.safetensors"
    eng.vae_path = "/models/vae.safetensors"
    eng.capabilities = {"arch": "Cosmos Image DiT", "supports_mask": True}
    eng.default_scheduler_cls = object
    eng.default_scheduler_config = {"num_train_timesteps": 1000}
    eng._fallback_rgb_cache[4] = torch.zeros((4, 3))

    # Attempting to load an invalid/unresolvable model should fail after clearing stale state
    with pytest.raises((ValueError, RuntimeError, FileNotFoundError, OSError)):
        eng.load_model("/nonexistent/corrupted_model.safetensors", allow_online=False)

    assert unloaded_calls == [True]
    assert eng.pipe is None
    assert eng._img2img_pipe is None
    assert eng._inpaint_pipe is None
    assert eng._i2v_pipe is None
    assert eng.taesd is None
    assert eng.taesd_id is None
    assert eng.model_id is None
    assert eng.family is None
    assert eng.text_encoder_path is None
    assert eng.vae_path is None
    assert eng.capabilities == {}
    assert eng.default_scheduler_cls is None
    assert eng.default_scheduler_config is None
    assert eng._fallback_rgb_cache == {}
    assert eng.loading is False

    st = eng.get_status()
    assert st["model_id"] is None
    assert st["family"] is None
    assert st["capabilities"] == {}


# ---------------------------------------------------------------------------
# 2. Failed load worker signal + header idle + tab capability resets
# ---------------------------------------------------------------------------


def test_failed_load_emits_unload_sync_and_resets_header_and_tabs(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(engine_mod, "_detect_device", lambda *a, **kw: ("cpu", torch.float32, False, "Mock CPU"))
    eng = DiffusionEngine(device="cpu")
    win = _make_window(monkeypatch, eng)
    try:
        # First load a hosted model so all 5 tabs engage hosted/video capability locks
        hosted_st = eng.load_model("hosted:pollinations:flux", allow_online=True)
        win._on_model_loaded(hosted_st)
        win._set_busy(False)

        assert win.image_tab.btn_inpaint_mask.isEnabled() is False
        assert win.video_tab.btn_gen.isEnabled() is False
        assert win.comic_tab.btn_gen.isEnabled() is False
        assert win.viewer_tab.btn_scan.isEnabled() is False
        assert win.sculpt_tab.btn_add.isEnabled() is False

        # Trigger a failing load via MirrorWorker through the window signal
        win._set_busy(True)
        win.sig_load.emit("/nonexistent/missing_checkpoint.safetensors", "auto", None, None, False)
        _wait_until(qapp, lambda: not win._busy)

        assert eng.pipe is None
        assert eng.model_id is None
        assert eng.family is None
        assert eng.capabilities == {}
        assert win.recovery_banner.isHidden() is False
        assert win.recovery_banner.current_info is not None
        assert "No model loaded" in win.lbl_active_model.text()

        # Refreshing the HW pill (e.g. after dismissing banner) renders idle status text
        win._refresh_hw_pill()
        assert "No model loaded" in win.lbl_active_model.text()
        assert "Idle" in win.pill_status.text()

        _assert_all_tabs_unlocked(win)
    finally:
        win.close()
        qapp.processEvents()


# ---------------------------------------------------------------------------
# 3. CPU-only host GPU switch is a no-op preserving model & active_atlas
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("requested", ["auto", "cuda"])
def test_cpu_only_gpu_switch_preserves_local_model_and_active_atlas(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
    requested: str,
) -> None:
    def _cpu_only_detect(_dev: str | None = None) -> tuple[str, torch.dtype, bool, str]:
        return ("cpu", torch.float32, False, "CPU")

    monkeypatch.setattr(engine_mod, "_detect_device", _cpu_only_detect)
    eng = DiffusionEngine(device="cpu")

    unload_called: list[bool] = []
    fake_pipe = SimpleNamespace(unload=lambda: unload_called.append(True))
    eng.pipe = fake_pipe
    eng.model_id = "/models/local_cosmos.safetensors"
    eng.family = "cosmos_image"
    eng.capabilities = {"arch": "Cosmos Image DiT", "supports_mask": True}

    # Direct loader check
    st = set_engine_device(eng, requested, detect_device=_cpu_only_detect)
    assert unload_called == []
    assert eng.pipe is fake_pipe
    assert eng.model_id == "/models/local_cosmos.safetensors"
    assert st["device"] == "cpu"
    assert st["model_id"] == "/models/local_cosmos.safetensors"

    # Worker check: active_atlas and model stay intact
    guard = ResourceGuard(GuardPolicy(), execution_device="cpu")
    worker = MirrorWorker(eng, guard)
    sentinel_atlas = object()
    worker.active_atlas = sentinel_atlas  # type: ignore[assignment]

    emitted: list[tuple[Any, str, bool, Any]] = []
    worker.device_switched.connect(lambda s, r, hm, snap: emitted.append((s, r, hm, snap)))
    worker.set_device(requested, True)

    assert unload_called == []
    assert eng.pipe is fake_pipe
    assert eng.model_id == "/models/local_cosmos.safetensors"
    assert worker.active_atlas is sentinel_atlas
    assert len(emitted) == 1
    assert emitted[0][0]["model_id"] == "/models/local_cosmos.safetensors"
    assert emitted[0][1] == requested
    assert emitted[0][2] is False  # local model was NOT unloaded


# ---------------------------------------------------------------------------
# 4. Real GPU -> CPU device switch unloads local model & resets tabs + defaults
# ---------------------------------------------------------------------------


def test_gpu_to_cpu_device_switch_unloads_local_model_and_resets_tabs(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _mock_detect(dev: str | None = None) -> tuple[str, torch.dtype, bool, str]:
        if dev == "cpu":
            return ("cpu", torch.float32, False, "CPU")
        return ("cuda", torch.float16, True, "Mock GPU")

    monkeypatch.setattr(engine_mod, "_detect_device", _mock_detect)
    eng = DiffusionEngine(device="auto")
    assert eng.device == "cuda"

    win = _make_window(monkeypatch, eng)
    try:
        # Simulate a non-video local model loaded on GPU (locks video frames/fps/I2V)
        unloaded: list[bool] = []
        eng.pipe = SimpleNamespace(unload=lambda: unloaded.append(True))
        eng.model_id = "/models/local_image_only.safetensors"
        eng.family = "sdxl"
        eng.capabilities = {
            "arch": "SDXL",
            "is_video": False,
            "supports_image": False,
            "supports_mask": False,
            "supports_strength": False,
            "supports_sculpt": False,
        }
        win._on_model_loaded(eng.get_status())
        win._set_busy(False)
        win._worker.active_atlas = object()  # type: ignore[assignment]
        win._show_toast = MagicMock()

        assert win.video_tab.spin_frames.isEnabled() is False
        assert win.image_tab.btn_inpaint_mask.isEnabled() is False

        # Switch from GPU to CPU
        idx_cpu = win.combo_device.findData("cpu")
        assert idx_cpu >= 0
        win.combo_device.setCurrentIndex(idx_cpu)
        _wait_until(qapp, lambda: not win._busy and eng.device == "cpu")

        assert unloaded == [True]
        assert eng.pipe is None
        assert eng.model_id is None
        assert win._worker.active_atlas is None
        assert "No model loaded" in win.lbl_active_model.text()
        assert "CPU Mode · Idle" in win.pill_status.text()

        # Both tab capability gates and CPU device defaults are reset
        _assert_all_tabs_unlocked(win)
        assert win.image_tab.combo_res.currentData() == (128, 128)
        assert win.image_tab.spin_steps.value() == 6
    finally:
        win.close()
        qapp.processEvents()


def test_gpu_to_cpu_device_switch_keeps_hosted_model_and_skips_tab_unload(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _mock_detect(dev: str | None = None) -> tuple[str, torch.dtype, bool, str]:
        if dev == "cpu":
            return ("cpu", torch.float32, False, "CPU")
        return ("cuda", torch.float16, True, "Mock GPU")

    monkeypatch.setattr(engine_mod, "_detect_device", _mock_detect)
    eng = DiffusionEngine(device="auto")
    win = _make_window(monkeypatch, eng)
    try:
        hosted_st = eng.load_model("hosted:pollinations:flux", allow_online=True)
        win._on_model_loaded(hosted_st)
        win._set_busy(False)
        win._show_toast = MagicMock()

        idx_cpu = win.combo_device.findData("cpu")
        win.combo_device.setCurrentIndex(idx_cpu)
        _wait_until(qapp, lambda: not win._busy and eng.device == "cpu")

        assert isinstance(eng.pipe, HostedPipelineFacade)
        assert eng.model_id == "hosted:pollinations:flux"
        # Hosted capability locks must remain active since the hosted model stayed loaded
        assert win.image_tab._is_hosted is True
        assert win.video_tab._is_hosted is True
        assert win.comic_tab._is_hosted is True
        assert win.viewer_tab._is_hosted is True
        assert win.sculpt_tab._is_hosted is True
    finally:
        win.close()
        qapp.processEvents()


# ---------------------------------------------------------------------------
# 5. SystemGuardDialog unload parity with toolbar unload
# ---------------------------------------------------------------------------


def test_system_guard_dialog_unload_clears_atlas_header_and_all_five_tabs(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(engine_mod, "_detect_device", lambda *a, **kw: ("cpu", torch.float32, False, "Mock CPU"))
    eng = DiffusionEngine(device="cpu")
    win = _make_window(monkeypatch, eng)
    try:
        # Load a hosted model so all 5 tabs have capability locks engaged
        hosted_st = eng.load_model("hosted:pollinations:flux", allow_online=True)
        win._on_model_loaded(hosted_st)
        win._set_busy(False)
        win._worker.active_atlas = object()  # type: ignore[assignment]
        win._show_toast = MagicMock()

        assert "Free Cloud" in win.pill_status.text()
        assert win.image_tab.btn_inpaint_mask.isEnabled() is False
        assert win.video_tab.btn_gen.isEnabled() is False
        assert win.comic_tab.btn_gen.isEnabled() is False
        assert win.viewer_tab.btn_scan.isEnabled() is False
        assert win.sculpt_tab.btn_add.isEnabled() is False

        dlg = SystemGuardDialog(
            win.engine,
            win.guard,
            parent=win,
            unload_model_cb=win._unload_model_for_guard_dialog,
            vram_scanner=lambda: [],
            confirm_evict=False,
            settings_store=win.settings_store,
        )
        dlg.model_unloaded.connect(win._on_model_unloaded)
        dlg.vram_changed.connect(win._on_vram_evicted)
        win._guard_dialog = dlg
        try:
            _wait_until(qapp, lambda: dlg.btn_refresh_vram.isEnabled())
            assert dlg.btn_unload_mirror.isEnabled() is True

            dlg.btn_unload_mirror.click()
            _wait_until(qapp, lambda: not dlg._unload_busy and eng.pipe is None)

            assert eng.pipe is None
            assert eng.model_id is None
            assert win._worker.active_atlas is None
            assert "No model loaded" in win.lbl_active_model.text()
            assert "Idle" in win.pill_status.text()
            _assert_all_tabs_unlocked(win)
        finally:
            win._guard_dialog = None
            dlg.close()
    finally:
        win.close()
        qapp.processEvents()


# ---------------------------------------------------------------------------
# 6. Direct tab on_model_unloaded contract across all five workspace tabs
# ---------------------------------------------------------------------------


def test_all_five_tabs_implement_on_model_unloaded_and_reset_capability_gates(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(engine_mod, "_detect_device", lambda *a, **kw: ("cpu", torch.float32, False, "Mock CPU"))
    eng = DiffusionEngine(device="cpu")
    win = _make_window(monkeypatch, eng)
    try:
        # Lock all 5 tabs with a restrictive hosted + non-video status
        restrictive_status = {
            "device": "cpu",
            "model_id": "hosted:pollinations:flux",
            "family": "hosted",
            "capabilities": {
                "is_hosted": True,
                "is_video": False,
                "supports_mask": False,
                "supports_image": False,
                "supports_strength": False,
                "supports_sculpt": False,
            },
        }
        for spec in win._tab_specs:
            spec.widget.on_model_loaded(restrictive_status)
        win._set_busy(False)

        # Verify locks are engaged
        assert win.image_tab.btn_inpaint_mask.isEnabled() is False
        assert win.video_tab.spin_frames.isEnabled() is False
        assert win.video_tab.btn_gen.isEnabled() is False
        assert win.comic_tab.btn_gen.isEnabled() is False
        assert win.viewer_tab.btn_scan.isEnabled() is False
        assert win.sculpt_tab.btn_add.isEnabled() is False

        # Trigger on_model_unloaded on every tab
        idle_status = {"device": "cpu", "model_id": None, "family": None, "capabilities": {}}
        for spec in win._tab_specs:
            spec.widget.on_model_unloaded(idle_status)

        _assert_all_tabs_unlocked(win)
    finally:
        win.close()
        qapp.processEvents()
