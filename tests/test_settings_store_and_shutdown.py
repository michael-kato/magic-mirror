"""Headless tests for AppSettingsStore persistence, migration, and uniform Qt shutdown hooks."""
from __future__ import annotations

import inspect
import json
import os
import threading
import time
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from PySide6.QtCore import QSettings, QThread
from PySide6.QtWidgets import QApplication, QFileDialog, QWidget

import magic_mirror
from logging_utils import clear_diagnostic_entries, get_diagnostic_entries
from resource_guard import GuardPolicy, ResourceGuard
from tabs import (
    AppSettingsStore,
    ComicTab,
    ImageGenTab,
    ModelHubDialog,
    ModelInsightsDrawer,
    ModelViewerTab,
    SystemGuardDialog,
    VideoGenTab,
    export_service,
    get_shared_ui_task_runner,
    set_shared_settings_store,
    shutdown_qthread,
)
from tabs.settings_store import SCHEMA_VERSION, GuardPolicySettings, normalize_model_settings


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _wait_until(app: QApplication, predicate: Any, timeout_s: float = 3.0) -> bool:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.01)
    app.processEvents()
    return bool(predicate())


def _make_stub_engine() -> MagicMock:
    eng = MagicMock()
    eng.pipe = None
    eng.model_id = "demo-model.safetensors"
    eng.device = "cpu"
    eng.capabilities = {}
    eng.list_local_assets.return_value = {"models": [], "text_encoders": [], "vaes": [], "native_runtime": True}
    eng.get_status.return_value = {"model_id": eng.model_id, "device": "cpu", "capabilities": {}}
    eng.sculptor = MagicMock()
    eng.sculptor.rules = []
    eng.sculptor.head_scales = {}
    eng.sculptor.global_lora_scale = 1.0
    return eng


# ---------------------------------------------------------------------------
# 1. AppSettingsStore: atomic writes, validation, alias normalization, recovery
# ---------------------------------------------------------------------------


def test_settings_store_atomic_persistence_and_reload(tmp_path: Path) -> None:
    cfg_path = tmp_path / "user_config" / "settings.json"
    store = AppSettingsStore(path=cfg_path, migrate_legacy=False)

    assert store.set_model_settings(
        "cosmos-img.safetensors",
        {
            "steps": 18,
            "cfg": 4.5,
            "grid": 2,
            "width": 768,
            "height": 768,
            "decoder": "latent_rgb",
            "half_step_cfg": True,
            "frames": 17,
            "panel_count": 4,
        },
    )
    assert cfg_path.is_file()
    # No leftover atomic temp files
    assert list(cfg_path.parent.glob("*.tmp")) == []

    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert raw["schema_version"] == SCHEMA_VERSION
    assert raw["model_settings"]["cosmos-img.safetensors"]["num_frames"] == 17
    assert "frames" not in raw["model_settings"]["cosmos-img.safetensors"]
    assert raw["model_settings"]["cosmos-img.safetensors"]["panels"] == 4
    assert "panel_count" not in raw["model_settings"]["cosmos-img.safetensors"]

    # Reload into fresh store
    reloaded = AppSettingsStore(path=cfg_path, migrate_legacy=False)
    ms = reloaded.get_model_settings("cosmos-img.safetensors")
    assert ms["steps"] == 18
    assert ms["cfg"] == 4.5
    assert ms["num_frames"] == 17
    assert ms["panels"] == 4
    assert ms["half_step_cfg"] is True


def test_settings_store_validates_types_and_normalizes_aliases() -> None:
    normalized = normalize_model_settings(
        {
            "steps": "not-an-int",
            "cfg": True,  # bool must not pass as float
            "grid": False,  # bool must not pass as int
            "width": 512,
            "height": 512,
            "decoder": 123,
            "half_step_cfg": "yes",
            "teacache": True,
            "frames": 25,
            "panel_count": 3,
        }
    )
    assert "steps" not in normalized
    assert "cfg" not in normalized
    assert "grid" not in normalized
    assert "decoder" not in normalized
    assert "half_step_cfg" not in normalized
    assert normalized["width"] == 512
    assert normalized["height"] == 512
    assert normalized["teacache"] is True
    assert normalized["num_frames"] == 25
    assert "frames" not in normalized
    assert normalized["panels"] == 3
    assert "panel_count" not in normalized

    # Canonical keys take precedence when both canonical and alias are present
    both = normalize_model_settings({"num_frames": 33, "frames": 9, "panels": 6, "panel_count": 2})
    assert both["num_frames"] == 33
    assert both["panels"] == 6


def test_settings_store_recovers_from_corrupt_json_and_logs_diagnostic(tmp_path: Path) -> None:
    clear_diagnostic_entries()
    cfg_path = tmp_path / "settings.json"
    cfg_path.write_text("{corrupt json!!!", encoding="utf-8")

    store = AppSettingsStore(path=cfg_path, migrate_legacy=False)
    assert store.last_error is not None
    assert store.get_model_settings("anything") == {}
    entries = get_diagnostic_entries()
    assert any(e["source"] == "settings_store:load" for e in entries)


def test_settings_store_write_error_not_swallowed_and_ui_notifies(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clear_diagnostic_entries()
    cfg_path = tmp_path / "settings.json"
    store = AppSettingsStore(path=cfg_path, migrate_legacy=False)

    monkeypatch.setattr(os, "replace", MagicMock(side_effect=PermissionError("read-only filesystem")))
    ok = store.set_model_settings("sdxl.safetensors", {"steps": 12})
    assert ok is False
    assert store.last_error is not None
    assert "read-only filesystem" in store.last_error
    assert any(e["source"] == "settings_store:save" for e in get_diagnostic_entries())

    # ImageGenTab notifies user instead of claiming save succeeded
    tab = ImageGenTab(_make_stub_engine(), {"models": [{"id": "sdxl.safetensors", "name": "SDXL"}]}, store)
    toasts: list[str] = []
    tab.toast_requested.connect(toasts.append)
    tab._on_save_for_model_clicked()
    assert any("Failed to save settings" in msg for msg in toasts)


def test_settings_store_migrates_legacy_files_once_without_deleting_legacy(tmp_path: Path) -> None:
    legacy_json = tmp_path / "legacy" / "model_settings.json"
    legacy_json.parent.mkdir(parents=True)
    legacy_payload = {
        "wan-video.safetensors": {"width": 640, "height": 384, "frames": 17, "steps": 10},
        "cosmos-comic.safetensors": {"width": 512, "height": 512, "panel_count": 2},
    }
    legacy_json.write_text(json.dumps(legacy_payload), encoding="utf-8")

    legacy_ini = tmp_path / "legacy_qsettings.ini"
    qs = QSettings(str(legacy_ini), QSettings.Format.IniFormat)
    export_img_dir = tmp_path / "exported_images"
    export_img_dir.mkdir()
    qs.setValue("export/last_dir/images", str(export_img_dir))
    qs.sync()

    new_cfg = tmp_path / "config" / "settings.json"
    store = AppSettingsStore(
        path=new_cfg,
        legacy_settings_path=legacy_json,
        legacy_qsettings=qs,
        migrate_legacy=True,
    )

    # Legacy file must remain untouched
    assert legacy_json.is_file()
    assert store.get_model_settings("wan-video.safetensors")["num_frames"] == 17
    assert "frames" not in store.get_model_settings("wan-video.safetensors")
    assert store.get_model_settings("cosmos-comic.safetensors")["panels"] == 2
    assert "panel_count" not in store.get_model_settings("cosmos-comic.safetensors")
    assert store.get_export_dir("images") == str(export_img_dir)

    # User updates setting; subsequent load must NOT overwrite with legacy values
    assert store.set_model_settings("wan-video.safetensors", {"num_frames": 41, "steps": 20})
    store2 = AppSettingsStore(
        path=new_cfg,
        legacy_settings_path=legacy_json,
        legacy_qsettings=qs,
        migrate_legacy=True,
    )
    assert store2.get_model_settings("wan-video.safetensors")["num_frames"] == 41


# ---------------------------------------------------------------------------
# 2. export_service delegation, tab contracts, and dialog persistence
# ---------------------------------------------------------------------------


def test_export_service_delegates_to_settings_store_when_no_custom_qsettings(tmp_path: Path) -> None:
    store = AppSettingsStore(path=tmp_path / "settings.json", migrate_legacy=False)
    set_shared_settings_store(store)
    try:
        out_dir = tmp_path / "my_exports"
        out_dir.mkdir()
        saved = export_service.set_export_dir(export_service.CATEGORY_IMAGES, out_dir / "shot.png")
        assert saved == out_dir
        assert store.get_export_dir(export_service.CATEGORY_IMAGES) == str(out_dir)
        assert export_service.get_export_dir(export_service.CATEGORY_IMAGES) == out_dir

        # Custom QSettings remains independent
        custom_dir = tmp_path / "custom_qsettings_exports"
        custom_dir.mkdir()
        custom_qs = QSettings(str(tmp_path / "custom.ini"), QSettings.Format.IniFormat)
        export_service.set_export_dir(export_service.CATEGORY_IMAGES, custom_dir, settings=custom_qs)
        assert export_service.get_export_dir(export_service.CATEGORY_IMAGES, settings=custom_qs) == custom_dir
        assert export_service.get_export_dir(export_service.CATEGORY_IMAGES) == out_dir
    finally:
        set_shared_settings_store(None)


def test_tabs_have_no_save_settings_cb_parameter_and_read_canonical_keys(qapp: QApplication) -> None:
    for tab_cls in (ImageGenTab, VideoGenTab, ComicTab):
        params = inspect.signature(tab_cls.__init__).parameters
        assert "save_settings_cb" not in params
        assert "settings_store" in params

    store = AppSettingsStore.in_memory(
        {
            "wan-alias": {"frames": 13, "steps": 10},
            "comic-alias": {"panel_count": 3, "steps": 9},
        }
    )
    eng = _make_stub_engine()
    vid_tab = VideoGenTab(eng, {"models": [], "text_encoders": [], "vaes": []}, store)
    comic_tab = ComicTab(eng, {"models": []}, store)
    assert not hasattr(vid_tab, "_save_settings_cb")
    assert not hasattr(comic_tab, "_save_settings_cb")

    vid_tab.spin_frames.setValue(13)
    vid_tab.spin_steps.setValue(10)
    vid_tab.on_model_loaded({"model_id": "wan-alias", "cpu_decode_default": True})
    assert vid_tab.spin_frames.value() == 13

    idx3 = comic_tab.combo_count.findData(3)
    if idx3 >= 0:
        comic_tab.combo_count.setCurrentIndex(idx3)
    comic_tab.spin_steps.setValue(9)
    comic_tab.on_model_loaded({"model_id": "comic-alias", "cpu_decode_default": True})
    assert comic_tab.spin_steps.value() == 9


def test_guard_dialog_and_model_hub_dialog_persist_across_restarts(
    qapp: QApplication, tmp_path: Path
) -> None:
    cfg_path = tmp_path / "settings.json"
    store1 = AppSettingsStore(path=cfg_path, migrate_legacy=False)

    # 1) SystemGuardDialog policy edits persist
    guard1 = ResourceGuard(GuardPolicy(), execution_device="cpu")
    dlg1 = SystemGuardDialog(_make_stub_engine(), guard1, settings_store=store1)
    try:
        dlg1.chk_guard_enabled.setChecked(False)
        dlg1.spin_min_vram.setValue(4.25)
        dlg1.spin_min_ram.setValue(9.5)
        dlg1.spin_emerg_vram.setValue(2.0)
        dlg1.spin_max_other_gpu.setValue(72)
    finally:
        dlg1.close()

    # Restart: reload store and apply to fresh GuardPolicy
    store2 = AppSettingsStore(path=cfg_path, migrate_legacy=False)
    policy2 = GuardPolicy()
    store2.apply_guard_policy(policy2)
    assert policy2.enabled is False
    assert policy2.min_vram_free_gb == pytest.approx(4.25)
    assert policy2.min_ram_avail_gb == pytest.approx(9.5)
    assert policy2.emergency_vram_free_gb == pytest.approx(2.0)
    assert policy2.max_other_gpu_busy_pct == 72

    # 2) ModelHubDialog destination folder persists
    custom_models_dir = tmp_path / "my_models"
    custom_models_dir.mkdir()
    hub1 = ModelHubDialog(settings_store=store1)
    try:
        with patch.object(QFileDialog, "getExistingDirectory", return_value=str(custom_models_dir)):
            hub1._on_pick_dest_dir()
        assert hub1._dest_root == custom_models_dir
    finally:
        hub1.close()

    store3 = AppSettingsStore(path=cfg_path, migrate_legacy=False)
    hub2 = ModelHubDialog(settings_store=store3)
    try:
        assert hub2._dest_root == custom_models_dir
        assert hub2.edit_dest_dir.text() == str(custom_models_dir)
    finally:
        hub2.close()


def test_guard_policy_vram_thresholds_clamped_on_load_and_edit(
    qapp: QApplication, tmp_path: Path
) -> None:
    cfg_path = tmp_path / "settings.json"
    # 1) Persisted inverted or equal limits self-heal on startup load
    cfg_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "guard_policy": {
                    "enabled": True,
                    "min_vram_free_gb": 1.0,
                    "min_ram_avail_gb": 6.0,
                    "emergency_vram_free_gb": 2.5,
                    "max_other_gpu_busy_pct": 88,
                },
            }
        ),
        encoding="utf-8",
    )
    store = AppSettingsStore(path=cfg_path, migrate_legacy=False)
    loaded = store.get_guard_policy()
    assert loaded.min_vram_free_gb == pytest.approx(1.0)
    assert loaded.emergency_vram_free_gb == pytest.approx(0.85)
    assert loaded.emergency_vram_free_gb < loaded.min_vram_free_gb

    # Equal values at the 0.5 GB minimum clamp to 0.35 GB (above the 0.3 GB floor)
    at_floor = GuardPolicySettings.from_dict(
        {"min_vram_free_gb": 0.5, "emergency_vram_free_gb": 0.5}
    )
    assert at_floor.min_vram_free_gb == pytest.approx(0.5)
    assert at_floor.emergency_vram_free_gb == pytest.approx(0.35)

    # 2) Dialog clamps inverted initial policy during setup and on live edits without recursive writes
    guard = ResourceGuard(GuardPolicy(min_vram_free_gb=1.0, emergency_vram_free_gb=2.0), execution_device="cpu")
    save_calls = 0
    orig_set_guard_policy = store.set_guard_policy

    def _counting_set_guard_policy(policy: GuardPolicy | GuardPolicySettings) -> bool:
        nonlocal save_calls
        save_calls += 1
        return orig_set_guard_policy(policy)

    dlg = SystemGuardDialog(_make_stub_engine(), guard, settings_store=store)
    try:
        assert dlg.spin_min_vram.value() == pytest.approx(1.0)
        assert dlg.spin_emerg_vram.maximum() == pytest.approx(0.85)
        assert dlg.spin_emerg_vram.value() == pytest.approx(0.85)

        with patch.object(store, "set_guard_policy", side_effect=_counting_set_guard_policy):
            # Lowering min_vram to its 0.5 GB floor clamps emerg_vram to 0.35 GB in a single write
            dlg.spin_min_vram.setValue(0.5)
            assert save_calls == 1
            assert dlg.spin_emerg_vram.maximum() == pytest.approx(0.35)
            assert dlg.spin_emerg_vram.value() == pytest.approx(0.35)
            assert guard.policy.min_vram_free_gb == pytest.approx(0.5)
            assert guard.policy.emergency_vram_free_gb == pytest.approx(0.35)

            # Raising emerg_vram above min_vram - 0.15 is capped by the spinbox maximum
            dlg.spin_min_vram.setValue(2.0)
            assert dlg.spin_emerg_vram.maximum() == pytest.approx(1.85)
            dlg.spin_emerg_vram.setValue(3.0)
            assert dlg.spin_emerg_vram.value() == pytest.approx(1.85)
            assert guard.policy.emergency_vram_free_gb == pytest.approx(1.85)
    finally:
        dlg.close()

    # Persisted settings reflect the clamped thresholds
    reloaded = AppSettingsStore(path=cfg_path, migrate_legacy=False).get_guard_policy()
    assert reloaded.min_vram_free_gb == pytest.approx(2.0)
    assert reloaded.emergency_vram_free_gb == pytest.approx(1.85)


# ---------------------------------------------------------------------------
# 3. Uniform shutdown hooks, UiTaskRunner invalidation, and shutdown_qthread
# ---------------------------------------------------------------------------


class _BlockingQThread(QThread):
    def __init__(self, release_event: threading.Event, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._release_event = release_event
        self.cancelled = False

    def cancel(self) -> None:
        self.cancelled = True

    def run(self) -> None:
        self._release_event.wait(timeout=3.0)


def test_shutdown_qthread_clean_exit_and_timeout_detachment(qapp: QApplication) -> None:
    parent = QWidget()

    # Clean exit case
    release_fast = threading.Event()
    th_fast = _BlockingQThread(release_fast, parent=parent)
    th_fast.start()
    assert shutdown_qthread(th_fast, 1500, cancel_fn=release_fast.set) is True
    assert not th_fast.isRunning()

    # Timeout detachment case: parent is cleared and thread does not abort when parent is destroyed
    release_slow = threading.Event()
    th_slow = _BlockingQThread(release_slow, parent=parent)
    th_slow.start()
    try:
        exited = shutdown_qthread(th_slow, 30, cancel_fn=th_slow.cancel)
        assert exited is False
        assert th_slow.cancelled is True
        assert th_slow.parent() is None
    finally:
        release_slow.set()
        th_slow.wait(2000)
        parent.deleteLater()
        qapp.processEvents()


def test_model_hub_dialog_close_event_detaches_slow_download_thread(
    qapp: QApplication, tmp_path: Path
) -> None:
    store = AppSettingsStore(path=tmp_path / "settings.json", migrate_legacy=False)
    dlg = ModelHubDialog(settings_store=store)
    release_slow = threading.Event()
    slow_dl = _BlockingQThread(release_slow, parent=dlg)
    slow_dl.start()
    dlg._dl_thread = slow_dl  # type: ignore[assignment]
    try:
        # Trigger real closeEvent with short timeout by patching shutdown_qthread timeout arg
        orig_shutdown = shutdown_qthread
        with patch(
            "tabs.model_hub_dialog.shutdown_qthread",
            side_effect=lambda th, _ms, cancel_fn=None: orig_shutdown(th, 30, cancel_fn=cancel_fn),
        ) as spy_shutdown:
            dlg.close()
        spy_shutdown.assert_called_once()
        assert slow_dl.cancelled is True
        assert slow_dl.parent() is None
    finally:
        release_slow.set()
        slow_dl.wait(2000)
        qapp.processEvents()


def test_model_viewer_tab_and_insights_drawer_invalidate_ui_task_runner_on_shutdown(
    qapp: QApplication,
) -> None:
    runner = get_shared_ui_task_runner()

    # 1) ModelViewerTab.on_shutdown invalidates owner so late completion is dropped
    eng = _make_stub_engine()
    viewer = ModelViewerTab(eng)
    viewer_gate = threading.Event()
    viewer_delivered: list[Any] = []
    runner.submit(
        lambda: (viewer_gate.wait(timeout=2.0), "done")[1],
        owner=viewer,
        key="clear_snippets",
        on_success=viewer_delivered.append,
    )
    viewer.on_shutdown()
    viewer_gate.set()
    assert _wait_until(qapp, lambda: runner.active_count() == 0)
    assert viewer_delivered == []

    # 2) ModelInsightsDrawer.on_shutdown invalidates owner so late completion is dropped
    drawer = ModelInsightsDrawer()
    drawer_gate = threading.Event()
    drawer_delivered: list[Any] = []
    runner.submit(
        lambda: (drawer_gate.wait(timeout=2.0), "report")[1],
        owner=drawer,
        key="inspect_safetensors",
        on_success=drawer_delivered.append,
    )
    drawer.on_shutdown()
    drawer_gate.set()
    assert _wait_until(qapp, lambda: runner.active_count() == 0)
    assert drawer_delivered == []


def test_main_window_close_iterates_tab_specs_and_uses_ui_task_runner_for_discovery(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert not hasattr(magic_mirror, "_AssetDiscoveryThread")

    store = AppSettingsStore(path=tmp_path / "settings.json", migrate_legacy=False)
    gate = threading.Event()

    def _slow_discover() -> dict[str, Any]:
        gate.wait(timeout=2.0)
        return {"models": [], "text_encoders": [], "vaes": [], "native_runtime": True}

    monkeypatch.setattr("engine.discover_local_models", _slow_discover)

    win = magic_mirror.MagicMirrorWindow(device="cpu", settings_store=store)
    assert not hasattr(win, "_discovery_thread")

    shutdown_calls: list[str] = []
    for spec in win._tab_specs:
        orig_on_shutdown = spec.widget.on_shutdown

        def _wrapped(tid: str = spec.tab_id, fn: Any = orig_on_shutdown) -> None:
            shutdown_calls.append(tid)
            fn()

        monkeypatch.setattr(spec.widget, "on_shutdown", _wrapped)

    with patch("magic_mirror.shutdown_qthread", wraps=shutdown_qthread) as spy_shutdown:
        win.close()

    gate.set()
    _wait_until(qapp, lambda: get_shared_ui_task_runner().active_count() == 0)

    assert shutdown_calls == [spec.tab_id for spec in win._tab_specs]
    spy_shutdown.assert_called_once()
    # Discovery completed after closeEvent must not mutate closed window state
    assert win._assets_ready is False
