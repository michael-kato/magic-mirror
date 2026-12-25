"""Unit and headless Qt integration tests for the unified versioned WorkspacePreferences store."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PIL import Image
from PySide6.QtWidgets import QApplication, QFileDialog

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import magic_mirror
from resource_guard import GuardPolicy
from tabs.common import MAGIC_MIRROR_STYLE
from tabs.comic_tab import STORY_PRESETS
from tabs.guard_dialog import SystemGuardDialog
from workspace_prefs import (
    SCHEMA_VERSION,
    WorkspacePreferences,
    clamp_window_geometry,
)


@pytest.fixture(scope="session")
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


def _fake_assets(tmp_path: Path) -> dict[str, Any]:
    img_model = str(tmp_path / "cosmos_image_2b.safetensors")
    vid_model = str(tmp_path / "wan22_ti2v_5b.safetensors")
    return {
        "models": [
            {
                "id": img_model,
                "name": "Cosmos Image 2B",
                "family": "cosmos_image",
                "default_steps": 18,
                "default_cfg": 4.5,
                "default_width": 768,
                "default_height": 768,
            },
            {
                "id": vid_model,
                "name": "Wan 2.2 TI2V 5B",
                "family": "wan_video",
                "is_video": True,
                "default_frames": 25,
                "default_fps": 16,
                "default_steps": 24,
                "default_cfg": 6.5,
                "default_width": 832,
                "default_height": 480,
                "default_teacache": False,
            },
        ],
        "text_encoders": [],
        "vaes": [],
        "native_runtime": True,
    }


def _make_window(
    qapp: QApplication,
    prefs_path: Path,
    legacy_path: Path | None = None,
) -> magic_mirror.MagicMirrorWindow:
    win = magic_mirror.MagicMirrorWindow(
        prefs_path=prefs_path,
        legacy_settings_path=legacy_path or (prefs_path.parent / "nonexistent_legacy.json"),
    )
    win.show()
    _flush(qapp)
    return win


# ---------------------------------------------------------------------------
# Pure Store Unit Tests
# ---------------------------------------------------------------------------


def test_schema_v1_defaults_and_privacy_default(tmp_path: Path) -> None:
    prefs_path = tmp_path / "cfg" / "workspace_preferences.json"
    prefs = WorkspacePreferences(path=prefs_path, legacy_path=tmp_path / "none.json")
    prefs.load()

    assert prefs.schema_version == SCHEMA_VERSION == 1
    assert prefs.toggles["image_online_presets"] is False
    assert prefs.toggles["video_online_presets"] is False
    assert prefs.toggles["viewer_auto_resolve"] is False
    assert prefs.toggles["viewer_billboards"] is True
    assert prefs.toggles["viewer_autorot"] is True
    assert prefs.toggles["viewer_card_size"] == 105

    gp = prefs.to_guard_policy()
    default_gp = GuardPolicy()
    assert gp.enabled == default_gp.enabled
    assert gp.min_vram_free_gb == default_gp.min_vram_free_gb
    assert gp.min_ram_avail_gb == default_gp.min_ram_avail_gb
    assert gp.emergency_vram_free_gb == default_gp.emergency_vram_free_gb
    assert gp.max_other_gpu_busy_pct == default_gp.max_other_gpu_busy_pct

    res = prefs.save()
    assert res.ok is True
    data = json.loads(prefs_path.read_text(encoding="utf-8"))
    assert data["schema_version"] == 1


def test_legacy_model_settings_migration_preserves_original(tmp_path: Path) -> None:
    legacy_path = tmp_path / "model_settings.json"
    legacy_payload = {
        "/models/flux.safetensors": {
            "steps": 28,
            "cfg": 3.5,
            "grid": 2,
            "width": 1024,
            "height": 1024,
            "negative_prompt": "blurry, watermark",
            "teacache": True,
        }
    }
    legacy_text = json.dumps(legacy_payload, indent=2)
    legacy_path.write_text(legacy_text, encoding="utf-8")

    prefs_path = tmp_path / "config" / "workspace_preferences.json"
    prefs = WorkspacePreferences(path=prefs_path, legacy_path=legacy_path)
    prefs.load()

    assert prefs.migrated_from_legacy is True
    assert "/models/flux.safetensors" in prefs.image_model_settings
    migrated = prefs.image_model_settings["/models/flux.safetensors"]
    assert migrated["steps"] == 28
    assert migrated["cfg"] == 3.5
    assert migrated["grid"] == 2
    assert migrated["teacache"] is True
    assert migrated["negative_prompt"] == "blurry, watermark"

    # Legacy file must remain completely untouched
    assert legacy_path.is_file()
    assert legacy_path.read_text(encoding="utf-8") == legacy_text
    # New versioned file created
    assert prefs_path.is_file()
    written = json.loads(prefs_path.read_text(encoding="utf-8"))
    assert written["schema_version"] == 1
    assert "/models/flux.safetensors" in written["model_settings"]["image"]


def test_corrupt_json_and_out_of_range_values_fall_back_safely(tmp_path: Path) -> None:
    prefs_path = tmp_path / "workspace_preferences.json"
    prefs_path.write_text("{not valid json!!!", encoding="utf-8")

    prefs = WorkspacePreferences(path=prefs_path)
    prefs.load()
    assert prefs.loaded_with_fallback is True
    assert prefs.guard_policy["min_vram_free_gb"] == GuardPolicy().min_vram_free_gb

    # Hand-edited file with invalid types and out-of-range numbers
    bad_data = {
        "schema_version": 1,
        "guard_policy": {
            "enabled": "yes",  # invalid bool -> default True
            "min_vram_free_gb": 999.0,  # clamped to 8.0
            "min_ram_avail_gb": "bad",  # fallback to 6.0
            "emergency_vram_free_gb": 0.01,  # clamped to 0.3
            "max_other_gpu_busy_pct": 10,  # clamped to 40
        },
        "window": {
            "width": 100,  # clamped to 1160
            "height": 100,  # clamped to 720
            "active_tab_id": "nonexistent_tab",  # fallback to image_gen
            "image_splitter_sizes": [-5, 0],  # ignored -> None
        },
        "toggles": {
            "image_online_presets": "true",  # invalid bool -> False
            "viewer_card_size": 999,  # clamped to 180
        },
        "model_settings": {
            "video": {
                "m1": {"frames": 500, "fps": 1, "steps": 999, "cfg": -5.0},
            }
        },
    }
    prefs_path.write_text(json.dumps(bad_data), encoding="utf-8")
    prefs.load()

    assert prefs.guard_policy["enabled"] is True
    assert prefs.guard_policy["min_vram_free_gb"] == 8.0
    assert prefs.guard_policy["min_ram_avail_gb"] == 6.0
    assert prefs.guard_policy["emergency_vram_free_gb"] == 0.3
    assert prefs.guard_policy["max_other_gpu_busy_pct"] == 40
    assert prefs.window["width"] == 1160
    assert prefs.window["height"] == 720
    assert prefs.window["active_tab_id"] == "image_gen"
    assert prefs.window["image_splitter_sizes"] is None
    assert prefs.toggles["image_online_presets"] is False
    assert prefs.toggles["viewer_card_size"] == 180
    assert prefs.video_model_settings["m1"] == {
        "frames": 81,
        "fps": 6,
        "steps": 60,
        "cfg": 0.0,
    }


def test_atomic_save_failure_preserves_prior_file_and_cleans_temp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prefs_path = tmp_path / "workspace_preferences.json"
    prefs = WorkspacePreferences(path=prefs_path)
    prefs.guard_policy["min_vram_free_gb"] = 3.5
    assert prefs.save().ok is True
    original_content = prefs_path.read_text(encoding="utf-8")

    # Simulate os.replace failure mid-save
    def boom(_src: Any, _dst: Any) -> None:
        raise PermissionError("Read-only file system")

    monkeypatch.setattr("workspace_prefs.os.replace", boom)
    prefs.guard_policy["min_vram_free_gb"] = 7.0
    res = prefs.save()

    assert res.ok is False
    assert isinstance(res.exception, PermissionError)
    assert "Read-only" in res.error
    # Prior file on disk is preserved intact
    assert prefs_path.read_text(encoding="utf-8") == original_content
    # No leftover .tmp files
    assert list(tmp_path.glob(".workspace_prefs_*.tmp")) == []


def test_clamp_window_geometry_handles_disconnected_monitors_and_bounds() -> None:
    screens = [(0, 0, 1920, 1080), (1920, 0, 1920, 1080)]

    # Valid position on second monitor stays on second monitor
    assert clamp_window_geometry((2000, 50, 1400, 900), screens) == (2000, 50, 1400, 900)

    # Disconnected third monitor clamps cleanly onto primary display
    cx, cy, cw, ch = clamp_window_geometry((5000, 2000, 1500, 900), [(0, 0, 1920, 1080)])
    assert 0 <= cx <= 1920 - cw
    assert 0 <= cy <= 1080 - ch
    assert cw == 1500 and ch == 900

    # Oversized and undersized dimensions clamp properly
    assert clamp_window_geometry((100, 100, 3000, 2000), [(0, 0, 1920, 1080)]) == (0, 0, 1920, 1080)
    assert clamp_window_geometry((-50, -50, 400, 300), [(0, 0, 1920, 1080)]) == (0, 0, 1160, 720)


# ---------------------------------------------------------------------------
# Headless Qt Integration Tests (Round-Trip Across Restarts)
# ---------------------------------------------------------------------------


def test_guard_policy_persists_across_restart_before_first_preflight(
    qapp: QApplication, tmp_path: Path
) -> None:
    prefs_path = tmp_path / "workspace_preferences.json"
    win1 = _make_window(qapp, prefs_path)
    try:
        dlg = SystemGuardDialog(win1.engine, win1.guard, parent=win1)
        dlg.policy_changed.connect(win1._on_guard_policy_changed)
        dlg.chk_guard_enabled.setChecked(False)
        dlg.spin_min_vram.setValue(5.5)
        dlg.spin_min_ram.setValue(12.0)
        dlg.spin_emerg_vram.setValue(2.1)
        dlg.spin_max_other_gpu.setValue(72)
        dlg.close()
        win1.flush_preferences()
    finally:
        win1.close()
        _flush(qapp)

    # Relaunch: ResourceGuard must already have the saved reserves before any job check
    win2 = _make_window(qapp, prefs_path)
    try:
        p = win2.guard.policy
        assert p.enabled is False
        assert p.min_vram_free_gb == pytest.approx(5.5)
        assert p.min_ram_avail_gb == pytest.approx(12.0)
        assert p.emergency_vram_free_gb == pytest.approx(2.1)
        assert p.max_other_gpu_busy_pct == 72

        dlg2 = SystemGuardDialog(win2.engine, win2.guard, parent=win2)
        assert dlg2.chk_guard_enabled.isChecked() is False
        assert dlg2.spin_min_vram.value() == pytest.approx(5.5)
        assert dlg2.spin_min_ram.value() == pytest.approx(12.0)
        assert dlg2.spin_emerg_vram.value() == pytest.approx(2.1)
        assert dlg2.spin_max_other_gpu.value() == 72
        dlg2.close()
    finally:
        win2.close()
        _flush(qapp)


def test_window_geometry_active_tab_and_splitter_restore_across_restart(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        magic_mirror.MagicMirrorWindow,
        "_available_screen_rects",
        lambda _self: [(0, 0, 1920, 1080)],
    )
    prefs_path = tmp_path / "workspace_preferences.json"
    win1 = _make_window(qapp, prefs_path)
    try:
        win1.setGeometry(120, 80, 1340, 820)
        win1.switch_to_tab("image_gen")
        win1.image_tab.btn_insights.setChecked(True)
        _flush(qapp)
        win1.image_tab.workspace_splitter.setSizes([860, 420])
        win1.image_tab._on_splitter_moved()
        win1.switch_to_tab("video_gen")
        _flush(qapp)
    finally:
        win1.close()
        _flush(qapp)

    win2 = _make_window(qapp, prefs_path)
    try:
        assert win2.tabs.currentWidget() is win2.video_tab
        assert win2.width() == 1340
        assert win2.height() == 820
        assert win2.image_tab.btn_insights.isChecked() is True
        assert win2.image_tab._preferred_splitter_sizes is not None
        assert len(win2.image_tab._preferred_splitter_sizes) == 2
        assert all(s > 0 for s in win2.image_tab._preferred_splitter_sizes)
    finally:
        win2.close()
        _flush(qapp)

    # Simulate disconnected external monitor (off-screen coordinates)
    data = json.loads(prefs_path.read_text(encoding="utf-8"))
    data["window"]["x"] = 4800
    data["window"]["y"] = 2400
    prefs_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    win3 = _make_window(qapp, prefs_path)
    try:
        assert 0 <= win3.x() <= 1920 - win3.width()
        assert 0 <= win3.y() <= 1080 - win3.height()
    finally:
        win3.close()
        _flush(qapp)


def test_image_and_video_per_model_settings_restore_after_asset_discovery(
    qapp: QApplication, tmp_path: Path
) -> None:
    prefs_path = tmp_path / "workspace_preferences.json"
    assets = _fake_assets(tmp_path)

    win1 = _make_window(qapp, prefs_path)
    try:
        win1._on_local_assets_ready(assets)
        _flush(qapp)

        # Configure & save ImageGenTab per-model settings
        img = win1.image_tab
        img.spin_steps.setValue(30)
        img.spin_cfg.setValue(6.0)
        img.spin_grid.setValue(2)
        img.chk_teacache.setChecked(True)
        img.edit_neg.setText("custom image neg")
        img._on_save_for_model_clicked()
        assert img.btn_load_model_cfg.isEnabled() is True

        # Configure & save VideoGenTab per-model settings
        vid = win1.video_tab
        vid.spin_frames.setValue(41)
        vid.spin_fps.setValue(24)
        vid.spin_steps.setValue(32)
        vid.spin_cfg.setValue(7.5)
        vid.chk_teacache.setChecked(True)
        idx_res = next(
            (i for i in range(vid.combo_res.count()) if vid.combo_res.itemData(i) == (1024, 576)),
            -1,
        )
        assert idx_res >= 0
        vid.combo_res.setCurrentIndex(idx_res)
        vid.edit_neg.setText("custom video neg")
        vid._on_save_for_model_clicked()
        assert vid.btn_load_model_cfg.isEnabled() is True
    finally:
        win1.close()
        _flush(qapp)

    # Relaunch and simulate _AssetDiscoveryThread completing
    win2 = _make_window(qapp, prefs_path)
    try:
        win2._on_local_assets_ready(assets)
        _flush(qapp)

        img2 = win2.image_tab
        assert img2.spin_steps.value() == 30
        assert img2.spin_cfg.value() == pytest.approx(6.0)
        assert img2.spin_grid.value() == 2
        assert img2.chk_teacache.isChecked() is True
        assert img2.edit_neg.text() == "custom image neg"

        vid2 = win2.video_tab
        assert vid2.spin_frames.value() == 41
        assert vid2.spin_fps.value() == 24
        assert vid2.spin_steps.value() == 32
        assert vid2.spin_cfg.value() == pytest.approx(7.5)
        assert vid2.chk_teacache.isChecked() is True
        assert vid2.combo_res.currentData() == (1024, 576)
        assert vid2.edit_neg.text() == "custom video neg"
    finally:
        win2.close()
        _flush(qapp)


def test_comic_tab_restores_custom_script_and_model_settings(
    qapp: QApplication, tmp_path: Path
) -> None:
    prefs_path = tmp_path / "workspace_preferences.json"
    assets = _fake_assets(tmp_path)

    win1 = _make_window(qapp, prefs_path)
    try:
        # Fresh launch starts with STORY_PRESETS[1]
        assert win1.comic_tab.edit_char.text() == STORY_PRESETS[1][1]["character"]

        win1._on_local_assets_ready(assets)
        comic = win1.comic_tab
        idx_two = comic.combo_count.findData(2)
        comic.combo_count.setCurrentIndex(idx_two)
        comic.edit_char.setText("1boy, cyberpunk detective, neon trenchcoat")
        comic._panel_edits[0].setText("standing under glowing rain sign")
        comic._panel_edits[1].setText("examining holographic clue")
        comic.slider_cons.setValue(82)
        comic.spin_steps.setValue(22)
        comic.spin_cfg.setValue(6.0)
        comic.edit_neg.setText("bad hands, lowres")
        comic.chk_labels.setChecked(True)
    finally:
        win1.close()
        _flush(qapp)

    win2 = _make_window(qapp, prefs_path)
    try:
        comic2 = win2.comic_tab
        assert comic2.edit_char.text() == "1boy, cyberpunk detective, neon trenchcoat"
        assert len(comic2._panel_edits) == 2
        assert comic2._panel_edits[0].text() == "standing under glowing rain sign"
        assert comic2._panel_edits[1].text() == "examining holographic clue"
        assert comic2.slider_cons.value() == 82
        assert comic2.spin_steps.value() == 22
        assert comic2.spin_cfg.value() == pytest.approx(6.0)
        assert comic2.edit_neg.text() == "bad hands, lowres"
        assert comic2.chk_labels.isChecked() is True

        # Asset discovery finishing must NOT overwrite the user's custom script
        win2._on_local_assets_ready(assets)
        assert comic2.edit_char.text() == "1boy, cyberpunk detective, neon trenchcoat"
        assert comic2._panel_edits[0].text() == "standing under glowing rain sign"
    finally:
        win2.close()
        _flush(qapp)


def test_workspace_toggles_persist_and_keep_local_only_default(
    qapp: QApplication, tmp_path: Path
) -> None:
    prefs_path = tmp_path / "workspace_preferences.json"
    win1 = _make_window(qapp, prefs_path)
    try:
        # Local-only privacy defaults on fresh install
        assert win1.image_tab.chk_online_presets.isChecked() is False
        assert win1.video_tab.chk_online_presets.isChecked() is False
        assert win1.viewer_tab.chk_auto_resolve.isChecked() is False
        assert win1.viewer_tab.chk_billboards.isChecked() is True
        assert win1.viewer_tab.chk_autorot.isChecked() is True
        assert win1.viewer_tab.slider_card_sz.value() == 105

        win1.image_tab.chk_online_presets.setChecked(True)
        win1.video_tab.chk_online_presets.setChecked(True)
        win1.viewer_tab.chk_auto_resolve.setChecked(True)
        win1.viewer_tab.chk_billboards.setChecked(False)
        win1.viewer_tab.chk_autorot.setChecked(False)
        win1.viewer_tab.slider_card_sz.setValue(150)
    finally:
        win1.close()
        _flush(qapp)

    win2 = _make_window(qapp, prefs_path)
    try:
        assert win2.image_tab.chk_online_presets.isChecked() is True
        assert win2.video_tab.chk_online_presets.isChecked() is True
        assert win2.viewer_tab.chk_auto_resolve.isChecked() is True
        assert win2.viewer_tab.chk_billboards.isChecked() is False
        assert win2.viewer_tab.chk_autorot.isChecked() is False
        assert win2.viewer_tab.slider_card_sz.value() == 150
        assert win2.viewer_tab.canvas.show_billboards is False
        assert win2.viewer_tab.canvas.billboard_scale == pytest.approx(1.5)
    finally:
        win2.close()
        _flush(qapp)


def test_folder_memory_across_tabs_and_deleted_folder_fallback(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prefs_path = tmp_path / "workspace_preferences.json"
    ref_dir = tmp_path / "refs"
    out_img_dir = tmp_path / "exports_img"
    out_vid_dir = tmp_path / "exports_vid"
    lora_dir = tmp_path / "loras"
    for d in (ref_dir, out_img_dir, out_vid_dir, lora_dir):
        d.mkdir()

    sample_png = ref_dir / "ref.png"
    Image.new("RGB", (16, 16), (40, 80, 120)).save(sample_png)

    captured_starts: list[str] = []
    next_return: list[str] = []

    def fake_open(_parent: Any, _title: str, start: str, _flt: str) -> tuple[str, str]:
        captured_starts.append(start)
        return (next_return.pop(0) if next_return else "", "")

    def fake_save(_parent: Any, _title: str, start: str, _flt: str) -> tuple[str, str]:
        captured_starts.append(start)
        return (next_return.pop(0) if next_return else "", "")

    monkeypatch.setattr(QFileDialog, "getOpenFileName", staticmethod(fake_open))
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(fake_save))

    win = _make_window(qapp, prefs_path)
    try:
        # 1) input_image picked in ImageGenTab -> remembered by VideoGenTab & ComicTab
        next_return.append(str(sample_png))
        win.image_tab._on_pick_input_image()
        assert win._prefs.folders["input_image"] == str(ref_dir)

        next_return.append("")
        win.video_tab._on_pick_start_frame()
        assert captured_starts[-1] == str(ref_dir)

        next_return.append("")
        win.comic_tab._on_pick_ref()
        assert captured_starts[-1] == str(ref_dir)

        # 2) export_image saved in ComicTab -> remembered by ImageGenTab
        win.comic_tab._final_pils = [Image.new("RGB", (16, 16), (10, 20, 30))]
        next_return.append(str(out_img_dir / "panel_1.png"))
        win.comic_tab._save_panel(0)
        assert win._prefs.folders["export_image"] == str(out_img_dir)

        win.image_tab._history = [{"pil_images": [Image.new("RGB", (16, 16), (10, 20, 30))]}]
        win.image_tab._step_idx = 0
        next_return.append("")
        win.image_tab.save_png()
        assert captured_starts[-1] == str(out_img_dir / "magic_mirror.png")

        # 3) export_video in VideoGenTab
        win.video_tab._active_run_id = "run123"
        next_return.append(str(out_vid_dir / "clip.mp4"))
        win.video_tab._export_video("mp4")
        assert win._prefs.folders["export_video"] == str(out_vid_dir)

        next_return.append("")
        win.video_tab._export_video("gif")
        assert captured_starts[-1] == str(out_vid_dir / "magic_mirror.gif")

        # 4) lora in SculptTab
        next_return.append(str(lora_dir / "neg.safetensors"))
        win.sculpt_tab._on_save_clicked()
        assert win._prefs.folders["lora"] == str(lora_dir)

        # 5) Deleted folder falls back safely to Path.home()
        for f in out_vid_dir.iterdir():
            f.unlink()
        out_vid_dir.rmdir()
        assert win._prefs.get_folder("export_video") == Path.home()
    finally:
        win.close()
        _flush(qapp)


def test_unwritable_save_shows_recovery_banner_and_suppresses_toast(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prefs_path = tmp_path / "workspace_preferences.json"
    assets = _fake_assets(tmp_path)

    win = _make_window(qapp, prefs_path)
    try:
        win._on_local_assets_ready(assets)
        assert win.flush_preferences().ok is True
        prior_bytes = prefs_path.read_text(encoding="utf-8")

        toasts: list[str] = []
        win.image_tab.toast_requested.connect(toasts.append)
        win.video_tab.toast_requested.connect(toasts.append)

        def fail_replace(_src: Any, _dst: Any) -> None:
            raise PermissionError("Permission denied: unwritable config directory")

        monkeypatch.setattr("workspace_prefs.os.replace", fail_replace)

        win.image_tab._on_save_for_model_clicked()
        _flush(qapp)

        assert toasts == []
        assert win.recovery_banner.isVisible() is True
        assert win.recovery_banner.current_info is not None
        assert win.recovery_banner.current_info.operation == "save_preferences"
        assert prefs_path.read_text(encoding="utf-8") == prior_bytes

        # Same check for VideoGenTab
        win.recovery_banner.dismiss()
        win.video_tab._on_save_for_model_clicked()
        _flush(qapp)

        assert toasts == []
        assert win.recovery_banner.isVisible() is True
        assert win.recovery_banner.current_info is not None
        assert win.recovery_banner.current_info.operation == "save_preferences"
        assert prefs_path.read_text(encoding="utf-8") == prior_bytes
    finally:
        win.close()
        _flush(qapp)
