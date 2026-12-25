"""Headless Qt tests for VideoGenTab Wan 2.2 controls, scheduler, frame snapping, export gating, and live FPS."""
from __future__ import annotations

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
import tabs.video_tab as vt
from tabs.common import MAGIC_MIRROR_STYLE


@pytest.fixture(scope="session")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    app.setStyleSheet(MAGIC_MIRROR_STYLE)
    return app


def _flush_events(qapp: QApplication, rounds: int = 3) -> None:
    for _ in range(rounds):
        qapp.sendPostedEvents()
        qapp.processEvents()


class _FakeVideoEngine:
    def __init__(self) -> None:
        self.saved_videos: dict[str, list[list[Image.Image]]] = {}

    def get_saved_video(self, run_id: str, tile_index: int) -> list[Image.Image] | None:
        vids = self.saved_videos.get(run_id)
        if not vids or tile_index < 0 or tile_index >= len(vids):
            return None
        return vids[tile_index]


def _make_local_assets(*, include_default_scheduler: bool = True) -> dict[str, Any]:
    wan_meta: dict[str, Any] = {
        "id": "/models/wan2.2_ti2v_5B_fp16.safetensors",
        "name": "[Native Wan 2.2] wan2.2_ti2v_5B_fp16",
        "family": "wan22_video",
        "modality": "video",
        "input_kind": "video",
        "default_frames": 25,
        "default_fps": 24,
        "default_steps": 24,
        "default_cfg": 5.0,
        "default_width": 832,
        "default_height": 480,
        "default_teacache": False,
    }
    cosmos_meta: dict[str, Any] = {
        "id": "/models/cosmos_predict2_2B_video2world.safetensors",
        "name": "[Native Video] cosmos_predict2_2B_video2world",
        "family": "cosmos_video",
        "modality": "video",
        "input_kind": "video",
        "default_frames": 17,
        "default_fps": 16,
        "default_steps": 24,
        "default_cfg": 6.5,
        "default_width": 640,
        "default_height": 384,
        "default_teacache": False,
    }
    if include_default_scheduler:
        wan_meta["default_scheduler"] = "euler"
        cosmos_meta["default_scheduler"] = "res_multistep"
    return {
        "models": [wan_meta, cosmos_meta],
        "text_encoders": [],
        "vaes": [],
    }


def _select_model(tab: vt.VideoGenTab, model_id: str) -> None:
    idx = tab.combo_model.findData(model_id)
    assert idx >= 0
    tab.combo_model.setCurrentIndex(idx)


def _sample_frames(count: int = 3) -> list[Image.Image]:
    return [Image.new("RGB", (32, 32), (i * 40 % 255, 80, 120)) for i in range(count)]


def test_wan22_liteca_controls_and_generation_payload_gating(qapp: QApplication) -> None:
    eng = _FakeVideoEngine()
    assets = _make_local_assets()
    tab = vt.VideoGenTab(eng, assets, {}, lambda: None)

    wan_id = assets["models"][0]["id"]
    cosmos_id = assets["models"][1]["id"]

    # Initially Wan 2.2 is selected first
    assert tab.selected_model_id() == wan_id
    assert not tab.chk_teacache.isEnabled()
    assert not tab.chk_teacache.isChecked()
    assert not tab.combo_liteca_mode.isEnabled()
    assert "Wan 2.2" in tab.chk_teacache.toolTip()
    assert "LiteCa" in tab.chk_teacache.toolTip()
    assert "Wan 2.2" in tab.combo_liteca_mode.toolTip()

    # Motion preset with teacache=True must not check LiteCa on Wan 2.2
    tab._apply_motion_preset("Fast Motion", {"prompt": "ocean waves", "teacache": True, "frames": 20})
    assert not tab.chk_teacache.isChecked()
    assert tab.spin_frames.value() == 17  # snapped to 4n + 1

    # Generate payload on Wan 2.2 must always force teacache=False, liteca_mode="off"
    emitted: list[dict[str, Any]] = []
    tab.generate_requested.connect(emitted.append)
    tab.edit_prompt.setText("a lantern floating over water")
    tab._on_generate_clicked()
    assert len(emitted) == 1
    assert emitted[-1]["teacache"] is False
    assert emitted[-1]["liteca_mode"] == "off"

    # Switch to Cosmos: LiteCa controls become enabled and payload forwards them
    _select_model(tab, cosmos_id)
    assert tab.chk_teacache.isEnabled()
    assert tab.combo_liteca_mode.isEnabled()
    assert "Wan 2.2" not in tab.chk_teacache.toolTip()

    tab._apply_motion_preset("Cosmos Fast", {"teacache": True})
    assert tab.chk_teacache.isChecked()
    idx_fast = tab.combo_liteca_mode.findData("fast")
    assert idx_fast >= 0
    tab.combo_liteca_mode.setCurrentIndex(idx_fast)

    tab._on_generate_clicked()
    assert len(emitted) == 2
    assert emitted[-1]["teacache"] is True
    assert emitted[-1]["liteca_mode"] == "fast"

    # Switching back to Wan 2.2 unchecks & disables LiteCa again
    _select_model(tab, wan_id)
    assert not tab.chk_teacache.isEnabled()
    assert not tab.chk_teacache.isChecked()
    assert not tab.combo_liteca_mode.isEnabled()


def test_default_scheduler_selection_and_fallbacks(qapp: QApplication) -> None:
    for include_default_scheduler in (True, False):
        eng = _FakeVideoEngine()
        assets = _make_local_assets(include_default_scheduler=include_default_scheduler)
        tab = vt.VideoGenTab(eng, assets, {}, lambda: None)

        emitted: list[dict[str, Any]] = []
        tab.generate_requested.connect(emitted.append)
        tab.edit_prompt.setText("camera pans across mountains")

        # Wan 2.2 uses euler (from preset or fallback)
        _select_model(tab, assets["models"][0]["id"])
        tab._on_generate_clicked()
        assert emitted[-1]["scheduler"] == "euler"

        # Cosmos uses res_multistep (from preset or fallback)
        _select_model(tab, assets["models"][1]["id"])
        tab._on_generate_clicked()
        assert emitted[-1]["scheduler"] == "res_multistep"


def test_wan22_frame_snapping_on_edit_and_generate(qapp: QApplication) -> None:
    eng = _FakeVideoEngine()
    assets = _make_local_assets()
    tab = vt.VideoGenTab(eng, assets, {}, lambda: None)

    assert "4n + 1" in tab.spin_frames.toolTip()

    toasts: list[str] = []
    emitted: list[dict[str, Any]] = []
    tab.toast_requested.connect(toasts.append)
    tab.generate_requested.connect(emitted.append)

    # Wan 2.2: editingFinished snaps 20 -> 17 and emits toast
    _select_model(tab, assets["models"][0]["id"])
    tab.spin_frames.setValue(20)
    tab.spin_frames.editingFinished.emit()
    assert tab.spin_frames.value() == 17
    assert any("17" in t and "4n + 1" in t for t in toasts)

    # Wan 2.2: generating with unaligned value 22 snaps to 21 before emit
    toasts.clear()
    tab.spin_frames.setValue(22)
    tab.edit_prompt.setText("bioluminescent reef")
    tab._on_generate_clicked()
    assert tab.spin_frames.value() == 21
    assert emitted[-1]["num_frames"] == 21
    assert any("21" in t for t in toasts)

    # Cosmos: does not snap unaligned frame counts
    toasts.clear()
    _select_model(tab, assets["models"][1]["id"])
    tab.spin_frames.setValue(20)
    tab.spin_frames.editingFinished.emit()
    assert tab.spin_frames.value() == 20
    assert toasts == []
    tab._on_generate_clicked()
    assert emitted[-1]["num_frames"] == 20


def test_export_gating_cancelled_error_evicted_and_complete(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    eng = _FakeVideoEngine()
    tab = vt.VideoGenTab(eng, _make_local_assets(), {}, lambda: None)

    toasts: list[str] = []
    exports: list[tuple[str, int, str, int]] = []
    tab.toast_requested.connect(toasts.append)
    tab.export_video_requested.connect(lambda r, i, p, f: exports.append((r, i, p, f)))

    dialog_calls: list[str] = []

    def _fake_save_dialog(*args: Any, **kwargs: Any) -> tuple[str, str]:
        dialog_calls.append("called")
        return ("/tmp/out.mp4", "MP4 (*.mp4)")

    monkeypatch.setattr(QFileDialog, "getSaveFileName", _fake_save_dialog)

    # Initially disabled
    assert not tab.btn_mp4.isEnabled()
    assert not tab.btn_gif.isEnabled()

    # Cancelled run keeps export disabled and blocks dialog
    tab.on_busy_changed(True)
    tab.handle_stream_event({"type": "run_start", "run_id": "run_cancel", "seeds": [42]})
    tab.handle_stream_event({"type": "step", "run_id": "run_cancel", "step": 1, "total_steps": 4, "pil_videos": [_sample_frames()]})
    tab.handle_stream_event({"type": "cancelled", "run_id": "run_cancel"})
    tab.on_busy_changed(False)
    assert not tab.btn_mp4.isEnabled()
    assert not tab.btn_gif.isEnabled()
    tab._export_video("mp4")
    assert dialog_calls == []
    assert exports == []
    assert toasts

    # Completed run with cached video enables export and triggers dialog + signal
    toasts.clear()
    frames = _sample_frames(4)
    eng.saved_videos["run_ok"] = [frames]
    tab.on_busy_changed(True)
    tab.handle_stream_event({"type": "run_start", "run_id": "run_ok", "seeds": [7]})
    tab.handle_stream_event({"type": "step", "run_id": "run_ok", "step": 4, "total_steps": 4, "stage": "final", "pil_videos": [frames]})
    tab.handle_stream_event({"type": "run_complete", "run_id": "run_ok"})
    assert not tab.btn_mp4.isEnabled()  # still busy
    tab.on_busy_changed(False)
    assert tab.btn_mp4.isEnabled()
    assert tab.btn_gif.isEnabled()

    tab._export_video("mp4")
    assert len(dialog_calls) == 1
    assert exports == [("run_ok", 0, "/tmp/out.mp4", int(tab.spin_fps.value()))]

    # Cache eviction prevents save dialog and disables buttons with toast
    dialog_calls.clear()
    exports.clear()
    toasts.clear()
    del eng.saved_videos["run_ok"]
    tab._export_video("mp4")
    assert dialog_calls == []
    assert exports == []
    assert not tab.btn_mp4.isEnabled()
    assert not tab.btn_gif.isEnabled()
    assert any("cache" in t.lower() for t in toasts)


def test_window_error_forwarding_and_ctrl_s_gating(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    win = magic_mirror.MagicMirrorWindow()
    try:
        win.switch_to_tab("video_gen")
        _flush_events(qapp)

        dialog_calls: list[str] = []
        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (dialog_calls.append("x") or "", ""))
        monkeypatch.setattr(win, "_on_error", lambda *a, **k: None)

        # Complete a run first so export is enabled
        frames = _sample_frames(3)
        win.engine._last_run_videos["run_prev"] = [frames]
        win.video_tab.handle_stream_event({"type": "run_start", "run_id": "run_prev", "seeds": [1]})
        win.video_tab.handle_stream_event({"type": "step", "run_id": "run_prev", "step": 2, "total_steps": 2, "stage": "final", "pil_videos": [frames]})
        win.video_tab.handle_stream_event({"type": "run_complete", "run_id": "run_prev"})
        win.video_tab.on_busy_changed(False)
        assert win.video_tab.btn_mp4.isEnabled()

        # Start a new run that fails with stream error forwarded through MagicMirrorWindow._on_stream_ev
        win.video_tab.on_busy_changed(True)
        win._on_stream_ev("video_gen", {"type": "run_start", "run_id": "run_err", "seeds": [2]})
        win._on_stream_ev("video_gen", {"type": "error", "run_id": "run_err", "message": "boom"})
        win.video_tab.on_busy_changed(False)

        assert not win.video_tab.btn_mp4.isEnabled()
        assert not win.video_tab.btn_gif.isEnabled()

        # Ctrl+S shortcut must not open save dialog after failed run
        win._shortcut_save()
        assert dialog_calls == []
    finally:
        win.close()
        _flush_events(qapp)


def test_live_fps_updates_playback_timer_only_when_actively_playing(qapp: QApplication) -> None:
    eng = _FakeVideoEngine()
    tab = vt.VideoGenTab(eng, _make_local_assets(), {}, lambda: None)

    # Load a multi-frame clip and start playback
    frames = _sample_frames(4)
    tab.spin_fps.setValue(10)
    tab.handle_stream_event({"type": "run_start", "run_id": "run_fps", "seeds": [1]})
    tab.handle_stream_event({"type": "step", "run_id": "run_fps", "step": 1, "total_steps": 1, "pil_videos": [frames]})

    assert tab._vid_playing is True
    assert tab._vid_timer.isActive() is True
    assert tab._vid_timer.interval() == 100  # 1000 // 10

    # Changing FPS while playing updates timer interval immediately
    tab.spin_fps.setValue(25)
    assert tab._vid_timer.isActive() is True
    assert tab._vid_timer.interval() == 40  # 1000 // 25

    # Changing FPS while tab is deactivated must NOT restart timer
    tab.on_deactivated()
    assert tab._vid_playing is True
    assert tab._vid_timer.isActive() is False
    tab.spin_fps.setValue(20)
    assert tab._vid_timer.isActive() is False

    # Re-activating tab resumes playback at the updated FPS (20 -> 50ms)
    tab.on_activated()
    assert tab._vid_timer.isActive() is True
    assert tab._vid_timer.interval() == 50

    # Pausing playback and changing FPS must NOT start timer
    tab._stop_vid()
    assert tab._vid_playing is False
    assert tab._vid_timer.isActive() is False
    tab.spin_fps.setValue(30)
    assert tab._vid_timer.isActive() is False
