"""Headless Qt regression tests for scroll containers, toast wrapping, and unified QMenu styling."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PIL import Image
from PySide6.QtCore import QEventLoop, QPoint, Qt
from PySide6.QtGui import QContextMenuEvent
from PySide6.QtWidgets import QApplication, QMenu, QScrollArea

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import magic_mirror
from tabs.common import MAGIC_MIRROR_STYLE, PictureTile, get_shared_ui_task_runner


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


def _drain_ui_tasks(qapp: QApplication, timeout_s: float = 5.0) -> None:
    runner = get_shared_ui_task_runner()
    deadline = time.monotonic() + timeout_s
    while runner.active_count() > 0:
        if time.monotonic() >= deadline:
            raise AssertionError("Timed out waiting for async UI task")
        qapp.processEvents(QEventLoop.ProcessEventsFlag.WaitForMoreEvents, 10)
    _flush_events(qapp)


@pytest.fixture(scope="module")
def window(qapp: QApplication):
    win = magic_mirror.MagicMirrorWindow()
    win.resize(1160, 720)
    win.show()
    _flush_events(qapp)
    yield win
    win.close()
    _flush_events(qapp)


def test_comic_sidebar_scrolls_with_six_panels_and_pins_bottom_controls(
    window: magic_mirror.MagicMirrorWindow, qapp: QApplication
) -> None:
    window.resize(1160, 720)
    window.switch_to_tab("comic_sheet")
    _flush_events(qapp)

    comic = window.comic_tab
    assert isinstance(comic.panel_prompt_scroll, QScrollArea)
    assert comic.panel_prompt_scroll.widgetResizable() is True
    assert comic.panel_prompt_scroll.widget() is comic.panel_prompt_box
    assert comic.panel_prompt_scroll.horizontalScrollBarPolicy() == Qt.ScrollBarPolicy.ScrollBarAlwaysOff
    assert comic.panel_prompt_scroll.verticalScrollBarPolicy() == Qt.ScrollBarPolicy.ScrollBarAsNeeded

    # Switch to 6 panels
    idx_six = comic.combo_count.findData(6)
    assert idx_six >= 0
    comic.combo_count.setCurrentIndex(idx_six)
    _flush_events(qapp)

    assert len(comic._panel_edits) == 6
    assert comic.panel_prompt_box.height() > comic.panel_prompt_scroll.viewport().height()
    assert comic.panel_prompt_scroll.verticalScrollBar().maximum() > 0

    # Pinned controls remain outside the scroll area and within window bounds
    for pinned in (
        comic.edit_neg,
        comic.chk_labels,
        comic.btn_save_page,
        comic.btn_to_vid,
        comic.lbl_status,
    ):
        assert not comic.panel_prompt_scroll.isAncestorOf(pinned)
        assert pinned.isVisible()
        bottom_in_win = pinned.mapTo(window, QPoint(0, pinned.height())).y()
        assert bottom_in_win <= window.height()


def test_image_grid_scrolls_at_8x8_and_preserves_small_grids(
    window: magic_mirror.MagicMirrorWindow, qapp: QApplication
) -> None:
    window.resize(1160, 720)
    window.switch_to_tab("image_gen")
    _flush_events(qapp)

    img_tab = window.image_tab
    assert isinstance(img_tab.tile_scroll, QScrollArea)
    assert img_tab.tile_scroll.widgetResizable() is True
    assert img_tab.tile_scroll.widget() is img_tab.tile_area
    assert img_tab.tile_scroll.horizontalScrollBarPolicy() == Qt.ScrollBarPolicy.ScrollBarAsNeeded
    assert img_tab.tile_scroll.verticalScrollBarPolicy() == Qt.ScrollBarPolicy.ScrollBarAsNeeded

    # 1x1 grid fills the scroll viewport without shrinking
    img_tab._rebuild_tiles(1)
    _flush_events(qapp)
    assert len(img_tab.tiles) == 1
    vp = img_tab.tile_scroll.viewport()
    assert img_tab.tiles[0].width() >= vp.width() - 4
    assert img_tab.tiles[0].height() >= vp.height() - 4

    # 2x2 grid expands cleanly across the viewport
    img_tab._rebuild_tiles(2)
    _flush_events(qapp)
    assert len(img_tab.tiles) == 4
    assert img_tab.tiles[0].width() > 200
    assert img_tab.tiles[0].height() >= 140

    # A/B compare mode still builds 2 tiles cleanly
    img_tab._rebuild_tiles(1, ab_mode=True)
    _flush_events(qapp)
    assert len(img_tab.tiles) == 2

    # 8x8 grid scrolls inside tile_scroll without expanding the 1160x720 window
    img_tab._rebuild_tiles(8)
    _flush_events(qapp)
    assert len(img_tab.tiles) == 64
    assert window.width() == 1160
    assert window.height() == 720
    assert img_tab.tile_area.width() > img_tab.tile_scroll.viewport().width()
    assert img_tab.tile_area.height() > img_tab.tile_scroll.viewport().height()
    assert img_tab.tile_scroll.horizontalScrollBar().maximum() > 0
    assert img_tab.tile_scroll.verticalScrollBar().maximum() > 0


def test_word_strip_enables_horizontal_scrolling(
    window: magic_mirror.MagicMirrorWindow, qapp: QApplication
) -> None:
    window.resize(1160, 720)
    window.switch_to_tab("image_gen")
    _flush_events(qapp)

    img_tab = window.image_tab
    assert img_tab.word_scroll.horizontalScrollBarPolicy() == Qt.ScrollBarPolicy.ScrollBarAsNeeded
    assert img_tab.word_scroll.verticalScrollBarPolicy() == Qt.ScrollBarPolicy.ScrollBarAlwaysOff
    assert img_tab.word_scroll.height() >= 36

    img_tab._token_maps = [{"token": f"descriptor_{i:02d}"} for i in range(28)]
    img_tab._rebuild_word_strip()
    _flush_events(qapp)

    assert img_tab._word_strip.width() > img_tab.word_scroll.viewport().width()
    assert img_tab.word_scroll.horizontalScrollBar().maximum() > 0


def test_toast_wraps_clamps_and_recenters_on_resize(
    window: magic_mirror.MagicMirrorWindow, qapp: QApplication
) -> None:
    window.resize(1160, 720)
    _flush_events(qapp)

    toast = window._toast
    assert toast.wordWrap() is True

    # Short toast fits cleanly and centers
    window._show_toast("Saved PNG", duration_ms=5000)
    _flush_events(qapp)
    assert toast.isVisible()
    short_h = toast.height()
    assert toast.width() <= max(240, window.width() - 80)
    expected_x = (window.width() - toast.width()) // 2
    assert abs(toast.x() - expected_x) <= 2

    # Long Safety Guard abort toast clamps width, wraps vertically, and centers
    long_msg = (
        "🛡 Safety Guard aborted run to prevent PC freeze: "
        "VRAM usage exceeded the configured safety ceiling while running high-resolution "
        "multi-panel diffusion sampling with active cross-attention tracking enabled."
    )
    window._show_toast(long_msg, duration_ms=5000)
    _flush_events(qapp)

    assert toast.maximumWidth() == max(240, window.width() - 80)
    assert toast.width() <= window.width() - 80
    assert toast.height() > short_h
    assert abs(toast.x() - (window.width() - toast.width()) // 2) <= 2

    # Resizing wider updates max width and recenters visible toast
    window.resize(1440, 820)
    _flush_events(qapp)
    assert toast.isVisible()
    assert toast.maximumWidth() == 1440 - 80
    assert toast.width() <= 1440 - 80
    assert abs(toast.x() - (window.width() - toast.width()) // 2) <= 2

    # Resizing back to minimum 1160x720 clamps and recenters again
    window.resize(1160, 720)
    _flush_events(qapp)
    assert toast.maximumWidth() == 1160 - 80
    assert toast.width() <= 1160 - 80
    assert abs(toast.x() - (window.width() - toast.width()) // 2) <= 2


def test_global_qmenu_styles_apply_across_all_menus(
    window: magic_mirror.MagicMirrorWindow, qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    import tabs.comic_tab as comic_tab_mod
    import tabs.common as common_mod
    import tabs.image_tab as image_tab_mod
    import tabs.video_tab as video_tab_mod

    # Global stylesheet defines unified dark-theme QMenu rules
    for selector in ("QMenu {", "QMenu::item {", "QMenu::item:selected {", "QMenu::separator {"):
        assert selector in MAGIC_MIRROR_STYLE
    for token in ("#101420", "#2b3654", "#1d2742", "#46e0cd", "#222b44"):
        assert token in MAGIC_MIRROR_STYLE

    # 1) Help menu in MagicMirrorWindow
    help_menu = window.btn_help.menu()
    assert isinstance(help_menu, QMenu)
    assert help_menu.styleSheet() == ""
    assert len(help_menu.actions()) >= 5

    captured: list[tuple[str, QMenu]] = []

    class _CapturingMenu(QMenu):
        def exec(self, *_args: Any, **_kwargs: Any) -> None:  # type: ignore[override]
            captured.append((self.parent().__class__.__name__, self))
            return None

    for mod in (common_mod, image_tab_mod, video_tab_mod, comic_tab_mod):
        monkeypatch.setattr(mod, "QMenu", _CapturingMenu)

    # 2) PictureTile context menu (tabs/common.py)
    tile = PictureTile(0)
    tile.set_content(Image.new("RGB", (64, 64), (30, 40, 60)))
    ev = QContextMenuEvent(QContextMenuEvent.Reason.Mouse, QPoint(10, 10), QPoint(10, 10))
    tile.contextMenuEvent(ev)

    # 3) ImageGenTab workflow presets menu (tabs/image_tab.py)
    window.image_tab._show_presets_menu()

    # 4) VideoGenTab motion presets menu (tabs/video_tab.py)
    window.video_tab._show_motion_presets_menu()

    # 5) ComicTab story presets menu (tabs/comic_tab.py)
    window.comic_tab._show_story_presets_menu()

    assert [owner for owner, _ in captured] == [
        "PictureTile",
        "ImageGenTab",
        "VideoGenTab",
        "ComicTab",
    ]
    for _owner, menu in captured:
        assert menu.styleSheet() == ""
        assert len(menu.actions()) > 0


def test_video_tab_tile_actions_double_click_and_handoffs(
    window: magic_mirror.MagicMirrorWindow,
    qapp: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tabs.video_tab as video_tab_mod
    from error_recovery import map_exception_to_recovery
    from tabs.common import (
        TILE_ACTION_COMPARE,
        TILE_ACTION_COPY,
        TILE_ACTION_INPUT,
        TILE_ACTION_SAVE,
        TILE_ACTION_SEND_VIDEO,
        TILE_ACTIONS,
    )

    window.switch_to_tab("video_gen")
    _flush_events(qapp)

    vid_tab = window.video_tab
    img_tab = window.image_tab
    vid_tab.stop_timers()
    vid_tab._history = []
    vid_tab._step_idx = -1

    # 1) Empty state: double-click and all 5 tile actions cleanly no-op
    compare_calls: list[str] = []
    monkeypatch.setattr(img_tab, "trigger_compare", lambda: compare_calls.append(img_tab.edit_prompt.text()))
    img_tab._input_pil = None
    vid_tab._input_pil = None

    vid_tab.tile.double_clicked.emit(0)
    for act in TILE_ACTIONS:
        vid_tab.tile.context_action.emit(0, act)
    _flush_events(qapp)
    assert compare_calls == []
    assert img_tab._input_pil is None
    assert vid_tab._input_pil is None

    # 2) Populate a 3-frame video clip and scrub to Frame 2 (index 1)
    frames = [
        Image.new("RGB", (64, 48), (200, 10, 10)),
        Image.new("RGB", (64, 48), (10, 200, 20)),
        Image.new("RGB", (64, 48), (10, 20, 200)),
    ]
    vid_tab.handle_stream_event({"type": "run_start", "run_id": "vid_actions", "seeds": [42]})
    vid_tab.handle_stream_event(
        {"type": "step", "step": 1, "total_steps": 1, "stage": "final", "pil_videos": [frames]}
    )
    vid_tab.slider_vid.setValue(1)
    _flush_events(qapp)
    assert vid_tab.get_current_frame_pil() is frames[1]

    # Double-click saves active frame as PNG
    dbl_png = tmp_path / "dbl_frame.png"
    monkeypatch.setattr(
        video_tab_mod.QFileDialog,
        "getSaveFileName",
        lambda *_a, **_k: (str(dbl_png), "PNG Image (*.png)"),
    )
    vid_tab.tile.double_clicked.emit(0)
    _drain_ui_tasks(qapp)
    assert dbl_png.is_file()
    with Image.open(dbl_png) as saved:
        assert saved.getpixel((0, 0)) == (10, 200, 20)

    # TILE_ACTION_SAVE saves PNG and emits recovery_requested on save error
    act_png = tmp_path / "act_frame.png"
    monkeypatch.setattr(
        video_tab_mod.QFileDialog,
        "getSaveFileName",
        lambda *_a, **_k: (str(act_png), "PNG Image (*.png)"),
    )
    vid_tab.tile.context_action.emit(0, TILE_ACTION_SAVE)
    _drain_ui_tasks(qapp)
    assert act_png.is_file()

    recoveries: list[Any] = []
    vid_tab.recovery_requested.connect(lambda info, cb: recoveries.append((info, cb)))
    fake_err = map_exception_to_recovery(OSError("Disk full"))
    monkeypatch.setattr(video_tab_mod, "safe_save_image", lambda *_a, **_k: fake_err)
    vid_tab.tile.context_action.emit(0, TILE_ACTION_SAVE)
    _drain_ui_tasks(qapp)
    assert len(recoveries) == 1
    assert recoveries[0][0] is fake_err

    # TILE_ACTION_COPY copies active frame to clipboard
    QApplication.clipboard().clear()
    vid_tab.tile.context_action.emit(0, TILE_ACTION_COPY)
    assert not QApplication.clipboard().pixmap().isNull()

    # TILE_ACTION_SEND_VIDEO loads active frame as Video Start Frame (I2V)
    vid_tab.tile.context_action.emit(0, TILE_ACTION_SEND_VIDEO)
    assert vid_tab._input_pil is not None
    assert vid_tab._input_pil.getpixel((0, 0)) == (10, 200, 20)
    assert "Video Frame 2" in vid_tab.lbl_i2v_info.text()

    # TILE_ACTION_INPUT hands frame to ImageGenTab as img2img input and switches tab
    vid_tab.tile.context_action.emit(0, TILE_ACTION_INPUT)
    _flush_events(qapp)
    assert window.tabs.currentWidget() is img_tab
    assert img_tab._input_pil is not None
    assert img_tab._input_pil.getpixel((0, 0)) == (10, 200, 20)
    assert img_tab.lbl_input_img.text() == "Video Frame 2"

    # TILE_ACTION_COMPARE hands video prompt to ImageGenTab compare flow
    window.switch_to_tab("video_gen")
    vid_tab.edit_prompt.setText("ocean waves at dusk")
    vid_tab.tile.context_action.emit(0, TILE_ACTION_COMPARE)
    _flush_events(qapp)
    assert window.tabs.currentWidget() is img_tab
    assert img_tab.edit_prompt.text() == "ocean waves at dusk"
    assert compare_calls == ["ocean waves at dusk"]

    vid_tab.stop_timers()


def test_video_tab_scrubber_pauses_and_fps_updates_live_timer(
    window: magic_mirror.MagicMirrorWindow, qapp: QApplication
) -> None:
    window.switch_to_tab("video_gen")
    _flush_events(qapp)

    vid_tab = window.video_tab
    frames = [Image.new("RGB", (64, 48), (i * 40, 80, 120)) for i in range(5)]
    vid_tab.spin_fps.setValue(24)
    vid_tab.handle_stream_event({"type": "run_start", "run_id": "vid_fps", "seeds": [7]})
    vid_tab.handle_stream_event(
        {"type": "step", "step": 1, "total_steps": 1, "stage": "final", "pil_videos": [frames]}
    )
    _flush_events(qapp)

    assert vid_tab._vid_playing is True
    assert vid_tab._vid_timer.isActive() is True

    # Editing spin_fps updates active timer interval immediately
    vid_tab.spin_fps.setValue(10)
    assert vid_tab._vid_timer.interval() == 100
    vid_tab.spin_fps.setValue(25)
    assert vid_tab._vid_timer.interval() == 40

    # Scrubbing slider_vid stops playback so _on_vid_tick cannot overwrite it
    vid_tab.slider_vid.setValue(3)
    _flush_events(qapp)
    assert vid_tab._vid_playing is False
    assert vid_tab._vid_timer.isActive() is False
    assert vid_tab._vid_frame_idx == 3
    assert vid_tab.btn_vid_play.text() == "▶ Play Clip"

    # Changing spin_fps while paused must not restart playback
    vid_tab.spin_fps.setValue(12)
    assert vid_tab._vid_playing is False
    assert vid_tab._vid_timer.isActive() is False

    vid_tab.stop_timers()

