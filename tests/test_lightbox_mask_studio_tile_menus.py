"""Headless Qt regression tests for dedicated lightbox viewer, modal mask studio, and tab-scoped tile menus."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PIL import Image
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QContextMenuEvent, QKeyEvent, QMouseEvent
from PySide6.QtWidgets import QApplication, QDialog, QFileDialog, QMenu

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import magic_mirror
import tabs.comic_tab as comic_tab_mod
import tabs.common as common_mod
import tabs.image_tab as image_tab_mod
import tabs.video_tab as video_tab_mod
from tabs.common import (
    MAGIC_MIRROR_STYLE,
    TILE_ACTION_COPY,
    TILE_ACTION_INPUT,
    TILE_ACTION_INSPECT,
    TILE_ACTION_SAVE,
    TILE_ACTION_SAVE_MP4,
    TILE_ACTION_SEND_VIDEO,
    ImageLightboxDialog,
    PictureTile,
)
from tabs.widgets import MaskCanvasWidget, MaskEditorDialog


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


@pytest.fixture(scope="module")
def window(qapp: QApplication):
    win = magic_mirror.MagicMirrorWindow()
    win.resize(1280, 800)
    win.show()
    _flush_events(qapp)
    yield win
    win.close()
    _flush_events(qapp)


def _solid(rgb: tuple[int, int, int], size: tuple[int, int] = (128, 128)) -> Image.Image:
    return Image.new("RGB", size, rgb)


# ---------------------------------------------------------------------------
# 1. A/B compare buffering, selection, context actions, and bottom-bar export
# ---------------------------------------------------------------------------


def test_ab_compare_buffers_images_and_exports_exact_side(
    window: magic_mirror.MagicMirrorWindow,
    qapp: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    img_tab = window.image_tab

    # Populate stale _history first to verify A/B mode never falls back to it
    stale = _solid((10, 10, 10))
    img_tab._history = [{"type": "step", "step": 1, "total_steps": 1, "pil_images": [stale]}]
    img_tab._step_idx = 0

    img_tab._rebuild_tiles(1, ab_mode=True)
    _flush_events(qapp)

    assert len(img_tab.tiles) == 2
    assert img_tab._selected_tile == 0
    assert img_tab.tiles[0].property("selected") is True
    assert img_tab.tiles[1].property("selected") is False
    # Before A/B images arrive, get_current_pil must NOT return stale _history
    assert img_tab.get_current_pil() is None

    orig = _solid((200, 40, 40))
    sculpted = _solid((40, 210, 160))
    img_tab.handle_ab_event("base", {"type": "step", "step": 8, "total_steps": 8, "pil_images": [orig]})
    img_tab.handle_ab_event("sculpt", {"type": "step", "step": 8, "total_steps": 8, "pil_images": [sculpted]})

    # Tile 0 selected by default -> Original
    cur0 = img_tab.get_current_pil()
    assert cur0 is not None and cur0.getpixel((0, 0)) == (200, 40, 40)

    # Right-click Sculpted -> Save PNG exports Sculpted
    out_png = tmp_path / "sculpted.png"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_a, **_k: (str(out_png), "PNG"))
    img_tab.tiles[1].context_action.emit(1, TILE_ACTION_SAVE)
    assert out_png.is_file()
    assert Image.open(out_png).getpixel((0, 0)) == (40, 210, 160)

    # Right-click Original -> Use as Input Image loads Original into mask_canvas
    img_tab.tiles[0].context_action.emit(0, TILE_ACTION_INPUT)
    assert img_tab.mask_canvas.base_pil is not None
    assert img_tab.mask_canvas.base_pil.getpixel((0, 0)) == (200, 40, 40)

    # Right-click Sculpted -> Copy Image + Send to Video
    sent: list[tuple[Image.Image, str]] = []
    img_tab.send_frame_to_video_requested.connect(lambda im, lbl: sent.append((im, lbl)))
    img_tab.tiles[1].context_action.emit(1, TILE_ACTION_COPY)
    assert not QApplication.clipboard().pixmap().isNull()

    img_tab.tiles[1].context_action.emit(1, TILE_ACTION_SEND_VIDEO)
    assert len(sent) == 1
    assert sent[0][0].getpixel((0, 0)) == (40, 210, 160)
    assert sent[0][1] == "Sculpted"

    # Bottom-bar Video I2V button also sends the currently selected A/B tile (Sculpted)
    img_tab._on_send_current_to_video()
    assert len(sent) == 2
    assert sent[1][0].getpixel((0, 0)) == (40, 210, 160)


# ---------------------------------------------------------------------------
# 2. ImageLightboxDialog zoom, navigation, Escape, and action callbacks
# ---------------------------------------------------------------------------


def test_image_lightbox_dialog_zoom_navigation_and_actions(qapp: QApplication) -> None:
    im0 = _solid((255, 0, 0), (1024, 1024))
    im1 = _solid((0, 255, 0), (512, 512))
    saved: list[tuple[int, tuple[int, int, int]]] = []
    copied: list[tuple[int, tuple[int, int, int]]] = []
    sent: list[tuple[int, str]] = []

    dlg = ImageLightboxDialog(
        [(im0, "Original"), (im1, "Sculpted")],
        start_index=0,
        on_save=lambda i, im: saved.append((i, im.getpixel((0, 0)))),
        on_copy=lambda i, im: copied.append((i, im.getpixel((0, 0)))),
        on_send_video=lambda i, _im, cap: sent.append((i, cap)),
    )
    dlg.show()
    _flush_events(qapp)

    assert dlg.current_index == 0
    assert dlg.zoom_mode == "fit"
    assert "Original" in dlg.lbl_title.text()
    assert dlg.lbl_counter.text() == "1 / 2"

    # Switch to 100% zoom -> label matches full 1024x1024 image size
    dlg.btn_zoom_100.click()
    _flush_events(qapp)
    assert dlg.zoom_mode == "100%"
    assert dlg.lbl_image.pixmap().size().width() == 1024
    assert dlg.lbl_image.pixmap().size().height() == 1024

    # Switch back to Fit
    dlg.btn_zoom_fit.click()
    _flush_events(qapp)
    assert dlg.zoom_mode == "fit"
    assert dlg.lbl_image.pixmap().size().width() < 1024

    # Right arrow navigates to Sculpted; Left arrow navigates back
    dlg.keyPressEvent(QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Right, Qt.KeyboardModifier.NoModifier))
    assert dlg.current_index == 1
    assert "Sculpted" in dlg.lbl_title.text()

    dlg.btn_save.click()
    dlg.btn_copy.click()
    dlg.btn_send_video.click()
    assert saved == [(1, (0, 255, 0))]
    assert copied == [(1, (0, 255, 0))]
    assert sent == [(1, "Sculpted")]

    dlg.keyPressEvent(QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Left, Qt.KeyboardModifier.NoModifier))
    assert dlg.current_index == 0

    # Escape closes dialog
    dlg.keyPressEvent(QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier))
    assert dlg.result() == QDialog.DialogCode.Rejected
    dlg.close()


# ---------------------------------------------------------------------------
# 3. Double-clicking tiles opens ImageLightboxDialog (never QFileDialog)
# ---------------------------------------------------------------------------


def test_double_click_opens_lightbox_across_image_comic_and_video_tabs(
    window: magic_mirror.MagicMirrorWindow,
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    opened: list[tuple[str, int, int]] = []

    def _fake_exec(self: ImageLightboxDialog) -> int:
        opened.append((self.current_caption(), self.current_index, len(self._items)))
        return QDialog.DialogCode.Rejected

    def _fail_save_dialog(*_args: Any, **_kwargs: Any) -> tuple[str, str]:
        raise AssertionError("Double-clicking a tile must not trigger QFileDialog.getSaveFileName")

    monkeypatch.setattr(ImageLightboxDialog, "exec", _fake_exec)
    monkeypatch.setattr(QFileDialog, "getSaveFileName", _fail_save_dialog)

    # 1) ImageGenTab grid tile
    img_tab = window.image_tab
    img_tab._rebuild_tiles(2, ab_mode=False)
    img_tab._history = [{"type": "step", "step": 1, "total_steps": 1, "pil_images": [_solid((10, 20, 30)), _solid((40, 50, 60))]}]
    img_tab._step_idx = 0
    img_tab.tiles[1].double_clicked.emit(1)
    assert opened[-1] == ("Tile 2", 1, 2)

    # 2) ImageGenTab A/B tile
    img_tab._rebuild_tiles(1, ab_mode=True)
    img_tab.handle_ab_event("base", {"type": "step", "step": 1, "total_steps": 1, "pil_images": [_solid((100, 0, 0))]})
    img_tab.handle_ab_event("sculpt", {"type": "step", "step": 1, "total_steps": 1, "pil_images": [_solid((0, 100, 0))]})
    img_tab.tiles[1].double_clicked.emit(1)
    assert opened[-1] == ("Sculpted", 1, 2)

    # 3) ComicTab panel tile
    comic = window.comic_tab
    comic._rebuild_panel_slots(2)
    comic._final_pils = [_solid((11, 22, 33)), _solid((44, 55, 66))]
    comic._tiles[0].double_clicked.emit(0)
    assert opened[-1] == ("Panel 1", 0, 2)

    # 4) VideoGenTab tile
    vid = window.video_tab
    vid._history = [{"type": "step", "step": 1, "total_steps": 1, "pil_videos": [[_solid((1, 2, 3)), _solid((4, 5, 6))]]}]
    vid._step_idx = 0
    vid._vid_frame_idx = 1
    vid.tile.double_clicked.emit(0)
    assert opened[-1] == ("Frame 2/2", 1, 2)


# ---------------------------------------------------------------------------
# 4. Tab-scoped PictureTile context menus (ComicTab & VideoGenTab)
# ---------------------------------------------------------------------------


def test_comic_and_video_tile_menus_are_tab_scoped_and_wired(
    window: magic_mirror.MagicMirrorWindow,
    qapp: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_labels: list[list[str]] = []

    class _InspectMenu(QMenu):
        def exec(self, *_args: Any, **_kwargs: Any) -> None:  # type: ignore[override]
            captured_labels.append([a.text() for a in self.actions() if not a.isSeparator()])
            return None

    monkeypatch.setattr(common_mod, "QMenu", _InspectMenu)

    # ComicTab menu labels: panel-accurate, NO Ctrl+S or Ctrl+D
    comic = window.comic_tab
    comic._rebuild_panel_slots(2)
    comic._tiles[0].set_content(_solid((30, 60, 90)))
    ev = QContextMenuEvent(QContextMenuEvent.Reason.Mouse, QPoint(5, 5), QPoint(5, 5))
    comic._tiles[0].contextMenuEvent(ev)
    comic_labels = captured_labels[-1]
    assert "Save Panel PNG…" in comic_labels
    assert "Lock Character Reference (Blend Mode)" in comic_labels
    assert "Compare Panel vs Original" in comic_labels
    assert all("Ctrl+S" not in lbl and "Ctrl+D" not in lbl for lbl in comic_labels)

    # VideoGenTab menu labels & every handler wired
    vid = window.video_tab
    frame0 = _solid((15, 25, 35))
    frame1 = _solid((70, 140, 210))
    vid._active_run_id = "run_vid_test"
    vid._history = [{"type": "step", "step": 1, "total_steps": 1, "pil_videos": [[frame0, frame1]]}]
    vid._step_idx = 0
    vid._vid_frame_idx = 1
    vid.tile.set_content(frame1)
    vid.tile.contextMenuEvent(ev)
    vid_labels = captured_labels[-1]
    assert "Inspect Current Frame" in vid_labels
    assert "Save Current Frame PNG…" in vid_labels
    assert "Copy Current Frame" in vid_labels
    assert "Use Frame as Start Frame" in vid_labels
    assert any("Save MP4" in lbl for lbl in vid_labels)
    assert all("Ctrl+D" not in lbl for lbl in vid_labels)

    # Verify every VideoGenTab tile context action executes its handler
    inspected: list[int] = []
    monkeypatch.setattr(ImageLightboxDialog, "exec", lambda self: (inspected.append(self.current_index), QDialog.DialogCode.Rejected)[1])
    vid.tile.context_action.emit(0, TILE_ACTION_INSPECT)
    assert inspected == [1]

    out_frame = tmp_path / "frame2.png"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_a, **_k: (str(out_frame), "PNG"))
    vid.tile.context_action.emit(0, TILE_ACTION_SAVE)
    assert out_frame.is_file()
    assert Image.open(out_frame).getpixel((0, 0)) == (70, 140, 210)

    vid.tile.context_action.emit(0, TILE_ACTION_COPY)
    assert not QApplication.clipboard().pixmap().isNull()

    vid.tile.context_action.emit(0, TILE_ACTION_INPUT)
    assert vid._input_pil is not None
    assert vid._input_pil.getpixel((0, 0)) == (70, 140, 210)

    exported: list[tuple[str, int, str, int]] = []
    vid.export_video_requested.connect(lambda rid, idx, p, fps: exported.append((rid, idx, p, fps)))
    out_mp4 = tmp_path / "clip.mp4"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_a, **_k: (str(out_mp4), "MP4"))
    vid.tile.context_action.emit(0, TILE_ACTION_SAVE_MP4)
    assert len(exported) == 1 and exported[0][0] == "run_vid_test" and exported[0][2] == str(out_mp4)


# ---------------------------------------------------------------------------
# 5. MaskCanvasWidget hover/crosshair/undo, MaskEditorDialog, and drawer sync
# ---------------------------------------------------------------------------


def test_mask_canvas_crosshair_hover_ring_undo_and_studio_dialog(
    window: magic_mirror.MagicMirrorWindow,
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    img_tab = window.image_tab
    base = _solid((50, 60, 80), (256, 192))
    img_tab.mask_canvas.set_image(base)

    # Paint toggle sets CrossCursor and ArrowCursor
    img_tab.btn_paint_mask.setChecked(True)
    assert img_tab.mask_canvas.paint_enabled is True
    assert img_tab.mask_canvas.cursor().shape() == Qt.CursorShape.CrossCursor

    img_tab.btn_paint_mask.setChecked(False)
    assert img_tab.mask_canvas.paint_enabled is False
    assert img_tab.mask_canvas.cursor().shape() == Qt.CursorShape.ArrowCursor

    # MaskEditorDialog paints, supports undo, and returns L-mode mask matching base_pil.size
    dlg = MaskEditorDialog(base, brush_radius=28, strength=75)
    dlg.show()
    _flush_events(qapp)

    assert dlg.canvas.paint_enabled is True
    assert dlg.canvas.cursor().shape() == Qt.CursorShape.CrossCursor
    assert dlg.scroll_area.height() >= 440

    # Paint a stroke inside _display_rect
    center = dlg.canvas._display_rect.center()
    press = QMouseEvent(QEvent.Type.MouseButtonPress, center, center, Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    move = QMouseEvent(QEvent.Type.MouseMove, center + QPointF(12, 8), center + QPointF(12, 8), Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    release = QMouseEvent(QEvent.Type.MouseButtonRelease, center + QPointF(12, 8), center + QPointF(12, 8), Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier)
    dlg.canvas.mousePressEvent(press)
    dlg.canvas.mouseMoveEvent(move)
    dlg.canvas.mouseReleaseEvent(release)
    _flush_events(qapp)

    assert dlg.canvas._hover_pos is not None
    assert dlg.canvas.has_mask_strokes() is True
    assert dlg.btn_undo.isEnabled() is True

    mask = dlg.get_mask_pil()
    assert mask is not None
    assert mask.mode == "L"
    assert mask.size == base.size

    # Undo removes the stroke cleanly
    dlg.btn_undo.click()
    assert dlg.canvas.has_mask_strokes() is False

    # Paint again and verify sync back into ImageGenTab.mask_canvas on Apply
    dlg.canvas.mousePressEvent(press)
    dlg.canvas.mouseReleaseEvent(release)
    painted_mask = dlg.get_mask_pil()
    assert painted_mask is not None
    dlg.close()

    # Simulate _open_mask_studio accepting MaskEditorDialog
    class _AcceptedStudio(MaskEditorDialog):
        def exec(self) -> int:  # type: ignore[override]
            self.canvas.set_mask_pil(painted_mask)
            self.slider_brush.setValue(36)
            self.slider_strength.setValue(60)
            return QDialog.DialogCode.Accepted

    monkeypatch.setattr(image_tab_mod, "MaskEditorDialog", _AcceptedStudio)
    img_tab.btn_expand_mask.click()
    synced = img_tab.mask_canvas.get_mask_pil()
    assert synced is not None
    assert synced.mode == "L"
    assert synced.size == base.size
    assert img_tab.slider_mask_brush.value() == 36
    assert img_tab.slider_strength.value() == 60


def test_collapsing_more_settings_unchecks_inpaint_mask_and_hides_panel(
    window: magic_mirror.MagicMirrorWindow, qapp: QApplication
) -> None:
    window.switch_to_tab("image_gen")
    _flush_events(qapp)

    img_tab = window.image_tab
    img_tab.btn_inpaint_mask.setChecked(True)
    _flush_events(qapp)
    assert img_tab.btn_inpaint_mask.isChecked() is True
    assert img_tab.btn_more.isChecked() is True
    assert img_tab.drawer.isVisible() is True
    assert img_tab.mask_panel.isVisible() is True

    # Collapsing More Settings must uncheck btn_inpaint_mask and hide mask_panel
    img_tab.btn_more.setChecked(False)
    _flush_events(qapp)
    assert img_tab.drawer.isVisible() is False
    assert img_tab.btn_inpaint_mask.isChecked() is False
    assert img_tab.mask_panel.isVisible() is False
