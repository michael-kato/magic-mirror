"""Comprehensive headless Qt tests for reversible undo snapshots, inline Undo toast, and safe guards."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PIL import Image
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QCloseEvent, QMouseEvent
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import magic_mirror
import model_atlas
import tabs.comic_tab as comic_tab_mod
import tabs.image_tab as image_tab_mod
import tabs.model_viewer_tab as model_viewer_tab_mod
from tabs.common import MAGIC_MIRROR_STYLE, TILE_ACTION_INPUT
from tabs.widgets import MaskCanvasWidget
from xray import SuppressionRule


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


@pytest.fixture
def window(qapp: QApplication):
    win = magic_mirror.MagicMirrorWindow()
    win.resize(1280, 780)
    win.show()
    _flush(qapp)
    yield win
    # Ensure teardown never blocks on unsaved-sculpt modal
    win.engine.sculptor.rules.clear()
    win.engine.sculptor.head_scales.clear()
    win.close()
    _flush(qapp)


def _paint_stroke(canvas: MaskCanvasWidget, x0: float, y0: float, x1: float, y1: float) -> None:
    canvas.paint_enabled = True
    canvas.resize(240, 140)
    # Trigger paintEvent once so _display_rect is computed
    canvas.grab()
    r = canvas._display_rect
    assert not r.isEmpty()
    p0 = QPointF(r.left() + r.width() * x0, r.top() + r.height() * y0)
    p1 = QPointF(r.left() + r.width() * x1, r.top() + r.height() * y1)
    press = QMouseEvent(
        QEvent.Type.MouseButtonPress,
        p0,
        p0,
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    move = QMouseEvent(
        QEvent.Type.MouseMove,
        p1,
        p1,
        Qt.MouseButton.NoButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    release = QMouseEvent(
        QEvent.Type.MouseButtonRelease,
        p1,
        p1,
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
    )
    canvas.mousePressEvent(press)
    canvas.mouseMoveEvent(move)
    canvas.mouseReleaseEvent(release)


# ---------------------------------------------------------------------------
# Req 1: Pick Input Image cancel preserves input image & mask
# ---------------------------------------------------------------------------


def test_pick_input_image_cancel_preserves_image_and_mask(
    window: magic_mirror.MagicMirrorWindow, qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    img_tab = window.image_tab
    ref = Image.new("RGB", (128, 128), (40, 80, 120))
    img_tab._input_pil = ref
    img_tab.mask_canvas.set_image(ref)
    img_tab.lbl_input_img.setText("hero.png")
    _paint_stroke(img_tab.mask_canvas, 0.2, 0.2, 0.6, 0.6)
    assert img_tab.mask_canvas.has_mask_strokes()
    mask_before = img_tab.mask_canvas.get_mask_pil()
    assert mask_before is not None

    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: ("", ""))
    img_tab._on_pick_input_image()
    _flush(qapp)

    assert img_tab._input_pil is ref
    assert img_tab.lbl_input_img.text() == "hero.png"
    assert img_tab.mask_canvas.base_pil is not None
    assert img_tab.mask_canvas.has_mask_strokes()
    assert img_tab.mask_canvas.get_mask_pil().tobytes() == mask_before.tobytes()


# ---------------------------------------------------------------------------
# Req 2: Preflight rejection leaves Image, Compare, and Comic outputs intact
# ---------------------------------------------------------------------------


def test_preflight_rejection_preserves_image_compare_and_comic_outputs(
    window: magic_mirror.MagicMirrorWindow, qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(window, "_preflight_or_notify", lambda *a, **k: False)

    # Image tab: populate rendered tile
    img_tab = window.image_tab
    img_tab._rebuild_tiles(1)
    rendered = Image.new("RGB", (64, 64), (10, 120, 220))
    img_tab._history = [{"step": 1, "total_steps": 1, "stage": "final", "pil_images": [rendered]}]
    img_tab._step_idx = 0
    img_tab.tiles[0].set_content(rendered, "Seed 42")
    img_tab.edit_prompt.setText("cyberpunk skyline")

    orig_tile = img_tab.tiles[0]
    img_tab._on_generate_clicked()
    _flush(qapp)
    assert img_tab.tiles[0] is orig_tile
    assert img_tab.tiles[0]._pix is not None

    img_tab._on_compare_clicked()
    _flush(qapp)
    assert len(img_tab.tiles) == 1
    assert img_tab.tiles[0] is orig_tile
    assert img_tab.tiles[0]._pix is not None

    # Comic tab: populate rendered panels and export buttons
    comic = window.comic_tab
    panels = [Image.new("RGB", (64, 64), (i * 40, 80, 120)) for i in range(4)]
    comic.handle_comic_event({"type": "step", "step": 4, "total_steps": 4, "stage": "final", "pil_images": panels})
    _flush(qapp)
    assert len(comic._final_pils) == 4
    assert comic.btn_save_page.isEnabled()
    assert comic.btn_lock_sel.isEnabled()
    assert comic.btn_to_vid.isEnabled()

    comic._on_generate_clicked()
    _flush(qapp)
    assert len(comic._final_pils) == 4
    assert comic.btn_save_page.isEnabled()
    assert comic.btn_lock_sel.isEnabled()
    assert comic.btn_to_vid.isEnabled()


# ---------------------------------------------------------------------------
# Req 3: Count changes preserve trailing comic prompts and rendered image tiles
# ---------------------------------------------------------------------------


def test_comic_panel_count_caches_trailing_prompts_and_preserves_tiles(
    window: magic_mirror.MagicMirrorWindow, qapp: QApplication
) -> None:
    comic = window.comic_tab
    idx_six = comic.combo_count.findData(6)
    comic.combo_count.setCurrentIndex(idx_six)
    _flush(qapp)
    for i, ed in enumerate(comic._panel_edits):
        ed.setText(f"Custom scene {i + 1}")
    panels = [Image.new("RGB", (64, 64), (20 * i, 60, 140)) for i in range(6)]
    comic.handle_comic_event({"type": "step", "step": 4, "total_steps": 4, "stage": "final", "pil_images": panels})
    _flush(qapp)

    # Reduce to 2 panels
    idx_two = comic.combo_count.findData(2)
    comic.combo_count.setCurrentIndex(idx_two)
    _flush(qapp)
    assert len(comic._panel_edits) == 2
    assert comic._tiles[0]._pix is not None
    assert comic._tiles[1]._pix is not None

    # Increase back to 6 panels — trailing prompts and rendered tiles restored
    comic.combo_count.setCurrentIndex(idx_six)
    _flush(qapp)
    assert [e.text() for e in comic._panel_edits] == [f"Custom scene {i + 1}" for i in range(6)]
    assert all(t._pix is not None for t in comic._tiles)


def test_image_grid_change_preserves_rendered_tiles(
    window: magic_mirror.MagicMirrorWindow, qapp: QApplication
) -> None:
    img_tab = window.image_tab
    img_tab._rebuild_tiles(1)
    rendered = Image.new("RGB", (64, 64), (100, 150, 200))
    img_tab._history = [{"step": 1, "total_steps": 1, "stage": "final", "pil_images": [rendered]}]
    img_tab._step_idx = 0
    img_tab.tiles[0].set_content(rendered, "Seed 7")

    orig_tile = img_tab.tiles[0]
    img_tab.spin_grid.setValue(3)
    _flush(qapp)
    assert img_tab._grid == 3
    assert len(img_tab.tiles) == 1
    assert img_tab.tiles[0] is orig_tile
    assert img_tab.tiles[0]._pix is not None


# ---------------------------------------------------------------------------
# Req 4, 5 & 11: MaskCanvas 30-step undo/redo, Clear Mask + Undo, TILE_ACTION_INPUT + Undo, Ctrl+Z routing
# ---------------------------------------------------------------------------


def test_mask_canvas_30_step_bound_clear_mask_and_ctrl_z(
    window: magic_mirror.MagicMirrorWindow, qapp: QApplication
) -> None:
    window.switch_to_tab("image_gen")
    img_tab = window.image_tab
    img_tab._toggle_mask_panel(True)
    ref = Image.new("RGB", (128, 128), (30, 30, 50))
    img_tab._input_pil = ref
    img_tab.mask_canvas.set_image(ref)
    _flush(qapp)

    # Paint 3 strokes
    _paint_stroke(img_tab.mask_canvas, 0.15, 0.2, 0.35, 0.2)
    _paint_stroke(img_tab.mask_canvas, 0.15, 0.5, 0.55, 0.5)
    _paint_stroke(img_tab.mask_canvas, 0.15, 0.8, 0.75, 0.8)
    _flush(qapp)
    assert img_tab.btn_mask_undo.isEnabled()
    assert not img_tab.btn_mask_redo.isEnabled()
    mask_after_3 = img_tab.mask_canvas.get_mask_pil()
    assert mask_after_3 is not None

    # Click Clear Mask -> toast shows Undo, mask becomes empty
    img_tab.btn_clear_mask.click()
    _flush(qapp)
    assert not img_tab.mask_canvas.has_mask_strokes()
    assert window._toast.isVisible()
    assert window._toast.btn_action.isVisible()
    assert window._toast_timer.interval() == 6000

    # Click Undo in toast -> mask restored cleanly
    window._toast.btn_action.click()
    _flush(qapp)
    assert img_tab.mask_canvas.has_mask_strokes()
    assert img_tab.mask_canvas.get_mask_pil().tobytes() == mask_after_3.tobytes()

    # Ctrl+Z while mask panel is active undoes one stroke (and enables Redo)
    window._shortcuts["Ctrl+Z"].activated.emit()
    _flush(qapp)
    assert img_tab.btn_mask_redo.isEnabled()
    assert img_tab.mask_canvas.has_mask_strokes()

    # Redo restores the 3rd stroke
    img_tab.btn_mask_redo.click()
    _flush(qapp)
    assert img_tab.mask_canvas.get_mask_pil().tobytes() == mask_after_3.tobytes()

    # Bounded at 30 snapshots
    for i in range(40):
        img_tab.mask_canvas.push_undo_snapshot()
    assert len(img_tab.mask_canvas._undo_stack) == MaskCanvasWidget.MAX_UNDO_STEPS == 30


def test_tile_action_input_records_undo_snapshot_for_previous_mask(
    window: magic_mirror.MagicMirrorWindow, qapp: QApplication
) -> None:
    img_tab = window.image_tab
    orig_ref = Image.new("RGB", (64, 64), (10, 20, 30))
    img_tab._input_pil = orig_ref
    img_tab.mask_canvas.set_image(orig_ref)
    img_tab.lbl_input_img.setText("orig.png")
    _paint_stroke(img_tab.mask_canvas, 0.2, 0.2, 0.7, 0.7)
    assert img_tab.mask_canvas.has_mask_strokes()

    tile_img = Image.new("RGB", (64, 64), (200, 100, 50))
    img_tab._history = [{"step": 1, "total_steps": 1, "stage": "final", "pil_images": [tile_img]}]
    img_tab._step_idx = 0
    img_tab._on_tile_context_action(0, TILE_ACTION_INPUT)
    _flush(qapp)

    assert img_tab.lbl_input_img.text() == "Tile 1"
    assert not img_tab.mask_canvas.has_mask_strokes()
    assert window._toast.isVisible()
    assert window._toast.btn_action.isVisible()

    # Click Undo in toast -> restores orig.png and its painted mask
    window._toast.btn_action.click()
    _flush(qapp)
    assert img_tab.lbl_input_img.text() == "orig.png"
    assert img_tab.mask_canvas.has_mask_strokes()


# ---------------------------------------------------------------------------
# Req 6 & 7: Sculpt snapshot undo, Restore Selected head, and Ctrl+Z never wipes heads when rules empty
# ---------------------------------------------------------------------------


def test_sculpt_clear_all_restore_selected_and_restore_all_heads_undo(
    window: magic_mirror.MagicMirrorWindow, qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    rebuild_mock = MagicMock()
    monkeypatch.setattr(window, "_start_rebuild_lora", rebuild_mock)

    window.switch_to_tab("sculpt")
    sc = window.engine.sculptor
    sc.rules = [
        SuppressionRule(erase="watermark", label="watermark"),
        SuppressionRule(erase="blurry", label="blurry"),
        SuppressionRule(erase="fog", label="fog"),
    ]
    sc.head_scales = {(11, 3): 0.25, (17, 8): 0.40, (20, 1): 0.15}
    window.sculpt_tab.refresh_view()
    _flush(qapp)

    # Clear All rules -> toast shows Undo, empty state mentions Undo
    window.sculpt_tab.btn_clear_rules.click()
    _flush(qapp)
    assert len(sc.rules) == 0
    assert window._toast.isVisible()
    assert "Cleared 3 suppression rules" in window._toast.text()
    assert window._toast.btn_action.isVisible()
    assert window._toast.lbl_hint.isVisible()
    assert "restore 3 rules" in window.sculpt_tab.list_rules.item(0).text()

    # Click Undo -> restores all 3 rules and triggers LoRA rebuild
    rebuild_mock.reset_mock()
    window._toast.btn_action.click()
    _flush(qapp)
    assert [r.erase for r in sc.rules] == ["watermark", "blurry", "fog"]
    rebuild_mock.assert_called_once()

    # Restore Selected single head (Layer 12 Head #4 -> key (11, 3))
    window.sculpt_tab.list_heads.setCurrentRow(0)
    window.sculpt_tab.btn_restore_head.click()
    _flush(qapp)
    assert (11, 3) not in sc.head_scales
    assert (17, 8) in sc.head_scales and (20, 1) in sc.head_scales

    # Ctrl+Z restores the single head WITHOUT triggering LoRA rebuild (rules didn't change)
    rebuild_mock.reset_mock()
    window._shortcuts["Ctrl+Z"].activated.emit()
    _flush(qapp)
    assert sc.head_scales[(11, 3)] == pytest.approx(0.25)
    rebuild_mock.assert_not_called()

    # Restore All Heads -> Undo restores all 3 heads
    window.sculpt_tab.btn_reset_heads.click()
    _flush(qapp)
    assert len(sc.head_scales) == 0
    window._shortcuts["Ctrl+Z"].activated.emit()
    _flush(qapp)
    assert len(sc.head_scales) == 3

    # Busy guard skips undo while _busy is True, then restores once idle
    window.sculpt_tab.btn_clear_rules.click()
    _flush(qapp)
    assert len(sc.rules) == 0
    window._busy = True
    window._on_ctrl_z()
    window._toast.btn_action.click()
    assert len(sc.rules) == 0
    window._busy = False
    window._on_ctrl_z()
    _flush(qapp)
    assert len(sc.rules) == 3


def test_ctrl_z_with_zero_rules_and_two_faded_heads_does_not_wipe_heads(
    window: magic_mirror.MagicMirrorWindow, qapp: QApplication
) -> None:
    sc = window.engine.sculptor
    sc.rules.clear()
    sc.head_scales = {(2, 1): 0.3, (5, 4): 0.5}
    window._undo_stack.clear()
    window.switch_to_tab("sculpt")
    window.sculpt_tab.refresh_view()
    _flush(qapp)

    window._shortcuts["Ctrl+Z"].activated.emit()
    _flush(qapp)

    assert sc.head_scales == {(2, 1): 0.3, (5, 4): 0.5}


def test_xray_reset_all_regions_undoable(
    window: magic_mirror.MagicMirrorWindow, qapp: QApplication
) -> None:
    sc = window.engine.sculptor
    sc.head_scales = {(0, 0): 0.2, (1, 2): 0.4}
    window.viewer_tab._on_reset_regions_clicked()
    _flush(qapp)
    assert len(sc.head_scales) == 0
    assert window._toast.isVisible()
    assert window._toast.btn_action.isVisible()

    window._toast.btn_action.click()
    _flush(qapp)
    assert sc.head_scales == {(0, 0): 0.2, (1, 2): 0.4}


# ---------------------------------------------------------------------------
# Req 8: Comic story preset & Video motion preset undo snapshots
# ---------------------------------------------------------------------------


def test_comic_story_preset_and_video_motion_preset_undo(
    window: magic_mirror.MagicMirrorWindow, qapp: QApplication
) -> None:
    # Comic story preset
    comic = window.comic_tab
    comic.edit_char.setText("My original hero")
    comic._panel_edits[0].setText("Original panel 1")
    preset_name, preset_cfg = comic_tab_mod.STORY_PRESETS[0]
    comic._apply_story_preset(preset_name, preset_cfg, silent=False)
    _flush(qapp)
    assert comic.edit_char.text() != "My original hero"
    assert window._toast.isVisible()
    assert window._toast.btn_action.isVisible()

    window._toast.btn_action.click()
    _flush(qapp)
    assert comic.edit_char.text() == "My original hero"
    assert comic._panel_edits[0].text() == "Original panel 1"

    # Video motion preset
    video = window.video_tab
    video.edit_prompt.setText("My custom cinematic drone shot")
    video.edit_neg.setText("custom negative")
    video._apply_motion_preset(
        "Test Preset",
        {"prompt": "Preset prompt", "negative": "Preset negative", "frames": 33},
    )
    _flush(qapp)
    assert video.edit_prompt.text() == "Preset prompt"
    assert window._toast.isVisible()
    assert window._toast.btn_action.isVisible()

    window._toast.btn_action.click()
    _flush(qapp)
    assert video.edit_prompt.text() == "My custom cinematic drone shot"
    assert video.edit_neg.text() == "custom negative"


# ---------------------------------------------------------------------------
# Req 9: Clear Cards confirmation dialog in ModelViewerTab
# ---------------------------------------------------------------------------


def test_clear_model_snippets_confirms_scope_before_unlinking(
    window: magic_mirror.MagicMirrorWindow, qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(model_atlas, "SNIPPET_CACHE_DIR", tmp_path)
    monkeypatch.setattr(model_viewer_tab_mod, "SNIPPET_CACHE_DIR", tmp_path)

    dir_a = model_atlas.snippet_cache_dir_for_model("model_alpha")
    dir_b = model_atlas.snippet_cache_dir_for_model("model_beta")
    file_a = dir_a / "card1.png"
    file_b = dir_b / "card2.png"
    file_a.write_bytes(b"pngA")
    file_b.write_bytes(b"pngB")

    captured_prompts: list[str] = []

    # 1) Loaded model + Cancel -> nothing deleted
    window.engine.model_id = "model_alpha"
    monkeypatch.setattr(
        QMessageBox,
        "question",
        lambda _p, _t, text, *_a: (captured_prompts.append(text), QMessageBox.StandardButton.Cancel)[1],
    )
    window.viewer_tab._on_clear_model_snippets()
    assert file_a.exists() and file_b.exists()
    assert "model_alpha" in captured_prompts[-1]

    # 2) Loaded model + Yes -> deletes only model_alpha
    monkeypatch.setattr(
        QMessageBox,
        "question",
        lambda _p, _t, text, *_a: (captured_prompts.append(text), QMessageBox.StandardButton.Yes)[1],
    )
    window.viewer_tab._on_clear_model_snippets()
    assert not file_a.exists()
    assert file_b.exists()

    # 3) Empty model_id + Cancel -> warns ALL cached models, deletes nothing
    window.engine.model_id = ""
    monkeypatch.setattr(
        QMessageBox,
        "question",
        lambda _p, _t, text, *_a: (captured_prompts.append(text), QMessageBox.StandardButton.Cancel)[1],
    )
    window.viewer_tab._on_clear_model_snippets()
    assert file_b.exists()
    assert "ALL cached 3D image snippets" in captured_prompts[-1]

    # 4) Empty model_id + Yes -> deletes remaining files
    monkeypatch.setattr(
        QMessageBox,
        "question",
        lambda _p, _t, text, *_a: (captured_prompts.append(text), QMessageBox.StandardButton.Yes)[1],
    )
    window.viewer_tab._on_clear_model_snippets()
    assert not file_b.exists()


# ---------------------------------------------------------------------------
# Req 10: closeEvent prompts when unexported sculpt rules or head scales exist
# ---------------------------------------------------------------------------


def test_close_event_prompts_for_unexported_sculpt_changes(
    window: magic_mirror.MagicMirrorWindow, qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    sc = window.engine.sculptor
    sc.rules = [SuppressionRule(erase="watermark", label="watermark")]
    save_mock = MagicMock()
    monkeypatch.setattr(window.sculpt_tab, "_on_save_clicked", save_mock)

    # Helper to stub QMessageBox to click a specific button label
    def _stub_box(choice_prefix: str) -> None:
        orig_exec = QMessageBox.exec

        def _fake_exec(self: QMessageBox) -> int:
            for btn in self.buttons():
                if btn.text().startswith(choice_prefix):
                    btn.click()
                    break
            return 0

        monkeypatch.setattr(QMessageBox, "exec", _fake_exec)
        return orig_exec

    # 1) Cancel -> event ignored
    _stub_box("Cancel")
    ev = QCloseEvent()
    window.closeEvent(ev)
    assert not ev.isAccepted()
    save_mock.assert_not_called()

    # 2) Export -> event ignored, switches to sculpt tab and opens save dialog
    _stub_box("Export")
    ev2 = QCloseEvent()
    window.closeEvent(ev2)
    assert not ev2.isAccepted()
    assert window.tabs.currentWidget() is window.sculpt_tab
    save_mock.assert_called_once()

    # 3) After export completes (_on_lora_saved), _has_unexported_sculpt_changes is False
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: QMessageBox.StandardButton.Ok)
    window._on_lora_saved("/tmp/out.safetensors")
    assert not window._has_unexported_sculpt_changes()
