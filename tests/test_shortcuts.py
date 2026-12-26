from __future__ import annotations

import importlib
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QLineEdit,
    QMainWindow,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _import_magic_mirror() -> types.ModuleType:
    """Import magic_mirror, stubbing heavy ML modules only if absent."""
    try:
        return importlib.import_module("magic_mirror")
    except ModuleNotFoundError:
        pass

    stub_defs: dict[str, dict[str, Any]] = {
        "engine": {"DiffusionEngine": object, "GenerateRequest": object},
        "model_atlas": {
            "EmbeddingAtlas": object,
            "SnippetResolver": object,
            "build_or_load_embedding_atlas": lambda *a, **k: None,
            "query_embedding_atlas": lambda *a, **k: None,
        },
        "reverse_lens": {
            "ConceptGalaxyLayout": object,
            "ModelDictionaryResult": object,
            "compute_3d_galaxy_layout": lambda *a, **k: None,
            "decode_model_dictionary": lambda *a, **k: None,
        },
        "native_runtime": {},
        "native_runtime.consistent_char": {
            "ConsistentPanelConfig": object,
            "run_consistent_cosmos_panels": lambda facade, *, config=None, reference_pil=None, cancel_event=None, emit=None: None,
        },
        "native_runtime.sampler": {"CancelledError": RuntimeError},
        "tabs": {
            "MAGIC_MIRROR_STYLE": "",
            "BaseWorkspaceTab": QWidget,
            "ComicTab": QWidget,
            "ImageGenTab": QWidget,
            "LabsTab": QWidget,
            "ModelViewerTab": QWidget,
            "SculptTab": QWidget,
            "TabSpec": object,
            "VideoGenTab": QWidget,
        },
        "tabs.common": {"MAGIC_MIRROR_STYLE": ""},
        "xray": {
            "ConceptXRayResult": object,
            "SuppressionRule": object,
            "scan_concept_xray": lambda *a, **k: None,
        },
        "prompt_probe": {"probe_model_text_activations": lambda *a, **k: None},
    }

    for mod_name, attrs in stub_defs.items():
        if mod_name not in sys.modules:
            mod = types.ModuleType(mod_name)
            for k, v in attrs.items():
                setattr(mod, k, v)
            sys.modules[mod_name] = mod

    sys.modules.pop("magic_mirror", None)
    return importlib.import_module("magic_mirror")


magic_mirror = _import_magic_mirror()
MagicMirrorWindow = magic_mirror.MagicMirrorWindow
help_guide = importlib.import_module("help_guide")


@dataclass
class _FakeRule:
    erase: str
    label: str = ""


class _FakeSculptor:
    def __init__(self) -> None:
        self.rules: list[_FakeRule] = [_FakeRule(erase="watermark", label="watermark")]
        self.head_scales: dict[tuple[int, int], float] = {}

    def reset_head_scales(self) -> None:
        self.head_scales.clear()


class _FakeEngine:
    def __init__(self) -> None:
        self.sculptor = _FakeSculptor()


class _ShortcutTestWindow(MagicMirrorWindow):
    """Lightweight MagicMirrorWindow harness using real Qt widgets & shortcuts."""

    def __init__(self) -> None:
        QMainWindow.__init__(self)
        self._busy = False
        self.engine = _FakeEngine()
        self.tabs = QTabWidget(self)
        self.setCentralWidget(self.tabs)

        # Build 6 workspace tabs with real focusable widgets
        self.image_tab = QWidget()
        img_layout = QVBoxLayout(self.image_tab)
        self.image_prompt = QLineEdit("a scenic mountain")
        self.image_spin = QSpinBox()
        self.image_dspin = QDoubleSpinBox()
        self.image_combo_editable = QComboBox()
        self.image_combo_editable.setEditable(True)
        self.image_combo_readonly = QComboBox()
        self.image_combo_readonly.addItems(["a", "b"])
        self.image_plain_edit = QPlainTextEdit("editable notes")
        self.image_text_edit = QTextEdit("rich editable notes")
        self.image_btn = QPushButton("Generate")
        for w in (
            self.image_prompt,
            self.image_spin,
            self.image_dspin,
            self.image_combo_editable,
            self.image_combo_readonly,
            self.image_plain_edit,
            self.image_text_edit,
            self.image_btn,
        ):
            img_layout.addWidget(w)

        self.video_tab = QWidget()
        self.comic_tab = QWidget()

        self.viewer_tab = QWidget()
        viewer_layout = QVBoxLayout(self.viewer_tab)
        self.viewer_tab.edit_search = QLineEdit("ocean")
        viewer_layout.addWidget(self.viewer_tab.edit_search)

        self.sculpt_tab = QWidget()

        self.labs_tab = QWidget()
        labs_layout = QVBoxLayout(self.labs_tab)
        self.labs_tab.txt_probe = QPlainTextEdit("probe output")
        self.labs_tab.txt_probe.setReadOnly(True)
        self.labs_tab.txt_diag = QPlainTextEdit("diag output")
        self.labs_tab.txt_diag.setReadOnly(True)
        labs_layout.addWidget(self.labs_tab.txt_probe)
        labs_layout.addWidget(self.labs_tab.txt_diag)

        self._tab_by_id = {
            "image_gen": self.image_tab,
            "video_gen": self.video_tab,
            "comic_sheet": self.comic_tab,
            "model_viewer": self.viewer_tab,
            "sculpt": self.sculpt_tab,
            "labs": self.labs_tab,
        }
        for label, tab in [
            ("Image", self.image_tab),
            ("Video", self.video_tab),
            ("Comic", self.comic_tab),
            ("Viewer", self.viewer_tab),
            ("Sculpt", self.sculpt_tab),
            ("Labs", self.labs_tab),
        ]:
            self.tabs.addTab(tab, label)

        # Mock tab public command hooks
        self.image_tab.trigger_generate = MagicMock()
        self.image_tab.trigger_primary_action = MagicMock(return_value=True)
        self.image_tab.trigger_next_seeds = MagicMock()
        self.image_tab.trigger_next_seed = MagicMock(return_value=True)
        self.image_tab.trigger_compare = MagicMock()
        self.image_tab.save_png = MagicMock()
        self.image_tab.trigger_save = MagicMock(return_value=True)
        self.image_tab.apply_preset_index = MagicMock()

        self.video_tab.trigger_primary_action = MagicMock(return_value=True)
        self.video_tab.trigger_next_seed = MagicMock(return_value=True)
        self.video_tab.trigger_save = MagicMock(return_value=True)

        self.comic_tab.trigger_primary_action = MagicMock(return_value=True)
        self.comic_tab.trigger_save = MagicMock(return_value=True)

        self.viewer_tab._on_search_submit = MagicMock()
        self.viewer_tab.trigger_primary_action = MagicMock(return_value=True)
        self.viewer_tab.focus_search = lambda: (
            self.viewer_tab.edit_search.setFocus(),
            self.viewer_tab.edit_search.selectAll(),
            True,
        )[-1]

        self.sculpt_tab.trigger_save = MagicMock(return_value=True)

        # Mock window side-effect helpers
        self._sync_sculpt_across_tabs = MagicMock()
        self._start_rebuild_lora = MagicMock()
        self._show_toast = MagicMock()
        self._show_help_dialog = MagicMock()
        self._cancel_active = MagicMock()

        self._setup_shortcuts()

    def switch_to_tab(self, tab_id: str) -> None:
        w = self._tab_by_id.get(tab_id)
        if w is not None:
            self.tabs.setCurrentWidget(w)

    def closeEvent(self, event: Any) -> None:
        QMainWindow.closeEvent(self, event)


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


@pytest.fixture
def win(qapp: QApplication) -> _ShortcutTestWindow:
    w = _ShortcutTestWindow()
    w.show()
    qapp.processEvents()
    yield w
    w.close()
    qapp.processEvents()


def _focus(qapp: QApplication, widget: QWidget) -> None:
    widget.setFocus()
    qapp.processEvents()


def _trigger(win: _ShortcutTestWindow, seq: str, qapp: QApplication) -> None:
    win._shortcuts[seq].activated.emit()
    qapp.processEvents()


# ---------------------------------------------------------------------------
# 1. Typing focus detection & Ctrl+Z guard
# ---------------------------------------------------------------------------


def test_is_typing_focus_editable_inputs(win: _ShortcutTestWindow, qapp: QApplication) -> None:
    for widget in (
        win.image_prompt,
        win.image_spin,
        win.image_dspin,
        win.image_combo_editable,
        win.image_plain_edit,
        win.image_text_edit,
    ):
        _focus(qapp, widget)
        assert win._is_typing_focus() is True, f"Expected typing focus for {type(widget).__name__}"


def test_is_typing_focus_ignores_readonly_and_non_inputs(win: _ShortcutTestWindow, qapp: QApplication) -> None:
    _focus(qapp, win.image_btn)
    assert win._is_typing_focus() is False

    _focus(qapp, win.image_combo_readonly)
    assert win._is_typing_focus() is False

    # Read-only QLineEdit / QSpinBox / QTextEdit
    win.image_prompt.setReadOnly(True)
    _focus(qapp, win.image_prompt)
    assert win._is_typing_focus() is False
    win.image_prompt.setReadOnly(False)

    win.image_spin.setReadOnly(True)
    _focus(qapp, win.image_spin)
    assert win._is_typing_focus() is False
    win.image_spin.setReadOnly(False)

    win.image_text_edit.setReadOnly(True)
    _focus(qapp, win.image_text_edit)
    assert win._is_typing_focus() is False
    win.image_text_edit.setReadOnly(False)

    # Read-only QPlainTextEdit widgets in LabsTab (txt_probe, txt_diag)
    win.tabs.setCurrentWidget(win.labs_tab)
    qapp.processEvents()
    for ro_widget in (win.labs_tab.txt_probe, win.labs_tab.txt_diag):
        _focus(qapp, ro_widget)
        assert win._is_typing_focus() is False


def test_ctrl_z_blocked_in_line_edit_with_empty_and_nonempty_undo_stack(
    win: _ShortcutTestWindow, qapp: QApplication
) -> None:
    # Case A: LineEdit with empty undo stack (ShortcutOverride falls through to QShortcut)
    win.image_prompt.setText("initial")
    assert not win.image_prompt.isUndoAvailable()
    _focus(qapp, win.image_prompt)

    QTest.keyClick(win.image_prompt, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    qapp.processEvents()
    assert len(win.engine.sculptor.rules) == 1
    win._start_rebuild_lora.assert_not_called()

    # Also test direct QShortcut activation while focused in LineEdit
    _trigger(win, "Ctrl+Z", qapp)
    assert len(win.engine.sculptor.rules) == 1

    # Case B: LineEdit with undoable typed text keeps native undo
    QTest.keyClicks(win.image_prompt, " extra")
    qapp.processEvents()
    assert win.image_prompt.text() == "initial extra"
    assert win.image_prompt.isUndoAvailable()

    QTest.keyClick(win.image_prompt, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    qapp.processEvents()
    assert win.image_prompt.text() == "initial"
    assert len(win.engine.sculptor.rules) == 1
    win._start_rebuild_lora.assert_not_called()


def test_ctrl_z_blocked_in_spinbox_and_other_editable_widgets(
    win: _ShortcutTestWindow, qapp: QApplication
) -> None:
    for widget in (win.image_spin, win.image_dspin, win.image_plain_edit, win.image_combo_editable):
        _focus(qapp, widget)
        _trigger(win, "Ctrl+Z", qapp)
        assert len(win.engine.sculptor.rules) == 1
        win._start_rebuild_lora.assert_not_called()


def test_ctrl_z_pops_sculpt_rule_when_focus_outside_editable_inputs(
    win: _ShortcutTestWindow, qapp: QApplication
) -> None:
    _focus(qapp, win.image_btn)
    _trigger(win, "Ctrl+Z", qapp)
    assert len(win.engine.sculptor.rules) == 0
    win._sync_sculpt_across_tabs.assert_called_once()
    win._start_rebuild_lora.assert_called_once()


def test_ctrl_z_pops_sculpt_rule_when_focus_in_readonly_labs_plain_text(
    win: _ShortcutTestWindow, qapp: QApplication
) -> None:
    win.tabs.setCurrentWidget(win.labs_tab)
    qapp.processEvents()
    _focus(qapp, win.labs_tab.txt_probe)
    _trigger(win, "Ctrl+Z", qapp)
    assert len(win.engine.sculptor.rules) == 0
    win._start_rebuild_lora.assert_called_once()


# ---------------------------------------------------------------------------
# 2. Active-tab shortcut dispatch (no unexpected tab switches)
# ---------------------------------------------------------------------------


def test_ctrl_r_dispatches_by_active_tab(win: _ShortcutTestWindow, qapp: QApplication) -> None:
    win.tabs.setCurrentWidget(win.image_tab)
    _trigger(win, "Ctrl+R", qapp)
    win.image_tab.trigger_next_seed.assert_called_once()
    win.video_tab.trigger_next_seed.assert_not_called()
    assert win.tabs.currentWidget() is win.image_tab

    win.image_tab.trigger_next_seed.reset_mock()
    win.tabs.setCurrentWidget(win.video_tab)
    _trigger(win, "Ctrl+R", qapp)
    win.video_tab.trigger_next_seed.assert_called_once()
    win.image_tab.trigger_next_seed.assert_not_called()
    assert win.tabs.currentWidget() is win.video_tab

    win.video_tab.trigger_next_seed.reset_mock()
    for tab in (win.comic_tab, win.viewer_tab, win.sculpt_tab, win.labs_tab):
        win.tabs.setCurrentWidget(tab)
        _trigger(win, "Ctrl+R", qapp)
        assert win.tabs.currentWidget() is tab
    win.image_tab.trigger_next_seed.assert_not_called()
    win.video_tab.trigger_next_seed.assert_not_called()


def test_ctrl_s_dispatches_by_active_tab(win: _ShortcutTestWindow, qapp: QApplication) -> None:
    win.tabs.setCurrentWidget(win.image_tab)
    _trigger(win, "Ctrl+S", qapp)
    win.image_tab.trigger_save.assert_called_once()

    win.tabs.setCurrentWidget(win.video_tab)
    _trigger(win, "Ctrl+S", qapp)
    win.video_tab.trigger_save.assert_called_once()

    win.tabs.setCurrentWidget(win.comic_tab)
    _trigger(win, "Ctrl+S", qapp)
    win.comic_tab.trigger_save.assert_called_once()

    win.tabs.setCurrentWidget(win.sculpt_tab)
    _trigger(win, "Ctrl+S", qapp)
    win.sculpt_tab.trigger_save.assert_called_once()

    # No-op on tabs without a save action and no tab switch
    for m in (
        win.image_tab.trigger_save,
        win.video_tab.trigger_save,
        win.comic_tab.trigger_save,
        win.sculpt_tab.trigger_save,
    ):
        m.reset_mock()

    for tab in (win.viewer_tab, win.labs_tab):
        win.tabs.setCurrentWidget(tab)
        _trigger(win, "Ctrl+S", qapp)
        assert win.tabs.currentWidget() is tab
    win.image_tab.trigger_save.assert_not_called()
    win.video_tab.trigger_save.assert_not_called()
    win.comic_tab.trigger_save.assert_not_called()
    win.sculpt_tab.trigger_save.assert_not_called()


def test_ctrl_d_scoped_to_image_tab_and_handoff_preserved(
    win: _ShortcutTestWindow, qapp: QApplication
) -> None:
    win.tabs.setCurrentWidget(win.image_tab)
    _trigger(win, "Ctrl+D", qapp)
    win.image_tab.trigger_compare.assert_called_once()
    assert win.tabs.currentWidget() is win.image_tab

    win.image_tab.trigger_compare.reset_mock()
    for tab in (win.video_tab, win.comic_tab, win.viewer_tab, win.sculpt_tab, win.labs_tab):
        win.tabs.setCurrentWidget(tab)
        _trigger(win, "Ctrl+D", qapp)
        assert win.tabs.currentWidget() is tab
    win.image_tab.trigger_compare.assert_not_called()

    # Explicit handoff from SculptTab must still switch to image_gen and compare
    win.tabs.setCurrentWidget(win.sculpt_tab)
    win._handoff_compare_in_image()
    assert win.tabs.currentWidget() is win.image_tab
    win.image_tab.trigger_compare.assert_called_once()


def test_ctrl_f_scoped_to_viewer_tab(win: _ShortcutTestWindow, qapp: QApplication) -> None:
    for tab in (win.image_tab, win.video_tab, win.comic_tab, win.sculpt_tab, win.labs_tab):
        win.tabs.setCurrentWidget(tab)
        _focus(qapp, win.image_btn)
        _trigger(win, "Ctrl+F", qapp)
        assert win.tabs.currentWidget() is tab
        assert QApplication.focusWidget() is not win.viewer_tab.edit_search

    win.tabs.setCurrentWidget(win.viewer_tab)
    qapp.processEvents()
    _trigger(win, "Ctrl+F", qapp)
    assert win.tabs.currentWidget() is win.viewer_tab
    assert QApplication.focusWidget() is win.viewer_tab.edit_search
    assert win.viewer_tab.edit_search.selectedText() == "ocean"


def test_alt_1_to_4_scoped_to_image_tab(win: _ShortcutTestWindow, qapp: QApplication) -> None:
    win.tabs.setCurrentWidget(win.image_tab)
    for i in range(6):
        _trigger(win, f"Alt+{i + 1}", qapp)
    assert [c.args[0] for c in win.image_tab.apply_preset_index.call_args_list] == [0, 1, 2, 3, 4, 5]

    win.image_tab.apply_preset_index.reset_mock()
    for tab in (win.video_tab, win.comic_tab, win.viewer_tab, win.sculpt_tab, win.labs_tab):
        win.tabs.setCurrentWidget(tab)
        for i in range(6):
            _trigger(win, f"Alt+{i + 1}", qapp)
            assert win.tabs.currentWidget() is tab
    win.image_tab.apply_preset_index.assert_not_called()


def test_global_shortcuts_remain_active_from_any_tab(
    win: _ShortcutTestWindow, qapp: QApplication
) -> None:
    # Ctrl+1..5 switch tabs from anywhere
    for idx in range(5):
        _trigger(win, f"Ctrl+{idx + 1}", qapp)
        assert win.tabs.currentIndex() == idx

    # Ctrl+Return dispatches generate from video_tab and primary action from viewer_tab
    win.tabs.setCurrentWidget(win.video_tab)
    _trigger(win, "Ctrl+Return", qapp)
    win.video_tab.trigger_primary_action.assert_called_once()

    win.tabs.setCurrentWidget(win.viewer_tab)
    _trigger(win, "Ctrl+Return", qapp)
    win.viewer_tab.trigger_primary_action.assert_called_once()
    win.viewer_tab._on_search_submit.assert_not_called()

    # Escape cancels active busy job from any tab
    win.tabs.setCurrentWidget(win.labs_tab)
    win._busy = True
    _trigger(win, "Escape", qapp)
    win._cancel_active.assert_called_once()

    # F1 opens help dialog from any tab
    _trigger(win, "F1", qapp)
    win._show_help_dialog.assert_called_once()


# ---------------------------------------------------------------------------
# 3. Shortcut help documentation & preset menu hints
# ---------------------------------------------------------------------------


def test_help_guide_shortcuts_rows_document_active_tab_and_text_focus() -> None:
    rows = dict(help_guide.SHORTCUTS_ROWS)
    assert "Model Viewer 3D" in rows["Ctrl + F"]
    assert "Image" in rows["Ctrl + R"] and "Video" in rows["Ctrl + R"]
    assert "Image" in rows["Ctrl + D"]
    assert "Video" in rows["Ctrl + S"] and "Comic" in rows["Ctrl + S"]
    assert "text" in rows["Ctrl + Z"].lower()
    alt_row = rows["Alt + 1 .. 6"]
    for expected in ("Draft", "Survey 3×3", "Balanced", "Detail", "Tiny CPU 64px", "Micro CPU 128px", "Image"):
        assert expected in alt_row


def test_help_html_documents_cpu_mode_tiny_presets_hosted_cloud_and_model_hub() -> None:
    from assets import load_text_asset

    about_html = load_text_asset("help/about.html")
    assert "local-only" not in about_html.lower()
    for expected in ("CPU Execution Mode", "tiny_cpu", "RAM-only", "Hosted Cloud Mode", "Model Hub"):
        assert expected in about_html

    cheat_html = load_text_asset("help/model_cheat_sheet.html")
    for expected in (
        "64×64",
        "Tiny CPU 64px",
        "Micro CPU 128px",
        "Alt+5",
        "Alt+6",
        "tiny_cpu",
        "1–5",
        "128×128",
        "256×256",
        "Hosted Cloud",
    ):
        assert expected in cheat_html


def test_image_tab_presets_menu_hints_and_cpu_preset_toasts(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PySide6.QtWidgets import QMenu
    import tabs.image_tab as image_tab_mod

    fake_engine = types.SimpleNamespace(capabilities={})
    tab = image_tab_mod.ImageGenTab(
        fake_engine, {"models": [], "text_encoders": [], "vaes": []}, {}, lambda: None
    )
    toasts: list[str] = []
    tab.toast_requested.connect(toasts.append)

    captured_actions: list[str] = []

    class _CapturingMenu(QMenu):
        def exec(self, *_args: Any, **_kwargs: Any) -> None:  # type: ignore[override]
            captured_actions.extend(a.text() for a in self.actions())
            return None

    monkeypatch.setattr(image_tab_mod, "QMenu", _CapturingMenu)
    tab._show_presets_menu()

    assert len(captured_actions) == len(tab._WORKFLOW_PRESETS) == 6
    for i, action_text in enumerate(captured_actions):
        assert f"Alt+{i + 1}" in action_text

    tab.apply_preset_index(4)
    tab.apply_preset_index(5)
    assert toasts == ["Preset: Tiny CPU 64px", "Preset: Micro CPU 128px"]
    assert tab.combo_res.currentData() == (128, 128)
    assert tab.spin_steps.value() == 6
    assert tab.combo_decoder.currentData() == "tiny_cpu"
    tab.deleteLater()
    qapp.processEvents()
