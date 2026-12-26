"""Regression tests for ModelViewerTab busy guards, subview Ctrl+Enter scoping,
Model Dictionary local scale control, hosted-model status copy, and complete sculpt sync.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QListWidgetItem

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import magic_mirror
from reverse_lens import AxisDecoding, HeadDictionaryEntry, ModelDictionaryResult
from tabs.common import MAGIC_MIRROR_STYLE
from tabs.model_viewer_tab import ModelViewerTab
from xray import ConceptXRayResult, NegativeLoRASculptor


@pytest.fixture(scope="session")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    app.setStyleSheet(MAGIC_MIRROR_STYLE)
    return app


def _make_dummy_engine(*, is_hosted: bool = False) -> SimpleNamespace:
    return SimpleNamespace(
        pipe=SimpleNamespace(is_hosted=is_hosted),
        model_id="hosted:pollinations:flux" if is_hosted else "local-test-model",
        sculptor=NegativeLoRASculptor(),
    )


def _make_xray_result() -> ConceptXRayResult:
    scores = np.array([[0.95, 0.20], [0.80, 0.10]], dtype=np.float32)
    return ConceptXRayResult(
        search_word="watermark",
        baseline_word="",
        layer_names=["block_0", "block_1"],
        layer_heads=[2, 2],
        scores_norm=scores.copy(),
        scores_raw=scores.copy(),
        layer_scores=np.array([0.95, 0.80], dtype=np.float32),
        top_regions=[
            {"layer_idx": 0, "layer_name": "block_0", "head_idx": 0, "score": 0.95},
            {"layer_idx": 1, "layer_name": "block_1", "head_idx": 0, "score": 0.80},
        ],
    )


def _make_dict_entry(layer_idx: int = 0, head_idx: int = 1) -> HeadDictionaryEntry:
    ax0 = AxisDecoding(
        axis_idx=0,
        singular_value=2.0,
        energy_fraction=0.65,
        vector=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        pos_words=[("watermark", 0.9), ("logo", 0.8)],
        neg_words=[("clean", -0.7)],
    )
    return HeadDictionaryEntry(
        layer_idx=layer_idx,
        layer_name="block_0",
        head_idx=head_idx,
        total_energy=3.0,
        axes=[ax0],
    )


def _make_dict_result(entry: HeadDictionaryEntry) -> ModelDictionaryResult:
    return ModelDictionaryResult(
        mode="concept_atlas",
        vocab_size=128,
        text_dim=4,
        layer_names=["block_0"],
        layer_heads=[2],
        entries=[entry],
        entry_map={(entry.layer_idx, entry.head_idx): entry},
    )


def test_on_busy_changed_disables_all_interactive_controls_and_guards_handlers(qapp: QApplication) -> None:
    engine = _make_dummy_engine()
    engine.sculptor.set_head_scale(0, 0, 0.4)
    engine.sculptor.attach = MagicMock()
    tab = ModelViewerTab(engine)

    tab._atlas = SimpleNamespace(words=["ocean", "volcano"], weight_energy=np.array([0.8, 0.2]))
    tab.set_xray_2d_result(_make_xray_result())
    entry = _make_dict_entry(0, 1)
    tab.set_dictionary_result(_make_dict_result(entry))

    tab.edit_search.setText("ocean")
    tab.edit_xray_word.setText("watermark")

    guarded_controls = [
        tab.combo_heat_mode,
        tab.edit_search,
        tab.xray_heatmap,
        tab.slider_brush_scale,
        tab.combo_dampen_mode,
        tab.chk_dampen_enabled,
        tab.spin_auto_pct,
        tab.btn_auto_shrink,
        tab.btn_reset_regions,
        tab.list_top_regions,
        tab.combo_dict_mode,
        tab.spin_dict_scale,
    ]

    tab.on_busy_changed(True)
    for w in guarded_controls:
        assert w.isEnabled() is False, f"Expected {w} to be disabled while busy"

    search_calls: list[tuple] = []
    xray_calls: list[tuple] = []
    dict_calls: list[tuple] = []
    shrink_calls: list[tuple] = []
    restore_calls: list[tuple] = []
    sculpt_calls: list[int] = []

    tab.search_heatmap_requested.connect(lambda *a: search_calls.append(a))
    tab.scan_xray_2d_requested.connect(lambda *a: xray_calls.append(a))
    tab.decode_dictionary_requested.connect(lambda *a: dict_calls.append(a))
    tab.shrink_head_requested.connect(lambda *a: shrink_calls.append(a))
    tab.restore_head_requested.connect(lambda *a: restore_calls.append(a))
    tab.sculpt_changed.connect(lambda: sculpt_calls.append(1))

    # Invoke every guarded slot directly while busy
    tab._on_search_submit()
    tab._on_heat_mode_changed()
    tab._on_heatmap_cell_sculpted(0, 1, 0.25)
    tab._on_heatmap_cell_sculpted(0, 0, 1.0)
    tab.combo_dampen_mode.setCurrentIndex(1)
    tab.chk_dampen_enabled.setChecked(False)
    tab._on_dampen_settings_changed()
    tab._on_auto_shrink_clicked()
    tab._on_reset_regions_clicked()
    item = QListWidgetItem("block_0 · H0")
    item.setData(Qt.ItemDataRole.UserRole, (0, 0))
    tab._on_top_region_clicked(item)
    tab._on_dict_shrink_head_clicked()

    # None of the signals should have fired, and sculptor state must be untouched
    assert search_calls == []
    assert xray_calls == []
    assert dict_calls == []
    assert shrink_calls == []
    assert restore_calls == []
    assert sculpt_calls == []
    assert engine.sculptor.head_scales == {(0, 0): 0.4}
    assert engine.sculptor.dampen_mode == "neighbors"
    assert engine.sculptor.dampen_enabled is True
    engine.sculptor.attach.assert_not_called()

    # Returning to idle re-enables all controls
    tab.on_busy_changed(False)
    for w in guarded_controls:
        assert w.isEnabled() is True, f"Expected {w} to be re-enabled when idle"


def test_auto_shrink_routes_through_shrink_signal_without_ui_thread_attach(qapp: QApplication) -> None:
    engine = _make_dummy_engine()
    engine.sculptor.attach = MagicMock()
    tab = ModelViewerTab(engine)
    tab.set_xray_2d_result(_make_xray_result())
    tab.spin_auto_pct.setValue(50)  # top 50% of 4 heads = 2 hottest heads: (0, 0) and (1, 0)
    tab.slider_brush_scale.setValue(25)

    auto_calls: list[tuple[Any, float, float]] = []
    tab.auto_shrink_requested.connect(lambda xr, pct, tgt: auto_calls.append((xr, pct, tgt)))

    tab._on_auto_shrink_clicked()

    assert len(auto_calls) == 1
    assert auto_calls[0][1] == 50.0
    assert auto_calls[0][2] == 0.25
    engine.sculptor.attach.assert_not_called()


def test_window_shrink_and_restore_head_guarded_when_busy(qapp: QApplication) -> None:
    win = magic_mirror.MagicMirrorWindow()
    try:
        win.engine.sculptor.set_head_scale(1, 2, 0.35)
        win._busy = True

        win._on_shrink_head(0, 0, 0.20)
        win._on_restore_head(1, 2)

        assert win.engine.sculptor.head_scales == {(1, 2): 0.35}

        win._busy = False
        win._on_shrink_head(0, 0, 0.20)
        assert win.engine.sculptor.head_scales[(0, 0)] == pytest.approx(0.20)

        win._on_restore_head(1, 2)
        assert (1, 2) not in win.engine.sculptor.head_scales
    finally:
        win.close()


def test_trigger_primary_action_dispatches_per_subview_and_noops_when_busy(qapp: QApplication) -> None:
    engine = _make_dummy_engine()
    tab = ModelViewerTab(engine)
    tab.edit_search.setText("volcano")
    tab.edit_xray_word.setText("watermark")
    tab.edit_xray_base.setText("clean")

    search_calls: list[tuple[str, str]] = []
    xray_calls: list[tuple[str, str]] = []
    dict_calls: list[str] = []

    tab.search_heatmap_requested.connect(lambda q, m: search_calls.append((q, m)))
    tab.scan_xray_2d_requested.connect(lambda w, b: xray_calls.append((w, b)))
    tab.decode_dictionary_requested.connect(dict_calls.append)

    # Index 0: 3D Atlas
    tab._switch_subview(0)
    tab.trigger_primary_action()
    assert search_calls == [("volcano", "combined")]
    assert xray_calls == []
    assert dict_calls == []

    # Index 1: 2D Brain X-Ray
    tab._switch_subview(1)
    tab.trigger_primary_action()
    assert len(search_calls) == 1
    assert xray_calls == [("watermark", "clean")]
    assert dict_calls == []

    # Index 2: Model Dictionary
    tab._switch_subview(2)
    tab.trigger_primary_action()
    assert len(search_calls) == 1
    assert len(xray_calls) == 1
    assert dict_calls == ["concept_atlas"]

    # All three no-op when busy
    tab.on_busy_changed(True)
    for idx in (0, 1, 2):
        tab._switch_subview(idx)
        tab.trigger_primary_action()
    assert len(search_calls) == 1
    assert len(xray_calls) == 1
    assert len(dict_calls) == 1


def test_model_dictionary_scale_control_is_independent_of_xray_brush_slider(qapp: QApplication) -> None:
    engine = _make_dummy_engine()
    tab = ModelViewerTab(engine)
    entry = _make_dict_entry(0, 1)
    tab.set_dictionary_result(_make_dict_result(entry))

    assert tab.spin_dict_scale.value() == pytest.approx(0.20)

    shrink_calls: list[tuple[int, int, float]] = []
    tab.shrink_head_requested.connect(lambda li, hi, sc: shrink_calls.append((li, hi, sc)))

    # Changing 2D Brain X-Ray brush slider must NOT affect Model Dictionary shrink scale
    tab.slider_brush_scale.setValue(85)
    tab._on_dict_shrink_head_clicked()
    assert shrink_calls == [(0, 1, pytest.approx(0.20))]

    # Changing local Dictionary scale control directly drives Shrink Head
    tab.spin_dict_scale.setValue(0.35)
    tab._on_dict_shrink_head_clicked()
    assert shrink_calls[-1] == (0, 1, pytest.approx(0.35))


def test_on_model_loaded_shows_hosted_model_status_copy(qapp: QApplication) -> None:
    # Case 1: Detected via status["capabilities"]["is_hosted"]
    engine_local = _make_dummy_engine(is_hosted=False)
    tab = ModelViewerTab(engine_local)
    tab.on_model_loaded({"capabilities": {"is_hosted": True}})
    txt = tab.lbl_atlas_stats.text().lower()
    assert "local model" in txt
    assert "scanning 3d embedding space" not in txt

    # Case 2: Detected via engine.pipe.is_hosted
    engine_hosted = _make_dummy_engine(is_hosted=True)
    tab_hosted = ModelViewerTab(engine_hosted)
    tab_hosted.on_model_loaded({})
    txt_hosted = tab_hosted.lbl_atlas_stats.text().lower()
    assert "local model" in txt_hosted
    assert "scanning 3d embedding space" not in txt_hosted

    # Case 3: Local model keeps scanning status copy
    tab.on_model_loaded({"capabilities": {"is_hosted": False}})
    assert "scanning 3d embedding space" in tab.lbl_atlas_stats.text().lower()


def test_sync_sculpt_state_updates_dampen_checkbox_and_action_buttons(qapp: QApplication) -> None:
    engine = _make_dummy_engine()
    tab = ModelViewerTab(engine)
    entry = _make_dict_entry(0, 1)
    tab.set_dictionary_result(_make_dict_result(entry))

    sculpt_signals: list[int] = []
    tab.sculpt_changed.connect(lambda: sculpt_signals.append(1))

    # 1) chk_dampen_enabled syncs with signals blocked (no feedback loop)
    engine.sculptor.dampen_enabled = False
    tab.sync_sculpt_state({}, set())
    assert tab.chk_dampen_enabled.isChecked() is False
    assert sculpt_signals == []

    engine.sculptor.dampen_enabled = True
    tab.sync_sculpt_state({}, set())
    assert tab.chk_dampen_enabled.isChecked() is True
    assert sculpt_signals == []

    # 2) Selected word: erase disables btn_erase, undo re-enables btn_erase
    tab.canvas.snippets["watermark"] = ("glimpse", None, None)
    tab._on_selection_changed(
        {
            "kind": "word",
            "word": "watermark",
            "category": "other",
            "heat": 0.9,
            "weight_energy": 0.7,
            "erased": False,
            "is_demo": False,
        }
    )
    assert tab.btn_erase.isEnabled() is True

    tab.sync_sculpt_state({}, {"watermark"})
    assert tab._selected_info["erased"] is True
    assert tab.btn_erase.isEnabled() is False

    # Undo erase
    tab.sync_sculpt_state({}, set())
    assert tab._selected_info["erased"] is False
    assert tab.btn_erase.isEnabled() is True

    # 3) Selected head: shrink updates btn_fade_head / btn_restore_head, restore/undo flips them back
    tab._on_selection_changed(
        {
            "kind": "head",
            "layer_idx": 0,
            "head_idx": 1,
            "total_layers": 4,
            "scale": 1.0,
            "heat": 0.8,
            "entry": entry,
            "short_words": "watermark, logo",
            "is_demo": False,
        }
    )
    assert tab.btn_fade_head.isEnabled() is True
    assert tab.btn_restore_head.isEnabled() is False

    # Shrink to 0.20 (<= 0.25 -> fade hidden/disabled, restore visible/enabled)
    tab.sync_sculpt_state({(0, 1): 0.20}, set())
    assert tab._selected_info["scale"] == pytest.approx(0.20)
    assert tab.btn_fade_head.isEnabled() is False
    assert tab.btn_fade_head.isHidden() is True
    assert tab.btn_restore_head.isEnabled() is True
    assert tab.btn_restore_head.isHidden() is False

    # Restore / undo back to 1.0
    tab.sync_sculpt_state({}, set())
    assert tab._selected_info["scale"] == pytest.approx(1.0)
    assert tab.btn_fade_head.isEnabled() is True
    assert tab.btn_fade_head.isHidden() is False
    assert tab.btn_restore_head.isEnabled() is False
    assert tab.btn_restore_head.isHidden() is True
