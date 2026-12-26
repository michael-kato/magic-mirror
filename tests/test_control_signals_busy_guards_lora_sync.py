"""Regression tests for control signal wiring, busy guards, model-reset states, and LoRA metadata sync."""
from __future__ import annotations

import ast
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
import torch
from PySide6.QtWidgets import QApplication
from safetensors.torch import save_file as save_safetensors

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import magic_mirror
from native_runtime.cosmos_dit import CosmosImageDiT
from reverse_lens import AxisDecoding, HeadDictionaryEntry, ModelDictionaryResult
from tabs.common import MAGIC_MIRROR_STYLE
from tabs.model_viewer_tab import ModelViewerTab
from tabs.sculpt_tab import SculptTab
from xray import NegativeLoRASculptor, SuppressionRule, discover_cross_attn_layers


@pytest.fixture(scope="session")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    app.setStyleSheet(MAGIC_MIRROR_STYLE)
    return app


def _make_dummy_engine() -> SimpleNamespace:
    return SimpleNamespace(
        pipe=object(),
        model_id="test-model",
        sculptor=NegativeLoRASculptor(),
    )


def _make_dict_entry(layer_idx: int = 0, head_idx: int = 0) -> HeadDictionaryEntry:
    ax0 = AxisDecoding(
        axis_idx=0,
        singular_value=2.0,
        energy_fraction=0.6,
        vector=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        pos_words=[("watermark", 0.9), ("text", 0.8)],
        neg_words=[("clean", -0.7)],
    )
    ax1 = AxisDecoding(
        axis_idx=1,
        singular_value=1.0,
        energy_fraction=0.4,
        vector=np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32),
        pos_words=[],
        neg_words=[("blur", -0.5)],
    )
    return HeadDictionaryEntry(
        layer_idx=layer_idx,
        layer_name="block_0",
        head_idx=head_idx,
        total_energy=3.0,
        axes=[ax0, ax1],
    )


def _make_dict_result(entry: HeadDictionaryEntry) -> ModelDictionaryResult:
    return ModelDictionaryResult(
        mode="concept_atlas",
        vocab_size=100,
        text_dim=4,
        layer_names=["block_0"],
        layer_heads=[2],
        entries=[entry],
        entry_map={(entry.layer_idx, entry.head_idx): entry},
    )


def test_chk_auto_resolve_toggle_triggers_resolve_visible(qapp: QApplication) -> None:
    engine = _make_dummy_engine()
    tab = ModelViewerTab(engine)
    tab._atlas = SimpleNamespace(words=["dog", "cat"])
    tab.canvas.view_mode = "embeddings"
    sample_items = [{"key": "dog", "prompt": "dog", "blend": None}]
    tab.canvas.get_visible_unresolved_nodes = MagicMock(return_value=sample_items)

    emitted: list[tuple[object, str, bool]] = []
    tab.resolve_snippets_requested.connect(lambda items, tier, is_bg: emitted.append((items, tier, is_bg)))

    # Checking while idle with atlas loaded in non-layers mode emits immediately
    tab.chk_auto_resolve.setChecked(True)
    assert len(emitted) == 1
    assert emitted[0] == (sample_items, "glimpse", True)

    # Unchecking does not emit
    tab.chk_auto_resolve.setChecked(False)
    assert len(emitted) == 1

    # Busy blocks immediate resolve on toggle
    tab.on_busy_changed(True)
    tab.chk_auto_resolve.setChecked(True)
    assert len(emitted) == 1
    tab.chk_auto_resolve.setChecked(False)
    tab.on_busy_changed(False)

    # Layers mode blocks immediate resolve on toggle
    tab.canvas.view_mode = "layers"
    tab.chk_auto_resolve.setChecked(True)
    assert len(emitted) == 1
    tab.chk_auto_resolve.setChecked(False)
    tab.canvas.view_mode = "embeddings"

    # Missing atlas blocks immediate resolve on toggle
    tab._atlas = None
    tab.chk_auto_resolve.setChecked(True)
    assert len(emitted) == 1


def test_model_viewer_busy_guards_disable_buttons_and_block_mutations(qapp: QApplication) -> None:
    engine = _make_dummy_engine()
    tab = ModelViewerTab(engine)
    entry = _make_dict_entry(0, 1)
    dict_res = _make_dict_result(entry)
    tab.set_dictionary_result(dict_res)

    # Select a non-erased word (pre-cached snippet so selection doesn't auto-emit resolve)
    tab.canvas.snippets["watermark"] = ("glimpse", None, None)
    tab._on_selection_changed(
        {
            "kind": "word",
            "word": "watermark",
            "category": "other",
            "heat": 0.8,
            "weight_energy": 0.7,
            "erased": False,
            "is_demo": False,
        }
    )

    assert tab.btn_erase.isEnabled() is True
    assert tab.btn_resolve_one.isEnabled() is True
    assert tab.btn_refine_crisp.isEnabled() is True
    assert tab.btn_dict_shrink_head.isEnabled() is True
    assert tab._dict_axis_widgets[0]["btn_raw"].isEnabled() is True
    assert tab._dict_axis_widgets[0]["btn_words"].isEnabled() is True
    assert tab._dict_axis_widgets[1]["btn_raw"].isEnabled() is True
    assert tab._dict_axis_widgets[1]["btn_words"].isEnabled() is False

    # Transition to busy: all mutating / resolve controls disabled
    tab.on_busy_changed(True)
    assert tab.btn_erase.isEnabled() is False
    assert tab.btn_resolve_one.isEnabled() is False
    assert tab.btn_refine_crisp.isEnabled() is False
    assert tab.btn_dict_shrink_head.isEnabled() is False
    for aw in tab._dict_axis_widgets:
        assert aw["btn_raw"].isEnabled() is False
        assert aw["btn_words"].isEnabled() is False

    # Direct slot invocation while busy must not emit
    erase_calls: list[str] = []
    carve_calls: list[tuple] = []
    shrink_calls: list[tuple] = []
    tab.erase_word_requested.connect(erase_calls.append)
    tab.carve_axis_requested.connect(lambda *args: carve_calls.append(args))
    tab.shrink_head_requested.connect(lambda *args: shrink_calls.append(args))

    tab._on_erase_clicked()
    tab._on_dict_shrink_head_clicked()
    assert erase_calls == []
    assert carve_calls == []
    assert shrink_calls == []

    # Returning to idle re-enables controls
    tab.on_busy_changed(False)
    assert tab.btn_erase.isEnabled() is True
    assert tab.btn_resolve_one.isEnabled() is True
    assert tab.btn_refine_crisp.isEnabled() is True
    assert tab.btn_dict_shrink_head.isEnabled() is True
    assert tab._dict_axis_widgets[0]["btn_raw"].isEnabled() is True
    assert tab._dict_axis_widgets[0]["btn_words"].isEnabled() is True


def test_model_viewer_on_model_loaded_resets_buttons_and_hides_head_controls(qapp: QApplication) -> None:
    engine = _make_dummy_engine()
    tab = ModelViewerTab(engine)
    entry = _make_dict_entry(0, 0)
    dict_res = _make_dict_result(entry)
    tab.set_dictionary_result(dict_res)

    tab._on_selection_changed(
        {
            "kind": "head",
            "layer_idx": 0,
            "head_idx": 0,
            "total_layers": 4,
            "scale": 0.5,
            "heat": 0.9,
            "entry": entry,
            "short_words": "watermark, text",
            "is_demo": False,
        }
    )
    assert tab.btn_fade_head.isHidden() is False
    assert tab.btn_restore_head.isHidden() is False
    assert tab.btn_erase.isEnabled() is True
    assert tab.btn_send_img.isEnabled() is True
    assert tab.btn_send_vid.isEnabled() is True
    assert tab.btn_dict_shrink_head.isEnabled() is True

    tab.on_model_loaded({})

    for btn in (
        tab.btn_resolve_one,
        tab.btn_refine_crisp,
        tab.btn_send_img,
        tab.btn_send_vid,
        tab.btn_erase,
        tab.btn_fade_head,
        tab.btn_restore_head,
        tab.btn_dict_shrink_head,
        tab.btn_resolve_visible,
    ):
        assert btn.isEnabled() is False
    for aw in tab._dict_axis_widgets:
        assert aw["btn_raw"].isEnabled() is False
        assert aw["btn_words"].isEnabled() is False
    assert tab.btn_fade_head.isHidden() is True
    assert tab.btn_restore_head.isHidden() is True


def test_sculpt_tab_busy_guards_disable_reset_heads_and_compare(qapp: QApplication) -> None:
    engine = _make_dummy_engine()
    engine.sculptor.set_head_scale(1, 2, 0.25)
    tab = SculptTab(engine)

    tab.on_busy_changed(True)
    assert tab.btn_reset_heads.isEnabled() is False
    assert tab.btn_compare.isEnabled() is False

    # Guard prevents resetting heads while busy
    tab._on_reset_heads()
    assert (1, 2) in engine.sculptor.head_scales

    tab.on_busy_changed(False)
    assert tab.btn_reset_heads.isEnabled() is True
    assert tab.btn_compare.isEnabled() is True

    tab._on_reset_heads()
    assert engine.sculptor.head_scales == {}


def test_window_erase_and_carve_blocked_when_busy(qapp: QApplication) -> None:
    win = magic_mirror.MagicMirrorWindow()
    try:
        win._busy = True
        win._show_toast = MagicMock()
        win._start_rebuild_lora = MagicMock()

        win._on_erase_word("watermark")
        win._on_carve_axis(0, 1, "axis label", [1.0, 0.0, 0.0])

        assert win.engine.sculptor.rules == []
        win._show_toast.assert_not_called()
        win._start_rebuild_lora.assert_not_called()
    finally:
        win.close()


def _make_cosmos_pipe(num_blocks: int = 4) -> SimpleNamespace:
    dit = CosmosImageDiT(
        in_channels=16,
        out_channels=16,
        model_channels=32,
        num_blocks=num_blocks,
        num_heads=2,
        crossattn_emb_channels=16,
        adaln_lora_dim=16,
        concat_padding_mask=True,
    )
    return SimpleNamespace(transformer=dit)


def test_load_lora_restores_metadata_and_clears_when_absent(tmp_path: Path) -> None:
    pipe = _make_cosmos_pipe(num_blocks=4)
    layers = discover_cross_attn_layers(pipe)
    layer = layers[0]
    d_out, d_in = layer.to_v.weight.shape

    src = NegativeLoRASculptor()
    src.attach(pipe)
    src.lora_weights[layer.to_v_path] = (
        torch.ones((2, d_in), dtype=torch.float32) * 0.05,
        torch.ones((d_out, 2), dtype=torch.float32) * 0.05,
    )
    src.rules = [
        SuppressionRule(erase="watermark", target="clean", preserve="face", strength=0.8, rank=4, label="watermark"),
        SuppressionRule(
            erase="",
            axis_vector=[0.5, -0.5, 0.0, 0.0],
            target_layers=[1],
            strength=1.1,
            rank=8,
            label="Axis B1",
        ),
    ]
    src.dampen_mode = "zero"
    src.set_head_scale(1, 0, 0.25)
    src.set_head_scale(2, 1, 0.4)
    src.global_lora_scale = 0.75

    out_path = src.save_lora(tmp_path / "saved_neg.safetensors", model_id="cosmos-test")

    # Reload into a sculptor that has stale state
    dst = NegativeLoRASculptor()
    dst.rules = [SuppressionRule(erase="stale")]
    dst.set_head_scale(0, 0, 0.1)
    dst.dampen_mode = "neighbors"

    info = dst.load_lora(out_path, pipe)
    assert info["loaded_modules"] >= 1
    assert dst.global_lora_scale == 1.0
    assert dst.lora_enabled is True
    assert dst.dampen_mode == "zero"
    assert len(dst.rules) == 2
    assert dst.rules[0].erase == "watermark"
    assert dst.rules[0].target == "clean"
    assert dst.rules[0].preserve == "face"
    assert dst.rules[1].axis_vector == [0.5, -0.5, 0.0, 0.0]
    assert dst.rules[1].target_layers == [1]
    assert dst.head_scales == {(1, 0): 0.25, (2, 1): 0.4}

    # Loading a .safetensors file without Magic Mirror metadata clears prior rules & head scales safely
    plain_path = tmp_path / "plain.safetensors"
    save_safetensors(
        {
            f"{layer.to_v_path}.lora_A.weight": torch.ones((2, d_in), dtype=torch.float32) * 0.01,
            f"{layer.to_v_path}.lora_B.weight": torch.ones((d_out, 2), dtype=torch.float32) * 0.01,
        },
        str(plain_path),
    )
    dst.load_lora(plain_path, pipe)
    assert dst.rules == []
    assert dst.head_scales == {}
    assert dst.global_lora_scale == 1.0


def test_on_lora_loaded_syncs_sculpt_and_model_viewer_tabs(qapp: QApplication) -> None:
    win = magic_mirror.MagicMirrorWindow()
    try:
        sc = win.engine.sculptor
        sc.rules = [SuppressionRule(erase="watermark", label="watermark")]
        sc.dampen_mode = "zero"
        sc.set_head_scale(0, 1, 0.3)

        win._on_lora_loaded({"loaded_modules": 2})

        assert win.sculpt_tab.list_rules.count() == 1
        assert "watermark" in win.sculpt_tab.list_rules.item(0).text()
        assert win.sculpt_tab.list_heads.count() == 1
        assert "30%" in win.sculpt_tab.list_heads.item(0).text()
        assert "1 head(s) shrunk (Zero, active)" == win.viewer_tab.lbl_shrunk_summary.text()
        assert win.viewer_tab.combo_dampen_mode.currentData() == "zero"
    finally:
        win.close()


def test_static_ast_verification_checks() -> None:
    viewer_src = (ROOT / "tabs" / "model_viewer_tab.py").read_text(encoding="utf-8")
    viewer_tree = ast.parse(viewer_src)

    # 1) chk_auto_resolve has a signal connection
    auto_resolve_connected = any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "connect"
        and isinstance(node.func.value, ast.Attribute)
        and node.func.value.attr in ("toggled", "stateChanged")
        and isinstance(node.func.value.value, ast.Attribute)
        and node.func.value.value.attr == "chk_auto_resolve"
        for node in ast.walk(viewer_tree)
    )
    assert auto_resolve_connected is True

    # 2) on_busy_changed updates btn_erase (directly or via _sync_action_button_states) and _on_erase_clicked guards _busy
    methods = {
        node.name: node
        for node in ast.walk(viewer_tree)
        if isinstance(node, ast.FunctionDef)
    }
    on_busy_calls_sync = any(
        isinstance(n, ast.Attribute) and n.attr == "_sync_action_button_states"
        for n in ast.walk(methods["on_busy_changed"])
    )
    sync_sets_btn_erase = any(
        isinstance(n, ast.Attribute) and n.attr == "btn_erase"
        for n in ast.walk(methods["_sync_action_button_states"])
    )
    erase_checks_busy = any(
        isinstance(n, ast.Attribute) and n.attr == "_busy"
        for n in ast.walk(methods["_on_erase_clicked"])
    )
    assert on_busy_calls_sync and sync_sets_btn_erase and erase_checks_busy

    # 3) xray.load_lora uses safe_open and reads metadata()
    xray_src = (ROOT / "xray.py").read_text(encoding="utf-8")
    xray_tree = ast.parse(xray_src)
    load_lora_fn = next(
        node for node in ast.walk(xray_tree) if isinstance(node, ast.FunctionDef) and node.name == "load_lora"
    )
    uses_safe_open = any(
        isinstance(n, ast.Attribute) and n.attr == "safe_open"
        for n in ast.walk(load_lora_fn)
    )
    reads_metadata = any(
        isinstance(n, ast.Attribute) and n.attr == "metadata"
        for n in ast.walk(load_lora_fn)
    )
    assert uses_safe_open and reads_metadata


def test_sculpt_tab_save_preflight_guards_no_model_and_no_exportable_state(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PySide6.QtWidgets import QFileDialog
    from error_recovery import RecoveryInfo

    dlg_mock = MagicMock(return_value=("/tmp/should_not_open.safetensors", ""))
    monkeypatch.setattr(QFileDialog, "getSaveFileName", dlg_mock)

    # 1) No loaded model -> emits model_missing recovery, does not open dialog or emit save_lora_requested
    eng_no_model = SimpleNamespace(pipe=None, model_id="test-model", sculptor=NegativeLoRASculptor())
    eng_no_model.sculptor.rules = [SuppressionRule(erase="watermark", label="watermark")]
    tab_no_model = SculptTab(eng_no_model)
    saved: list[str] = []
    recoveries: list[RecoveryInfo] = []
    tab_no_model.save_lora_requested.connect(saved.append)
    tab_no_model.recovery_requested.connect(lambda info, _cb: recoveries.append(info))

    tab_no_model._on_save_clicked()
    dlg_mock.assert_not_called()
    assert saved == []
    assert len(recoveries) == 1
    assert recoveries[0].category == "model_missing"
    assert recoveries[0].operation == "save_lora"

    # 2) Loaded model, but no active rules, lora_weights, or shrunk head_scales
    eng_empty = _make_dummy_engine()
    eng_empty.sculptor.rules = [SuppressionRule(erase="watermark", enabled=False)]
    eng_empty.sculptor.head_scales = {(0, 0): 1.0}
    tab_empty = SculptTab(eng_empty)
    saved_empty: list[str] = []
    recoveries_empty: list[RecoveryInfo] = []
    tab_empty.save_lora_requested.connect(saved_empty.append)
    tab_empty.recovery_requested.connect(lambda info, _cb: recoveries_empty.append(info))

    tab_empty._on_save_clicked()
    dlg_mock.assert_not_called()
    assert saved_empty == []
    assert len(recoveries_empty) == 1
    assert recoveries_empty[0].category == "lora"
    assert recoveries_empty[0].operation == "save_lora"


def test_sculpt_tab_remove_and_clear_rules_preflight_guards(qapp: QApplication) -> None:
    # 1) No loaded model: removing/clearing rules updates list without emitting rebuild_requested or recovery
    eng = SimpleNamespace(pipe=None, model_id="test-model", sculptor=NegativeLoRASculptor())
    eng.sculptor.rules = [
        SuppressionRule(erase="watermark", label="watermark"),
        SuppressionRule(erase="blurry", label="blurry"),
    ]
    tab = SculptTab(eng)
    rebuilds: list[bool] = []
    changed: list[bool] = []
    recoveries: list[object] = []
    tab.rebuild_requested.connect(lambda: rebuilds.append(True))
    tab.sculpt_changed.connect(lambda: changed.append(True))
    tab.recovery_requested.connect(lambda info, _cb: recoveries.append(info))

    tab.list_rules.setCurrentRow(0)
    tab._on_remove_selected()
    assert len(eng.sculptor.rules) == 1
    assert rebuilds == []
    assert recoveries == []
    assert len(changed) == 1

    tab._on_clear_rules()
    assert eng.sculptor.rules == []
    assert rebuilds == []
    assert recoveries == []
    assert len(changed) == 2

    # 2) Loaded model with empty rules: neither remove nor clear emits rebuild_requested
    eng.pipe = object()
    tab._on_remove_selected()
    tab._on_clear_rules()
    assert rebuilds == []

    # 3) Loaded model with active rules: remove and clear DO emit rebuild_requested
    eng.sculptor.rules = [
        SuppressionRule(erase="watermark", label="watermark"),
        SuppressionRule(erase="text", label="text"),
    ]
    tab.refresh_view()
    tab.list_rules.setCurrentRow(0)
    tab._on_remove_selected()
    assert len(rebuilds) == 1

    tab._on_clear_rules()
    assert len(rebuilds) == 2


def test_mirror_worker_load_lora_rejects_hosted_model(qapp: QApplication) -> None:
    from error_recovery import RecoveryInfo

    hosted_pipe = SimpleNamespace(is_hosted=True)
    sculptor = MagicMock()
    eng = SimpleNamespace(pipe=hosted_pipe, model_id="hosted:pollinations:flux", device="cpu", sculptor=sculptor)
    worker = magic_mirror.MirrorWorker(eng, MagicMock())

    errors: list[RecoveryInfo] = []
    done: list[bool] = []
    worker.error.connect(errors.append)
    worker.busy_done.connect(lambda: done.append(True))

    worker.load_lora("/tmp/test_neg.safetensors")

    sculptor.load_lora.assert_not_called()
    assert len(done) == 1
    assert len(errors) == 1
    assert errors[0].operation == "load_lora"
    assert "Negative Sculpt inspects local model weights" in errors[0].details
    assert "cannot run on a remote hosted model" in errors[0].details

