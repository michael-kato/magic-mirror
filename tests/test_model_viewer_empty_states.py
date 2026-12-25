"""Headless Qt tests for unified Model Viewer empty states, 3D Demo Preview pill, and auto-load."""
from __future__ import annotations

import importlib.util
import os
import sys
import types
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest


def _install_optional_ml_stubs() -> None:
    if "torch" not in sys.modules and importlib.util.find_spec("torch") is None:
        torch_stub = types.ModuleType("torch")
        torch_stub.cuda = types.SimpleNamespace(
            is_available=lambda: False,
            set_per_process_memory_fraction=lambda *_a, **_kw: None,
            empty_cache=lambda: None,
            mem_get_info=lambda *_a, **_kw: (0, 0),
        )
        torch_stub.backends = types.SimpleNamespace(
            cuda=types.SimpleNamespace(matmul=types.SimpleNamespace(allow_tf32=False)),
            cudnn=types.SimpleNamespace(allow_tf32=False, benchmark=False),
        )
        torch_stub.set_float32_matmul_precision = lambda *_a, **_kw: None
        torch_stub.no_grad = lambda: (lambda fn: fn)
        torch_stub.inference_mode = lambda: (lambda fn: fn)
        torch_stub.Tensor = object
        torch_stub.dtype = object
        torch_stub.float16 = "float16"
        torch_stub.bfloat16 = "bfloat16"
        torch_stub.float32 = "float32"
        torch_stub.device = lambda d="cpu": d
        torch_stub.__version__ = "2.8.0-stub"
        torch_stub.version = types.SimpleNamespace(hip=None)
        torch_stub.zeros = lambda shape, dtype=None: np.zeros(shape, dtype=np.float32)

        class _NNStub(types.ModuleType):
            def __getattr__(self, name: str) -> Any:
                if name.startswith("__") and name.endswith("__"):
                    raise AttributeError(name)
                return object

        nn_stub = _NNStub("torch.nn")
        f_stub = types.ModuleType("torch.nn.functional")
        nn_stub.functional = f_stub
        torch_stub.nn = nn_stub
        sys.modules["torch"] = torch_stub
        sys.modules["torch.nn"] = nn_stub
        sys.modules["torch.nn.functional"] = f_stub

    class _AnyAttrModule(types.ModuleType):
        def __getattr__(self, name: str) -> Any:
            if name.startswith("__") and name.endswith("__"):
                raise AttributeError(name)
            return object

    for mod_name in ("diffusers", "transformers", "huggingface_hub", "accelerate", "ftfy"):
        if mod_name not in sys.modules and importlib.util.find_spec(mod_name) is None:
            mod = _AnyAttrModule(mod_name)
            if mod_name == "huggingface_hub":
                mod.hf_hub_url = lambda repo_id="", filename="", **_kw: (
                    f"https://huggingface.co/{repo_id}/resolve/main/{filename}"
                )
            sys.modules[mod_name] = mod

    if "safetensors" not in sys.modules and importlib.util.find_spec("safetensors") is None:
        st_mod = types.ModuleType("safetensors")
        st_torch = types.ModuleType("safetensors.torch")
        st_torch.load_file = lambda *_a, **_kw: {}
        st_torch.save_file = lambda *_a, **_kw: None
        st_mod.torch = st_torch
        sys.modules["safetensors"] = st_mod
        sys.modules["safetensors.torch"] = st_torch


_install_optional_ml_stubs()

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication

import magic_mirror
from model_atlas import EmbeddingAtlas
from reverse_lens import AxisDecoding, HeadDictionaryEntry, ModelDictionaryResult
from tabs.common import MAGIC_MIRROR_STYLE
from tabs.widgets import EmptyStateOverlay
from xray import ConceptXRayResult


@pytest.fixture(scope="session")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    app.setStyleSheet(MAGIC_MIRROR_STYLE)
    return app


def _flush_events(qapp: QApplication, rounds: int = 4) -> None:
    for _ in range(rounds):
        qapp.sendPostedEvents()
        qapp.processEvents()


@pytest.fixture()
def window(qapp: QApplication):
    win = magic_mirror.MagicMirrorWindow()
    win.resize(1280, 800)
    win.show()
    win.switch_to_tab("model_viewer")
    _flush_events(qapp)
    yield win
    win.close()
    _flush_events(qapp)


def _make_fake_atlas() -> EmbeddingAtlas:
    words = ["ocean", "forest", "aurora", "neon"]
    return EmbeddingAtlas(
        model_key="fake-model",
        words=words,
        categories=["nature", "nature", "light", "light"],
        embeddings=np.eye(4, dtype=np.float32),
        raw_mean=np.zeros((1, 4), dtype=np.float32),
        weight_energy=np.array([0.8, 0.6, 0.9, 0.5], dtype=np.float32),
        global_coords=np.array(
            [[0.1, 0.2, 0.3], [-0.4, 0.1, 0.2], [0.2, -0.3, 0.1], [0.0, 0.4, -0.2]],
            dtype=np.float32,
        ),
        pca_basis=np.zeros((4, 3), dtype=np.float32),
        pca_scales=np.ones(3, dtype=np.float32),
    )


def _make_fake_dict_result() -> ModelDictionaryResult:
    ax = AxisDecoding(
        axis_idx=0,
        singular_value=1.5,
        energy_fraction=0.65,
        pos_words=[("ocean", 0.92), ("water", 0.85)],
        neg_words=[("desert", -0.71)],
        vector=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
    )
    entry = HeadDictionaryEntry(
        layer_idx=0,
        layer_name="down_blocks.0.attn2",
        head_idx=0,
        total_energy=2.3,
        axes=[ax],
    )
    return ModelDictionaryResult(
        mode="concept_atlas",
        vocab_size=4,
        text_dim=4,
        layer_names=["down_blocks.0.attn2"],
        layer_heads=[4],
        entries=[entry],
        entry_map={(0, 0): entry},
    )


def _make_fake_xray_result() -> ConceptXRayResult:
    return ConceptXRayResult(
        search_word="watermark",
        baseline_word="",
        layer_names=["down_blocks.0.attn2", "mid_block.attn2"],
        layer_heads=[4, 4],
        scores_raw=np.array([[0.8, 0.3, 0.1, 0.2], [0.4, 0.9, 0.2, 0.1]], dtype=np.float32),
        scores_norm=np.array([[0.85, 0.3, 0.1, 0.2], [0.4, 1.0, 0.2, 0.1]], dtype=np.float32),
        layer_scores=np.array([0.85, 1.0], dtype=np.float32),
        top_regions=[
            {"layer_idx": 1, "head_idx": 1, "layer_name": "mid_block.attn2", "score": 1.0},
            {"layer_idx": 0, "head_idx": 0, "layer_name": "down_blocks.0.attn2", "score": 0.85},
        ],
    )


# ---------------------------------------------------------------------------
# 1. Reusable EmptyStateOverlay Widget
# ---------------------------------------------------------------------------


def test_empty_state_overlay_renders_and_emits_action(qapp: QApplication) -> None:
    ov = EmptyStateOverlay(
        badge="READY TO SCAN",
        title="2D Brain X-Ray",
        body="Inspect cross-attention heads.",
        action_text="Scan X-Ray",
        hint="L-drag shrinks heads.",
    )
    ov.resize(480, 320)
    ov.show()
    _flush_events(qapp)

    assert ov.lbl_badge.text() == "READY TO SCAN"
    assert ov.lbl_title.text() == "2D Brain X-Ray"
    assert ov.lbl_body.text() == "Inspect cross-attention heads."
    assert ov.btn_action.text() == "Scan X-Ray"
    assert ov.lbl_hint.text() == "L-drag shrinks heads."
    assert ov.lbl_hint.isVisible()

    clicks: list[bool] = []
    ov.action_clicked.connect(lambda: clicks.append(True))
    ov.btn_action.click()
    assert clicks == [True]

    ov.set_action_enabled(False)
    assert not ov.btn_action.isEnabled()
    ov.close()


# ---------------------------------------------------------------------------
# 2. 3D Demo Preview Pill, Pointer Pass-Through, and Inspector Badge
# ---------------------------------------------------------------------------


def test_3d_demo_pill_visible_in_all_modes_and_inspector_defaults_to_demo_preview(
    window: magic_mirror.MagicMirrorWindow, qapp: QApplication
) -> None:
    vt = window.viewer_tab

    # Embedding Space (default)
    assert vt.demo_pill.isVisible()
    assert vt.lbl_demo_badge.text() == "DEMO PREVIEW"
    assert vt.btn_demo_scan.text() == "Scan Model"
    assert vt.lbl_tier_badge.text() == "Demo Preview"
    assert vt.lbl_tier_badge.property("demo") is True

    # Pill is compact and does not cover the full 3D canvas
    assert vt.demo_pill.width() < vt.canvas.width()
    assert vt.demo_pill.height() < 80

    # Pointer event outside pill goes directly to Embedding3DCanvas (orbit drag works)
    outside_pt = QPoint(vt.canvas.width() // 2, vt.canvas.height() // 2)
    assert not vt.demo_pill.geometry().contains(outside_pt)
    assert vt.canvas.childAt(outside_pt) is None
    yaw_before = vt.canvas.yaw
    press = QMouseEvent(
        QMouseEvent.Type.MouseButtonPress,
        QPointF(outside_pt),
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    move = QMouseEvent(
        QMouseEvent.Type.MouseMove,
        QPointF(outside_pt.x() + 40, outside_pt.y()),
        Qt.MouseButton.NoButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    release = QMouseEvent(
        QMouseEvent.Type.MouseButtonRelease,
        QPointF(outside_pt.x() + 40, outside_pt.y()),
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
    )
    QApplication.sendEvent(vt.canvas, press)
    QApplication.sendEvent(vt.canvas, move)
    QApplication.sendEvent(vt.canvas, release)
    assert vt.canvas.yaw != yaw_before

    # Neighborhood mode also shows Demo Preview pill
    vt._switch_mode("neighborhood")
    _flush_events(qapp)
    assert vt.demo_pill.isVisible()
    assert vt.lbl_tier_badge.text() == "Demo Preview"

    # 3D Layers mode also shows Demo Preview pill with layers copy
    vt._switch_mode("layers")
    _flush_events(qapp)
    assert vt.demo_pill.isVisible()
    assert "layers" in vt.lbl_demo_text.text().lower()
    assert vt.lbl_tier_badge.text() == "Demo Preview"


def test_3d_demo_pill_hides_when_results_populate_and_restores_on_model_loaded(
    window: magic_mirror.MagicMirrorWindow, qapp: QApplication
) -> None:
    vt = window.viewer_tab
    atlas = _make_fake_atlas()
    dict_res = _make_fake_dict_result()
    xray_res = _make_fake_xray_result()

    # Populating Embedding Space hides the demo pill and updates inspector badge
    vt.set_scan_results(atlas, None, None, {}, {}, set())
    _flush_events(qapp)
    assert not vt.demo_pill.isVisible()
    assert vt.lbl_tier_badge.text() == "No Preview"
    assert vt.lbl_tier_badge.property("demo") is False

    # Switching to 3D Layers with no dict_res or xray_res shows demo pill again
    vt._switch_mode("layers")
    _flush_events(qapp)
    assert vt.demo_pill.isVisible()
    assert vt.lbl_tier_badge.text() == "Demo Preview"

    # Populating X-Ray hides demo pill in 3D Layers
    vt.set_xray_2d_result(xray_res)
    _flush_events(qapp)
    assert not vt.demo_pill.isVisible()

    # Loading a new model clears stale results and restores Demo Preview pill in both modes
    vt.on_model_loaded({"model_id": "new-model"})
    _flush_events(qapp)
    assert vt.demo_pill.isVisible()
    assert vt.lbl_tier_badge.text() == "Demo Preview"
    vt._switch_mode("embedding")
    _flush_events(qapp)
    assert vt.demo_pill.isVisible()
    assert vt.lbl_tier_badge.text() == "Demo Preview"

    # Populating dictionary alone hides pill in 3D Layers while keeping it in Embedding Space
    vt.set_dictionary_result(dict_res)
    _flush_events(qapp)
    assert vt.demo_pill.isVisible()  # still in embedding mode (atlas is None)
    vt._switch_mode("layers")
    _flush_events(qapp)
    assert not vt.demo_pill.isVisible()  # layers mode now has real dict_res


# ---------------------------------------------------------------------------
# 3. Unified EmptyStateOverlay for 2D Brain X-Ray and Model Dictionary
# ---------------------------------------------------------------------------


def test_xray_and_dictionary_show_empty_overlays_then_switch_when_populated(
    window: magic_mirror.MagicMirrorWindow, qapp: QApplication
) -> None:
    vt = window.viewer_tab

    # 2D Brain X-Ray starts on EmptyStateOverlay
    vt._switch_subview(1)
    _flush_events(qapp)
    assert vt.xray_view_stack.currentWidget() is vt.xray_empty_overlay
    assert vt.xray_empty_overlay.btn_action.text() == "Scan X-Ray"

    # Populating X-Ray switches to scrollable heatmap
    vt.set_xray_2d_result(_make_fake_xray_result())
    _flush_events(qapp)
    assert vt.xray_view_stack.currentWidget() is vt.xray_scroll

    # Model Dictionary starts on EmptyStateOverlay
    vt._switch_subview(2)
    _flush_events(qapp)
    assert vt.dict_list_stack.currentWidget() is vt.dict_empty_overlay
    assert vt.dict_empty_overlay.btn_action.text() == "Decode Model"

    # Populating Model Dictionary switches to populated list_dict_heads
    vt.set_dictionary_result(_make_fake_dict_result())
    _flush_events(qapp)
    assert vt.dict_list_stack.currentWidget() is vt.list_dict_heads
    assert vt.list_dict_heads.count() == 1

    # on_model_loaded restores both empty overlays
    vt.on_model_loaded({"model_id": "another-model"})
    _flush_events(qapp)
    assert vt.xray_view_stack.currentWidget() is vt.xray_empty_overlay
    assert vt.dict_list_stack.currentWidget() is vt.dict_empty_overlay


# ---------------------------------------------------------------------------
# 4. Shared _ensure_model_loaded Auto-Load, RecoveryBanner, & Callback Cleanup
# ---------------------------------------------------------------------------


def test_xray_and_dict_auto_load_selected_model_and_run_scan(
    window: magic_mirror.MagicMirrorWindow, qapp: QApplication
) -> None:
    window.engine.pipe = None
    window.image_tab.selected_model_id = MagicMock(return_value="/models/fake-sdxl.safetensors")
    window.video_tab.selected_model_id = MagicMock(return_value="")
    window._preflight_or_notify = MagicMock(return_value=True)

    load_calls: list[tuple[Any, ...]] = []
    xray_calls: list[tuple[str, str]] = []
    dict_calls: list[str] = []
    window.sig_load.disconnect()
    window.sig_scan_xray_2d.disconnect()
    window.sig_decode_dictionary.disconnect()
    window.sig_load.connect(lambda *args: load_calls.append(args))
    window.sig_scan_xray_2d.connect(lambda w, b: xray_calls.append((w, b)))
    window.sig_decode_dictionary.connect(lambda m: dict_calls.append(m))

    # 1) Click Scan X-Ray from EmptyStateOverlay with concept word entered -> auto-loads model
    vt = window.viewer_tab
    vt._switch_subview(1)
    vt.edit_xray_word.setText("watermark")
    vt.xray_empty_overlay.btn_action.click()
    _flush_events(qapp)

    assert len(load_calls) == 1
    assert load_calls[0][0] == "/models/fake-sdxl.safetensors"
    assert window._pending_post_load_cb is not None
    assert xray_calls == []

    # Simulate model load completing -> queued X-Ray scan runs automatically
    window.engine.pipe = object()
    window._on_busy_done()
    _flush_events(qapp)

    assert xray_calls == [("watermark", "")]
    assert window._pending_post_load_cb is None

    # 2) Reset pipe and click Decode Model from EmptyStateOverlay -> auto-loads and decodes
    window._set_busy(False)
    window.engine.pipe = None
    vt._switch_subview(2)
    vt.dict_empty_overlay.btn_action.click()
    _flush_events(qapp)

    assert len(load_calls) == 2
    assert window._pending_post_load_cb is not None
    assert dict_calls == []

    window.engine.pipe = object()
    window._on_busy_done()
    _flush_events(qapp)

    assert dict_calls == ["concept_atlas"]
    assert window._pending_post_load_cb is None


def test_xray_and_dict_show_recovery_banner_when_no_model_selected(
    window: magic_mirror.MagicMirrorWindow, qapp: QApplication
) -> None:
    window.engine.pipe = None
    window.image_tab.selected_model_id = MagicMock(return_value="")
    window.video_tab.selected_model_id = MagicMock(return_value="")

    vt = window.viewer_tab
    vt._switch_subview(1)
    vt.edit_xray_word.setText("watermark")
    vt.xray_empty_overlay.btn_action.click()
    _flush_events(qapp)

    assert window.recovery_banner.isVisible()
    assert window._pending_post_load_cb is None
    window.recovery_banner.btn_retry.click()
    _flush_events(qapp)
    assert window._tab_specs[window._active_tab_idx].tab_id == "image_gen"

    # Same for Decode Model
    window.switch_to_tab("model_viewer")
    vt._switch_subview(2)
    vt.dict_empty_overlay.btn_action.click()
    _flush_events(qapp)

    assert window.recovery_banner.isVisible()
    assert window._pending_post_load_cb is None
    window.recovery_banner.btn_retry.click()
    _flush_events(qapp)
    assert window._tab_specs[window._active_tab_idx].tab_id == "image_gen"


def test_pending_post_load_cb_cleared_on_failure_cancel_and_preflight_rejection(
    window: magic_mirror.MagicMirrorWindow, qapp: QApplication
) -> None:
    window.engine.pipe = None
    window.image_tab.selected_model_id = MagicMock(return_value="/models/fake.safetensors")
    window.sig_load.disconnect()
    window.sig_decode_dictionary.disconnect()
    dict_calls: list[str] = []
    window.sig_decode_dictionary.connect(lambda m: dict_calls.append(m))

    # Case 1: Preflight rejection clears pending callback
    window._preflight_or_notify = MagicMock(return_value=False)
    window._start_decode_dictionary("concept_atlas")
    assert window._pending_post_load_cb is None
    assert not window._busy

    # Case 2: Load error clears pending callback so _on_busy_done does not fire it
    window._preflight_or_notify = MagicMock(return_value=True)
    window._start_decode_dictionary("concept_atlas")
    assert window._pending_post_load_cb is not None
    window._on_error(RuntimeError("Model file corrupted"))
    assert window._pending_post_load_cb is None
    window._on_busy_done()
    assert dict_calls == []
    assert not window._busy

    # Case 3: Cancellation clears pending callback
    window._start_decode_dictionary("concept_atlas")
    assert window._pending_post_load_cb is not None
    window._cancel_active()
    assert window._pending_post_load_cb is None
    window.engine.pipe = object()  # even if pipe were set, canceled callback must not fire
    window._on_busy_done()
    assert dict_calls == []
    assert not window._busy


def test_demo_pill_scan_and_heat_search_auto_load_and_demo_node_badge(
    window: magic_mirror.MagicMirrorWindow, qapp: QApplication
) -> None:
    vt = window.viewer_tab
    window.engine.pipe = None
    window.image_tab.selected_model_id = MagicMock(return_value="/models/fake-flux.safetensors")
    window._preflight_or_notify = MagicMock(return_value=True)

    # Clicking a synthetic demo node keeps badge as "Demo Preview" and disables action buttons
    vt._on_selection_changed({"kind": "word", "word": "aurora", "is_demo": True})
    assert vt.lbl_tier_badge.text() == "Demo Preview"
    assert vt.lbl_tier_badge.property("demo") is True
    for btn in (vt.btn_resolve_one, vt.btn_refine_crisp, vt.btn_send_img, vt.btn_send_vid, vt.btn_erase):
        assert not btn.isEnabled()

    load_calls: list[tuple[Any, ...]] = []
    scan_calls: list[bool] = []
    heat_calls: list[tuple[str, str]] = []
    window.sig_load.disconnect()
    window.sig_scan_3d.disconnect()
    window.sig_search_heatmap.disconnect()
    window.sig_load.connect(lambda *args: load_calls.append(args))
    window.sig_scan_3d.connect(lambda: scan_calls.append(True))
    window.sig_search_heatmap.connect(lambda q, m: heat_calls.append((q, m)))

    # Clicking Scan Model inside the on-canvas Demo Preview pill auto-loads and then scans 3D
    vt.btn_demo_scan.click()
    _flush_events(qapp)
    assert len(load_calls) == 1
    assert scan_calls == []
    window.engine.pipe = object()
    window._on_busy_done()
    _flush_events(qapp)
    assert scan_calls == [True]

    # Heat Search with no model loaded auto-loads and then runs search_heatmap
    window._set_busy(False)
    window.engine.pipe = None
    vt.edit_search.setText("ocean")
    vt.btn_search.click()
    _flush_events(qapp)
    assert len(load_calls) == 2
    assert heat_calls == []
    window.engine.pipe = object()
    window._on_busy_done()
    _flush_events(qapp)
    assert heat_calls == [("ocean", "combined")]

