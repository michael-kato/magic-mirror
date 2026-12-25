"""Contract tests for extracted app_worker, DiffusionEngine comic/stride APIs, and public BaseWorkspaceTab hooks."""

from __future__ import annotations

import ast
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PIL import Image
from PySide6.QtWidgets import QApplication

import app_worker
import magic_mirror
from engine import DiffusionEngine
from error_recovery import RecoveryInfo
from native_runtime.sampler import CancelledError

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


# ---------------------------------------------------------------------------
# 1. Static / AST Facade & Private-Boundary Contract Tests
# ---------------------------------------------------------------------------


def test_magic_mirror_facade_reexports_worker_without_defining_classes() -> None:
    assert magic_mirror.MirrorWorker is app_worker.MirrorWorker
    assert magic_mirror._AssetDiscoveryThread is app_worker._AssetDiscoveryThread

    tree = ast.parse((REPO_ROOT / "magic_mirror.py").read_text(encoding="utf-8"))
    defined_classes = {node.name for node in ast.walk(tree) if isinstance(node, ast.ClassDef)}
    assert "MagicMirrorWindow" in defined_classes
    assert "MirrorWorker" not in defined_classes
    assert "_AssetDiscoveryThread" not in defined_classes


def test_no_private_native_runtime_backend_imports_in_window_or_worker() -> None:
    for rel_path in ("magic_mirror.py", "app_worker.py"):
        tree = ast.parse((REPO_ROOT / rel_path).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == "native_runtime.backend":
                private_names = [alias.name for alias in node.names if alias.name.startswith("_")]
                assert not private_names, f"{rel_path} imports private native_runtime.backend symbols: {private_names}"


def test_worker_generate_comic_never_accesses_private_cancel_event() -> None:
    src = (REPO_ROOT / "app_worker.py").read_text(encoding="utf-8")
    assert "_cancel_event" not in src
    assert "_get_facade_cpu_decoder" not in src
    assert "_resolve_native_cpu_decode" not in src


def test_window_contains_no_private_tab_calls_or_panel_edits_or_stride_heuristics() -> None:
    tree = ast.parse((REPO_ROOT / "magic_mirror.py").read_text(encoding="utf-8"))
    tab_attrs = {"image_tab", "video_tab", "comic_tab", "viewer_tab", "sculpt_tab"}

    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Attribute):
            if (
                isinstance(node.value.value, ast.Name)
                and node.value.value.id == "self"
                and node.value.attr in tab_attrs
            ):
                assert not node.attr.startswith("_"), (
                    f"MagicMirrorWindow accesses private tab attribute: self.{node.value.attr}.{node.attr}"
                )

    window_src = (REPO_ROOT / "magic_mirror.py").read_text(encoding="utf-8")
    assert "wan2.2" not in window_src.lower()
    assert "ti2v" not in window_src.lower()


# ---------------------------------------------------------------------------
# 2. Hosted-Model Rejection on scan_xray_2d & decode_dictionary
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("slot_name", "args", "expected_feature"),
    [
        ("scan_xray_2d", ("forest", ""), "2D Brain X-Ray"),
        ("decode_dictionary", ("concept_atlas",), "Model Dictionary"),
    ],
)
def test_worker_rejects_hosted_model_with_recovery_info(
    qapp: QApplication,
    slot_name: str,
    args: tuple[Any, ...],
    expected_feature: str,
) -> None:
    hosted_pipe = SimpleNamespace(is_hosted=True)
    eng = SimpleNamespace(pipe=hosted_pipe, model_id="hosted:pollinations:flux", device="cpu")
    worker = app_worker.MirrorWorker(eng, SimpleNamespace())  # type: ignore[arg-type]

    emitted: list[Any] = []
    busy_done_calls: list[bool] = []
    worker.error.connect(emitted.append)
    worker.busy_done.connect(lambda: busy_done_calls.append(True))

    with patch.object(app_worker, "record_diagnostic") as mock_diag:
        getattr(worker, slot_name)(*args)

    assert len(busy_done_calls) == 1
    assert len(emitted) == 1
    info = emitted[0]
    assert isinstance(info, RecoveryInfo)
    assert info.operation == slot_name
    assert expected_feature in info.details
    assert "remote hosted model" in info.details
    mock_diag.assert_called_once()
    assert mock_diag.call_args.args[0] == f"worker:{slot_name}"


# ---------------------------------------------------------------------------
# 3. Comic Generation & Cancellation Through DiffusionEngine
# ---------------------------------------------------------------------------


def test_engine_generate_comic_cancellation_suppresses_final_event(qapp: QApplication) -> None:
    eng = DiffusionEngine.__new__(DiffusionEngine)
    eng.pipe = SimpleNamespace(is_hosted=False)
    eng.model_id = "/tmp/cosmos.safetensors"
    eng.generating = False
    eng._cancel_event = __import__("threading").Event()

    events: list[dict[str, Any]] = []
    fake_img = Image.new("RGB", (16, 16), (10, 20, 30))

    def _fake_panels(pipe: Any, *, config: Any, cancel_event: Any, emit: Any, **kwargs: Any) -> list[Image.Image]:
        assert pipe is eng.pipe
        assert cancel_event is eng._cancel_event
        assert not cancel_event.is_set()
        eng.cancel()
        return [fake_img]

    with patch("native_runtime.consistent_char.run_consistent_cosmos_panels", side_effect=_fake_panels):
        pils = eng.generate_comic(
            {"panel_prompts": ["hero"], "seeds": [42], "steps": 4, "run_id": "c1"},
            emit=events.append,
        )

    assert len(pils) == 1
    assert eng.generating is False
    assert not any(ev.get("stage") == "final" for ev in events)


def test_worker_generate_comic_handles_cancelled_error_via_engine(qapp: QApplication) -> None:
    eng = MagicMock()
    eng.pipe = object()
    eng.model_id = "/tmp/cosmos.safetensors"
    eng.generate_comic.side_effect = CancelledError("cancelled by user")

    worker = app_worker.MirrorWorker(eng, SimpleNamespace())  # type: ignore[arg-type]
    statuses: list[str] = []
    errors: list[Any] = []
    busy_done: list[bool] = []
    worker.status_msg.connect(statuses.append)
    worker.error.connect(errors.append)
    worker.busy_done.connect(lambda: busy_done.append(True))

    worker.generate_comic({"model_id": "/tmp/cosmos.safetensors", "panel_prompts": ["a"], "seeds": [1]})

    assert not errors
    assert statuses == ["Comic panel run cancelled"]
    assert busy_done == [True]


# ---------------------------------------------------------------------------
# 4. DiffusionEngine.resolve_spatial_stride
# ---------------------------------------------------------------------------


def test_engine_resolve_spatial_stride() -> None:
    eng = DiffusionEngine.__new__(DiffusionEngine)
    eng.model_id = None
    eng.capabilities = {}

    assert eng.resolve_spatial_stride("cosmos_predict2.safetensors", is_video=False) == 16
    assert eng.resolve_spatial_stride("wan2.2-ti2v-5b.gguf", is_video=False) == 16
    assert eng.resolve_spatial_stride("wan2.2-ti2v-5b.gguf", is_video=True) == 32
    assert eng.resolve_spatial_stride("custom_ti2v_model.safetensors", is_video=True) == 32

    eng.capabilities = {"spatial_stride": 32}
    assert eng.resolve_spatial_stride("anything.safetensors", is_video=False) == 32


# ---------------------------------------------------------------------------
# 5. Public Tab Command & Redaction Dispatch Across All 5 Workspace Tabs
# ---------------------------------------------------------------------------


def test_public_tab_command_and_redaction_hooks(qapp: QApplication) -> None:
    from tabs import ComicTab, ImageGenTab, ModelViewerTab, SculptTab, VideoGenTab

    eng = MagicMock()
    eng.pipe = None
    eng.capabilities = {}
    eng.model_id = None
    eng.device = "cpu"
    eng.sculptor = MagicMock()
    eng.sculptor.rules = []
    eng.sculptor.head_scales = {}
    eng.sculptor.global_lora_scale = 1.0
    assets = {"models": [], "text_encoders": [], "vaes": []}

    img_tab = ImageGenTab(eng, assets, {}, lambda: None)
    vid_tab = VideoGenTab(eng, assets, {}, lambda: None)
    comic_tab = ComicTab(eng, assets, {}, lambda: None)
    viewer_tab = ModelViewerTab(eng)
    sculpt_tab = SculptTab(eng)

    try:
        # ImageGenTab
        with patch.object(img_tab, "trigger_generate") as m_gen:
            assert img_tab.trigger_primary_action() is True
            m_gen.assert_called_once()
        with patch.object(img_tab, "trigger_next_seeds") as m_seed:
            assert img_tab.trigger_next_seed() is True
            m_seed.assert_called_once()
        with patch.object(img_tab, "save_png") as m_save:
            assert img_tab.trigger_save() is True
            m_save.assert_called_once()
        assert img_tab.focus_search() is False
        img_tab.edit_prompt.setText("secret image prompt")
        img_tab.edit_neg.setText("bad hands")
        assert "secret image prompt" in img_tab.prompt_redaction_texts()
        assert "bad hands" in img_tab.prompt_redaction_texts()

        # VideoGenTab
        with patch.object(vid_tab, "_on_generate_clicked") as m_vgen:
            assert vid_tab.trigger_primary_action() is True
            m_vgen.assert_called_once()
        with patch.object(vid_tab, "_on_next_seed") as m_vseed:
            assert vid_tab.trigger_next_seed() is True
            m_vseed.assert_called_once()
        with patch.object(vid_tab, "_export_video") as m_vsave:
            assert vid_tab.trigger_save() is True
            m_vsave.assert_called_once_with("mp4")
        assert vid_tab.focus_search() is False
        vid_tab.edit_prompt.setText("secret video prompt")
        assert "secret video prompt" in vid_tab.prompt_redaction_texts()

        # ComicTab
        with patch.object(comic_tab, "_on_generate_clicked") as m_cgen:
            assert comic_tab.trigger_primary_action() is True
            m_cgen.assert_called_once()
        assert comic_tab.trigger_next_seed() is False
        with patch.object(comic_tab, "_on_save_page") as m_csave:
            assert comic_tab.trigger_save() is True
            m_csave.assert_called_once()
        assert comic_tab.focus_search() is False
        comic_tab.edit_char.setText("silver knight")
        comic_tab._panel_edits[0].setText("rooftop duel")
        redactions = comic_tab.prompt_redaction_texts()
        assert "silver knight" in redactions
        assert "rooftop duel" in redactions

        # ModelViewerTab
        with patch.object(viewer_tab, "_on_search_submit") as m_search:
            assert viewer_tab.trigger_primary_action() is True
            m_search.assert_called_once()
        assert viewer_tab.trigger_next_seed() is False
        assert viewer_tab.trigger_save() is False
        viewer_tab.edit_search.setText("galaxy")
        assert viewer_tab.focus_search() is True
        assert viewer_tab.edit_search.selectedText() == "galaxy"
        assert viewer_tab.prompt_redaction_texts() == []

        # SculptTab
        assert sculpt_tab.trigger_primary_action() is False
        assert sculpt_tab.trigger_next_seed() is False
        with patch.object(sculpt_tab, "_on_save_clicked") as m_ssave:
            assert sculpt_tab.trigger_save() is True
            m_ssave.assert_called_once()
        assert sculpt_tab.focus_search() is False
        assert sculpt_tab.prompt_redaction_texts() == []
    finally:
        for tab in (img_tab, vid_tab, comic_tab, viewer_tab, sculpt_tab):
            tab.close()
