"""Regression tests for capability-driven forensics, probing, and Negative Sculpt gating."""
from __future__ import annotations

import ast
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication

import backend_contracts
import engine
import magic_mirror
from app_worker import MirrorWorker
from backend_contracts import (
    REQUIRED_CAPABILITY_KEYS,
    build_backend_capabilities,
    resolve_sculpt_capability,
    resolve_weight_inspection_capability,
)
from engine import DiffusionEngine
from error_recovery import RecoveryInfo, RecoveryOperation
from hosted_backend import load_hosted_model
from native_runtime.nano_flow import NANOFLOW_MODEL_ID, load_builtin_model
from tabs.common import MAGIC_MIRROR_STYLE
from xray import SuppressionRule

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    app.setStyleSheet(MAGIC_MIRROR_STYLE)
    return app


def test_backend_contracts_no_torch_import_and_capability_defaults() -> None:
    src = (REPO_ROOT / "backend_contracts.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    imported_modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_modules.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_modules.add(node.module.split(".")[0])
    assert "torch" not in imported_modules

    local_caps = build_backend_capabilities(pipeline_class="LocalPipe")
    assert local_caps["supports_weight_inspection"] is True
    assert local_caps["supports_sculpt"] is True

    hosted_caps = build_backend_capabilities(pipeline_class="HostedPipe", is_hosted=True)
    assert hosted_caps["supports_weight_inspection"] is False
    assert hosted_caps["supports_sculpt"] is False
    assert hosted_caps.get("weight_inspection_reason")
    assert hosted_caps.get("sculpt_reason")

    builtin_caps = build_backend_capabilities(pipeline_class="NanoFlowPipe", is_builtin=True)
    assert builtin_caps["supports_weight_inspection"] is False
    assert builtin_caps["supports_sculpt"] is False
    assert "NanoFlow CPU" in str(builtin_caps.get("weight_inspection_reason", ""))
    assert "NanoFlow CPU" in str(builtin_caps.get("sculpt_reason", ""))

    # Backward-compatible resolution when optional keys are omitted
    can_inspect, inspect_reason = resolve_weight_inspection_capability({"is_builtin": True})
    assert can_inspect is False
    assert "NanoFlow CPU" in inspect_reason

    can_sculpt, sculpt_reason = resolve_sculpt_capability({"is_hosted": True})
    assert can_sculpt is False
    assert "hosted" in sculpt_reason.lower()

    # Custom capability reason override is preserved
    custom_ok, custom_reason = resolve_weight_inspection_capability(
        {
            "supports_weight_inspection": False,
            "weight_inspection_reason": "Custom backend inspection disabled",
        }
    )
    assert custom_ok is False
    assert custom_reason == "Custom backend inspection disabled"


def test_loaders_publish_explicit_forensics_and_sculpt_capabilities(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(engine, "_detect_device", lambda: ("cpu", engine.torch.float32, False, "Mock CPU"))

    _nano_facade, nano_caps = load_builtin_model(NANOFLOW_MODEL_ID)
    assert REQUIRED_CAPABILITY_KEYS.issubset(nano_caps.keys())
    assert nano_caps["is_builtin"] is True
    assert nano_caps["supports_weight_inspection"] is False
    assert nano_caps["supports_sculpt"] is False
    assert nano_caps.get("weight_inspection_reason")
    assert nano_caps.get("sculpt_reason")

    _hosted_facade, hosted_caps = load_hosted_model("hosted:pollinations:flux")
    assert REQUIRED_CAPABILITY_KEYS.issubset(hosted_caps.keys())
    assert hosted_caps["is_hosted"] is True
    assert hosted_caps["supports_weight_inspection"] is False
    assert hosted_caps["supports_sculpt"] is False
    assert hosted_caps.get("weight_inspection_reason")
    assert hosted_caps.get("sculpt_reason")

    eng = DiffusionEngine()

    class _DummyPipe:
        vae = SimpleNamespace(config=SimpleNamespace(latent_channels=4))
        unet = SimpleNamespace(config=SimpleNamespace(sample_size=64, in_channels=4))
        transformer = None
        scheduler = SimpleNamespace()
        vae_scale_factor = 8

        def __call__(self, prompt: str = "", width: int = 512, height: int = 512) -> Any:
            return None

    local_caps = eng._inspect_capabilities(_DummyPipe(), family="sd15", is_dit=False)
    assert local_caps["supports_weight_inspection"] is True
    assert local_caps["supports_sculpt"] is True


def test_nanoflow_and_hosted_disable_forensics_probing_sculpt_and_compare_across_all_tabs(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(engine, "_detect_device", lambda: ("cpu", engine.torch.float32, False, "Mock CPU"))
    eng = DiffusionEngine()

    with (
        patch.object(magic_mirror, "DiffusionEngine", return_value=eng),
        patch.object(magic_mirror, "apply_safe_vram_ceiling"),
        patch.object(magic_mirror.ResourceGuard, "start_polling"),
        patch.object(magic_mirror.ResourceGuard, "stop_polling"),
        patch.object(eng, "list_local_assets", return_value={"models": [], "text_encoders": [], "vaes": []}),
    ):
        win = magic_mirror.MagicMirrorWindow()
        try:
            # 1) Load Built-in NanoFlow CPU
            nano_st = eng.load_model(NANOFLOW_MODEL_ID, allow_online=False)
            win._on_model_loaded(nano_st)
            win._set_busy(False)

            # ModelViewerTab disables all inspection controls and shows static NanoFlow CPU status (no scanning label)
            assert "scanning" not in win.viewer_tab.lbl_atlas_stats.text().lower()
            assert "nanoflow cpu" in win.viewer_tab.lbl_atlas_stats.text().lower()
            assert "nanoflow cpu" in win.viewer_tab.lbl_dict_meta.text().lower()
            for ctrl in (
                win.viewer_tab.btn_scan,
                win.viewer_tab.btn_demo_scan,
                win.viewer_tab.btn_search,
                win.viewer_tab.btn_xray_scan,
                win.viewer_tab.btn_dict_decode,
                win.viewer_tab.btn_resolve_visible,
                win.viewer_tab.btn_probe,
                win.viewer_tab.chk_auto_resolve,
            ):
                assert ctrl.isEnabled() is False
                assert "PyTorch" in ctrl.toolTip() or "Get Models" in ctrl.toolTip()

            # NegativeSculptTab disables all sculpt, rebuild, load, save, slider, and Compare A/B controls
            for ctrl in (
                win.sculpt_tab.btn_add,
                win.sculpt_tab.btn_remove_rule,
                win.sculpt_tab.btn_clear_rules,
                win.sculpt_tab.btn_reset_heads,
                win.sculpt_tab.btn_rebuild,
                win.sculpt_tab.btn_load,
                win.sculpt_tab.btn_save,
                win.sculpt_tab.btn_compare,
                win.sculpt_tab.slider_scale,
            ):
                assert ctrl.isEnabled() is False
                assert "NanoFlow CPU" in ctrl.toolTip()

            # ImageTab Compare A/B is disabled
            assert win.image_tab.btn_compare.isEnabled() is False
            assert "NanoFlow CPU" in win.image_tab.btn_compare.toolTip()

            # ModelInsightsDrawer disables btn_probe in BOTH ImageTab and VideoTab, even after busy toggles,
            # while preserving zero-VRAM local .safetensors file inspection (btn_inspect_file)
            for drawer in (win.image_tab.insights_drawer, win.video_tab.insights_drawer):
                assert drawer.btn_probe.isEnabled() is False
                assert "NanoFlow CPU" in drawer.btn_probe.toolTip()
                assert drawer.btn_inspect_file.isEnabled() is True
                drawer.set_busy(True)
                drawer.set_busy(False)
                assert drawer.btn_probe.isEnabled() is False
                assert drawer.btn_inspect_file.isEnabled() is True

            # 2) Switch to Hosted model
            hosted_st = eng.load_model("hosted:pollinations:flux", allow_online=True)
            win._on_model_loaded(hosted_st)
            win._set_busy(False)
            assert "hosted" in win.viewer_tab.lbl_atlas_stats.text().lower()
            for drawer in (win.image_tab.insights_drawer, win.video_tab.insights_drawer):
                assert drawer.btn_probe.isEnabled() is False
                assert "hosted" in drawer.btn_probe.toolTip().lower()
                assert drawer.btn_inspect_file.isEnabled() is True

            # 3) Switch to a standard local PyTorch checkpoint -> re-enables all controls cleanly
            local_caps = build_backend_capabilities(
                pipeline_class="LocalDiffusersPipe",
                is_hosted=False,
                is_builtin=False,
                supports_mask=True,
                supports_image=True,
                supports_strength=True,
                supports_weight_inspection=True,
                supports_sculpt=True,
            )
            local_status = {
                "device": "cpu",
                "model_id": "/models/local_sd.safetensors",
                "family": "sd15",
                "cpu_decode_default": True,
                "capabilities": local_caps,
            }
            eng.pipe = SimpleNamespace(is_hosted=False, is_builtin=False)
            eng.model_id = "/models/local_sd.safetensors"
            eng.capabilities = local_caps
            win._on_model_loaded(local_status)
            win._set_busy(False)

            for ctrl in (
                win.viewer_tab.btn_scan,
                win.viewer_tab.btn_demo_scan,
                win.viewer_tab.btn_search,
                win.viewer_tab.btn_xray_scan,
                win.viewer_tab.btn_dict_decode,
                win.viewer_tab.btn_probe,
                win.viewer_tab.chk_auto_resolve,
                win.sculpt_tab.btn_add,
                win.sculpt_tab.btn_remove_rule,
                win.sculpt_tab.btn_clear_rules,
                win.sculpt_tab.btn_reset_heads,
                win.sculpt_tab.btn_rebuild,
                win.sculpt_tab.btn_load,
                win.sculpt_tab.btn_save,
                win.sculpt_tab.btn_compare,
                win.sculpt_tab.slider_scale,
                win.image_tab.btn_compare,
                win.image_tab.insights_drawer.btn_probe,
                win.video_tab.insights_drawer.btn_probe,
            ):
                assert ctrl.isEnabled() is True
        finally:
            win.close()
            qapp.processEvents()


def test_magic_mirror_window_blocks_compare_probe_and_add_sculpt_rule_without_ghost_rules(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(engine, "_detect_device", lambda: ("cpu", engine.torch.float32, False, "Mock CPU"))
    eng = DiffusionEngine()

    with (
        patch.object(magic_mirror, "DiffusionEngine", return_value=eng),
        patch.object(magic_mirror, "apply_safe_vram_ceiling"),
        patch.object(magic_mirror.ResourceGuard, "start_polling"),
        patch.object(magic_mirror.ResourceGuard, "stop_polling"),
        patch.object(eng, "list_local_assets", return_value={"models": [], "text_encoders": [], "vaes": []}),
    ):
        win = magic_mirror.MagicMirrorWindow()
        try:
            nano_st = eng.load_model(NANOFLOW_MODEL_ID, allow_online=False)
            win._on_model_loaded(nano_st)
            win._set_busy(False)

            rebuilds: list[bool] = []
            probes: list[bool] = []
            compares: list[Any] = []
            banners: list[RecoveryInfo] = []
            win.sig_rebuild_lora.connect(lambda: rebuilds.append(True))
            win.sig_probe_activations.connect(lambda: probes.append(True))
            win.sig_compare.connect(compares.append)
            monkeypatch.setattr(win, "_show_recovery_banner", lambda info, retry_cb=None: banners.append(info))

            # 1) _on_add_sculpt_rule must not add ghost rules or emit rebuild
            win._on_add_sculpt_rule(SuppressionRule(erase="watermark", strength=1.0, rank=8, enabled=True, label="watermark"))
            assert eng.sculptor.get_rules() == []
            assert win.sculpt_tab._has_exportable_sculpt() is False
            assert rebuilds == []
            assert banners[-1].operation == RecoveryOperation.REBUILD_LORA

            # 2) _start_probe_activations must not emit sig_probe_activations
            win._start_probe_activations()
            assert probes == []
            assert win._busy is False
            assert banners[-1].operation == RecoveryOperation.PROBE_ACTIVATIONS

            # 3) _start_compare must not emit sig_compare (both implicit active model and explicit builtin model_id)
            win._start_compare({"prompt": "sunset", "width": 128, "height": 128})
            win._start_compare({"prompt": "sunset", "width": 128, "height": 128, "model_id": NANOFLOW_MODEL_ID})
            assert compares == []
            assert win._busy is False
            assert banners[-1].operation == RecoveryOperation.COMPARE_AB
        finally:
            win.close()
            qapp.processEvents()


def test_mirror_worker_save_lora_requires_local_pipe(qapp: QApplication) -> None:
    nano_facade, _ = load_builtin_model(NANOFLOW_MODEL_ID)
    hosted_facade, _ = load_hosted_model("hosted:pollinations:flux")

    for pipe, expected_snippet in (
        (nano_facade, "NanoFlow CPU"),
        (hosted_facade, "hosted"),
        (None, "Load a model first"),
    ):
        eng = MagicMock()
        eng.pipe = pipe
        eng.sculptor = MagicMock()
        worker = MirrorWorker(eng, MagicMock())
        errors: list[RecoveryInfo] = []
        worker.error.connect(errors.append)

        worker.save_lora("/tmp/should_not_save.safetensors", "test-model")

        assert eng.sculptor.save_lora.call_count == 0
        assert len(errors) == 1
        assert errors[0].operation == RecoveryOperation.SAVE_LORA
        assert expected_snippet.lower() in errors[0].details.lower() or expected_snippet.lower() in errors[0].summary.lower()


def test_backend_contracts_exports_helpers() -> None:
    assert hasattr(backend_contracts, "resolve_weight_inspection_capability")
    assert hasattr(backend_contracts, "resolve_sculpt_capability")
