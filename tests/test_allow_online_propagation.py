"""Unit and headless Qt tests for propagating allow_online through GenerateRequest and generate_stream."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pytest
from PySide6.QtWidgets import QApplication

import engine
from engine import CATALOG_MODEL_PRESETS, DiffusionEngine, GenerateRequest
from tabs.common import MAGIC_MIRROR_STYLE
from tabs.image_tab import ImageGenTab
from tabs.video_tab import VideoGenTab


@pytest.fixture(scope="session")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    app.setStyleSheet(MAGIC_MIRROR_STYLE)
    return app


def test_generate_request_allow_online_default_and_override() -> None:
    req_default = GenerateRequest(run_id="default-offline", prompt="a lighthouse")
    assert req_default.allow_online is False

    req_online = GenerateRequest(run_id="explicit-online", prompt="a lighthouse", allow_online=True)
    assert req_online.allow_online is True


def test_generate_stream_propagates_allow_online_true_for_unloaded_hf_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(engine, "_detect_device", lambda: ("cpu", engine.torch.float32, False, "Mock CPU"))
    eng = DiffusionEngine()

    load_calls: list[dict[str, Any]] = []

    class _StopAfterLoad(RuntimeError):
        pass

    def fake_load_model(model_id: str, **kwargs: Any) -> dict[str, Any]:
        load_calls.append({"model_id": model_id, **kwargs})
        raise _StopAfterLoad("verified load_model call")

    monkeypatch.setattr(eng, "load_model", fake_load_model)

    req = GenerateRequest(
        run_id="hf-online-gen",
        prompt="a misty forest",
        model_id="stabilityai/sdxl-turbo",
        allow_online=True,
    )
    with pytest.raises(_StopAfterLoad):
        eng.generate_stream(req, lambda _ev: None)

    assert len(load_calls) == 1
    assert load_calls[0]["model_id"] == "stabilityai/sdxl-turbo"
    assert load_calls[0]["allow_online"] is True


def test_generate_stream_blocks_unloaded_remote_model_when_allow_online_false(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(engine, "_detect_device", lambda: ("cpu", engine.torch.float32, False, "Mock CPU"))
    eng = DiffusionEngine()

    recorded_allow_online: list[bool] = []
    orig_load_model = eng.load_model

    def spy_load_model(model_id: str, **kwargs: Any) -> dict[str, Any]:
        recorded_allow_online.append(bool(kwargs.get("allow_online", False)))
        return orig_load_model(model_id, **kwargs)

    monkeypatch.setattr(eng, "load_model", spy_load_model)

    req = GenerateRequest(
        run_id="hf-offline-gen",
        prompt="a misty forest",
        model_id="stabilityai/sdxl-turbo",
        allow_online=False,
    )
    with pytest.raises(ValueError, match="External/remote model loading is disabled"):
        eng.generate_stream(req, lambda _ev: None)

    assert recorded_allow_online == [False]


def test_generate_stream_keeps_hosted_model_online_even_when_allow_online_false(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(engine, "_detect_device", lambda: ("cpu", engine.torch.float32, False, "Mock CPU"))
    eng = DiffusionEngine()

    load_calls: list[dict[str, Any]] = []

    class _StopAfterLoad(RuntimeError):
        pass

    def fake_load_model(model_id: str, **kwargs: Any) -> dict[str, Any]:
        load_calls.append({"model_id": model_id, **kwargs})
        raise _StopAfterLoad("verified hosted load_model call")

    monkeypatch.setattr(eng, "load_model", fake_load_model)

    req = GenerateRequest(
        run_id="hosted-auto",
        prompt="sunset over ocean",
        model_id="hosted:pollinations:flux",
        allow_online=False,
    )
    with pytest.raises(_StopAfterLoad):
        eng.generate_stream(req, lambda _ev: None)

    assert len(load_calls) == 1
    assert load_calls[0]["model_id"] == "hosted:pollinations:flux"
    assert load_calls[0]["allow_online"] is True


def test_image_tab_allow_online_in_generate_and_compare_payloads(qapp: QApplication) -> None:
    local_assets = {
        "models": [
            {
                "id": "/models/local_cosmos.safetensors",
                "name": "[Native Cosmos] local_cosmos",
                "family": "cosmos_image",
                "modality": "image",
            }
        ],
        "text_encoders": [],
        "vaes": [],
    }
    eng = MagicMock()
    eng.list_local_assets.return_value = local_assets

    from tabs.settings_store import AppSettingsStore

    tab = ImageGenTab(eng, local_assets, AppSettingsStore.in_memory())
    try:
        tab.show()
        tab.set_local_assets(local_assets)
        tab.edit_prompt.setText("a cinematic mountain sunrise")
        qapp.processEvents()

        gen_payloads: list[dict[str, Any]] = []
        cmp_payloads: list[dict[str, Any]] = []
        tab.generate_requested.connect(gen_payloads.append)
        tab.compare_requested.connect(cmp_payloads.append)

        # 1) Online Presets unchecked + local model -> allow_online=False
        assert tab.chk_online_presets.isChecked() is False
        assert tab.selected_model_id() == "/models/local_cosmos.safetensors"
        assert tab.allow_online_download() is False
        assert tab._build_req_kwargs()["allow_online"] is False

        tab._on_generate_clicked()
        tab._on_compare_clicked()
        assert gen_payloads[-1]["allow_online"] is False
        assert cmp_payloads[-1]["allow_online"] is False

        # 2) Online Presets unchecked + Free Hosted model -> allow_online=True
        assert tab.select_model_by_id("hosted:pollinations:flux") is True
        assert tab.allow_online_download() is True
        assert tab._build_req_kwargs()["allow_online"] is True

        # 3) Online Presets checked + HuggingFace catalog preset -> allow_online=True
        tab.chk_online_presets.setChecked(True)
        qapp.processEvents()
        hf_preset_id = CATALOG_MODEL_PRESETS[0]["id"]
        assert tab.select_model_by_id(hf_preset_id) is True
        assert tab.allow_online_download() is True
        assert tab._build_req_kwargs()["allow_online"] is True

        tab._on_generate_clicked()
        tab._on_compare_clicked()
        assert gen_payloads[-1]["model_id"] == hf_preset_id
        assert gen_payloads[-1]["allow_online"] is True
        assert cmp_payloads[-1]["model_id"] == hf_preset_id
        assert cmp_payloads[-1]["allow_online"] is True

        # 4) Online Presets checked + custom HuggingFace repo ID -> allow_online=True
        custom_idx = tab.combo_model.findData("__custom__")
        assert custom_idx >= 0
        tab.combo_model.setCurrentIndex(custom_idx)
        tab.edit_custom_model.setText("org/custom-image-dit")
        qapp.processEvents()
        assert tab.allow_online_download() is True
        kw_custom = tab._build_req_kwargs()
        assert kw_custom["model_id"] == "org/custom-image-dit"
        assert kw_custom["allow_online"] is True

        tab._on_generate_clicked()
        tab._on_compare_clicked()
        assert gen_payloads[-1]["model_id"] == "org/custom-image-dit"
        assert gen_payloads[-1]["allow_online"] is True
        assert cmp_payloads[-1]["model_id"] == "org/custom-image-dit"
        assert cmp_payloads[-1]["allow_online"] is True

        # 5) Online Presets checked + local model -> allow_online=False
        assert tab.select_model_by_id("/models/local_cosmos.safetensors") is True
        assert tab.allow_online_download() is False
        assert tab._build_req_kwargs()["allow_online"] is False
    finally:
        tab.close()


def test_video_tab_allow_online_in_generate_payload(qapp: QApplication) -> None:
    local_assets = {
        "models": [
            {
                "id": "/models/wan22_local.safetensors",
                "name": "[Native Wan] wan22_local",
                "family": "wan",
                "modality": "video",
            }
        ],
        "text_encoders": [],
        "vaes": [],
    }
    eng = MagicMock()
    eng.list_local_assets.return_value = local_assets

    from tabs.settings_store import AppSettingsStore

    tab = VideoGenTab(eng, local_assets, AppSettingsStore.in_memory())
    try:
        tab.show()
        tab.set_local_assets(local_assets)
        tab.edit_prompt.setText("ocean waves crashing in slow motion")
        qapp.processEvents()

        gen_payloads: list[dict[str, Any]] = []
        tab.generate_requested.connect(gen_payloads.append)

        # 1) Online Presets unchecked + local model -> allow_online=False
        assert tab.chk_online_presets.isChecked() is False
        assert tab.allow_online_download() is False
        tab._on_generate_clicked()
        assert gen_payloads[-1]["model_id"] == "/models/wan22_local.safetensors"
        assert gen_payloads[-1]["allow_online"] is False

        # 2) Online Presets checked + HuggingFace catalog preset -> allow_online=True
        tab.chk_online_presets.setChecked(True)
        qapp.processEvents()
        hf_preset_id = CATALOG_MODEL_PRESETS[0]["id"]
        assert tab.select_model_by_id(hf_preset_id) is True
        assert tab.allow_online_download() is True
        tab._on_generate_clicked()
        assert gen_payloads[-1]["model_id"] == hf_preset_id
        assert gen_payloads[-1]["allow_online"] is True

        # 3) Online Presets checked + custom HuggingFace repo ID -> allow_online=True
        custom_idx = tab.combo_model.findData("__custom__")
        assert custom_idx >= 0
        tab.combo_model.setCurrentIndex(custom_idx)
        tab.edit_custom_model.setText("org/custom-video-dit")
        qapp.processEvents()
        assert tab.allow_online_download() is True
        tab._on_generate_clicked()
        assert gen_payloads[-1]["model_id"] == "org/custom-video-dit"
        assert gen_payloads[-1]["allow_online"] is True

        # 4) Online Presets checked + local model -> allow_online=False
        assert tab.select_model_by_id("/models/wan22_local.safetensors") is True
        assert tab.allow_online_download() is False
        tab._on_generate_clicked()
        assert gen_payloads[-1]["model_id"] == "/models/wan22_local.safetensors"
        assert gen_payloads[-1]["allow_online"] is False
    finally:
        tab.close()
