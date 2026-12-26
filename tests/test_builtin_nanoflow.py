"""Unit and headless Qt regression tests for Built-in NanoFlow CPU preset across engine and tabs."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pytest
from PIL import Image
from PySide6.QtWidgets import QApplication

import engine
import magic_mirror
from engine import DiffusionEngine, GenerateRequest
from native_runtime.nano_flow import (
    BUILTIN_MODEL_PRESETS,
    NANOFLOW_MODEL_ID,
    NanoFlowPipelineFacade,
    is_builtin_model_id,
)
from tabs.comic_tab import ComicTab
from tabs.common import MAGIC_MIRROR_STYLE
from tabs.image_tab import ImageGenTab
from tabs.model_hub_dialog import ModelHubDialog
from tabs.video_tab import VideoGenTab


@pytest.fixture(scope="session")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    app.setStyleSheet(MAGIC_MIRROR_STYLE)
    return app


def _is_non_degenerate(img: Image.Image) -> bool:
    extrema = img.convert("RGB").getextrema()
    return any(hi - lo >= 8 for lo, hi in extrema)


# ---------------------------------------------------------------------------
# 1. Catalog, Offline Loading, Streaming, Clamping, and Cancellation
# ---------------------------------------------------------------------------


def test_builtin_catalog_and_offline_load_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(engine, "_detect_device", lambda: ("cpu", engine.torch.float32, False, "Mock CPU"))
    assert is_builtin_model_id("builtin:nanoflow") is True
    assert is_builtin_model_id("hosted:pollinations:flux") is False
    assert is_builtin_model_id("") is False
    assert is_builtin_model_id(None) is False
    assert any(p["id"] == NANOFLOW_MODEL_ID for p in BUILTIN_MODEL_PRESETS)

    eng = DiffusionEngine()
    # Ensure zero network calls or filesystem checkpoint opens are needed
    status_events: list[dict[str, Any]] = []
    st = eng.load_model(NANOFLOW_MODEL_ID, emit=status_events.append, allow_online=False)

    assert isinstance(eng.pipe, NanoFlowPipelineFacade)
    assert st["model_id"] == NANOFLOW_MODEL_ID
    assert st["family"] == "nanoflow"
    assert st["active_offload"] == "cpu"
    assert st["cpu_decode_default"] is True

    caps = st["capabilities"]
    assert caps["is_builtin"] is True
    assert caps["cpu_decode_default"] is True
    assert caps["default_size"] == 128
    assert caps["supports_prompt"] is True
    assert caps["supports_negative_prompt"] is True
    assert caps["supports_guidance_scale"] is True
    assert caps["supports_mask"] is False
    assert caps["supports_image"] is False
    assert caps["is_video"] is False


@pytest.mark.parametrize("size", [64, 128])
def test_builtin_nanoflow_generate_stream_live_previews_and_final(
    monkeypatch: pytest.MonkeyPatch,
    size: int,
) -> None:
    monkeypatch.setattr(engine, "_detect_device", lambda: ("cpu", engine.torch.float32, False, "Mock CPU"))
    eng = DiffusionEngine()

    events: list[dict[str, Any]] = []
    req = GenerateRequest(
        run_id=f"nano-{size}",
        prompt="warm golden sunset over alpine mountain lake",
        negative_prompt="blurry, low contrast",
        grid=1,
        steps=3,
        guidance_scale=3.5,
        width=size,
        height=size,
        seed=42,
        model_id=NANOFLOW_MODEL_ID,
    )
    eng.generate_stream(req, events.append)

    run_starts = [e for e in events if e.get("type") == "run_start"]
    assert len(run_starts) == 1
    assert run_starts[0]["width"] == size
    assert run_starts[0]["height"] == size

    preview_steps = [e for e in events if e.get("type") == "step" and e.get("stage") == "preview"]
    assert len(preview_steps) == 3
    for step_ev in preview_steps:
        imgs = step_ev.get("pil_images") or []
        assert len(imgs) == 1
        assert isinstance(imgs[0], Image.Image)
        assert imgs[0].size == (size, size)

    final_steps = [e for e in events if e.get("type") == "step" and e.get("stage") == "final"]
    assert len(final_steps) == 1
    final_img = final_steps[0]["pil_images"][0]
    assert isinstance(final_img, Image.Image)
    assert final_img.size == (size, size)
    assert _is_non_degenerate(final_img)

    assert any(e.get("type") == "run_complete" for e in events)
    assert eng.generating is False


def test_builtin_nanoflow_resolution_clamping_and_cancellation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(engine, "_detect_device", lambda: ("cpu", engine.torch.float32, False, "Mock CPU"))
    eng = DiffusionEngine()
    eng.load_model(NANOFLOW_MODEL_ID, allow_online=False)

    # Oversized request (512x512) must clamp to 256x256 (multiple of 8)
    clamp_events: list[dict[str, Any]] = []
    req_clamp = GenerateRequest(
        run_id="nano-clamp",
        prompt="cyberpunk neon rain street",
        grid=1,
        steps=1,
        width=512,
        height=512,
        seed=11,
        model_id=NANOFLOW_MODEL_ID,
    )
    eng.generate_stream(req_clamp, clamp_events.append)
    rs = next(e for e in clamp_events if e.get("type") == "run_start")
    assert (rs["width"], rs["height"]) == (256, 256)

    # Cancellation during step 1 stops promptly and emits cancelled event
    cancel_events: list[dict[str, Any]] = []

    def _on_ev(ev: dict[str, Any]) -> None:
        cancel_events.append(ev)
        if ev.get("type") == "step" and ev.get("stage") == "preview" and ev.get("step") == 1:
            eng.cancel()

    req_cancel = GenerateRequest(
        run_id="nano-cancel",
        prompt="emerald forest waterfall",
        grid=1,
        steps=6,
        width=64,
        height=64,
        seed=7,
        model_id=NANOFLOW_MODEL_ID,
    )
    eng.generate_stream(req_cancel, _on_ev)
    preview_steps = [e for e in cancel_events if e.get("type") == "step" and e.get("stage") == "preview"]
    assert len(preview_steps) == 1
    assert any(e.get("type") == "cancelled" for e in cancel_events)
    assert not any(e.get("type") == "run_complete" for e in cancel_events)
    assert eng.generating is False


# ---------------------------------------------------------------------------
# 2. Comic Sequential Generation via Worker
# ---------------------------------------------------------------------------


def test_worker_generate_comic_with_builtin_nanoflow(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(engine, "_detect_device", lambda: ("cpu", engine.torch.float32, False, "Mock CPU"))
    eng = DiffusionEngine()
    worker = magic_mirror.MirrorWorker(eng, MagicMock())

    comic_events: list[dict[str, Any]] = []
    errors: list[Any] = []
    worker.comic_ev.connect(comic_events.append)
    worker.error.connect(errors.append)

    worker.generate_comic(
        {
            "run_id": "comic-nano",
            "model_id": NANOFLOW_MODEL_ID,
            "character_prompt": "silver-haired explorer in yellow jacket",
            "panel_prompts": [
                "silver-haired explorer portrait in sunlight",
                "silver-haired explorer running across neon rooftops",
            ],
            "negative_prompt": "blurry",
            "seeds": [10, 111],
            "width": 64,
            "height": 64,
            "steps": 2,
            "cfg": 3.5,
        }
    )

    assert errors == []
    final_evs = [e for e in comic_events if e.get("type") == "step" and e.get("stage") == "final"]
    assert len(final_evs) == 1
    imgs = final_evs[0]["pil_images"]
    assert len(imgs) == 2
    assert all(isinstance(im, Image.Image) and im.size == (64, 64) and _is_non_degenerate(im) for im in imgs)


# ---------------------------------------------------------------------------
# 3. Headless Qt UI Tests Across ImageTab, VideoTab, ComicTab, ModelHubDialog, Window
# ---------------------------------------------------------------------------


def test_all_three_tabs_list_builtin_preserve_selection_and_keep_local_first(qapp: QApplication) -> None:
    eng = MagicMock()
    empty_assets: dict[str, Any] = {"models": [], "text_encoders": [], "vaes": []}
    local_assets: dict[str, Any] = {
        "models": [
            {
                "id": "/models/cosmos_demo.safetensors",
                "name": "[Native Cosmos] cosmos_demo",
                "family": "cosmos_image",
                "modality": "image",
            },
            {
                "id": "/models/wan_demo.safetensors",
                "name": "[Native Wan] wan_demo",
                "family": "wan",
                "modality": "video",
            },
        ],
        "text_encoders": [],
        "vaes": [],
    }

    img_tab = ImageGenTab(eng, empty_assets, {}, lambda: None)
    vid_tab = VideoGenTab(eng, empty_assets, {}, lambda: None)
    com_tab = ComicTab(eng, empty_assets, {}, lambda: None)
    try:
        # Before discovery completes, all three start empty
        assert img_tab.combo_model.count() == 0
        assert vid_tab.combo_model.count() == 0
        assert com_tab.combo_model.count() == 0

        # Empty local discovery -> builtin:nanoflow is present and selected in all three tabs
        img_tab.set_local_assets(empty_assets)
        vid_tab.set_local_assets(empty_assets)
        com_tab.set_local_assets(empty_assets)

        assert img_tab.selected_model_id() == NANOFLOW_MODEL_ID
        assert vid_tab.selected_model_id() == NANOFLOW_MODEL_ID
        assert com_tab.selected_model_id() == NANOFLOW_MODEL_ID

        # Verify ordering in ImageTab: builtin:nanoflow is above hosted presets
        idx_builtin = img_tab.combo_model.findData(NANOFLOW_MODEL_ID)
        idx_hosted = img_tab.combo_model.findData("hosted:pollinations:flux")
        assert 0 <= idx_builtin < idx_hosted

        # Subsequent rescan after user explicitly stays on builtin:nanoflow preserves selection!
        img_tab.set_local_assets(local_assets)
        vid_tab.set_local_assets(local_assets)
        com_tab.set_local_assets(local_assets)
        assert img_tab.selected_model_id() == NANOFLOW_MODEL_ID
        assert vid_tab.selected_model_id() == NANOFLOW_MODEL_ID
        assert com_tab.selected_model_id() == NANOFLOW_MODEL_ID

        # Fresh tabs receiving local models on initial discovery default to local checkpoints (local-first!)
        img_tab2 = ImageGenTab(eng, empty_assets, {}, lambda: None)
        vid_tab2 = VideoGenTab(eng, empty_assets, {}, lambda: None)
        com_tab2 = ComicTab(eng, empty_assets, {}, lambda: None)
        try:
            img_tab2.set_local_assets(local_assets)
            vid_tab2.set_local_assets(local_assets)
            com_tab2.set_local_assets(local_assets)
            assert img_tab2.selected_model_id() == "/models/cosmos_demo.safetensors"
            assert vid_tab2.selected_model_id() == "/models/wan_demo.safetensors"
            assert com_tab2.selected_model_id() == "/models/cosmos_demo.safetensors"
            # Built-in is listed below local models
            assert img_tab2.combo_model.findData(NANOFLOW_MODEL_ID) > 0
            assert vid_tab2.combo_model.findData(NANOFLOW_MODEL_ID) > 0
            assert com_tab2.combo_model.findData(NANOFLOW_MODEL_ID) > 0
        finally:
            img_tab2.close()
            vid_tab2.close()
            com_tab2.close()
    finally:
        img_tab.close()
        vid_tab.close()
        com_tab.close()


def test_capability_gating_and_tiny_cpu_defaults_across_tabs(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(engine, "_detect_device", lambda: ("cpu", engine.torch.float32, False, "Mock CPU"))
    eng = DiffusionEngine()
    st = eng.load_model(NANOFLOW_MODEL_ID, allow_online=False)
    empty_assets: dict[str, Any] = {"models": [], "text_encoders": [], "vaes": []}

    img_tab = ImageGenTab(eng, empty_assets, {}, lambda: None)
    vid_tab = VideoGenTab(eng, empty_assets, {}, lambda: None)
    try:
        img_tab.set_local_assets(empty_assets)
        vid_tab.set_local_assets(empty_assets)

        img_tab.on_model_loaded(st)
        assert img_tab.btn_inpaint_mask.isEnabled() is False
        assert img_tab.btn_inpaint_mask.toolTip() == ImageGenTab._MASK_TOOLTIP_DISABLED
        assert img_tab.combo_res.currentData() == (128, 128)
        assert img_tab.spin_steps.value() == 6
        assert img_tab.combo_decoder.currentData() == "tiny_cpu"

        vid_tab.on_model_loaded(st)
        assert vid_tab.spin_frames.isEnabled() is False
        assert vid_tab.spin_frames.value() == 1
        assert "1-frame" in vid_tab.spin_frames.toolTip()
        assert vid_tab.spin_fps.isEnabled() is False
        assert vid_tab.btn_pick_i2v.isEnabled() is False
        assert vid_tab.combo_res.currentData() == (128, 128)
        assert vid_tab.spin_steps.value() == 6
        assert vid_tab.combo_decoder.currentData() == "tiny_cpu"

        # Loading a video model re-enables video controls
        vid_tab.on_model_loaded(
            {
                "model_id": "/models/wan_demo.safetensors",
                "cpu_decode_default": False,
                "capabilities": {"is_video": True, "supports_image": True, "is_builtin": False},
            }
        )
        assert vid_tab.spin_frames.isEnabled() is True
        assert vid_tab.spin_fps.isEnabled() is True
        assert vid_tab.btn_pick_i2v.isEnabled() is True
    finally:
        img_tab.close()
        vid_tab.close()


def test_banner_and_model_hub_builtin_shortcuts_and_window_status_pill(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(engine, "_detect_device", lambda: ("cpu", engine.torch.float32, False, "Mock CPU"))
    eng = DiffusionEngine()

    # 1) ModelHubDialog button emits use_builtin_requested("builtin:nanoflow")
    dlg = ModelHubDialog()
    try:
        requested: list[str] = []
        dlg.use_builtin_requested.connect(requested.append)
        dlg.btn_try_builtin.click()
        qapp.processEvents()
        assert requested == [NANOFLOW_MODEL_ID]
    finally:
        dlg.close()

    # 2) MagicMirrorWindow: banner shortcut, hub handler, preflight bypass, status pill, and 3D guard
    with (
        patch.object(magic_mirror, "DiffusionEngine", return_value=eng),
        patch.object(magic_mirror, "apply_safe_vram_ceiling"),
        patch.object(magic_mirror.ResourceGuard, "start_polling"),
        patch.object(magic_mirror.ResourceGuard, "stop_polling"),
        patch.object(eng, "list_local_assets", return_value={"models": [], "text_encoders": [], "vaes": []}),
    ):
        win = magic_mirror.MagicMirrorWindow()
        try:
            win.image_tab.set_local_assets({"models": [], "text_encoders": [], "vaes": []})
            qapp.processEvents()

            preflight_calls: list[str] = []
            win._preflight_or_notify = lambda action, **_kw: (preflight_calls.append(action), False)[1]  # type: ignore[method-assign]

            emitted_loads: list[tuple[Any, ...]] = []
            win.sig_load.disconnect()
            win.sig_load.connect(lambda *args: emitted_loads.append(args))

            # Switch away from Image Gen, then trigger Model Hub shortcut
            win.switch_to_tab("video_gen")
            win._on_use_builtin_from_hub(NANOFLOW_MODEL_ID)
            assert win.image_tab.selected_model_id() == NANOFLOW_MODEL_ID
            assert preflight_calls == []
            assert win._pending_auto_scan is False
            assert len(emitted_loads) == 1
            assert emitted_loads[0][0] == NANOFLOW_MODEL_ID
            assert emitted_loads[0][4] is False  # offline (allow_online=False)
            win._set_busy(False)

            # Banner button in ImageTab also loads builtin:nanoflow offline
            win.image_tab.btn_banner_use_builtin.click()
            assert len(emitted_loads) == 2
            assert emitted_loads[1][0] == NANOFLOW_MODEL_ID
            assert emitted_loads[1][4] is False
            win._set_busy(False)

            # Status pill and active model label reflect Offline CPU
            st = eng.load_model(NANOFLOW_MODEL_ID, allow_online=False)
            win._on_model_loaded(st)
            assert "Offline CPU" in win.pill_status.text()
            assert "NanoFlow CPU" in win.lbl_active_model.text()

            # 3D weight scan raises friendly guidance
            with pytest.raises(RuntimeError, match="Get Models"):
                win._worker._require_local_pipe("3D Model Viewer")
        finally:
            win.close()
