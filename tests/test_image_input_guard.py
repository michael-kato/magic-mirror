"""Tests for centralized image picker capability, busy, and async-decode guards."""
from __future__ import annotations

import ast
from pathlib import Path
import threading
import time
from typing import Any

from PIL import Image
import pytest
from PySide6.QtWidgets import QApplication, QFileDialog, QPushButton, QWidget

from error_recovery import RecoveryInfo
import tabs.comic_tab as comic_tab_mod
from tabs.comic_tab import ComicTab
from tabs.common import get_shared_ui_task_runner, safe_open_image
from tabs.image_input_guard import ImageInputGuardController
import tabs.image_tab as image_tab_mod
from tabs.image_tab import ImageGenTab
import tabs.video_tab as video_tab_mod
from tabs.video_tab import VideoGenTab


def _wait_until(qapp: QApplication, predicate: Any, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        qapp.processEvents()
        if predicate():
            return
        time.sleep(0.01)
    qapp.processEvents()
    assert predicate(), "Timed out waiting for Qt async condition"


def _make_mock_engine() -> Any:
    class _Engine:
        device = "cpu"
        pipe = None

    return _Engine()


def test_image_input_guard_controller_formula_and_payload_gating(
    qapp: QApplication,
    tmp_path: Path,
) -> None:
    owner = QWidget()
    btn_a = QPushButton("Pick A", owner)
    btn_b = QPushButton("Pick B", owner)
    ctrl = ImageInputGuardController(
        owner,
        task_key="unit_pick",
        picker_buttons=(btn_a, btn_b),
        enabled_tooltip="Enabled tip",
        disabled_tooltip="Disabled tip",
    )
    ctrl.sync()

    try:
        # Initial state: not busy, supports_image=True, not decoding -> enabled
        assert ctrl.can_pick is True
        assert btn_a.isEnabled() is True
        assert btn_b.isEnabled() is True
        assert btn_a.toolTip() == "Enabled tip"
        assert btn_b.toolTip() == "Enabled tip"

        # Stage an image and verify payload_image gating across supports_image switches
        staged = Image.new("RGB", (16, 16), (10, 20, 30))
        ctrl.set_image(staged)
        assert ctrl.image is not None
        assert ctrl.payload_image() is ctrl.image

        # Switching to text-only keeps staged image in memory but gates payload_image to None
        ctrl.set_supports_image(False)
        assert ctrl.image is not None
        assert ctrl.payload_image() is None
        assert ctrl.payload_image(override=Image.new("RGB", (8, 8), (1, 2, 3))) is None
        assert btn_a.isEnabled() is False
        assert btn_b.isEnabled() is False
        assert btn_a.toolTip() == "Disabled tip"
        assert btn_b.toolTip() == "Disabled tip"

        # Switching back restores payload_image and enabled state
        ctrl.set_supports_image(True)
        assert ctrl.payload_image() is ctrl.image
        override_img = Image.new("RGB", (8, 8), (4, 5, 6))
        assert ctrl.payload_image(override=override_img) is override_img
        assert btn_a.isEnabled() is True
        assert btn_b.isEnabled() is True
        assert btn_a.toolTip() == "Enabled tip"

        # Busy disables pickers; set_image and clear do not re-enable while busy
        ctrl.set_busy(True)
        assert btn_a.isEnabled() is False
        assert btn_b.isEnabled() is False
        ctrl.set_image(staged)
        assert btn_a.isEnabled() is False
        assert btn_b.isEnabled() is False
        ctrl.clear()
        assert ctrl.image is None
        assert btn_a.isEnabled() is False
        assert btn_b.isEnabled() is False

        # Async decode keeps buttons disabled even after busy clears, until decode finishes
        src_img = tmp_path / "unit.png"
        Image.new("RGB", (12, 12), (99, 88, 77)).save(src_img)
        started = threading.Event()
        release = threading.Event()

        def _slow_open(path: str | Path, *, convert_rgb: bool = True) -> tuple[Image.Image | None, RecoveryInfo | None]:
            started.set()
            assert release.wait(timeout=5.0)
            return safe_open_image(path, convert_rgb=convert_rgb)

        ctrl.load_file(src_img, open_fn=_slow_open)
        assert started.wait(timeout=2.0)
        assert ctrl.is_decoding is True
        ctrl.set_busy(False)
        assert btn_a.isEnabled() is False
        assert btn_b.isEnabled() is False

        release.set()
        _wait_until(qapp, lambda: not ctrl.is_decoding and ctrl.image is not None)
        assert btn_a.isEnabled() is True
        assert btn_b.isEnabled() is True
    finally:
        owner.close()


def test_image_tab_picker_guards_busy_capability_async_and_payload(
    qapp: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tab = ImageGenTab(_make_mock_engine(), {"models": [], "text_encoders": [], "vaes": []}, {})
    recoveries: list[RecoveryInfo] = []
    tab.recovery_requested.connect(lambda info, _cb: recoveries.append(info))

    sample_png = tmp_path / "img_ref.png"
    Image.new("RGB", (24, 24), (20, 120, 220)).save(sample_png)

    try:
        # 1) Busy overlap with handoff, clear, cancel dialog, and async decode completion + error
        tab.on_busy_changed(True)
        assert tab.btn_pick_img.isEnabled() is False

        tab.set_input_image(Image.new("RGB", (20, 20), (5, 10, 15)), "Handoff Tile")
        assert tab.btn_pick_img.isEnabled() is False
        assert tab.lbl_input_img.text() == "Handoff Tile"
        assert tab._input_pil is not None

        tab._on_clear_input_image()
        assert tab.btn_pick_img.isEnabled() is False
        assert tab._input_pil is None
        assert tab.lbl_input_img.text() == "None"

        # Cancel file dialog while busy keeps btn_pick_img disabled
        monkeypatch.setattr(QFileDialog, "getOpenFileName", staticmethod(lambda *_a, **_kw: ("", "")))
        tab._on_pick_input_image()
        assert tab.btn_pick_img.isEnabled() is False

        # Start async decode while idle, then enter busy before decode finishes
        tab.on_busy_changed(False)
        assert tab.btn_pick_img.isEnabled() is True

        started = threading.Event()
        release = threading.Event()

        def _slow_open(path: str | Path, *, convert_rgb: bool = True) -> tuple[Image.Image | None, RecoveryInfo | None]:
            started.set()
            assert release.wait(timeout=5.0)
            return safe_open_image(path, convert_rgb=convert_rgb)

        monkeypatch.setattr(QFileDialog, "getOpenFileName", staticmethod(lambda *_a, **_kw: (str(sample_png), "Images (*.png)")))
        monkeypatch.setattr(image_tab_mod, "safe_open_image", _slow_open)

        tab._on_pick_input_image()
        assert tab.btn_pick_img.isEnabled() is False
        assert started.wait(timeout=2.0)

        tab.on_busy_changed(True)
        release.set()
        _wait_until(qapp, lambda: get_shared_ui_task_runner().active_count() == 0 and tab._input_pil is not None)
        assert tab.lbl_input_img.text() == "img_ref.png"
        assert tab.btn_pick_img.isEnabled() is False

        # Async decode error while busy also keeps btn_pick_img disabled
        err_started = threading.Event()
        err_release = threading.Event()

        def _failing_open(path: str | Path, *, convert_rgb: bool = True) -> tuple[Image.Image | None, RecoveryInfo | None]:
            err_started.set()
            assert err_release.wait(timeout=5.0)
            return None, RecoveryInfo(
                title="Corrupt image",
                summary="Cannot decode image",
                operation="open_image",
                next_steps=("Pick another file",),
                can_retry=True,
            )

        monkeypatch.setattr(image_tab_mod, "safe_open_image", _failing_open)
        tab._on_pick_input_image()
        assert err_started.wait(timeout=2.0)
        err_release.set()
        _wait_until(qapp, lambda: get_shared_ui_task_runner().active_count() == 0 and len(recoveries) == 1)
        assert tab.btn_pick_img.isEnabled() is False

        # Exiting busy re-enables btn_pick_img
        tab.on_busy_changed(False)
        assert tab.btn_pick_img.isEnabled() is True

        # 2) Text-only model capability gating + staged image persistence + payload gating
        tab.set_input_image(Image.new("RGB", (32, 32), (100, 150, 200)), "Staged Input")
        assert tab._build_req_kwargs()["input_image_pil"] is not None

        tab.on_model_loaded(
            {
                "model_id": "text-only-model",
                "capabilities": {"supports_image": False, "supports_mask": False, "supports_strength": False},
            }
        )
        assert tab.btn_pick_img.isEnabled() is False
        assert tab.btn_pick_img.toolTip() == ImageGenTab._IMG2IMG_TOOLTIP_DISABLED
        assert tab._input_pil is not None
        assert tab.mask_canvas.base_pil is not None
        assert tab._build_req_kwargs()["input_image_pil"] is None

        # Cross-tab handoff and clear while text-only must not re-enable btn_pick_img
        tab.set_input_image(Image.new("RGB", (32, 32), (40, 80, 120)), "Cross-Tab Input")
        assert tab.btn_pick_img.isEnabled() is False
        assert tab.lbl_input_img.text() == "Cross-Tab Input"
        assert tab._build_req_kwargs()["input_image_pil"] is None

        # Switching back to an image-capable model restores picker and staged payload
        tab.on_model_loaded(
            {
                "model_id": "img2img-model",
                "capabilities": {"supports_image": True, "supports_mask": True, "supports_strength": True},
            }
        )
        assert tab.btn_pick_img.isEnabled() is True
        assert tab.btn_pick_img.toolTip() == ImageGenTab._IMG2IMG_TOOLTIP_ENABLED
        assert tab._build_req_kwargs()["input_image_pil"] is not None

        # Switch back to text-only and verify clear keeps btn_pick_img disabled
        tab.on_model_loaded({"model_id": "text-only-model", "capabilities": {"supports_image": False}})
        tab._on_clear_input_image()
        assert tab.btn_pick_img.isEnabled() is False
        assert tab._input_pil is None
    finally:
        tab.close()


def test_video_tab_picker_guards_busy_capability_async_and_payload(
    qapp: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tab = VideoGenTab(_make_mock_engine(), {"models": [], "text_encoders": [], "vaes": []}, {})
    emitted_kwargs: list[dict[str, Any]] = []
    tab.generate_requested.connect(emitted_kwargs.append)

    sample_png = tmp_path / "start_frame.png"
    Image.new("RGB", (24, 24), (200, 100, 50)).save(sample_png)

    try:
        # 1) Busy overlap disables both btn_pick_i2v and btn_grab_img across handoff, clear, and async decode
        tab.on_busy_changed(True)
        assert tab.btn_pick_i2v.isEnabled() is False
        assert tab.btn_grab_img.isEnabled() is False

        tab.set_start_frame(Image.new("RGB", (20, 20), (11, 22, 33)), "Image Tile 1")
        assert tab.btn_pick_i2v.isEnabled() is False
        assert tab.btn_grab_img.isEnabled() is False
        assert tab.btn_clear_i2v.isHidden() is False
        assert "Image Tile 1" in tab.lbl_i2v_info.text()

        tab._on_clear_start_frame()
        assert tab.btn_pick_i2v.isEnabled() is False
        assert tab.btn_grab_img.isEnabled() is False
        assert tab.btn_clear_i2v.isHidden() is True
        assert tab._input_pil is None

        # Start async decode while idle, then switch to busy before completion
        tab.on_busy_changed(False)
        assert tab.btn_pick_i2v.isEnabled() is True
        assert tab.btn_grab_img.isEnabled() is True

        started = threading.Event()
        release = threading.Event()

        def _slow_open(path: str | Path, *, convert_rgb: bool = True) -> tuple[Image.Image | None, RecoveryInfo | None]:
            started.set()
            assert release.wait(timeout=5.0)
            return safe_open_image(path, convert_rgb=convert_rgb)

        monkeypatch.setattr(QFileDialog, "getOpenFileName", staticmethod(lambda *_a, **_kw: (str(sample_png), "Images (*.png)")))
        monkeypatch.setattr(video_tab_mod, "safe_open_image", _slow_open)

        tab._on_pick_start_frame()
        assert tab.btn_pick_i2v.isEnabled() is False
        assert tab.btn_grab_img.isEnabled() is False
        assert started.wait(timeout=2.0)

        tab.on_busy_changed(True)
        release.set()
        _wait_until(qapp, lambda: get_shared_ui_task_runner().active_count() == 0 and tab._input_pil is not None)
        assert "start_frame.png" in tab.lbl_i2v_info.text()
        assert tab.btn_pick_i2v.isEnabled() is False
        assert tab.btn_grab_img.isEnabled() is False

        tab.on_busy_changed(False)
        assert tab.btn_pick_i2v.isEnabled() is True
        assert tab.btn_grab_img.isEnabled() is True

        # 2) Text-only model capability gating + staged frame persistence + request payload gating
        tab.edit_prompt.setText("ocean waves at sunset")
        tab.on_model_loaded(
            {
                "model_id": "/models/wan_t2v.safetensors",
                "capabilities": {"is_video": True, "supports_image": False, "is_builtin": False},
            }
        )
        assert tab.btn_pick_i2v.isEnabled() is False
        assert tab.btn_grab_img.isEnabled() is False
        assert tab.btn_pick_i2v.toolTip() == VideoGenTab._I2V_TOOLTIP_DISABLED
        assert tab.btn_grab_img.toolTip() == VideoGenTab._I2V_TOOLTIP_DISABLED
        assert tab._input_pil is not None

        # Cross-tab handoff on text-only model updates label/preview but keeps buttons disabled
        tab.set_start_frame(Image.new("RGB", (20, 20), (30, 60, 90)), "Handed-off Frame")
        assert tab.btn_pick_i2v.isEnabled() is False
        assert tab.btn_grab_img.isEnabled() is False
        assert "Handed-off Frame" in tab.lbl_i2v_info.text()

        # Generate on text-only model omits input_image_pil
        tab._on_generate_clicked()
        assert len(emitted_kwargs) == 1
        assert emitted_kwargs[0]["input_image_pil"] is None

        # Switching to an I2V-capable model re-enables buttons and includes staged input_image_pil
        tab.on_model_loaded(
            {
                "model_id": "/models/wan_ti2v.safetensors",
                "capabilities": {"is_video": True, "supports_image": True, "is_builtin": False},
            }
        )
        assert tab.btn_pick_i2v.isEnabled() is True
        assert tab.btn_grab_img.isEnabled() is True
        assert tab.btn_pick_i2v.toolTip() == ""
        tab._on_generate_clicked()
        assert len(emitted_kwargs) == 2
        assert emitted_kwargs[1]["input_image_pil"] is not None

        # Clear while text-only keeps both buttons disabled
        tab.on_model_loaded(
            {
                "model_id": "/models/wan_t2v.safetensors",
                "capabilities": {"is_video": True, "supports_image": False, "is_builtin": False},
            }
        )
        tab._on_clear_start_frame()
        assert tab.btn_pick_i2v.isEnabled() is False
        assert tab.btn_grab_img.isEnabled() is False
        assert tab._input_pil is None
    finally:
        tab.close()


def test_comic_tab_picker_guards_busy_async_and_handoff(
    qapp: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tab = ComicTab(_make_mock_engine(), {"models": []}, {})
    sample_png = tmp_path / "comic_ref.png"
    Image.new("RGB", (24, 24), (80, 140, 200)).save(sample_png)

    try:
        # Busy disables btn_pick_ref and btn_clear_ref; handoff and clear must not re-enable btn_pick_ref
        tab.on_busy_changed(True)
        assert tab.btn_pick_ref.isEnabled() is False
        assert tab.btn_clear_ref.isEnabled() is False

        tab.set_reference_image(Image.new("RGB", (24, 24), (50, 60, 70)), "Panel 2")
        assert tab.btn_pick_ref.isEnabled() is False
        assert tab.btn_clear_ref.isEnabled() is False
        assert tab.btn_clear_ref.isHidden() is False
        assert "Panel 2" in tab.lbl_ref_info.text()

        tab._on_clear_ref()
        assert tab.btn_pick_ref.isEnabled() is False
        assert tab.btn_clear_ref.isHidden() is True
        assert tab._ref_pil is None

        # Start async decode while idle, enter busy before decode finishes -> stays disabled on completion
        tab.on_busy_changed(False)
        assert tab.btn_pick_ref.isEnabled() is True

        started = threading.Event()
        release = threading.Event()

        def _slow_open(path: str | Path, *, convert_rgb: bool = True) -> tuple[Image.Image | None, RecoveryInfo | None]:
            started.set()
            assert release.wait(timeout=5.0)
            return safe_open_image(path, convert_rgb=convert_rgb)

        monkeypatch.setattr(QFileDialog, "getOpenFileName", staticmethod(lambda *_a, **_kw: (str(sample_png), "Images (*.png)")))
        monkeypatch.setattr(comic_tab_mod, "safe_open_image", _slow_open)

        tab._on_pick_ref()
        assert tab.btn_pick_ref.isEnabled() is False
        assert started.wait(timeout=2.0)

        tab.on_busy_changed(True)
        release.set()
        _wait_until(qapp, lambda: get_shared_ui_task_runner().active_count() == 0 and tab._ref_pil is not None)
        assert "comic_ref.png" in tab.lbl_ref_info.text()
        assert tab.btn_pick_ref.isEnabled() is False

        # Exiting busy re-enables btn_pick_ref and btn_clear_ref
        tab.on_busy_changed(False)
        assert tab.btn_pick_ref.isEnabled() is True
        assert tab.btn_clear_ref.isEnabled() is True

        # Active decode keeps btn_pick_ref disabled even if on_busy_changed(False) fires mid-decode
        started2 = threading.Event()
        release2 = threading.Event()

        def _slow_open_2(path: str | Path, *, convert_rgb: bool = True) -> tuple[Image.Image | None, RecoveryInfo | None]:
            started2.set()
            assert release2.wait(timeout=5.0)
            return safe_open_image(path, convert_rgb=convert_rgb)

        monkeypatch.setattr(comic_tab_mod, "safe_open_image", _slow_open_2)
        tab._on_pick_ref()
        assert started2.wait(timeout=2.0)
        tab.on_busy_changed(False)
        assert tab.btn_pick_ref.isEnabled() is False
        release2.set()
        _wait_until(qapp, lambda: get_shared_ui_task_runner().active_count() == 0 and tab.btn_pick_ref.isEnabled())
    finally:
        tab.close()


def test_no_direct_picker_set_enabled_calls_in_tabs() -> None:
    """Verify no direct setEnabled calls remain on picker buttons in image, video, or comic tabs."""
    repo_root = Path(__file__).resolve().parent.parent
    protected_attrs = {"btn_pick_img", "btn_pick_i2v", "btn_grab_img", "btn_pick_ref"}
    for rel_path in ("tabs/image_tab.py", "tabs/video_tab.py", "tabs/comic_tab.py"):
        tree = ast.parse((repo_root / rel_path).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "setEnabled"
                and isinstance(node.func.value, ast.Attribute)
                and node.func.value.attr in protected_attrs
            ):
                pytest.fail(
                    f"Direct {node.func.value.attr}.setEnabled(...) call found in {rel_path}:{node.lineno}"
                )
