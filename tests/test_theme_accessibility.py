"""Automated WCAG 2.1 AA contrast, QSS state coverage, and Qt keyboard accessibility tests."""
from __future__ import annotations

import os
import re
import sys
import types
from pathlib import Path
from typing import Any

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _install_optional_ml_stubs() -> None:
    """Allow headless Qt tests to run in environments without torch/diffusers installed."""
    if "torch" not in sys.modules:
        torch_stub = types.ModuleType("torch")
        torch_stub.cuda = types.SimpleNamespace(
            is_available=lambda: False,
            set_per_process_memory_fraction=lambda *_a, **_kw: None,
            empty_cache=lambda: None,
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

        class _NNStub(types.ModuleType):
            def __getattr__(self, name: str) -> Any:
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
            return object

    for mod_name in ("diffusers", "transformers"):
        if mod_name not in sys.modules:
            sys.modules[mod_name] = _AnyAttrModule(mod_name)

    if "safetensors" not in sys.modules:
        st_mod = types.ModuleType("safetensors")
        st_torch = types.ModuleType("safetensors.torch")
        st_torch.load_file = lambda *_a, **_kw: {}
        st_torch.save_file = lambda *_a, **_kw: None
        st_mod.torch = st_torch
        sys.modules["safetensors"] = st_mod
        sys.modules["safetensors.torch"] = st_torch


_install_optional_ml_stubs()

import pytest
from PySide6.QtCore import QtMsgType, qInstallMessageHandler
from PySide6.QtWidgets import QApplication, QLabel, QPushButton, QWidget

from tabs.comic_tab import ComicTab
from tabs.common import (
    BUTTON_ID_SELECTORS,
    MAGIC_MIRROR_STYLE,
    THEME_TOKENS,
    build_magic_mirror_style,
)
from tabs.image_tab import ImageGenTab
from tabs.model_viewer_tab import ModelViewerTab
from tabs.sculpt_tab import SculptTab
from tabs.video_tab import VideoGenTab

REQUIRED_BUTTON_IDS: tuple[str, ...] = (
    "#PrimaryBtn",
    "#TealBtn",
    "#StopBtn",
    "#EraseBtn",
    "#GhostBtn",
    "#SegBtn",
    "#ChipBtn",
    "#PresetPill",
    "#GuardPillBtn",
    "#BoosterChip",
    "#ErrorRetryBtn",
    "#ErrorCopyBtn",
)

REQUIRED_FOCUS_WIDGETS: tuple[str, ...] = (
    "QLineEdit",
    "QComboBox",
    "QSpinBox",
    "QDoubleSpinBox",
    "QPlainTextEdit",
    "QPushButton",
    "QCheckBox",
    "QSlider",
    "QTabWidget#MainTabs > QTabBar::tab",
    "QListWidget",
)

WCAG_AA_MIN_CONTRAST = 4.5


# ---------------------------------------------------------------------------
# WCAG 2.1 Contrast & QSS Parsing Helpers
# ---------------------------------------------------------------------------


def _hex_to_rgb(hex_color: str) -> tuple[float, float, float]:
    h = hex_color.strip().lstrip("#")
    assert len(h) == 6, f"Expected 6-digit hex color, got {hex_color!r}"
    return (
        int(h[0:2], 16) / 255.0,
        int(h[2:4], 16) / 255.0,
        int(h[4:6], 16) / 255.0,
    )


def _relative_luminance(hex_color: str) -> float:
    def _linearize(channel: float) -> float:
        return channel / 12.92 if channel <= 0.03928 else ((channel + 0.055) / 1.055) ** 2.4

    r, g, b = _hex_to_rgb(hex_color)
    return 0.2126 * _linearize(r) + 0.7152 * _linearize(g) + 0.0722 * _linearize(b)


def contrast_ratio(fg_hex: str, bg_hex: str) -> float:
    l1 = _relative_luminance(fg_hex)
    l2 = _relative_luminance(bg_hex)
    if l1 < l2:
        l1, l2 = l2, l1
    return (l1 + 0.05) / (l2 + 0.05)


def parse_qss_rules(qss: str) -> dict[str, dict[str, str]]:
    """Parse top-level QSS rule blocks into {selector: {prop: value}}."""
    cleaned = re.sub(r"/\*.*?\*/", "", qss, flags=re.S)
    rules: dict[str, dict[str, str]] = {}
    for match in re.finditer(r"([^{}]+)\{([^{}]*)\}", cleaned):
        raw_selectors, raw_body = match.group(1), match.group(2)
        props: dict[str, str] = {}
        for line in raw_body.split(";"):
            line = line.strip()
            if ":" not in line:
                continue
            prop, val = line.split(":", 1)
            props[prop.strip().lower()] = val.strip()
        for sel in raw_selectors.split(","):
            norm_sel = " ".join(sel.strip().split())
            if not norm_sel:
                continue
            rules.setdefault(norm_sel, {}).update(props)
    return rules


def _extract_hex(value: str) -> str:
    m = re.search(r"#[0-9a-fA-F]{6}\b", value)
    assert m is not None, f"No 6-digit hex color found in {value!r}"
    return m.group(0).lower()


@pytest.fixture(scope="session")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    app.setStyleSheet(MAGIC_MIRROR_STYLE)
    return app


def _make_stub_engine() -> Any:
    sculptor = types.SimpleNamespace(
        rules=[],
        head_scales={},
        global_lora_scale=1.0,
        reset_head_scales=lambda: None,
    )
    return types.SimpleNamespace(pipe=None, sculptor=sculptor)


# ---------------------------------------------------------------------------
# 1. Tokenized Theme Builder & Dark-Studio Identity
# ---------------------------------------------------------------------------


def test_theme_tokens_and_builder_export() -> None:
    assert isinstance(THEME_TOKENS, dict)
    assert len(THEME_TOKENS) >= 40
    for key, val in THEME_TOKENS.items():
        assert re.fullmatch(r"#[0-9a-fA-F]{6}", val), f"Token {key!r} has invalid hex value {val!r}"
    assert THEME_TOKENS["surface_base"].lower() == "#090b12"
    assert THEME_TOKENS["surface_card"].lower() == "#101420"
    assert MAGIC_MIRROR_STYLE == build_magic_mirror_style()
    assert MAGIC_MIRROR_STYLE == build_magic_mirror_style(THEME_TOKENS)
    custom = build_magic_mirror_style({"primary_bg": "#123456"})
    assert "#123456" in custom
    assert set(REQUIRED_BUTTON_IDS).issubset(set(BUTTON_ID_SELECTORS))


# ---------------------------------------------------------------------------
# 2. Unsupported CSS Properties Rejected (opacity, outline)
# ---------------------------------------------------------------------------


def test_qss_rejects_unsupported_opacity_and_outline() -> None:
    rules = parse_qss_rules(MAGIC_MIRROR_STYLE)
    for sel, props in rules.items():
        assert "opacity" not in props, f"Unsupported CSS 'opacity' found in selector {sel!r}"
        assert "outline" not in props, f"Unsupported CSS 'outline' shorthand found in selector {sel!r}"
    assert not re.search(r"(?i)\bopacity\s*:", MAGIC_MIRROR_STYLE)
    assert not re.search(r"(?i)\boutline\s*:", MAGIC_MIRROR_STYLE)


# ---------------------------------------------------------------------------
# 3. Disabled State Coverage for QPushButton and All 12 Button IDs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("selector", ("QPushButton", *REQUIRED_BUTTON_IDS))
def test_disabled_rules_exist_for_all_buttons(selector: str) -> None:
    rules = parse_qss_rules(MAGIC_MIRROR_STYLE)
    disabled_sel = f"{selector}:disabled"
    assert disabled_sel in rules, f"Missing :disabled QSS rule for {selector}"
    props = rules[disabled_sel]
    assert "background-color" in props, f"{disabled_sel} must declare background-color"
    assert "color" in props, f"{disabled_sel} must declare foreground color"
    assert "border" in props or "border-color" in props, f"{disabled_sel} must declare border styling"

    fg = _extract_hex(props["color"])
    bg = _extract_hex(props["background-color"])
    ratio = contrast_ratio(fg, bg)
    assert ratio >= WCAG_AA_MIN_CONTRAST, (
        f"{disabled_sel} contrast {ratio:.2f}:1 ({fg} on {bg}) is below WCAG AA {WCAG_AA_MIN_CONTRAST}:1"
    )


# ---------------------------------------------------------------------------
# 4. Focus Indicator Coverage for All 10 Interactive Widget Types
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("widget_sel", REQUIRED_FOCUS_WIDGETS)
def test_focus_rules_exist_for_all_interactive_widgets(widget_sel: str) -> None:
    rules = parse_qss_rules(MAGIC_MIRROR_STYLE)
    focus_sel = f"{widget_sel}:focus"
    assert focus_sel in rules, f"Missing :focus QSS rule for {widget_sel}"
    props = rules[focus_sel]
    assert any(k in props for k in ("border", "border-color", "color", "background-color")), (
        f"{focus_sel} must define a visible focus style"
    )


@pytest.mark.parametrize("btn_id", REQUIRED_BUTTON_IDS)
def test_focus_rules_exist_for_all_button_ids(btn_id: str) -> None:
    rules = parse_qss_rules(MAGIC_MIRROR_STYLE)
    focus_sel = f"{btn_id}:focus"
    assert focus_sel in rules, f"Missing :focus QSS rule for {btn_id}"
    assert "border" in rules[focus_sel] or "border-color" in rules[focus_sel]


# ---------------------------------------------------------------------------
# 5. WCAG 2.1 AA 4.5:1 Contrast Checks for All Button Tokens & QSS States
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "label,fg_key,bg_key",
    [
        ("QPushButton", "btn_fg", "btn_bg"),
        ("QPushButton:hover:enabled", "btn_fg", "btn_hover_bg"),
        ("QPushButton:disabled", "text_disabled", "surface_disabled"),
        ("#PrimaryBtn", "primary_fg", "primary_bg"),
        ("#PrimaryBtn:hover:enabled", "primary_fg", "primary_hover_bg"),
        ("#TealBtn", "teal_fg", "teal_bg"),
        ("#TealBtn:hover:enabled", "teal_fg", "teal_hover_bg"),
        ("#StopBtn", "stop_fg", "stop_bg"),
        ("#StopBtn:hover:enabled", "stop_fg", "stop_hover_bg"),
        ("#EraseBtn", "erase_fg", "erase_bg"),
        ("#EraseBtn:hover:enabled", "erase_fg", "erase_hover_bg"),
        ("#GhostBtn", "ghost_fg", "ghost_bg"),
        ("#GhostBtn:hover:enabled", "ghost_fg", "ghost_hover_bg"),
        ("#SegBtn", "seg_fg", "seg_bg"),
        ("#SegBtn:checked", "seg_checked_fg", "seg_checked_bg"),
        ("#ChipBtn", "chip_fg", "chip_bg"),
        ("#ChipBtn:checked", "chip_checked_fg", "chip_checked_bg"),
        ("#PresetPill", "preset_fg", "preset_bg"),
        ("#PresetPill:hover:enabled", "preset_hover_fg", "preset_hover_bg"),
        ("#GuardPillBtn", "guard_fg", "guard_bg"),
        ("#GuardPillBtn:hover:enabled", "guard_hover_fg", "guard_hover_bg"),
        ("#BoosterChip", "booster_fg", "booster_bg"),
        ("#BoosterChip:hover:enabled", "booster_hover_fg", "booster_hover_bg"),
        ("#ErrorRetryBtn", "error_retry_fg", "error_retry_bg"),
        ("#ErrorRetryBtn:hover:enabled", "error_retry_hover_fg", "error_retry_hover_bg"),
        ("#ErrorCopyBtn", "error_copy_fg", "error_copy_bg"),
        ("#ErrorCopyBtn:hover:enabled", "error_copy_hover_fg", "error_copy_hover_bg"),
        ("QCheckBox:disabled on base", "text_disabled", "surface_base"),
        ("QCheckBox:disabled on card", "text_disabled", "surface_card"),
    ],
)
def test_button_token_wcag_aa_contrast(label: str, fg_key: str, bg_key: str) -> None:
    fg = THEME_TOKENS[fg_key]
    bg = THEME_TOKENS[bg_key]
    ratio = contrast_ratio(fg, bg)
    assert ratio >= WCAG_AA_MIN_CONTRAST, (
        f"{label} contrast {ratio:.2f}:1 ({fg} on {bg}) fails WCAG 2.1 AA {WCAG_AA_MIN_CONTRAST}:1"
    )


def test_rendered_qss_button_selectors_pass_wcag_aa_contrast() -> None:
    rules = parse_qss_rules(MAGIC_MIRROR_STYLE)
    critical_states = [
        ("#PrimaryBtn", "#PrimaryBtn"),
        ("#PrimaryBtn", "#PrimaryBtn:hover:enabled"),
        ("#StopBtn", "#StopBtn"),
        ("#StopBtn", "#StopBtn:hover:enabled"),
        ("#EraseBtn", "#EraseBtn"),
        ("#EraseBtn", "#EraseBtn:hover:enabled"),
        ("QPushButton", "QPushButton:disabled"),
    ]
    for base_sel, state_sel in critical_states:
        base_props = rules[base_sel]
        state_props = rules[state_sel]
        fg = _extract_hex(state_props.get("color", base_props["color"]))
        bg = _extract_hex(state_props.get("background-color", base_props["background-color"]))
        ratio = contrast_ratio(fg, bg)
        assert ratio >= WCAG_AA_MIN_CONTRAST, (
            f"Emitted QSS rule {state_sel} contrast {ratio:.2f}:1 ({fg} on {bg}) < {WCAG_AA_MIN_CONTRAST}:1"
        )


# ---------------------------------------------------------------------------
# 6. Dark-Theme QCheckBox and QScrollBar Coverage
# ---------------------------------------------------------------------------


def test_checkbox_and_scrollbar_dark_rules_present() -> None:
    rules = parse_qss_rules(MAGIC_MIRROR_STYLE)
    required_selectors = (
        "QCheckBox",
        "QCheckBox:disabled",
        "QCheckBox:focus",
        "QCheckBox::indicator",
        "QCheckBox::indicator:checked",
        "QCheckBox::indicator:focus",
        "QCheckBox::indicator:disabled",
        "QScrollBar:vertical",
        "QScrollBar::handle:vertical",
        "QScrollBar::handle:vertical:hover",
        "QScrollBar::handle:vertical:disabled",
        "QScrollBar:horizontal",
        "QScrollBar::handle:horizontal",
        "QScrollBar::handle:horizontal:hover",
        "QScrollBar::handle:horizontal:disabled",
    )
    for sel in required_selectors:
        assert sel in rules, f"Missing dark-theme QSS rule: {sel}"


# ---------------------------------------------------------------------------
# 7. Headless Qt Runtime Stylesheet & Accessibility Verification
# ---------------------------------------------------------------------------


def test_qt_stylesheet_applies_without_warnings(qapp: QApplication) -> None:
    warnings: list[str] = []

    def _handler(msg_type: QtMsgType, _ctx: Any, message: str) -> None:
        if msg_type in (QtMsgType.QtWarningMsg, QtMsgType.QtCriticalMsg, QtMsgType.QtFatalMsg):
            if "stylesheet" in message.lower() or "could not parse" in message.lower():
                warnings.append(message)

    prev = qInstallMessageHandler(_handler)
    try:
        qapp.setStyleSheet(MAGIC_MIRROR_STYLE)
        probe = QPushButton("Test")
        probe.setObjectName("PrimaryBtn")
        probe.show()
        qapp.processEvents()
        probe.close()
    finally:
        qInstallMessageHandler(prev)
    assert warnings == [], f"Qt emitted stylesheet warnings: {warnings}"


@pytest.mark.parametrize("btn_id", ("PrimaryBtn", "TealBtn", "EraseBtn", "GhostBtn"))
def test_disabled_id_button_renders_distinct_pixels(qapp: QApplication, btn_id: str) -> None:
    btn = QPushButton("Action")
    btn.setObjectName(btn_id)
    btn.resize(160, 36)
    btn.show()
    qapp.processEvents()
    enabled_img = btn.grab().toImage()

    btn.setEnabled(False)
    qapp.processEvents()
    disabled_img = btn.grab().toImage()
    btn.close()

    assert enabled_img != disabled_img, f"#{btn_id} rendered identically when disabled"


def test_workspace_tabs_have_accessible_names_and_buddies(qapp: QApplication) -> None:
    engine = _make_stub_engine()
    local_assets: dict[str, Any] = {"models": [], "text_encoders": [], "vaes": []}

    tabs: list[tuple[str, QWidget, tuple[str, ...]]] = [
        (
            "ComicTab",
            ComicTab(engine, local_assets, {}, lambda: None),
            ("combo_model", "btn_load", "btn_gen", "edit_char", "edit_neg", "chk_labels", "btn_save_page", "btn_to_vid"),
        ),
        (
            "ImageGenTab",
            ImageGenTab(engine, local_assets, {}, lambda: None),
            ("combo_model", "btn_load", "edit_prompt", "spin_grid", "btn_gen", "slider_steps", "slider_cfg", "btn_save_img"),
        ),
        (
            "VideoGenTab",
            VideoGenTab(engine, local_assets, {}, lambda: None),
            ("combo_model", "btn_load", "edit_prompt", "btn_gen", "spin_frames", "spin_fps", "btn_vid_play", "btn_mp4"),
        ),
        (
            "ModelViewerTab",
            ModelViewerTab(engine),
            ("btn_sub_3d", "edit_search", "btn_search", "btn_scan", "btn_resolve_one", "btn_refine_crisp", "btn_erase", "list_matches"),
        ),
        (
            "SculptTab",
            SculptTab(engine),
            ("edit_erase", "spin_strength", "edit_target", "spin_rank", "edit_preserve", "btn_add", "list_rules", "slider_scale", "btn_save"),
        ),
    ]

    for tab_name, tab, attrs in tabs:
        try:
            for attr in attrs:
                widget = getattr(tab, attr)
                assert widget.accessibleName().strip(), f"{tab_name}.{attr} is missing accessibleName()"
            buddied_labels = [lbl for lbl in tab.findChildren(QLabel) if lbl.buddy() is not None]
            assert len(buddied_labels) >= 4, f"{tab_name} should wire setBuddy() on form labels (found {len(buddied_labels)})"
        finally:
            tab.close()
            tab.deleteLater()
    qapp.processEvents()
