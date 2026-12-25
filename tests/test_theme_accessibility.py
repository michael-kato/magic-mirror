"""Automated WCAG 2.1 AA contrast, QSS state coverage, and Qt keyboard accessibility tests."""
from __future__ import annotations

import importlib.util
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
    if "torch" not in sys.modules and importlib.util.find_spec("torch") is None:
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
        if mod_name not in sys.modules and importlib.util.find_spec(mod_name) is None:
            sys.modules[mod_name] = _AnyAttrModule(mod_name)

    if "safetensors" not in sys.modules and importlib.util.find_spec("safetensors") is None:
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

from assets import load_text_asset
from help_guide import HelpAboutDialog
from resource_guard import ResourceGuard, ResourceSnapshot, VramProcess
from tabs.comic_tab import ComicTab
from tabs.common import (
    BUTTON_ID_SELECTORS,
    MAGIC_MIRROR_STYLE,
    THEME_ALPHA_TOKENS,
    THEME_TOKENS,
    build_magic_mirror_style,
)
from tabs.guard_dialog import SystemGuardDialog
from tabs.image_tab import ImageGenTab
from tabs.model_hub_dialog import ModelHubDialog
from tabs.model_viewer_tab import ModelViewerTab
from tabs.sculpt_tab import SculptTab
from tabs.video_tab import VideoGenTab

REQUIRED_BUTTON_IDS: tuple[str, ...] = (
    "#PrimaryBtn",
    "#TealBtn",
    "#StopBtn",
    "#EraseBtn",
    "#DangerBtn",
    "#GhostBtn",
    "#SegBtn",
    "#ChipBtn",
    "#PresetPill",
    "#GuardPillBtn",
    "#BoosterChip",
    "#DemoPillActionBtn",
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
    "QTableWidget",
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
    assert isinstance(THEME_ALPHA_TOKENS, dict)
    assert len(THEME_ALPHA_TOKENS) >= 6
    for key, val in THEME_ALPHA_TOKENS.items():
        assert re.fullmatch(r"rgba\(\s*\d+\s*,\s*\d+\s*,\s*\d+\s*,\s*\d+\s*\)", val), (
            f"Alpha token {key!r} has invalid rgba value {val!r}"
        )
    custom_alpha = build_magic_mirror_style(alpha_tokens={"overlay_toast_bg": "rgba(1, 2, 3, 200)"})
    assert "rgba(1, 2, 3, 200)" in custom_alpha
    raw_qss = load_text_asset("magic_mirror.qss")
    assert not re.search(r"#[0-9a-fA-F]{3,8}\b", raw_qss), "assets/magic_mirror.qss must not contain hardcoded hex colors"
    assert "rgba(" not in raw_qss, "assets/magic_mirror.qss must not contain hardcoded rgba(...) overlays"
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
        ("#DangerBtn", "danger_fg", "danger_bg"),
        ("#DangerBtn:hover:enabled", "danger_fg", "danger_hover_bg"),
        ("#DemoPillActionBtn", "demo_action_fg", "demo_action_bg"),
        ("#DemoPillActionBtn:hover:enabled", "demo_action_hover_fg", "accent_teal"),
        ("#GuardPillBtn[severity=warn]", "severity_warn_fg", "severity_warn_bg"),
        ("#GuardPillBtn[severity=warn]:hover:enabled", "severity_warn_hover_fg", "severity_warn_hover_bg"),
        ("#GuardPillBtn[severity=critical]", "severity_critical_fg", "severity_critical_bg"),
        ("#GuardPillBtn[severity=critical]:hover:enabled", "severity_critical_hover_fg", "severity_critical_hover_bg"),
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
        ("#DangerBtn", "#DangerBtn"),
        ("#DangerBtn", "#DangerBtn:hover:enabled"),
        ("#DangerBtn", "#DangerBtn:disabled"),
        ("#DemoPillActionBtn", "#DemoPillActionBtn"),
        ("#DemoPillActionBtn", "#DemoPillActionBtn:hover:enabled"),
        ("#DemoPillActionBtn", "#DemoPillActionBtn:disabled"),
        ("#GuardPillBtn", '#GuardPillBtn[severity="warn"]'),
        ("#GuardPillBtn", '#GuardPillBtn[severity="warn"]:hover:enabled'),
        ("#GuardPillBtn", '#GuardPillBtn[severity="critical"]'),
        ("#GuardPillBtn", '#GuardPillBtn[severity="critical"]:hover:enabled'),
        ("#GhostBtn", '#GhostBtn[severity="warn"]'),
        ("#GhostBtn", '#GhostBtn[severity="warn"]:hover:enabled'),
        ("#GhostBtn", '#GhostBtn[severity="critical"]'),
        ("#GhostBtn", '#GhostBtn[severity="critical"]:hover:enabled'),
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


def test_table_danger_and_severity_dark_rules_present() -> None:
    rules = parse_qss_rules(MAGIC_MIRROR_STYLE)
    required_selectors = (
        "#DangerBtn",
        "#DangerBtn:hover:enabled",
        "#DangerBtn:disabled",
        "#DangerBtn:focus",
        "#DemoPillActionBtn",
        "#DemoPillActionBtn:hover:enabled",
        "#DemoPillActionBtn:disabled",
        "#DemoPillActionBtn:focus",
        '#GuardPillBtn[severity="warn"]',
        '#GuardPillBtn[severity="warn"]:hover:enabled',
        '#GuardPillBtn[severity="critical"]',
        '#GuardPillBtn[severity="critical"]:hover:enabled',
        '#GhostBtn[severity="warn"]',
        '#GhostBtn[severity="warn"]:hover:enabled',
        '#GhostBtn[severity="critical"]',
        '#GhostBtn[severity="critical"]:hover:enabled',
        "QTableWidget",
        "QTableWidget:focus",
        "QTableWidget::item",
        "QTableWidget::item:selected",
        "QTableWidget::item:hover:!selected",
        "QHeaderView::section",
        "QTableCornerButton::section",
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


@pytest.mark.parametrize("btn_id", ("PrimaryBtn", "TealBtn", "EraseBtn", "DangerBtn", "GhostBtn", "DemoPillActionBtn"))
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


def test_telemetry_severity_properties_and_rendered_states(qapp: QApplication) -> None:
    import magic_mirror

    host = QWidget()
    host.setStyleSheet(MAGIC_MIRROR_STYLE)
    pill_health = QPushButton("Guard Active", host)
    pill_health.setObjectName("GuardPillBtn")
    pill_health.setProperty("severity", "")
    pill_health.resize(180, 32)
    pill_health.show()

    btn_evict_vram = QPushButton("Free VRAM", host)
    btn_evict_vram.setObjectName("GhostBtn")
    btn_evict_vram.setProperty("severity", "")
    btn_evict_vram.resize(140, 32)
    btn_evict_vram.show()

    stub_win = types.SimpleNamespace(
        engine=types.SimpleNamespace(device="cuda"),
        pill_health=pill_health,
        btn_evict_vram=btn_evict_vram,
        _guard_dialog=None,
        _set_widget_severity=magic_mirror.MagicMirrorWindow._set_widget_severity,
    )

    try:
        qapp.processEvents()
        ok_snap = ResourceSnapshot(timestamp=1.0, vram_total_gb=16.0, vram_used_gb=4.0, vram_free_gb=12.0, ram_avail_gb=24.0, health="ok")
        magic_mirror.MagicMirrorWindow._on_telemetry_snapshot(stub_win, ok_snap)
        qapp.processEvents()
        assert pill_health.property("severity") == ""
        assert btn_evict_vram.property("severity") == ""
        assert pill_health.styleSheet() == ""
        assert btn_evict_vram.styleSheet() == ""
        pill_ok_img = pill_health.grab().toImage()
        evict_ok_img = btn_evict_vram.grab().toImage()

        warn_snap = ResourceSnapshot(timestamp=2.0, vram_total_gb=16.0, vram_used_gb=14.0, vram_free_gb=2.0, ram_avail_gb=16.0, health="warn")
        magic_mirror.MagicMirrorWindow._on_telemetry_snapshot(stub_win, warn_snap)
        qapp.processEvents()
        assert pill_health.property("severity") == "warn"
        assert btn_evict_vram.property("severity") == "warn"
        assert pill_health.styleSheet() == ""
        assert btn_evict_vram.styleSheet() == ""
        pill_warn_img = pill_health.grab().toImage()
        evict_warn_img = btn_evict_vram.grab().toImage()
        assert pill_warn_img != pill_ok_img
        assert evict_warn_img != evict_ok_img

        crit_snap = ResourceSnapshot(timestamp=3.0, vram_total_gb=16.0, vram_used_gb=15.5, vram_free_gb=0.5, ram_avail_gb=8.0, health="critical")
        magic_mirror.MagicMirrorWindow._on_telemetry_snapshot(stub_win, crit_snap)
        qapp.processEvents()
        assert pill_health.property("severity") == "critical"
        assert btn_evict_vram.property("severity") == "critical"
        assert pill_health.styleSheet() == ""
        assert btn_evict_vram.styleSheet() == ""
        pill_crit_img = pill_health.grab().toImage()
        evict_crit_img = btn_evict_vram.grab().toImage()
        assert pill_crit_img != pill_warn_img
        assert evict_crit_img != evict_warn_img

        # App-level :disabled rule must still apply while severity="critical" is active
        pill_health.setEnabled(False)
        btn_evict_vram.setEnabled(False)
        qapp.processEvents()
        assert pill_health.grab().toImage() != pill_crit_img
        assert btn_evict_vram.grab().toImage() != evict_crit_img
        pill_health.setEnabled(True)
        btn_evict_vram.setEnabled(True)

        # CPU mode must keep btn_evict_vram in default styling even during warn/critical
        stub_win.engine.device = "cpu"
        cpu_crit_snap = ResourceSnapshot(timestamp=4.0, ram_total_gb=32.0, ram_avail_gb=2.0, health="critical", execution_device="cpu")
        magic_mirror.MagicMirrorWindow._on_telemetry_snapshot(stub_win, cpu_crit_snap)
        qapp.processEvents()
        assert pill_health.property("severity") == "critical"
        assert btn_evict_vram.property("severity") == ""
        assert pill_health.styleSheet() == ""
        assert btn_evict_vram.styleSheet() == ""
    finally:
        host.close()
        host.deleteLater()
        qapp.processEvents()


def test_secondary_dialogs_accessibility_and_zero_qss_warnings(qapp: QApplication) -> None:
    warnings: list[str] = []

    def _handler(msg_type: QtMsgType, _ctx: Any, message: str) -> None:
        if msg_type in (QtMsgType.QtWarningMsg, QtMsgType.QtCriticalMsg, QtMsgType.QtFatalMsg):
            if "stylesheet" in message.lower() or "could not parse" in message.lower():
                warnings.append(message)

    sample_procs = [
        VramProcess(pid=1001, name="magic_mirror", cmdline="python magic_mirror.py", vram_bytes=2 * 1024**3, source="test", is_self=True, can_signal=False),
        VramProcess(pid=2002, name="blender", cmdline="blender --render", vram_bytes=3 * 1024**3, source="test", is_self=False, can_signal=True),
    ]
    guard = ResourceGuard()
    stub_engine = types.SimpleNamespace(pipe=None, model_id=None, get_status=lambda: {"device": "cpu"})

    prev = qInstallMessageHandler(_handler)
    try:
        guard_dlg = SystemGuardDialog(stub_engine, guard, vram_scanner=lambda: sample_procs, confirm_evict=False)
        hub_dlg = ModelHubDialog()
        help_dlg = HelpAboutDialog()
        try:
            guard_dlg._apply_vram_processes(sample_procs)
            guard_dlg.show()
            hub_dlg.show()
            help_dlg.show()
            qapp.processEvents()

            for attr in (
                "btn_refresh_vram",
                "btn_unload_mirror",
                "tbl_vram_procs",
                "chk_force_kill",
                "btn_evict_selected",
                "btn_evict_all",
                "chk_guard_enabled",
                "spin_min_vram",
                "spin_min_ram",
                "spin_emerg_vram",
                "spin_max_other_gpu",
                "btn_refresh_stats",
                "btn_toggle_json",
                "btn_copy_json",
                "txt_diag",
            ):
                assert getattr(guard_dlg, attr).accessibleName().strip(), f"SystemGuardDialog.{attr} missing accessibleName()"
            row_evict_btn = guard_dlg.tbl_vram_procs.cellWidget(1, 5)
            assert isinstance(row_evict_btn, QPushButton)
            assert row_evict_btn.objectName() == "DangerBtn"
            assert row_evict_btn.accessibleName().strip()
            guard_buddies = [lbl for lbl in guard_dlg.findChildren(QLabel) if lbl.buddy() is not None]
            assert len(guard_buddies) >= 4

            for attr in (
                "btn_try_hosted",
                "tabs",
                "btn_cancel_dl",
                "btn_open_folder",
                "btn_rescan",
                "btn_close",
                "progress_bar",
                "edit_dest_dir",
                "edit_url_input",
                "edit_url_filename",
                "combo_url_subdir",
                "btn_url_download",
            ):
                assert getattr(hub_dlg, attr).accessibleName().strip(), f"ModelHubDialog.{attr} missing accessibleName()"
            hub_buddies = [lbl for lbl in hub_dlg.findChildren(QLabel) if lbl.buddy() is not None]
            assert len(hub_buddies) >= 4

            for attr in ("tabs", "btn_copy_cli"):
                assert getattr(help_dlg, attr).accessibleName().strip(), f"HelpAboutDialog.{attr} missing accessibleName()"
            for btn in help_dlg.findChildren(QPushButton):
                assert btn.accessibleName().strip(), f"HelpAboutDialog button {btn.text()!r} missing accessibleName()"
            help_buddies = [lbl for lbl in help_dlg.findChildren(QLabel) if lbl.buddy() is not None]
            assert len(help_buddies) >= 1
        finally:
            guard_dlg.close()
            guard_dlg.deleteLater()
            hub_dlg.close()
            hub_dlg.deleteLater()
            help_dlg.close()
            help_dlg.deleteLater()
            qapp.processEvents()
    finally:
        qInstallMessageHandler(prev)

    assert warnings == [], f"Qt emitted stylesheet warnings in secondary dialogs: {warnings}"
