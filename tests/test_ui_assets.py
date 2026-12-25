"""Unit tests for extracted QSS, CSS, and HTML UI assets and exported constants."""
from __future__ import annotations

import importlib.util
import os
import sys
import types
from pathlib import Path
from typing import Any

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _install_optional_ml_stubs() -> None:
    """Stub heavy ML dependencies only when not installed in the environment."""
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

    for mod_name in ("diffusers", "transformers", "sentencepiece", "ftfy"):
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

from PySide6.QtWidgets import QApplication, QTextBrowser

import assets
import help_guide
import tabs
import tabs.common
import viewer
from assets import load_text_asset

ASSET_FILES = (
    "magic_mirror.qss",
    "viewer_dark.qss",
    "help/help.css",
    "help/model_cheat_sheet.html",
    "help/prompt_blueprints.html",
    "help/inspection_tools.html",
    "help/about.html",
)


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_load_text_asset_reads_all_files_and_caches() -> None:
    load_text_asset.cache_clear()
    for rel_path in ASSET_FILES:
        first = load_text_asset(rel_path)
        second = load_text_asset(rel_path)
        assert isinstance(first, str) and first.strip()
        assert first is second

    info = load_text_asset.cache_info()
    assert info.misses == len(ASSET_FILES)
    assert info.hits == len(ASSET_FILES)


def test_load_text_asset_works_outside_repo_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    load_text_asset.cache_clear()
    for rel_path in ASSET_FILES:
        content = load_text_asset(rel_path)
        assert isinstance(content, str) and len(content) > 0


def test_exported_stylesheets_preserve_selectors_and_tokens() -> None:
    assert isinstance(tabs.common.MAGIC_MIRROR_STYLE, str)
    assert tabs.MAGIC_MIRROR_STYLE == tabs.common.MAGIC_MIRROR_STYLE
    assert "MAGIC_MIRROR_STYLE" in tabs.__all__

    for selector in (
        "QWidget {",
        "QMainWindow {",
        "#PrimaryBtn {",
        "#TileFrame[selected=\"true\"] {",
        "QMenu {",
        "QMenu::item {",
        "QMenu::item:selected {",
        "QMenu::separator {",
        "QToolTip {",
    ):
        assert selector in tabs.common.MAGIC_MIRROR_STYLE

    for token in ("#090b12", "#101420", "#46e0cd", "#7c6cff", "#2b3654"):
        assert token in tabs.common.MAGIC_MIRROR_STYLE

    assert isinstance(viewer.DARK_STYLESHEET, str)
    for selector in (
        "QMainWindow, QWidget {",
        "QFrame#TileFrame[abSide=\"sculpted\"] {",
        "QPushButton#PrimaryBtn {",
        "QScrollBar:vertical {",
        "QStatusBar {",
    ):
        assert selector in viewer.DARK_STYLESHEET


def test_help_html_constants_preserve_style_wrapping_entities_and_utf8() -> None:
    assert help_guide._HTML_CSS.startswith("<style>\n")
    assert help_guide._HTML_CSS.endswith("</style>\n")
    assert "font-family:" in help_guide._HTML_CSS
    assert ".negbox {" in help_guide._HTML_CSS

    for html_const in (
        help_guide.MODEL_CHEAT_SHEET_HTML,
        help_guide.PROMPT_BLUEPRINTS_HTML,
        help_guide.INSPECTION_TOOLS_HTML,
    ):
        assert isinstance(html_const, str)
        assert html_const.startswith(help_guide._HTML_CSS)
        assert "<style>" in html_const and "</style>" in html_const

    # UTF-8 symbols and HTML entities in cheat sheet
    for expected in ("—", "×", "≤", "·", "&amp;", "&gt;", "896×1152", "Stay ≤1.1 MP"):
        assert expected in help_guide.MODEL_CHEAT_SHEET_HTML

    # UTF-8 arrows and escaped angle brackets in prompt blueprints
    for expected in ("→", "—", "&lt;", "&gt;", "&amp;", "Prompting Blueprints"):
        assert expected in help_guide.PROMPT_BLUEPRINTS_HTML

    # UTF-8 ellipsis, emoji, and entities in inspection tools
    for expected in ("…", "—", "&amp;", "&lt;20 ms", "model_forensics.py --all --weights"):
        assert expected in help_guide.INSPECTION_TOOLS_HTML

    about_raw = load_text_asset("help/about.html")
    for expected in ("<h2>About Magic Mirror</h2>", "&amp;", "hipBLASLt", "Safety Guard"):
        assert expected in about_raw


def test_help_about_dialog_loads_all_tabs_from_non_repo_cwd(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    load_text_asset.cache_clear()

    dialog = help_guide.HelpAboutDialog()
    try:
        assert dialog.tabs.count() == 4
        assert dialog.styleSheet() == tabs.common.MAGIC_MIRROR_STYLE

        # Verify About tab QTextBrowser contains the extracted About HTML
        about_tab = dialog.tabs.widget(help_guide.HelpAboutDialog.TAB_SHORTCUTS_ABOUT)
        browsers = about_tab.findChildren(QTextBrowser)
        assert len(browsers) == 1
        about_text = browsers[0].toPlainText()
        assert "About Magic Mirror" in about_text
        assert "AMD ROCm:" in about_text
        assert "Safety Guard:" in about_text
    finally:
        dialog.close()
        dialog.deleteLater()
        qapp.processEvents()
