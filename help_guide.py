"""In-app Help, Model Tuning Cheat Sheet, Prompt Blueprints, Shortcuts & About dialog for Magic Mirror."""
from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTabWidget,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from assets import load_text_asset
from tabs.common import MAGIC_MIRROR_STYLE


_HTML_CSS = f"<style>\n{load_text_asset('help/help.css')}</style>\n"
MODEL_CHEAT_SHEET_HTML = _HTML_CSS + load_text_asset("help/model_cheat_sheet.html")
PROMPT_BLUEPRINTS_HTML = _HTML_CSS + load_text_asset("help/prompt_blueprints.html")
INSPECTION_TOOLS_HTML = _HTML_CSS + load_text_asset("help/inspection_tools.html")


CLI_FORENSICS_CMD = "python model_forensics.py --all --weights"
COPY_CLI_BTN_LABEL = "Copy model_forensics.py CLI Command"

SHORTCUTS_ROWS: list[tuple[str, str]] = [
    ("Ctrl + 1 .. 5", "Switch workspace tabs (Image, Video, Comic & Sheet, Model Viewer 3D, Negative Sculpt)"),
    ("Ctrl + Enter", "Generate (or Stop) in the active tab"),
    ("Ctrl + F", "Focus word-search input (Model Viewer 3D tab)"),
    ("Ctrl + R", "New random seed / batch (Image & Video tabs)"),
    ("Ctrl + D", "A/B Compare vs Original (Image tab)"),
    ("Ctrl + S", "Save active tab output (Image PNG, Video MP4, Comic page, or Negative LoRA)"),
    ("Ctrl + Z", "Undo last erased concept (when focus is outside text inputs)"),
    ("Alt + 1 .. 6", "Image presets — Draft, Survey 3×3, Balanced, Detail, CPU Fast 256px, CPU Crisp 512px (Image tab)"),
    ("3D Drag / Right-Drag / Wheel", "Orbit / Pan / Zoom in Model Viewer 3D"),
    ("3D Shift + Click", "Drop a 3D Space Probe between words to blend & preview"),
    ("F1", "Open Help, Model Guide & Shortcuts"),
    ("Esc", "Cancel active generation or snippet resolution"),
]


class HelpAboutDialog(QDialog):
    """Tabbed Help, Model Tuning Cheat Sheet, Prompt Blueprints, Shortcuts & About dialog."""

    TAB_CHEAT_SHEET = 0
    TAB_PROMPTS = 1
    TAB_TOOLS = 2
    TAB_SHORTCUTS_ABOUT = 3

    def __init__(self, parent: Any = None, initial_tab: int = 0) -> None:
        super().__init__(parent)
        self.setWindowTitle("Magic Mirror — Help, Model Guide & About")
        self.resize(900, 660)
        self.setMinimumSize(680, 500)
        self.setStyleSheet(MAGIC_MIRROR_STYLE)
        self._build_ui()
        if 0 <= initial_tab < self.tabs.count():
            self.tabs.setCurrentIndex(initial_tab)

    def _make_browser(self, html: str, accessible_name: str = "") -> QTextBrowser:
        tb = QTextBrowser()
        tb.setOpenExternalLinks(False)
        tb.setHtml(html)
        if accessible_name:
            tb.setAccessibleName(accessible_name)
        tb.setStyleSheet(
            "QTextBrowser { background-color: #0b0e18; border: 1px solid #1e2538; border-radius: 10px; padding: 10px 14px; }"
        )
        return tb

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        hdr = QLabel("◈ MAGIC <span style='color:#46e0cd'>MIRROR</span> — Model Guide, Prompt Blueprints &amp; Help")
        hdr.setTextFormat(Qt.TextFormat.RichText)
        hdr.setStyleSheet("font-size: 16px; font-weight: 800; color: #f3f6ff;")
        root.addWidget(hdr)

        self.tabs = QTabWidget()
        self.tabs.setObjectName("MainTabs")
        self.tabs.setAccessibleName("Help and documentation tabs")
        hdr.setBuddy(self.tabs)

        # Tab 0: Model Cheat Sheet
        self.tabs.addTab(self._make_browser(MODEL_CHEAT_SHEET_HTML, "Model cheat sheet guide"), "📘 Model Cheat Sheet")

        # Tab 1: Prompt Blueprints
        self.tabs.addTab(self._make_browser(PROMPT_BLUEPRINTS_HTML, "Prompt blueprints guide"), "✍️ Prompt Blueprints")

        # Tab 2: Weight Inspection Tools + Copy CLI button
        tools_page = QWidget()
        tl = QVBoxLayout(tools_page)
        tl.setContentsMargins(0, 6, 0, 0)
        tl.setSpacing(8)
        tl.addWidget(self._make_browser(INSPECTION_TOOLS_HTML, "Weight inspection tools guide"), 1)
        cli_row = QHBoxLayout()
        self.btn_copy_cli = QPushButton(COPY_CLI_BTN_LABEL)
        self.btn_copy_cli.setObjectName("GhostBtn")
        self.btn_copy_cli.setAccessibleName("Copy model_forensics.py CLI command")
        self.btn_copy_cli.clicked.connect(self._copy_cli_command)
        self._copy_cli_reset_timer = QTimer(self)
        self._copy_cli_reset_timer.setSingleShot(True)
        self._copy_cli_reset_timer.timeout.connect(self._reset_copy_cli_label)
        self.finished.connect(self._copy_cli_reset_timer.stop)
        cli_row.addWidget(self.btn_copy_cli)
        cli_row.addStretch(1)
        tl.addLayout(cli_row)
        self.tabs.addTab(tools_page, "🔬 Weight Inspection Tools")

        # Tab 3: Shortcuts & About
        about_page = QWidget()
        al = QVBoxLayout(about_page)
        al.setContentsMargins(8, 10, 8, 8)
        al.setSpacing(12)

        sc_hdr = QLabel("<b>Keyboard &amp; 3D Workspace Shortcuts</b>")
        sc_hdr.setStyleSheet("font-size: 14px; color: #46e0cd;")
        al.addWidget(sc_hdr)

        grid = QGridLayout()
        grid.setHorizontalSpacing(18)
        grid.setVerticalSpacing(6)
        for r, (k, desc) in enumerate(SHORTCUTS_ROWS):
            lk = QLabel(f"<span style='color:#46e0cd; font-family:monospace'><b>{k}</b></span>")
            ld = QLabel(desc)
            ld.setStyleSheet("color:#cbd5ec;")
            ld.setWordWrap(True)
            grid.addWidget(lk, r, 0)
            grid.addWidget(ld, r, 1)
        grid.setColumnStretch(1, 1)
        al.addLayout(grid)

        about_browser = self._make_browser(_HTML_CSS + load_text_asset("help/about.html"), "About Magic Mirror")
        al.addWidget(about_browser, 1)
        self.tabs.addTab(about_page, "⌨️ Shortcuts & About")

        root.addWidget(self.tabs, 1)

        footer = QHBoxLayout()
        tip = QLabel("Tip: Press F1 anytime to open this guide · All text above is selectable & copyable.")
        tip.setObjectName("CardSub")
        btn_close = QPushButton("Close")
        btn_close.setObjectName("PrimaryBtn")
        btn_close.setAccessibleName("Close Help and About dialog")
        btn_close.clicked.connect(self.accept)
        footer.addWidget(tip, 1)
        footer.addWidget(btn_close)
        root.addLayout(footer)

    def _reset_copy_cli_label(self) -> None:
        self.btn_copy_cli.setText(COPY_CLI_BTN_LABEL)

    def _copy_cli_command(self) -> None:
        cb = QApplication.clipboard()
        if cb is not None:
            cb.setText(CLI_FORENSICS_CMD)
            self.btn_copy_cli.setText("✓ Copied CLI Command!")
            self._copy_cli_reset_timer.start(2000)
