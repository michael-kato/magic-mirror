"""Weight-Driven Prompt Generator workspace tab for Magic Mirror."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from backend_contracts import resolve_weight_inspection_capability
from domain_types import ModelFamily
from hosted_backend import is_hosted_status
from prompt_generator import (
    CATEGORY_ORDER,
    PROMPT_CATEGORY_POOLS,
    WeightPromptBank,
    WeightStylePreset,
    compose_prompt,
    roll_weighted_combination,
)

from .common import BaseWorkspaceTab, WorkspaceTabId


class _CategoryPromptCard(QFrame):
    """Single prompt category card with weight-ranked dropdown, top quick-pick chips, and lock toggle."""

    selection_changed = Signal(str, str)  # (category_key, phrase)

    def __init__(self, cat_key: str, title: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.cat_key = cat_key
        self.title = title
        self.setObjectName("MetaCard")
        self._chips_layout: QGridLayout | None = None
        self._build_ui()
        self.populate_unscored(PROMPT_CATEGORY_POOLS[cat_key])

    def _build_ui(self) -> None:
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 8, 10, 8)
        lay.setSpacing(6)

        hdr = QHBoxLayout()
        hdr.setSpacing(6)
        self.lbl_title = QLabel(self.title)
        self.lbl_title.setObjectName("SectionTitle")

        self.chk_lock = QCheckBox("Lock")
        self.chk_lock.setToolTip(f"Keep your {self.title} selection when applying presets or rolling")

        self.btn_clear = QPushButton("×")
        self.btn_clear.setObjectName("GhostBtn")
        self.btn_clear.setFixedWidth(26)
        self.btn_clear.setToolTip(f"Clear {self.title}")
        self.btn_clear.clicked.connect(self.clear_selection)

        hdr.addWidget(self.lbl_title, 1)
        hdr.addWidget(self.chk_lock)
        hdr.addWidget(self.btn_clear)
        lay.addLayout(hdr)

        self.combo = QComboBox()
        self.combo.setAccessibleName(f"{self.title} selector")
        self.combo.currentIndexChanged.connect(self._on_combo_changed)
        lay.addWidget(self.combo)

        self._chips_host = QWidget()
        self._chips_host.setStyleSheet("background: transparent;")
        self._chips_layout = QGridLayout(self._chips_host)
        self._chips_layout.setContentsMargins(0, 0, 0, 0)
        self._chips_layout.setSpacing(4)
        lay.addWidget(self._chips_host)

    def is_locked(self) -> bool:
        return self.chk_lock.isChecked()

    def current_phrase(self) -> str:
        return str(self.combo.currentData() or "").strip()

    def set_phrase(self, phrase: str) -> None:
        idx = self.combo.findData(phrase)
        self.combo.blockSignals(True)
        if idx >= 0:
            self.combo.setCurrentIndex(idx)
        elif not phrase:
            self.combo.setCurrentIndex(0)
        self.combo.blockSignals(False)

    def clear_selection(self) -> None:
        self.combo.setCurrentIndex(0)

    def _on_combo_changed(self, _idx: int) -> None:
        self.selection_changed.emit(self.cat_key, self.current_phrase())

    def _rebuild_chips(self, items: list[tuple[str, str]]) -> None:
        if self._chips_layout is None:
            return
        while self._chips_layout.count():
            it = self._chips_layout.takeAt(0)
            w = it.widget()
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()

        for i, (label, phrase) in enumerate(items[:4]):
            btn = QPushButton(label)
            btn.setObjectName("BoosterChip")
            btn.setToolTip(phrase)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _c=False, p=phrase: self._select_from_chip(p))
            r, c = divmod(i, 2)
            self._chips_layout.addWidget(btn, r, c)

    def _select_from_chip(self, phrase: str) -> None:
        idx = self.combo.findData(phrase)
        if idx >= 0:
            self.combo.setCurrentIndex(idx)

    def populate_unscored(self, pool: list[tuple[str, str]]) -> None:
        prev = self.current_phrase()
        self.combo.blockSignals(True)
        self.combo.clear()
        self.combo.addItem("— None —", "")
        for phrase, _sub in pool:
            short = phrase if len(phrase) <= 58 else phrase[:55] + "…"
            self.combo.addItem(short, phrase)
        if prev:
            idx = self.combo.findData(prev)
            if idx >= 0:
                self.combo.setCurrentIndex(idx)
        self.combo.blockSignals(False)
        chips = [
            (p if len(p) <= 24 else p[:22] + "…", p)
            for p, _sub in pool[:4]
        ]
        self._rebuild_chips(chips)

    def populate_weighted(self, options: list[Any]) -> None:
        prev = self.current_phrase()
        self.combo.blockSignals(True)
        self.combo.clear()
        self.combo.addItem("— None —", "")
        for opt in options:
            short = opt.phrase if len(opt.phrase) <= 52 else opt.phrase[:49] + "…"
            self.combo.addItem(f"[{opt.score:4.0f}] {short}", opt.phrase)
        if prev:
            idx = self.combo.findData(prev)
            if idx >= 0:
                self.combo.setCurrentIndex(idx)
        self.combo.blockSignals(False)
        chips = [
            (
                f"{opt.score:.0f} · {(opt.phrase if len(opt.phrase) <= 19 else opt.phrase[:17] + '…')}",
                opt.phrase,
            )
            for opt in options[:4]
        ]
        self._rebuild_chips(chips)


class PromptGeneratorTab(BaseWorkspaceTab):
    """Build prompts from real cross-attention weight rankings across 10 structured categories."""

    tab_id = WorkspaceTabId.PROMPT_GEN
    tab_title = "Prompt Generator"

    scan_weights_requested = Signal(bool)            # use_cache
    send_to_image_requested = Signal(str, str)       # (positive_prompt, negative_prompt)
    send_to_video_requested = Signal(str, str)       # (positive_prompt, negative_prompt)
    toast_requested = Signal(str)

    _SCAN_TOOLTIP_ENABLED = (
        "Encode all 10 prompt categories through the loaded model's text encoder and rank every option "
        "by real cross-attention W_k / W_v activation strength."
    )

    def __init__(self, engine: Any, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.engine = engine
        self._busy = False
        self._is_hosted = False
        self._supports_weight_inspection = True
        self._weight_inspection_reason = ""
        self._bank: WeightPromptBank | None = None
        self._cards: dict[str, _CategoryPromptCard] = {}
        self._preset_buttons: dict[str, QPushButton] = {}
        self._build_ui()
        self._sync_controls()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(8)

        # 1) Top Action Bar (Scan Model Weights + Style Presets + Format)
        top_card = QFrame()
        top_card.setObjectName("MetaCard")
        top_outer = QVBoxLayout(top_card)
        top_outer.setContentsMargins(10, 8, 10, 8)
        top_outer.setSpacing(6)

        row1 = QHBoxLayout()
        row1.setSpacing(8)

        self.btn_scan = QPushButton("🔬 Scan Model Weights")
        self.btn_scan.setObjectName("PrimaryBtn")
        self.btn_scan.setToolTip(self._SCAN_TOOLTIP_ENABLED)
        self.btn_scan.clicked.connect(lambda: self.scan_weights_requested.emit(True))

        self.btn_rescan = QPushButton("↻ Re-Scan")
        self.btn_rescan.setObjectName("GhostBtn")
        self.btn_rescan.setToolTip("Force a fresh cross-attention weight scan (bypass cache)")
        self.btn_rescan.clicked.connect(lambda: self.scan_weights_requested.emit(False))

        self.btn_randomize = QPushButton("🎲 Roll Top-Weighted")
        self.btn_randomize.setObjectName("TealBtn")
        self.btn_randomize.setToolTip(
            "Roll a fresh orthogonal combination from each category's top weight-ranked options (respects Locks)"
        )
        self.btn_randomize.clicked.connect(self._on_roll_clicked)

        lbl_fmt = QLabel("Format")
        lbl_fmt.setObjectName("MutedText")
        self.combo_format = QComboBox()
        self.combo_format.addItem("Auto (Model Style)", "auto")
        self.combo_format.addItem("Comma Tags", "tags")
        self.combo_format.addItem("Natural Prose", "prose")
        self.combo_format.currentIndexChanged.connect(self._rebuild_prompt_preview)

        self.lbl_status = QLabel("Load a local model and click 'Scan Model Weights' to pull weight-ranked presets.")
        self.lbl_status.setObjectName("CardSub")
        self.lbl_status.setWordWrap(True)

        row1.addWidget(self.btn_scan)
        row1.addWidget(self.btn_rescan)
        row1.addWidget(self.btn_randomize)
        row1.addSpacing(8)
        row1.addWidget(lbl_fmt)
        row1.addWidget(self.combo_format)
        row1.addSpacing(8)
        row1.addWidget(self.lbl_status, 1)
        top_outer.addLayout(row1)

        # Row 2: One-click Weight-Driven Style Presets
        row2 = QHBoxLayout()
        row2.setSpacing(6)
        lbl_presets = QLabel("Weight Presets:")
        lbl_presets.setObjectName("MutedText")
        row2.addWidget(lbl_presets)

        for key, label in (
            ("auto_synergy", "✨ Best Weight Synergy"),
            ("anime", "🎨 Anime / Illustration"),
            ("realistic", "📷 Photorealistic"),
            ("painterly", "🖌 Painterly / Concept"),
            ("cinematic_3d", "🎬 Cinematic 3D"),
        ):
            btn = QPushButton(label)
            btn.setObjectName("GhostBtn")
            btn.setEnabled(False)
            btn.clicked.connect(lambda _c=False, k=key: self._apply_style_preset(k))
            self._preset_buttons[key] = btn
            row2.addWidget(btn)
        row2.addStretch(1)
        top_outer.addLayout(row2)

        root.addWidget(top_card)

        # 2) Scrollable 2-Column Grid of All 10 Weight-Ranked Categories
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        grid_host = QWidget()
        grid = QGridLayout(grid_host)
        grid.setContentsMargins(0, 0, 4, 0)
        grid.setSpacing(8)

        for idx, (cat_key, cat_label) in enumerate(CATEGORY_ORDER):
            card = _CategoryPromptCard(cat_key, cat_label)
            card.selection_changed.connect(self._on_category_selection_changed)
            self._cards[cat_key] = card
            r, c = divmod(idx, 2)
            grid.addWidget(card, r, c)

        scroll.setWidget(grid_host)
        root.addWidget(scroll, 1)

        # 3) Bottom Live Prompt Composer & Handoff Bar
        out_card = QFrame()
        out_card.setObjectName("MetaCard")
        out_lay = QVBoxLayout(out_card)
        out_lay.setContentsMargins(10, 8, 10, 8)
        out_lay.setSpacing(6)

        prompt_row = QHBoxLayout()
        prompt_row.setSpacing(8)

        pos_col = QVBoxLayout()
        pos_col.setSpacing(3)
        lbl_pos = QLabel("Generated Positive Prompt")
        lbl_pos.setObjectName("MutedText")
        self.txt_positive = QPlainTextEdit()
        self.txt_positive.setMaximumHeight(68)
        self.txt_positive.setPlaceholderText(
            "Scan model weights and pick a style preset or category chips to compose a weight-tuned prompt…"
        )
        pos_col.addWidget(lbl_pos)
        pos_col.addWidget(self.txt_positive)

        neg_col = QVBoxLayout()
        neg_col.setSpacing(3)
        lbl_neg = QLabel("Matched Negative Prompt")
        lbl_neg.setObjectName("MutedText")
        self.txt_negative = QPlainTextEdit()
        self.txt_negative.setMaximumHeight(68)
        self.txt_negative.setPlaceholderText("Style-matched negative prompt appears here…")
        neg_col.addWidget(lbl_neg)
        neg_col.addWidget(self.txt_negative)

        prompt_row.addLayout(pos_col, 3)
        prompt_row.addLayout(neg_col, 2)
        out_lay.addLayout(prompt_row)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)

        self.btn_send_image = QPushButton("🖼 Send to Image Tab")
        self.btn_send_image.setObjectName("PrimaryBtn")
        self.btn_send_image.clicked.connect(self._on_send_image)

        self.btn_send_video = QPushButton("🎬 Send to Video Tab")
        self.btn_send_video.setObjectName("TealBtn")
        self.btn_send_video.clicked.connect(self._on_send_video)

        self.btn_copy = QPushButton("📋 Copy Prompt")
        self.btn_copy.setObjectName("GhostBtn")
        self.btn_copy.clicked.connect(self._on_copy_prompt)

        self.btn_clear_all = QPushButton("Clear All")
        self.btn_clear_all.setObjectName("GhostBtn")
        self.btn_clear_all.clicked.connect(self._on_clear_all)

        btn_row.addWidget(self.btn_send_image)
        btn_row.addWidget(self.btn_send_video)
        btn_row.addWidget(self.btn_copy)
        btn_row.addStretch(1)
        btn_row.addWidget(self.btn_clear_all)
        out_lay.addLayout(btn_row)

        root.addWidget(out_card)

        for btn in self.findChildren(QPushButton):
            btn.setCursor(Qt.CursorShape.PointingHandCursor)

    # ------------------------------------------------------------------
    # BaseWorkspaceTab Lifecycle Hooks
    # ------------------------------------------------------------------

    def set_busy(self, busy: bool) -> None:
        self._busy = bool(busy)
        self._sync_controls()

    def on_model_loaded(self, status: dict[str, Any]) -> None:
        pipe = getattr(self.engine, "pipe", None)
        mid = str(status.get("model_id") or "")
        self._is_hosted = is_hosted_status(status) or bool(getattr(pipe, "is_hosted", False))
        self._supports_weight_inspection, self._weight_inspection_reason = resolve_weight_inspection_capability(
            status,
            pipe=pipe,
            model_id=mid,
        )
        self._bank = None
        for cat_key, card in self._cards.items():
            card.populate_unscored(PROMPT_CATEGORY_POOLS[cat_key])
        if not self._supports_weight_inspection:
            self.lbl_status.setText(
                self._weight_inspection_reason
                or "Weight probing requires a local PyTorch model — download one via '⬇ Get Models'."
            )
        else:
            short = Path(mid).name if mid else "Active Model"
            self.lbl_status.setText(
                f"Model ready ({short}) — click 'Scan Model Weights' to rank all 10 categories from real weights."
            )
        self._sync_controls()

    def on_model_unloaded(self, status: dict[str, Any] | None = None) -> None:
        self._is_hosted = False
        self._supports_weight_inspection = True
        self._weight_inspection_reason = ""
        self._bank = None
        for cat_key, card in self._cards.items():
            card.populate_unscored(PROMPT_CATEGORY_POOLS[cat_key])
        self.lbl_status.setText("Load a local model and click 'Scan Model Weights' to pull weight-ranked presets.")
        self._sync_controls()

    def prompt_redaction_texts(self) -> list[str]:
        out: list[str] = []
        for box in (self.txt_positive, self.txt_negative):
            txt = box.toPlainText().strip()
            if txt:
                out.append(txt)
        return out

    # ------------------------------------------------------------------
    # Weight Bank Population & Preset Application
    # ------------------------------------------------------------------

    def set_weight_bank(self, bank: WeightPromptBank) -> None:
        self._bank = bank
        for cat_key, card in self._cards.items():
            opts = bank.categories.get(cat_key) or []
            if opts:
                card.populate_weighted(opts)

        # Update preset button labels with real mean activation scores
        preset_map = {p.key: p for p in bank.style_presets}
        for key, btn in self._preset_buttons.items():
            p: WeightStylePreset | None = preset_map.get(key)
            if p is not None:
                btn.setText(f"{p.label} ({p.mean_score:.0f})")
                btn.setToolTip(f"Mean cross-attention activation score: {p.mean_score:.1f}/100")

        top_style = bank.top_option("rendering_style")
        style_hint = f" · Top style: {top_style.phrase[:36]}" if top_style is not None else ""
        fmt_label = "Tags" if bank.preferred_format == "tags" else "Prose"
        self.lbl_status.setText(
            f"Scanned {bank.num_layers_probed}/{bank.total_layers} cross-attn layers · "
            f"Preferred format: {fmt_label}{style_hint}"
        )
        self._sync_controls()

        # Automatically apply Best Weight Synergy on first scan so the user immediately sees a live weight-built prompt
        if not self._current_selections():
            self._apply_style_preset("auto_synergy")

    def _sync_controls(self) -> None:
        can_scan = (not self._busy) and self._supports_weight_inspection
        self.btn_scan.setEnabled(can_scan)
        self.btn_rescan.setEnabled(can_scan)
        tip = (
            self._SCAN_TOOLTIP_ENABLED
            if self._supports_weight_inspection
            else (self._weight_inspection_reason or "Load a local PyTorch model first.")
        )
        self.btn_scan.setToolTip(tip)
        has_bank = self._bank is not None
        self.btn_randomize.setEnabled(has_bank and not self._busy)
        for btn in self._preset_buttons.values():
            btn.setEnabled(has_bank and not self._busy)

    def _current_selections(self) -> dict[str, str]:
        return {
            cat_key: card.current_phrase()
            for cat_key, card in self._cards.items()
            if card.current_phrase()
        }

    def _apply_selections_dict(self, selections: dict[str, str], *, respect_locks: bool = True) -> None:
        for cat_key, card in self._cards.items():
            if respect_locks and card.is_locked() and card.current_phrase():
                continue
            card.set_phrase(selections.get(cat_key, ""))
        self._rebuild_prompt_preview()

    def _apply_style_preset(self, preset_key: str) -> None:
        if self._bank is None:
            return
        preset = next((p for p in self._bank.style_presets if p.key == preset_key), None)
        if preset is None:
            return
        self._apply_selections_dict(preset.selections, respect_locks=True)
        self.toast_requested.emit(f"Applied weight preset: {preset.label}")

    def _on_roll_clicked(self) -> None:
        if self._bank is None:
            return
        locked = {
            cat_key: card.current_phrase()
            for cat_key, card in self._cards.items()
            if card.is_locked() and card.current_phrase()
        }
        rolled = roll_weighted_combination(self._bank, locked_selections=locked, top_k=5)
        self._apply_selections_dict(rolled, respect_locks=True)

    def _on_category_selection_changed(self, _cat_key: str, _phrase: str) -> None:
        self._rebuild_prompt_preview()

    def _rebuild_prompt_preview(self) -> None:
        selections = self._current_selections()
        fmt = str(self.combo_format.currentData() or "auto")
        family = str(getattr(self.engine, "family", ModelFamily.CUSTOM) or ModelFamily.CUSTOM)
        pos, neg = compose_prompt(selections, self._bank, format_mode=fmt, family=family)
        self.txt_positive.setPlainText(pos)
        self.txt_negative.setPlainText(neg)

    # ------------------------------------------------------------------
    # Output Actions
    # ------------------------------------------------------------------

    def _on_send_image(self) -> None:
        pos = self.txt_positive.toPlainText().strip()
        neg = self.txt_negative.toPlainText().strip()
        if not pos:
            self.toast_requested.emit("Select at least one category or apply a weight preset first")
            return
        self.send_to_image_requested.emit(pos, neg)

    def _on_send_video(self) -> None:
        pos = self.txt_positive.toPlainText().strip()
        neg = self.txt_negative.toPlainText().strip()
        if not pos:
            self.toast_requested.emit("Select at least one category or apply a weight preset first")
            return
        self.send_to_video_requested.emit(pos, neg)

    def _on_copy_prompt(self) -> None:
        pos = self.txt_positive.toPlainText().strip()
        if not pos:
            self.toast_requested.emit("Nothing to copy yet")
            return
        QApplication.clipboard().setText(pos)
        self.toast_requested.emit("Copied generated prompt to clipboard")

    def _on_clear_all(self) -> None:
        for card in self._cards.values():
            card.chk_lock.setChecked(False)
            card.set_phrase("")
        self._rebuild_prompt_preview()
