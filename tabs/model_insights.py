"""Reusable inline Model Insights collapsible side drawer for Image and Video Generation tabs."""
from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

import model_hub
from backend_contracts import resolve_weight_inspection_capability
from model_forensics import CheckpointForensics, inspect_checkpoint

from .common import get_shared_ui_task_runner, submit_save_text_report
from .export_service import CATEGORY_REPORTS, ExportNameSpec, build_export_path, set_export_dir


def _short_res(forensics: CheckpointForensics | None) -> str:
    if forensics is None:
        return "—"
    if forensics.embedded_resolutions:
        return str(forensics.embedded_resolutions[0])[:16]
    if forensics.recommended_resolutions:
        first = str(forensics.recommended_resolutions[0][1])
        return first.split("(")[0].strip()[:16]
    return "—"


def _short_cfg(forensics: CheckpointForensics | None) -> str:
    if forensics is None or not forensics.recommended_cfg:
        return "—"
    m = re.search(r"(\d+(?:\.\d+)?(?:\s*[–-]\s*\d+(?:\.\d+)?)?)", forensics.recommended_cfg)
    return m.group(1).strip() if m else forensics.recommended_cfg[:14]


def _short_clip_skip(forensics: CheckpointForensics | None) -> str:
    if forensics is None or not forensics.clip_skip_advice:
        return "—"
    txt = forensics.clip_skip_advice
    m = re.search(r"(-?\d+)", txt)
    if "off" in txt.lower() or "none" in txt.lower() or "not used" in txt.lower():
        return "Off"
    if m:
        return m.group(1)
    return txt[:12]


class ModelInsightsDrawer(QFrame):
    """Collapsible inline drawer for checkpoint forensics, cross-attention probing, and one-click prompt application."""

    probe_model_requested = Signal()
    apply_negative_requested = Signal(str)
    append_prompt_requested = Signal(str)
    toast_requested = Signal(str)
    recovery_requested = Signal(object, object)

    _PROBE_TOOLTIP_ENABLED = (
        "Measure cross-attention W_k/W_v alignment across prompt styles, positive boosters & negative anchors"
    )

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("InsightsDrawer")
        self.setMinimumWidth(300)
        self._busy: bool = False
        self._supports_weight_inspection: bool = True
        self._weight_inspection_reason: str = ""
        self._last_probe_report: Any = None
        self._last_forensics: CheckpointForensics | None = None
        self._has_valid_report: bool = False
        self._recommended_neg: str = ""
        self._recommended_combo: str = ""
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(10)

        # Header + Primary Actions
        hdr = QHBoxLayout()
        hdr.setSpacing(6)
        lbl_title = QLabel("Model Insights")
        lbl_title.setStyleSheet("font-size: 14px; font-weight: 700; color: #f0f4ff; background: transparent;")

        self.btn_probe = QPushButton("Probe Active Model")
        self.btn_probe.setObjectName("PrimaryBtn")
        self.btn_probe.setToolTip(self._PROBE_TOOLTIP_ENABLED)
        self.btn_probe.clicked.connect(self.probe_model_requested.emit)

        self.btn_inspect_file = QPushButton("Inspect .safetensors…")
        self.btn_inspect_file.setObjectName("GhostBtn")
        self.btn_inspect_file.setToolTip(
            "Zero-VRAM forensic inspection of any local .safetensors file (metadata, trained tags, resolutions, CFG, CLIP Skip)"
        )
        self.btn_inspect_file.clicked.connect(self._on_inspect_safetensors)

        hdr.addWidget(lbl_title, 1)
        hdr.addWidget(self.btn_probe)
        hdr.addWidget(self.btn_inspect_file)
        root.addLayout(hdr)

        # Structured Checkpoint Metadata Strip (3 metric cards)
        lbl_meta = QLabel("Checkpoint Metadata")
        lbl_meta.setObjectName("MutedText")
        root.addWidget(lbl_meta)

        meta_grid = QGridLayout()
        meta_grid.setSpacing(6)
        self._meta_res_card, self.lbl_meta_res = self._make_meta_card("Trained Res", "—")
        self._meta_cfg_card, self.lbl_meta_cfg = self._make_meta_card("CFG Scale", "—", accent=True)
        self._meta_clip_card, self.lbl_meta_clip = self._make_meta_card("CLIP Skip", "—")
        meta_grid.addWidget(self._meta_res_card, 0, 0)
        meta_grid.addWidget(self._meta_cfg_card, 0, 1)
        meta_grid.addWidget(self._meta_clip_card, 0, 2)
        root.addLayout(meta_grid)

        # Ranked Top Positive Boosters (clickable chips)
        boost_hdr = QHBoxLayout()
        lbl_boost = QLabel("Top Positive Boosters")
        lbl_boost.setObjectName("MutedText")
        lbl_hint = QLabel("Click to append")
        lbl_hint.setStyleSheet("color: #46e0cd; font-size: 11px; font-weight: 600; background: transparent;")
        boost_hdr.addWidget(lbl_boost)
        boost_hdr.addStretch(1)
        boost_hdr.addWidget(lbl_hint)
        root.addLayout(boost_hdr)

        self._booster_container = QWidget()
        self._booster_container.setStyleSheet("background: transparent;")
        self._booster_grid = QGridLayout(self._booster_container)
        self._booster_grid.setContentsMargins(0, 0, 0, 0)
        self._booster_grid.setSpacing(5)
        root.addWidget(self._booster_container)
        self._set_boosters([])

        # Detailed Forensics / Probe Report Output
        report_hdr = QHBoxLayout()
        report_hdr.setSpacing(6)
        lbl_report = QLabel("Report")
        lbl_report.setObjectName("MutedText")

        self.btn_copy_report = QPushButton("Copy Report")
        self.btn_copy_report.setObjectName("GhostBtn")
        self.btn_copy_report.setEnabled(False)
        self.btn_copy_report.clicked.connect(self._on_copy_report)

        self.btn_export_report = QPushButton("Export Report")
        self.btn_export_report.setObjectName("GhostBtn")
        self.btn_export_report.setEnabled(False)
        self.btn_export_report.clicked.connect(self._on_export_report)

        self._copy_reset_timer = QTimer(self)
        self._copy_reset_timer.setSingleShot(True)
        self._copy_reset_timer.timeout.connect(lambda: self.btn_copy_report.setText("Copy Report"))

        report_hdr.addWidget(lbl_report)
        report_hdr.addStretch(1)
        report_hdr.addWidget(self.btn_copy_report)
        report_hdr.addWidget(self.btn_export_report)
        root.addLayout(report_hdr)

        self.txt_report = QPlainTextEdit()
        self.txt_report.setReadOnly(True)
        self.txt_report.setPlaceholderText(
            "Click 'Inspect .safetensors…' for instant zero-VRAM checkpoint forensics, "
            "or load a model and click 'Probe Active Model' to rank live cross-attention boosters and negatives."
        )
        self.txt_report.textChanged.connect(self._update_report_actions_enabled)
        root.addWidget(self.txt_report, 1)

        # Bottom Inline Action Buttons (apply directly to active tab without switching tabs)
        act_row = QHBoxLayout()
        act_row.setSpacing(8)
        self.btn_apply_neg = QPushButton("Apply Negative")
        self.btn_apply_neg.setObjectName("GhostBtn")
        self.btn_apply_neg.setEnabled(False)
        self.btn_apply_neg.clicked.connect(self._on_apply_neg)

        self.btn_apply_combo = QPushButton("+ Append Best Combo")
        self.btn_apply_combo.setObjectName("TealBtn")
        self.btn_apply_combo.setEnabled(False)
        self.btn_apply_combo.clicked.connect(self._on_apply_combo)

        act_row.addWidget(self.btn_apply_neg, 1)
        act_row.addWidget(self.btn_apply_combo, 1)
        root.addLayout(act_row)

        for btn in self.findChildren(QPushButton):
            btn.setCursor(Qt.CursorShape.PointingHandCursor)

    def _make_meta_card(self, title: str, value: str, accent: bool = False) -> tuple[QFrame, QLabel]:
        card = QFrame()
        card.setObjectName("MetaCard")
        cl = QVBoxLayout(card)
        cl.setContentsMargins(8, 6, 8, 6)
        cl.setSpacing(2)
        lbl_t = QLabel(title)
        lbl_t.setObjectName("MutedText")
        lbl_v = QLabel(value)
        lbl_v.setStyleSheet(
            f"font-size: 13px; font-weight: 700; color: {'#46e0cd' if accent else '#f0f4ff'}; background: transparent;"
        )
        cl.addWidget(lbl_t)
        cl.addWidget(lbl_v)
        return card, lbl_v

    def _update_metadata_cards(self, forensics: CheckpointForensics | None) -> None:
        self.lbl_meta_res.setText(_short_res(forensics))
        self.lbl_meta_cfg.setText(_short_cfg(forensics))
        self.lbl_meta_clip.setText(_short_clip_skip(forensics))
        if forensics is not None:
            self._meta_res_card.setToolTip(
                "\n".join(f"{k}: {v}" for k, v in forensics.recommended_resolutions) or "Trained resolution"
            )
            self._meta_cfg_card.setToolTip(forensics.recommended_cfg or "Recommended CFG")
            self._meta_clip_card.setToolTip(forensics.clip_skip_advice or "CLIP Skip guidance")

    def _set_boosters(self, phrases: list[str]) -> None:
        while self._booster_grid.count():
            item = self._booster_grid.takeAt(0)
            w = item.widget()
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()

        if not phrases:
            lbl = QLabel("Probe a loaded model or inspect a checkpoint to surface top tags & boosters.")
            lbl.setObjectName("MutedText")
            lbl.setWordWrap(True)
            self._booster_grid.addWidget(lbl, 0, 0, 1, 2)
            return

        for idx, phrase in enumerate(phrases[:6]):
            short = phrase if len(phrase) <= 28 else phrase[:26] + "…"
            btn = QPushButton(f"+ {short}")
            btn.setObjectName("BoosterChip")
            btn.setToolTip(f"Click to append to prompt: {phrase}")
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _c=False, p=phrase: self.append_prompt_requested.emit(p))
            r, c = divmod(idx, 2)
            self._booster_grid.addWidget(btn, r, c)

    def _sync_probe_button(self) -> None:
        can_probe = (not self._busy) and self._supports_weight_inspection
        self.btn_probe.setEnabled(can_probe)
        self.btn_probe.setToolTip(
            self._PROBE_TOOLTIP_ENABLED
            if self._supports_weight_inspection
            else (
                self._weight_inspection_reason
                or "Probing requires a local PyTorch checkpoint — download a local model via '⬇ Get Models'."
            )
        )

    def set_model_capabilities(
        self,
        status_or_caps: Mapping[str, Any] | None,
        *,
        pipe: Any = None,
        model_id: str | None = None,
    ) -> None:
        self._supports_weight_inspection, self._weight_inspection_reason = resolve_weight_inspection_capability(
            status_or_caps,
            pipe=pipe,
            model_id=model_id,
        )
        self._sync_probe_button()

    def set_busy(self, busy: bool) -> None:
        self._busy = bool(busy)
        self._sync_probe_button()

    def set_probe_report(self, report: Any) -> None:
        self._last_probe_report = report
        forensics = getattr(report, "forensics", None)
        self._last_forensics = forensics
        self._update_metadata_cards(forensics)

        boosters: list[str] = []
        top_pos = getattr(report, "top_positive", None) or []
        for ps in top_pos[:6]:
            phrase = getattr(ps, "phrase", "")
            if phrase:
                boosters.append(str(phrase))
        if not boosters and forensics is not None and forensics.top_trained_tags:
            boosters = [str(tag) for tag, _cnt in forensics.top_trained_tags[:6]]
        self._set_boosters(boosters)

        raw_report = getattr(report, "summary_text", str(report))
        report_text = "" if raw_report is None else str(raw_report)
        self._has_valid_report = bool(report_text.strip())
        self.txt_report.setPlainText(report_text)
        self._update_report_actions_enabled()

        rec_neg = str(getattr(report, "recommended_negative", "") or "")
        if not rec_neg and forensics is not None:
            rec_neg = str(forensics.negative_template or "")
        self._recommended_neg = rec_neg

        rec_combo_list = getattr(report, "recommended_combo", None) or []
        rec_combo = ", ".join(str(x) for x in rec_combo_list if str(x).strip())
        if not rec_combo and forensics is not None:
            rec_combo = str(forensics.positive_template or "")
        self._recommended_combo = rec_combo

        self.btn_apply_neg.setEnabled(bool(self._recommended_neg))
        self.btn_apply_combo.setEnabled(bool(self._recommended_combo))

    def set_forensics_report(self, forensics: CheckpointForensics) -> None:
        self._last_forensics = forensics
        self._update_metadata_cards(forensics)
        boosters = [str(tag) for tag, _cnt in (forensics.top_trained_tags or [])[:6]]
        self._set_boosters(boosters)
        report_text = forensics.format_report()
        self._has_valid_report = bool(report_text.strip())
        self.txt_report.setPlainText(report_text)
        self._update_report_actions_enabled()

        self._recommended_neg = str(forensics.negative_template or "")
        self._recommended_combo = str(forensics.positive_template or "")
        self.btn_apply_neg.setEnabled(bool(self._recommended_neg))
        self.btn_apply_combo.setEnabled(bool(self._recommended_combo))

    def _update_report_actions_enabled(self) -> None:
        has_text = self._has_valid_report and bool(self.txt_report.toPlainText().strip())
        self.btn_copy_report.setEnabled(has_text)
        self.btn_export_report.setEnabled(has_text)

    def _on_copy_report(self) -> None:
        if not self._has_valid_report:
            return
        text = self.txt_report.toPlainText()
        if not text.strip():
            return
        QApplication.clipboard().setText(text)
        self.btn_copy_report.setText("Copied")
        self._copy_reset_timer.start(1500)

    def _report_slug_source(self) -> str:
        if self._last_forensics is not None:
            for attr in ("filename", "path", "model_name"):
                val = str(getattr(self._last_forensics, attr, "") or "").strip()
                if val:
                    return Path(val).stem
        if self._last_probe_report is not None:
            val = str(getattr(self._last_probe_report, "model_id", "") or "").strip()
            if val:
                return Path(val).stem
        return "model_insights"

    def _on_export_report(self) -> None:
        if not self._has_valid_report:
            return
        text = self.txt_report.toPlainText()
        if not text.strip():
            return
        default_path = build_export_path(
            CATEGORY_REPORTS,
            ExportNameSpec(
                slug_source=self._report_slug_source(),
                ext="txt",
                fallback="model_insights",
            ),
        )
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Model Insights Report",
            default_path,
            "Text Report (*.txt);;Markdown Report (*.md);;All Files (*)",
        )
        if not path:
            return
        self.btn_export_report.setEnabled(False)

        def _on_saved(dest: Path) -> None:
            set_export_dir(CATEGORY_REPORTS, dest)
            self.toast_requested.emit(f"Saved report: {dest.name}")

        submit_save_text_report(
            path,
            text,
            owner=self,
            key="export_report",
            on_success=_on_saved,
            on_error=lambda info: self.recovery_requested.emit(info, self._on_export_report),
            on_finally=self._update_report_actions_enabled,
        )

    def closeEvent(self, event: Any) -> None:
        self.on_shutdown()
        super().closeEvent(event)

    def _on_apply_neg(self) -> None:
        if self._recommended_neg:
            self.apply_negative_requested.emit(self._recommended_neg)

    def _on_apply_combo(self) -> None:
        if self._recommended_combo:
            self.append_prompt_requested.emit(self._recommended_combo)

    def _resolve_inspect_start_dir(self) -> str:
        models_dir = model_hub.default_models_dir()
        if models_dir.is_dir():
            return str(models_dir)
        comfy_dir = Path.home() / ".comfy" / "ComfyUI" / "models"
        if comfy_dir.is_dir():
            return str(comfy_dir)
        return str(Path.home())

    def _on_inspect_safetensors_error(self, path: str, exc: Exception) -> None:
        self._has_valid_report = False
        self.txt_report.setPlainText(f"Failed to inspect {path}:\n{exc}")
        self._update_report_actions_enabled()

    def on_shutdown(self) -> None:
        """Stop drawer timers and invalidate any in-flight UiTaskRunner callbacks."""
        if hasattr(self, "_copy_reset_timer"):
            self._copy_reset_timer.stop()
        get_shared_ui_task_runner().invalidate_owner(self)

    def _on_inspect_safetensors(self) -> None:
        start_dir = self._resolve_inspect_start_dir()
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Inspect Safetensors Checkpoint (Zero-VRAM Forensics)",
            start_dir,
            "Safetensors Models (*.safetensors);;All Files (*)",
        )
        if not path:
            return
        self.btn_inspect_file.setEnabled(False)
        self._has_valid_report = False
        self.txt_report.setPlainText(f"Inspecting {Path(path).name}…")
        self._update_report_actions_enabled()
        get_shared_ui_task_runner().submit(
            lambda p=path: inspect_checkpoint(p, profile_weights=False),
            owner=self,
            key="inspect_safetensors",
            on_success=self.set_forensics_report,
            on_error=lambda exc, p=path: self._on_inspect_safetensors_error(p, exc),
            on_finally=lambda: self.btn_inspect_file.setEnabled(True),
        )
