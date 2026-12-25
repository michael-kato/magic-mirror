"""Labs & Future Features workspace tab — System Safety Guard, live telemetry, cache manager, and modular hub."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
)

from model_atlas import clear_snippet_cache, get_cache_stats
from model_forensics import inspect_checkpoint
from resource_guard import ResourceGuard, ResourceSnapshot

from .common import BaseWorkspaceTab
from .guidance import format_engine_diagnostics, resolve_default_model_dir, tooltip


class LabsTab(BaseWorkspaceTab):
    """Dedicated tab for System Safety Guard controls, diagnostics, local caches, and future feature extensions."""

    tab_id = "labs"
    tab_title = "Labs & Future"

    cache_cleared = Signal(int)
    probe_model_requested = Signal()
    apply_recommended_neg_requested = Signal(str, bool)   # (neg_text, is_video)
    apply_recommended_combo_requested = Signal(str, bool) # (combo_text, is_video)

    def __init__(self, engine: Any, guard: ResourceGuard, parent: Any = None) -> None:
        super().__init__(parent)
        self.engine = engine
        self.guard = guard
        self._last_probe_report: Any = None
        self._last_diag_status: dict[str, Any] = {}
        self._build_ui()
        self.refresh_diagnostics()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(10)

        # 1) System Safety Guard & Hang Protection Card
        guard_card = QFrame()
        guard_card.setObjectName("SectionCard")
        gl = QGridLayout(guard_card)
        gl.setContentsMargins(14, 12, 14, 12)
        gl.setSpacing(8)

        g_title = QLabel("🛡 System Safety Guard — Memory Protection & Live Watchdog")
        g_title.setObjectName("SectionTitle")
        self.chk_guard_enabled = QCheckBox("Guard Enabled (Blocks unsafe runs & auto-aborts on critical pressure)")
        self.chk_guard_enabled.setChecked(self.guard.policy.enabled)
        self.chk_guard_enabled.setToolTip(tooltip("labs", "chk_guard_enabled"))
        self.chk_guard_enabled.toggled.connect(self._on_policy_changed)

        self.lbl_live_telemetry = QLabel("Reading system memory…")
        self.lbl_live_telemetry.setObjectName("StatusPill")

        self.spin_min_vram = QDoubleSpinBox()
        self.spin_min_vram.setRange(0.5, 8.0)
        self.spin_min_vram.setSingleStep(0.5)
        self.spin_min_vram.setSuffix(" GB")
        self.spin_min_vram.setValue(self.guard.policy.min_vram_free_gb)
        self.spin_min_vram.setToolTip(tooltip("labs", "spin_min_vram"))
        self.spin_min_vram.valueChanged.connect(self._on_policy_changed)

        self.spin_min_ram = QDoubleSpinBox()
        self.spin_min_ram.setRange(1.0, 24.0)
        self.spin_min_ram.setSingleStep(1.0)
        self.spin_min_ram.setSuffix(" GB")
        self.spin_min_ram.setValue(self.guard.policy.min_ram_avail_gb)
        self.spin_min_ram.setToolTip(tooltip("labs", "spin_min_ram"))
        self.spin_min_ram.valueChanged.connect(self._on_policy_changed)

        self.spin_emerg_vram = QDoubleSpinBox()
        self.spin_emerg_vram.setRange(0.3, 4.0)
        self.spin_emerg_vram.setSingleStep(0.15)
        self.spin_emerg_vram.setSuffix(" GB")
        self.spin_emerg_vram.setValue(self.guard.policy.emergency_vram_free_gb)
        self.spin_emerg_vram.setToolTip(tooltip("labs", "spin_emerg_vram"))
        self.spin_emerg_vram.valueChanged.connect(self._on_policy_changed)

        self.spin_max_other_gpu = QSpinBox()
        self.spin_max_other_gpu.setRange(40, 100)
        self.spin_max_other_gpu.setSuffix(" %")
        self.spin_max_other_gpu.setValue(self.guard.policy.max_other_gpu_busy_pct)
        self.spin_max_other_gpu.setToolTip(tooltip("labs", "spin_max_other_gpu"))
        self.spin_max_other_gpu.valueChanged.connect(self._on_policy_changed)

        gl.addWidget(g_title, 0, 0, 1, 4)
        gl.addWidget(self.lbl_live_telemetry, 0, 4, 1, 4)
        gl.addWidget(self.chk_guard_enabled, 1, 0, 1, 8)

        gl.addWidget(QLabel("Min Free VRAM Reserve"), 2, 0)
        gl.addWidget(self.spin_min_vram, 2, 1)
        gl.addWidget(QLabel("Min Free RAM Reserve"), 2, 2)
        gl.addWidget(self.spin_min_ram, 2, 3)
        gl.addWidget(QLabel("Emergency Abort VRAM"), 2, 4)
        gl.addWidget(self.spin_emerg_vram, 2, 5)
        gl.addWidget(QLabel("Block if Other GPU >="), 2, 6)
        gl.addWidget(self.spin_max_other_gpu, 2, 7)
        root.addWidget(guard_card)

        # 2) Cache stats
        cache_card = QFrame()
        cache_card.setObjectName("SectionCard")
        cl = QVBoxLayout(cache_card)
        cl.setContentsMargins(14, 12, 14, 12)
        cl.setSpacing(8)
        c_title = QLabel("Local 3D Model Viewer Cache (100% Offline)")
        c_title.setObjectName("SectionTitle")
        self.lbl_cache_stats = QLabel("Checking cache…")
        self.lbl_cache_stats.setObjectName("CardSub")
        self.lbl_cache_stats.setWordWrap(True)

        c_btns = QHBoxLayout()
        btn_refresh = QPushButton("Refresh Stats")
        btn_refresh.setObjectName("GhostBtn")
        btn_refresh.setToolTip(tooltip("labs", "btn_refresh"))
        btn_refresh.clicked.connect(self.refresh_diagnostics)
        btn_clear_snips = QPushButton("Clear Cached Snippets")
        btn_clear_snips.setObjectName("GhostBtn")
        btn_clear_snips.setToolTip(tooltip("labs", "btn_clear_snips"))
        btn_clear_snips.clicked.connect(self._on_clear_snippets)
        c_btns.addWidget(btn_refresh)
        c_btns.addWidget(btn_clear_snips)
        c_btns.addStretch(1)

        cl.addWidget(c_title)
        cl.addWidget(self.lbl_cache_stats)
        cl.addLayout(c_btns)
        root.addWidget(cache_card)

        # 3) Model Prompt Inspector + Active Diagnostics
        bottom_row = QHBoxLayout()
        bottom_row.setSpacing(10)

        probe_card = QFrame()
        probe_card.setObjectName("SectionCard")
        pl = QVBoxLayout(probe_card)
        pl.setContentsMargins(14, 12, 14, 12)
        pl.setSpacing(6)
        p_hdr = QHBoxLayout()
        p_title = QLabel("🔬 Prompt & Checkpoint Inspector")
        p_title.setObjectName("SectionTitle")
        self.btn_probe = QPushButton("Probe Active Model")
        self.btn_probe.setObjectName("PrimaryBtn")
        self.btn_probe.setToolTip(tooltip("labs", "btn_probe"))
        self.btn_probe.clicked.connect(self.probe_model_requested.emit)
        self.btn_inspect_file = QPushButton("Inspect .safetensors…")
        self.btn_inspect_file.setObjectName("GhostBtn")
        self.btn_inspect_file.setToolTip(tooltip("labs", "btn_inspect_file"))
        self.btn_inspect_file.clicked.connect(self._on_inspect_safetensors)
        self.btn_apply_neg = QPushButton("Apply Negative")
        self.btn_apply_neg.setObjectName("GhostBtn")
        self.btn_apply_neg.setEnabled(False)
        self.btn_apply_neg.setToolTip(tooltip("labs", "btn_apply_neg"))
        self.btn_apply_neg.clicked.connect(self._on_apply_neg)
        self.btn_apply_combo = QPushButton("+ Append Best Combo")
        self.btn_apply_combo.setObjectName("GhostBtn")
        self.btn_apply_combo.setEnabled(False)
        self.btn_apply_combo.setToolTip(tooltip("labs", "btn_apply_combo"))
        self.btn_apply_combo.clicked.connect(self._on_apply_combo)
        p_hdr.addWidget(p_title, 1)
        p_hdr.addWidget(self.btn_probe)
        p_hdr.addWidget(self.btn_inspect_file)
        p_hdr.addWidget(self.btn_apply_neg)
        p_hdr.addWidget(self.btn_apply_combo)
        self.txt_probe = QPlainTextEdit()
        self.txt_probe.setReadOnly(True)
        self.txt_probe.setPlaceholderText(
            "Click 'Inspect .safetensors…' for instant CPU-only checkpoint details (trained tags, recommended resolutions, and CFG), "
            "or load a model and click 'Probe Active Model' to test which prompt styles and negative anchors respond strongest."
        )
        pl.addLayout(p_hdr)
        pl.addWidget(self.txt_probe, 1)
        bottom_row.addWidget(probe_card, 3)

        diag_card = QFrame()
        diag_card.setObjectName("SectionCard")
        dl = QVBoxLayout(diag_card)
        dl.setContentsMargins(14, 12, 14, 12)
        dl.setSpacing(6)
        d_hdr = QHBoxLayout()
        d_title = QLabel("Active Engine & Loaded Model Diagnostics")
        d_title.setObjectName("SectionTitle")
        self.btn_copy_diag_json = QPushButton("Copy Raw JSON")
        self.btn_copy_diag_json.setObjectName("GhostBtn")
        self.btn_copy_diag_json.setToolTip(tooltip("labs", "btn_copy_diag_json"))
        self.btn_copy_diag_json.clicked.connect(self._on_copy_diag_json)
        d_hdr.addWidget(d_title, 1)
        d_hdr.addWidget(self.btn_copy_diag_json)
        self.txt_diag = QPlainTextEdit()
        self.txt_diag.setReadOnly(True)
        dl.addLayout(d_hdr)
        dl.addWidget(self.txt_diag, 1)
        bottom_row.addWidget(diag_card, 2)
        root.addLayout(bottom_row, 1)

    def on_activated(self) -> None:
        self.refresh_diagnostics()

    def on_model_loaded(self, _status: dict[str, Any]) -> None:
        self.refresh_diagnostics()

    def update_telemetry(self, snap: ResourceSnapshot) -> None:
        gtt = f" · GTT {snap.gtt_used_gb:.2f} GB" if snap.gtt_used_gb is not None else ""
        vram = (
            f"VRAM {snap.vram_used_gb:.2f}/{snap.vram_total_gb:.1f} GB ({snap.vram_free_gb:.2f} free)"
            if snap.vram_used_gb is not None and snap.vram_total_gb is not None and snap.vram_free_gb is not None
            else "VRAM n/a"
        )
        gpu = f" · GPU {snap.gpu_busy_pct}%" if snap.gpu_busy_pct is not None else ""
        temp = f" · {snap.gpu_temp_c:.0f}°C" if snap.gpu_temp_c is not None else ""
        self.lbl_live_telemetry.setText(
            f"[{snap.health.upper()}] {vram}{gtt} · RAM {snap.ram_avail_gb:.1f}/{snap.ram_total_gb:.0f} GB free{gpu}{temp}"
        )

    def _on_policy_changed(self) -> None:
        p = self.guard.policy
        p.enabled = bool(self.chk_guard_enabled.isChecked())
        p.min_vram_free_gb = float(self.spin_min_vram.value())
        p.min_ram_avail_gb = float(self.spin_min_ram.value())
        p.emergency_vram_free_gb = float(self.spin_emerg_vram.value())
        p.max_other_gpu_busy_pct = int(self.spin_max_other_gpu.value())

    def refresh_diagnostics(self) -> None:
        stats = get_cache_stats()
        self.lbl_cache_stats.setText(
            f"Cached embedding atlases: {stats['atlas_count']}  ·  "
            f"Cached 3D image snippets: {stats['snippet_count']}  ·  "
            f"Disk usage: {stats['total_mb']:.2f} MB"
        )
        snap = self.guard.latest()
        self.update_telemetry(snap)
        st = self.engine.get_status()
        self._last_diag_status = st if isinstance(st, dict) else {"status": st}
        self.txt_diag.setPlainText(format_engine_diagnostics(self._last_diag_status))
        self.btn_copy_diag_json.setText("Copy Raw JSON")

    def _on_copy_diag_json(self) -> None:
        cb = QApplication.clipboard()
        if cb is not None:
            cb.setText(json.dumps(self._last_diag_status, indent=2, default=str))
            self.btn_copy_diag_json.setText("✓ Copied JSON")

    def on_busy_changed(self, busy: bool) -> None:
        self.btn_probe.setEnabled(not busy)

    def set_probe_report(self, report: Any) -> None:
        self._last_probe_report = report
        self.txt_probe.setPlainText(getattr(report, "summary_text", str(report)))
        self.btn_apply_neg.setEnabled(bool(getattr(report, "recommended_negative", "")))
        self.btn_apply_combo.setEnabled(bool(getattr(report, "recommended_combo", None)))

    def _on_apply_neg(self) -> None:
        rep = self._last_probe_report
        if rep and getattr(rep, "recommended_negative", ""):
            self.apply_recommended_neg_requested.emit(rep.recommended_negative, bool(getattr(rep, "is_video", False)))

    def _on_apply_combo(self) -> None:
        rep = self._last_probe_report
        if rep and getattr(rep, "recommended_combo", None):
            self.apply_recommended_combo_requested.emit(", ".join(rep.recommended_combo), bool(getattr(rep, "is_video", False)))

    def _on_inspect_safetensors(self) -> None:
        start_dir = resolve_default_model_dir(prefer_comfy=True)
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Inspect Safetensors Checkpoint (Zero-VRAM Forensics)",
            start_dir,
            "Safetensors Models (*.safetensors);;All Files (*)",
        )
        if not path:
            return
        try:
            rep = inspect_checkpoint(path, profile_weights=False)
            self.txt_probe.setPlainText(rep.format_report())
        except Exception as exc:
            self.txt_probe.setPlainText(f"Failed to inspect {path}:\n{exc}")

    def _on_clear_snippets(self) -> None:
        n = clear_snippet_cache(None)
        self.refresh_diagnostics()
        self.cache_cleared.emit(n)
