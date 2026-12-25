"""System Guard & Diagnostics dialog — opened from the global top-bar Guard pill."""
from __future__ import annotations

import json
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QDialog,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from model_atlas import get_cache_stats
from resource_guard import ResourceGuard, ResourceSnapshot

from .common import MAGIC_MIRROR_STYLE


class SystemGuardDialog(QDialog):
    """Compact dialog for ResourceGuard policy controls, live telemetry, cache stats, and collapsible engine status JSON."""

    def __init__(self, engine: Any, guard: ResourceGuard, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.engine = engine
        self.guard = guard
        self.setWindowTitle("System Guard & Diagnostics")
        self.setMinimumSize(640, 400)
        self.resize(700, 440)
        self.setStyleSheet(MAGIC_MIRROR_STYLE)
        self._build_ui()
        self.refresh_diagnostics()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        # Header + Live Telemetry Pill
        hdr = QHBoxLayout()
        hdr.setSpacing(8)
        title = QLabel("🛡 System Guard & Diagnostics")
        title.setStyleSheet("font-size: 15px; font-weight: 700; color: #f3f6ff;")
        self.lbl_live_telemetry = QLabel("Polling kernel sysfs & /proc/meminfo…")
        self.lbl_live_telemetry.setObjectName("StatusPill")
        hdr.addWidget(title)
        hdr.addStretch(1)
        hdr.addWidget(self.lbl_live_telemetry)
        root.addLayout(hdr)

        # 1) ResourceGuard Policy Card
        guard_card = QFrame()
        guard_card.setObjectName("SectionCard")
        gl = QGridLayout(guard_card)
        gl.setContentsMargins(14, 12, 14, 12)
        gl.setSpacing(8)

        g_title = QLabel("Pre-Flight VRAM/RAM Admission & Live Watchdog")
        g_title.setObjectName("SectionTitle")

        self.chk_guard_enabled = QCheckBox("Guard Enabled (Blocks unsafe runs && auto-aborts on critical pressure)")
        self.chk_guard_enabled.setChecked(self.guard.policy.enabled)
        self.chk_guard_enabled.toggled.connect(self._on_policy_changed)

        self.spin_min_vram = QDoubleSpinBox()
        self.spin_min_vram.setRange(0.5, 8.0)
        self.spin_min_vram.setSingleStep(0.5)
        self.spin_min_vram.setSuffix(" GB")
        self.spin_min_vram.setValue(self.guard.policy.min_vram_free_gb)
        self.spin_min_vram.valueChanged.connect(self._on_policy_changed)

        self.spin_min_ram = QDoubleSpinBox()
        self.spin_min_ram.setRange(1.0, 24.0)
        self.spin_min_ram.setSingleStep(1.0)
        self.spin_min_ram.setSuffix(" GB")
        self.spin_min_ram.setValue(self.guard.policy.min_ram_avail_gb)
        self.spin_min_ram.valueChanged.connect(self._on_policy_changed)

        self.spin_emerg_vram = QDoubleSpinBox()
        self.spin_emerg_vram.setRange(0.3, 4.0)
        self.spin_emerg_vram.setSingleStep(0.15)
        self.spin_emerg_vram.setSuffix(" GB")
        self.spin_emerg_vram.setValue(self.guard.policy.emergency_vram_free_gb)
        self.spin_emerg_vram.valueChanged.connect(self._on_policy_changed)

        self.spin_max_other_gpu = QSpinBox()
        self.spin_max_other_gpu.setRange(40, 100)
        self.spin_max_other_gpu.setSuffix(" %")
        self.spin_max_other_gpu.setValue(self.guard.policy.max_other_gpu_busy_pct)
        self.spin_max_other_gpu.valueChanged.connect(self._on_policy_changed)

        gl.addWidget(g_title, 0, 0, 1, 4)
        gl.addWidget(self.chk_guard_enabled, 1, 0, 1, 4)
        gl.addWidget(QLabel("Min Free VRAM Reserve"), 2, 0)
        gl.addWidget(self.spin_min_vram, 2, 1)
        gl.addWidget(QLabel("Min Free RAM Reserve"), 2, 2)
        gl.addWidget(self.spin_min_ram, 2, 3)
        gl.addWidget(QLabel("Emergency Abort VRAM"), 3, 0)
        gl.addWidget(self.spin_emerg_vram, 3, 1)
        gl.addWidget(QLabel("Block if Other GPU >="), 3, 2)
        gl.addWidget(self.spin_max_other_gpu, 3, 3)
        root.addWidget(guard_card)

        # 2) Local Cache Disk Statistics Card (read-only stats; Clear Cards lives in Model Viewer 3D)
        cache_card = QFrame()
        cache_card.setObjectName("SectionCard")
        cl = QHBoxLayout(cache_card)
        cl.setContentsMargins(14, 10, 14, 10)
        cl.setSpacing(10)

        cache_info = QVBoxLayout()
        cache_info.setSpacing(3)
        c_title = QLabel("Local 3D Model Viewer Cache (100% Offline)")
        c_title.setObjectName("SectionTitle")
        self.lbl_cache_stats = QLabel("Checking cache…")
        self.lbl_cache_stats.setObjectName("CardSub")
        self.lbl_cache_stats.setWordWrap(True)
        cache_info.addWidget(c_title)
        cache_info.addWidget(self.lbl_cache_stats)

        self.btn_refresh_stats = QPushButton("Refresh Stats")
        self.btn_refresh_stats.setObjectName("GhostBtn")
        self.btn_refresh_stats.clicked.connect(self.refresh_diagnostics)

        cl.addLayout(cache_info, 1)
        cl.addWidget(self.btn_refresh_stats)
        root.addWidget(cache_card)

        # 3) Collapsible Raw Engine Status JSON
        diag_card = QFrame()
        diag_card.setObjectName("SectionCard")
        dl = QVBoxLayout(diag_card)
        dl.setContentsMargins(14, 10, 14, 10)
        dl.setSpacing(6)

        d_hdr = QHBoxLayout()
        self.btn_toggle_json = QPushButton("▸ Raw Engine Status JSON")
        self.btn_toggle_json.setObjectName("GhostBtn")
        self.btn_toggle_json.setCheckable(True)
        self.btn_toggle_json.toggled.connect(self._on_toggle_json)

        self.btn_copy_json = QPushButton("Copy JSON")
        self.btn_copy_json.setObjectName("GhostBtn")
        self.btn_copy_json.clicked.connect(self._on_copy_json)

        d_hdr.addWidget(self.btn_toggle_json)
        d_hdr.addStretch(1)
        d_hdr.addWidget(self.btn_copy_json)
        dl.addLayout(d_hdr)

        self.txt_diag = QPlainTextEdit()
        self.txt_diag.setReadOnly(True)
        self.txt_diag.setVisible(False)
        self.txt_diag.setMinimumHeight(150)
        dl.addWidget(self.txt_diag, 1)
        root.addWidget(diag_card, 1)

        # Footer Close Button
        footer = QHBoxLayout()
        footer.addStretch(1)
        btn_close = QPushButton("Close")
        btn_close.setObjectName("PrimaryBtn")
        btn_close.clicked.connect(self.accept)
        footer.addWidget(btn_close)
        root.addLayout(footer)

        for btn in self.findChildren(QPushButton):
            btn.setCursor(Qt.CursorShape.PointingHandCursor)

    def _on_policy_changed(self) -> None:
        p = self.guard.policy
        p.enabled = bool(self.chk_guard_enabled.isChecked())
        p.min_vram_free_gb = float(self.spin_min_vram.value())
        p.min_ram_avail_gb = float(self.spin_min_ram.value())
        p.emergency_vram_free_gb = float(self.spin_emerg_vram.value())
        p.max_other_gpu_busy_pct = int(self.spin_max_other_gpu.value())

    def _on_toggle_json(self, checked: bool) -> None:
        self.txt_diag.setVisible(checked)
        self.btn_toggle_json.setText("▾ Raw Engine Status JSON" if checked else "▸ Raw Engine Status JSON")
        if checked:
            self.refresh_diagnostics()
            self.resize(self.width(), max(self.height(), 580))

    def _build_diagnostics_status(self, snap: ResourceSnapshot | None = None) -> dict[str, Any]:
        st = dict(self.engine.get_status())
        if snap is None:
            snap = self.guard.latest()
        if snap is not None and snap.vram_used_gb is not None and snap.vram_total_gb is not None:
            st["vram_used_gb"] = round(snap.vram_used_gb, 2)
            st["vram_total_gb"] = round(snap.vram_total_gb, 2)
        return st

    def _on_copy_json(self) -> None:
        st = self._build_diagnostics_status()
        raw = json.dumps(st, indent=2, default=str)
        self.txt_diag.setPlainText(raw)
        QApplication.clipboard().setText(raw)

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

    def refresh_diagnostics(self) -> None:
        stats = get_cache_stats()
        self.lbl_cache_stats.setText(
            f"Cached embedding atlases: {stats['atlas_count']}  ·  "
            f"Cached 3D image snippets: {stats['snippet_count']}  ·  "
            f"Disk usage: {stats['total_mb']:.2f} MB"
        )
        snap = self.guard.latest()
        self.update_telemetry(snap)
        st = self._build_diagnostics_status(snap)
        self.txt_diag.setPlainText(json.dumps(st, indent=2, default=str))
