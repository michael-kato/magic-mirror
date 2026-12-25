"""Labs & Future Features workspace tab — System Safety Guard, live telemetry, cache manager, and modular hub."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, QThreadPool, Signal, Slot
from PySide6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
)

from model_atlas import clear_snippet_cache, get_cache_stats
from model_forensics import inspect_checkpoint
from resource_guard import ResourceGuard, ResourceSnapshot

from .common import BackgroundTask, BaseWorkspaceTab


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
        self._bg_signals: set[Any] = set()
        self._cache_stats_busy = False
        self._inspect_busy = False
        self._clear_cache_busy = False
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

        g_title = QLabel("🛡 System Safety Guard — Pre-Flight VRAM/RAM Admission & Live Watchdog")
        g_title.setObjectName("SectionTitle")
        self.chk_guard_enabled = QCheckBox("Guard Enabled (Blocks unsafe runs & auto-aborts on critical pressure)")
        self.chk_guard_enabled.setChecked(self.guard.policy.enabled)
        self.chk_guard_enabled.toggled.connect(self._on_policy_changed)

        self.lbl_live_telemetry = QLabel("Polling kernel sysfs & /proc/meminfo…")
        self.lbl_live_telemetry.setObjectName("StatusPill")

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

        # 2) Cache stats + Future Feature Slots
        top_row = QHBoxLayout()
        top_row.setSpacing(10)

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
        self.btn_refresh = QPushButton("Refresh Stats")
        self.btn_refresh.setObjectName("GhostBtn")
        self.btn_refresh.clicked.connect(self.refresh_diagnostics)
        self.btn_clear_snips = QPushButton("Clear Cached Snippets")
        self.btn_clear_snips.setObjectName("GhostBtn")
        self.btn_clear_snips.clicked.connect(self._on_clear_snippets)
        c_btns.addWidget(self.btn_refresh)
        c_btns.addWidget(self.btn_clear_snips)
        c_btns.addStretch(1)

        cl.addWidget(c_title)
        cl.addWidget(self.lbl_cache_stats)
        cl.addLayout(c_btns)
        top_row.addWidget(cache_card, 1)

        future_card = QFrame()
        future_card.setObjectName("SectionCard")
        fl = QVBoxLayout(future_card)
        fl.setContentsMargins(14, 12, 14, 12)
        fl.setSpacing(6)
        f_title = QLabel("Modular Tab Architecture — Ready for Future Requests")
        f_title.setObjectName("SectionTitle")
        f_body = QLabel(
            "Each workflow lives in its own isolated module under <code>tabs/</code>:<br>"
            "• <b>Image Generation</b> (<code>tabs/image_tab.py</code>)<br>"
            "• <b>Video Generation</b> (<code>tabs/video_tab.py</code>)<br>"
            "• <b>Model Viewer 3D</b> (<code>tabs/model_viewer_tab.py</code>)<br>"
            "• <b>Negative Sculpt</b> (<code>tabs/sculpt_tab.py</code>)<br>"
            "• <b>Future Tabs</b> — subclass <code>BaseWorkspaceTab</code> and register in <code>magic_mirror.py</code>."
        )
        f_body.setObjectName("CardSub")
        f_body.setWordWrap(True)
        fl.addWidget(f_title)
        fl.addWidget(f_body)
        top_row.addWidget(future_card, 1)
        root.addLayout(top_row)

        # 3) Model Text-Activation Prober + Active Diagnostics
        bottom_row = QHBoxLayout()
        bottom_row.setSpacing(10)

        probe_card = QFrame()
        probe_card.setObjectName("SectionCard")
        pl = QVBoxLayout(probe_card)
        pl.setContentsMargins(14, 12, 14, 12)
        pl.setSpacing(6)
        p_hdr = QHBoxLayout()
        p_title = QLabel("🔬 Model Text-Activation & Optimal Prompt Prober")
        p_title.setObjectName("SectionTitle")
        self.btn_probe = QPushButton("Probe Active Model")
        self.btn_probe.setObjectName("PrimaryBtn")
        self.btn_probe.setToolTip(
            "Measure cross-attention W_k/W_v alignment across prompt styles, positive boosters & negative anchors, "
            "plus inspect checkpoint metadata, optimal resolutions, CFG, CLIP Skip & SLG blocks"
        )
        self.btn_probe.clicked.connect(self.probe_model_requested.emit)
        self.btn_inspect_file = QPushButton("Inspect .safetensors…")
        self.btn_inspect_file.setObjectName("GhostBtn")
        self.btn_inspect_file.setToolTip(
            "Zero-VRAM forensic inspection of any local .safetensors file (metadata, trained tags, resolutions, CFG, CLIP Skip, SLG)"
        )
        self.btn_inspect_file.clicked.connect(self._on_inspect_safetensors)
        self.btn_apply_neg = QPushButton("Apply Negative")
        self.btn_apply_neg.setObjectName("GhostBtn")
        self.btn_apply_neg.setEnabled(False)
        self.btn_apply_neg.clicked.connect(self._on_apply_neg)
        self.btn_apply_combo = QPushButton("+ Append Best Combo")
        self.btn_apply_combo.setObjectName("GhostBtn")
        self.btn_apply_combo.setEnabled(False)
        self.btn_apply_combo.clicked.connect(self._on_apply_combo)
        p_hdr.addWidget(p_title, 1)
        p_hdr.addWidget(self.btn_probe)
        p_hdr.addWidget(self.btn_inspect_file)
        p_hdr.addWidget(self.btn_apply_neg)
        p_hdr.addWidget(self.btn_apply_combo)
        self.txt_probe = QPlainTextEdit()
        self.txt_probe.setReadOnly(True)
        self.txt_probe.setPlaceholderText(
            "Click 'Inspect .safetensors…' for instant zero-VRAM checkpoint forensics (trained tags, resolutions, CFG, CLIP Skip, SLG), "
            "or load any model and click 'Probe Active Model' to also measure live cross-attention W_k/W_v prompt & negative activations."
        )
        pl.addLayout(p_hdr)
        pl.addWidget(self.txt_probe, 1)
        bottom_row.addWidget(probe_card, 3)

        diag_card = QFrame()
        diag_card.setObjectName("SectionCard")
        dl = QVBoxLayout(diag_card)
        dl.setContentsMargins(14, 12, 14, 12)
        dl.setSpacing(6)
        d_title = QLabel("Active Engine & Loaded Model Diagnostics")
        d_title.setObjectName("SectionTitle")
        self.txt_diag = QPlainTextEdit()
        self.txt_diag.setReadOnly(True)
        dl.addWidget(d_title)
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
        snap = self.guard.latest()
        self.update_telemetry(snap)
        st = self.engine.get_status()
        self.txt_diag.setPlainText(json.dumps(st, indent=2, default=str))
        self._start_cache_stats_refresh()

    def _start_cache_stats_refresh(self) -> None:
        if self._cache_stats_busy:
            return
        self._cache_stats_busy = True
        self.btn_refresh.setEnabled(False)
        self.lbl_cache_stats.setText("Checking cache…")
        task = BackgroundTask(get_cache_stats)
        sig = task.signals
        self._bg_signals.add(sig)
        sig.result.connect(self._on_cache_stats_ready, Qt.ConnectionType.QueuedConnection)
        sig.error.connect(self._on_cache_stats_error, Qt.ConnectionType.QueuedConnection)
        sig.finished.connect(
            lambda s=sig: self._on_cache_stats_finished(s),
            Qt.ConnectionType.QueuedConnection,
        )
        QThreadPool.globalInstance().start(task)

    @Slot(object)
    def _on_cache_stats_ready(self, stats: Any) -> None:
        self.lbl_cache_stats.setText(
            f"Cached embedding atlases: {stats['atlas_count']}  ·  "
            f"Cached 3D image snippets: {stats['snippet_count']}  ·  "
            f"Disk usage: {stats['total_mb']:.2f} MB"
        )

    @Slot(object)
    def _on_cache_stats_error(self, exc: Any) -> None:
        self.lbl_cache_stats.setText(f"Failed to read cache stats: {exc}")

    def _on_cache_stats_finished(self, sig: Any) -> None:
        self._bg_signals.discard(sig)
        self._cache_stats_busy = False
        self.btn_refresh.setEnabled(not self._clear_cache_busy)

    def on_busy_changed(self, busy: bool, owner_tab_id: str | None = None) -> None:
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
        if self._inspect_busy:
            return
        default_dir = "/home/rawmeat/.comfy/ComfyUI/models"
        start_dir = default_dir if Path(default_dir).is_dir() else str(Path.home())
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Inspect Safetensors Checkpoint (Zero-VRAM Forensics)",
            start_dir,
            "Safetensors Models (*.safetensors);;All Files (*)",
        )
        if not path:
            return
        self._inspect_busy = True
        self.btn_inspect_file.setEnabled(False)
        self.txt_probe.setPlainText(f"Inspecting {Path(path).name}…")

        task = BackgroundTask(inspect_checkpoint, path, profile_weights=False)
        sig = task.signals
        self._bg_signals.add(sig)
        sig.result.connect(self._on_inspect_done, Qt.ConnectionType.QueuedConnection)
        sig.error.connect(
            lambda exc, p=path: self._on_inspect_error(p, exc),
            Qt.ConnectionType.QueuedConnection,
        )
        sig.finished.connect(
            lambda s=sig: self._on_inspect_finished(s),
            Qt.ConnectionType.QueuedConnection,
        )
        QThreadPool.globalInstance().start(task)

    @Slot(object)
    def _on_inspect_done(self, rep: Any) -> None:
        self.txt_probe.setPlainText(rep.format_report())

    def _on_inspect_error(self, path: str, exc: Any) -> None:
        self.txt_probe.setPlainText(f"Failed to inspect {path}:\n{exc}")

    def _on_inspect_finished(self, sig: Any) -> None:
        self._bg_signals.discard(sig)
        self._inspect_busy = False
        self.btn_inspect_file.setEnabled(True)

    def _on_clear_snippets(self) -> None:
        if self._clear_cache_busy:
            return
        reply = QMessageBox.question(
            self,
            "Clear Cached Snippets",
            "Delete all cached 3D image snippets from disk?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        self._clear_cache_busy = True
        self.btn_clear_snips.setEnabled(False)
        self.btn_refresh.setEnabled(False)
        self.lbl_cache_stats.setText("Clearing cached snippets…")

        task = BackgroundTask(clear_snippet_cache, None)
        sig = task.signals
        self._bg_signals.add(sig)
        sig.result.connect(self._on_clear_snippets_done, Qt.ConnectionType.QueuedConnection)
        sig.error.connect(self._on_clear_snippets_error, Qt.ConnectionType.QueuedConnection)
        sig.finished.connect(
            lambda s=sig: self._on_clear_snippets_finished(s),
            Qt.ConnectionType.QueuedConnection,
        )
        QThreadPool.globalInstance().start(task)

    @Slot(object)
    def _on_clear_snippets_done(self, count: Any) -> None:
        self.cache_cleared.emit(int(count))
        self.refresh_diagnostics()

    @Slot(object)
    def _on_clear_snippets_error(self, exc: Any) -> None:
        self.lbl_cache_stats.setText(f"Failed to clear cached snippets: {exc}")

    def _on_clear_snippets_finished(self, sig: Any) -> None:
        self._bg_signals.discard(sig)
        self._clear_cache_busy = False
        self.btn_clear_snips.setEnabled(True)
        self.btn_refresh.setEnabled(not self._cache_stats_busy)
