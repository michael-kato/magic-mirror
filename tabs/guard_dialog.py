"""System Guard, VRAM Eviction Manager & Diagnostics dialog — opened from the global top bar."""
from __future__ import annotations

import json
import sys
from collections.abc import Callable, Sequence
from typing import Any

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QDialog,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from model_atlas import get_cache_stats
from resource_guard import (
    EvictResult,
    ResourceGuard,
    ResourceSnapshot,
    VramProcess,
    evict_vram_processes,
    list_vram_processes,
)

from .common import MAGIC_MIRROR_STYLE, get_shared_ui_task_runner
from .settings_store import MIN_VRAM_THRESHOLD_GAP_GB, AppSettingsStore, get_shared_settings_store

_EMERG_VRAM_MIN_GB = 0.3
_EMERG_VRAM_MAX_GB = 4.0


def _fmt_vram_bytes(nbytes: int) -> str:
    gb = nbytes / float(1024**3)
    if gb >= 0.95:
        return f"{gb:.2f} GB"
    mb = nbytes / (1024.0 * 1024.0)
    return f"{mb:.0f} MB"


class SystemGuardDialog(QDialog):
    """Dialog for VRAM process eviction, ResourceGuard policy controls, live telemetry, and engine status."""

    vram_changed = Signal(str)
    model_unloaded = Signal(object, object)  # (status, ResourceSnapshot | None)

    def __init__(
        self,
        engine: Any,
        guard: ResourceGuard,
        parent: QWidget | None = None,
        *,
        unload_model_cb: Callable[[], dict[str, Any] | None] | None = None,
        vram_scanner: Callable[[], list[VramProcess]] | None = None,
        vram_evictor: Callable[..., list[EvictResult]] | None = None,
        confirm_evict: bool = True,
        settings_store: AppSettingsStore | None = None,
    ) -> None:
        super().__init__(parent)
        self.engine = engine
        self.guard = guard
        self._unload_model_cb = unload_model_cb
        self._vram_scanner = vram_scanner or (lambda: list_vram_processes(min_mb=1.0))
        self._vram_evictor = vram_evictor or evict_vram_processes
        self._confirm_evict = bool(confirm_evict)
        self._settings_store: AppSettingsStore = (
            settings_store if settings_store is not None else get_shared_settings_store()
        )
        self._vram_procs: list[VramProcess] = []
        self._vram_scan_busy: bool = False
        self._cache_stats_busy: bool = False
        self._evict_busy: bool = False
        self._unload_busy: bool = False
        self._task_runner = get_shared_ui_task_runner()
        self.setWindowTitle("VRAM Manager & System Guard")
        self.setMinimumSize(720, 560)
        self.resize(820, 680)
        self.setStyleSheet(MAGIC_MIRROR_STYLE)
        self._build_ui()
        self.refresh_diagnostics()

    def done(self, result: int) -> None:
        self._task_runner.invalidate_owner(self)
        super().done(result)

    def closeEvent(self, event: Any) -> None:
        self._task_runner.invalidate_owner(self)
        super().closeEvent(event)

    def _has_loaded_model(self) -> bool:
        return getattr(self.engine, "pipe", None) is not None or bool(getattr(self.engine, "model_id", None))

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(16, 14, 16, 14)
        outer.setSpacing(10)

        # Header + Live Telemetry Pill
        hdr = QHBoxLayout()
        hdr.setSpacing(8)
        title = QLabel("🛡 VRAM Manager & System Guard")
        title.setStyleSheet("font-size: 15px; font-weight: 700; color: #f3f6ff;")
        telemetry_label = (
            "Polling Windows memory & GPU telemetry…"
            if sys.platform == "win32"
            else "Polling kernel sysfs & /proc/meminfo…"
        )
        self.lbl_live_telemetry = QLabel(telemetry_label)
        self.lbl_live_telemetry.setObjectName("StatusPill")
        hdr.addWidget(title)
        hdr.addStretch(1)
        hdr.addWidget(self.lbl_live_telemetry)
        outer.addLayout(hdr)

        # Scrollable main body so all sections remain accessible on smaller screens
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        body = QWidget()
        root = QVBoxLayout(body)
        root.setContentsMargins(0, 0, 4, 0)
        root.setSpacing(10)
        scroll.setWidget(body)
        outer.addWidget(scroll, 1)

        # 1) GPU VRAM Programs & Eviction Card
        vram_card = QFrame()
        vram_card.setObjectName("SectionCard")
        vl = QVBoxLayout(vram_card)
        vl.setContentsMargins(14, 12, 14, 12)
        vl.setSpacing(8)

        vhdr = QHBoxLayout()
        vhdr.setSpacing(8)
        v_title = QLabel("🧹 Programs Using GPU VRAM")
        v_title.setObjectName("SectionTitle")
        self.lbl_vram_summary = QLabel("Scanning GPU processes…")
        self.lbl_vram_summary.setObjectName("CardSub")

        self.btn_refresh_vram = QPushButton("Refresh")
        self.btn_refresh_vram.setObjectName("GhostBtn")
        self.btn_refresh_vram.setAccessibleName("Refresh GPU VRAM processes")
        self.btn_refresh_vram.clicked.connect(self.refresh_vram_processes)

        self.btn_unload_mirror = QPushButton("Unload Mirror Model")
        self.btn_unload_mirror.setObjectName("TealBtn")
        self.btn_unload_mirror.setAccessibleName("Unload Magic Mirror model from VRAM")
        self.btn_unload_mirror.setToolTip(
            "Unload Magic Mirror's currently loaded diffusion model and empty the PyTorch GPU cache"
        )
        self.btn_unload_mirror.setEnabled(self._has_loaded_model())
        self.btn_unload_mirror.clicked.connect(self._on_unload_mirror_model)

        vhdr.addWidget(v_title)
        vhdr.addWidget(self.lbl_vram_summary, 1)
        vhdr.addWidget(self.btn_refresh_vram)
        vhdr.addWidget(self.btn_unload_mirror)
        vl.addLayout(vhdr)

        self.tbl_vram_procs = QTableWidget(0, 6)
        self.tbl_vram_procs.setAccessibleName("Programs using GPU VRAM table")
        v_title.setBuddy(self.tbl_vram_procs)
        self.tbl_vram_procs.setHorizontalHeaderLabels(["", "PID", "Program", "VRAM", "Role", "Action"])
        self.tbl_vram_procs.verticalHeader().setVisible(False)
        self.tbl_vram_procs.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.tbl_vram_procs.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.tbl_vram_procs.setAlternatingRowColors(True)
        self.tbl_vram_procs.setMinimumHeight(160)
        self.tbl_vram_procs.setMaximumHeight(240)
        hh = self.tbl_vram_procs.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        hh.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        hh.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(5, QHeaderView.ResizeMode.ResizeToContents)
        self.tbl_vram_procs.setColumnWidth(0, 28)
        vl.addWidget(self.tbl_vram_procs)

        vact = QHBoxLayout()
        vact.setSpacing(8)
        force_label = "Force Kill if stuck" if sys.platform == "win32" else "Force Kill (SIGKILL) if stuck"
        self.chk_force_kill = QCheckBox(force_label)
        self.chk_force_kill.setAccessibleName("Force kill stuck GPU processes")
        self.chk_force_kill.setChecked(False)
        self.chk_force_kill.setToolTip(
            "When unchecked, sends graceful SIGTERM. Check to escalate to a forced termination if a GPU program refuses to exit."
        )

        self.btn_evict_selected = QPushButton("Evict Selected")
        self.btn_evict_selected.setObjectName("DangerBtn")
        self.btn_evict_selected.setAccessibleName("Evict selected GPU processes")
        self.btn_evict_selected.clicked.connect(self._on_evict_selected)

        self.btn_evict_all = QPushButton("Evict All User GPU Apps")
        self.btn_evict_all.setObjectName("DangerBtn")
        self.btn_evict_all.setAccessibleName("Evict all user GPU apps")
        self.btn_evict_all.setToolTip(
            "Terminate all non-system user programs holding VRAM (never kills Magic Mirror or your desktop compositor)"
        )
        self.btn_evict_all.clicked.connect(self._on_evict_all_user_apps)

        vact.addWidget(self.chk_force_kill)
        vact.addStretch(1)
        vact.addWidget(self.btn_evict_selected)
        vact.addWidget(self.btn_evict_all)
        vl.addLayout(vact)

        self.lbl_evict_result = QLabel("")
        self.lbl_evict_result.setObjectName("CardSub")
        self.lbl_evict_result.setWordWrap(True)
        self.lbl_evict_result.setVisible(False)
        vl.addWidget(self.lbl_evict_result)

        root.addWidget(vram_card)

        # 2) ResourceGuard Policy Card
        guard_card = QFrame()
        guard_card.setObjectName("SectionCard")
        gl = QGridLayout(guard_card)
        gl.setContentsMargins(14, 12, 14, 12)
        gl.setSpacing(8)

        g_title = QLabel("Pre-Flight VRAM/RAM Admission & Live Watchdog")
        g_title.setObjectName("SectionTitle")

        self.chk_guard_enabled = QCheckBox("Guard Enabled (Blocks unsafe runs && auto-aborts on critical pressure)")
        self.chk_guard_enabled.setAccessibleName("Enable System Guard pre-flight and watchdog")
        self.chk_guard_enabled.setChecked(self.guard.policy.enabled)
        self.chk_guard_enabled.toggled.connect(self._on_policy_changed)

        self.spin_min_vram = QDoubleSpinBox()
        self.spin_min_vram.setAccessibleName("Minimum free VRAM reserve in gigabytes")
        self.spin_min_vram.setRange(0.5, 8.0)
        self.spin_min_vram.setSingleStep(0.5)
        self.spin_min_vram.setSuffix(" GB")
        self.spin_min_vram.setValue(self.guard.policy.min_vram_free_gb)

        self.spin_min_ram = QDoubleSpinBox()
        self.spin_min_ram.setAccessibleName("Minimum free system RAM reserve in gigabytes")
        self.spin_min_ram.setRange(1.0, 24.0)
        self.spin_min_ram.setSingleStep(1.0)
        self.spin_min_ram.setSuffix(" GB")
        self.spin_min_ram.setValue(self.guard.policy.min_ram_avail_gb)
        self.spin_min_ram.valueChanged.connect(self._on_policy_changed)

        self.spin_emerg_vram = QDoubleSpinBox()
        self.spin_emerg_vram.setAccessibleName("Emergency abort VRAM threshold in gigabytes")
        self.spin_emerg_vram.setRange(_EMERG_VRAM_MIN_GB, _EMERG_VRAM_MAX_GB)
        self.spin_emerg_vram.setSingleStep(0.15)
        self.spin_emerg_vram.setSuffix(" GB")
        self.spin_emerg_vram.setValue(self.guard.policy.emergency_vram_free_gb)
        self._sync_emerg_vram_bounds()
        self.spin_min_vram.valueChanged.connect(self._on_policy_changed)
        self.spin_emerg_vram.valueChanged.connect(self._on_policy_changed)

        self.spin_max_other_gpu = QSpinBox()
        self.spin_max_other_gpu.setAccessibleName("Maximum other GPU utilization percent before blocking")
        self.spin_max_other_gpu.setRange(40, 100)
        self.spin_max_other_gpu.setSuffix(" %")
        self.spin_max_other_gpu.setValue(self.guard.policy.max_other_gpu_busy_pct)
        self.spin_max_other_gpu.valueChanged.connect(self._on_policy_changed)

        lbl_min_vram = QLabel("Min Free VRAM Reserve")
        lbl_min_vram.setBuddy(self.spin_min_vram)
        lbl_min_ram = QLabel("Min Free RAM Reserve")
        lbl_min_ram.setBuddy(self.spin_min_ram)
        lbl_emerg_vram = QLabel("Emergency Abort VRAM")
        lbl_emerg_vram.setBuddy(self.spin_emerg_vram)
        lbl_max_other_gpu = QLabel("Block if Other GPU >=")
        lbl_max_other_gpu.setBuddy(self.spin_max_other_gpu)

        gl.addWidget(g_title, 0, 0, 1, 4)
        gl.addWidget(self.chk_guard_enabled, 1, 0, 1, 4)
        gl.addWidget(lbl_min_vram, 2, 0)
        gl.addWidget(self.spin_min_vram, 2, 1)
        gl.addWidget(lbl_min_ram, 2, 2)
        gl.addWidget(self.spin_min_ram, 2, 3)
        gl.addWidget(lbl_emerg_vram, 3, 0)
        gl.addWidget(self.spin_emerg_vram, 3, 1)
        gl.addWidget(lbl_max_other_gpu, 3, 2)
        gl.addWidget(self.spin_max_other_gpu, 3, 3)
        root.addWidget(guard_card)

        # 3) Local Cache Disk Statistics Card (read-only stats; Clear Cards lives in Model Viewer 3D)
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
        self.btn_refresh_stats.setAccessibleName("Refresh System Guard and cache statistics")
        self.btn_refresh_stats.clicked.connect(self.refresh_diagnostics)

        cl.addLayout(cache_info, 1)
        cl.addWidget(self.btn_refresh_stats)
        root.addWidget(cache_card)

        # 4) Collapsible Raw Engine Status JSON
        diag_card = QFrame()
        diag_card.setObjectName("SectionCard")
        dl = QVBoxLayout(diag_card)
        dl.setContentsMargins(14, 10, 14, 10)
        dl.setSpacing(6)

        d_hdr = QHBoxLayout()
        self.btn_toggle_json = QPushButton("▸ Raw Engine Status JSON")
        self.btn_toggle_json.setObjectName("GhostBtn")
        self.btn_toggle_json.setAccessibleName("Toggle raw engine status JSON")
        self.btn_toggle_json.setCheckable(True)
        self.btn_toggle_json.toggled.connect(self._on_toggle_json)

        self.btn_copy_json = QPushButton("Copy JSON")
        self.btn_copy_json.setObjectName("GhostBtn")
        self.btn_copy_json.setAccessibleName("Copy raw engine status JSON to clipboard")
        self.btn_copy_json.clicked.connect(self._on_copy_json)

        self._copy_reset_timer = QTimer(self)
        self._copy_reset_timer.setSingleShot(True)
        self._copy_reset_timer.timeout.connect(lambda: self.btn_copy_json.setText("Copy JSON"))

        d_hdr.addWidget(self.btn_toggle_json)
        d_hdr.addStretch(1)
        d_hdr.addWidget(self.btn_copy_json)
        dl.addLayout(d_hdr)

        self.txt_diag = QPlainTextEdit()
        self.txt_diag.setAccessibleName("Raw engine status JSON")
        self.txt_diag.setReadOnly(True)
        self.txt_diag.setVisible(False)
        self.txt_diag.setMinimumHeight(150)
        dl.addWidget(self.txt_diag, 1)
        root.addWidget(diag_card)

        # Footer Close Button
        footer = QHBoxLayout()
        footer.addStretch(1)
        btn_close = QPushButton("Close")
        btn_close.setObjectName("PrimaryBtn")
        btn_close.setAccessibleName("Close VRAM Manager and System Guard")
        btn_close.clicked.connect(self.accept)
        footer.addWidget(btn_close)
        outer.addLayout(footer)

        for btn in self.findChildren(QPushButton):
            btn.setCursor(Qt.CursorShape.PointingHandCursor)

    # ------------------------------------------------------------------
    # VRAM Process Table & Eviction Actions
    # ------------------------------------------------------------------

    def _update_evict_buttons(self) -> None:
        has_evictable = any(p.can_signal for p in self._vram_procs)
        busy = self._evict_busy or self._unload_busy
        has_loaded_model = self._has_loaded_model()
        enabled = has_evictable and not busy
        self.btn_evict_selected.setEnabled(enabled)
        self.btn_evict_all.setEnabled(enabled)
        self.btn_unload_mirror.setEnabled(has_loaded_model and not busy)
        for row in range(self.tbl_vram_procs.rowCount()):
            w = self.tbl_vram_procs.cellWidget(row, 5)
            if isinstance(w, QPushButton):
                if w.text() == "Evict":
                    w.setEnabled(not busy)
                elif w.text() == "Unload":
                    w.setEnabled(has_loaded_model and not busy)

    def refresh_vram_processes(self) -> None:
        self._vram_scan_busy = True
        self.btn_refresh_vram.setEnabled(False)
        self.lbl_vram_summary.setText("Scanning GPU processes…")
        self._task_runner.submit(
            self._vram_scanner,
            owner=self,
            key="vram_scan",
            on_success=self._apply_vram_processes,
            on_error=self._on_vram_scan_error,
            on_finally=self._on_vram_scan_done,
        )

    def _on_vram_scan_error(self, exc: Exception) -> None:
        self.lbl_vram_summary.setText(f"VRAM scan failed: {exc}")

    def _on_vram_scan_done(self) -> None:
        self._vram_scan_busy = False
        self.btn_refresh_vram.setEnabled(True)

    def _apply_vram_processes(self, procs: Sequence[VramProcess]) -> None:
        self._vram_procs = list(procs)
        self.tbl_vram_procs.setRowCount(0)

        evictable = [p for p in procs if p.can_signal]
        total_bytes = sum(p.vram_bytes for p in procs)
        evict_bytes = sum(p.vram_bytes for p in evictable)

        if not procs:
            self.lbl_vram_summary.setText("No processes detected holding GPU VRAM.")
        else:
            self.lbl_vram_summary.setText(
                f"{len(procs)} process(es) · {_fmt_vram_bytes(total_bytes)} tracked "
                f"({len(evictable)} evictable · {_fmt_vram_bytes(evict_bytes)})"
            )

        for row_idx, proc in enumerate(procs):
            self.tbl_vram_procs.insertRow(row_idx)
            self.tbl_vram_procs.setRowHeight(row_idx, 30)

            # Col 0: Selection checkbox (only for evictable user apps)
            chk_item = QTableWidgetItem()
            chk_item.setData(Qt.ItemDataRole.UserRole, proc.pid)
            if proc.can_signal:
                chk_item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable)
                chk_item.setCheckState(Qt.CheckState.Unchecked)
            else:
                chk_item.setFlags(Qt.ItemFlag.NoItemFlags)
            self.tbl_vram_procs.setItem(row_idx, 0, chk_item)

            # Col 1: PID
            pid_item = QTableWidgetItem(str(proc.pid))
            pid_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            self.tbl_vram_procs.setItem(row_idx, 1, pid_item)

            # Col 2: Program name + cmdline snippet
            display_cmd = proc.name
            if proc.cmdline and proc.cmdline != proc.name:
                short_cmd = proc.cmdline if len(proc.cmdline) <= 68 else f"{proc.cmdline[:65]}…"
                display_cmd = f"{proc.name}  ({short_cmd})"
            name_item = QTableWidgetItem(display_cmd)
            name_item.setToolTip(f"{proc.cmdline}\nSource: {proc.source}")
            self.tbl_vram_procs.setItem(row_idx, 2, name_item)

            # Col 3: VRAM
            vram_item = QTableWidgetItem(_fmt_vram_bytes(proc.vram_bytes))
            vram_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            if proc.vram_gb >= 4.0:
                vram_item.setForeground(QColor("#ff9aa8"))
            elif proc.vram_gb >= 1.0:
                vram_item.setForeground(QColor("#ffcf7d"))
            else:
                vram_item.setForeground(QColor("#9ae6d8"))
            self.tbl_vram_procs.setItem(row_idx, 3, vram_item)

            # Col 4: Role badge
            if proc.is_self:
                role_txt = "Magic Mirror"
                role_color = QColor("#46e0cd")
            elif proc.is_protected:
                role_txt = "🛡 Protected"
                role_color = QColor("#8ea0c2")
            elif not proc.can_signal:
                role_txt = proc.reason or "Locked"
                role_color = QColor("#8ea0c2")
            else:
                role_txt = "User GPU App"
                role_color = QColor("#e6ecff")
            role_item = QTableWidgetItem(role_txt)
            role_item.setForeground(role_color)
            role_item.setToolTip(proc.reason)
            self.tbl_vram_procs.setItem(row_idx, 4, role_item)

            # Col 5: Per-row Action button
            if proc.is_self:
                btn = QPushButton("Unload")
                btn.setObjectName("TealBtn")
                btn.setAccessibleName(f"Unload Magic Mirror model (PID {proc.pid})")
                btn.setCursor(Qt.CursorShape.PointingHandCursor)
                btn.setToolTip("Unload Magic Mirror's loaded model from VRAM")
                btn.clicked.connect(self._on_unload_mirror_model)
                self.tbl_vram_procs.setCellWidget(row_idx, 5, btn)
            elif proc.can_signal:
                btn = QPushButton("Evict")
                btn.setObjectName("DangerBtn")
                btn.setAccessibleName(f"Evict {proc.name} (PID {proc.pid})")
                btn.setCursor(Qt.CursorShape.PointingHandCursor)
                btn.setToolTip(f"Terminate {proc.name} (PID {proc.pid}) to free {_fmt_vram_bytes(proc.vram_bytes)}")
                btn.clicked.connect(lambda _chk=False, p=proc: self._evict_targets([p]))
                self.tbl_vram_procs.setCellWidget(row_idx, 5, btn)
            else:
                lbl = QLabel("Protected" if proc.is_protected else "Locked")
                lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
                lbl.setStyleSheet("color:#6f7f9f; font-size:11px;")
                self.tbl_vram_procs.setCellWidget(row_idx, 5, lbl)

        self._update_evict_buttons()

    def _selected_evictable_procs(self) -> list[VramProcess]:
        by_pid = {p.pid: p for p in self._vram_procs if p.can_signal}
        chosen: list[VramProcess] = []
        for row in range(self.tbl_vram_procs.rowCount()):
            item = self.tbl_vram_procs.item(row, 0)
            if item is not None and item.checkState() == Qt.CheckState.Checked:
                pid = item.data(Qt.ItemDataRole.UserRole)
                if pid in by_pid:
                    chosen.append(by_pid[pid])
        return chosen

    def _set_evict_feedback(self, text: str) -> None:
        self.lbl_evict_result.setText(text)
        self.lbl_evict_result.setVisible(bool(text))

    def _on_unload_mirror_model(self) -> None:
        if self._unload_busy or self._evict_busy:
            return
        self._unload_busy = True
        self._update_evict_buttons()
        self._set_evict_feedback("Unloading Magic Mirror model…")

        def _run_unload() -> tuple[dict[str, Any] | None, ResourceSnapshot, ResourceSnapshot]:
            before = self.guard.sample_now()
            if self._unload_model_cb is not None:
                status = self._unload_model_cb()
            elif hasattr(self.engine, "unload_model"):
                status = self.engine.unload_model()
            else:
                status = None
            after = self.guard.sample_now()
            return status, before, after

        def _on_unload_success(
            result: tuple[dict[str, Any] | None, ResourceSnapshot, ResourceSnapshot],
        ) -> None:
            status, before, after = result
            delta_txt = ""
            if before.vram_free_gb is not None and after.vram_free_gb is not None:
                freed = max(0.0, after.vram_free_gb - before.vram_free_gb)
                delta_txt = f" · Free VRAM: {before.vram_free_gb:.1f} → {after.vram_free_gb:.1f} GB (+{freed:.2f} GB)"
            msg = f"Unloaded Magic Mirror model & emptied GPU cache{delta_txt}"
            self._set_evict_feedback(msg)
            self.btn_unload_mirror.setEnabled(self._has_loaded_model())
            self.refresh_diagnostics()
            st = (
                status
                if isinstance(status, dict)
                else (
                    self.engine.get_status()
                    if hasattr(self.engine, "get_status")
                    else {"model_id": None, "capabilities": {}}
                )
            )
            self.model_unloaded.emit(st, after)
            self.vram_changed.emit(msg)

        def _on_unload_error(exc: Exception) -> None:
            self._set_evict_feedback(f"Unload failed: {exc}")

        def _on_unload_done() -> None:
            self._unload_busy = False
            self._update_evict_buttons()

        self._task_runner.submit(
            _run_unload,
            owner=self,
            key="unload_mirror_model",
            on_success=_on_unload_success,
            on_error=_on_unload_error,
            on_finally=_on_unload_done,
        )

    def _on_evict_selected(self) -> None:
        targets = self._selected_evictable_procs()
        if not targets:
            self._set_evict_feedback("Check one or more user GPU programs above, or click a row's Evict button.")
            return
        self._evict_targets(targets)

    def _on_evict_all_user_apps(self) -> None:
        targets = [p for p in self._vram_procs if p.can_signal]
        if not targets:
            self._set_evict_feedback("No evictable user GPU programs found.")
            return
        self._evict_targets(targets)

    def _evict_targets(self, targets: Sequence[VramProcess]) -> None:
        evictable = [p for p in targets if p.can_signal]
        if not evictable:
            self._set_evict_feedback("No evictable programs selected (protected desktop apps are skipped).")
            return

        force = bool(self.chk_force_kill.isChecked())
        if self._confirm_evict:
            total_str = _fmt_vram_bytes(sum(p.vram_bytes for p in evictable))
            lines = "\n".join(
                f"  • {p.name} (PID {p.pid}) — {_fmt_vram_bytes(p.vram_bytes)}"
                for p in evictable[:10]
            )
            if len(evictable) > 10:
                lines += f"\n  … and {len(evictable) - 10} more"
            sig_note = "SIGTERM (escalating to SIGKILL if stuck)" if force else "graceful SIGTERM"
            reply = QMessageBox.question(
                self,
                "Evict Programs from VRAM?",
                f"Send {sig_note} to {len(evictable)} program(s) holding ~{total_str} VRAM?\n\n"
                f"{lines}\n\n"
                "Any unsaved work inside those programs will be lost.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            if reply != QMessageBox.StandardButton.Yes:
                return

        if self._evict_busy or self._unload_busy:
            return
        pids = [p.pid for p in evictable]
        self._evict_busy = True
        self._update_evict_buttons()
        self._set_evict_feedback(f"Evicting {len(evictable)} program(s)…")

        def _run_evict() -> tuple[ResourceSnapshot, list[EvictResult], ResourceSnapshot]:
            before = self.guard.sample_now()
            results = self._vram_evictor(pids, force=force, wait_s=2.0)
            after = self.guard.sample_now()
            return before, results, after

        def _on_evict_success(payload: tuple[ResourceSnapshot, list[EvictResult], ResourceSnapshot]) -> None:
            before, results, after = payload
            freed_ok = [r for r in results if r.status in ("exited", "killed", "not_found")]
            stuck = [r for r in results if r.status == "still_running"]
            denied = [r for r in results if r.status in ("permission_denied", "error")]

            parts: list[str] = []
            if freed_ok:
                parts.append(f"Evicted {len(freed_ok)} program(s)")
            if stuck:
                parts.append(f"{len(stuck)} still running (try Force Kill)")
            if denied:
                parts.append(f"{len(denied)} denied/failed")
            if before.vram_free_gb is not None and after.vram_free_gb is not None:
                delta = after.vram_free_gb - before.vram_free_gb
                sign = "+" if delta >= 0 else ""
                parts.append(f"Free VRAM: {before.vram_free_gb:.1f} → {after.vram_free_gb:.1f} GB ({sign}{delta:.2f} GB)")

            summary = " · ".join(parts) if parts else "No changes."
            self._set_evict_feedback(summary)
            self.refresh_diagnostics()
            if freed_ok:
                self.vram_changed.emit(summary)

        def _on_evict_error(exc: Exception) -> None:
            self._set_evict_feedback(f"Eviction failed: {exc}")

        def _on_evict_done() -> None:
            self._evict_busy = False
            self._update_evict_buttons()

        self._task_runner.submit(
            _run_evict,
            owner=self,
            key="vram_evict",
            on_success=_on_evict_success,
            on_error=_on_evict_error,
            on_finally=_on_evict_done,
        )

    # ------------------------------------------------------------------
    # Policy & Diagnostics
    # ------------------------------------------------------------------

    def _sync_emerg_vram_bounds(self) -> None:
        min_vram = float(self.spin_min_vram.value())
        max_emerg = min(_EMERG_VRAM_MAX_GB, max(_EMERG_VRAM_MIN_GB, round(min_vram - MIN_VRAM_THRESHOLD_GAP_GB, 2)))
        self.spin_emerg_vram.blockSignals(True)
        try:
            self.spin_emerg_vram.setMaximum(max_emerg)
            if self.spin_emerg_vram.value() > max_emerg:
                self.spin_emerg_vram.setValue(max_emerg)
        finally:
            self.spin_emerg_vram.blockSignals(False)

    def _on_policy_changed(self) -> None:
        self._sync_emerg_vram_bounds()
        p = self.guard.policy
        p.enabled = bool(self.chk_guard_enabled.isChecked())
        p.min_vram_free_gb = float(self.spin_min_vram.value())
        p.min_ram_avail_gb = float(self.spin_min_ram.value())
        p.emergency_vram_free_gb = float(self.spin_emerg_vram.value())
        p.max_other_gpu_busy_pct = int(self.spin_max_other_gpu.value())
        if not self._settings_store.set_guard_policy(p):
            err = self._settings_store.last_error or "Could not write settings file"
            self._set_evict_feedback(f"⚠ Failed to save guard policy: {err}")

    def _on_toggle_json(self, checked: bool) -> None:
        self.txt_diag.setVisible(checked)
        self.btn_toggle_json.setText("▾ Raw Engine Status JSON" if checked else "▸ Raw Engine Status JSON")
        if checked:
            self._refresh_json_view()
            self.resize(self.width(), max(self.height(), 720))

    def _refresh_json_view(self, snap: ResourceSnapshot | None = None) -> None:
        st = self._build_diagnostics_status(snap)
        self.txt_diag.setPlainText(json.dumps(st, indent=2, default=str))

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
        self.btn_copy_json.setText("Copied")
        self._copy_reset_timer.start(1500)

    def update_telemetry(self, snap: ResourceSnapshot) -> None:
        if getattr(snap, "execution_device", "auto") == "cpu":
            ram = (
                f"RAM {snap.ram_avail_gb:.1f}/{snap.ram_total_gb:.0f} GB free"
                if snap.ram_total_gb > 0
                else f"RAM {snap.ram_avail_gb:.1f} GB free"
            )
            self.lbl_live_telemetry.setText(f"[{snap.health.upper()}] CPU Mode · {ram}")
            return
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

    def refresh_cache_stats(self) -> None:
        self._cache_stats_busy = True
        self.btn_refresh_stats.setEnabled(False)
        self.lbl_cache_stats.setText("Checking cache…")
        self._task_runner.submit(
            get_cache_stats,
            owner=self,
            key="cache_stats",
            on_success=self._apply_cache_stats,
            on_error=self._on_cache_stats_error,
            on_finally=self._on_cache_stats_done,
        )

    def _apply_cache_stats(self, stats: dict[str, Any]) -> None:
        self.lbl_cache_stats.setText(
            f"Cached embedding atlases: {stats['atlas_count']}  ·  "
            f"Cached 3D image snippets: {stats['snippet_count']}  ·  "
            f"Disk usage: {stats['total_mb']:.2f} MB"
        )

    def _on_cache_stats_error(self, exc: Exception) -> None:
        self.lbl_cache_stats.setText(f"Cache check failed: {exc}")

    def _on_cache_stats_done(self) -> None:
        self._cache_stats_busy = False
        self.btn_refresh_stats.setEnabled(True)

    def refresh_diagnostics(self) -> None:
        self.refresh_vram_processes()
        self.refresh_cache_stats()
        snap = self.guard.latest()
        self.update_telemetry(snap)
        self._refresh_json_view(snap)
