#!/usr/bin/env python3
"""
Magic Mirror — Modular Tabbed Diffusion Studio & 3D Model Viewer

Top-level workspace tabs (extensible via `tabs/`):
  1) Image Generation  — Full-canvas live streaming image studio (1x1..NxN grid, inpaint mask, Model Insights, A/B compare)
  2) Video Generation  — Dedicated temporal diffusion studio (Frames, FPS, I2V start frame, Model Insights, MP4/GIF)
  3) Comic & Sheet     — Consistent multi-panel character sheets & storyboards
  4) Model Viewer 3D   — 3D Atlas word-search heatmap, 2D Brain X-Ray, and Reverse Model Dictionary
  5) Negative Sculpt   — Closed-form Negative Concept LoRA & attention-head dampening
"""

from __future__ import annotations

from gpu_accel import configure_gpu_env

configure_gpu_env()

from logging_utils import (
    configure_logging,
    configure_logging_env,
    install_qt_log_handler,
    register_ui_error_callback,
)

configure_logging_env()
configure_logging()

import json
import sys
from pathlib import Path
from typing import Any, Callable

from PySide6.QtCore import Qt, QThread, QTimer, Signal, Slot
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

import window_dispatch
from engine import DiffusionEngine
from error_recovery import RecoveryInfo, map_exception_to_recovery
from help_guide import HelpAboutDialog
from mirror_worker import MirrorWorker, _AssetDiscoveryThread
from model_atlas import build_or_load_embedding_atlas, query_embedding_atlas
from native_runtime.consistent_char import run_consistent_cosmos_panels
from prompt_probe import probe_model_text_activations
from resource_guard import (
    GuardPolicy,
    ResourceGuard,
    ResourceSnapshot,
    apply_safe_vram_ceiling,
    protect_host_from_oom,
)
from reverse_lens import ModelDictionaryResult
from tabs import (
    MAGIC_MIRROR_STYLE,
    BaseWorkspaceTab,
    ComicTab,
    ImageGenTab,
    ModelViewerTab,
    RecoveryBanner,
    SculptTab,
    SystemGuardDialog,
    TabSpec,
    VideoGenTab,
)
from xray import ConceptXRayResult

SETTINGS_PATH = Path(__file__).resolve().parent / "model_settings.json"


# ---------------------------------------------------------------------------
# Main Window — Modular Tabbed Shell
# ---------------------------------------------------------------------------


class MagicMirrorWindow(QMainWindow):
    sig_load = Signal(str, str, object, object, bool)
    sig_generate = Signal(str, object)
    sig_compare = Signal(object)
    sig_scan_3d = Signal()
    sig_search_heatmap = Signal(str, str)
    sig_scan_xray_2d = Signal(str, str)
    sig_decode_dictionary = Signal(str)
    sig_resolve_snippets = Signal(object, str)
    sig_rebuild_lora = Signal()
    sig_save_lora = Signal(str, str)
    sig_load_lora = Signal(str)
    sig_export_video = Signal(str, int, str, int)
    sig_generate_comic = Signal(object)
    sig_probe_activations = Signal()
    sig_telemetry = Signal(object)       # ResourceSnapshot from background poller
    sig_guard_abort = Signal(str, object)  # (reason, ResourceSnapshot)
    sig_ui_exception = Signal(str, str)    # (exc_type, sanitized_message)

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Magic Mirror — Diffusion Studio & 3D Model Viewer")
        self.resize(1520, 920)
        self.setMinimumSize(1160, 720)

        self.guard = ResourceGuard(GuardPolicy())
        apply_safe_vram_ceiling(self.guard.policy.process_vram_fraction)

        self.engine = DiffusionEngine()
        self._local_assets: dict[str, Any] = {
            "models": [],
            "text_encoders": [],
            "vaes": [],
            "native_runtime": True,
        }
        self._assets_ready = False
        self._model_settings: dict[str, dict[str, Any]] = self._load_settings_file()
        self._busy = False
        self._pending_auto_scan = False
        self._guard_dialog: SystemGuardDialog | None = None
        self._tab_specs: list[TabSpec] = []
        self._tab_by_id: dict[str, BaseWorkspaceTab] = {}
        self._active_tab_idx: int = -1
        self._last_retry_cb: Callable[[], None] | None = None
        self._last_operation: str = ""

        # Single background GPU worker thread shared across all tabs
        self._thread = QThread(self)
        self._worker = MirrorWorker(self.engine, self.guard)
        self._worker.moveToThread(self._thread)

        window_dispatch.wire_worker_signals(self)
        self._thread.start()

        self._build_ui()
        self._setup_toast()
        self._setup_shortcuts()
        self._refresh_hw_pill()
        self._set_status_text("Scanning local models…")

        # Discover local models, text encoders, and VAEs off the UI thread
        self._discovery_thread = _AssetDiscoveryThread(self.engine.list_local_assets, self)
        self._discovery_thread.assets_ready.connect(self._on_local_assets_ready)
        self._discovery_thread.start()

        # Connect zero-GPU-context sysfs/proc resource poller + emergency watchdog
        self.sig_telemetry.connect(self._on_telemetry_snapshot)
        self.sig_guard_abort.connect(self._on_guard_emergency_abort)
        self.sig_ui_exception.connect(self._on_unexpected_ui_error, Qt.ConnectionType.QueuedConnection)
        register_ui_error_callback(self._emit_ui_exception)
        self.guard.register_snapshot_callback(lambda snap: self.sig_telemetry.emit(snap))
        self.guard.register_abort_callback(lambda reason, snap: self.sig_guard_abort.emit(reason, snap))
        self.guard.start_polling(interval_s=0.75)

        for btn in self.findChildren(QPushButton):
            btn.setCursor(Qt.CursorShape.PointingHandCursor)

    # ------------------------------------------------------------------
    # Settings Persistence
    # ------------------------------------------------------------------

    def _load_settings_file(self) -> dict[str, dict[str, Any]]:
        try:
            if SETTINGS_PATH.is_file():
                return json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
        return {}

    def _save_settings_file(self) -> None:
        try:
            SETTINGS_PATH.write_text(json.dumps(self._model_settings, indent=2), encoding="utf-8")
        except Exception:
            pass

    # ------------------------------------------------------------------
    # UI Construction & Modular Tab Registration
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(10, 8, 10, 8)
        root.setSpacing(8)

        # 1) Minimal Global Header Bar
        top = QFrame()
        top.setObjectName("TopBar")
        tl = QHBoxLayout(top)
        tl.setContentsMargins(14, 7, 14, 7)
        tl.setSpacing(10)

        brand = QLabel("◈ MAGIC <span style='color:#46e0cd'>MIRROR</span>")
        brand.setObjectName("BrandLabel")
        brand.setTextFormat(Qt.TextFormat.RichText)

        self.lbl_active_model = QLabel("No model loaded yet")
        self.lbl_active_model.setObjectName("CardSub")

        self.pill_health = QPushButton("🛡 Guard Active ▾")
        self.pill_health.setObjectName("GuardPillBtn")
        self.pill_health.setToolTip(
            "Click to open System Guard & Diagnostics (live VRAM/RAM reserves, cache stats, and engine status)"
        )
        self.pill_health.clicked.connect(self._show_guard_dialog)

        self.pill_status = QLabel("Local-only · Ready")
        self.pill_status.setObjectName("StatusPill")

        self.btn_help = QPushButton("? Help")
        self.btn_help.setObjectName("GhostBtn")
        self.btn_help.setToolTip("Model Tuning Guide, Prompt Blueprints, Weight Tools, Shortcuts & About (F1)")
        help_menu = QMenu(self)
        help_menu.addAction("📘 Model Cheat Sheet (Resolutions, CFG, CLIP/SLG)", lambda: self._show_help_dialog(HelpAboutDialog.TAB_CHEAT_SHEET))
        help_menu.addAction("✍️ Prompt Blueprints (Positive & Negative)", lambda: self._show_help_dialog(HelpAboutDialog.TAB_PROMPTS))
        help_menu.addAction("🔬 Weight Inspection Tools & CLI", lambda: self._show_help_dialog(HelpAboutDialog.TAB_TOOLS))
        help_menu.addSeparator()
        help_menu.addAction("⌨️ Keyboard & 3D Shortcuts (F1)", lambda: self._show_help_dialog(HelpAboutDialog.TAB_SHORTCUTS_ABOUT))
        help_menu.addAction("ℹ About Magic Mirror", lambda: self._show_help_dialog(HelpAboutDialog.TAB_SHORTCUTS_ABOUT))
        self.btn_help.setMenu(help_menu)

        tl.addWidget(brand)
        tl.addSpacing(12)
        tl.addWidget(self.lbl_active_model, 1)
        tl.addWidget(self.pill_health)
        tl.addWidget(self.pill_status)
        tl.addWidget(self.btn_help)
        root.addWidget(top)

        # 1.5) Non-blocking Inline Error Recovery Banner (between TopBar and MainTabs)
        self.recovery_banner = RecoveryBanner(self)
        self.recovery_banner.copy_clicked.connect(self._on_copy_recovery_details)
        self.recovery_banner.help_clicked.connect(self._show_help_dialog)
        self.recovery_banner.dismissed.connect(self._on_recovery_dismissed)
        root.addWidget(self.recovery_banner)

        # 2) Top-Level Workspace Tabs
        self.tabs = QTabWidget()
        self.tabs.setObjectName("MainTabs")
        self.tabs.currentChanged.connect(self._on_tab_changed)
        root.addWidget(self.tabs, 1)

        self.image_tab = ImageGenTab(self.engine, self._local_assets, self._model_settings, self._save_settings_file)
        self.video_tab = VideoGenTab(self.engine, self._local_assets, self._model_settings, self._save_settings_file)
        self.comic_tab = ComicTab(self.engine, self._local_assets, self._model_settings, self._save_settings_file)
        self.viewer_tab = ModelViewerTab(self.engine)
        self.sculpt_tab = SculptTab(self.engine)

        self.register_tab(TabSpec("image_gen", "🖼 Image Generation", self.image_tab))
        self.register_tab(TabSpec("video_gen", "🎬 Video Generation", self.video_tab))
        self.register_tab(TabSpec("comic_sheet", "📖 Comic & Sheet", self.comic_tab))
        self.register_tab(TabSpec("model_viewer", "🧠 Model Viewer 3D", self.viewer_tab))
        self.register_tab(TabSpec("sculpt", "✂ Negative Sculpt", self.sculpt_tab))

        self._wire_tab_signals()

    def register_tab(self, spec: TabSpec) -> None:
        """Register any BaseWorkspaceTab cleanly (supports future tabs & feature plugins)."""
        self._tab_specs.append(spec)
        self._tab_by_id[spec.tab_id] = spec.widget
        spec.widget.recovery_requested.connect(self._on_tab_recovery_requested)
        self.tabs.addTab(spec.widget, spec.title)

    def switch_to_tab(self, tab_id: str) -> None:
        w = self._tab_by_id.get(tab_id)
        if w is not None:
            idx = self.tabs.indexOf(w)
            if idx >= 0:
                self.tabs.setCurrentIndex(idx)

    def _wire_tab_signals(self) -> None:
        window_dispatch.wire_tab_signals(self)

    # ------------------------------------------------------------------
    # Toast & Shortcuts
    # ------------------------------------------------------------------

    def _setup_toast(self) -> None:
        self._toast = QLabel("", self)
        self._toast.setObjectName("ToastPill")
        self._toast.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._toast.setWordWrap(True)
        self._toast.hide()
        self._toast_timer = QTimer(self)
        self._toast_timer.setSingleShot(True)
        self._toast_timer.timeout.connect(self._toast.hide)

    def _position_toast(self) -> None:
        max_w = max(240, self.width() - 80)
        self._toast.setMaximumWidth(max_w)
        self._toast.adjustSize()
        target_w = min(self._toast.sizeHint().width(), max_w)
        target_h = (
            self._toast.heightForWidth(target_w)
            if self._toast.hasHeightForWidth()
            else self._toast.sizeHint().height()
        )
        self._toast.resize(target_w, max(target_h, self._toast.minimumSizeHint().height()))
        self._toast.move(max(0, (self.width() - self._toast.width()) // 2), 54)

    def _show_toast(self, message: str, duration_ms: int = 1800) -> None:
        self._toast.setText(message)
        self._position_toast()
        self._toast.raise_()
        self._toast.show()
        self._toast_timer.start(duration_ms)

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        if hasattr(self, "_toast") and self._toast.isVisible():
            self._position_toast()

    def _is_typing_focus(self) -> bool:
        w = QApplication.focusWidget()
        if w is None:
            return False
        if isinstance(w, (QLineEdit, QPlainTextEdit, QTextEdit, QSpinBox, QDoubleSpinBox)):
            return not w.isReadOnly()
        if isinstance(w, QComboBox):
            if not w.isEditable():
                return False
            line_edit = w.lineEdit()
            return line_edit is None or not line_edit.isReadOnly()
        return False

    def _setup_shortcuts(self) -> None:
        self._shortcuts: dict[str, QShortcut] = {}

        def bind(seq: str, fn: Any, skip_if_typing: bool = False) -> None:
            sc = QShortcut(QKeySequence(seq), self)
            sc.setContext(Qt.ShortcutContext.WindowShortcut)
            if skip_if_typing:
                sc.activated.connect(lambda f=fn: None if self._is_typing_focus() else f())
            else:
                sc.activated.connect(fn)
            self._shortcuts[seq] = sc

        for idx in range(5):
            bind(f"Ctrl+{idx + 1}", lambda i=idx: self.tabs.setCurrentIndex(i) if i < self.tabs.count() else None)
        bind("Ctrl+Return", self._shortcut_generate)
        bind("Ctrl+R", self._shortcut_next_seed)
        bind("Ctrl+D", self._shortcut_compare)
        bind("Ctrl+Z", self._on_undo_sculpt, skip_if_typing=True)
        bind("Ctrl+S", self._shortcut_save)
        bind("Ctrl+F", self._shortcut_find)
        bind("Escape", self._on_escape)
        bind("F1", lambda: self._show_help_dialog(HelpAboutDialog.TAB_CHEAT_SHEET))
        for i in range(4):
            bind(f"Alt+{i + 1}", lambda idx=i: self._shortcut_preset(idx))

    def _shortcut_generate(self) -> None:
        cur = self.tabs.currentWidget()
        if cur is self.video_tab:
            self.video_tab._on_generate_clicked()
        elif cur is self.comic_tab:
            self.comic_tab._on_generate_clicked()
        elif cur is self.viewer_tab:
            self.viewer_tab._on_search_submit()
        else:
            self.image_tab.trigger_generate()

    def _shortcut_next_seed(self) -> None:
        cur = self.tabs.currentWidget()
        if cur is self.image_tab:
            self.image_tab.trigger_next_seeds()
        elif cur is self.video_tab:
            self.video_tab._on_next_seed()

    def _shortcut_compare(self) -> None:
        if self.tabs.currentWidget() is self.image_tab:
            self.image_tab.trigger_compare()

    def _shortcut_save(self) -> None:
        cur = self.tabs.currentWidget()
        if cur is self.image_tab:
            self.image_tab.save_png()
        elif cur is self.video_tab:
            self.video_tab._export_video("mp4")
        elif cur is self.comic_tab:
            self.comic_tab._on_save_page()
        elif cur is self.sculpt_tab:
            self.sculpt_tab._on_save_clicked()

    def _shortcut_find(self) -> None:
        if self.tabs.currentWidget() is self.viewer_tab:
            self.viewer_tab.edit_search.setFocus()
            self.viewer_tab.edit_search.selectAll()

    def _shortcut_preset(self, idx: int) -> None:
        if self.tabs.currentWidget() is self.image_tab:
            self.image_tab.apply_preset_index(idx)

    def _on_escape(self) -> None:
        if self._busy:
            self._cancel_active()
            self._show_toast("Stopping…")

    def _show_help_dialog(self, initial_tab: int = HelpAboutDialog.TAB_CHEAT_SHEET) -> None:
        dlg = HelpAboutDialog(self, initial_tab=initial_tab)
        dlg.exec()

    def _show_shortcuts_dialog(self) -> None:
        self._show_help_dialog(HelpAboutDialog.TAB_SHORTCUTS_ABOUT)

    def _show_guard_dialog(self) -> None:
        dlg = SystemGuardDialog(self.engine, self.guard, parent=self)
        self._guard_dialog = dlg
        try:
            dlg.exec()
        finally:
            self._guard_dialog = None

    # ------------------------------------------------------------------
    # Busy & Status Coordination
    # ------------------------------------------------------------------

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        self.guard.set_job_active(busy)
        for spec in self._tab_specs:
            spec.widget.on_busy_changed(busy)

    @Slot(object)
    def _on_telemetry_snapshot(self, snap: ResourceSnapshot) -> None:
        window_dispatch.on_telemetry_snapshot(self, snap)

    @Slot(str, object)
    def _on_guard_emergency_abort(self, reason: str, _snap: ResourceSnapshot) -> None:
        self._cancel_active()
        self.viewer_tab.clear_pending_resolving()
        self._set_status_text("🛡 Safety Abort — freed GPU")
        self._show_toast(f"🛡 Safety Guard aborted run to prevent PC freeze: {reason}", duration_ms=5000)

    def _preflight_or_notify(self, action: str, is_background: bool = False, **kwargs: Any) -> bool:
        return window_dispatch.preflight_or_notify(self, action, is_background=is_background, **kwargs)

    @Slot(object)
    def _on_local_assets_ready(self, assets: dict[str, Any]) -> None:
        window_dispatch.on_local_assets_ready(self, assets)

    def _set_status_error_style(self, is_error: bool) -> None:
        self.pill_status.setProperty("error", is_error)
        self.pill_status.style().unpolish(self.pill_status)
        self.pill_status.style().polish(self.pill_status)

    def _set_status_text(self, text: str) -> None:
        if text:
            self._set_status_error_style(False)
            self.pill_status.setText(text[:54])

    def _active_prompt_redactions(self) -> list[str]:
        return window_dispatch.active_prompt_redactions(self)

    def _show_recovery_banner(
        self,
        info: RecoveryInfo,
        retry_cb: Callable[[], None] | None = None,
    ) -> None:
        self._set_status_error_style(True)
        self.pill_status.setText("● Error · Action needed")
        self.recovery_banner.show_recovery(info, retry_cb=retry_cb)

    def _dismiss_recovery_banner(self) -> None:
        if self.recovery_banner.isVisible():
            self.recovery_banner.dismiss()
        else:
            self._set_status_error_style(False)

    def _on_recovery_dismissed(self) -> None:
        self._set_status_error_style(False)
        self._refresh_hw_pill()
        if self.pill_status.text() == "● Error · Action needed":
            self.pill_status.setText("Local-only · Ready")

    def _on_copy_recovery_details(self) -> None:
        info = self.recovery_banner.current_info
        if info is None:
            return
        details = info.formatted_details(extra_redactions=self._active_prompt_redactions())
        QApplication.clipboard().setText(details)
        self.recovery_banner.mark_copied()
        self._show_toast("Copied sanitized diagnostic details to clipboard")

    def _emit_ui_exception(self, exc_type: str, sanitized_msg: str) -> None:
        self.sig_ui_exception.emit(exc_type, sanitized_msg)

    @Slot(str, str)
    def _on_unexpected_ui_error(self, exc_type: str, sanitized_msg: str) -> None:
        raw = f"{exc_type}: {sanitized_msg}" if sanitized_msg else exc_type
        info = map_exception_to_recovery(raw, operation="ui_action")
        self._show_recovery_banner(info, retry_cb=self._last_retry_cb)

    @Slot(object, object)
    def _on_tab_recovery_requested(self, info: Any, retry_cb: Any) -> None:
        rec = info if isinstance(info, RecoveryInfo) else map_exception_to_recovery(str(info))
        cb = retry_cb if callable(retry_cb) else None
        if cb is None and rec.category == "model_missing":
            cb = lambda: self.switch_to_tab("image_gen")
        self._show_recovery_banner(rec, retry_cb=cb)

    def _refresh_hw_pill(self) -> None:
        window_dispatch.refresh_hw_pill(self)

    def _on_tab_changed(self, idx: int) -> None:
        prev = self._active_tab_idx
        if prev != idx and 0 <= prev < len(self._tab_specs):
            self._tab_specs[prev].widget.on_deactivated()
        self._active_tab_idx = idx
        if 0 <= idx < len(self._tab_specs):
            self._tab_specs[idx].widget.on_activated()

    # ------------------------------------------------------------------
    # Delegated Worker Dispatch, Result Handlers & Cross-Tab Handoffs
    # ------------------------------------------------------------------

    def _cancel_active(self) -> None:
        window_dispatch.cancel_active(self)

    def _start_rebuild_lora(self) -> None:
        window_dispatch.start_rebuild_lora(self)

    @Slot(object)
    def _on_comic_ev(self, ev: dict[str, Any]) -> None:
        window_dispatch.on_comic_ev(self, ev)

    @Slot(object)
    def _on_probe_done(self, report: Any) -> None:
        window_dispatch.on_probe_done(self, report)

    @Slot(object)
    def _on_model_loaded(self, status: dict[str, Any]) -> None:
        window_dispatch.on_model_loaded(self, status)

    @Slot()
    def _on_busy_done(self) -> None:
        window_dispatch.on_busy_done(self)

    @Slot(str, object)
    def _on_stream_ev(self, target_tab: str, ev: dict[str, Any]) -> None:
        window_dispatch.on_stream_ev(self, target_tab, ev)

    @Slot(str, object)
    def _on_ab_ev(self, side: str, ev: dict[str, Any]) -> None:
        window_dispatch.on_ab_ev(self, side, ev)

    @Slot(object, object, object, object)
    def _on_scan_3d_done(self, atlas: Any, dict_res: Any, galaxy: Any, cached: Any) -> None:
        window_dispatch.on_scan_3d_done(self, atlas, dict_res, galaxy, cached)

    @Slot(object, object)
    def _on_heatmap_done(self, heat_res: dict[str, Any], xray_res: Any) -> None:
        window_dispatch.on_heatmap_done(self, heat_res, xray_res)

    @Slot(object)
    def _on_xray_2d_done(self, xray_res: ConceptXRayResult) -> None:
        window_dispatch.on_xray_2d_done(self, xray_res)

    @Slot(object)
    def _on_dict_done(self, dict_res: ModelDictionaryResult) -> None:
        window_dispatch.on_dict_done(self, dict_res)

    @Slot(str, str, object, int)
    def _on_snippet_ready(self, key: str, tier: str, pil_img: Any, elapsed_ms: int) -> None:
        window_dispatch.on_snippet_ready(self, key, tier, pil_img, elapsed_ms)

    @Slot(object)
    def _on_lora_rebuilt(self, summary: dict[str, Any]) -> None:
        window_dispatch.on_lora_rebuilt(self, summary)

    @Slot(object)
    def _on_lora_loaded(self, info: dict[str, Any]) -> None:
        window_dispatch.on_lora_loaded(self, info)

    @Slot(object)
    def _on_error(self, err: Any) -> None:
        window_dispatch.on_error(self, err)

    def _handoff_compare_in_image(self) -> None:
        window_dispatch.handoff_compare_in_image(self)

    def _sync_sculpt_across_tabs(self) -> None:
        window_dispatch.sync_sculpt_across_tabs(self)

    def _on_undo_sculpt(self) -> None:
        window_dispatch.on_undo_sculpt(self)

    def closeEvent(self, event: Any) -> None:
        register_ui_error_callback(None)
        self.guard.stop_polling()
        self.image_tab.stop_timers()
        self.video_tab.stop_timers()
        if hasattr(self.viewer_tab, "stop_timers"):
            self.viewer_tab.stop_timers()
        self._cancel_active()
        if hasattr(self, "_discovery_thread") and self._discovery_thread.isRunning():
            if not self._discovery_thread.wait(3000):
                self._discovery_thread.setParent(None)
                self._discovery_thread.finished.connect(self._discovery_thread.deleteLater)
        self._thread.quit()
        self._thread.wait(3000)
        super().closeEvent(event)


def main() -> int:
    protect_host_from_oom()
    configure_logging()
    install_qt_log_handler()
    app = QApplication(sys.argv)
    app.setApplicationName("Magic Mirror")
    app.setStyleSheet(MAGIC_MIRROR_STYLE)
    win = MagicMirrorWindow()
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
