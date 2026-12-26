#!/usr/bin/env python3
"""
Magic Mirror — Modular Tabbed Diffusion Studio & 3D Model Viewer

Top-level workspace tabs (extensible via `tabs/`):
  1) Image Generation  — Full-canvas live streaming image studio (1x1..NxN grid, inpaint mask, Model Insights, A/B compare)
  2) Video Generation  — Dedicated temporal diffusion studio (Frames, FPS, I2V start frame, Model Insights, MP4/GIF)
  3) Comic & Sheet     — Consistent multi-panel character sheets & storyboards
  4) Model Viewer 3D   — 3D Atlas word-search heatmap, 2D Brain X-Ray, and Reverse Model Dictionary
  5) Negative Sculpt   — Closed-form Negative Concept LoRA & attention-head dampening
  6) Prompt Generator  — Weight-derived style presets, character/wardrobe/environment/camera/lighting builder
"""

from __future__ import annotations

from gpu_accel import configure_gpu_env

configure_gpu_env()

from logging_utils import (
    configure_logging,
    configure_logging_env,
    install_qt_log_handler,
    record_diagnostic,
    register_ui_error_callback,
)

configure_logging_env()

import dataclasses
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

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
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from app_worker import MirrorWorker
from backend_contracts import resolve_sculpt_capability, resolve_weight_inspection_capability
from device_config import parse_device_cli_args
from domain_types import PreflightAction, StreamEventType
from engine import DiffusionEngine
from error_recovery import RecoveryInfo, RecoveryOperation, map_exception_to_recovery
from help_guide import HelpAboutDialog
from hosted_backend import is_hosted_model_id
from resource_guard import (
    GuardPolicy,
    PreflightParams,
    ResourceGuard,
    ResourceSnapshot,
    apply_safe_vram_ceiling,
    protect_host_from_oom,
    set_shared_guard,
)
from reverse_lens import ModelDictionaryResult
from tabs import (
    MAGIC_MIRROR_STYLE,
    AppSettingsStore,
    BaseWorkspaceTab,
    ComicTab,
    ImageGenTab,
    ModelHubDialog,
    ModelViewerTab,
    PromptGeneratorTab,
    RecoveryBanner,
    SculptTab,
    SystemGuardDialog,
    TabSpec,
    VideoGenTab,
    VideoRedrawTab,
    WorkspaceTabId,
    get_shared_ui_task_runner,
    set_shared_settings_store,
    shutdown_qthread,
)
from xray import ConceptXRayResult, SuppressionRule

SETTINGS_PATH = Path(__file__).resolve().parent / "model_settings.json"


# ---------------------------------------------------------------------------
# Main Window — Modular Tabbed Shell
# ---------------------------------------------------------------------------

_EMPTY_LOCAL_ASSETS: dict[str, Any] = {
    "models": [],
    "text_encoders": [],
    "vaes": [],
    "native_runtime": True,
}


def _discover_local_assets_safe(discover_fn: Callable[[], Any]) -> dict[str, Any]:
    """Run local asset discovery and return a safe empty payload on error or invalid output."""
    try:
        assets = discover_fn()
        if isinstance(assets, dict):
            return assets
    except Exception as exc:
        record_diagnostic("asset_discovery", type(exc).__name__, str(exc), level="warning")
    return {
        "models": [],
        "text_encoders": [],
        "vaes": [],
        "native_runtime": True,
    }

class MagicMirrorWindow(QMainWindow):
    sig_load = Signal(str, str, object, object, bool)
    sig_compress_cpu = Signal(float)
    sig_unload_model = Signal()
    sig_set_device = Signal(str, bool)
    sig_generate = Signal(str, object)
    sig_compare = Signal(object)
    sig_scan_3d = Signal()
    sig_search_heatmap = Signal(str, str)
    sig_scan_xray_2d = Signal(str, str)
    sig_decode_dictionary = Signal(str)
    sig_resolve_snippets = Signal(object, str)
    sig_clear_snippets = Signal(str)
    sig_attach_sculptor = Signal()
    sig_rebuild_lora = Signal()
    sig_save_lora = Signal(str, str)
    sig_load_lora = Signal(str)
    sig_export_video = Signal(str, int, str, int)
    sig_redraw_video = Signal(object)
    sig_export_redrawn_video = Signal(str, str, bool)
    sig_generate_comic = Signal(object)
    sig_probe_activations = Signal()
    sig_probe_activations_cached = Signal(bool)
    sig_build_prompt_bank = Signal(bool)
    sig_telemetry = Signal(object)       # ResourceSnapshot from background poller
    sig_guard_abort = Signal(str, object)  # (reason, ResourceSnapshot)
    sig_ui_exception = Signal(str, str)    # (exc_type, sanitized_message)

    def __init__(
        self,
        device: str | None = None,
        *,
        settings_store: AppSettingsStore | None = None,
    ) -> None:
        super().__init__()
        self.setWindowTitle("Magic Mirror — Diffusion Studio & 3D Model Viewer")
        self.resize(1520, 920)
        self.setMinimumSize(1160, 720)

        self.settings_store: AppSettingsStore = (
            settings_store
            if settings_store is not None
            else AppSettingsStore(legacy_settings_path=SETTINGS_PATH)
        )
        set_shared_settings_store(self.settings_store)

        self.engine = DiffusionEngine(device=device)
        guard_policy = GuardPolicy()
        self.settings_store.apply_guard_policy(guard_policy)
        self.guard = ResourceGuard(guard_policy, execution_device=self.engine.device)
        set_shared_guard(self.guard)
        if self.guard.policy.enabled and self.engine.device == "cuda":
            apply_safe_vram_ceiling(
                self.guard.policy.process_vram_fraction,
                reserve_gb=self.guard.policy.min_vram_free_gb,
            )
        self._local_assets: dict[str, Any] = dict(_EMPTY_LOCAL_ASSETS)
        self._assets_ready = False
        self._discovery_in_flight = False
        self._busy = False
        self._pending_post_load_cb: Callable[[], None] | None = None
        self._pending_select_model_path: str = ""
        self._guard_dialog: SystemGuardDialog | None = None
        self._model_hub_dialog: ModelHubDialog | None = None
        self._tab_specs: list[TabSpec] = []
        self._tab_by_id: dict[str, BaseWorkspaceTab] = {}
        self._active_tab_idx: int = -1
        self._last_retry_cb: Callable[[], None] | None = None
        self._last_operation: str = ""

        # Single background GPU worker thread shared across all tabs
        self._thread = QThread(self)
        self._worker = MirrorWorker(self.engine, self.guard)
        self._worker.moveToThread(self._thread)

        self.sig_load.connect(self._worker.load_model)
        self.sig_compress_cpu.connect(self._worker.compress_model_for_cpu)
        self.sig_unload_model.connect(self._worker.unload_model)
        self.sig_set_device.connect(self._worker.set_device)
        self.sig_generate.connect(self._worker.generate)
        self.sig_compare.connect(self._worker.compare_ab)
        self.sig_scan_3d.connect(self._worker.scan_3d)
        self.sig_search_heatmap.connect(self._worker.search_heatmap)
        self.sig_scan_xray_2d.connect(self._worker.scan_xray_2d)
        self.sig_decode_dictionary.connect(self._worker.decode_dictionary)
        self.sig_resolve_snippets.connect(self._worker.resolve_snippets)
        self.sig_clear_snippets.connect(self._worker.clear_snippets)
        self.sig_attach_sculptor.connect(self._worker.attach_sculptor)
        self.sig_rebuild_lora.connect(self._worker.rebuild_lora)
        self.sig_save_lora.connect(self._worker.save_lora)
        self.sig_load_lora.connect(self._worker.load_lora)
        self.sig_export_video.connect(self._worker.export_video)
        self.sig_redraw_video.connect(self._worker.redraw_video)
        self.sig_export_redrawn_video.connect(self._worker.export_redrawn_video)
        self.sig_generate_comic.connect(self._worker.generate_comic)
        self.sig_probe_activations.connect(self._worker.probe_activations)
        self.sig_probe_activations_cached.connect(self._worker.probe_activations)
        self.sig_build_prompt_bank.connect(self._worker.build_prompt_bank)

        self._worker.status_msg.connect(self._set_status_text)
        self._worker.model_loaded.connect(self._on_model_loaded)
        self._worker.model_unloaded.connect(self._on_model_unloaded)
        self._worker.device_switched.connect(self._on_device_switched)
        self._worker.device_switch_failed.connect(self._on_device_switch_failed)
        self._worker.stream_ev.connect(self._on_stream_ev)
        self._worker.ab_ev.connect(self._on_ab_ev)
        self._worker.ab_done.connect(self._on_ab_done)
        self._worker.scan_3d_done.connect(self._on_scan_3d_done)
        self._worker.heatmap_done.connect(self._on_heatmap_done)
        self._worker.xray_2d_done.connect(self._on_xray_2d_done)
        self._worker.dict_done.connect(self._on_dict_done)
        self._worker.snippet_ready.connect(self._on_snippet_ready)
        self._worker.snippets_cleared.connect(self._on_snippets_cleared)
        self._worker.lora_rebuilt.connect(self._on_lora_rebuilt)
        self._worker.lora_saved.connect(lambda p: QMessageBox.information(self, "Magic Mirror", f"Saved Negative LoRA:\n{p}"))
        self._worker.lora_loaded.connect(self._on_lora_loaded)
        self._worker.video_exported.connect(lambda p: self._show_toast(f"Saved video: {Path(p).name}"))
        self._worker.redraw_ev.connect(self._on_redraw_ev)
        self._worker.comic_ev.connect(self._on_comic_ev)
        self._worker.probe_done.connect(self._on_probe_done)
        self._worker.prompt_bank_done.connect(self._on_prompt_bank_done)
        self._worker.error.connect(self._on_error)
        self._worker.busy_done.connect(self._on_busy_done)
        self._thread.start()

        self._build_ui()
        self._setup_toast()
        self._setup_shortcuts()
        self._refresh_hw_pill()
        self._on_telemetry_snapshot(self.guard.latest())
        self._set_status_text("Scanning local models…")

        # Discover local models, text encoders, and VAEs off the UI thread via UiTaskRunner
        self._start_local_asset_discovery()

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
    # Local Asset Discovery (UiTaskRunner)
    # ------------------------------------------------------------------

    def _start_local_asset_discovery(self) -> None:
        if self._discovery_in_flight:
            return
        self._discovery_in_flight = True

        def _on_done() -> None:
            self._discovery_in_flight = False

        get_shared_ui_task_runner().submit(
            lambda: _discover_local_assets_safe(self.engine.list_local_assets),
            owner=self,
            key="local_asset_discovery",
            on_success=self._on_local_assets_ready,
            on_error=lambda _exc: self._on_local_assets_ready(dict(_EMPTY_LOCAL_ASSETS)),
            on_finally=_on_done,
        )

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

        self.btn_get_models = QPushButton("⬇ Get Models")
        self.btn_get_models.setObjectName("TealBtn")
        self.btn_get_models.setToolTip(
            "Download free no-sign-up models (Hugging Face, ModelScope, Civitai, OpenModelDB) or use Free Hosted Cloud"
        )
        self.btn_get_models.clicked.connect(lambda: self._show_model_hub_dialog(ModelHubDialog.TAB_QUICK_DOWNLOAD))

        self.combo_device = QComboBox()
        self.combo_device.setObjectName("DeviceSelector")
        self.combo_device.addItem("GPU", "auto")
        self.combo_device.addItem("CPU", "cpu")
        self.combo_device.setFixedWidth(78)
        self.combo_device.setToolTip(
            "Switch full compute execution between GPU (CUDA/ROCm/MPS) and CPU Mode. "
            "Unloads any loaded model cleanly while idle."
        )
        self._sync_device_selector()
        self.combo_device.currentIndexChanged.connect(self._on_device_selector_changed)

        self.pill_health = QPushButton("🛡 Guard Active ▾")
        self.pill_health.setObjectName("GuardPillBtn")
        self.pill_health.setProperty("severity", "")
        self.pill_health.setToolTip(
            "Click to open VRAM Manager & System Guard (evict GPU programs, VRAM/RAM reserves, diagnostics)"
        )
        self.pill_health.clicked.connect(self._show_guard_dialog)

        self.btn_evict_vram = QPushButton("🧹 Free VRAM")
        self.btn_evict_vram.setObjectName("GhostBtn")
        self.btn_evict_vram.setProperty("severity", "")
        self.btn_evict_vram.setToolTip(
            "Inspect programs holding GPU VRAM, unload Magic Mirror's model, or evict other GPU apps"
        )
        self.btn_evict_vram.clicked.connect(self._show_guard_dialog)

        self.pill_status = QLabel("Local-only · Ready")
        self.pill_status.setObjectName("StatusPill")

        self.btn_help = QPushButton("? Help")
        self.btn_help.setObjectName("GhostBtn")
        self.btn_help.setToolTip("Model Tuning Guide, Prompt Blueprints, Weight Tools, Shortcuts & About (F1)")
        help_menu = QMenu(self)
        help_menu.addAction(
            "⬇ Get Free Models & Hosting Links…",
            lambda: self._show_model_hub_dialog(ModelHubDialog.TAB_QUICK_DOWNLOAD),
        )
        help_menu.addSeparator()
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
        tl.addWidget(self.btn_get_models)
        tl.addWidget(self.combo_device)
        tl.addWidget(self.pill_health)
        tl.addWidget(self.btn_evict_vram)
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

        self.image_tab = ImageGenTab(self.engine, self._local_assets, self.settings_store)
        self.video_tab = VideoGenTab(self.engine, self._local_assets, self.settings_store)
        self.video_redraw_tab = VideoRedrawTab(self.engine, self._local_assets, self.settings_store)
        self.comic_tab = ComicTab(self.engine, self._local_assets, self.settings_store)
        self.viewer_tab = ModelViewerTab(self.engine)
        self.sculpt_tab = SculptTab(self.engine)
        self.prompt_tab = PromptGeneratorTab(self.engine)

        self.register_tab(TabSpec(WorkspaceTabId.IMAGE_GEN, "🖼 Image Generation", self.image_tab))
        self.register_tab(TabSpec(WorkspaceTabId.VIDEO_GEN, "🎬 Video Generation", self.video_tab))
        self.register_tab(TabSpec(WorkspaceTabId.VIDEO_REDRAW, "🎞 Video Redraw", self.video_redraw_tab))
        self.register_tab(TabSpec(WorkspaceTabId.COMIC_SHEET, "📖 Comic && Sheet", self.comic_tab))
        self.register_tab(TabSpec(WorkspaceTabId.MODEL_VIEWER, "🧠 Model Viewer 3D", self.viewer_tab))
        self.register_tab(TabSpec(WorkspaceTabId.SCULPT, "✂ Negative Sculpt", self.sculpt_tab))
        self.register_tab(TabSpec(WorkspaceTabId.PROMPT_GEN, "✨ Prompt Generator", self.prompt_tab))

        self._wire_tab_signals()
        root.addWidget(self.tabs, 1)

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
        # Image Generation tab
        self.image_tab.load_model_requested.connect(self._start_load_model)
        self.image_tab.compress_cpu_requested.connect(self._start_compress_cpu)
        self.image_tab.generate_requested.connect(lambda kw: self._start_generate(WorkspaceTabId.IMAGE_GEN, kw))
        self.image_tab.compare_requested.connect(self._start_compare)
        self.image_tab.cancel_requested.connect(self._cancel_active)
        self.image_tab.send_frame_to_video_requested.connect(self._handoff_image_to_video)
        self.image_tab.probe_model_requested.connect(self._start_probe_activations)
        self.image_tab.get_models_requested.connect(lambda: self._show_model_hub_dialog(ModelHubDialog.TAB_QUICK_DOWNLOAD))
        self.image_tab.toast_requested.connect(self._show_toast)

        # Video Generation tab
        self.video_tab.load_model_requested.connect(self._start_load_model)
        self.video_tab.generate_requested.connect(lambda kw: self._start_generate(WorkspaceTabId.VIDEO_GEN, kw))
        self.video_tab.cancel_requested.connect(self._cancel_active)
        self.video_tab.export_video_requested.connect(self._start_export_video)
        self.video_tab.grab_from_image_requested.connect(self._grab_image_for_video)
        self.video_tab.send_frame_to_image_requested.connect(self._handoff_video_frame_to_image)
        self.video_tab.compare_prompt_requested.connect(self._handoff_comic_compare_in_image)
        self.video_tab.probe_model_requested.connect(self._start_probe_activations)
        self.video_tab.auto_probe_model_requested.connect(self._run_background_auto_probe)
        self.video_tab.toast_requested.connect(self._show_toast)

        # Video Redraw tab
        self.video_redraw_tab.load_model_requested.connect(self._start_load_model)
        self.video_redraw_tab.redraw_requested.connect(self._start_redraw_video)
        self.video_redraw_tab.cancel_requested.connect(self._cancel_active)
        self.video_redraw_tab.export_redrawn_requested.connect(self._start_export_redrawn_video)
        self.video_redraw_tab.toast_requested.connect(self._show_toast)

        # Comic & Character Sheet tab
        self.comic_tab.load_model_requested.connect(
            lambda mid, off, te, vae: self._start_load_model(mid, off, te, vae, False)
        )
        self.comic_tab.generate_comic_requested.connect(self._start_generate_comic)
        self.comic_tab.cancel_requested.connect(self._cancel_active)
        self.comic_tab.send_frame_to_video_requested.connect(self._handoff_image_to_video)
        self.comic_tab.compare_panel_requested.connect(self._handoff_comic_compare_in_image)
        self.comic_tab.toast_requested.connect(self._show_toast)

        # Model Viewer 3D tab (3D Atlas, 2D Brain X-Ray, Model Dictionary)
        self.viewer_tab.scan_requested.connect(self._start_scan_3d)
        self.viewer_tab.search_heatmap_requested.connect(self._start_search_heatmap)
        self.viewer_tab.scan_xray_2d_requested.connect(self._start_scan_xray_2d)
        self.viewer_tab.decode_dictionary_requested.connect(self._start_decode_dictionary)
        self.viewer_tab.resolve_snippets_requested.connect(self._start_resolve_snippets)
        self.viewer_tab.clear_snippets_requested.connect(self._start_clear_snippets)
        self.viewer_tab.send_to_image_requested.connect(self._handoff_prompt_to_image)
        self.viewer_tab.send_to_video_requested.connect(self._handoff_prompt_to_video)
        self.viewer_tab.erase_word_requested.connect(self._on_erase_word)
        self.viewer_tab.carve_axis_requested.connect(self._on_carve_axis)
        self.viewer_tab.shrink_head_requested.connect(self._on_shrink_head)
        self.viewer_tab.restore_head_requested.connect(self._on_restore_head)
        self.viewer_tab.sculpt_heads_requested.connect(self._on_sculpt_heads_batch)
        self.viewer_tab.dampen_settings_changed.connect(self._on_dampen_settings_changed)
        self.viewer_tab.auto_shrink_requested.connect(self._on_auto_shrink_hot_regions)
        self.viewer_tab.reset_regions_requested.connect(self._on_reset_regions)
        self.viewer_tab.sculpt_changed.connect(self._sync_sculpt_across_tabs)
        self.viewer_tab.toast_requested.connect(self._show_toast)

        # Negative Sculpt tab
        self.sculpt_tab.rebuild_requested.connect(self._start_rebuild_lora)
        self.sculpt_tab.save_lora_requested.connect(self._start_save_lora)
        self.sculpt_tab.load_lora_requested.connect(self._start_load_lora)
        self.sculpt_tab.compare_in_image_requested.connect(self._handoff_compare_in_image)
        self.sculpt_tab.add_rule_requested.connect(self._on_add_sculpt_rule)
        self.sculpt_tab.remove_rule_requested.connect(self._on_remove_sculpt_rule)
        self.sculpt_tab.clear_rules_requested.connect(self._on_clear_sculpt_rules)
        self.sculpt_tab.reset_heads_requested.connect(self._on_reset_sculpt_heads)
        self.sculpt_tab.global_scale_changed.connect(self._on_global_lora_scale_changed)
        self.sculpt_tab.sculpt_changed.connect(self._sync_sculpt_across_tabs)

        # Prompt Generator tab
        self.prompt_tab.scan_weights_requested.connect(self._start_build_prompt_bank)
        self.prompt_tab.send_to_image_requested.connect(self._handoff_generated_prompt_to_image)
        self.prompt_tab.send_to_video_requested.connect(self._handoff_generated_prompt_to_video)
        self.prompt_tab.toast_requested.connect(self._show_toast)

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
        for i in range(len(ImageGenTab._WORKFLOW_PRESETS)):
            bind(f"Alt+{i + 1}", lambda idx=i: self._shortcut_preset(idx))

    def _shortcut_generate(self) -> None:
        cur = self.tabs.currentWidget()
        action = getattr(cur, "trigger_primary_action", None)
        if callable(action) and action():
            return
        self.image_tab.trigger_primary_action()

    def _shortcut_next_seed(self) -> None:
        cur = self.tabs.currentWidget()
        action = getattr(cur, "trigger_next_seed", None)
        if callable(action):
            action()

    def _shortcut_compare(self) -> None:
        if self.tabs.currentWidget() is self.image_tab:
            self.image_tab.trigger_compare()

    def _shortcut_save(self) -> None:
        cur = self.tabs.currentWidget()
        action = getattr(cur, "trigger_save", None)
        if callable(action):
            action()

    def _shortcut_find(self) -> None:
        cur = self.tabs.currentWidget()
        action = getattr(cur, "focus_search", None)
        if callable(action):
            action()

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

    def _show_model_hub_dialog(self, initial_tab: int = ModelHubDialog.TAB_QUICK_DOWNLOAD) -> None:
        dlg = ModelHubDialog(self, initial_tab=initial_tab, settings_store=self.settings_store)
        dlg.models_changed.connect(self._on_hub_models_changed)
        dlg.use_hosted_requested.connect(self._on_use_hosted_from_hub)
        self._model_hub_dialog = dlg
        try:
            dlg.exec()
        finally:
            self._model_hub_dialog = None

    def _on_hub_models_changed(self, saved_path: str) -> None:
        if saved_path:
            self._pending_select_model_path = saved_path
        self._rescan_local_assets()

    def _on_use_hosted_from_hub(self, hosted_id: str) -> None:
        self.switch_to_tab(WorkspaceTabId.IMAGE_GEN)
        if self.image_tab.select_model_by_id(hosted_id):
            self._start_load_model(hosted_id, "auto", None, None, True)

    def _rescan_local_assets(self) -> None:
        if self._discovery_in_flight:
            return
        self._set_status_text("Rescanning local models…")
        self._start_local_asset_discovery()

    def _unload_model_for_guard_dialog(self) -> dict[str, Any]:
        """Thread-safe model unload helper invoked on UiTaskRunner from SystemGuardDialog."""
        if self._busy or getattr(self.engine, "generating", False) or getattr(self.engine, "loading", False):
            self._cancel_active()
            if self._busy or getattr(self.engine, "generating", False) or getattr(self.engine, "loading", False):
                raise RuntimeError("A generation or model load is still winding down. Wait a moment and try again.")
        self._worker.clear_model_caches()
        return self.engine.unload_model()

    def _unload_current_model(self) -> None:
        if self._busy or getattr(self.engine, "generating", False) or getattr(self.engine, "loading", False):
            self._cancel_active()
            msg = "A generation or model load is still winding down. Wait a moment and try again."
            self._show_toast(msg, duration_ms=4200)
            return
        self._last_operation = "unload_model"
        self._last_retry_cb = self._unload_current_model
        self._dismiss_recovery_banner()
        self._set_busy(True)
        self.lbl_active_model.setText("Unloading model…")
        self.sig_unload_model.emit()

    @Slot(object, object)
    def _on_model_unloaded(self, status: dict[str, Any], snap: Any) -> None:
        self.lbl_active_model.setText("No model loaded yet")
        self._refresh_hw_pill(status)
        if snap is not None:
            self._on_telemetry_snapshot(snap)
        for spec in self._tab_specs:
            spec.widget.on_model_unloaded(status)
        self.sculpt_tab.refresh_view()
        if self._guard_dialog is not None:
            self._guard_dialog.refresh_diagnostics()

    def _on_vram_evicted(self, summary: str) -> None:
        self._refresh_hw_pill()
        self.sculpt_tab.refresh_view()
        if summary:
            self._show_toast(f"🧹 {summary}", duration_ms=4200)

    def _show_guard_dialog(self) -> None:
        dlg = SystemGuardDialog(
            self.engine,
            self.guard,
            parent=self,
            unload_model_cb=self._unload_model_for_guard_dialog,
            settings_store=self.settings_store,
        )
        dlg.model_unloaded.connect(self._on_model_unloaded)
        dlg.vram_changed.connect(self._on_vram_evicted)
        self._guard_dialog = dlg
        try:
            dlg.exec()
        finally:
            self._guard_dialog = None

    # ------------------------------------------------------------------
    # Busy & Status Coordination
    # ------------------------------------------------------------------

    def _sync_device_selector(self) -> None:
        if not hasattr(self, "combo_device"):
            return
        target = "cpu" if getattr(self.engine, "device", "cpu") == "cpu" else "auto"
        idx = self.combo_device.findData(target)
        if idx >= 0 and self.combo_device.currentIndex() != idx:
            self.combo_device.blockSignals(True)
            try:
                self.combo_device.setCurrentIndex(idx)
            finally:
                self.combo_device.blockSignals(False)

    def _on_device_selector_changed(self, _index: int = -1) -> None:
        if self._busy or getattr(self.engine, "generating", False) or getattr(self.engine, "loading", False):
            self._sync_device_selector()
            return
        requested = str(self.combo_device.currentData() or "auto")
        cur_device = getattr(self.engine, "device", "cpu")
        if requested == "cpu" and cur_device == "cpu":
            return
        if requested == "auto" and cur_device in ("cuda", "mps"):
            return

        pipe = getattr(self.engine, "pipe", None)
        had_hosted = MirrorWorker._is_hosted_pipe(pipe)
        had_local_model = (pipe is not None or bool(getattr(self.engine, "model_id", None))) and not had_hosted
        self._device_switch_had_hosted = had_hosted
        self._last_operation = "set_device"
        self._dismiss_recovery_banner()
        self._set_busy(True)
        if had_local_model:
            self.lbl_active_model.setText("Switching compute device…")
        self.sig_set_device.emit(requested, had_local_model)

    @Slot(object, str, bool, object)
    def _on_device_switched(self, st: dict[str, Any], requested: str, had_model: bool, snap: Any) -> None:
        new_device = str(st.get("device") or self.engine.device)
        had_hosted = bool(getattr(self, "_device_switch_had_hosted", False)) or MirrorWorker._is_hosted_pipe(
            getattr(self.engine, "pipe", None)
        )
        self._device_switch_had_hosted = False
        had_local_model = bool(had_model) and not had_hosted
        unloaded_local = had_local_model and getattr(self.engine, "pipe", None) is None and not st.get("model_id")
        self._sync_device_selector()
        if unloaded_local:
            self.lbl_active_model.setText("No model loaded yet")
        self._refresh_hw_pill(st)
        if snap is not None:
            self._on_telemetry_snapshot(snap)
        for spec in self._tab_specs:
            if unloaded_local:
                spec.widget.on_model_unloaded(st)
            spec.widget.on_device_changed(st)
        self.sculpt_tab.refresh_view()

        if requested in ("auto", "cuda") and new_device == "cpu":
            self._show_toast("No GPU detected — staying in CPU Mode", duration_ms=4000)
        elif new_device == "cpu":
            if had_hosted:
                msg = "Switched local device to CPU Mode (Free Hosted model kept loaded)"
            elif unloaded_local:
                msg = "Switched to CPU Mode (model unloaded · RAM-only safety guard)"
            else:
                msg = "Switched to CPU Mode (RAM-only safety guard)"
            self._show_toast(msg, duration_ms=4000)
        else:
            dev_name = str(st.get("device_name") or new_device.upper())
            if had_hosted:
                msg = f"Switched local device to GPU Mode: {dev_name} (Free Hosted model kept loaded)"
            elif unloaded_local:
                msg = f"Switched to GPU Mode: {dev_name} (model unloaded)"
            else:
                msg = f"Switched to GPU Mode: {dev_name}"
            self._show_toast(msg, duration_ms=4000)

    @Slot(str)
    def _on_device_switch_failed(self, msg: str) -> None:
        self._sync_device_selector()
        self._refresh_hw_pill()
        self._show_toast(f"Cannot switch device right now: {msg}", duration_ms=4200)

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        self.guard.set_job_active(busy)
        if hasattr(self, "combo_device"):
            self.combo_device.setEnabled(not busy)
        for spec in self._tab_specs:
            spec.widget.on_busy_changed(busy)

    @staticmethod
    def _set_widget_severity(widget: QWidget, severity: str) -> None:
        if widget.property("severity") == severity:
            return
        widget.setProperty("severity", severity)
        style = widget.style()
        if style is not None:
            style.unpolish(widget)
            style.polish(widget)
        widget.update()

    @Slot(object)
    def _on_telemetry_snapshot(self, snap: ResourceSnapshot) -> None:
        icon = "🟢" if snap.health == "ok" else ("🟠" if snap.health == "warn" else "🔴")
        is_cpu = getattr(self.engine, "device", "cpu") == "cpu" or getattr(snap, "execution_device", "auto") == "cpu"
        self.pill_health.setText(f"{icon} {snap.compact_label()} ▾")
        severity = snap.health if snap.health in ("warn", "critical") else ""
        self._set_widget_severity(self.pill_health, severity)
        self._set_widget_severity(self.btn_evict_vram, "" if is_cpu else severity)
        self.btn_evict_vram.setVisible(not is_cpu)
        if self._guard_dialog is not None:
            self._guard_dialog.update_telemetry(snap)

    @Slot(str, object)
    def _on_guard_emergency_abort(self, reason: str, _snap: ResourceSnapshot) -> None:
        self._cancel_active()
        self.viewer_tab.clear_pending_resolving()
        if getattr(self.engine, "device", "cpu") == "cpu":
            self._set_status_text("🛡 Safety Abort — low System RAM")
        else:
            self._set_status_text("🛡 Safety Abort — freed GPU")
        self._show_toast(f"🛡 Safety Guard aborted run to prevent PC freeze: {reason}", duration_ms=5000)

    def _preflight_or_notify(
        self,
        action: str,
        is_background: bool = False,
        *,
        params: PreflightParams | None = None,
        **kwargs: Any,
    ) -> bool:
        exec_dev = getattr(self.engine, "device", None)
        if params is not None:
            if not isinstance(params, PreflightParams):
                raise TypeError(f"params must be a PreflightParams instance, got {type(params).__name__}")
            if kwargs:
                raise TypeError(
                    f"Cannot specify both 'params' and legacy preflight argument(s): {', '.join(sorted(kwargs))}"
                )
            if params.execution_device is None and exec_dev is not None:
                preflight_params = dataclasses.replace(params, execution_device=exec_dev)
            else:
                preflight_params = params
        else:
            if exec_dev is not None:
                kwargs.setdefault("execution_device", exec_dev)
            preflight_params = PreflightParams(
                model_loaded=(getattr(self.engine, "pipe", None) is not None),
                is_background=is_background,
                **kwargs,
            )
        dec = self.guard.check_preflight(action, params=preflight_params)
        if dec.allowed:
            return True
        if is_background:
            self._set_status_text(dec.reason[:54])
            return False
        record_diagnostic("preflight", action, dec.reason, level="warn")
        info = map_exception_to_recovery(
            dec.reason,
            operation="preflight",
            context={"suggestion": dec.suggestion},
        )
        self._show_recovery_banner(info, retry_cb=self._last_retry_cb)
        return False

    @Slot(object)
    def _on_local_assets_ready(self, assets: dict[str, Any]) -> None:
        self._local_assets = assets
        self._assets_ready = True
        self.image_tab.set_local_assets(assets)
        self.video_tab.set_local_assets(assets)
        self.video_redraw_tab.set_local_assets(assets)
        self.comic_tab.set_local_assets(assets)
        if self._pending_select_model_path:
            target_path = self._pending_select_model_path
            self._pending_select_model_path = ""
            selected_img = self.image_tab.select_model_by_id(target_path)
            selected_vid = self.video_tab.select_model_by_id(target_path)
            selected_comic = self.comic_tab.select_model_by_id(target_path)
            if selected_img or selected_vid or selected_comic:
                self._show_toast(f"Model ready: {Path(target_path).name}")
        if not self._busy and not self.pill_status.property("error"):
            if not self._refresh_hw_pill():
                n_models = len(assets.get("models") or [])
                if n_models > 0:
                    self._set_status_text(f"Local-only · Ready ({n_models} models)")
                else:
                    self._set_status_text("Ready · Free Hosted or Get Models")

    def _set_status_error_style(self, is_error: bool) -> None:
        self.pill_status.setProperty("error", is_error)
        self.pill_status.style().unpolish(self.pill_status)
        self.pill_status.style().polish(self.pill_status)

    def _set_status_text(self, text: str) -> None:
        if text:
            self._set_status_error_style(False)
            self.pill_status.setText(text[:54])

    def _active_prompt_redactions(self) -> list[str]:
        prompts: list[str] = []
        for spec in self._tab_specs:
            prompts.extend(spec.widget.prompt_redaction_texts())
        return prompts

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
        if cb is None and rec.category in ("model_missing", "hosted_unsupported"):
            cb = lambda: self.switch_to_tab(WorkspaceTabId.IMAGE_GEN)
        self._show_recovery_banner(rec, retry_cb=cb)

    def _refresh_hw_pill(self, status: dict[str, Any] | None = None) -> bool:
        st = status if status is not None else self.engine.get_status()
        mid = st.get("model_id")
        caps = st.get("capabilities") or {}
        if mid:
            arch = caps.get("arch", st.get("family", ""))
            if caps.get("is_hosted") or is_hosted_model_id(str(mid)):
                display_name = str(caps.get("short_name") or mid)
                self.lbl_active_model.setText(f"Loaded: ☁ {display_name}  ({arch} · No Sign-Up)")
            else:
                self.lbl_active_model.setText(f"Loaded: {Path(str(mid)).name}  ({arch})")
        else:
            self.lbl_active_model.setText("No model loaded — pick a local model or open Get Models")
        if mid and (caps.get("is_hosted") or is_hosted_model_id(str(mid))):
            short = str(caps.get("short_name") or "Hosted")[:24]
            self.pill_status.setText(f"☁ {short}  ·  Free Cloud")
            return True
        snap = self.guard.latest() if self.guard is not None else None
        if str(st.get("device") or getattr(self.engine, "device", "")).lower() == "cpu":
            short = Path(str(mid)).stem[:18] if mid else "Idle"
            if snap is not None and snap.ram_total_gb > 0:
                self.pill_status.setText(f"● CPU Mode · {short} · RAM {snap.ram_avail_gb:.0f}G free")
            else:
                self.pill_status.setText(f"● CPU Mode · {short}")
            return True
        vram_used = snap.vram_used_gb if snap is not None else None
        vram_total = snap.vram_total_gb if snap is not None else None
        if vram_used is None or vram_total is None:
            vram_used = st.get("vram_used_gb")
            vram_total = st.get("vram_total_gb")
        if vram_used is not None and vram_total is not None:
            short = Path(str(mid)).stem[:18] if mid else "Idle"
            self.pill_status.setText(f"● {short}  ·  {vram_used:.1f}/{vram_total:.0f} GB")
            return True
        return False

    def _on_tab_changed(self, idx: int) -> None:
        prev = self._active_tab_idx
        if prev != idx and 0 <= prev < len(self._tab_specs):
            self._tab_specs[prev].widget.on_deactivated()
        self._active_tab_idx = idx
        if 0 <= idx < len(self._tab_specs):
            self._tab_specs[idx].widget.on_activated()

    # ------------------------------------------------------------------
    # Worker Dispatchers
    # ------------------------------------------------------------------

    def _cancel_active(self) -> None:
        self._pending_post_load_cb = None
        self._worker.snippet_cancel.set()
        self.engine.cancel()

    def _require_capability_or_notify(
        self,
        capability: str,
        operation: str,
        *,
        req_mid: str = "",
    ) -> bool:
        pipe = getattr(self.engine, "pipe", None)
        active_mid = str(getattr(self.engine, "model_id", "") or "")
        caps = getattr(self.engine, "capabilities", None)
        use_active = (not req_mid) or (req_mid == active_mid)
        status_or_caps = caps if use_active else None
        target_pipe = pipe if use_active else None
        target_mid = req_mid or active_mid

        if capability == "sculpt":
            supported, reason = resolve_sculpt_capability(
                status_or_caps,
                pipe=target_pipe,
                model_id=target_mid,
            )
        else:
            supported, reason = resolve_weight_inspection_capability(
                status_or_caps,
                pipe=target_pipe,
                model_id=target_mid,
            )
        if not supported:
            info = map_exception_to_recovery(reason, operation=operation)
            self._show_recovery_banner(info, retry_cb=self._show_model_hub_dialog)
            return False
        return True

    def _pipe_supports_local_inspection(self, pipe: Any) -> bool:
        if pipe is None:
            return False
        can_inspect, _reason = resolve_weight_inspection_capability(
            getattr(self.engine, "capabilities", None),
            pipe=pipe,
            model_id=str(getattr(self.engine, "model_id", "") or ""),
        )
        return can_inspect

    def _run_background_auto_probe(self) -> None:
        if self._busy or not self._pipe_supports_local_inspection(getattr(self.engine, "pipe", None)):
            return
        if not self._preflight_or_notify(PreflightAction.SCAN_3D, is_background=True):
            return
        self._set_busy(True)
        self.sig_probe_activations_cached.emit(True)

    def _run_background_auto_scan(self) -> None:
        if self._busy or not self._pipe_supports_local_inspection(getattr(self.engine, "pipe", None)):
            return
        if self._preflight_or_notify(PreflightAction.SCAN_3D, is_background=True):
            self._set_busy(True)
            self.sig_scan_3d.emit()
        else:
            self.viewer_tab.on_scan_3d_error("paused by Safety Guard")

    def _ensure_model_loaded(self, operation: str, on_ready_cb: Callable[[], None]) -> bool:
        """Ensure a locally inspectable model is loaded before running a Model Viewer action.

        Returns True when a locally inspectable model is already loaded. Otherwise auto-loads
        the selected local model from Image Gen / Video Gen and queues `on_ready_cb` as the single
        pending post-load callback, or displays the inline RecoveryBanner when no model is selected
        or the active/selected model does not support local weight inspection.
        """
        pipe = getattr(self.engine, "pipe", None)
        if pipe is not None:
            if self._pipe_supports_local_inspection(pipe):
                return True
            self._pending_post_load_cb = None
            if MirrorWorker._is_hosted_pipe(pipe):
                msg = (
                    "Model inspection requires a local model and cannot run on a remote hosted model. "
                    "Download a free local model via '⬇ Get Models' to inspect its weights."
                )
            else:
                msg = (
                    "Model inspection requires a local model with weight inspection support. "
                    "Download a local model via '⬇ Get Models' to inspect its weights."
                )
            info = map_exception_to_recovery(msg, operation=operation)
            self._show_recovery_banner(info, retry_cb=self._show_model_hub_dialog)
            return False
        mid = self.image_tab.selected_model_id() or self.video_tab.selected_model_id()
        if not mid:
            self._pending_post_load_cb = None
            info = map_exception_to_recovery("Load a model first.", operation=operation)
            self._show_recovery_banner(info, retry_cb=lambda: self.switch_to_tab(WorkspaceTabId.IMAGE_GEN))
            return False
        if is_hosted_model_id(mid):
            self._pending_post_load_cb = None
            info = map_exception_to_recovery(
                "Model inspection requires a local model and cannot run on a remote hosted model. "
                "Download a free local model via '⬇ Get Models' to inspect its weights.",
                operation=operation,
            )
            self._show_recovery_banner(info, retry_cb=self._show_model_hub_dialog)
            return False
        self._start_load_model(mid, "auto", None, None, post_load_cb=on_ready_cb)
        return False

    @property
    def _pending_auto_scan(self) -> bool:
        return self._pending_post_load_cb is not None

    def _start_load_model(
        self,
        mid: str,
        offload: str,
        te: Any,
        vae: Any,
        allow_online: bool = False,
        *,
        post_load_cb: Callable[[], None] | None = None,
    ) -> None:
        if self._busy:
            return
        self._pending_post_load_cb = None
        hosted = is_hosted_model_id(mid)
        effective_online = bool(allow_online or hosted)
        self._last_operation = RecoveryOperation.LOAD_MODEL
        self._last_retry_cb = (
            lambda m=mid, o=offload, t=te, v=vae, ao=effective_online: self._start_load_model(
                m, o, t, v, allow_online=ao
            )
        )
        self._dismiss_recovery_banner()
        if not hosted and not self._preflight_or_notify(PreflightAction.LOAD_MODEL, model_path=mid):
            self._pending_post_load_cb = None
            return
        if post_load_cb is not None:
            self._pending_post_load_cb = post_load_cb
        elif not hosted and getattr(self.engine, "device", "cpu") != "cpu":
            self._pending_post_load_cb = self._run_background_auto_scan
        self._set_busy(True)
        self.sig_load.emit(mid, offload, te, vae, effective_online)

    def _start_compress_cpu(self, sparsity: float) -> None:
        if self._busy:
            return
        self._dismiss_recovery_banner()
        self._last_operation = RecoveryOperation.LOAD_MODEL
        self._last_retry_cb = lambda sp=sparsity: self._start_compress_cpu(sp)
        if getattr(self.engine, "pipe", None) is None:
            mid = self.image_tab.selected_model_id()
            if not mid or is_hosted_model_id(mid):
                info = map_exception_to_recovery(
                    "Select and load a local image model (e.g. Anima or SDXL) before running Sparse CPU compression.",
                    operation=RecoveryOperation.LOAD_MODEL,
                )
                self._show_recovery_banner(info)
                return
            self._start_load_model(
                mid,
                "auto",
                self.image_tab.combo_te.currentData(),
                self.image_tab.combo_vae.currentData(),
                allow_online=self.image_tab.allow_online_download(),
                post_load_cb=lambda sp=sparsity: self._start_compress_cpu(sp),
            )
            return
        self._set_busy(True)
        self.sig_compress_cpu.emit(float(sparsity))

    def _start_generate(self, tab_id: str, kw: dict[str, Any]) -> None:
        if self._busy:
            self._cancel_active()
            return
        self._last_operation = RecoveryOperation.GENERATE
        self._last_retry_cb = (
            self.video_tab.trigger_primary_action if tab_id == WorkspaceTabId.VIDEO_GEN else self.image_tab.trigger_primary_action
        )
        self._dismiss_recovery_banner()
        req_mid = str(kw.get("model_id") or "")
        is_hosted = is_hosted_model_id(req_mid) or (
            not req_mid and MirrorWorker._is_hosted_pipe(getattr(self.engine, "pipe", None))
        )
        if tab_id == "video_gen" and is_hosted:
            info = map_exception_to_recovery(
                "Video generation requires a local video model (such as Wan 2.1 or Wan 2.2) "
                "and cannot run on a free hosted image model. Download a local video model "
                "via '⬇ Get Models' or select one in the Video tab.",
                operation="generate",
            )
            self._show_recovery_banner(info, retry_cb=self._show_model_hub_dialog)
            return
        req_kw = dict(kw)
        if tab_id == "video_gen":
            req_kw["is_video"] = True
        action = PreflightAction.VIDEO_GEN if tab_id == WorkspaceTabId.VIDEO_GEN else PreflightAction.IMAGE_GEN
        sel_mid = self.video_tab.selected_model_id() if tab_id == WorkspaceTabId.VIDEO_GEN else req_mid
        stride_val = self.engine.resolve_spatial_stride(sel_mid, is_video=(tab_id == WorkspaceTabId.VIDEO_GEN))
        spatial_stride = stride_val if isinstance(stride_val, int) else 16
        if not is_hosted and not self._preflight_or_notify(
            action,
            width=int(req_kw.get("width", 512)),
            height=int(req_kw.get("height", 512)),
            grid=int(req_kw.get("grid", 1)),
            num_frames=int(req_kw.get("num_frames", 1)),
            is_video=(tab_id == WorkspaceTabId.VIDEO_GEN),
            use_liteca=bool(req_kw.get("teacache", False)),
            spatial_stride=spatial_stride,
        ):
            return
        self._set_busy(True)
        self.sig_generate.emit(tab_id, req_kw)

    def _start_compare(self, kw: dict[str, Any]) -> None:
        if self._busy:
            return
        self._last_operation = RecoveryOperation.COMPARE_AB
        self._last_retry_cb = self.image_tab.trigger_compare
        self._dismiss_recovery_banner()
        req_mid = str(kw.get("model_id") or "")
        if not self._require_capability_or_notify("sculpt", RecoveryOperation.COMPARE_AB, req_mid=req_mid):
            return
        if not self._preflight_or_notify(
            PreflightAction.IMAGE_GEN,
            width=int(kw.get("width", 512)),
            height=int(kw.get("height", 512)),
            grid=1,
        ):
            return
        self._set_busy(True)
        self.sig_compare.emit(kw)

    def _start_scan_3d(self) -> None:
        if self._busy:
            return
        self._last_operation = RecoveryOperation.SCAN_3D
        self._last_retry_cb = self._start_scan_3d
        self._dismiss_recovery_banner()
        if not self._ensure_model_loaded(RecoveryOperation.SCAN_3D, self._start_scan_3d):
            return
        if not self._preflight_or_notify(PreflightAction.SCAN_3D):
            return
        self._set_busy(True)
        self.sig_scan_3d.emit()

    def _start_search_heatmap(self, query: str, heat_mode: str) -> None:
        if self._busy:
            return
        self._last_operation = RecoveryOperation.SEARCH_HEATMAP
        self._last_retry_cb = lambda q=query, m=heat_mode: self._start_search_heatmap(q, m)
        self._dismiss_recovery_banner()
        if not self._ensure_model_loaded(RecoveryOperation.SEARCH_HEATMAP, self._last_retry_cb):
            return
        if not self._preflight_or_notify(PreflightAction.SCAN_3D):
            return
        self._set_busy(True)
        self.sig_search_heatmap.emit(query, heat_mode)

    def _start_scan_xray_2d(self, word: str, baseline: str) -> None:
        if self._busy:
            return
        self._last_operation = "scan_xray_2d"
        self._last_retry_cb = lambda w=word, b=baseline: self._start_scan_xray_2d(w, b)
        self._dismiss_recovery_banner()
        if not self._ensure_model_loaded("scan_xray_2d", self._last_retry_cb):
            return
        if not self._preflight_or_notify(PreflightAction.SCAN_3D):
            return
        self._set_busy(True)
        self.sig_scan_xray_2d.emit(word, baseline)

    def _start_decode_dictionary(self, mode: str) -> None:
        if self._busy:
            return
        self._last_operation = "decode_dictionary"
        self._last_retry_cb = lambda m=mode: self._start_decode_dictionary(m)
        self._dismiss_recovery_banner()
        if not self._ensure_model_loaded("decode_dictionary", self._last_retry_cb):
            return
        if not self._preflight_or_notify(PreflightAction.SCAN_3D):
            return
        self._set_busy(True)
        self.sig_decode_dictionary.emit(mode)

    def _start_resolve_snippets(self, items: list[dict[str, Any]], tier: str, is_background: bool = False) -> None:
        if self._busy or getattr(self.engine, "pipe", None) is None or not items:
            self.viewer_tab.clear_pending_resolving()
            return
        if not is_background:
            self._last_operation = RecoveryOperation.RESOLVE_SNIPPETS
            self._last_retry_cb = lambda it=list(items), t=tier: self._start_resolve_snippets(it, t, False)
            self._dismiss_recovery_banner()
        if not self._preflight_or_notify(PreflightAction.RESOLVE_SNIPPETS, is_background=is_background, snippet_count=len(items)):
            self.viewer_tab.clear_pending_resolving()
            return
        self._set_busy(True)
        self.sig_resolve_snippets.emit(items, tier)

    def _start_attach_sculptor(self) -> None:
        if self._busy or getattr(self.engine, "pipe", None) is None:
            return
        self._last_operation = "attach_sculptor"
        self._set_busy(True)
        self.sig_attach_sculptor.emit()

    def _start_rebuild_lora(self) -> None:
        if self._busy:
            return
        if getattr(self.engine, "pipe", None) is None:
            info = map_exception_to_recovery("Load a model first.", operation=RecoveryOperation.REBUILD_LORA)
            self._show_recovery_banner(info, retry_cb=lambda: self.switch_to_tab(WorkspaceTabId.IMAGE_GEN))
            return
        self._last_operation = RecoveryOperation.REBUILD_LORA
        self._last_retry_cb = self._start_rebuild_lora
        self._dismiss_recovery_banner()
        if not self._preflight_or_notify(PreflightAction.REBUILD_LORA):
            return
        self._set_busy(True)
        self.sig_rebuild_lora.emit()

    def _start_save_lora(self, path: str) -> None:
        if self._busy:
            return
        self._last_operation = RecoveryOperation.SAVE_LORA
        self._last_retry_cb = lambda p=path: self._start_save_lora(p)
        self._dismiss_recovery_banner()
        self._set_busy(True)
        self.sig_save_lora.emit(path, str(self.engine.model_id or ""))

    def _start_load_lora(self, path: str) -> None:
        if self._busy:
            return
        if getattr(self.engine, "pipe", None) is None:
            info = map_exception_to_recovery("Load a model first.", operation=RecoveryOperation.LOAD_LORA)
            self._show_recovery_banner(info, retry_cb=lambda: self.switch_to_tab(WorkspaceTabId.IMAGE_GEN))
            return
        self._last_operation = RecoveryOperation.LOAD_LORA
        self._last_retry_cb = lambda p=path: self._start_load_lora(p)
        self._dismiss_recovery_banner()
        self._set_busy(True)
        self.sig_load_lora.emit(path)

    def _start_export_video(self, run_id: str, tile_idx: int, path: str, fps: int) -> None:
        if self._busy:
            return
        self._last_operation = "export_video"
        self._last_retry_cb = lambda r=run_id, ti=tile_idx, p=path, f=fps: self._start_export_video(r, ti, p, f)
        self._dismiss_recovery_banner()
        self._set_busy(True)
        self.sig_export_video.emit(run_id, tile_idx, path, fps)

    def _start_redraw_video(self, kw: dict[str, Any]) -> None:
        if self._busy:
            self._cancel_active()
            return
        self._last_operation = RecoveryOperation.REDRAW_VIDEO
        self._last_retry_cb = self.video_redraw_tab.trigger_primary_action
        self._dismiss_recovery_banner()
        req_w = int(kw.get("width") or 512)
        req_h = int(kw.get("height") or 512)
        if not self._preflight_or_notify(
            PreflightAction.IMAGE_GEN,
            width=max(64, req_w),
            height=max(64, req_h),
            grid=1,
        ):
            return
        self._set_busy(True)
        self.sig_redraw_video.emit(kw)

    def _start_export_redrawn_video(self, run_id: str, path: str, keep_audio: bool) -> None:
        if self._busy:
            return
        self._last_operation = RecoveryOperation.EXPORT_VIDEO
        self._last_retry_cb = lambda r=run_id, p=path, ka=keep_audio: self._start_export_redrawn_video(r, p, ka)
        self._dismiss_recovery_banner()
        self._set_busy(True)
        self.sig_export_redrawn_video.emit(run_id, path, bool(keep_audio))

    @Slot(object)
    def _on_redraw_ev(self, ev: dict[str, Any]) -> None:
        self.video_redraw_tab.handle_redraw_event(ev)

    def _start_generate_comic(self, kw: dict[str, Any]) -> None:
        if self._busy:
            self._cancel_active()
            return
        self._last_operation = RecoveryOperation.GENERATE_COMIC
        self._last_retry_cb = self.comic_tab.trigger_primary_action
        self._dismiss_recovery_banner()
        if not self._preflight_or_notify(
            PreflightAction.IMAGE_GEN,
            width=int(kw.get("width", 512)),
            height=int(kw.get("height", 512)),
            grid=1,
        ):
            return
        self._set_busy(True)
        self.sig_generate_comic.emit(kw)

    @Slot(object)
    def _on_comic_ev(self, ev: dict[str, Any]) -> None:
        self.comic_tab.handle_comic_event(ev)

    def _start_probe_activations(self) -> None:
        if self._busy:
            return
        if getattr(self.engine, "pipe", None) is None:
            info = map_exception_to_recovery("Load an image or video model first.", operation=RecoveryOperation.PROBE_ACTIVATIONS)
            self._show_recovery_banner(info, retry_cb=lambda: self.switch_to_tab(WorkspaceTabId.IMAGE_GEN))
            return
        if not self._require_capability_or_notify("weight_inspection", RecoveryOperation.PROBE_ACTIVATIONS):
            return
        self._last_operation = RecoveryOperation.PROBE_ACTIVATIONS
        self._last_retry_cb = self._start_probe_activations
        self._dismiss_recovery_banner()
        self._set_busy(True)
        self.sig_probe_activations.emit()

    @Slot(object)
    def _on_probe_done(self, report: Any) -> None:
        self.image_tab.set_probe_report(report)
        self.video_tab.set_probe_report(report)
        self._set_status_text(f"Probed {Path(str(report.model_id)).name} · Best: {report.best_style}")
        self._show_toast(f"Activation probe complete — best style: {report.best_style}")

    def _start_build_prompt_bank(self, use_cache: bool = True) -> None:
        if self._busy:
            return
        if getattr(self.engine, "pipe", None) is None:
            info = map_exception_to_recovery(
                "Load an image or video model first.",
                operation=RecoveryOperation.PROBE_ACTIVATIONS,
            )
            self._show_recovery_banner(info, retry_cb=lambda: self.switch_to_tab(WorkspaceTabId.IMAGE_GEN))
            return
        if not self._require_capability_or_notify("weight_inspection", RecoveryOperation.PROBE_ACTIVATIONS):
            return
        self._last_operation = RecoveryOperation.PROBE_ACTIVATIONS
        self._last_retry_cb = lambda: self._start_build_prompt_bank(use_cache)
        self._dismiss_recovery_banner()
        self._set_busy(True)
        self.sig_build_prompt_bank.emit(bool(use_cache))

    @Slot(object)
    def _on_prompt_bank_done(self, bank: Any) -> None:
        self.prompt_tab.set_weight_bank(bank)
        model_name = Path(str(getattr(bank, "model_id", "model"))).name
        n_layers = int(getattr(bank, "num_layers_probed", 0))
        self._set_status_text(f"Prompt weights scanned for {model_name} ({n_layers} layers)")
        self._show_toast(f"Weight Prompt Generator ready — {n_layers} cross-attn layers scanned")

    # ------------------------------------------------------------------
    # Worker Result Handlers
    # ------------------------------------------------------------------

    @Slot(object)
    def _on_model_loaded(self, status: dict[str, Any]) -> None:
        self._sync_device_selector()
        self._refresh_hw_pill(status)
        for spec in self._tab_specs:
            spec.widget.on_model_loaded(status)
        if (
            bool((status.get("capabilities") or {}).get("is_video"))
            and self.video_tab.auto_weight_prompt_enabled()
            and self._pending_post_load_cb in (None, self._run_background_auto_scan)
        ):
            self._pending_post_load_cb = self._run_background_auto_probe
        self.sculpt_tab.refresh_view()
        report = status.get("compression_report")
        if report is not None and hasattr(report, "summary"):
            self._show_toast(report.summary, duration_ms=6500)

    @Slot()
    def _on_busy_done(self) -> None:
        self._set_busy(False)
        cb = self._pending_post_load_cb
        self._pending_post_load_cb = None
        if cb is not None and self._pipe_supports_local_inspection(getattr(self.engine, "pipe", None)):
            cb()

    @Slot(str, object)
    def _on_stream_ev(self, target_tab: str, ev: dict[str, Any]) -> None:
        if ev.get("type") == StreamEventType.ERROR:
            msg = str(ev.get("message", "Unknown error"))
            record_diagnostic(f"stream:{target_tab}", "StreamError", msg, level="error")
            self._on_error(map_exception_to_recovery(msg, operation=RecoveryOperation.GENERATE))
            return
        if ev.get("type") == StreamEventType.STATUS:
            msg = str(ev.get("message") or "")
            if msg:
                self._set_status_text(msg)
            if isinstance(ev.get("status"), dict):
                self._refresh_hw_pill(ev["status"])
            return
        if target_tab == WorkspaceTabId.VIDEO_GEN or ev.get("is_video"):
            self.video_tab.handle_stream_event(ev)
        else:
            self.image_tab.handle_stream_event(ev)

    @Slot(str, object)
    def _on_ab_ev(self, side: str, ev: dict[str, Any]) -> None:
        ev_type = ev.get("type")
        if ev_type == "status":
            msg = str(ev.get("message") or "")
            if msg:
                self._set_status_text(msg)
            if isinstance(ev.get("status"), dict):
                self._refresh_hw_pill(ev["status"])
            return
        if ev_type in ("step", "error", "cancelled"):
            self.image_tab.handle_ab_event(side, ev)

    @Slot(object)
    def _on_ab_done(self, result: Any) -> None:
        info = result if isinstance(result, dict) else {}
        status = str(info.get("status") or "")
        if status == "ok":
            self._set_status_text("Compare complete — Original vs Sculpted")
        elif status == "cancelled":
            self._set_status_text("Compare cancelled")
        else:
            side = info.get("side")
            if side == "base":
                label = "Compare failed — Original"
            elif side == "edited":
                label = "Compare failed — Sculpted"
            else:
                label = "Compare failed"
            self._set_status_error_style(True)
            self.pill_status.setText(label[:54])

    def _sculptor_rules(self) -> list[Any]:
        sc = self.engine.sculptor
        return sc.get_rules() if hasattr(sc, "get_rules") else list(getattr(sc, "rules", []) or [])

    def _sculptor_head_scales(self) -> dict[tuple[int, int], float]:
        sc = self.engine.sculptor
        return sc.get_head_scales() if hasattr(sc, "get_head_scales") else dict(getattr(sc, "head_scales", {}) or {})

    def _erased_word_set(self) -> set[str]:
        erased: set[str] = set()
        for r in self._sculptor_rules():
            if not getattr(r, "enabled", True):
                continue
            src = r.erase or r.label or ""
            for tok in src.split(","):
                if tok.strip():
                    erased.add(tok.strip().lower())
        return erased

    @Slot(object, object, object, object)
    def _on_scan_3d_done(self, atlas: Any, dict_res: Any, galaxy: Any, cached: Any) -> None:
        self.viewer_tab.set_scan_results(
            atlas, dict_res, galaxy, cached or {}, self._sculptor_head_scales(), self._erased_word_set()
        )
        if self._guard_dialog is not None:
            self._guard_dialog.refresh_diagnostics()
        self._show_toast(f"3D Model Viewer ready — {len(atlas.words)} concepts mapped")

    @Slot(object, object)
    def _on_heatmap_done(self, heat_res: dict[str, Any], xray_res: Any) -> None:
        self.viewer_tab.set_heatmap_results(
            heat_res, xray_res, self._sculptor_head_scales(), self._erased_word_set()
        )

    @Slot(object)
    def _on_xray_2d_done(self, xray_res: ConceptXRayResult) -> None:
        self.viewer_tab.set_xray_2d_result(xray_res)
        self._set_status_text(f"2D X-Ray complete for “{xray_res.search_word}”")
        self._show_toast(f"2D Brain X-Ray scanned {len(xray_res.layer_names)} layers")

    @Slot(object)
    def _on_dict_done(self, dict_res: ModelDictionaryResult) -> None:
        self.viewer_tab.set_dictionary_result(dict_res)
        self._set_status_text(f"Decoded {len(dict_res.entries)} heads ({dict_res.mode})")
        self._show_toast(f"Decoded {len(dict_res.entries)} attention heads")

    def _start_clear_snippets(self, model_key: str) -> None:
        self.sig_clear_snippets.emit(model_key)

    @Slot(str, str, object, int)
    def _on_snippet_ready(self, key: str, tier: str, pil_img: Any, elapsed_ms: int) -> None:
        self.viewer_tab.on_snippet_resolved(key, tier, pil_img, elapsed_ms)

    @Slot(int, str)
    def _on_snippets_cleared(self, count: int, error: str) -> None:
        self.viewer_tab.on_snippets_cleared(count, error)

    @Slot(object)
    def _on_lora_rebuilt(self, summary: dict[str, Any]) -> None:
        self.sculpt_tab.refresh_view()
        self._set_status_text(f"Negative LoRA updated · {summary.get('active_rules', 0)} rules")

    @Slot(object)
    def _on_lora_loaded(self, info: dict[str, Any]) -> None:
        self._sync_sculpt_across_tabs()
        self._show_toast(f"Loaded Negative LoRA ({info.get('loaded_modules', 0)} layers)")

    @Slot(object)
    def _on_error(self, err: Any) -> None:
        self._pending_post_load_cb = None
        if isinstance(err, RecoveryInfo):
            info = err
        else:
            info = map_exception_to_recovery(err, operation=self._last_operation)
        if info.operation == RecoveryOperation.SCAN_3D:
            self.viewer_tab.on_scan_3d_error(info.title)
        retry_cb = (
            (lambda: self.switch_to_tab(WorkspaceTabId.IMAGE_GEN))
            if info.category in ("model_missing", "hosted_unsupported")
            else self._last_retry_cb
        )
        self._show_recovery_banner(info, retry_cb=retry_cb)

    # ------------------------------------------------------------------
    # Cross-Tab Handoffs & Sculpt Sync
    # ------------------------------------------------------------------

    def _handoff_prompt_to_image(self, prompt: str) -> None:
        self.image_tab.set_prompt(prompt)
        self.switch_to_tab(WorkspaceTabId.IMAGE_GEN)
        self._show_toast(f"Sent “{prompt[:28]}” → Image Generation")

    def _handoff_prompt_to_video(self, prompt: str) -> None:
        self.video_tab.set_prompt(prompt)
        self.switch_to_tab(WorkspaceTabId.VIDEO_GEN)
        self._show_toast(f"Sent “{prompt[:28]}” → Video Generation")

    def _handoff_generated_prompt_to_image(self, positive: str, negative: str) -> None:
        self.image_tab.set_prompt(positive)
        if negative.strip():
            self.image_tab.set_negative_prompt(negative.strip())
        self.switch_to_tab(WorkspaceTabId.IMAGE_GEN)
        self._show_toast(f"Sent prompt + negative → Image Generation")

    def _handoff_generated_prompt_to_video(self, positive: str, negative: str) -> None:
        self.video_tab.set_prompt(positive)
        if negative.strip():
            self.video_tab.set_negative_prompt(negative.strip())
        self.switch_to_tab(WorkspaceTabId.VIDEO_GEN)
        self._show_toast(f"Sent prompt + negative → Video Generation")

    def _handoff_image_to_video(self, pil_img: Any, label: str) -> None:
        self.video_tab.set_start_frame(pil_img, label)
        self.switch_to_tab(WorkspaceTabId.VIDEO_GEN)
        self._show_toast("Loaded start frame in Video Generation (I2V)")

    def _handoff_video_frame_to_image(self, pil_img: Any, label: str) -> None:
        self.image_tab.set_input_image(pil_img, label)
        self.switch_to_tab(WorkspaceTabId.IMAGE_GEN)
        self._show_toast(f"Loaded {label} as img2img input")

    def _grab_image_for_video(self) -> None:
        im = self.image_tab.get_current_pil()
        if im is None:
            self._show_toast("Generate an image in the Image tab first")
            return
        self.video_tab.set_start_frame(im, "Latest Image Tab frame")
        self._show_toast("Grabbed image from Image tab as I2V start frame")

    def _handoff_compare_in_image(self) -> None:
        self.switch_to_tab(WorkspaceTabId.IMAGE_GEN)
        self.image_tab.trigger_compare()

    def _handoff_comic_compare_in_image(self, panel_prompt: str) -> None:
        if panel_prompt.strip():
            self.image_tab.set_prompt(panel_prompt.strip())
        self.switch_to_tab(WorkspaceTabId.IMAGE_GEN)
        self.image_tab.trigger_compare()

    def _sync_sculpt_across_tabs(self) -> None:
        self.sculpt_tab.refresh_view()
        self.viewer_tab.sync_sculpt_state(self._sculptor_head_scales(), self._erased_word_set())

    def _on_add_sculpt_rule(self, rule: SuppressionRule) -> None:
        if self._busy:
            return
        if not self._require_capability_or_notify("sculpt", RecoveryOperation.REBUILD_LORA):
            return
        self.engine.sculptor.add_rule(rule)
        self._sync_sculpt_across_tabs()
        self._start_rebuild_lora()

    def _on_remove_sculpt_rule(self, idx: int) -> None:
        if self._busy:
            return
        removed = self.engine.sculptor.remove_rule(idx)
        if removed is None:
            return
        self._sync_sculpt_across_tabs()
        self._start_rebuild_lora()

    def _on_clear_sculpt_rules(self) -> None:
        if self._busy:
            return
        if self.engine.sculptor.clear_rules() == 0:
            return
        self._sync_sculpt_across_tabs()
        self._start_rebuild_lora()

    def _on_reset_sculpt_heads(self) -> None:
        if self._busy or not self.engine.sculptor.get_head_scales():
            return
        self.engine.sculptor.reset_head_scales(reattach=False)
        self._sync_sculpt_across_tabs()
        self._start_attach_sculptor()

    def _on_global_lora_scale_changed(self, scale: float) -> None:
        if self._busy:
            self.sculpt_tab.refresh_view()
            return
        self.engine.sculptor.set_global_lora_scale(scale)
        snap = self.engine.sculptor.get_snapshot()
        if getattr(self.engine, "pipe", None) is not None and snap["num_lora_modules"] > 0:
            needs_hooks = snap["lora_enabled"] and abs(scale) >= 1e-6
            if needs_hooks != snap["has_hooks"]:
                self._start_attach_sculptor()

    def _on_dampen_settings_changed(self, mode: str, enabled: bool) -> None:
        if self._busy:
            self._sync_sculpt_across_tabs()
            return
        self.engine.sculptor.set_dampen_settings(mode=mode, enabled=enabled)
        self._sync_sculpt_across_tabs()
        if getattr(self.engine, "pipe", None) is not None and self.engine.sculptor.get_head_scales():
            self._start_attach_sculptor()

    def _on_auto_shrink_hot_regions(self, xray_res: ConceptXRayResult, top_percent: float, target_scale: float) -> None:
        if self._busy:
            return
        count = self.engine.sculptor.auto_shrink_hot_regions(
            xray_res, top_percent=top_percent, target_scale=target_scale
        )
        self._sync_sculpt_across_tabs()
        self._show_toast(f"Auto-shrunk top {count} hot heads to scale {target_scale:.2f}")
        if getattr(self.engine, "pipe", None) is not None:
            self._start_attach_sculptor()

    def _on_reset_regions(self) -> None:
        if self._busy:
            return
        self.engine.sculptor.reset_head_scales(reattach=False)
        self._sync_sculpt_across_tabs()
        self._show_toast("Reset all X-Ray region scales back to 1.00")
        if getattr(self.engine, "pipe", None) is not None:
            self._start_attach_sculptor()

    def _on_erase_word(self, word: str) -> None:
        if self._busy:
            return
        if not self._require_capability_or_notify("sculpt", RecoveryOperation.REBUILD_LORA):
            return
        self.engine.sculptor.add_rule(
            SuppressionRule(erase=word, strength=1.0, rank=8, enabled=True, label=word)
        )
        self._sync_sculpt_across_tabs()
        self._show_toast(f"Erased “{word}”  (Ctrl+Z to undo)")
        self._start_rebuild_lora()

    def _on_carve_axis(self, layer_idx: int, _head_idx: int, label: str, vec: list[float]) -> None:
        if self._busy:
            return
        if not self._require_capability_or_notify("sculpt", RecoveryOperation.REBUILD_LORA):
            return
        self.engine.sculptor.add_rule(
            SuppressionRule(erase="", axis_vector=vec, target_layers=[layer_idx], strength=1.0, rank=8, enabled=True, label=label)
        )
        self._sync_sculpt_across_tabs()
        self._show_toast(f"Carved axis: {label[:26]}  (Ctrl+Z to undo)")
        self._start_rebuild_lora()

    def _on_shrink_head(self, li: int, hi: int, scale: float) -> None:
        if self._busy:
            return
        self.engine.sculptor.set_head_scale(li, hi, scale)
        self._sync_sculpt_across_tabs()
        if getattr(self.engine, "pipe", None) is not None:
            self._start_attach_sculptor()

    def _on_restore_head(self, li: int, hi: int) -> None:
        if self._busy:
            return
        self.engine.sculptor.set_head_scale(li, hi, 1.0)
        self._sync_sculpt_across_tabs()
        if getattr(self.engine, "pipe", None) is not None:
            self._start_attach_sculptor()

    def _on_sculpt_heads_batch(self, updates: list[tuple[int, int, float]]) -> None:
        if self._busy or not updates:
            return
        for li, hi, scale in updates:
            self.engine.sculptor.set_head_scale(int(li), int(hi), float(scale))
        self._sync_sculpt_across_tabs()
        if getattr(self.engine, "pipe", None) is not None:
            self._start_attach_sculptor()

    def _on_undo_sculpt(self) -> None:
        if self._busy:
            return
        sc = self.engine.sculptor
        if hasattr(sc, "pop_last_rule"):
            removed = sc.pop_last_rule()
        else:
            removed = sc.rules.pop() if getattr(sc, "rules", None) else None
        if removed is not None:
            self._sync_sculpt_across_tabs()
            self._show_toast(f"Restored “{(removed.label or removed.erase)[:24]}”")
            self._start_rebuild_lora()
        elif self._sculptor_head_scales():
            try:
                sc.reset_head_scales(reattach=False)
            except TypeError:
                sc.reset_head_scales()
            self._sync_sculpt_across_tabs()
            self._show_toast("Restored all faded heads")
            if getattr(self.engine, "pipe", None) is not None:
                self._start_attach_sculptor()

    def closeEvent(self, event: Any) -> None:
        register_ui_error_callback(None)
        self.guard.stop_polling()
        for spec in self._tab_specs:
            spec.widget.on_shutdown()
        get_shared_ui_task_runner().invalidate_owner(self)
        shutdown_qthread(self._thread, 3000, cancel_fn=self._cancel_active)
        super().closeEvent(event)


def main(argv: Sequence[str] | None = None) -> int:
    raw_args = list(sys.argv[1:] if argv is None else argv)
    cli_device, qt_extra_args = parse_device_cli_args(raw_args)
    protect_host_from_oom()
    configure_logging()
    install_qt_log_handler()
    app = QApplication([sys.argv[0], *qt_extra_args])
    app.setApplicationName("Magic Mirror")
    app.setStyleSheet(MAGIC_MIRROR_STYLE)
    win = MagicMirrorWindow(device=cli_device)
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
