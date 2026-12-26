"""Shared dark-studio theme, PictureTile widget, and base class for Magic Mirror workspace tabs."""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from string import Template
from typing import Any
import weakref

import numpy as np
from PIL import Image
from PySide6.QtCore import (
    QCoreApplication,
    QObject,
    QRectF,
    QRunnable,
    QSize,
    Qt,
    QThread,
    QThreadPool,
    QTimer,
    Signal,
    Slot,
)
from PySide6.QtGui import QColor, QImage, QPainter, QPixmap
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QSizePolicy,
    QWidget,
)
from shiboken6 import isValid

from assets import load_text_asset
from domain_types import ModelFamily
from error_recovery import RecoveryInfo, map_exception_to_recovery
from logging_utils import record_diagnostic


class WorkspaceTabId(StrEnum):
    """
    UI tab identifiers for ``MagicMirrorWindow`` workspace registration and routing.

    Intentionally separate from ``domain_types.PreflightAction``: although
    ``"image_gen"`` and ``"video_gen"`` share wire strings with preflight actions,
    tab IDs identify UI panels rather than resource-guard admission checks.
    """

    IMAGE_GEN = "image_gen"
    VIDEO_GEN = "video_gen"
    COMIC_SHEET = "comic_sheet"
    MODEL_VIEWER = "model_viewer"
    SCULPT = "sculpt"


TILE_ACTION_SAVE = "save"
TILE_ACTION_COPY = "copy"
TILE_ACTION_INPUT = "input"
TILE_ACTION_SEND_VIDEO = "send_video"
TILE_ACTION_COMPARE = "compare"
TILE_ACTIONS: tuple[str, ...] = (
    TILE_ACTION_SAVE,
    TILE_ACTION_COPY,
    TILE_ACTION_INPUT,
    TILE_ACTION_SEND_VIDEO,
    TILE_ACTION_COMPARE,
)


BUTTON_ID_SELECTORS: tuple[str, ...] = (
    "#PrimaryBtn",
    "#TealBtn",
    "#StopBtn",
    "#EraseBtn",
    "#DangerBtn",
    "#GhostBtn",
    "#SegBtn",
    "#ChipBtn",
    "#PresetPill",
    "#GuardPillBtn",
    "#BoosterChip",
    "#DemoPillActionBtn",
    "#ErrorRetryBtn",
    "#ErrorCopyBtn",
)

THEME_TOKENS: dict[str, str] = {
    # Surfaces
    "surface_window": "#07090f",
    "surface_base": "#090b12",
    "surface_canvas": "#070912",
    "surface_input": "#0b0e18",
    "surface_tile": "#0c101b",
    "surface_group": "#0d111c",
    "surface_search": "#0d111e",
    "surface_tab_idle": "#0f1320",
    "surface_card": "#101420",
    "surface_status": "#121828",
    "surface_tab_hover": "#141a2b",
    "surface_tooltip": "#151b2c",
    "surface_list_hover": "#161c2e",
    "surface_tab_selected": "#171e32",
    "surface_menu_hover": "#1d2742",
    "surface_list_selected": "#242e4f",
    "surface_table_alt": "#0f1422",
    "surface_table_header": "#13192b",
    "surface_disabled": "#141926",
    "surface_checkbox_disabled": "#121622",
    "surface_checkbox_checked_disabled": "#2b2847",
    "surface_scrollbar_track": "#0b0e18",
    "surface_scrollbar_handle": "#2c354c",
    "surface_scrollbar_handle_hover": "#47557a",
    "surface_scrollbar_handle_disabled": "#1c2233",
    # Borders
    "border_subtle": "#1e2538",
    "border_tab": "#1d253a",
    "border_tile": "#1f273d",
    "border_list": "#20283e",
    "border_card": "#222b44",
    "border_progress": "#222a40",
    "border_input": "#232b42",
    "border_status": "#242f4a",
    "border_search": "#25304d",
    "border_menu": "#2b3654",
    "border_combo_popup": "#2b3556",
    "border_tooltip": "#334066",
    "border_tab_selected": "#36446e",
    "border_checkbox": "#394461",
    "border_disabled": "#232b40",
    "border_checkbox_checked_disabled": "#3e3a66",
    # Text
    "text_bright": "#ffffff",
    "text_brand": "#f3f6ff",
    "text_card_title": "#f0f4ff",
    "text_input": "#eef2fc",
    "text_primary": "#e9eef8",
    "text_checkbox": "#dbe2f2",
    "text_section": "#d6e0f8",
    "text_card_sub": "#93a0bd",
    "text_tab_idle": "#8f9dbd",
    "text_muted": "#8492b0",
    "text_hint": "#7583a3",
    "text_disabled": "#8d99b5",
    # Accents & Focus
    "accent_purple": "#5d4ce6",
    "accent_purple_bright": "#7c6cff",
    "accent_purple_border": "#8a7dff",
    "accent_purple_hover_border": "#6f62ff",
    "accent_purple_selection": "#5b4fe0",
    "accent_teal": "#46e0cd",
    "accent_teal_soft": "#9debe0",
    "accent_teal_bright": "#e9fffb",
    "focus_ring": "#46e0cd",
    "focus_ring_bright": "#8cf5e8",
    # Base QPushButton
    "btn_bg": "#171d2f",
    "btn_border": "#27314c",
    "btn_fg": "#e4eaf8",
    "btn_hover_bg": "#1e263e",
    "btn_hover_border": "#6f62ff",
    # #PrimaryBtn (WCAG AA >= 4.5:1)
    "primary_bg": "#5d4ce6",
    "primary_border": "#8a7dff",
    "primary_fg": "#ffffff",
    "primary_hover_bg": "#6a59ef",
    "primary_hover_border": "#a296ff",
    # #TealBtn
    "teal_bg": "#133237",
    "teal_border": "#2f8580",
    "teal_fg": "#68f0df",
    "teal_hover_bg": "#1a434a",
    "teal_hover_border": "#46e0cd",
    # #StopBtn (WCAG AA >= 4.5:1)
    "stop_bg": "#c43345",
    "stop_border": "#ef6575",
    "stop_fg": "#ffffff",
    "stop_hover_bg": "#ad2839",
    "stop_hover_border": "#f4828f",
    # #EraseBtn (WCAG AA >= 4.5:1)
    "erase_bg": "#a82f45",
    "erase_border": "#e0526b",
    "erase_fg": "#fff2f4",
    "erase_hover_bg": "#be3750",
    "erase_hover_border": "#f07288",
    # #DangerBtn (WCAG AA >= 4.5:1)
    "danger_bg": "#a62639",
    "danger_border": "#e05368",
    "danger_fg": "#ffffff",
    "danger_hover_bg": "#be2e45",
    "danger_hover_border": "#f27488",
    # #GhostBtn
    "ghost_bg": "#121727",
    "ghost_border": "#242e48",
    "ghost_fg": "#cdd6ec",
    "ghost_hover_bg": "#1a2238",
    "ghost_hover_border": "#46e0cd",
    # #SegBtn
    "seg_bg": "#111625",
    "seg_border": "#222c46",
    "seg_fg": "#9ba8c6",
    "seg_checked_bg": "#252f52",
    "seg_checked_border": "#7c6cff",
    "seg_checked_fg": "#ffffff",
    # #ChipBtn
    "chip_bg": "#141a2b",
    "chip_border": "#25304d",
    "chip_fg": "#c5d0ec",
    "chip_checked_bg": "#5b4fe0",
    "chip_checked_border": "#8c82ff",
    "chip_checked_fg": "#ffffff",
    # #PresetPill
    "preset_bg": "#141a2b",
    "preset_border": "#26314f",
    "preset_fg": "#c5d1ef",
    "preset_hover_bg": "#1d263e",
    "preset_hover_border": "#46e0cd",
    "preset_hover_fg": "#ffffff",
    # #GuardPillBtn
    "guard_bg": "#141c2e",
    "guard_border": "#2f8580",
    "guard_fg": "#9debe0",
    "guard_hover_bg": "#1a263e",
    "guard_hover_border": "#46e0cd",
    "guard_hover_fg": "#e9fffb",
    # Severity variants (warn & critical for #GuardPillBtn and #GhostBtn, WCAG AA >= 4.5:1)
    "severity_warn_bg": "#2f2414",
    "severity_warn_border": "#e6a84c",
    "severity_warn_fg": "#ffe2a8",
    "severity_warn_hover_bg": "#3d2f1a",
    "severity_warn_hover_border": "#f2be6b",
    "severity_warn_hover_fg": "#fff2d1",
    "severity_critical_bg": "#381620",
    "severity_critical_border": "#ef5369",
    "severity_critical_fg": "#ffd0d7",
    "severity_critical_hover_bg": "#4a1d2a",
    "severity_critical_hover_border": "#f77487",
    "severity_critical_hover_fg": "#ffe8ec",
    # Demo & #DemoPillActionBtn (WCAG AA >= 4.5:1)
    "demo_fg": "#ffb95f",
    "demo_action_bg": "#14b8a6",
    "demo_action_fg": "#042420",
    "demo_action_hover_border": "#71f8e4",
    "demo_action_hover_fg": "#031e1a",
    # #BoosterChip
    "booster_bg": "#141a2b",
    "booster_border": "#25304d",
    "booster_fg": "#c5d0ec",
    "booster_hover_bg": "#1b243b",
    "booster_hover_border": "#46e0cd",
    "booster_hover_fg": "#ffffff",
    # #ErrorRetryBtn & #ErrorCopyBtn & Error Banner
    "error_status_bg": "#36131c",
    "error_status_border": "#ce023c",
    "error_status_fg": "#ffdad6",
    "error_banner_bg": "#271018",
    "error_banner_border": "#b81d48",
    "error_banner_icon": "#ffb3b6",
    "error_banner_title": "#ffdad6",
    "error_banner_body": "#ccc3d8",
    "error_retry_bg": "#6d28d9",
    "error_retry_border": "#9162ff",
    "error_retry_fg": "#ede0ff",
    "error_retry_hover_bg": "#5b21b6",
    "error_retry_hover_border": "#a78bfa",
    "error_retry_hover_fg": "#ffffff",
    "error_copy_bg": "#171b26",
    "error_copy_border": "#4a4455",
    "error_copy_fg": "#ccc3d8",
    "error_copy_hover_bg": "#232838",
    "error_copy_hover_border": "#6f6680",
    "error_copy_hover_fg": "#dfe2f2",
    "error_ghost_hover_bg": "#1b1f2b",
    # #RemovedPill
    "removed_bg": "#2a1721",
    "removed_border": "#6e2b40",
    "removed_fg": "#ffb8c6",
    "removed_hover_bg": "#3d1d2b",
    "removed_hover_border": "#e0526b",
    # Slider & Splitter
    "slider_groove": "#1e263c",
    "slider_handle": "#46e0cd",
    "slider_subpage": "#5d4ce6",
    "slider_groove_disabled": "#161b2a",
    "slider_handle_disabled": "#4f5a75",
    "splitter_handle": "#192033",
}

THEME_ALPHA_TOKENS: dict[str, str] = {
    "overlay_inspector_bg": "rgba(14, 18, 30, 235)",
    "overlay_demo_bg": "rgba(255, 185, 95, 32)",
    "overlay_demo_border": "rgba(255, 185, 95, 96)",
    "overlay_demo_pill_bg": "rgba(16, 20, 32, 232)",
    "overlay_demo_pill_border": "rgba(70, 224, 205, 115)",
    "overlay_empty_badge_bg": "rgba(70, 224, 205, 24)",
    "overlay_empty_badge_border": "rgba(70, 224, 205, 90)",
    "overlay_toast_bg": "rgba(20, 26, 44, 240)",
}


def build_magic_mirror_style(
    tokens: dict[str, str] | None = None,
    alpha_tokens: dict[str, str] | None = None,
) -> str:
    """Build the dark-studio Qt Style Sheet from centralized color and alpha tokens."""
    t = {**THEME_ALPHA_TOKENS, **THEME_TOKENS, **(alpha_tokens or {}), **(tokens or {})}
    disabled_btn_selectors = ",\n".join(
        [
            "QPushButton:disabled",
            *[f"{sel}:disabled" for sel in BUTTON_ID_SELECTORS],
            "#SegBtn:checked:disabled",
            "#ChipBtn:checked:disabled",
            "#ErrorHelpBtn:disabled",
            "#ErrorDismissBtn:disabled",
            "#RemovedPill:disabled",
        ]
    )
    focus_btn_selectors = ",\n".join(
        [
            "QPushButton:focus",
            *[f"{sel}:focus" for sel in BUTTON_ID_SELECTORS],
            "#ErrorHelpBtn:focus",
            "#ErrorDismissBtn:focus",
        ]
    )
    template = Template(load_text_asset("magic_mirror.qss"))
    return template.substitute(
        t,
        disabled_btn_selectors=disabled_btn_selectors,
        focus_btn_selectors=focus_btn_selectors,
    )


MAGIC_MIRROR_STYLE: str = build_magic_mirror_style()


def _build_inferno_lut() -> np.ndarray:
    stops = np.array(
        [
            [0.00, 12, 8, 28],
            [0.25, 92, 18, 110],
            [0.50, 192, 58, 72],
            [0.75, 248, 146, 22],
            [1.00, 252, 250, 168],
        ],
        dtype=np.float32,
    )
    xs = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    lut = np.stack([np.interp(xs, stops[:, 0], stops[:, c]) for c in (1, 2, 3)], axis=-1)
    return lut.astype(np.uint8)


_INFERNO = _build_inferno_lut()


def pil_to_qpixmap(img: Image.Image) -> QPixmap:
    rgb = img if img.mode == "RGB" else img.convert("RGB")
    raw = rgb.tobytes()
    qimg = QImage(raw, rgb.width, rgb.height, rgb.width * 3, QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(qimg)


def blend_attention(img: Image.Image, heat_map: np.ndarray, opacity: float = 0.6) -> Image.Image:
    base = np.asarray(img.convert("RGB"), dtype=np.float32)
    h, w, _ = base.shape
    hm = np.clip(heat_map, 0.0, 1.0)
    hm_img = Image.fromarray((hm * 255).astype(np.uint8)).resize((w, h), Image.Resampling.BILINEAR)
    hm_up = np.asarray(hm_img, dtype=np.float32) / 255.0
    idx = np.clip((hm_up * 255).astype(np.int32), 0, 255)
    color = _INFERNO[idx].astype(np.float32)
    alpha = (hm_up[..., None] * opacity).clip(0.0, 1.0)
    out = base * (1.0 - alpha) + color * alpha
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def is_video_model_meta(meta: dict[str, Any]) -> bool:
    modality = meta.get("modality")
    if modality == "video":
        return True
    if modality == "image":
        return False
    if meta.get("input_kind") == "video":
        return True
    default_frames = meta.get("default_frames")
    try:
        if default_frames is not None and not isinstance(default_frames, bool) and int(default_frames) > 1:
            return True
    except (TypeError, ValueError):
        pass
    blob = " ".join(str(meta.get(k, "")).lower() for k in ("id", "name", "family"))
    return any(tok in blob for tok in ("video", ModelFamily.WAN, "t2v", "i2v", "ti2v"))


class _SharedMorphClock:
    """Single 16 ms QTimer shared across all actively morphing PictureTile widgets."""

    def __init__(self, interval_ms: int = 16) -> None:
        self._interval_ms = interval_ms
        self._timer: QTimer | None = None
        self._active: dict[int, weakref.ref[PictureTile]] = {}

    def _ensure_timer(self) -> QTimer:
        if self._timer is None or not isValid(self._timer):
            self._timer = QTimer(QCoreApplication.instance())
            self._timer.setInterval(self._interval_ms)
            self._timer.timeout.connect(self._on_tick)
        return self._timer

    def register(self, tile: PictureTile) -> None:
        tid = id(tile)
        if tid not in self._active:
            self._active[tid] = weakref.ref(tile, lambda _ref, k=tid: self._remove_key(k))
            if not tile._morph_destroyed_hooked:
                tile._morph_destroyed_hooked = True
                tile.destroyed.connect(lambda _obj=None, k=tid: self._remove_key(k))
        timer = self._ensure_timer()
        if self._active and not timer.isActive():
            timer.start(self._interval_ms)

    def unregister(self, tile: PictureTile) -> None:
        self._remove_key(id(tile))

    def _remove_key(self, tid: int) -> None:
        self._active.pop(tid, None)
        if not self._active and self._timer is not None and isValid(self._timer) and self._timer.isActive():
            self._timer.stop()

    def is_active(self) -> bool:
        return self._timer is not None and isValid(self._timer) and self._timer.isActive()

    def active_count(self) -> int:
        return len(self._active)

    def _on_tick(self) -> None:
        stale: list[int] = []
        tiles: list[PictureTile] = []
        for tid, ref in list(self._active.items()):
            tile = ref()
            if tile is None or not isValid(tile):
                stale.append(tid)
            else:
                tiles.append(tile)
        for tid in stale:
            self._active.pop(tid, None)
        for tile in tiles:
            if isValid(tile):
                tile._on_morph_tick()
        if not self._active and self._timer is not None and isValid(self._timer) and self._timer.isActive():
            self._timer.stop()


_SHARED_MORPH_CLOCK: _SharedMorphClock | None = None


def get_shared_morph_clock() -> _SharedMorphClock:
    """Return the process-wide shared morph clock for PictureTile widgets."""
    global _SHARED_MORPH_CLOCK
    if _SHARED_MORPH_CLOCK is None:
        _SHARED_MORPH_CLOCK = _SharedMorphClock(interval_ms=16)
    return _SHARED_MORPH_CLOCK


@dataclass
class _PendingUiTask:
    task_id: int
    owner_ref: weakref.ref[QObject] | None
    token_key: tuple[int | None, str] | None
    token: int
    on_success: Callable[[Any], None] | None
    on_error: Callable[[Exception], None] | None
    on_finally: Callable[[], None] | None
    runnable: _UiTaskRunnable


class _UiTaskDispatcher(QObject):
    """GUI-thread QObject signal bridge that marshals worker completions back to Qt's event loop."""

    completed = Signal(int, object, object)

    def __init__(self, runner: UiTaskRunner, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._runner = runner
        self.completed.connect(self._on_completed, Qt.ConnectionType.QueuedConnection)

    @Slot(int, object, object)
    def _on_completed(self, task_id: int, result: object, exc: object) -> None:
        self._runner._deliver(task_id, result, exc)


class _UiTaskRunnable(QRunnable):
    """QRunnable wrapper that executes a blocking callable on a worker thread and emits its outcome."""

    def __init__(self, task_id: int, fn: Callable[[], Any], dispatcher: _UiTaskDispatcher) -> None:
        super().__init__()
        self.setAutoDelete(False)
        self._task_id = task_id
        self._fn = fn
        self._dispatcher = dispatcher

    def run(self) -> None:
        result: Any = None
        exc: Exception | None = None
        try:
            result = self._fn()
        except Exception as err:
            exc = err
        try:
            if isValid(self._dispatcher):
                self._dispatcher.completed.emit(self._task_id, result, exc)
        except RuntimeError:
            pass


class UiTaskRunner:
    """Shared QThreadPool-backed async UI task runner with generation tokens and widget lifetime guards."""

    def __init__(self, thread_pool: QThreadPool | None = None) -> None:
        self._pool = thread_pool
        self._dispatcher: _UiTaskDispatcher | None = None
        self._next_task_id: int = 0
        self._inflight: dict[int, _PendingUiTask] = {}
        self._generations: dict[tuple[int | None, str], int] = {}
        self._owner_refs: dict[int, weakref.ref[QObject]] = {}

    def _get_pool(self) -> QThreadPool:
        if self._pool is None:
            pool = QThreadPool.globalInstance()
            if pool.maxThreadCount() < 4:
                pool.setMaxThreadCount(4)
            return pool
        return self._pool

    def _ensure_dispatcher(self) -> _UiTaskDispatcher:
        if self._dispatcher is None or not isValid(self._dispatcher):
            self._dispatcher = _UiTaskDispatcher(self, parent=QCoreApplication.instance())
        return self._dispatcher

    def _cleanup_owner_id(self, owner_id: int) -> None:
        self._owner_refs.pop(owner_id, None)
        stale_keys = [k for k in self._generations if k[0] == owner_id]
        for k in stale_keys:
            self._generations.pop(k, None)

    def invalidate(self, owner: QObject | None, key: str) -> int:
        """Advance the generation token for (owner, key) so in-flight results for older tokens are dropped."""
        owner_id = id(owner) if owner is not None else None
        token_key = (owner_id, key)
        token = self._generations.get(token_key, 0) + 1
        self._generations[token_key] = token
        return token

    def invalidate_owner(self, owner: QObject) -> None:
        """Advance all generation tokens belonging to owner so any in-flight completions are ignored."""
        owner_id = id(owner)
        for token_key in list(self._generations):
            if token_key[0] == owner_id:
                self._generations[token_key] += 1

    def active_count(self) -> int:
        """Return the number of tasks currently in flight or awaiting GUI-thread delivery."""
        return len(self._inflight)

    def submit(
        self,
        fn: Callable[[], Any],
        *,
        owner: QObject | None = None,
        key: str | None = None,
        on_success: Callable[[Any], None] | None = None,
        on_error: Callable[[Exception], None] | None = None,
        on_finally: Callable[[], None] | None = None,
    ) -> int:
        """Run ``fn`` on the Qt thread pool and deliver callbacks onto the GUI thread."""
        dispatcher = self._ensure_dispatcher()

        owner_id: int | None = None
        owner_ref: weakref.ref[QObject] | None = None
        if owner is not None:
            owner_id = id(owner)
            existing_ref = self._owner_refs.get(owner_id)
            if existing_ref is None or existing_ref() is not owner:
                owner_ref = weakref.ref(owner, lambda _ref, oid=owner_id: self._cleanup_owner_id(oid))
                self._owner_refs[owner_id] = owner_ref
            else:
                owner_ref = existing_ref

        token_key: tuple[int | None, str] | None = None
        token = 0
        if key is not None:
            token_key = (owner_id, key)
            token = self._generations.get(token_key, 0) + 1
            self._generations[token_key] = token

        self._next_task_id += 1
        task_id = self._next_task_id
        runnable = _UiTaskRunnable(task_id, fn, dispatcher)
        self._inflight[task_id] = _PendingUiTask(
            task_id=task_id,
            owner_ref=owner_ref,
            token_key=token_key,
            token=token,
            on_success=on_success,
            on_error=on_error,
            on_finally=on_finally,
            runnable=runnable,
        )
        self._get_pool().start(runnable)
        return task_id

    def _deliver(self, task_id: int, result: object, exc: object) -> None:
        task = self._inflight.pop(task_id, None)
        if task is None:
            return

        if task.owner_ref is not None:
            owner = task.owner_ref()
            if owner is None or not isValid(owner):
                return

        if task.token_key is not None and self._generations.get(task.token_key) != task.token:
            return

        try:
            if exc is not None:
                if task.on_error is not None and isinstance(exc, Exception):
                    task.on_error(exc)
            else:
                if task.on_success is not None:
                    task.on_success(result)
        finally:
            if task.on_finally is not None:
                if task.owner_ref is None:
                    task.on_finally()
                else:
                    owner = task.owner_ref()
                    if owner is not None and isValid(owner):
                        task.on_finally()


_SHARED_UI_TASK_RUNNER: UiTaskRunner | None = None


def get_shared_ui_task_runner() -> UiTaskRunner:
    """Return the process-wide shared Qt thread-pool UI task runner."""
    global _SHARED_UI_TASK_RUNNER
    if _SHARED_UI_TASK_RUNNER is None:
        _SHARED_UI_TASK_RUNNER = UiTaskRunner()
    return _SHARED_UI_TASK_RUNNER


def _is_qt_object_valid(obj: object) -> bool:
    try:
        return bool(isValid(obj))
    except TypeError:
        return True


def shutdown_qthread(
    thread: QThread | None,
    timeout_ms: int,
    cancel_fn: Callable[[], None] | None = None,
) -> bool:
    """Gracefully stop a QThread, detaching it on timeout to avoid Qt destruction aborts.

    Returns ``True`` if the thread is already stopped or exited cleanly within ``timeout_ms``,
    and ``False`` if it timed out and was detached with ``setParent(None)`` and ``deleteLater``.
    """
    if cancel_fn is not None:
        try:
            cancel_fn()
        except Exception as exc:
            record_diagnostic("thread_shutdown", type(exc).__name__, str(exc), level="warning")

    if thread is None or not _is_qt_object_valid(thread):
        return True
    if not thread.isRunning():
        return True

    thread.quit()
    if thread.wait(max(0, int(timeout_ms))):
        return True

    record_diagnostic(
        "thread_shutdown",
        "ThreadShutdownTimeout",
        f"Detaching {type(thread).__name__} after {timeout_ms}ms timeout",
        level="warning",
    )
    thread.setParent(None)
    thread.finished.connect(thread.deleteLater)
    return False


def safe_open_image(
    path: str | Path,
    *,
    convert_rgb: bool = True,
) -> tuple[Image.Image | None, RecoveryInfo | None]:
    """Safely open and decode an image file, returning (PIL.Image, None) or (None, RecoveryInfo)."""
    try:
        with Image.open(path) as img:
            img.load()
            result = img.convert("RGB") if convert_rgb else img.copy()
        return result, None
    except Exception as exc:
        record_diagnostic("file_open", type(exc).__name__, str(exc), level="error")
        info = map_exception_to_recovery(exc, operation="open_image", context={"path": str(path)})
        return None, info


def safe_save_image(
    img: Image.Image,
    path: str | Path,
    metadata: dict[str, Any] | None = None,
) -> RecoveryInfo | None:
    """Safely save a PIL image to disk, returning None on success or RecoveryInfo on failure."""
    try:
        save_kwargs: dict[str, Any] = {}
        if metadata and Path(path).suffix.lower() == ".png":
            from .export_service import build_png_info

            pnginfo = build_png_info(metadata)
            if pnginfo is not None:
                save_kwargs["pnginfo"] = pnginfo
        img.save(path, **save_kwargs)
        return None
    except Exception as exc:
        record_diagnostic("file_save", type(exc).__name__, str(exc), level="error")
        return map_exception_to_recovery(exc, operation="save_image", context={"path": str(path)})


@dataclass
class BatchSaveResult:
    """Summary returned by ``submit_save_images_batch`` after saving a snapshot of tiles."""

    saved_count: int
    failed_count: int
    total_count: int
    first_error: RecoveryInfo | None = None


def submit_open_image(
    path: str | Path,
    *,
    owner: QObject | None = None,
    key: str | None = None,
    convert_rgb: bool = True,
    open_fn: Callable[..., tuple[Image.Image | None, RecoveryInfo | None]] | None = None,
    on_success: Callable[[Image.Image], None] | None = None,
    on_error: Callable[[RecoveryInfo], None] | None = None,
    on_finally: Callable[[], None] | None = None,
    runner: UiTaskRunner | None = None,
) -> int:
    """Decode an image file on the shared UI thread pool and deliver callbacks on the GUI thread."""
    target_path = Path(path)
    loader = open_fn or safe_open_image
    task_runner = runner or get_shared_ui_task_runner()

    def _work() -> tuple[Image.Image | None, RecoveryInfo | None]:
        return loader(target_path, convert_rgb=convert_rgb)

    def _on_done(result: tuple[Image.Image | None, RecoveryInfo | None]) -> None:
        img, err = result
        if err is not None or img is None:
            if err is not None and on_error is not None:
                on_error(err)
            return
        if on_success is not None:
            on_success(img)

    def _on_exc(exc: Exception) -> None:
        record_diagnostic("file_open", type(exc).__name__, str(exc), level="error")
        info = map_exception_to_recovery(exc, operation="open_image", context={"path": str(target_path)})
        if on_error is not None:
            on_error(info)

    return task_runner.submit(
        _work,
        owner=owner,
        key=key,
        on_success=_on_done,
        on_error=_on_exc,
        on_finally=on_finally,
    )


def submit_save_image(
    img: Image.Image,
    path: str | Path,
    *,
    metadata: dict[str, Any] | None = None,
    owner: QObject | None = None,
    key: str | None = None,
    save_fn: Callable[..., RecoveryInfo | None] | None = None,
    on_success: Callable[[Path], None] | None = None,
    on_error: Callable[[RecoveryInfo], None] | None = None,
    on_finally: Callable[[], None] | None = None,
    runner: UiTaskRunner | None = None,
) -> int:
    """Encode and write a PIL image on the shared UI thread pool and deliver callbacks on the GUI thread."""
    dest = Path(path)
    meta_snapshot = dict(metadata) if metadata is not None else None
    saver = save_fn or safe_save_image
    task_runner = runner or get_shared_ui_task_runner()

    def _work() -> RecoveryInfo | None:
        return saver(img, dest, metadata=meta_snapshot)

    def _on_done(err: RecoveryInfo | None) -> None:
        if err is not None:
            if on_error is not None:
                on_error(err)
            return
        if on_success is not None:
            on_success(dest)

    def _on_exc(exc: Exception) -> None:
        record_diagnostic("file_save", type(exc).__name__, str(exc), level="error")
        info = map_exception_to_recovery(exc, operation="save_image", context={"path": str(dest)})
        if on_error is not None:
            on_error(info)

    return task_runner.submit(
        _work,
        owner=owner,
        key=key,
        on_success=_on_done,
        on_error=_on_exc,
        on_finally=on_finally,
    )


def submit_save_images_batch(
    items: Sequence[tuple[Image.Image, str | Path, dict[str, Any] | None]],
    *,
    owner: QObject | None = None,
    key: str | None = None,
    save_fn: Callable[..., RecoveryInfo | None] | None = None,
    on_complete: Callable[[BatchSaveResult], None] | None = None,
    on_error: Callable[[Exception], None] | None = None,
    on_finally: Callable[[], None] | None = None,
    runner: UiTaskRunner | None = None,
) -> int:
    """Save a pre-snapshotted sequence of ``(image, path, metadata)`` items on the shared UI thread pool."""
    work_items = [
        (im, Path(dest), dict(meta) if meta is not None else None)
        for im, dest, meta in items
    ]
    saver = save_fn or safe_save_image
    task_runner = runner or get_shared_ui_task_runner()

    def _work() -> BatchSaveResult:
        saved_count = 0
        failed_count = 0
        first_error: RecoveryInfo | None = None
        for im, dest, meta in work_items:
            try:
                err = saver(im, dest, metadata=meta)
            except Exception as exc:
                record_diagnostic("file_save", type(exc).__name__, str(exc), level="error")
                err = map_exception_to_recovery(exc, operation="save_image", context={"path": str(dest)})
            if err is not None:
                failed_count += 1
                if first_error is None:
                    first_error = err
            else:
                saved_count += 1
        return BatchSaveResult(
            saved_count=saved_count,
            failed_count=failed_count,
            total_count=len(work_items),
            first_error=first_error,
        )

    return task_runner.submit(
        _work,
        owner=owner,
        key=key,
        on_success=on_complete,
        on_error=on_error,
        on_finally=on_finally,
    )


def submit_save_text_report(
    path: str | Path,
    text: str,
    *,
    encoding: str = "utf-8",
    owner: QObject | None = None,
    key: str | None = None,
    write_fn: Callable[[Path, str, str], Any] | None = None,
    on_success: Callable[[Path], None] | None = None,
    on_error: Callable[[RecoveryInfo], None] | None = None,
    on_finally: Callable[[], None] | None = None,
    runner: UiTaskRunner | None = None,
) -> int:
    """Write a text or Markdown report to disk on the shared UI thread pool."""
    dest = Path(path)
    task_runner = runner or get_shared_ui_task_runner()

    def _work() -> RecoveryInfo | None:
        try:
            if write_fn is not None:
                write_fn(dest, text, encoding)
            else:
                dest.write_text(text, encoding=encoding)
            return None
        except Exception as exc:
            record_diagnostic("file_save", type(exc).__name__, str(exc), level="error")
            return map_exception_to_recovery(exc, operation="save_report", context={"path": str(dest)})

    def _on_done(err: RecoveryInfo | None) -> None:
        if err is not None:
            if on_error is not None:
                on_error(err)
            return
        if on_success is not None:
            on_success(dest)

    return task_runner.submit(
        _work,
        owner=owner,
        key=key,
        on_success=_on_done,
        on_finally=on_finally,
    )


def submit_classify_local_model(
    path: str | Path,
    *,
    text_encoder_files: Sequence[Path] | None = None,
    vae_files: Sequence[Path] | None = None,
    owner: QObject | None = None,
    key: str | None = None,
    classify_fn: Callable[..., dict[str, Any]] | None = None,
    on_success: Callable[[dict[str, Any]], None] | None = None,
    on_error: Callable[[RecoveryInfo], None] | None = None,
    on_finally: Callable[[], None] | None = None,
    runner: UiTaskRunner | None = None,
) -> int:
    """Classify a local model checkpoint header on the shared UI thread pool."""
    model_path = Path(path)
    te_snapshot = [Path(p) for p in text_encoder_files] if text_encoder_files is not None else None
    vae_snapshot = [Path(p) for p in vae_files] if vae_files is not None else None
    task_runner = runner or get_shared_ui_task_runner()

    def _work() -> dict[str, Any]:
        fn = classify_fn
        if fn is None:
            from native_runtime.backend import classify_local_model as fn
        return fn(model_path, text_encoder_files=te_snapshot, vae_files=vae_snapshot)

    def _on_exc(exc: Exception) -> None:
        record_diagnostic("file_open", type(exc).__name__, str(exc), level="error")
        info = map_exception_to_recovery(exc, operation="open_model", context={"path": str(model_path)})
        if on_error is not None:
            on_error(info)

    return task_runner.submit(
        _work,
        owner=owner,
        key=key,
        on_success=on_success,
        on_error=_on_exc,
        on_finally=on_finally,
    )


class RecoveryBanner(QFrame):
    """Compact single-row non-blocking inline error recovery banner."""

    retry_clicked = Signal()
    copy_clicked = Signal()
    help_clicked = Signal(int)
    dismissed = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("ErrorBanner")
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setMaximumHeight(44)

        self._info: RecoveryInfo | None = None
        self._retry_cb: Callable[[], None] | None = None

        lay = QHBoxLayout(self)
        lay.setContentsMargins(14, 6, 10, 6)
        lay.setSpacing(10)

        self.lbl_icon = QLabel("⚠")
        self.lbl_icon.setObjectName("ErrorBannerIcon")
        self.lbl_icon.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

        self.lbl_title = QLabel("")
        self.lbl_title.setObjectName("ErrorBannerTitle")
        self.lbl_title.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)

        self.lbl_guidance = QLabel("")
        self.lbl_guidance.setObjectName("ErrorBannerBody")
        self.lbl_guidance.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.lbl_guidance.setMinimumWidth(80)

        self.btn_retry = QPushButton("↻ Retry")
        self.btn_retry.setObjectName("ErrorRetryBtn")
        self.btn_retry.setAccessibleName("Retry failed operation")
        self.btn_retry.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_retry.clicked.connect(self._on_retry_clicked)

        self.btn_copy = QPushButton("Copy Details")
        self.btn_copy.setObjectName("ErrorCopyBtn")
        self.btn_copy.setAccessibleName("Copy error details to clipboard")
        self.btn_copy.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_copy.clicked.connect(self._on_copy_clicked)

        self.btn_help = QPushButton("Help")
        self.btn_help.setObjectName("ErrorHelpBtn")
        self.btn_help.setAccessibleName("Open troubleshooting help")
        self.btn_help.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_help.clicked.connect(self._on_help_clicked)

        self.btn_dismiss = QPushButton("✕")
        self.btn_dismiss.setObjectName("ErrorDismissBtn")
        self.btn_dismiss.setAccessibleName("Dismiss error banner")
        self.btn_dismiss.setToolTip("Dismiss error banner")
        self.btn_dismiss.setFixedWidth(28)
        self.btn_dismiss.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_dismiss.clicked.connect(self.dismiss)

        lay.addWidget(self.lbl_icon)
        lay.addWidget(self.lbl_title)
        lay.addWidget(self.lbl_guidance, 1)
        lay.addWidget(self.btn_retry)
        lay.addWidget(self.btn_copy)
        lay.addWidget(self.btn_help)
        lay.addWidget(self.btn_dismiss)

        self._copy_reset_timer = QTimer(self)
        self._copy_reset_timer.setSingleShot(True)
        self._copy_reset_timer.timeout.connect(lambda: self.btn_copy.setText("Copy Details"))

        self._full_guidance = ""
        self.hide()

    @property
    def current_info(self) -> RecoveryInfo | None:
        return self._info

    def show_recovery(
        self,
        info: RecoveryInfo,
        *,
        retry_cb: Callable[[], None] | None = None,
    ) -> None:
        """Display or replace the active recovery banner."""
        self._info = info
        self._retry_cb = retry_cb
        self._full_guidance = info.guidance
        self.lbl_title.setText(info.title)
        self.lbl_title.setToolTip(info.title)
        self.lbl_guidance.setToolTip(info.guidance)
        self._update_elided_guidance()

        if retry_cb is not None:
            label = info.retry_label or "Retry"
            self.btn_retry.setText(f"↻ {label}" if label == "Retry" else label)
            self.btn_retry.setVisible(True)
        else:
            self.btn_retry.setVisible(False)

        self.btn_copy.setText("Copy Details")
        self.show()

    def dismiss(self) -> None:
        """Hide the banner and emit dismissed if it was visible."""
        was_visible = self.isVisible()
        self._info = None
        self._retry_cb = None
        self._full_guidance = ""
        self.hide()
        if was_visible:
            self.dismissed.emit()

    def mark_copied(self) -> None:
        self.btn_copy.setText("Copied")
        self._copy_reset_timer.start(1500)

    def _update_elided_guidance(self) -> None:
        if not self._full_guidance:
            self.lbl_guidance.setText("")
            return
        avail = max(120, self.lbl_guidance.width())
        elided = self.lbl_guidance.fontMetrics().elidedText(
            self._full_guidance, Qt.TextElideMode.ElideRight, avail
        )
        self.lbl_guidance.setText(elided)

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        self._update_elided_guidance()

    def _on_retry_clicked(self) -> None:
        cb = self._retry_cb
        self.dismiss()
        self.retry_clicked.emit()
        if cb is not None:
            cb()

    def _on_copy_clicked(self) -> None:
        self.copy_clicked.emit()

    def _on_help_clicked(self) -> None:
        tab_idx = self._info.help_tab if self._info is not None else 0
        self.help_clicked.emit(tab_idx)


class PictureTile(QFrame):
    """Clean aspect-preserving live streaming picture / video tile with smooth morphing."""

    clicked = Signal(int)
    double_clicked = Signal(int)
    context_action = Signal(int, str)  # (tile_idx, action_name)

    def __init__(self, index: int, placeholder: str = "Your picture or video will stream here", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.index = index
        self.setObjectName("TileFrame")
        self.setProperty("selected", False)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(140, 140)
        self._pix: QPixmap | None = None
        self._prev_pix: QPixmap | None = None
        self._scale_cache: OrderedDict[tuple[int, int, int, Qt.TransformationMode], QPixmap] = OrderedDict()
        self._max_scale_cache: int = 4
        self._morph_t: float = 1.0
        self._morph_suppressed: bool = False
        self._morph_destroyed_hooked: bool = False
        self._caption: str = ""
        self._placeholder: str = placeholder
        self._fast_scale: bool = False
        self._progress: float = 0.0
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def set_scale_cache_capacity(self, capacity: int) -> None:
        self._max_scale_cache = max(1, int(capacity))
        while len(self._scale_cache) > self._max_scale_cache:
            self._scale_cache.popitem(last=False)

    def clear_scale_cache(self) -> None:
        self._scale_cache.clear()

    def _invalidate_scale_cache(self) -> None:
        self.clear_scale_cache()

    def _get_scaled_pixmap(
        self,
        pix: QPixmap,
        size: QSize,
        mode: Qt.TransformationMode,
        *,
        is_prev: bool = False,
    ) -> QPixmap:
        del is_prev
        key = (pix.cacheKey(), size.width(), size.height(), mode)
        cached = self._scale_cache.get(key)
        if cached is not None:
            self._scale_cache.move_to_end(key)
            return cached
        scaled = pix.scaled(size, Qt.AspectRatioMode.KeepAspectRatio, mode)
        self._scale_cache[key] = scaled
        self._scale_cache.move_to_end(key)
        while len(self._scale_cache) > self._max_scale_cache:
            self._scale_cache.popitem(last=False)
        return scaled

    def _is_morph_suppressed(self) -> bool:
        if self._morph_suppressed:
            return True
        p = self.parentWidget()
        while p is not None:
            if isinstance(p, BaseWorkspaceTab):
                return not p._tab_active
            p = p.parentWidget()
        return False

    def pause_morph(self) -> None:
        """Pause active morphing (e.g. when the enclosing tab is hidden)."""
        self._morph_suppressed = True
        get_shared_morph_clock().unregister(self)

    def resume_morph(self) -> None:
        """Resume any paused morphing when the enclosing tab becomes active again."""
        self._morph_suppressed = False
        if self._prev_pix is not None and self._morph_t < 1.0:
            get_shared_morph_clock().register(self)

    def set_progress(self, frac: float) -> None:
        clamped = max(0.0, min(1.0, float(frac)))
        if clamped == self._progress:
            return
        self._progress = clamped
        self.update()

    def _on_morph_tick(self) -> None:
        self._morph_t = min(1.0, self._morph_t + 0.25)
        if self._morph_t >= 1.0:
            get_shared_morph_clock().unregister(self)
            self._prev_pix = None
        self.update()

    def set_selected(self, sel: bool) -> None:
        self.setProperty("selected", sel)
        self.style().unpolish(self)
        self.style().polish(self)

    def set_pixmap(
        self,
        pix: QPixmap | None,
        caption: str = "",
        fast_scale: bool = False,
        morph: bool = False,
    ) -> None:
        self._caption = caption
        self._fast_scale = fast_scale
        clock = get_shared_morph_clock()
        if pix is None:
            clock.unregister(self)
            self._prev_pix = None
            self._pix = None
            self._invalidate_scale_cache()
            self._morph_t = 1.0
            self.update()
            return

        if morph and self._pix is not None and not pix.isNull():
            self._prev_pix = self._pix
            self._pix = pix
            self._morph_t = 0.20
            if not self._is_morph_suppressed():
                clock.register(self)
            else:
                clock.unregister(self)
            self.update()
        else:
            clock.unregister(self)
            self._prev_pix = None
            self._pix = pix
            self._morph_t = 1.0
            self.update()

    def set_content(
        self,
        img: Image.Image | QPixmap | None,
        caption: str = "",
        fast_scale: bool = False,
        morph: bool = False,
    ) -> None:
        if img is None or isinstance(img, QPixmap):
            self.set_pixmap(img, caption=caption, fast_scale=fast_scale, morph=morph)
            return
        self.set_pixmap(pil_to_qpixmap(img), caption=caption, fast_scale=fast_scale, morph=morph)

    def set_placeholder(self, text: str) -> None:
        self._placeholder = text
        self.update()

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        self._invalidate_scale_cache()

    def paintEvent(self, event: Any) -> None:
        super().paintEvent(event)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, not self._fast_scale)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = self.rect().adjusted(2, 2, -2, -2)

        if self._pix is None:
            p.setPen(QColor("#5b6888"))
            p.drawText(rect, Qt.AlignmentFlag.AlignCenter, self._placeholder)
        else:
            mode = (
                Qt.TransformationMode.FastTransformation
                if self._fast_scale
                else Qt.TransformationMode.SmoothTransformation
            )
            if self._prev_pix is not None and self._morph_t < 1.0:
                prev_s = self._get_scaled_pixmap(self._prev_pix, rect.size(), mode, is_prev=True)
                px = rect.left() + (rect.width() - prev_s.width()) // 2
                py = rect.top() + (rect.height() - prev_s.height()) // 2
                p.setOpacity(1.0)
                p.drawPixmap(px, py, prev_s)
                p.setOpacity(self._morph_t)
            scaled = self._get_scaled_pixmap(self._pix, rect.size(), mode, is_prev=False)
            x = rect.left() + (rect.width() - scaled.width()) // 2
            y = rect.top() + (rect.height() - scaled.height()) // 2
            p.drawPixmap(x, y, scaled)
            p.setOpacity(1.0)

        if self._caption:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(8, 10, 18, 195))
            fm = p.fontMetrics()
            tw = fm.horizontalAdvance(self._caption)
            badge = QRectF(rect.left() + 8, rect.bottom() - fm.height() - 12, tw + 16, fm.height() + 6)
            p.drawRoundedRect(badge, 6, 6)
            p.setPen(QColor("#dbe4fa"))
            p.drawText(badge, Qt.AlignmentFlag.AlignCenter, self._caption)

        if 0.0 < self._progress < 1.0:
            bar_h = 3.0
            bar_y = rect.bottom() - bar_h
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(255, 255, 255, 28))
            p.drawRect(QRectF(rect.left(), bar_y, rect.width(), bar_h))
            p.setBrush(QColor("#46e0cd"))
            p.drawRect(QRectF(rect.left(), bar_y, rect.width() * self._progress, bar_h))
        p.end()

    def mousePressEvent(self, event: Any) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(self.index)

    def mouseDoubleClickEvent(self, _event: Any) -> None:
        self.double_clicked.emit(self.index)

    def contextMenuEvent(self, event: Any) -> None:
        if self._pix is None:
            return
        self.clicked.emit(self.index)
        menu = QMenu(self)
        act_save = menu.addAction("Save PNG…   (Ctrl+S)")
        act_copy = menu.addAction("Copy Image")
        act_input = menu.addAction("Use as Input Image")
        act_to_vid = menu.addAction("Send to Video Start Frame (I2V)")
        menu.addSeparator()
        act_cmp = menu.addAction("Compare vs Original   (Ctrl+D)")
        chosen = menu.exec(event.globalPos())
        if chosen == act_save:
            self.context_action.emit(self.index, TILE_ACTION_SAVE)
        elif chosen == act_copy:
            self.context_action.emit(self.index, TILE_ACTION_COPY)
        elif chosen == act_input:
            self.context_action.emit(self.index, TILE_ACTION_INPUT)
        elif chosen == act_to_vid:
            self.context_action.emit(self.index, TILE_ACTION_SEND_VIDEO)
        elif chosen == act_cmp:
            self.context_action.emit(self.index, TILE_ACTION_COMPARE)


class BaseWorkspaceTab(QWidget):
    """Base interface for all Magic Mirror top-level workspace tabs (including future extensions)."""

    tab_id: str = "base"
    tab_title: str = "Workspace"
    recovery_requested = Signal(object, object)  # (RecoveryInfo, retry_cb_or_None)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._tab_active: bool = True

    def on_activated(self) -> None:
        """Called when the user switches to this tab."""
        self._tab_active = True
        for tile in self.findChildren(PictureTile):
            tile.resume_morph()

    def on_deactivated(self) -> None:
        """Called when the user switches away from this tab."""
        self._tab_active = False
        for tile in self.findChildren(PictureTile):
            tile.pause_morph()

    def on_model_loaded(self, status: dict[str, Any]) -> None:
        """Called when any model finishes loading into the shared engine."""

    def on_device_changed(self, status: dict[str, Any]) -> None:
        """Called when the shared execution device changes (e.g. GPU <-> CPU mode)."""

    def on_busy_changed(self, busy: bool) -> None:
        """Called when the shared GPU worker transitions busy <-> idle."""

    def stop_timers(self) -> None:
        """Stop any active Qt timers owned by this tab."""
        for tile in self.findChildren(PictureTile):
            tile.pause_morph()

    def on_shutdown(self) -> None:
        """Stop tab timers and invalidate pending UiTaskRunner callbacks on window shutdown."""
        self.stop_timers()
        get_shared_ui_task_runner().invalidate_owner(self)

    def closeEvent(self, event: Any) -> None:
        self.on_shutdown()
        super().closeEvent(event)

    def trigger_primary_action(self) -> bool:
        """Run this tab's primary Ctrl+Return action (e.g. generate or search). Returns True if handled."""
        return False

    def trigger_next_seed(self) -> bool:
        """Run this tab's Ctrl+R next-seed action. Returns True if handled."""
        return False

    def trigger_save(self) -> bool:
        """Run this tab's Ctrl+S save/export action. Returns True if handled."""
        return False

    def focus_search(self) -> bool:
        """Focus this tab's search input for Ctrl+F. Returns True if handled."""
        return False

    def prompt_redaction_texts(self) -> list[str]:
        """Return active prompt strings (>= 3 chars) to redact from copied diagnostic reports."""
        return []
