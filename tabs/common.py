"""Shared compatibility facade, image/metadata helpers, and BaseWorkspaceTab for Magic Mirror tabs."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from PySide6.QtCore import QObject, QThread, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QMenu, QWidget  # noqa: F401 - QMenu kept for PictureTile & test monkeypatch seam
from shiboken6 import isValid

from domain_types import ModelFamily
from error_recovery import RecoveryInfo, map_exception_to_recovery
from logging_utils import record_diagnostic

from .task_runner import (  # noqa: F401
    _SHARED_UI_TASK_RUNNER,
    UiTaskRunner,
    _PendingUiTask,
    _UiTaskDispatcher,
    _UiTaskRunnable,
    get_shared_ui_task_runner,
)
from .theme import (  # noqa: F401
    BUTTON_ID_SELECTORS,
    MAGIC_MIRROR_STYLE,
    THEME_ALPHA_TOKENS,
    THEME_TOKENS,
    build_magic_mirror_style,
)
from .tile_widgets import (  # noqa: F401
    _SHARED_MORPH_CLOCK,
    TILE_ACTION_COMPARE,
    TILE_ACTION_COPY,
    TILE_ACTION_INPUT,
    TILE_ACTION_SAVE,
    TILE_ACTION_SEND_VIDEO,
    TILE_ACTIONS,
    PictureTile,
    RecoveryBanner,
    _SharedMorphClock,
    get_shared_morph_clock,
)


class WorkspaceTabId(StrEnum):
    """
    UI tab identifiers for ``MagicMirrorWindow`` workspace registration and routing.

    Intentionally separate from ``domain_types.PreflightAction``: although
    ``"image_gen"`` and ``"video_gen"`` share wire strings with preflight actions,
    tab IDs identify UI panels rather than resource-guard admission checks.
    """

    IMAGE_GEN = "image_gen"
    VIDEO_GEN = "video_gen"
    VIDEO_REDRAW = "video_redraw"
    COMIC_SHEET = "comic_sheet"
    MODEL_VIEWER = "model_viewer"
    SCULPT = "sculpt"
    PROMPT_GEN = "prompt_gen"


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

    def on_model_unloaded(self, status: dict[str, Any] | None = None) -> None:
        """Called when the active model is unloaded or cleared after a failed load."""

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
