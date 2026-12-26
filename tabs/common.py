"""Shared compatibility facade, image/metadata helpers, and BaseWorkspaceTab for Magic Mirror tabs."""
from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from PySide6.QtCore import Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QMenu, QWidget  # noqa: F401 - QMenu kept for PictureTile & test monkeypatch seam

from domain_types import ModelFamily
from error_recovery import RecoveryInfo, map_exception_to_recovery
from logging_utils import record_diagnostic

from .task_runner import (  # noqa: F401
    _SHARED_UI_TASK_RUNNER,
    BatchSaveResult,
    UiTaskRunner,
    _is_qt_object_valid,
    _PendingUiTask,
    _UiTaskDispatcher,
    _UiTaskRunnable,
    get_shared_ui_task_runner,
    shutdown_qthread,
    submit_classify_local_model,
    submit_open_image,
    submit_save_image,
    submit_save_images_batch,
    submit_save_text_report,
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
    COMIC_SHEET = "comic_sheet"
    MODEL_VIEWER = "model_viewer"
    SCULPT = "sculpt"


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
