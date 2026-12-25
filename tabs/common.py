"""Shared dark-studio theme, PictureTile widget, and base class for Magic Mirror workspace tabs."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any
import weakref

import numpy as np
from PIL import Image
from PySide6.QtCore import QCoreApplication, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QKeyEvent, QPainter, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)
from shiboken6 import isValid

from error_recovery import RecoveryInfo, map_exception_to_recovery
from logging_utils import record_diagnostic


TILE_ACTION_SAVE = "save"
TILE_ACTION_COPY = "copy"
TILE_ACTION_INPUT = "input"
TILE_ACTION_SEND_VIDEO = "send_video"
TILE_ACTION_COMPARE = "compare"
TILE_ACTION_INSPECT = "inspect"
TILE_ACTION_SAVE_MP4 = "save_mp4"
TILE_ACTIONS: tuple[str, ...] = (
    TILE_ACTION_SAVE,
    TILE_ACTION_COPY,
    TILE_ACTION_INPUT,
    TILE_ACTION_SEND_VIDEO,
    TILE_ACTION_COMPARE,
)

TileMenuAction = tuple[str, str] | None
DEFAULT_TILE_MENU_ACTIONS: tuple[TileMenuAction, ...] = (
    ("Save PNG…   (Ctrl+S)", TILE_ACTION_SAVE),
    ("Copy Image", TILE_ACTION_COPY),
    ("Use as Input Image", TILE_ACTION_INPUT),
    ("Send to Video Start Frame (I2V)", TILE_ACTION_SEND_VIDEO),
    None,
    ("Compare vs Original   (Ctrl+D)", TILE_ACTION_COMPARE),
)


MAGIC_MIRROR_STYLE = """
QWidget {
    background-color: #090b12;
    color: #e9eef8;
    font-family: "Inter", "Segoe UI", "Cantarell", sans-serif;
    font-size: 13px;
}
QMainWindow {
    background-color: #07090f;
}
#BrandLabel {
    font-size: 14px;
    font-weight: 800;
    letter-spacing: 1.8px;
    color: #f3f6ff;
}
#TopBar, #PromptBar, #BottomBar, #SettingsDrawer, #SidePanel, #SectionCard, #InsightsDrawer {
    background-color: #101420;
    border: 1px solid #1e2538;
    border-radius: 12px;
}
#MetaCard {
    background-color: #0b0e18;
    border: 1px solid #222b44;
    border-radius: 8px;
}
QGroupBox {
    background-color: #0d111c;
    border: 1px solid #1e2538;
    border-radius: 10px;
    margin-top: 10px;
    padding: 12px 10px 10px 10px;
    font-weight: 600;
    color: #d6e0f8;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 6px;
}
#GuardPillBtn {
    background-color: #141c2e;
    border: 1px solid #2f8580;
    border-radius: 12px;
    padding: 4px 12px;
    font-size: 11px;
    font-weight: 600;
    color: #9debe0;
}
#GuardPillBtn:hover {
    background-color: #1a263e;
    border-color: #46e0cd;
    color: #e9fffb;
}
#BoosterChip {
    background-color: #141a2b;
    border: 1px solid #25304d;
    border-radius: 12px;
    padding: 4px 10px;
    font-size: 11px;
    color: #c5d0ec;
    text-align: left;
}
#BoosterChip:hover:enabled {
    border-color: #46e0cd;
    color: #ffffff;
    background-color: #1b243b;
}
#Canvas3DFrame {
    background-color: #070912;
    border: 1px solid #222b44;
    border-radius: 14px;
}
#InspectorCard {
    background-color: rgba(14, 18, 30, 235);
    border-top: 1px solid #222b44;
    border-bottom-left-radius: 13px;
    border-bottom-right-radius: 13px;
}
#CardTitle {
    font-size: 13px;
    font-weight: 600;
    color: #f0f4ff;
    background: transparent;
}
#CardSub {
    font-size: 11px;
    color: #93a0bd;
    background: transparent;
}
#SectionTitle {
    font-size: 12px;
    font-weight: 700;
    color: #d6e0f8;
    background: transparent;
}
#TileFrame {
    background-color: #0c101b;
    border: 1px solid #1f273d;
    border-radius: 12px;
}
#TileFrame[selected="true"] {
    border: 2px solid #7c6cff;
}
#StatusPill {
    background-color: #121828;
    border: 1px solid #242f4a;
    border-radius: 11px;
    padding: 4px 11px;
    font-size: 11px;
    color: #9debe0;
}
#StatusPill[error="true"] {
    background-color: #36131c;
    border: 1px solid #ce023c;
    color: #ffdad6;
    font-weight: 600;
}
#ErrorBanner {
    background-color: #271018;
    border: 1px solid #b81d48;
    border-radius: 10px;
}
#ErrorBannerIcon {
    color: #ffb3b6;
    font-size: 15px;
    font-weight: 700;
    background: transparent;
}
#ErrorBannerTitle {
    color: #ffdad6;
    font-size: 13px;
    font-weight: 700;
    background: transparent;
}
#ErrorBannerBody {
    color: #ccc3d8;
    font-size: 12px;
    background: transparent;
}
#ErrorRetryBtn {
    background-color: #7c3aed;
    border: 1px solid #9162ff;
    border-radius: 8px;
    padding: 4px 12px;
    color: #ede0ff;
    font-size: 12px;
    font-weight: 600;
}
#ErrorRetryBtn:hover:enabled {
    background-color: #6d28d9;
    border-color: #a78bfa;
}
#ErrorCopyBtn {
    background-color: #171b26;
    border: 1px solid #4a4455;
    border-radius: 8px;
    padding: 4px 10px;
    color: #ccc3d8;
    font-size: 12px;
    font-weight: 500;
}
#ErrorCopyBtn:hover:enabled {
    background-color: #232838;
    color: #dfe2f2;
    border-color: #6f6680;
}
#ErrorHelpBtn, #ErrorDismissBtn {
    background-color: transparent;
    border: 1px solid transparent;
    border-radius: 8px;
    padding: 4px 8px;
    color: #ccc3d8;
    font-size: 12px;
    font-weight: 500;
}
#ErrorHelpBtn:hover:enabled, #ErrorDismissBtn:hover:enabled {
    background-color: #1b1f2b;
    color: #dfe2f2;
}
#MutedText {
    color: #8492b0;
    font-size: 11px;
    background: transparent;
}
QTabWidget#MainTabs::pane {
    border: none;
    background: transparent;
    margin-top: 4px;
}
QTabWidget#MainTabs > QTabBar::tab {
    background-color: #0f1320;
    color: #8f9dbd;
    border: 1px solid #1d253a;
    border-bottom: none;
    border-top-left-radius: 10px;
    border-top-right-radius: 10px;
    padding: 8px 18px;
    margin-right: 4px;
    font-size: 13px;
    font-weight: 600;
}
QTabWidget#MainTabs > QTabBar::tab:selected {
    background-color: #171e32;
    color: #ffffff;
    border-color: #36446e;
    border-top: 2px solid #46e0cd;
}
QTabWidget#MainTabs > QTabBar::tab:hover:!selected {
    background-color: #141a2b;
    color: #d6e0f8;
}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QPlainTextEdit {
    background-color: #0b0e18;
    border: 1px solid #232b42;
    border-radius: 9px;
    padding: 6px 10px;
    color: #eef2fc;
    selection-background-color: #7c6cff;
}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {
    border-color: #7c6cff;
}
#Search3D {
    background-color: #0d111e;
    border: 1px solid #25304d;
    border-radius: 14px;
    padding: 5px 12px;
    font-size: 12px;
}
QComboBox::drop-down {
    border: none;
    width: 20px;
}
QComboBox QAbstractItemView {
    background-color: #121728;
    color: #eef2fc;
    border: 1px solid #2b3556;
    selection-background-color: #5b4fe0;
}
QPushButton {
    background-color: #171d2f;
    border: 1px solid #27314c;
    border-radius: 9px;
    padding: 6px 13px;
    color: #e4eaf8;
    font-weight: 500;
}
QPushButton:hover:enabled {
    border-color: #6f62ff;
    background-color: #1e263e;
}
QPushButton:disabled {
    opacity: 0.45;
    color: #69748f;
}
#PrimaryBtn {
    background-color: #7262ff;
    border: 1px solid #8a7dff;
    color: #ffffff;
    font-weight: 700;
    padding: 7px 18px;
}
#PrimaryBtn:hover:enabled {
    background-color: #8476ff;
}
#TealBtn {
    background-color: #133237;
    border: 1px solid #2f8580;
    color: #68f0df;
    font-weight: 600;
    padding: 6px 13px;
}
#TealBtn:hover:enabled {
    background-color: #1a434a;
    border-color: #46e0cd;
}
#StopBtn {
    background-color: #d94a5a;
    border: 1px solid #ef6575;
    color: #ffffff;
    font-weight: 700;
    padding: 7px 18px;
}
#EraseBtn {
    background-color: #b83a50;
    border: 1px solid #e0526b;
    color: #fff2f4;
    font-weight: 600;
    padding: 6px 14px;
}
#EraseBtn:hover:enabled {
    background-color: #cf455e;
}
#GhostBtn {
    background-color: #121727;
    border: 1px solid #242e48;
    color: #cdd6ec;
    padding: 5px 11px;
    font-size: 12px;
}
#SegBtn {
    background-color: #111625;
    border: 1px solid #222c46;
    color: #9ba8c6;
    padding: 5px 12px;
    font-size: 12px;
    font-weight: 600;
}
#SegBtn:checked {
    background-color: #252f52;
    border-color: #7c6cff;
    color: #ffffff;
}
#ChipBtn {
    background-color: #141a2b;
    border: 1px solid #25304d;
    border-radius: 12px;
    padding: 3px 10px;
    font-size: 11px;
    color: #c5d0ec;
}
#ChipBtn:checked {
    background-color: #5b4fe0;
    border-color: #8c82ff;
    color: #ffffff;
}
#RemovedPill {
    background-color: #2a1721;
    border: 1px solid #6e2b40;
    border-radius: 12px;
    padding: 3px 10px;
    font-size: 11px;
    color: #ffb8c6;
}
#RemovedPill:hover {
    background-color: #3d1d2b;
    border-color: #e0526b;
}
#ToastPill {
    background-color: rgba(20, 26, 44, 240);
    border: 1px solid #46e0cd;
    border-radius: 14px;
    padding: 6px 16px;
    font-size: 12px;
    font-weight: 600;
    color: #e9fffb;
}
#PresetPill {
    background-color: #141a2b;
    border: 1px solid #26314f;
    border-radius: 9px;
    padding: 4px 10px;
    font-size: 11px;
    font-weight: 600;
    color: #c5d1ef;
}
#PresetPill:hover:enabled {
    border-color: #46e0cd;
    color: #ffffff;
    background-color: #1d263e;
}
QListWidget {
    background-color: #0b0e18;
    border: 1px solid #20283e;
    border-radius: 9px;
    padding: 4px;
    outline: none;
}
QListWidget::item {
    border-radius: 6px;
    padding: 5px 8px;
}
QListWidget::item:selected {
    background-color: #242e4f;
    color: #ffffff;
}
QListWidget::item:hover:!selected {
    background-color: #161c2e;
}
QProgressBar {
    background-color: #0b0e18;
    border: 1px solid #222a40;
    border-radius: 5px;
    height: 8px;
    text-align: center;
}
QProgressBar::chunk {
    background-color: #46e0cd;
    border-radius: 4px;
}
QSlider::groove:horizontal {
    height: 4px;
    background: #1e263c;
    border-radius: 2px;
}
QSlider::handle:horizontal {
    width: 14px;
    height: 14px;
    margin: -5px 0;
    border-radius: 7px;
    background: #46e0cd;
}
QSlider::sub-page:horizontal {
    background: #7262ff;
    border-radius: 2px;
}
QScrollArea {
    border: none;
    background: transparent;
}
QMenu {
    background-color: #101420;
    color: #e9eef8;
    border: 1px solid #2b3654;
    border-radius: 8px;
    padding: 4px;
}
QMenu::item {
    padding: 6px 16px;
    border-radius: 5px;
}
QMenu::item:selected {
    background-color: #1d2742;
    color: #46e0cd;
}
QMenu::separator {
    height: 1px;
    background: #222b44;
    margin: 4px 8px;
}
QSplitter::handle {
    background-color: #192033;
    border-radius: 3px;
}
QSplitter::handle:hover {
    background-color: #6f62ff;
}
QToolTip {
    background-color: #151b2c;
    color: #e9eef8;
    border: 1px solid #334066;
    border-radius: 6px;
    padding: 5px 8px;
}
"""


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
    if meta.get("modality") == "video" or meta.get("input_kind") == "video" or meta.get("default_frames"):
        return True
    if meta.get("modality") == "image":
        return False
    blob = " ".join(str(meta.get(k, "")).lower() for k in ("id", "name", "family"))
    return any(tok in blob for tok in ("cosmos", "video", "wan", "t2v", "i2v", "ti2v"))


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


def safe_save_image(img: Image.Image, path: str | Path) -> RecoveryInfo | None:
    """Safely save a PIL image to disk, returning None on success or RecoveryInfo on failure."""
    try:
        img.save(path)
        return None
    except Exception as exc:
        record_diagnostic("file_save", type(exc).__name__, str(exc), level="error")
        return map_exception_to_recovery(exc, operation="save_image", context={"path": str(path)})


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
        self.btn_retry.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_retry.clicked.connect(self._on_retry_clicked)

        self.btn_copy = QPushButton("Copy Details")
        self.btn_copy.setObjectName("ErrorCopyBtn")
        self.btn_copy.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_copy.clicked.connect(self._on_copy_clicked)

        self.btn_help = QPushButton("Help")
        self.btn_help.setObjectName("ErrorHelpBtn")
        self.btn_help.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_help.clicked.connect(self._on_help_clicked)

        self.btn_dismiss = QPushButton("✕")
        self.btn_dismiss.setObjectName("ErrorDismissBtn")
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

    def __init__(
        self,
        index: int,
        placeholder: str = "Your picture or video will stream here",
        parent: QWidget | None = None,
        menu_actions: Sequence[TileMenuAction] | None = None,
    ) -> None:
        super().__init__(parent)
        self.index = index
        self.setObjectName("TileFrame")
        self.setProperty("selected", False)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(140, 140)
        self._pix: QPixmap | None = None
        self._prev_pix: QPixmap | None = None
        self._scaled_pix: QPixmap | None = None
        self._scaled_pix_key: tuple[int, int, int, Qt.TransformationMode] | None = None
        self._scaled_prev_pix: QPixmap | None = None
        self._scaled_prev_pix_key: tuple[int, int, int, Qt.TransformationMode] | None = None
        self._morph_t: float = 1.0
        self._morph_suppressed: bool = False
        self._morph_destroyed_hooked: bool = False
        self._caption: str = ""
        self._placeholder: str = placeholder
        self._fast_scale: bool = False
        self._progress: float = 0.0
        self._menu_actions: tuple[TileMenuAction, ...] = (
            tuple(DEFAULT_TILE_MENU_ACTIONS) if menu_actions is None else tuple(menu_actions)
        )
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def set_menu_actions(self, menu_actions: Sequence[TileMenuAction]) -> None:
        """Configure the right-click context menu entries for this tile."""
        self._menu_actions = tuple(menu_actions)

    def _invalidate_scale_cache(self) -> None:
        self._scaled_pix = None
        self._scaled_pix_key = None
        self._scaled_prev_pix = None
        self._scaled_prev_pix_key = None

    def _get_scaled_pixmap(
        self,
        pix: QPixmap,
        size: QSize,
        mode: Qt.TransformationMode,
        *,
        is_prev: bool = False,
    ) -> QPixmap:
        key = (pix.cacheKey(), size.width(), size.height(), mode)
        if is_prev:
            if self._scaled_prev_pix is not None and self._scaled_prev_pix_key == key:
                return self._scaled_prev_pix
            scaled = pix.scaled(size, Qt.AspectRatioMode.KeepAspectRatio, mode)
            self._scaled_prev_pix = scaled
            self._scaled_prev_pix_key = key
            return scaled
        if self._scaled_pix is not None and self._scaled_pix_key == key:
            return self._scaled_pix
        scaled = pix.scaled(size, Qt.AspectRatioMode.KeepAspectRatio, mode)
        self._scaled_pix = scaled
        self._scaled_pix_key = key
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
        self._progress = max(0.0, min(1.0, float(frac)))
        self.update()

    def _on_morph_tick(self) -> None:
        self._morph_t = min(1.0, self._morph_t + 0.25)
        if self._morph_t >= 1.0:
            get_shared_morph_clock().unregister(self)
            self._prev_pix = None
            self._scaled_prev_pix = None
            self._scaled_prev_pix_key = None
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
            self._scaled_prev_pix = self._scaled_pix
            self._scaled_prev_pix_key = self._scaled_pix_key
            self._pix = pix
            self._scaled_pix = None
            self._scaled_pix_key = None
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
            self._invalidate_scale_cache()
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
        if self._pix is None or not self._menu_actions:
            return
        self.clicked.emit(self.index)
        menu = QMenu(self)
        action_map: dict[Any, str] = {}
        for entry in self._menu_actions:
            if entry is None:
                menu.addSeparator()
            else:
                label, action_id = entry
                act = menu.addAction(label)
                action_map[act] = action_id
        chosen = menu.exec(event.globalPos())
        if chosen in action_map:
            self.context_action.emit(self.index, action_map[chosen])


class ImageLightboxDialog(QDialog):
    """Full-size dark-studio lightbox viewer with Fit/100% zoom, arrow navigation, and export actions."""

    def __init__(
        self,
        items: Sequence[tuple[Image.Image, str]],
        start_index: int = 0,
        *,
        on_save: Callable[[int, Image.Image], None] | None = None,
        on_copy: Callable[[int, Image.Image], None] | None = None,
        on_send_video: Callable[[int, Image.Image, str], None] | None = None,
        send_video_label: str = "Send to Video (I2V)",
        show_send_video: bool = True,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._items: list[tuple[Image.Image, str]] = [(im, cap) for im, cap in items if im is not None]
        self._index: int = max(0, min(start_index, len(self._items) - 1)) if self._items else 0
        self._zoom_mode: str = "fit"
        self._on_save = on_save
        self._on_copy = on_copy
        self._on_send_video = on_send_video
        self._current_pixmap: QPixmap | None = None

        self.setWindowTitle("Image Inspector")
        self.setModal(True)
        self.setMinimumSize(640, 480)
        self.resize(960, 720)
        self.setStyleSheet(MAGIC_MIRROR_STYLE)

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(10)

        # Header bar
        header = QFrame()
        header.setObjectName("TopBar")
        hl = QHBoxLayout(header)
        hl.setContentsMargins(12, 8, 12, 8)
        hl.setSpacing(8)

        self.lbl_title = QLabel("")
        self.lbl_title.setObjectName("CardTitle")
        self.lbl_meta = QLabel("")
        self.lbl_meta.setObjectName("CardSub")

        self.btn_prev = QPushButton("◀")
        self.btn_prev.setObjectName("GhostBtn")
        self.btn_prev.setFixedWidth(34)
        self.btn_prev.setToolTip("Previous image (Left Arrow)")
        self.btn_prev.clicked.connect(self.show_prev)

        self.lbl_counter = QLabel("")
        self.lbl_counter.setObjectName("MutedText")

        self.btn_next = QPushButton("▶")
        self.btn_next.setObjectName("GhostBtn")
        self.btn_next.setFixedWidth(34)
        self.btn_next.setToolTip("Next image (Right Arrow)")
        self.btn_next.clicked.connect(self.show_next)

        self.btn_zoom_fit = QPushButton("Fit")
        self.btn_zoom_fit.setObjectName("SegBtn")
        self.btn_zoom_fit.setCheckable(True)
        self.btn_zoom_fit.setChecked(True)

        self.btn_zoom_100 = QPushButton("100%")
        self.btn_zoom_100.setObjectName("SegBtn")
        self.btn_zoom_100.setCheckable(True)

        self._zoom_group = QButtonGroup(self)
        self._zoom_group.setExclusive(True)
        self._zoom_group.addButton(self.btn_zoom_fit, 0)
        self._zoom_group.addButton(self.btn_zoom_100, 1)
        self.btn_zoom_fit.clicked.connect(lambda: self.set_zoom_mode("fit"))
        self.btn_zoom_100.clicked.connect(lambda: self.set_zoom_mode("100%"))

        self.btn_close_top = QPushButton("✕")
        self.btn_close_top.setObjectName("GhostBtn")
        self.btn_close_top.setFixedWidth(32)
        self.btn_close_top.setToolTip("Close (Esc)")
        self.btn_close_top.clicked.connect(self.reject)

        hl.addWidget(self.lbl_title)
        hl.addWidget(self.lbl_meta)
        hl.addStretch(1)
        hl.addWidget(self.btn_prev)
        hl.addWidget(self.lbl_counter)
        hl.addWidget(self.btn_next)
        hl.addSpacing(8)
        hl.addWidget(self.btn_zoom_fit)
        hl.addWidget(self.btn_zoom_100)
        hl.addSpacing(6)
        hl.addWidget(self.btn_close_top)
        root.addWidget(header)

        # Scrollable image viewport
        self.scroll_area = QScrollArea()
        self.scroll_area.setObjectName("MetaCard")
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.scroll_area.setFrameShape(QFrame.Shape.NoFrame)

        self.lbl_image = QLabel()
        self.lbl_image.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_image.setStyleSheet("background-color: #070912;")
        self.scroll_area.setWidget(self.lbl_image)
        root.addWidget(self.scroll_area, 1)

        # Footer action bar
        footer = QFrame()
        footer.setObjectName("BottomBar")
        fl = QHBoxLayout(footer)
        fl.setContentsMargins(12, 8, 12, 8)
        fl.setSpacing(8)

        self.btn_save = QPushButton("Save PNG…")
        self.btn_save.setObjectName("PrimaryBtn")
        self.btn_save.clicked.connect(self._handle_save)

        self.btn_copy = QPushButton("Copy Image")
        self.btn_copy.setObjectName("GhostBtn")
        self.btn_copy.clicked.connect(self._handle_copy)

        self.btn_send_video = QPushButton(send_video_label)
        self.btn_send_video.setObjectName("TealBtn")
        self.btn_send_video.clicked.connect(self._handle_send_video)
        self.btn_send_video.setVisible(bool(show_send_video and on_send_video is not None))

        hint = QLabel("← / → navigate  ·  Esc close")
        hint.setObjectName("MutedText")

        self.btn_close = QPushButton("Close")
        self.btn_close.setObjectName("GhostBtn")
        self.btn_close.clicked.connect(self.reject)

        fl.addWidget(self.btn_save)
        fl.addWidget(self.btn_copy)
        fl.addWidget(self.btn_send_video)
        fl.addStretch(1)
        fl.addWidget(hint)
        fl.addSpacing(8)
        fl.addWidget(self.btn_close)
        root.addWidget(footer)

        multi = len(self._items) > 1
        self.btn_prev.setVisible(multi)
        self.lbl_counter.setVisible(multi)
        self.btn_next.setVisible(multi)

        self._refresh_view()

    @property
    def current_index(self) -> int:
        return self._index

    @property
    def zoom_mode(self) -> str:
        return self._zoom_mode

    def current_image(self) -> Image.Image | None:
        if 0 <= self._index < len(self._items):
            return self._items[self._index][0]
        return None

    def current_caption(self) -> str:
        if 0 <= self._index < len(self._items):
            return self._items[self._index][1]
        return ""

    def set_current_index(self, idx: int) -> None:
        if not self._items:
            return
        self._index = idx % len(self._items)
        self._refresh_view()

    def show_prev(self) -> None:
        if len(self._items) > 1:
            self.set_current_index(self._index - 1)

    def show_next(self) -> None:
        if len(self._items) > 1:
            self.set_current_index(self._index + 1)

    def set_zoom_mode(self, mode: str) -> None:
        self._zoom_mode = "100%" if mode == "100%" else "fit"
        self.btn_zoom_fit.setChecked(self._zoom_mode == "fit")
        self.btn_zoom_100.setChecked(self._zoom_mode == "100%")
        self._apply_zoom()

    def _refresh_view(self) -> None:
        if not self._items:
            self._current_pixmap = None
            self.lbl_title.setText("No Image")
            self.lbl_meta.setText("")
            self.lbl_counter.setText("")
            self.lbl_image.clear()
            return
        img, cap = self._items[self._index]
        self._current_pixmap = pil_to_qpixmap(img)
        w, h = img.size
        title = cap or f"Image {self._index + 1}"
        self.lbl_title.setText(title)
        self.lbl_meta.setText(f"{w} × {h}")
        self.setWindowTitle(f"{title} ({w} × {h}) — Magic Mirror")
        if len(self._items) > 1:
            self.lbl_counter.setText(f"{self._index + 1} / {len(self._items)}")
        self._apply_zoom()

    def _apply_zoom(self) -> None:
        if self._current_pixmap is None or self._current_pixmap.isNull():
            return
        if self._zoom_mode == "100%":
            self.scroll_area.setWidgetResizable(False)
            self.lbl_image.setPixmap(self._current_pixmap)
            self.lbl_image.resize(self._current_pixmap.size())
        else:
            self.scroll_area.setWidgetResizable(True)
            vp = self.scroll_area.viewport().size()
            target = QSize(max(64, vp.width() - 16), max(64, vp.height() - 16))
            scaled = self._current_pixmap.scaled(
                target,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            self.lbl_image.setPixmap(scaled)

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        if self._zoom_mode == "fit":
            self._apply_zoom()

    def showEvent(self, event: Any) -> None:
        super().showEvent(event)
        if self._zoom_mode == "fit":
            self._apply_zoom()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        key = event.key()
        if key == Qt.Key.Key_Left:
            self.show_prev()
            event.accept()
            return
        if key == Qt.Key.Key_Right:
            self.show_next()
            event.accept()
            return
        if key == Qt.Key.Key_Escape:
            self.reject()
            event.accept()
            return
        super().keyPressEvent(event)

    def _handle_save(self) -> None:
        img = self.current_image()
        if img is None:
            return
        if self._on_save is not None:
            self._on_save(self._index, img)
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save PNG", "magic_mirror.png", "PNG Image (*.png)")
        if path:
            safe_save_image(img, path)

    def _handle_copy(self) -> None:
        img = self.current_image()
        if img is None:
            return
        if self._on_copy is not None:
            self._on_copy(self._index, img)
            return
        QApplication.clipboard().setPixmap(pil_to_qpixmap(img))

    def _handle_send_video(self) -> None:
        img = self.current_image()
        if img is None or self._on_send_video is None:
            return
        self._on_send_video(self._index, img, self.current_caption())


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

    def on_busy_changed(self, busy: bool) -> None:
        """Called when the shared GPU worker transitions busy <-> idle."""
