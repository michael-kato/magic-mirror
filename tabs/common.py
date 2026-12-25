"""Shared dark-studio theme, PictureTile widget, and base class for Magic Mirror workspace tabs."""
from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image
from PySide6.QtCore import QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPixmap
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QMenu, QPushButton, QSizePolicy, QWidget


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
#TopBar, #PromptBar, #BottomBar, #SettingsDrawer, #SidePanel, #SectionCard {
    background-color: #101420;
    border: 1px solid #1e2538;
    border-radius: 12px;
}
#TopBar QPushButton {
    padding: 5px 9px;
    font-size: 12px;
}
#TopBar #TealBtn {
    padding: 5px 10px;
    font-size: 12px;
}
#TopBar #StatusPill {
    padding: 4px 8px;
    font-size: 11px;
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
#MutedText {
    color: #8492b0;
    font-size: 11px;
    background: transparent;
}
#MonoValue {
    font-family: "JetBrains Mono", "Fira Code", monospace;
    font-size: 12px;
    font-weight: 600;
    color: #eef2fc;
    background: transparent;
}
#InspectorHeader {
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1.0px;
    color: #93a0bd;
    background: transparent;
}
#InspectorBadge {
    font-family: "JetBrains Mono", "Fira Code", monospace;
    font-size: 11px;
    color: #46e0cd;
    background: transparent;
}
#AccordionBtn {
    background-color: #131829;
    border: 1px solid #222b44;
    border-radius: 9px;
    padding: 6px 10px;
    color: #c5d1ef;
    font-size: 11px;
    font-weight: 600;
    text-align: left;
}
#AccordionBtn:hover {
    border-color: #46e0cd;
    color: #ffffff;
}
#ModalityNotice {
    background-color: #211c12;
    border: 1px solid #8a6428;
    border-radius: 10px;
}
#ModalityNoticeLabel {
    color: #ffe2a8;
    font-size: 12px;
    font-weight: 500;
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
QSplitter::handle {
    background-color: #192033;
    border-radius: 3px;
}
QSplitter::handle:hover {
    background-color: #6f62ff;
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
        self._morph_t: float = 1.0
        self._morph_timer = QTimer(self)
        self._morph_timer.setInterval(16)
        self._morph_timer.timeout.connect(self._on_morph_tick)
        self._caption: str = ""
        self._placeholder: str = placeholder
        self._fast_scale: bool = False
        self._progress: float = 0.0
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def set_progress(self, frac: float) -> None:
        self._progress = max(0.0, min(1.0, float(frac)))
        self.update()

    def _on_morph_tick(self) -> None:
        self._morph_t = min(1.0, self._morph_t + 0.25)
        if self._morph_t >= 1.0:
            self._morph_timer.stop()
            self._prev_pix = None
        self.repaint()

    def set_selected(self, sel: bool) -> None:
        self.setProperty("selected", sel)
        self.style().unpolish(self)
        self.style().polish(self)

    def set_content(
        self,
        img: Image.Image | None,
        caption: str = "",
        fast_scale: bool = False,
        morph: bool = False,
    ) -> None:
        self._caption = caption
        self._fast_scale = fast_scale
        if img is None:
            self._morph_timer.stop()
            self._prev_pix = None
            self._pix = None
            self._morph_t = 1.0
            self.update()
            return

        new_pix = pil_to_qpixmap(img)
        if morph and self._pix is not None and not new_pix.isNull():
            self._prev_pix = self._pix
            self._pix = new_pix
            self._morph_t = 0.20
            self._morph_timer.start()
            self.repaint()
        else:
            self._morph_timer.stop()
            self._prev_pix = None
            self._pix = new_pix
            self._morph_t = 1.0
            self.repaint()

    def set_placeholder(self, text: str) -> None:
        self._placeholder = text
        self.update()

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
                prev_s = self._prev_pix.scaled(rect.size(), Qt.AspectRatioMode.KeepAspectRatio, mode)
                px = rect.left() + (rect.width() - prev_s.width()) // 2
                py = rect.top() + (rect.height() - prev_s.height()) // 2
                p.setOpacity(1.0)
                p.drawPixmap(px, py, prev_s)
                p.setOpacity(self._morph_t)
            scaled = self._pix.scaled(rect.size(), Qt.AspectRatioMode.KeepAspectRatio, mode)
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
        menu.setStyleSheet(
            "QMenu { background:#121728; border:1px solid #2b3556; border-radius:8px; padding:4px; color:#e9eef8; }"
            "QMenu::item { padding:6px 14px; border-radius:5px; }"
            "QMenu::item:selected { background:#2b365a; }"
        )
        act_save = menu.addAction("Save PNG…   (Ctrl+S)")
        act_copy = menu.addAction("Copy Image")
        act_input = menu.addAction("Use as Input Image")
        act_to_vid = menu.addAction("Send to Video Start Frame (I2V)")
        menu.addSeparator()
        act_cmp = menu.addAction("Compare vs Original   (Ctrl+D)")
        chosen = menu.exec(event.globalPos())
        if chosen == act_save:
            self.context_action.emit(self.index, "save")
        elif chosen == act_copy:
            self.context_action.emit(self.index, "copy")
        elif chosen == act_input:
            self.context_action.emit(self.index, "input")
        elif chosen == act_to_vid:
            self.context_action.emit(self.index, "send_video")
        elif chosen == act_cmp:
            self.context_action.emit(self.index, "compare")


class ModalityNoticeBar(QFrame):
    """Lightweight inline warning shown when the loaded model does not match the active tab modality."""

    switch_requested = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("ModalityNotice")
        self._active_model_id: str = ""
        self._target_model_id: str = ""
        self._dismissed_for_model: str | None = None

        lay = QHBoxLayout(self)
        lay.setContentsMargins(12, 5, 10, 5)
        lay.setSpacing(10)

        self.lbl_msg = QLabel("")
        self.lbl_msg.setObjectName("ModalityNoticeLabel")
        self.lbl_msg.setWordWrap(False)

        self.btn_switch = QPushButton("Switch Model")
        self.btn_switch.setObjectName("TealBtn")
        self.btn_switch.clicked.connect(self._on_switch_clicked)

        self.btn_dismiss = QPushButton("✕")
        self.btn_dismiss.setObjectName("GhostBtn")
        self.btn_dismiss.setFixedWidth(28)
        self.btn_dismiss.setToolTip("Dismiss notice")
        self.btn_dismiss.clicked.connect(self._on_dismiss)

        lay.addWidget(self.lbl_msg, 1)
        lay.addWidget(self.btn_switch)
        lay.addWidget(self.btn_dismiss)
        self.hide()

    def show_mismatch(self, active_model_id: str, message: str, switch_model_id: str = "", switch_label: str = "") -> None:
        if self._dismissed_for_model == active_model_id:
            return
        self._active_model_id = active_model_id
        self._dismissed_for_model = None
        self._target_model_id = switch_model_id
        self.lbl_msg.setText(message)
        if switch_model_id:
            self.btn_switch.setText(switch_label or "Switch Model")
            self.btn_switch.setVisible(True)
        else:
            self.btn_switch.setVisible(False)
        self.show()

    def clear_mismatch(self) -> None:
        self._active_model_id = ""
        self._target_model_id = ""
        self._dismissed_for_model = None
        self.hide()

    def _on_switch_clicked(self) -> None:
        if self._target_model_id:
            self.switch_requested.emit(self._target_model_id)

    def _on_dismiss(self) -> None:
        self._dismissed_for_model = self._active_model_id or "__dismissed__"
        self.hide()


class BaseWorkspaceTab(QWidget):
    """Base interface for all Magic Mirror top-level workspace tabs (including future extensions)."""

    tab_id: str = "base"
    tab_title: str = "Workspace"

    def on_activated(self) -> None:
        """Called when the user switches to this tab."""

    def on_model_loaded(self, status: dict[str, Any]) -> None:
        """Called when any model finishes loading into the shared engine."""

    def on_model_selection_changed(self, model_id: str, meta: dict[str, Any]) -> None:
        """Called when the user selects a model in the global TopBar picker."""

    def on_busy_changed(self, busy: bool) -> None:
        """Called when the shared GPU worker transitions busy <-> idle."""

    def export_model_settings(self) -> dict[str, Any] | None:
        """Return a serializable settings dict for Save for Model, or None if unsupported."""
        return None

    def apply_model_settings(self, cfg: dict[str, Any]) -> None:
        """Apply a previously saved per-model settings dict."""

    def get_loader_overrides(self) -> tuple[Any, Any]:
        """Return optional (text_encoder_path, vae_path) overrides for model loading."""
        return (None, None)
