"""Shared dark-studio theme, PictureTile widget, and base class for Magic Mirror workspace tabs."""
from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image
from PySide6.QtCore import QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPixmap
from PySide6.QtWidgets import (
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
#ModelSetupCard {
    background-color: #101420;
    border: 1px solid #242e48;
    border-radius: 14px;
}
#ModelSetupCard[highlighted="true"] {
    border: 2px solid #46e0cd;
}
#SetupTitle {
    font-size: 18px;
    font-weight: 700;
    color: #f0f4ff;
    background: transparent;
}
#SetupSubtitle {
    font-size: 13px;
    color: #93a0bd;
    background: transparent;
}
#SetupRow {
    background-color: #0b0e18;
    border: 1px solid #1e2538;
    border-radius: 8px;
}
#SetupChecklist {
    background-color: #0b0e18;
    border: 1px solid #1e2538;
    border-radius: 8px;
}
#SetupDivider {
    background-color: #1e2538;
    min-height: 1px;
    max-height: 1px;
}
#SetupStatusBanner {
    background-color: #152538;
    border: 1px solid #46e0cd;
    border-radius: 8px;
    padding: 8px 12px;
    color: #d4fff8;
    font-size: 12px;
    font-weight: 600;
}
#SetupCountReady {
    color: #46e0cd;
    font-size: 12px;
    font-weight: 600;
    background: transparent;
}
#SetupCountEmpty {
    color: #8492b0;
    font-size: 12px;
    font-weight: 500;
    background: transparent;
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


class ModelSetupCard(QFrame):
    """Inline dark-studio setup card shown in the canvas area when no local models are found."""

    add_folder_requested = Signal()
    rescan_requested = Signal()
    browse_file_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("ModelSetupCard")
        self.setProperty("highlighted", False)
        self.setMaximumWidth(580)
        self.setMinimumWidth(440)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)

        self._highlight_timer = QTimer(self)
        self._highlight_timer.setSingleShot(True)
        self._highlight_timer.setInterval(2600)
        self._highlight_timer.timeout.connect(self._clear_highlight)

        root = QVBoxLayout(self)
        root.setContentsMargins(24, 22, 24, 20)
        root.setSpacing(16)

        # Header
        hdr_box = QVBoxLayout()
        hdr_box.setSpacing(4)
        self.lbl_title = QLabel("Connect your local models")
        self.lbl_title.setObjectName("SetupTitle")
        self.lbl_subtitle = QLabel("Magic Mirror runs completely offline using your own local model weights.")
        self.lbl_subtitle.setObjectName("SetupSubtitle")
        self.lbl_subtitle.setWordWrap(True)
        hdr_box.addWidget(self.lbl_title)
        hdr_box.addWidget(self.lbl_subtitle)
        root.addLayout(hdr_box)

        # Inline feedback banner (shown when user clicks Load Model / Generate with no model)
        self.lbl_status_banner = QLabel("")
        self.lbl_status_banner.setObjectName("SetupStatusBanner")
        self.lbl_status_banner.setWordWrap(True)
        self.lbl_status_banner.hide()
        root.addWidget(self.lbl_status_banner)

        # Scanned Folders section
        folders_sec = QVBoxLayout()
        folders_sec.setSpacing(8)
        f_hdr = QHBoxLayout()
        f_hdr.setSpacing(8)
        lbl_scanned = QLabel("Scanned Folders")
        lbl_scanned.setObjectName("SectionTitle")
        self.btn_add_folder = QPushButton("Add Model Folder…")
        self.btn_add_folder.setObjectName("TealBtn")
        self.btn_add_folder.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_add_folder.clicked.connect(self.add_folder_requested.emit)
        self.btn_rescan = QPushButton("Rescan Folders")
        self.btn_rescan.setObjectName("GhostBtn")
        self.btn_rescan.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_rescan.clicked.connect(self.rescan_requested.emit)
        f_hdr.addWidget(lbl_scanned)
        f_hdr.addStretch(1)
        f_hdr.addWidget(self.btn_add_folder)
        f_hdr.addWidget(self.btn_rescan)
        folders_sec.addLayout(f_hdr)

        self._roots_container = QWidget()
        self._roots_container.setStyleSheet("background: transparent;")
        self._roots_layout = QVBoxLayout(self._roots_container)
        self._roots_layout.setContentsMargins(0, 0, 0, 0)
        self._roots_layout.setSpacing(6)
        folders_sec.addWidget(self._roots_container)
        root.addLayout(folders_sec)

        # Folder Readiness checklist
        ready_sec = QVBoxLayout()
        ready_sec.setSpacing(8)
        lbl_ready = QLabel("Folder Readiness")
        lbl_ready.setObjectName("SectionTitle")
        ready_sec.addWidget(lbl_ready)

        checklist = QFrame()
        checklist.setObjectName("SetupChecklist")
        cl = QVBoxLayout(checklist)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.setSpacing(0)

        self._check_rows: dict[str, tuple[QLabel, QLabel]] = {}
        rows_spec = (
            ("models", "Diffusion Models (diffusion_models/ · checkpoints/)"),
            ("text_encoders", "Text Encoders (text_encoders/ · clip/)"),
            ("vaes", "VAE (vae/)"),
        )
        for idx, (key, title) in enumerate(rows_spec):
            if idx > 0:
                div = QFrame()
                div.setObjectName("SetupDivider")
                cl.addWidget(div)
            row = QWidget()
            row.setStyleSheet("background: transparent;")
            rl = QHBoxLayout(row)
            rl.setContentsMargins(12, 9, 12, 9)
            rl.setSpacing(8)
            dot = QLabel()
            dot.setFixedSize(8, 8)
            dot.setStyleSheet("background-color: #69748f; border-radius: 4px;")
            lbl = QLabel(title)
            lbl.setStyleSheet("color: #e4eaf8; font-size: 12px; background: transparent;")
            cnt = QLabel("0 found")
            cnt.setObjectName("SetupCountEmpty")
            rl.addWidget(dot)
            rl.addWidget(lbl, 1)
            rl.addWidget(cnt)
            cl.addWidget(row)
            self._check_rows[key] = (dot, cnt)

        ready_sec.addWidget(checklist)
        root.addLayout(ready_sec)

        # Footer divider + Browse Single File + note
        foot_div = QFrame()
        foot_div.setObjectName("SetupDivider")
        root.addWidget(foot_div)

        footer = QHBoxLayout()
        footer.setSpacing(10)
        self.btn_browse_file = QPushButton("Browse Single File…")
        self.btn_browse_file.setObjectName("GhostBtn")
        self.btn_browse_file.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_browse_file.clicked.connect(self.browse_file_requested.emit)
        lbl_note = QLabel("Changes save automatically without restarting.")
        lbl_note.setObjectName("MutedText")
        footer.addWidget(self.btn_browse_file)
        footer.addStretch(1)
        footer.addWidget(lbl_note)
        root.addLayout(footer)

    def update_assets(self, local_assets: dict[str, Any]) -> None:
        """Refresh scanned roots list and three-row readiness checklist from local_assets."""
        while self._roots_layout.count():
            item = self._roots_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()

        roots = list(local_assets.get("roots") or [])
        if not roots:
            roots = [
                {"display_path": "~/models", "path": "~/models", "source": "Default", "exists": False},
                {"display_path": "./models", "path": "./models", "source": "Workspace", "exists": False},
            ]

        for entry in roots:
            row = QFrame()
            row.setObjectName("SetupRow")
            rl = QHBoxLayout(row)
            rl.setContentsMargins(12, 8, 12, 8)
            rl.setSpacing(8)
            icon = QLabel("📁")
            icon.setStyleSheet("background: transparent; color: #8492b0; font-size: 12px;")
            path_lbl = QLabel(str(entry.get("display_path") or entry.get("path") or ""))
            path_lbl.setStyleSheet("background: transparent; color: #e9eef8; font-size: 12px; font-weight: 500;")
            path_lbl.setToolTip(str(entry.get("path") or ""))
            src_lbl = QLabel(str(entry.get("source") or "Custom"))
            src_lbl.setObjectName("MutedText")
            rl.addWidget(icon)
            rl.addWidget(path_lbl, 1)
            rl.addWidget(src_lbl)
            self._roots_layout.addWidget(row)

        counts = {
            "models": len(local_assets.get("models") or []),
            "text_encoders": len(local_assets.get("text_encoders") or []),
            "vaes": len(local_assets.get("vaes") or []),
        }
        for key, n in counts.items():
            dot, cnt = self._check_rows[key]
            ready = n > 0
            dot.setStyleSheet(
                "background-color: #46e0cd; border-radius: 4px;"
                if ready
                else "background-color: #69748f; border-radius: 4px;"
            )
            cnt.setText(f"{n} found")
            cnt.setObjectName("SetupCountReady" if ready else "SetupCountEmpty")
            cnt.style().unpolish(cnt)
            cnt.style().polish(cnt)

        if counts["models"] > 0:
            self.lbl_status_banner.hide()

    def show_inline_prompt(self, message: str) -> None:
        """Display an inline status message and briefly highlight the card border."""
        self.lbl_status_banner.setText(message)
        self.lbl_status_banner.show()
        self.setProperty("highlighted", True)
        self.style().unpolish(self)
        self.style().polish(self)
        self._highlight_timer.start()

    def _clear_highlight(self) -> None:
        self.setProperty("highlighted", False)
        self.style().unpolish(self)
        self.style().polish(self)


def build_centered_setup_page(card: ModelSetupCard) -> QScrollArea:
    """Wrap a ModelSetupCard centered inside a transparent scroll area for canvas empty states."""
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setFrameShape(QFrame.Shape.NoFrame)
    host = QWidget()
    host.setStyleSheet("background: transparent;")
    v = QVBoxLayout(host)
    v.setContentsMargins(20, 20, 20, 20)
    v.addStretch(1)
    h = QHBoxLayout()
    h.addStretch(1)
    h.addWidget(card)
    h.addStretch(1)
    v.addLayout(h)
    v.addStretch(1)
    scroll.setWidget(host)
    return scroll


class BaseWorkspaceTab(QWidget):
    """Base interface for all Magic Mirror top-level workspace tabs (including future extensions)."""

    tab_id: str = "base"
    tab_title: str = "Workspace"

    def on_activated(self) -> None:
        """Called when the user switches to this tab."""

    def on_model_loaded(self, status: dict[str, Any]) -> None:
        """Called when any model finishes loading into the shared engine."""

    def on_busy_changed(self, busy: bool) -> None:
        """Called when the shared GPU worker transitions busy <-> idle."""

    def update_local_assets(self, local_assets: dict[str, Any]) -> None:
        """Called when local model roots are rescanned or updated in memory."""
