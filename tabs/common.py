"""Shared dark-studio theme, PictureTile widget, and base class for Magic Mirror workspace tabs."""
from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from PySide6.QtCore import QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPixmap
from PySide6.QtWidgets import QFileDialog, QFrame, QMenu, QSizePolicy, QWidget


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


class BaseGenerationTab(BaseWorkspaceTab):
    """Shared base class for generation tabs (Image, Video, Comic) with common model, busy, preset, and replay logic."""

    load_model_requested = Signal(str, str, object, object)
    cancel_requested = Signal()
    toast_requested = Signal(str)

    _gen_idle_label: str = "Generate"
    _browse_dialog_title: str = "Choose Model"
    _lock_seed_toast_prefix: str = "Locked seed"
    _replay_interval_ms: int | None = None
    _replay_idle_label: str = "▶ Replay"

    def __init__(
        self,
        engine: Any,
        local_assets: dict[str, Any],
        model_settings: dict[str, dict[str, Any]],
        save_settings_cb: Any,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.engine = engine
        self._local_assets = local_assets
        self._model_settings = model_settings
        self._save_settings_cb = save_settings_cb
        self._preset_by_id: dict[str, dict[str, Any]] = {}
        self._last_auto_neg: str = ""
        self._busy: bool = False
        self._active_seeds: list[int] = []
        self._history: list[dict[str, Any]] = []
        self._step_idx: int = -1
        self._replay_timer: QTimer | None = None
        if self._replay_interval_ms is not None:
            self._replay_timer = QTimer(self)
            self._replay_timer.setInterval(self._replay_interval_ms)
            self._replay_timer.timeout.connect(self._on_replay_tick)

    # ------------------------------------------------------------------
    # Model Selector Lifecycle
    # ------------------------------------------------------------------

    def _ordered_models(self, models: list[dict[str, Any]]) -> list[dict[str, Any]]:
        img_models = [m for m in models if not is_video_model_meta(m)]
        vid_models = [m for m in models if is_video_model_meta(m)]
        return img_models + vid_models

    def _format_model_label(self, meta: dict[str, Any]) -> str:
        return str(meta["name"])

    def _after_models_populated(self) -> None:
        pass

    def _populate_models(self) -> None:
        self.combo_model.blockSignals(True)
        self.combo_model.clear()
        self._preset_by_id.clear()
        all_m = list(self._local_assets.get("models") or [])
        for m in self._ordered_models(all_m):
            self.combo_model.addItem(self._format_model_label(m), m["id"])
            self._preset_by_id[m["id"]] = m
        self.combo_model.blockSignals(False)
        self._after_models_populated()

    def selected_model_id(self) -> str:
        return str(self.combo_model.currentData() or "")

    def _on_load_clicked(self) -> None:
        if self._busy:
            return
        mid = self.selected_model_id()
        if mid:
            combo_te = getattr(self, "combo_te", None)
            combo_vae = getattr(self, "combo_vae", None)
            te = combo_te.currentData() if combo_te is not None else None
            vae = combo_vae.currentData() if combo_vae is not None else None
            self.load_model_requested.emit(mid, "auto", te, vae)

    def _on_browse_model(self) -> None:
        from native_runtime.backend import classify_local_model

        path, _ = QFileDialog.getOpenFileName(
            self, self._browse_dialog_title, "/home/rawmeat/models", "Models (*.safetensors *.ckpt)"
        )
        if not path:
            return
        meta = classify_local_model(Path(path))
        self._preset_by_id[meta["id"]] = meta
        self.combo_model.insertItem(0, meta["name"], meta["id"])
        self.combo_model.setCurrentIndex(0)

    # ------------------------------------------------------------------
    # Busy State
    # ------------------------------------------------------------------

    def _busy_disabled_widgets(self) -> tuple[QWidget, ...]:
        return ()

    def _after_busy_changed(self, busy: bool) -> None:
        pass

    def on_busy_changed(self, busy: bool) -> None:
        self._busy = busy
        if busy:
            self.btn_gen.setText("Stop")
            self.btn_gen.setObjectName("StopBtn")
        else:
            self.btn_gen.setText(self._gen_idle_label)
            self.btn_gen.setObjectName("PrimaryBtn")
        self.btn_gen.style().unpolish(self.btn_gen)
        self.btn_gen.style().polish(self.btn_gen)
        for w in self._busy_disabled_widgets():
            w.setEnabled(not busy)
        self._after_busy_changed(busy)

    # ------------------------------------------------------------------
    # Negative Presets, Prompt Helpers & Seed Locking
    # ------------------------------------------------------------------

    def _refresh_negative_presets(self, preset: dict[str, Any], default_family: str = "custom") -> dict[str, Any]:
        from prompt_probe import get_family_presets

        fam_presets = get_family_presets(str(preset.get("family", default_family)))
        self.combo_neg_preset.blockSignals(True)
        self.combo_neg_preset.clear()
        self.combo_neg_preset.addItem("Negative Presets…", None)
        for label, neg_txt in fam_presets.get("negative_presets") or []:
            self.combo_neg_preset.addItem(label, neg_txt)
        self.combo_neg_preset.blockSignals(False)

        cur_neg = self.edit_neg.text().strip()
        rec_neg = str(preset.get("default_negative_prompt") or fam_presets.get("default_negative") or "")
        if rec_neg and (not cur_neg or cur_neg == self._last_auto_neg):
            self.edit_neg.setText(rec_neg)
            self._last_auto_neg = rec_neg
        return fam_presets

    def _on_neg_preset_selected(self, idx: int) -> None:
        txt = self.combo_neg_preset.itemData(idx)
        if txt:
            self.edit_neg.setText(str(txt))
            self._last_auto_neg = str(txt)
            self.toast_requested.emit(f"Applied negative preset: {self.combo_neg_preset.currentText()}")

    def set_prompt(self, text: str) -> None:
        self.edit_prompt.setText(text)
        self.edit_prompt.setFocus()

    def append_prompt(self, suffix: str) -> None:
        cur = self.edit_prompt.text().strip()
        self.edit_prompt.setText(f"{cur}, {suffix}" if cur else suffix)

    def set_negative_prompt(self, text: str) -> None:
        self.edit_neg.setText(text)
        self._last_auto_neg = text

    def _on_lock_seed_toggled(self, checked: bool) -> None:
        if checked:
            sv = int(self.spin_seed.value())
            if sv < 0:
                tile_idx = getattr(self, "_selected_tile", 0)
                if self._active_seeds and 0 <= tile_idx < len(self._active_seeds):
                    sv = int(self._active_seeds[tile_idx])
                elif self._active_seeds:
                    sv = int(self._active_seeds[0])
                else:
                    sv = random.SystemRandom().randint(0, 2**31 - 1)
                self.spin_seed.setValue(sv)
            self.btn_lock_seed.setText("🔒 Seed")
            self.toast_requested.emit(f"{self._lock_seed_toast_prefix} {sv}")
        else:
            self.spin_seed.setValue(-1)
            self.btn_lock_seed.setText("🔓 Seed")

    # ------------------------------------------------------------------
    # Optional Step Replay Controller
    # ------------------------------------------------------------------

    def _record_stream_step(self, ev: dict[str, Any]) -> None:
        self._history.append(ev)
        last_idx = len(self._history) - 1
        self.slider_step.blockSignals(True)
        self.slider_step.setRange(0, last_idx)
        self.slider_step.setValue(last_idx)
        self.slider_step.blockSignals(False)
        self._render_step(last_idx)

    def _on_step_scrub(self, idx: int) -> None:
        self._stop_replay()
        self._render_step(idx)

    def toggle_replay(self) -> None:
        if self._replay_timer is None:
            return
        if self._replay_timer.isActive():
            self._stop_replay()
            return
        if len(self._history) <= 1:
            return
        if self._step_idx >= len(self._history) - 1:
            self._step_idx = -1
        self.btn_replay.setText("⏸ Pause")
        self._replay_timer.start()

    def _stop_replay(self) -> None:
        if self._replay_timer is None:
            return
        self._replay_timer.stop()
        self.btn_replay.setText(self._replay_idle_label)

    def _on_replay_tick(self) -> None:
        nxt = self._step_idx + 1
        if nxt >= len(self._history):
            self._stop_replay()
            return
        self.slider_step.blockSignals(True)
        self.slider_step.setValue(nxt)
        self.slider_step.blockSignals(False)
        self._render_step(nxt)

    def stop_timers(self) -> None:
        if self._replay_timer is not None:
            self._stop_replay()
