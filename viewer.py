#!/usr/bin/env python3
"""
Magic Mirror — Standalone Native PySide6 Desktop Viewer
Subtractive Diffusion · Reverse Model Dictionary · Brain X-Ray · Wan 2.x Video · Negative LoRA
"""

from __future__ import annotations

from gpu_accel import configure_gpu_env

configure_gpu_env()

from logging_utils import (
    configure_logging,
    configure_logging_env,
    install_qt_log_handler,
    log_warning,
)

configure_logging_env()
configure_logging()

import dataclasses
import inspect
import json
import random
import sys
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from PySide6.QtCore import (
    QObject,
    QPoint,
    QPointF,
    QRectF,
    QStringListModel,
    Qt,
    QThread,
    QTimer,
    Signal,
    Slot,
)
from PySide6.QtGui import (
    QAction,
    QBrush,
    QColor,
    QFont,
    QFontMetrics,
    QImage,
    QLinearGradient,
    QMouseEvent,
    QPainter,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QCompleter,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QSplitter,
    QStatusBar,
    QTabWidget,
    QToolTip,
    QVBoxLayout,
    QWidget,
    QMainWindow,
)

from native_runtime import backend as local_backend
from engine import DiffusionEngine, GenerateRequest, MODEL_PRESETS
from reverse_lens import HeadDictionaryEntry, ModelDictionaryResult, decode_model_dictionary
from xray import (
    ConceptXRayResult,
    NegativeLoRASculptor,
    SuppressionRule,
    scan_concept_xray,
)


# ---------------------------------------------------------------------------
# Colormap (Inferno) & Imaging Utilities
# ---------------------------------------------------------------------------

def _build_inferno_lut() -> np.ndarray:
    """Build a smooth 256x3 uint8 Inferno-like colormap LUT."""
    stops = np.array(
        [
            [0.00, 10, 7, 24],
            [0.16, 48, 12, 88],
            [0.34, 114, 24, 122],
            [0.52, 184, 54, 90],
            [0.70, 232, 106, 44],
            [0.86, 251, 178, 36],
            [1.00, 252, 250, 168],
        ],
        dtype=np.float32,
    )
    xs = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    lut = np.zeros((256, 3), dtype=np.uint8)
    for c in range(3):
        lut[:, c] = np.clip(np.interp(xs, stops[:, 0], stops[:, c + 1]), 0, 255).astype(np.uint8)
    return lut


INFERNO_LUT: np.ndarray = _build_inferno_lut()

TEXT_QUICK_CHIPS: list[str] = [
    "bioluminescent jellyfish",
    "volcano eruption",
    "cyberpunk alleyway",
    "watercolor fox",
    "aurora over mountains",
    "coral reef",
    "crystal clockwork",
    "espresso",
]

CLASS_QUICK_CHIPS: list[str] = [
    "volcano",
    "coral reef",
    "jellyfish",
    "monarch",
    "golden retriever",
    "flamingo",
    "espresso",
    "beacon",
]

RESOLUTION_PRESETS: list[tuple[str, int, int]] = [
    ("512 × 512", 512, 512),
    ("704 × 480 (Wan 2.2)", 704, 480),
    ("640 × 384 (Wide)", 640, 384),
    ("832 × 480 (Wan 2.1)", 832, 480),
    ("768 × 768", 768, 768),
    ("1024 × 1024", 1024, 1024),
    ("256 × 256 (DiT)", 256, 256),
]

FRAME_COUNTS: list[int] = [9, 17, 25, 33, 49, 81]


def pil_to_qpixmap(img: Image.Image) -> QPixmap:
    """Safely convert a PIL Image to an owned QPixmap."""
    rgb = img.convert("RGB")
    w, h = rgb.size
    raw = rgb.tobytes("raw", "RGB")
    qimg = QImage(raw, w, h, w * 3, QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(qimg)


def blend_attention_heatmap(
    base_pil: Image.Image,
    attn_map: np.ndarray,
    opacity: float = 0.65,
) -> Image.Image:
    """Blend a normalized [H, W] float attention map in 0..1 onto base_pil using INFERNO_LUT."""
    base = base_pil.convert("RGB")
    w, h = base.size
    arr = np.asarray(attn_map, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0)
    arr = np.clip(arr, 0.0, 1.0)

    map_u8 = (arr * 255.0).round().astype(np.uint8)
    map_resized = np.asarray(
        Image.fromarray(map_u8, mode="L").resize((w, h), Image.Resampling.BICUBIC),
        dtype=np.uint8,
    )
    heat_rgb = INFERNO_LUT[map_resized].astype(np.float32)
    base_rgb = np.asarray(base, dtype=np.float32)

    # Weight opacity gently by activation so cold areas stay crisp and hot regions glow
    intensity = map_resized.astype(np.float32) / 255.0
    alpha = np.clip(opacity * (0.18 + 0.82 * np.power(intensity, 0.75)), 0.0, 0.92)[..., None]
    blended = np.clip(base_rgb * (1.0 - alpha) + heat_rgb * alpha, 0, 255).astype(np.uint8)
    return Image.fromarray(blended, mode="RGB")


def save_frames_as_gif(frames: list[Image.Image], out_path: str, fps: int = 16) -> str:
    """Save a sequence of PIL frames as a looping animated GIF file."""
    if not frames:
        raise ValueError("No video frames available to export.")
    rgb_frames = [f.convert("RGB") for f in frames]
    duration_ms = max(20, int(round(1000.0 / max(1, fps))))
    rgb_frames[0].save(
        out_path,
        save_all=True,
        append_images=rgb_frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=False,
    )
    return out_path


def save_frames_as_mp4_fallback(frames: list[Image.Image], out_path: str, fps: int = 16) -> str:
    """Encode a sequence of PIL frames to an H.264 MP4 file using imageio."""
    if not frames:
        raise ValueError("No video frames available to export.")
    import imageio.v2 as imageio

    writer = imageio.get_writer(out_path, fps=max(1, int(fps)), codec="libx264", quality=8)
    try:
        for fr in frames:
            writer.append_data(np.asarray(fr.convert("RGB")))
    finally:
        writer.close()
    return out_path


def build_generate_request(kwargs: dict[str, Any]) -> GenerateRequest:
    """Instantiate GenerateRequest passing all supported fields cleanly."""
    valid_fields = {f.name for f in dataclasses.fields(GenerateRequest)}
    filtered = {k: v for k, v in kwargs.items() if k in valid_fields}
    return GenerateRequest(**filtered)


def is_video_preset(preset: dict[str, Any]) -> bool:
    """Return True if the model preset metadata describes a video generation model."""
    if preset.get("default_frames"):
        return True
    blob = " ".join(
        str(preset.get(k, "")).lower() for k in ("id", "name", "family", "input_kind", "description")
    )
    return any(tok in blob for tok in ("wan", "video", "t2v", "i2v", "ti2v"))


# ---------------------------------------------------------------------------
# Dark-Studio Stylesheet
# ---------------------------------------------------------------------------

DARK_STYLESHEET = """
QMainWindow, QWidget {
    background-color: #0b0d12;
    color: #e8ecf5;
    font-family: "Inter", "Segoe UI", "Noto Sans", sans-serif;
    font-size: 12px;
}

QFrame#Card, QFrame#TopBar, QFrame#ControlBar, QFrame#PromptBar {
    background-color: #131722;
    border: 1px solid #22293b;
    border-radius: 8px;
}

QFrame#TileFrame {
    background-color: #10141e;
    border: 1px solid #232a3d;
    border-radius: 8px;
}

QFrame#TileFrame[selected="true"] {
    border: 2px solid #7c6cff;
}

QFrame#TileFrame[abSide="base"] {
    border: 1px solid #35415e;
}

QFrame#TileFrame[abSide="sculpted"] {
    border: 1px solid #38d6c4;
}

QSplitter::handle {
    background-color: #1d2333;
    width: 4px;
}
QSplitter::handle:hover {
    background-color: #7c6cff;
}

QLabel#PillArch {
    background-color: #1c2235;
    color: #b7b0ff;
    border: 1px solid #35306b;
    border-radius: 10px;
    padding: 3px 9px;
    font-weight: 600;
    font-size: 11px;
}

QLabel#PillHardware {
    background-color: #132528;
    color: #38d6c4;
    border: 1px solid #1f4f52;
    border-radius: 10px;
    padding: 3px 9px;
    font-weight: 600;
    font-size: 11px;
}

QLabel#SectionTitle {
    color: #cbd4ea;
    font-weight: 700;
    font-size: 12px;
    padding-top: 2px;
}

QLabel#MutedLabel {
    color: #8793b0;
    font-size: 11px;
}

QLabel#TileBadge {
    background-color: rgba(11, 13, 18, 200);
    color: #dfe6f7;
    border: 1px solid #2e3750;
    border-radius: 5px;
    padding: 2px 7px;
    font-size: 11px;
    font-weight: 600;
}

QLabel#TileBadgeSculpted {
    background-color: rgba(16, 36, 40, 220);
    color: #38d6c4;
    border: 1px solid #2b7b76;
    border-radius: 5px;
    padding: 2px 7px;
    font-size: 11px;
    font-weight: 700;
}

QLineEdit, QPlainTextEdit, QSpinBox, QDoubleSpinBox, QComboBox {
    background-color: #181d2b;
    color: #edf1fa;
    border: 1px solid #2a3247;
    border-radius: 6px;
    padding: 5px 8px;
    selection-background-color: #7c6cff;
}

QLineEdit:focus, QPlainTextEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {
    border: 1px solid #7c6cff;
}

QComboBox::drop-down {
    border: none;
    width: 22px;
}

QComboBox QAbstractItemView {
    background-color: #181d2b;
    color: #edf1fa;
    border: 1px solid #353f59;
    selection-background-color: #7c6cff;
    outline: none;
}

QPushButton {
    background-color: #1c2233;
    color: #e4e9f5;
    border: 1px solid #2d364d;
    border-radius: 6px;
    padding: 5px 11px;
    font-weight: 600;
}

QPushButton:hover {
    background-color: #252d43;
    border-color: #445072;
}

QPushButton:pressed {
    background-color: #161b29;
}

QPushButton:disabled {
    background-color: #141824;
    color: #55607a;
    border-color: #1f2536;
}

QPushButton#PrimaryBtn {
    background-color: #7c6cff;
    color: #ffffff;
    border: 1px solid #9386ff;
    padding: 6px 15px;
}

QPushButton#PrimaryBtn:hover {
    background-color: #8f80ff;
}

QPushButton#PrimaryBtn:pressed {
    background-color: #6555e8;
}

QPushButton#StopBtn {
    background-color: #d9485f;
    color: #ffffff;
    border: 1px solid #f0657b;
    padding: 6px 15px;
}

QPushButton#StopBtn:hover {
    background-color: #e85870;
}

QPushButton#TealBtn {
    background-color: #163236;
    color: #38d6c4;
    border: 1px solid #2b7a75;
    padding: 6px 12px;
}

QPushButton#TealBtn:hover {
    background-color: #1e4449;
    border-color: #38d6c4;
}

QPushButton#ChipBtn {
    background-color: #161b28;
    color: #b7c2dc;
    border: 1px solid #273046;
    border-radius: 12px;
    padding: 3px 10px;
    font-size: 11px;
    font-weight: 500;
}

QPushButton#ChipBtn:hover {
    background-color: #222a40;
    color: #ffffff;
    border-color: #7c6cff;
}

QPushButton#ToggleBtn {
    background-color: #171c29;
    color: #9ba7c2;
    border: 1px solid #293146;
    padding: 4px 10px;
}

QPushButton#ToggleBtn:checked {
    background-color: #2b2654;
    color: #ffffff;
    border: 1px solid #7c6cff;
}

QPushButton#AttnChip {
    background-color: #181d2b;
    color: #c5cfe6;
    border: 1px solid #2b344b;
    border-radius: 11px;
    padding: 2px 9px;
    font-size: 11px;
}

QPushButton#AttnChip:checked {
    background-color: #4a2138;
    color: #ffd38c;
    border: 1px solid #f59c42;
}

QPushButton#DangerSmall {
    background-color: #2c1922;
    color: #f2798b;
    border: 1px solid #592b39;
    border-radius: 5px;
    padding: 2px 7px;
    font-size: 11px;
}

QPushButton#DangerSmall:hover {
    background-color: #472130;
}

QTabWidget::pane {
    background-color: #131722;
    border: 1px solid #22293b;
    border-radius: 8px;
    top: -1px;
}

QTabBar::tab {
    background-color: #10131d;
    color: #8f9bb8;
    border: 1px solid #22293b;
    border-bottom: none;
    border-top-left-radius: 7px;
    border-top-right-radius: 7px;
    padding: 7px 12px;
    margin-right: 3px;
    font-weight: 600;
}

QTabBar::tab:selected {
    background-color: #131722;
    color: #ffffff;
    border-top: 2px solid #7c6cff;
}

QTabBar::tab:hover:!selected {
    color: #cfd8ee;
    background-color: #181d2b;
}

QGroupBox {
    border: 1px solid #242c40;
    border-radius: 7px;
    margin-top: 10px;
    padding: 10px 8px 8px 8px;
    font-weight: 600;
    color: #b9c4de;
}

QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 5px;
}

QSlider::groove:horizontal {
    border: none;
    height: 5px;
    background: #232b3e;
    border-radius: 2px;
}

QSlider::sub-page:horizontal {
    background: #7c6cff;
    border-radius: 2px;
}

QSlider::handle:horizontal {
    background: #e8ecf5;
    border: 2px solid #7c6cff;
    width: 13px;
    height: 13px;
    margin: -5px 0;
    border-radius: 7px;
}

QSlider::handle:horizontal:hover {
    background: #ffffff;
    border-color: #38d6c4;
}

QListWidget {
    background-color: #0f131c;
    border: 1px solid #232a3d;
    border-radius: 6px;
    padding: 3px;
    outline: none;
}

QListWidget::item {
    border-radius: 5px;
    padding: 2px;
}

QListWidget::item:selected {
    background-color: #1f263c;
}

QCheckBox {
    spacing: 6px;
    color: #dbe2f2;
}

QCheckBox::indicator {
    width: 15px;
    height: 15px;
    border-radius: 4px;
    border: 1px solid #394461;
    background-color: #181d2b;
}

QCheckBox::indicator:checked {
    background-color: #7c6cff;
    border-color: #9b8fff;
}

QScrollArea {
    background: transparent;
    border: none;
}

QScrollBar:vertical {
    background: #0e1118;
    width: 8px;
    border-radius: 4px;
}

QScrollBar::handle:vertical {
    background: #2c354c;
    min-height: 24px;
    border-radius: 4px;
}

QScrollBar::handle:vertical:hover {
    background: #47557a;
}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {
    height: 0px;
    width: 0px;
}

QScrollBar:horizontal {
    background: #0e1118;
    height: 8px;
    border-radius: 4px;
}

QScrollBar::handle:horizontal {
    background: #2c354c;
    min-width: 24px;
    border-radius: 4px;
}

QStatusBar {
    background-color: #0e1119;
    color: #97a3bf;
    border-top: 1px solid #1e2436;
    font-size: 11px;
}
"""


# ---------------------------------------------------------------------------
# Background GPU Worker (lives on dedicated QThread)
# ---------------------------------------------------------------------------

class GPUWorker(QObject):
    """Background Qt worker handling model loading, generation, X-Ray, and video export."""

    status_updated = Signal(object)       # status event dict
    model_loaded = Signal(object)         # status dict
    stream_event = Signal(object)         # raw stream event dict
    ab_stream_event = Signal(str, object) # (ab_side, event dict)
    ab_finished = Signal(bool)            # cancelled
    xray_finished = Signal(object)        # ConceptXRayResult
    dict_finished = Signal(object)        # ModelDictionaryResult
    lora_rebuilt = Signal(object)         # summary dict
    lora_saved = Signal(str)              # path str
    lora_loaded = Signal(object)          # summary dict
    export_finished = Signal(str)         # path str
    error_occurred = Signal(str)          # message
    task_finished = Signal()              # always emitted when a busy task ends

    def __init__(self, engine: DiffusionEngine, fallback_sculptor: NegativeLoRASculptor) -> None:
        super().__init__()
        self.engine = engine
        self._fallback_sculptor = fallback_sculptor

    def _sculptor(self) -> NegativeLoRASculptor:
        sc = getattr(self.engine, "sculptor", None)
        return sc if isinstance(sc, NegativeLoRASculptor) else self._fallback_sculptor

    @Slot(str, str, object, object)
    def run_load_model(
        self,
        model_id: str,
        offload_mode: str,
        text_encoder_path: str | None = None,
        vae_path: str | None = None,
    ) -> None:
        """Load the specified model checkpoint and attach the active sculptor."""
        try:
            def _emit(ev: dict[str, Any]) -> None:
                self.status_updated.emit(ev)

            load_kwargs: dict[str, Any] = {
                "emit": _emit,
                "offload_mode": offload_mode,
            }
            sig_params = inspect.signature(self.engine.load_model).parameters
            if "text_encoder_path" in sig_params:
                load_kwargs["text_encoder_path"] = text_encoder_path
            if "vae_path" in sig_params:
                load_kwargs["vae_path"] = vae_path

            status = self.engine.load_model(model_id, **load_kwargs)
            sc = self._sculptor()
            if getattr(self.engine, "pipe", None) is not None:
                sc.attach(self.engine.pipe)
            self.model_loaded.emit(status)
        except Exception as exc:
            self.error_occurred.emit(f"Model load failed: {exc}")
        finally:
            self.task_finished.emit()

    request_load = run_load_model

    @Slot(object)
    def run_generate(self, req_kwargs: dict[str, Any]) -> None:
        """Execute a streaming generation request and emit step events."""
        try:
            req = build_generate_request(req_kwargs)
            self.engine.generate_stream(req, emit=lambda ev: self.stream_event.emit(ev))
        except Exception as exc:
            self.error_occurred.emit(f"Generation failed: {exc}")
        finally:
            self.task_finished.emit()

    @Slot(object)
    def run_ab_compare(self, req_kwargs: dict[str, Any]) -> None:
        """Run paired unmodified-vs-sculpted generations with a shared seed."""
        cancelled = False
        try:
            base_id = str(req_kwargs.get("run_id") or uuid.uuid4().hex[:8])
            shared_seed = int(req_kwargs.get("seed", -1))
            if shared_seed < 0:
                shared_seed = random.randint(0, 2**31 - 1)

            # Pass 1: Base Model (bypass_sculptor=True)
            base_kw = dict(req_kwargs)
            base_kw["run_id"] = f"{base_id}_base"
            base_kw["seed"] = shared_seed
            base_kw["grid"] = 1
            base_kw["bypass_sculptor"] = True

            def _emit_base(ev: dict[str, Any]) -> None:
                nonlocal cancelled
                if ev.get("type") == "cancelled":
                    cancelled = True
                self.ab_stream_event.emit("base", ev)

            req_base = build_generate_request(base_kw)
            # If engine doesn't support bypass_sculptor yet, temporarily disable sculptor flags cleanly
            sc = self._sculptor()
            has_bypass = "bypass_sculptor" in {f.name for f in dataclasses.fields(GenerateRequest)}
            saved_flags = (sc.lora_enabled, sc.dampen_enabled)
            if not has_bypass:
                sc.lora_enabled = False
                sc.dampen_enabled = False
            try:
                self.engine.generate_stream(req_base, emit=_emit_base)
            finally:
                if not has_bypass:
                    sc.lora_enabled, sc.dampen_enabled = saved_flags

            if cancelled:
                self.ab_finished.emit(True)
                return

            # Pass 2: Sculpted Model (bypass_sculptor=False)
            sc_kw = dict(req_kwargs)
            sc_kw["run_id"] = f"{base_id}_sculpted"
            sc_kw["seed"] = shared_seed
            sc_kw["grid"] = 1
            sc_kw["bypass_sculptor"] = False

            def _emit_sculpted(ev: dict[str, Any]) -> None:
                nonlocal cancelled
                if ev.get("type") == "cancelled":
                    cancelled = True
                self.ab_stream_event.emit("sculpted", ev)

            req_sculpted = build_generate_request(sc_kw)
            self.engine.generate_stream(req_sculpted, emit=_emit_sculpted)
            self.ab_finished.emit(cancelled)
        except Exception as exc:
            self.error_occurred.emit(f"A/B Compare failed: {exc}")
            self.ab_finished.emit(True)
        finally:
            self.task_finished.emit()

    @Slot(str, str)
    def run_scan_xray(self, search_word: str, baseline_word: str) -> None:
        """Run a differential Brain X-Ray scan for search_word against baseline_word."""
        try:
            pipe = getattr(self.engine, "pipe", None)
            if pipe is None:
                raise RuntimeError("Load a model first before running Brain X-Ray.")
            self.status_updated.emit(
                {"type": "status", "message": f"Scanning model X-Ray for “{search_word}”..."}
            )
            res = scan_concept_xray(
                pipe,
                search_word=search_word,
                baseline_word=baseline_word,
                device=self.engine.device,
            )
            self.xray_finished.emit(res)
        except Exception as exc:
            self.error_occurred.emit(f"X-Ray scan failed: {exc}")
        finally:
            self.task_finished.emit()

    @Slot(str, str)
    def run_decode_dictionary(self, mode: str, model_key: str) -> None:
        """Decode the model's reverse-lens cross-attention concept dictionary."""
        try:
            pipe = getattr(self.engine, "pipe", None)
            if pipe is None:
                raise RuntimeError("Load a model first before decoding its internal dictionary.")
            self.status_updated.emit(
                {"type": "status", "message": f"Reverse-mapping model weights into vocabulary ({mode})..."}
            )
            res = decode_model_dictionary(
                pipe,
                model_key=model_key or str(getattr(self.engine, "model_id", "model")),
                mode=mode,
                top_axes=3,
                top_words=6,
                device=self.engine.device,
            )
            self.dict_finished.emit(res)
        except Exception as exc:
            self.error_occurred.emit(f"Model Dictionary decode failed: {exc}")
        finally:
            self.task_finished.emit()

    @Slot()
    def run_rebuild_lora(self) -> None:
        """Rebuild closed-form Negative Concept LoRA weights from active suppression rules."""
        try:
            pipe = getattr(self.engine, "pipe", None)
            if pipe is None:
                raise RuntimeError("Load a model first before building a Negative LoRA.")
            self.status_updated.emit({"type": "status", "message": "Computing closed-form UCE Negative LoRA..."})
            sc = self._sculptor()
            summary = sc.rebuild_negative_lora(pipe, device=self.engine.device)
            self.lora_rebuilt.emit(summary)
        except Exception as exc:
            self.error_occurred.emit(f"Negative LoRA build failed: {exc}")
        finally:
            self.task_finished.emit()

    @Slot(str, str, bool)
    def run_save_lora(self, path: str, model_id: str, bake_head_dampening: bool) -> None:
        """Export active Negative Concept LoRA weights to a safetensors file."""
        try:
            sc = self._sculptor()
            saved = sc.save_lora(path, model_id=model_id, bake_head_dampening=bake_head_dampening)
            self.lora_saved.emit(str(saved))
        except Exception as exc:
            self.error_occurred.emit(f"Save LoRA failed: {exc}")
        finally:
            self.task_finished.emit()

    @Slot(str)
    def run_load_lora(self, path: str) -> None:
        """Load a saved Negative Concept LoRA safetensors file onto the active model."""
        try:
            pipe = getattr(self.engine, "pipe", None)
            if pipe is None:
                raise RuntimeError("Load a model first before loading a Negative LoRA.")
            sc = self._sculptor()
            summary = sc.load_lora(path, pipe)
            self.lora_loaded.emit(summary)
        except Exception as exc:
            self.error_occurred.emit(f"Load LoRA failed: {exc}")
        finally:
            self.task_finished.emit()

    @Slot(str, int, object, str, int, str)
    def run_export_video(
        self,
        run_id: str,
        tile_idx: int,
        frames: list[Image.Image],
        out_path: str,
        fps: int,
        fmt: str,
    ) -> None:
        """Export video frames for a tile to MP4 or GIF format."""
        try:
            if fmt == "gif":
                saved = save_frames_as_gif(frames, out_path, fps=fps)
            else:
                saved = None
                if run_id and hasattr(self.engine, "export_video"):
                    try:
                        saved = self.engine.export_video(run_id, tile_idx, out_path, fps=fps)
                    except Exception:
                        saved = None
                if not saved:
                    saved = save_frames_as_mp4_fallback(frames, out_path, fps=fps)
            self.export_finished.emit(str(saved))
        except Exception as exc:
            self.error_occurred.emit(f"Export failed: {exc}")
        finally:
            self.task_finished.emit()


# ---------------------------------------------------------------------------
# Custom Image/Video Tile & Viewport Widgets
# ---------------------------------------------------------------------------

class ImageCanvas(QWidget):
    """Aspect-ratio preserving crisp image canvas that never causes layout feedback loops."""

    def __init__(self, placeholder: str = "Ready to visualize", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._pixmap: QPixmap | None = None
        self._placeholder = placeholder
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(96, 96)

    def set_pixmap(self, pixmap: QPixmap | None) -> None:
        """Update the displayed pixmap and schedule a repaint."""
        self._pixmap = pixmap
        self.update()

    def set_placeholder(self, text: str) -> None:
        """Set placeholder text shown when no pixmap is loaded."""
        self._placeholder = text
        self.update()

    def paintEvent(self, _event: Any) -> None:
        """Paint the centered aspect-preserving pixmap or placeholder text."""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        rect = self.rect()
        painter.fillRect(rect, QColor("#0d1018"))

        if self._pixmap is None or self._pixmap.isNull():
            painter.setPen(QColor("#525e7a"))
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, self._placeholder)
            return

        scaled = self._pixmap.scaled(
            rect.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        x = (rect.width() - scaled.width()) // 2
        y = (rect.height() - scaled.height()) // 2
        painter.drawPixmap(x, y, scaled)


class TileWidget(QFrame):
    """Selectable image or video preview tile with header badges and a context menu."""

    selected_clicked = Signal(int)
    save_png_requested = Signal(int)
    export_mp4_requested = Signal(int)
    export_gif_requested = Signal(int)
    use_as_input_requested = Signal(int)

    def __init__(self, tile_index: int, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.tile_index = tile_index
        self.is_video = False
        self._selected = False
        self._ab_side: str = ""

        self.setObjectName("TileFrame")
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(self._open_context_menu)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(3)

        header = QHBoxLayout()
        header.setContentsMargins(2, 0, 2, 0)
        header.setSpacing(6)

        self.badge_left = QLabel(f"Tile {tile_index + 1}")
        self.badge_left.setObjectName("TileBadge")
        self.badge_right = QLabel("")
        self.badge_right.setObjectName("MutedLabel")
        self.badge_right.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        header.addWidget(self.badge_left, 0)
        header.addStretch(1)
        header.addWidget(self.badge_right, 0)

        self.canvas = ImageCanvas()
        layout.addLayout(header)
        layout.addWidget(self.canvas, 1)

    def set_selected(self, selected: bool) -> None:
        """Update the tile's selected state and refresh its Qt style."""
        if self._selected != selected:
            self._selected = selected
            self.setProperty("selected", "true" if selected else "false")
            self.style().unpolish(self)
            self.style().polish(self)

    def set_ab_side(self, side: str) -> None:
        """Configure the tile's visual styling for A/B base or sculpted side display."""
        self._ab_side = side
        self.setProperty("abSide", side)
        self.badge_left.setObjectName("TileBadgeSculpted" if side == "sculpted" else "TileBadge")
        self.badge_left.style().unpolish(self.badge_left)
        self.badge_left.style().polish(self.badge_left)
        self.style().unpolish(self)
        self.style().polish(self)

    def set_labels(self, left_text: str, right_text: str = "") -> None:
        """Set the left and right header badge texts on the tile."""
        self.badge_left.setText(left_text)
        self.badge_right.setText(right_text)

    def set_pil_image(self, img: Image.Image | None) -> None:
        """Display a PIL image on the tile canvas, or clear it if None."""
        if img is None:
            self.canvas.set_pixmap(None)
        else:
            self.canvas.set_pixmap(pil_to_qpixmap(img))

    def mousePressEvent(self, event: QMouseEvent) -> None:
        """Select this tile on left mouse click."""
        if event.button() == Qt.MouseButton.LeftButton:
            self.selected_clicked.emit(self.tile_index)
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        """Select this tile and open its context menu on left double-click."""
        if event.button() == Qt.MouseButton.LeftButton:
            self.selected_clicked.emit(self.tile_index)
            self._open_context_menu(event.position().toPoint())
        super().mouseDoubleClickEvent(event)

    def _open_context_menu(self, pos: QPoint) -> None:
        self.selected_clicked.emit(self.tile_index)
        menu = QMenu(self)
        menu.setStyleSheet(
            "QMenu { background:#181d2b; color:#e8ecf5; border:1px solid #35405c; padding:4px; }"
            "QMenu::item { padding:5px 14px; border-radius:4px; }"
            "QMenu::item:selected { background:#7c6cff; color:#ffffff; }"
        )
        act_png = QAction("Save PNG...", self)
        act_png.triggered.connect(lambda: self.save_png_requested.emit(self.tile_index))
        menu.addAction(act_png)

        if self.is_video:
            act_mp4 = QAction("Export MP4...", self)
            act_mp4.triggered.connect(lambda: self.export_mp4_requested.emit(self.tile_index))
            menu.addAction(act_mp4)

            act_gif = QAction("Export GIF...", self)
            act_gif.triggered.connect(lambda: self.export_gif_requested.emit(self.tile_index))
            menu.addAction(act_gif)

        menu.addSeparator()
        act_inp = QAction("Use as Input Image", self)
        act_inp.triggered.connect(lambda: self.use_as_input_requested.emit(self.tile_index))
        menu.addAction(act_inp)

        menu.exec(self.mapToGlobal(pos))


class TileGridViewport(QWidget):
    """Hosts either a 1x1 / 2x2 / 3x3 live tile grid or a side-by-side A/B Split Compare view."""

    tile_selected = Signal(int)
    save_png_requested = Signal(int)
    export_mp4_requested = Signal(int)
    export_gif_requested = Signal(int)
    use_as_input_requested = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._grid_layout = QGridLayout(self)
        self._grid_layout.setContentsMargins(0, 0, 0, 0)
        self._grid_layout.setSpacing(6)

        self.tiles: list[TileWidget] = []
        self.selected_index: int = 0
        self.mode: str = "grid"  # "grid" | "ab"
        self.grid_size: int = 1
        self.set_grid_mode(1)

    def _clear_tiles(self) -> None:
        while self._grid_layout.count():
            item = self._grid_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        self.tiles.clear()

    def _make_tile(self, idx: int) -> TileWidget:
        tile = TileWidget(idx, self)
        tile.selected_clicked.connect(self._on_tile_clicked)
        tile.save_png_requested.connect(self.save_png_requested)
        tile.export_mp4_requested.connect(self.export_mp4_requested)
        tile.export_gif_requested.connect(self.export_gif_requested)
        tile.use_as_input_requested.connect(self.use_as_input_requested)
        return tile

    def _on_tile_clicked(self, idx: int) -> None:
        self.selected_index = idx
        for i, t in enumerate(self.tiles):
            t.set_selected(i == idx)
        self.tile_selected.emit(idx)

    def set_grid_mode(self, grid: int) -> None:
        """Rebuild the viewport layout as a grid x grid matrix of preview tiles."""
        grid = max(1, min(3, int(grid)))
        if self.mode == "grid" and self.grid_size == grid and len(self.tiles) == grid * grid:
            return
        self._clear_tiles()
        self.mode = "grid"
        self.grid_size = grid
        for r in range(grid):
            self._grid_layout.setRowStretch(r, 1)
            self._grid_layout.setColumnStretch(r, 1)
        for r in range(grid, 3):
            self._grid_layout.setRowStretch(r, 0)
            self._grid_layout.setColumnStretch(r, 0)

        idx = 0
        for r in range(grid):
            for c in range(grid):
                tile = self._make_tile(idx)
                tile.set_labels(f"Tile {idx + 1}")
                self._grid_layout.addWidget(tile, r, c)
                self.tiles.append(tile)
                idx += 1
        self._on_tile_clicked(0)

    def set_ab_mode(self) -> None:
        """Switch the viewport to side-by-side base vs. sculpted A/B comparison tiles."""
        if self.mode == "ab" and len(self.tiles) == 2:
            return
        self._clear_tiles()
        self.mode = "ab"
        self.grid_size = 1
        for r in range(3):
            self._grid_layout.setRowStretch(r, 1 if r == 0 else 0)
            self._grid_layout.setColumnStretch(r, 1 if r < 2 else 0)

        left = self._make_tile(0)
        left.set_ab_side("base")
        left.set_labels("Base Model (Unmodified)", "Waiting...")
        left.canvas.set_placeholder("Base Model — waiting for pass 1")

        right = self._make_tile(1)
        right.set_ab_side("sculpted")
        right.set_labels("Sculpted (Neg LoRA + X-Ray)", "Waiting...")
        right.canvas.set_placeholder("Sculpted Model — waiting for pass 2")

        self._grid_layout.addWidget(left, 0, 0)
        self._grid_layout.addWidget(right, 0, 1)
        self.tiles = [left, right]
        self._on_tile_clicked(1)

    def update_tile(
        self,
        idx: int,
        pil_img: Image.Image | None,
        label_left: str | None = None,
        label_right: str | None = None,
        is_video: bool = False,
    ) -> None:
        """Update the image, badges, and video flag for tile index idx."""
        if 0 <= idx < len(self.tiles):
            tile = self.tiles[idx]
            tile.is_video = is_video
            if label_left is not None:
                tile.badge_left.setText(label_left)
            if label_right is not None:
                tile.badge_right.setText(label_right)
            tile.set_pil_image(pil_img)


# ---------------------------------------------------------------------------
# Brain X-Ray Heatmap Widget (Custom QPainter)
# ---------------------------------------------------------------------------

class InfernoLegendBar(QWidget):
    """Horizontal gradient bar displaying the Inferno colormap legend."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedHeight(16)

    def paintEvent(self, _event: Any) -> None:
        """Paint the Inferno colormap gradient bar."""
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = self.rect().adjusted(0, 2, 0, -2)
        grad = QLinearGradient(rect.left(), 0, rect.right(), 0)
        for i in range(0, 256, 16):
            r, g, b = INFERNO_LUT[i]
            grad.setColorAt(i / 255.0, QColor(int(r), int(g), int(b)))
        r, g, b = INFERNO_LUT[255]
        grad.setColorAt(1.0, QColor(int(r), int(g), int(b)))
        p.setPen(QPen(QColor("#2c344a"), 1))
        p.setBrush(QBrush(grad))
        p.drawRoundedRect(rect, 3, 3)


class XRayHeatmapWidget(QWidget):
    """
    Interactive Layer × Attention-Head Concept X-Ray Heatmap.
    Left-click / drag: strictly negative shrink to brush_scale in [0.0, 1.0].
    Right-click / drag: restore touched heads to 1.0.
    """

    cell_sculpted = Signal(int, int, float)  # (layer_idx, head_idx, scale)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.xray_result: ConceptXRayResult | None = None
        self.head_scales: dict[tuple[int, int], float] = {}
        self.brush_scale: float = 0.20
        self._hover_cell: tuple[int, int] | None = None
        self._drag_button: Qt.MouseButton | None = None
        self._last_painted_cell: tuple[int, int] | None = None

        self._left_margin = 92
        self._top_margin = 22
        self._right_margin = 8
        self._bottom_margin = 8
        self._row_height = 20

        self.setMouseTracking(True)
        self.setMinimumHeight(220)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def set_data(
        self,
        xray_result: ConceptXRayResult | None,
        head_scales: dict[tuple[int, int], float],
    ) -> None:
        """Load X-Ray scores and head dampening scales and resize the heatmap grid."""
        self.xray_result = xray_result
        self.head_scales = head_scales
        if xray_result is not None:
            n_layers = len(xray_result.layer_names)
            self._row_height = 20 if n_layers <= 24 else 16
            h = self._top_margin + n_layers * self._row_height + self._bottom_margin
            self.setMinimumHeight(max(220, h))
            self.resize(self.width(), max(220, h))
        else:
            self.setMinimumHeight(220)
        self.update()

    def set_brush_scale(self, scale: float) -> None:
        """Set the target dampening scale in [0.0, 1.0] applied by left-click painting."""
        self.brush_scale = max(0.0, min(1.0, float(scale)))

    def _cell_rect(self, li: int, hi: int) -> QRectF:
        assert self.xray_result is not None
        max_heads = max(1, int(self.xray_result.scores_norm.shape[1]))
        grid_w = max(40.0, float(self.width() - self._left_margin - self._right_margin))
        cell_w = grid_w / max_heads
        x = self._left_margin + hi * cell_w
        y = self._top_margin + li * self._row_height
        return QRectF(x, y, cell_w, self._row_height)

    def _hit_test(self, pos: QPointF) -> tuple[int, int] | None:
        if self.xray_result is None:
            return None
        x = pos.x() - self._left_margin
        y = pos.y() - self._top_margin
        if x < 0 or y < 0:
            return None
        n_layers = len(self.xray_result.layer_names)
        max_heads = max(1, int(self.xray_result.scores_norm.shape[1]))
        grid_w = max(40.0, float(self.width() - self._left_margin - self._right_margin))
        cell_w = grid_w / max_heads

        li = int(y // self._row_height)
        hi = int(x // cell_w)
        if 0 <= li < n_layers and 0 <= hi < self.xray_result.layer_heads[li]:
            return (li, hi)
        return None

    def _apply_brush_at(self, pos: QPointF, button: Qt.MouseButton) -> None:
        hit = self._hit_test(pos)
        if hit is None:
            return
        if hit == self._last_painted_cell:
            return
        self._last_painted_cell = hit
        li, hi = hit
        target = self.brush_scale if button == Qt.MouseButton.LeftButton else 1.0
        self.cell_sculpted.emit(li, hi, target)
        self.update()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        """Start painting or restoring attention head scales under the cursor."""
        if event.button() in (Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton):
            self._drag_button = event.button()
            self._last_painted_cell = None
            self._apply_brush_at(event.position(), event.button())
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        """Update hovered cell, paint during drag, and display cell score tooltips."""
        pos = event.position()
        hit = self._hit_test(pos)
        if hit != self._hover_cell:
            self._hover_cell = hit
            self.update()

        if self._drag_button is not None:
            self._apply_brush_at(pos, self._drag_button)

        if hit is not None and self.xray_result is not None:
            li, hi = hit
            lname = self.xray_result.layer_names[li]
            score = float(self.xray_result.scores_norm[li, hi])
            raw = float(self.xray_result.scores_raw[li, hi])
            scale = float(self.head_scales.get((li, hi), 1.0))
            tip = (
                f"<b>{lname}</b> · Head H{hi}<br>"
                f"Concept Score: <b>{score:.2f}</b> (raw {raw:.2f})<br>"
                f"Region Scale: <b>{scale:.2f}</b>"
            )
            QToolTip.showText(event.globalPosition().toPoint(), tip, self)
        else:
            QToolTip.hideText()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        """Finish head-scale drag painting on mouse release."""
        self._drag_button = None
        self._last_painted_cell = None
        super().mouseReleaseEvent(event)

    def leaveEvent(self, event: Any) -> None:
        """Clear the hovered cell highlight when the cursor leaves the widget."""
        self._hover_cell = None
        self.update()
        super().leaveEvent(event)

    def paintEvent(self, _event: Any) -> None:
        """Render the layer-by-head Inferno heatmap and dampened-cell overlays."""
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.fillRect(self.rect(), QColor("#0d1018"))

        if self.xray_result is None:
            p.setPen(QColor("#697592"))
            p.drawText(
                self.rect().adjusted(16, 16, -16, -16),
                Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                "Enter a concept word above and click “Scan Model” to X-Ray cross-attention heads.\n\n"
                "Left-click/drag shrinks hot heads (strictly negative).\n"
                "Right-click/drag restores heads to 1.00.",
            )
            return

        res = self.xray_result
        n_layers = len(res.layer_names)
        max_heads = max(1, int(res.scores_norm.shape[1]))
        grid_w = max(40.0, float(self.width() - self._left_margin - self._right_margin))
        cell_w = grid_w / max_heads

        # Header: head indices
        font_hdr = QFont(self.font())
        font_hdr.setPointSize(8)
        p.setFont(font_hdr)
        p.setPen(QColor("#8390ad"))
        step_x = 1 if cell_w >= 22 else (2 if cell_w >= 11 else 4)
        for hi in range(0, max_heads, step_x):
            rx = self._left_margin + hi * cell_w
            p.drawText(
                QRectF(rx, 2, cell_w * step_x, self._top_margin - 4),
                Qt.AlignmentFlag.AlignCenter,
                f"H{hi}",
            )

        font_lbl = QFont(self.font())
        font_lbl.setPointSize(8)
        fm = QFontMetrics(font_lbl)

        font_tag = QFont(self.font())
        font_tag.setPointSize(7)
        font_tag.setBold(True)

        for li in range(n_layers):
            y = self._top_margin + li * self._row_height
            # Y-axis layer label
            p.setFont(font_lbl)
            p.setPen(QColor("#adb8d4"))
            elided = fm.elidedText(res.layer_names[li], Qt.TextElideMode.ElideMiddle, self._left_margin - 10)
            p.drawText(
                QRectF(4, y, self._left_margin - 10, self._row_height),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                elided,
            )

            n_h = res.layer_heads[li]
            for hi in range(n_h):
                score = float(np.clip(res.scores_norm[li, hi], 0.0, 1.0))
                r, g, b = INFERNO_LUT[int(round(score * 255.0))]
                rect = QRectF(
                    self._left_margin + hi * cell_w + 0.5,
                    y + 0.5,
                    max(2.0, cell_w - 1.0),
                    max(2.0, self._row_height - 1.0),
                )
                p.fillRect(rect, QColor(int(r), int(g), int(b)))

                scale = float(self.head_scales.get((li, hi), 1.0))
                if scale < 0.999:
                    # Visual dimming + diagonal hatch + small scale tag
                    dim_alpha = int(85 + 125 * (1.0 - scale))
                    p.fillRect(rect, QColor(8, 10, 16, min(225, dim_alpha)))

                    hatch_brush = QBrush(QColor(56, 214, 196, 175), Qt.BrushStyle.BDiagPattern)
                    p.fillRect(rect, hatch_brush)
                    p.setPen(QPen(QColor("#38d6c4"), 1.0))
                    p.drawRect(rect)

                    if rect.width() >= 18 and rect.height() >= 14:
                        p.setFont(font_tag)
                        p.setPen(QColor("#ffffff"))
                        tag = f"{scale:.1f}" if rect.width() < 28 else f"{scale:.2f}"
                        p.drawText(rect, Qt.AlignmentFlag.AlignCenter, tag)

        # Hover outline
        if self._hover_cell is not None:
            li, hi = self._hover_cell
            hrect = self._cell_rect(li, hi).adjusted(0.5, 0.5, -0.5, -0.5)
            p.setPen(QPen(QColor("#ffffff"), 1.8))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRect(hrect)


# ---------------------------------------------------------------------------
# Interactive Mask Painter Canvas (Tab 3: Inputs & Video)
# ---------------------------------------------------------------------------

class MaskCanvasWidget(QWidget):
    """Displays a loaded reference/first-frame image and supports painting a white inpaint mask."""

    mask_changed = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.base_pil: Image.Image | None = None
        self.mask_pil: Image.Image | None = None  # L mode, 0 = keep, 255 = inpaint
        self._mask_dirty: bool = False
        self.paint_enabled: bool = False
        self.brush_radius: int = 24
        self._drawing: bool = False
        self._draw_value: int = 255
        self._last_img_pt: tuple[float, float] | None = None
        self._display_rect = QRectF()

        self.setMinimumHeight(180)
        self.setMaximumHeight(240)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def set_image(self, img: Image.Image | None) -> None:
        """Load a reference PIL image and initialize a blank matching mask."""
        if img is None:
            self.base_pil = None
            self.mask_pil = None
            self._mask_dirty = False
        else:
            self.base_pil = img.convert("RGB")
            self.mask_pil = Image.new("L", self.base_pil.size, 0)
            self._mask_dirty = False
        self.update()
        self.mask_changed.emit()

    def clear_mask(self) -> None:
        """Reset all painted inpaint mask strokes to blank."""
        if self.base_pil is not None:
            self.mask_pil = Image.new("L", self.base_pil.size, 0)
        else:
            self.mask_pil = None
        self._mask_dirty = False
        self.update()
        self.mask_changed.emit()

    def has_mask_strokes(self) -> bool:
        """Return True if any non-zero inpaint mask strokes have been painted."""
        if self.mask_pil is None or not self._mask_dirty:
            return False
        extrema = self.mask_pil.getextrema()
        return bool(extrema and extrema[1] > 0)

    def get_image_pil(self) -> Image.Image | None:
        """Return a copy of the loaded base PIL image, or None."""
        return self.base_pil.copy() if self.base_pil is not None else None

    def get_mask_pil(self) -> Image.Image | None:
        """Return a copy of the painted grayscale mask PIL image, or None if empty."""
        if self.mask_pil is None or not self.has_mask_strokes():
            return None
        return self.mask_pil.copy()

    def _widget_to_image(self, pos: QPointF) -> tuple[float, float] | None:
        if self.base_pil is None or self._display_rect.isEmpty():
            return None
        r = self._display_rect
        if not r.contains(pos):
            return None
        nx = (pos.x() - r.left()) / max(1.0, r.width())
        ny = (pos.y() - r.top()) / max(1.0, r.height())
        w, h = self.base_pil.size
        return (nx * w, ny * h)

    def _stamp_stroke(self, pt0: tuple[float, float], pt1: tuple[float, float], val: int) -> None:
        if self.mask_pil is None or self.base_pil is None:
            return
        draw = ImageDraw.Draw(self.mask_pil)
        # Scale brush radius from widget space into image pixel space
        scale = self.base_pil.width / max(1.0, self._display_rect.width())
        rad = max(2.0, self.brush_radius * scale * 0.5)
        draw.line([pt0, pt1], fill=val, width=int(round(rad * 2)))
        x1, y1 = pt1
        draw.ellipse([x1 - rad, y1 - rad, x1 + rad, y1 + rad], fill=val)
        self._mask_dirty = True
        self.update()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        """Begin painting or erasing inpaint mask strokes on mouse press."""
        if self.paint_enabled and self.base_pil is not None:
            if event.button() in (Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton):
                pt = self._widget_to_image(event.position())
                if pt is not None:
                    self._drawing = True
                    self._draw_value = 255 if event.button() == Qt.MouseButton.LeftButton else 0
                    self._last_img_pt = pt
                    self._stamp_stroke(pt, pt, self._draw_value)
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        """Continue stamping mask brush strokes while dragging."""
        if self._drawing and self.paint_enabled and self._last_img_pt is not None:
            pt = self._widget_to_image(event.position())
            if pt is not None:
                self._stamp_stroke(self._last_img_pt, pt, self._draw_value)
                self._last_img_pt = pt
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        """End the active mask stroke and emit mask_changed."""
        if self._drawing:
            self._drawing = False
            self._last_img_pt = None
            self.mask_changed.emit()
        super().mouseReleaseEvent(event)

    def paintEvent(self, _event: Any) -> None:
        """Paint the reference image with tinted mask overlay and paint border."""
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        rect = self.rect().adjusted(1, 1, -1, -1)
        p.setPen(QPen(QColor("#2c354c"), 1))
        p.setBrush(QColor("#0e111a"))
        p.drawRoundedRect(rect, 6, 6)

        if self.base_pil is None:
            self._display_rect = QRectF()
            p.setPen(QColor("#697592"))
            p.drawText(
                rect,
                Qt.AlignmentFlag.AlignCenter,
                "No reference / first-frame image loaded\n(Browse or right-click any tile → Use as Input Image)",
            )
            return

        # Composite base + mask overlay
        vis = self.base_pil.copy()
        if self.mask_pil is not None and self.has_mask_strokes():
            base_arr = np.asarray(vis, dtype=np.float32)
            m_arr = (np.asarray(self.mask_pil, dtype=np.float32) / 255.0)[..., None]
            tint = np.array([152.0, 128.0, 255.0], dtype=np.float32)
            comp = np.clip(base_arr * (1.0 - 0.55 * m_arr) + tint * (0.55 * m_arr), 0, 255).astype(np.uint8)
            vis = Image.fromarray(comp, mode="RGB")

        pix = pil_to_qpixmap(vis)
        inner = rect.adjusted(4, 4, -4, -4)
        scaled = pix.scaled(
            inner.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        x = inner.left() + (inner.width() - scaled.width()) // 2
        y = inner.top() + (inner.height() - scaled.height()) // 2
        self._display_rect = QRectF(x, y, scaled.width(), scaled.height())
        p.drawPixmap(int(x), int(y), scaled)

        if self.paint_enabled:
            p.setPen(QPen(QColor("#7c6cff"), 1.5, Qt.PenStyle.DashLine))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRect(self._display_rect)


# ---------------------------------------------------------------------------
# Negative LoRA Rule Row Widget
# ---------------------------------------------------------------------------

class RuleItemWidget(QWidget):
    """Row widget displaying a Negative LoRA suppression rule with toggle and delete controls."""

    toggled = Signal(int, bool)
    deleted = Signal(int)

    def __init__(self, index: int, rule: SuppressionRule, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.index = index
        lay = QHBoxLayout(self)
        lay.setContentsMargins(6, 4, 6, 4)
        lay.setSpacing(6)

        self.chk = QCheckBox()
        self.chk.setChecked(rule.enabled)
        self.chk.toggled.connect(lambda checked: self.toggled.emit(self.index, checked))

        target_str = f"→ {rule.target}" if rule.target.strip() else "→ neutral"
        pres_str = f" | keep: {rule.preserve}" if rule.preserve.strip() else ""
        layer_str = "all" if rule.target_layers is None else f"{len(rule.target_layers)}L"
        if rule.axis_vector is not None:
            display = rule.label.strip() or f"Raw Axis (r={rule.rank})"
            title = QLabel(f"<b>{display}</b> → orthogonal zero")
        else:
            display = rule.label.strip() or rule.erase
            title = QLabel(f"<b>{display}</b> {target_str}")
        title.setWordWrap(True)
        meta = QLabel(f"str {rule.strength:.2f} · r={rule.rank} · {layer_str}{pres_str}")
        meta.setObjectName("MutedLabel")

        txt_col = QVBoxLayout()
        txt_col.setContentsMargins(0, 0, 0, 0)
        txt_col.setSpacing(1)
        txt_col.addWidget(title)
        txt_col.addWidget(meta)

        btn_del = QPushButton("✕")
        btn_del.setObjectName("DangerSmall")
        btn_del.setFixedWidth(26)
        btn_del.setToolTip("Delete suppression rule")
        btn_del.clicked.connect(lambda: self.deleted.emit(self.index))

        lay.addWidget(self.chk, 0)
        lay.addLayout(txt_col, 1)
        lay.addWidget(btn_del, 0)


# ---------------------------------------------------------------------------
# Main Application Window
# ---------------------------------------------------------------------------

class _AssetDiscoveryThread(QThread):
    """Lightweight background thread for startup local model/encoder/VAE discovery."""

    assets_ready = Signal(object)

    def __init__(self, discover_fn: Any, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._discover_fn = discover_fn

    def run(self) -> None:
        """Discover local checkpoints, text encoders, and VAEs in the background."""
        try:
            assets = self._discover_fn()
            if isinstance(assets, dict):
                self.assets_ready.emit(assets)
                return
        except Exception:
            pass
        self.assets_ready.emit({"models": [], "text_encoders": [], "vaes": []})


class MainWindow(QMainWindow):
    """Legacy single-window Magic Mirror viewer and X-Ray sculpting application."""

    sig_load_model = Signal(str, str, object, object)
    sig_generate = Signal(object)
    sig_ab_compare = Signal(object)
    sig_scan_xray = Signal(str, str)
    sig_decode_dict = Signal(str, str)
    sig_rebuild_lora = Signal()
    sig_save_lora = Signal(str, str, bool)
    sig_load_lora = Signal(str)
    sig_export_video = Signal(str, int, object, str, int, str)

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Magic Mirror — Subtractive Diffusion & Model X-Ray")
        self.resize(1540, 920)
        self.setMinimumSize(1200, 740)

        self.engine = DiffusionEngine()
        self._fallback_sculptor = NegativeLoRASculptor()

        # Worker thread setup
        self._worker_thread = QThread(self)
        self._worker = GPUWorker(self.engine, self._fallback_sculptor)
        self._worker.moveToThread(self._worker_thread)

        self.sig_load_model.connect(self._worker.run_load_model)
        self.sig_generate.connect(self._worker.run_generate)
        self.sig_ab_compare.connect(self._worker.run_ab_compare)
        self.sig_scan_xray.connect(self._worker.run_scan_xray)
        self.sig_decode_dict.connect(self._worker.run_decode_dictionary)
        self.sig_rebuild_lora.connect(self._worker.run_rebuild_lora)
        self.sig_save_lora.connect(self._worker.run_save_lora)
        self.sig_load_lora.connect(self._worker.run_load_lora)
        self.sig_export_video.connect(self._worker.run_export_video)

        self._worker.status_updated.connect(self._on_status_event)
        self._worker.model_loaded.connect(self._on_model_loaded)
        self._worker.stream_event.connect(self._on_stream_event)
        self._worker.ab_stream_event.connect(self._on_ab_stream_event)
        self._worker.ab_finished.connect(self._on_ab_finished)
        self._worker.xray_finished.connect(self._on_xray_finished)
        self._worker.dict_finished.connect(self._on_dict_finished)
        self._worker.lora_rebuilt.connect(self._on_lora_rebuilt)
        self._worker.lora_saved.connect(self._on_lora_saved)
        self._worker.lora_loaded.connect(self._on_lora_loaded)
        self._worker.export_finished.connect(self._on_export_finished)
        self._worker.error_occurred.connect(self._on_error)
        self._worker.task_finished.connect(self._on_task_finished)
        self._worker_thread.start()

        # Runtime state
        self._busy: bool = False
        self._active_run_id: str = ""
        self._active_labels: list[str] = []
        self._active_seeds: list[int] = []
        self._active_is_video: bool = False

        # Step history for standard mode: list of step record dicts
        # {"step": int, "total_steps": int, "stage": str, "step_ms": int, "elapsed_ms": int,
        #  "is_video": bool, "pil_images": list[PIL.Image], "pil_videos": list[list[PIL.Image]]}
        self._step_history: list[dict[str, Any]] = []
        self._current_step_idx: int = -1

        # A/B Compare state
        self._ab_mode: bool = False
        self._ab_run_ids: dict[str, str] = {"base": "", "sculpted": ""}
        self._ab_history: dict[str, list[dict[str, Any]]] = {"base": [], "sculpted": []}
        self._ab_token_maps: dict[str, list[dict[str, Any]]] = {"base": [], "sculpted": []}

        # Spatial attention state
        self._token_maps: list[dict[str, Any]] = []
        self._selected_token_idx: int | None = None
        self._attn_opacity: float = 0.65
        self._attn_btn_group: QButtonGroup | None = None

        # X-Ray & Model Dictionary state
        self._current_xray: ConceptXRayResult | None = None
        self._current_dict: ModelDictionaryResult | None = None
        self._filtered_dict_entries: list[HeadDictionaryEntry] = []
        self._selected_dict_entry: HeadDictionaryEntry | None = None

        # Control image PIL
        self._control_pil: Image.Image | None = None

        # Timers
        self._video_timer = QTimer(self)
        self._video_timer.timeout.connect(self._on_video_tick)
        self._video_playing: bool = False
        self._video_frame_idx: int = 0
        self._video_frame_count: int = 0

        self._replay_timer = QTimer(self)
        self._replay_timer.setInterval(260)
        self._replay_timer.timeout.connect(self._on_replay_tick)
        self._replaying: bool = False

        # Local models / components discovery (populated asynchronously off the UI thread)
        self._local_assets: dict[str, Any] = {
            "models": [],
            "text_encoders": [],
            "vaes": [],
        }
        self._assets_loaded: bool = False
        self._manual_models: dict[str, dict[str, Any]] = {}
        self._user_changed_model: bool = False
        self._preset_by_id: dict[str, dict[str, Any]] = {}
        self._has_local_separator: bool = False

        # Build UI
        self._build_ui()
        init_preset = self._current_preset()
        if init_preset is not None:
            self._apply_preset_defaults(init_preset)
        else:
            self._update_local_components_info()
        self._refresh_status_pills(self.engine.get_status())
        self.statusBar().showMessage("Scanning local models…")

        self._discovery_thread = _AssetDiscoveryThread(self._discover_local_assets, self)
        self._discovery_thread.assets_ready.connect(self._on_local_assets_ready)
        self._discovery_thread.start()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _discover_local_assets(self) -> dict[str, Any]:
        if hasattr(self.engine, "list_local_assets"):
            try:
                assets = self.engine.list_local_assets()
                if isinstance(assets, dict):
                    return assets
            except Exception:
                log_warning("local asset scan failed")
        try:
            assets = local_backend.discover_local_models()
            if isinstance(assets, dict):
                return assets
        except Exception:
            log_warning("local model discovery failed")
        return {
            "models": [],
            "text_encoders": [],
            "vaes": [],
        }

    @Slot(object)
    def _on_local_assets_ready(self, assets: dict[str, Any]) -> None:
        prev_mid = self.combo_model.currentData()
        prev_te = self.combo_text_encoder.currentData() if hasattr(self, "combo_text_encoder") else None
        prev_te_text = self.combo_text_encoder.currentText() if hasattr(self, "combo_text_encoder") else ""
        prev_vae = self.combo_vae.currentData() if hasattr(self, "combo_vae") else None
        prev_vae_text = self.combo_vae.currentText() if hasattr(self, "combo_vae") else ""

        self._local_assets = assets
        self._assets_loaded = True

        # Refresh text encoder selector while preserving any user selection
        if hasattr(self, "combo_text_encoder"):
            self.combo_text_encoder.blockSignals(True)
            self.combo_text_encoder.clear()
            self.combo_text_encoder.addItem("Auto (match model)", None)
            for enc in self._local_assets.get("text_encoders") or []:
                idx = self.combo_text_encoder.count()
                self.combo_text_encoder.addItem(enc["name"], enc["path"])
                self.combo_text_encoder.setItemData(idx, enc["path"], Qt.ItemDataRole.ToolTipRole)
            if prev_te is not None:
                idx = self.combo_text_encoder.findData(prev_te)
                if idx < 0:
                    idx = self.combo_text_encoder.count()
                    self.combo_text_encoder.addItem(prev_te_text or Path(str(prev_te)).name, prev_te)
                    self.combo_text_encoder.setItemData(idx, str(prev_te), Qt.ItemDataRole.ToolTipRole)
                self.combo_text_encoder.setCurrentIndex(idx)
            self.combo_text_encoder.blockSignals(False)

        # Refresh VAE selector while preserving any user selection
        if hasattr(self, "combo_vae"):
            self.combo_vae.blockSignals(True)
            self.combo_vae.clear()
            self.combo_vae.addItem("Auto (match model)", None)
            for vae in self._local_assets.get("vaes") or []:
                idx = self.combo_vae.count()
                self.combo_vae.addItem(vae["name"], vae["path"])
                self.combo_vae.setItemData(idx, vae["path"], Qt.ItemDataRole.ToolTipRole)
            if prev_vae is not None:
                idx = self.combo_vae.findData(prev_vae)
                if idx < 0:
                    idx = self.combo_vae.count()
                    self.combo_vae.addItem(prev_vae_text or Path(str(prev_vae)).name, prev_vae)
                    self.combo_vae.setItemData(idx, str(prev_vae), Qt.ItemDataRole.ToolTipRole)
                self.combo_vae.setCurrentIndex(idx)
            self.combo_vae.blockSignals(False)

        # Refresh model selector (manual browsed models + discovered local models + presets)
        local_models = list(self._local_assets.get("models") or [])
        discovered_ids = {m["id"] for m in local_models}
        manual_extra = [m for mid, m in self._manual_models.items() if mid not in discovered_ids]
        combined_local = manual_extra + local_models

        self.combo_model.blockSignals(True)
        self.combo_model.clear()
        self._preset_by_id.clear()
        self._has_local_separator = False
        for m in combined_local:
            self._preset_by_id[m["id"]] = m
            idx = self.combo_model.count()
            self.combo_model.addItem(m["name"], m["id"])
            self.combo_model.setItemData(idx, m["id"], Qt.ItemDataRole.ToolTipRole)
        if combined_local:
            self.combo_model.insertSeparator(self.combo_model.count())
            self._has_local_separator = True
        for preset in MODEL_PRESETS:
            self._preset_by_id[preset["id"]] = preset
            self.combo_model.addItem(preset["name"], preset["id"])
        self.combo_model.addItem("Custom HuggingFace Repo ID...", "__custom__")

        restored_user = False
        if self._user_changed_model and prev_mid is not None:
            idx = self.combo_model.findData(prev_mid)
            if idx >= 0:
                self.combo_model.setCurrentIndex(idx)
                restored_user = True
        if not restored_user:
            self.combo_model.setCurrentIndex(0)
        self.combo_model.blockSignals(False)

        init_preset = self._current_preset()
        if restored_user:
            self._update_local_components_info()
        elif init_preset is not None:
            self._apply_preset_defaults(init_preset)
        else:
            self._update_local_components_info()

        if not self._busy:
            n_local = len(local_models)
            if n_local > 0 and init_preset is not None:
                self.statusBar().showMessage(
                    f"Ready — {n_local} local model(s) found · Selected: {init_preset['name']}"
                )
            else:
                self.statusBar().showMessage("Ready — select a model and click Visualize or Load.")

    def _sculptor(self) -> NegativeLoRASculptor:
        sc = getattr(self.engine, "sculptor", None)
        return sc if isinstance(sc, NegativeLoRASculptor) else self._fallback_sculptor

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        if busy:
            self.btn_visualize.setText("■ Stop")
            self.btn_visualize.setObjectName("StopBtn")
        else:
            self.btn_visualize.setText("▶ Visualize")
            self.btn_visualize.setObjectName("PrimaryBtn")
        self.btn_visualize.style().unpolish(self.btn_visualize)
        self.btn_visualize.style().polish(self.btn_visualize)

        self.btn_load.setEnabled(not busy)
        self.btn_browse_model.setEnabled(not busy)
        self.btn_ab.setEnabled(not busy)
        self.btn_next_seeds.setEnabled(not busy)
        self.btn_xray_scan.setEnabled(not busy)
        if hasattr(self, "btn_dict_decode"):
            self.btn_dict_decode.setEnabled(not busy)
        self.btn_add_lora.setEnabled(not busy)
        if hasattr(self, "btn_undo_lora"):
            self.btn_undo_lora.setEnabled(not busy)
        self.btn_save_lora.setEnabled(not busy)
        self.btn_load_lora.setEnabled(not busy)

    def _selected_model_id(self) -> str:
        data = self.combo_model.currentData()
        if data == "__custom__":
            return self.edit_custom_model.text().strip()
        return str(data or "")

    def _current_preset(self) -> dict[str, Any] | None:
        data = self.combo_model.currentData()
        if isinstance(data, str) and data in self._preset_by_id:
            return self._preset_by_id[data]
        return None

    def _selected_text_encoder_path(self) -> str | None:
        if not hasattr(self, "combo_text_encoder"):
            return None
        val = self.combo_text_encoder.currentData()
        return str(val) if val else None

    def _selected_vae_path(self) -> str | None:
        if not hasattr(self, "combo_vae"):
            return None
        val = self.combo_vae.currentData()
        return str(val) if val else None

    def _selected_grid(self) -> int:
        if self.btn_grid_3.isChecked():
            return 3
        if self.btn_grid_2.isChecked():
            return 2
        return 1

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        central = QWidget(self)
        self.setCentralWidget(central)
        root_lay = QVBoxLayout(central)
        root_lay.setContentsMargins(8, 8, 8, 6)
        root_lay.setSpacing(6)

        splitter = QSplitter(Qt.Orientation.Horizontal, central)
        splitter.setChildrenCollapsible(False)

        left_stage = self._build_main_stage()
        right_dock = self._build_studio_dock()

        splitter.addWidget(left_stage)
        splitter.addWidget(right_dock)
        splitter.setStretchFactor(0, 7)
        splitter.setStretchFactor(1, 3)
        splitter.setSizes([1040, 480])

        root_lay.addWidget(splitter, 1)

        sb = QStatusBar(self)
        self.setStatusBar(sb)

    def _build_main_stage(self) -> QWidget:
        stage = QWidget()
        lay = QVBoxLayout(stage)
        lay.setContentsMargins(0, 0, 4, 0)
        lay.setSpacing(6)

        # 1) Top Model Bar
        top_bar = QFrame()
        top_bar.setObjectName("TopBar")
        top_lay = QHBoxLayout(top_bar)
        top_lay.setContentsMargins(8, 6, 8, 6)
        top_lay.setSpacing(6)

        lbl_m = QLabel("Model")
        lbl_m.setObjectName("MutedLabel")

        self.combo_model = QComboBox()
        self.combo_model.setMinimumWidth(230)
        self.combo_model.setMinimumContentsLength(22)
        self.combo_model.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.combo_model.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

        local_models = self._local_assets.get("models") or []
        for m in local_models:
            self._preset_by_id[m["id"]] = m
            idx = self.combo_model.count()
            self.combo_model.addItem(m["name"], m["id"])
            self.combo_model.setItemData(idx, m["id"], Qt.ItemDataRole.ToolTipRole)
        if local_models:
            self.combo_model.insertSeparator(self.combo_model.count())
            self._has_local_separator = True

        for preset in MODEL_PRESETS:
            self._preset_by_id[preset["id"]] = preset
            self.combo_model.addItem(preset["name"], preset["id"])
        self.combo_model.addItem("Custom HuggingFace Repo ID...", "__custom__")
        self.combo_model.setCurrentIndex(0)
        self.combo_model.currentIndexChanged.connect(self._on_model_preset_changed)

        self.edit_custom_model = QLineEdit()
        self.edit_custom_model.setPlaceholderText("owner/repo-id (e.g. Wan-AI/Wan2.2-TI2V-5B-Diffusers)")
        self.edit_custom_model.setVisible(False)
        self.edit_custom_model.setMinimumWidth(200)

        self.combo_offload = QComboBox()
        self.combo_offload.addItems(["auto", "gpu", "model_cpu", "sequential_cpu"])
        self.combo_offload.setToolTip("VRAM placement / CPU offloading strategy")
        self.combo_offload.setFixedWidth(118)

        self.btn_load = QPushButton("Load")
        self.btn_load.setFixedWidth(64)
        self.btn_load.clicked.connect(self._on_load_clicked)

        self.btn_browse_model = QPushButton("Browse…")
        self.btn_browse_model.setFixedWidth(74)
        self.btn_browse_model.setToolTip("Browse for a local .safetensors or .ckpt model file")
        self.btn_browse_model.clicked.connect(self._on_browse_local_model)

        self.pill_arch = QLabel("Not loaded")
        self.pill_arch.setObjectName("PillArch")

        self.pill_hw = QLabel("GPU")
        self.pill_hw.setObjectName("PillHardware")

        top_lay.addWidget(lbl_m)
        top_lay.addWidget(self.combo_model, 2)
        top_lay.addWidget(self.edit_custom_model, 2)
        top_lay.addWidget(self.combo_offload, 0)
        top_lay.addWidget(self.btn_load, 0)
        top_lay.addWidget(self.btn_browse_model, 0)
        top_lay.addWidget(self.pill_arch, 0)
        top_lay.addWidget(self.pill_hw, 0)
        lay.addWidget(top_bar)

        # 2) Prompt / Word Bar
        prompt_bar = QFrame()
        prompt_bar.setObjectName("PromptBar")
        p_lay = QVBoxLayout(prompt_bar)
        p_lay.setContentsMargins(8, 6, 8, 6)
        p_lay.setSpacing(5)

        p_row = QHBoxLayout()
        p_row.setSpacing(6)

        self.edit_prompt = QLineEdit()
        self.edit_prompt.setPlaceholderText("Enter a word, scene, or video prompt and press Enter...")
        self.edit_prompt.returnPressed.connect(self._on_visualize_clicked)
        self.edit_prompt.textEdited.connect(self._on_prompt_edited)

        self._class_completer_model = QStringListModel(self)
        self._class_completer = QCompleter(self._class_completer_model, self)
        self._class_completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        self._class_completer.setFilterMode(Qt.MatchFlag.MatchContains)

        # Grid segmented toggle
        self.btn_grid_1 = QPushButton("1×1")
        self.btn_grid_2 = QPushButton("2×2")
        self.btn_grid_3 = QPushButton("3×3")
        self._grid_group = QButtonGroup(self)
        self._grid_group.setExclusive(True)
        for i, b in enumerate((self.btn_grid_1, self.btn_grid_2, self.btn_grid_3), start=1):
            b.setObjectName("ToggleBtn")
            b.setCheckable(True)
            b.setFixedWidth(44)
            self._grid_group.addButton(b, i)
        self.btn_grid_1.setChecked(True)
        self._grid_group.idClicked.connect(self._on_grid_toggled)

        self.btn_visualize = QPushButton("▶ Visualize")
        self.btn_visualize.setObjectName("PrimaryBtn")
        self.btn_visualize.setMinimumWidth(104)
        self.btn_visualize.clicked.connect(self._on_visualize_clicked)

        self.btn_ab = QPushButton("A/B Compare")
        self.btn_ab.setObjectName("TealBtn")
        self.btn_ab.setToolTip("Run identical seed twice: Base Model (left) vs Negative LoRA + X-Ray Sculpted (right)")
        self.btn_ab.clicked.connect(self._on_ab_compare_clicked)

        self.btn_next_seeds = QPushButton("Next Seeds ↻")
        self.btn_next_seeds.setToolTip("Advance seed by grid size and immediately survey the next batch")
        self.btn_next_seeds.clicked.connect(self._on_next_seeds_clicked)

        p_row.addWidget(self.edit_prompt, 1)
        p_row.addWidget(self.btn_grid_1)
        p_row.addWidget(self.btn_grid_2)
        p_row.addWidget(self.btn_grid_3)
        p_row.addWidget(self.btn_visualize)
        p_row.addWidget(self.btn_next_seeds)
        p_row.addWidget(self.btn_ab)
        p_lay.addLayout(p_row)

        # Quick Word Chips Row
        self._chips_layout = QHBoxLayout()
        self._chips_layout.setContentsMargins(0, 0, 0, 0)
        self._chips_layout.setSpacing(5)
        self._populate_quick_chips(TEXT_QUICK_CHIPS)
        p_lay.addLayout(self._chips_layout)
        lay.addWidget(prompt_bar)

        # 3) Main Image & Video Viewport
        self.viewport = TileGridViewport()
        self.viewport.save_png_requested.connect(self._save_tile_png)
        self.viewport.export_mp4_requested.connect(lambda idx: self._export_tile_video(idx, "mp4"))
        self.viewport.export_gif_requested.connect(lambda idx: self._export_tile_video(idx, "gif"))
        self.viewport.use_as_input_requested.connect(self._use_tile_as_input)
        lay.addWidget(self.viewport, 1)

        # 3b) Video Playback + Tile Action Strip
        self.video_bar = QFrame()
        self.video_bar.setObjectName("ControlBar")
        vb_lay = QHBoxLayout(self.video_bar)
        vb_lay.setContentsMargins(8, 4, 8, 4)
        vb_lay.setSpacing(6)

        self.btn_vid_play = QPushButton("▶ Play")
        self.btn_vid_play.setFixedWidth(74)
        self.btn_vid_play.clicked.connect(self._toggle_video_playback)

        self.slider_vid_frame = QSlider(Qt.Orientation.Horizontal)
        self.slider_vid_frame.setRange(0, 0)
        self.slider_vid_frame.valueChanged.connect(self._on_video_frame_scrubbed)

        self.lbl_vid_frame = QLabel("Frame 0/0")
        self.lbl_vid_frame.setObjectName("MutedLabel")
        self.lbl_vid_frame.setFixedWidth(78)

        lbl_fps = QLabel("FPS")
        lbl_fps.setObjectName("MutedLabel")
        self.spin_play_fps = QSpinBox()
        self.spin_play_fps.setRange(4, 60)
        self.spin_play_fps.setValue(16)
        self.spin_play_fps.setFixedWidth(58)
        self.spin_play_fps.valueChanged.connect(self._on_play_fps_changed)

        self.btn_export_mp4 = QPushButton("Export MP4")
        self.btn_export_mp4.clicked.connect(lambda: self._export_tile_video(self.viewport.selected_index, "mp4"))

        self.btn_export_gif = QPushButton("Export GIF")
        self.btn_export_gif.clicked.connect(lambda: self._export_tile_video(self.viewport.selected_index, "gif"))

        vb_lay.addWidget(self.btn_vid_play)
        vb_lay.addWidget(self.slider_vid_frame, 1)
        vb_lay.addWidget(self.lbl_vid_frame)
        vb_lay.addWidget(lbl_fps)
        vb_lay.addWidget(self.spin_play_fps)
        vb_lay.addWidget(self.btn_export_mp4)
        vb_lay.addWidget(self.btn_export_gif)
        self.video_bar.setVisible(False)
        lay.addWidget(self.video_bar)

        # 3c) Spatial Cross-Attention Overlay Bar + Quick Tile Actions
        attn_bar = QFrame()
        attn_bar.setObjectName("ControlBar")
        ab_lay = QHBoxLayout(attn_bar)
        ab_lay.setContentsMargins(8, 4, 8, 4)
        ab_lay.setSpacing(6)

        lbl_att = QLabel("Attn Overlay:")
        lbl_att.setObjectName("MutedLabel")

        self.attn_scroll = QScrollArea()
        self.attn_scroll.setWidgetResizable(True)
        self.attn_scroll.setFixedHeight(30)
        self.attn_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.attn_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._attn_container = QWidget()
        self._attn_chips_lay = QHBoxLayout(self._attn_container)
        self._attn_chips_lay.setContentsMargins(0, 1, 0, 1)
        self._attn_chips_lay.setSpacing(4)
        self._attn_chips_lay.addWidget(QLabel("Run a prompt to inspect word heatmaps"))
        self._attn_chips_lay.addStretch(1)
        self.attn_scroll.setWidget(self._attn_container)

        lbl_op = QLabel("Opacity")
        lbl_op.setObjectName("MutedLabel")
        self.slider_attn_opacity = QSlider(Qt.Orientation.Horizontal)
        self.slider_attn_opacity.setRange(15, 100)
        self.slider_attn_opacity.setValue(65)
        self.slider_attn_opacity.setFixedWidth(74)
        self.slider_attn_opacity.valueChanged.connect(self._on_attn_opacity_changed)

        btn_tile_png = QPushButton("Save PNG")
        btn_tile_png.clicked.connect(lambda: self._save_tile_png(self.viewport.selected_index))
        btn_tile_inp = QPushButton("→ Input")
        btn_tile_inp.setToolTip("Use selected tile as Input / First-Frame image in Tab 3")
        btn_tile_inp.clicked.connect(lambda: self._use_tile_as_input(self.viewport.selected_index))

        self.btn_exit_ab = QPushButton("Exit A/B")
        self.btn_exit_ab.setVisible(False)
        self.btn_exit_ab.clicked.connect(self._exit_ab_mode)

        ab_lay.addWidget(lbl_att)
        ab_lay.addWidget(self.attn_scroll, 1)
        ab_lay.addWidget(lbl_op)
        ab_lay.addWidget(self.slider_attn_opacity)
        ab_lay.addWidget(btn_tile_png)
        ab_lay.addWidget(btn_tile_inp)
        ab_lay.addWidget(self.btn_exit_ab)
        lay.addWidget(attn_bar)

        # 4) Bottom Step Timeline & Quick Controls Bar
        ctrl_bar = QFrame()
        ctrl_bar.setObjectName("ControlBar")
        c_lay = QVBoxLayout(ctrl_bar)
        c_lay.setContentsMargins(8, 6, 8, 6)
        c_lay.setSpacing(6)

        # Timeline Row
        tl_row = QHBoxLayout()
        tl_row.setSpacing(8)

        self.btn_replay = QPushButton("▶ Replay")
        self.btn_replay.setFixedWidth(84)
        self.btn_replay.clicked.connect(self._toggle_replay)

        self.slider_step = QSlider(Qt.Orientation.Horizontal)
        self.slider_step.setRange(0, 0)
        self.slider_step.valueChanged.connect(self._on_step_scrubbed)

        self.lbl_step_info = QLabel("Step 0/0 · idle")
        self.lbl_step_info.setObjectName("MutedLabel")
        self.lbl_step_info.setMinimumWidth(190)
        self.lbl_step_info.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        tl_row.addWidget(self.btn_replay)
        tl_row.addWidget(self.slider_step, 1)
        tl_row.addWidget(self.lbl_step_info)
        c_lay.addLayout(tl_row)

        # Quick Controls Row
        qc_row = QHBoxLayout()
        qc_row.setSpacing(6)

        self.btn_stage_x0 = QPushButton("x₀ Mental Image")
        self.btn_stage_xt = QPushButton("xₜ Noise→Image")
        self._stage_group = QButtonGroup(self)
        self._stage_group.setExclusive(True)
        for b in (self.btn_stage_x0, self.btn_stage_xt):
            b.setObjectName("ToggleBtn")
            b.setCheckable(True)
            self._stage_group.addButton(b)
        self.btn_stage_x0.setChecked(True)

        self.combo_decoder = QComboBox()
        self.combo_decoder.addItem("TAESD", "taesd")
        self.combo_decoder.addItem("Latent RGB", "latent_rgb")
        self.combo_decoder.addItem("Full VAE", "vae")
        self.combo_decoder.setFixedWidth(104)

        self.spin_steps = QSpinBox()
        self.spin_steps.setRange(1, 80)
        self.spin_steps.setValue(20)
        self.spin_steps.setPrefix("Steps ")
        self.spin_steps.setFixedWidth(88)

        self.spin_cfg = QDoubleSpinBox()
        self.spin_cfg.setRange(0.0, 20.0)
        self.spin_cfg.setSingleStep(0.5)
        self.spin_cfg.setDecimals(1)
        self.spin_cfg.setValue(5.0)
        self.spin_cfg.setPrefix("CFG ")
        self.spin_cfg.setFixedWidth(84)

        self.spin_seed = QSpinBox()
        self.spin_seed.setRange(-1, 2147483647)
        self.spin_seed.setValue(-1)
        self.spin_seed.setSpecialValueText("Seed: Random")
        self.spin_seed.setPrefix("Seed ")
        self.spin_seed.setFixedWidth(116)

        btn_dice = QPushButton("🎲")
        btn_dice.setFixedWidth(32)
        btn_dice.setToolTip("Set random seed (right-click or set -1 for auto-random)")
        btn_dice.clicked.connect(lambda: self.spin_seed.setValue(random.randint(0, 999999)))

        self.spin_delay = QSpinBox()
        self.spin_delay.setRange(0, 2000)
        self.spin_delay.setSingleStep(50)
        self.spin_delay.setValue(0)
        self.spin_delay.setPrefix("Slow ")
        self.spin_delay.setSuffix("ms")
        self.spin_delay.setFixedWidth(98)

        qc_row.addWidget(self.btn_stage_x0)
        qc_row.addWidget(self.btn_stage_xt)
        qc_row.addWidget(self.combo_decoder)
        qc_row.addWidget(self.spin_steps)
        qc_row.addWidget(self.spin_cfg)
        qc_row.addWidget(self.spin_seed)
        qc_row.addWidget(btn_dice)
        qc_row.addWidget(self.spin_delay)
        qc_row.addStretch(1)
        c_lay.addLayout(qc_row)
        lay.addWidget(ctrl_bar)

        return stage

    def _build_studio_dock(self) -> QWidget:
        dock = QWidget()
        dock.setMinimumWidth(380)
        lay = QVBoxLayout(dock)
        lay.setContentsMargins(4, 0, 0, 0)
        lay.setSpacing(4)

        tabs = QTabWidget()
        tabs.addTab(self._build_tab_xray(), "Brain X-Ray")
        tabs.addTab(self._build_tab_model_dictionary(), "Model Dictionary")
        tabs.addTab(self._build_tab_negative_lora(), "Negative LoRA")
        tabs.addTab(self._build_tab_inputs_video(), "Inputs && Video")
        self.studio_tabs = tabs
        lay.addWidget(tabs, 1)
        return dock

    # --- Tab 1: Brain X-Ray ---

    def _build_tab_xray(self) -> QWidget:
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(7)

        # Search controls
        form = QGridLayout()
        form.setSpacing(5)

        self.edit_xray_word = QLineEdit()
        self.edit_xray_word.setPlaceholderText("Concept to search (e.g. watermark, green, hat)")
        self.edit_xray_word.returnPressed.connect(self._on_scan_xray_clicked)

        self.edit_xray_base = QLineEdit()
        self.edit_xray_base.setPlaceholderText("Baseline word (blank = neutral/empty)")

        self.btn_xray_scan = QPushButton("Scan Model")
        self.btn_xray_scan.setObjectName("PrimaryBtn")
        self.btn_xray_scan.clicked.connect(self._on_scan_xray_clicked)

        form.addWidget(QLabel("Concept"), 0, 0)
        form.addWidget(self.edit_xray_word, 0, 1)
        form.addWidget(self.btn_xray_scan, 0, 2)
        form.addWidget(QLabel("Baseline"), 1, 0)
        form.addWidget(self.edit_xray_base, 1, 1, 1, 2)
        lay.addLayout(form)

        # Legend
        leg_row = QHBoxLayout()
        leg_row.setSpacing(6)
        l_low = QLabel("0.0")
        l_low.setObjectName("MutedLabel")
        l_hi = QLabel("1.0")
        l_hi.setObjectName("MutedLabel")
        l_hint = QLabel("L-drag: Shrink · R-drag: Restore")
        l_hint.setObjectName("MutedLabel")
        leg_row.addWidget(l_low)
        leg_row.addWidget(InfernoLegendBar(), 1)
        leg_row.addWidget(l_hi)
        leg_row.addWidget(l_hint)
        lay.addLayout(leg_row)

        # Heatmap inside ScrollArea
        self.xray_scroll = QScrollArea()
        self.xray_scroll.setWidgetResizable(True)
        self.xray_scroll.setFrameShape(QFrame.Shape.StyledPanel)
        self.xray_heatmap = XRayHeatmapWidget()
        self.xray_heatmap.cell_sculpted.connect(self._on_heatmap_cell_sculpted)
        self.xray_scroll.setWidget(self.xray_heatmap)
        lay.addWidget(self.xray_scroll, 1)

        # Sculpting controls below heatmap
        sculpt_box = QGroupBox("Strictly-Negative Region Sculptor")
        sb = QVBoxLayout(sculpt_box)
        sb.setSpacing(6)

        row_brush = QHBoxLayout()
        self.lbl_brush_scale = QLabel("Brush Target Scale: 0.20")
        self.slider_brush_scale = QSlider(Qt.Orientation.Horizontal)
        self.slider_brush_scale.setRange(0, 100)
        self.slider_brush_scale.setValue(20)
        self.slider_brush_scale.valueChanged.connect(self._on_brush_scale_changed)
        row_brush.addWidget(self.lbl_brush_scale)
        row_brush.addWidget(self.slider_brush_scale, 1)
        sb.addLayout(row_brush)

        row_mode = QHBoxLayout()
        self.combo_dampen_mode = QComboBox()
        self.combo_dampen_mode.addItem("Smooth to Neighbors", "neighbors")
        self.combo_dampen_mode.addItem("Zero", "zero")
        self.combo_dampen_mode.currentIndexChanged.connect(self._on_dampen_settings_changed)

        self.chk_dampen_enabled = QCheckBox("Enable Region Dampening")
        self.chk_dampen_enabled.setChecked(True)
        self.chk_dampen_enabled.toggled.connect(self._on_dampen_settings_changed)

        row_mode.addWidget(self.combo_dampen_mode, 1)
        row_mode.addWidget(self.chk_dampen_enabled)
        sb.addLayout(row_mode)

        row_auto = QHBoxLayout()
        self.spin_auto_pct = QSpinBox()
        self.spin_auto_pct.setRange(5, 50)
        self.spin_auto_pct.setValue(12)
        self.spin_auto_pct.setPrefix("Top ")
        self.spin_auto_pct.setSuffix("%")
        self.spin_auto_pct.setFixedWidth(84)

        btn_auto_shrink = QPushButton("Auto-Shrink Top %")
        btn_auto_shrink.setObjectName("TealBtn")
        btn_auto_shrink.clicked.connect(self._on_auto_shrink_clicked)

        btn_reset_regions = QPushButton("Reset All Regions")
        btn_reset_regions.clicked.connect(self._on_reset_regions_clicked)

        row_auto.addWidget(self.spin_auto_pct)
        row_auto.addWidget(btn_auto_shrink, 1)
        row_auto.addWidget(btn_reset_regions)
        sb.addLayout(row_auto)

        self.lbl_shrunk_summary = QLabel("0 heads shrunk")
        self.lbl_shrunk_summary.setObjectName("MutedLabel")
        sb.addWidget(self.lbl_shrunk_summary)
        lay.addWidget(sculpt_box)

        # Top 6 hottest regions list
        lbl_top = QLabel("Top 6 Hottest Regions (click to shrink)")
        lbl_top.setObjectName("SectionTitle")
        lay.addWidget(lbl_top)

        self.list_top_regions = QListWidget()
        self.list_top_regions.setMaximumHeight(112)
        self.list_top_regions.itemClicked.connect(self._on_top_region_clicked)
        lay.addWidget(self.list_top_regions)

        return tab

    # --- Tab 2: Model Dictionary (Reverse Lens) ---

    def _build_tab_model_dictionary(self) -> QWidget:
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(7)

        intro = QLabel(
            "Reverse-maps internal attention weights (SVD of K/V) back into the model's own words — "
            "no prompt needed. Carve out unwanted axes or shrink heads progressively."
        )
        intro.setObjectName("MutedLabel")
        intro.setWordWrap(True)
        lay.addWidget(intro)

        top_row = QHBoxLayout()
        top_row.setSpacing(6)
        self.combo_dict_mode = QComboBox()
        self.combo_dict_mode.addItem("Concept Atlas (Text Space)", "concept_atlas")
        self.combo_dict_mode.addItem("Native Token Vocab (Raw Tokens)", "raw_vocab")

        self.btn_dict_decode = QPushButton("Decode Model")
        self.btn_dict_decode.setObjectName("PrimaryBtn")
        self.btn_dict_decode.clicked.connect(self._on_decode_dict_clicked)
        top_row.addWidget(self.combo_dict_mode, 1)
        top_row.addWidget(self.btn_dict_decode)
        lay.addLayout(top_row)

        self.edit_dict_filter = QLineEdit()
        self.edit_dict_filter.setPlaceholderText("Filter heads or words (e.g. text, green, B12, watermark)...")
        self.edit_dict_filter.textChanged.connect(self._refresh_dict_list)
        lay.addWidget(self.edit_dict_filter)

        self.lbl_dict_meta = QLabel("Not decoded yet — load a model and click Decode Model.")
        self.lbl_dict_meta.setObjectName("MutedLabel")
        lay.addWidget(self.lbl_dict_meta)

        self.list_dict_heads = QListWidget()
        self.list_dict_heads.setMinimumHeight(175)
        self.list_dict_heads.currentRowChanged.connect(self._on_dict_head_selected)
        lay.addWidget(self.list_dict_heads, 1)

        detail_box = QGroupBox("Selected Head — Top 3 Weight Axes")
        d_lay = QVBoxLayout(detail_box)
        d_lay.setSpacing(6)

        hdr_row = QHBoxLayout()
        self.lbl_dict_selected = QLabel("Select a head above to inspect & carve its SVD axes.")
        self.lbl_dict_selected.setWordWrap(True)
        self.btn_dict_shrink_head = QPushButton("Shrink Head")
        self.btn_dict_shrink_head.setEnabled(False)
        self.btn_dict_shrink_head.clicked.connect(self._on_dict_shrink_head_clicked)
        hdr_row.addWidget(self.lbl_dict_selected, 1)
        hdr_row.addWidget(self.btn_dict_shrink_head)
        d_lay.addLayout(hdr_row)

        self._dict_axis_widgets: list[dict[str, Any]] = []
        for ai in range(3):
            card = QFrame()
            card.setObjectName("ControlBar")
            cl = QVBoxLayout(card)
            cl.setContentsMargins(6, 5, 6, 5)
            cl.setSpacing(3)

            lbl_ax = QLabel(f"Axis {ai + 1}: —")
            lbl_ax.setWordWrap(True)
            btn_row = QHBoxLayout()
            btn_row.setSpacing(5)
            btn_raw = QPushButton("Carve Raw Axis (-)")
            btn_raw.setObjectName("TealBtn")
            btn_raw.setEnabled(False)
            btn_raw.clicked.connect(lambda _c=False, idx=ai: self._on_dict_carve_axis(idx))
            btn_words = QPushButton("Carve +Pole Words (-)")
            btn_words.setEnabled(False)
            btn_words.clicked.connect(lambda _c=False, idx=ai: self._on_dict_carve_words(idx))
            btn_row.addWidget(btn_raw, 1)
            btn_row.addWidget(btn_words, 1)

            cl.addWidget(lbl_ax)
            cl.addLayout(btn_row)
            d_lay.addWidget(card)
            self._dict_axis_widgets.append(
                {"card": card, "label": lbl_ax, "btn_raw": btn_raw, "btn_words": btn_words}
            )

        lay.addWidget(detail_box)
        return tab

    # --- Tab 3: Negative LoRA Sculptor ---

    def _build_tab_negative_lora(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        content = QWidget()
        lay = QVBoxLayout(content)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(8)

        # Rule Builder
        builder = QGroupBox("Closed-Form UCE Negative Concept LoRA")
        g = QGridLayout(builder)
        g.setSpacing(6)

        self.edit_lora_erase = QLineEdit()
        self.edit_lora_erase.setPlaceholderText("e.g. watermark, text  or  green")

        self.edit_lora_target = QLineEdit()
        self.edit_lora_target.setPlaceholderText("Optional neighbor concept (blank = neutral erasure)")

        self.edit_lora_preserve = QLineEdit()
        self.edit_lora_preserve.setPlaceholderText("Optional concepts to lock in place (comma-separated)")

        self.combo_lora_layers = QComboBox()
        self.combo_lora_layers.addItem("All Cross-Attn Layers", "all")
        self.combo_lora_layers.addItem("Top-K Hot X-Ray Layers", "top_k")
        self.combo_lora_layers.addItem("Only Shrunk X-Ray Layers", "shrunk")
        self.combo_lora_layers.currentIndexChanged.connect(self._on_lora_target_mode_changed)

        self.spin_lora_topk = QSpinBox()
        self.spin_lora_topk.setRange(1, 64)
        self.spin_lora_topk.setValue(8)
        self.spin_lora_topk.setPrefix("K=")
        self.spin_lora_topk.setEnabled(False)
        self.spin_lora_topk.setFixedWidth(68)

        self.spin_lora_strength = QDoubleSpinBox()
        self.spin_lora_strength.setRange(0.0, 1.5)
        self.spin_lora_strength.setSingleStep(0.1)
        self.spin_lora_strength.setDecimals(2)
        self.spin_lora_strength.setValue(1.0)

        self.spin_lora_rank = QSpinBox()
        self.spin_lora_rank.setRange(4, 32)
        self.spin_lora_rank.setValue(8)

        self.btn_add_lora = QPushButton("Add & Build Negative LoRA")
        self.btn_add_lora.setObjectName("PrimaryBtn")
        self.btn_add_lora.clicked.connect(self._on_add_lora_rule_clicked)

        g.addWidget(QLabel("Erase / Suppress"), 0, 0)
        g.addWidget(self.edit_lora_erase, 0, 1, 1, 2)

        g.addWidget(QLabel("Smooth Toward"), 1, 0)
        g.addWidget(self.edit_lora_target, 1, 1, 1, 2)

        g.addWidget(QLabel("Preserve"), 2, 0)
        g.addWidget(self.edit_lora_preserve, 2, 1, 1, 2)

        g.addWidget(QLabel("Target Layers"), 3, 0)
        g.addWidget(self.combo_lora_layers, 3, 1)
        g.addWidget(self.spin_lora_topk, 3, 2)

        sr_row = QHBoxLayout()
        sr_row.addWidget(QLabel("Strength"))
        sr_row.addWidget(self.spin_lora_strength, 1)
        sr_row.addWidget(QLabel("Rank"))
        sr_row.addWidget(self.spin_lora_rank, 1)
        g.addLayout(sr_row, 4, 0, 1, 3)

        g.addWidget(self.btn_add_lora, 5, 0, 1, 3)
        lay.addWidget(builder)

        # Active Rules List
        rules_hdr = QHBoxLayout()
        lbl_rules = QLabel("Active Suppression Rules")
        lbl_rules.setObjectName("SectionTitle")
        self.btn_undo_lora = QPushButton("Undo Last Carve")
        self.btn_undo_lora.setToolTip("Pop the most recent negative rule and rebuild the LoRA")
        self.btn_undo_lora.clicked.connect(self._on_undo_lora_clicked)
        rules_hdr.addWidget(lbl_rules)
        rules_hdr.addStretch(1)
        rules_hdr.addWidget(self.btn_undo_lora)
        lay.addLayout(rules_hdr)

        self.lbl_sculpt_summary = QLabel("0 negative rules · 0 shrunk heads")
        self.lbl_sculpt_summary.setObjectName("MutedLabel")
        lay.addWidget(self.lbl_sculpt_summary)

        self.list_lora_rules = QListWidget()
        self.list_lora_rules.setMinimumHeight(140)
        lay.addWidget(self.list_lora_rules, 1)

        # Global LoRA Controls
        glob_box = QGroupBox("Global Negative LoRA Output")
        gl = QVBoxLayout(glob_box)
        gl.setSpacing(6)

        row_en = QHBoxLayout()
        self.chk_lora_active = QCheckBox("Negative LoRA Active")
        self.chk_lora_active.setChecked(True)
        self.chk_lora_active.toggled.connect(self._on_global_lora_changed)

        self.lbl_lora_status = QLabel("0 modules active")
        self.lbl_lora_status.setObjectName("MutedLabel")
        self.lbl_lora_status.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        row_en.addWidget(self.chk_lora_active)
        row_en.addWidget(self.lbl_lora_status, 1)
        gl.addLayout(row_en)

        row_sc = QHBoxLayout()
        self.lbl_lora_scale = QLabel("Global Scale: 1.00")
        self.slider_lora_scale = QSlider(Qt.Orientation.Horizontal)
        self.slider_lora_scale.setRange(0, 150)
        self.slider_lora_scale.setValue(100)
        self.slider_lora_scale.valueChanged.connect(self._on_global_lora_changed)
        row_sc.addWidget(self.lbl_lora_scale)
        row_sc.addWidget(self.slider_lora_scale, 1)
        gl.addLayout(row_sc)

        self.chk_bake_dampen = QCheckBox("Bake X-Ray Head Dampening into Exported .safetensors")
        self.chk_bake_dampen.setChecked(True)
        gl.addWidget(self.chk_bake_dampen)

        row_io = QHBoxLayout()
        self.btn_save_lora = QPushButton("Save .safetensors LoRA")
        self.btn_save_lora.setObjectName("TealBtn")
        self.btn_save_lora.clicked.connect(self._on_save_lora_clicked)

        self.btn_load_lora = QPushButton("Load .safetensors LoRA")
        self.btn_load_lora.clicked.connect(self._on_load_lora_clicked)

        row_io.addWidget(self.btn_save_lora, 1)
        row_io.addWidget(self.btn_load_lora, 1)
        gl.addLayout(row_io)
        lay.addWidget(glob_box)

        scroll.setWidget(content)
        return scroll

    # --- Tab 3: Inputs & Video ---

    def _build_tab_inputs_video(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        content = QWidget()
        lay = QVBoxLayout(content)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(8)

        # Local Components (Cosmos / Krea 2 / DiT)
        local_box = QGroupBox("Local Components (Cosmos / Krea 2 / DiT)")
        lg = QGridLayout(local_box)
        lg.setSpacing(6)

        self.combo_text_encoder = QComboBox()
        self.combo_text_encoder.setMinimumContentsLength(16)
        self.combo_text_encoder.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.combo_text_encoder.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.combo_text_encoder.addItem("Auto (match model)", None)
        for enc in self._local_assets.get("text_encoders") or []:
            idx = self.combo_text_encoder.count()
            self.combo_text_encoder.addItem(enc["name"], enc["path"])
            self.combo_text_encoder.setItemData(idx, enc["path"], Qt.ItemDataRole.ToolTipRole)
        self.combo_text_encoder.currentIndexChanged.connect(lambda _=0: self._update_local_components_info())

        self.btn_browse_text_encoder = QPushButton("...")
        self.btn_browse_text_encoder.setFixedWidth(30)
        self.btn_browse_text_encoder.setToolTip("Browse for local text encoder (.safetensors / .pt / .bin / .gguf)")
        self.btn_browse_text_encoder.clicked.connect(self._on_browse_text_encoder)

        self.combo_vae = QComboBox()
        self.combo_vae.setMinimumContentsLength(16)
        self.combo_vae.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.combo_vae.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.combo_vae.addItem("Auto (match model)", None)
        for vae in self._local_assets.get("vaes") or []:
            idx = self.combo_vae.count()
            self.combo_vae.addItem(vae["name"], vae["path"])
            self.combo_vae.setItemData(idx, vae["path"], Qt.ItemDataRole.ToolTipRole)
        self.combo_vae.currentIndexChanged.connect(lambda _=0: self._update_local_components_info())

        self.btn_browse_vae = QPushButton("...")
        self.btn_browse_vae.setFixedWidth(30)
        self.btn_browse_vae.setToolTip("Browse for local VAE (.safetensors / .pt / .bin)")
        self.btn_browse_vae.clicked.connect(self._on_browse_vae)

        self.lbl_local_components_info = QLabel("Auto")
        self.lbl_local_components_info.setObjectName("MutedLabel")
        self.lbl_local_components_info.setWordWrap(True)

        lg.addWidget(QLabel("Text Encoder"), 0, 0)
        lg.addWidget(self.combo_text_encoder, 0, 1)
        lg.addWidget(self.btn_browse_text_encoder, 0, 2)

        lg.addWidget(QLabel("VAE"), 1, 0)
        lg.addWidget(self.combo_vae, 1, 1)
        lg.addWidget(self.btn_browse_vae, 1, 2)

        lg.addWidget(self.lbl_local_components_info, 2, 0, 1, 3)
        lg.setColumnStretch(1, 1)
        lay.addWidget(local_box)

        # Reference / First-Frame + Interactive Mask Painter
        ref_box = QGroupBox("Reference / First-Frame Image & Inpaint Mask")
        rl = QVBoxLayout(ref_box)
        rl.setSpacing(6)

        row_ref_btns = QHBoxLayout()
        btn_ref_browse = QPushButton("Browse...")
        btn_ref_browse.clicked.connect(self._on_browse_input_image)
        btn_ref_clear = QPushButton("Clear")
        btn_ref_clear.clicked.connect(lambda: self.mask_canvas.set_image(None))

        self.btn_paint_mask = QPushButton("Paint Mask")
        self.btn_paint_mask.setObjectName("ToggleBtn")
        self.btn_paint_mask.setCheckable(True)
        self.btn_paint_mask.toggled.connect(self._on_paint_mask_toggled)

        btn_clear_mask = QPushButton("Clear Mask")
        btn_clear_mask.clicked.connect(lambda: self.mask_canvas.clear_mask())

        row_ref_btns.addWidget(btn_ref_browse)
        row_ref_btns.addWidget(btn_ref_clear)
        row_ref_btns.addWidget(self.btn_paint_mask)
        row_ref_btns.addWidget(btn_clear_mask)
        rl.addLayout(row_ref_btns)

        self.mask_canvas = MaskCanvasWidget()
        rl.addWidget(self.mask_canvas)

        row_brush = QHBoxLayout()
        self.lbl_mask_brush = QLabel("Mask Brush: 24px")
        self.lbl_mask_brush.setObjectName("MutedLabel")
        self.slider_mask_brush = QSlider(Qt.Orientation.Horizontal)
        self.slider_mask_brush.setRange(4, 80)
        self.slider_mask_brush.setValue(24)
        self.slider_mask_brush.valueChanged.connect(self._on_mask_brush_changed)
        row_brush.addWidget(self.lbl_mask_brush)
        row_brush.addWidget(self.slider_mask_brush, 1)
        rl.addLayout(row_brush)

        row_str = QHBoxLayout()
        self.lbl_strength = QLabel("Strength: 0.75")
        self.slider_strength = QSlider(Qt.Orientation.Horizontal)
        self.slider_strength.setRange(5, 100)
        self.slider_strength.setValue(75)
        self.slider_strength.valueChanged.connect(
            lambda v: self.lbl_strength.setText(f"Strength: {v / 100.0:.2f}")
        )
        row_str.addWidget(self.lbl_strength)
        row_str.addWidget(self.slider_strength, 1)
        rl.addLayout(row_str)
        lay.addWidget(ref_box)

        # Control Image
        ctrl_box = QGroupBox("Control Image (ControlNet / Depth / Canny)")
        cl = QVBoxLayout(ctrl_box)
        cl.setSpacing(6)

        row_ctrl = QHBoxLayout()
        btn_ctrl_browse = QPushButton("Browse...")
        btn_ctrl_browse.clicked.connect(self._on_browse_control_image)
        btn_ctrl_clear = QPushButton("Clear")
        btn_ctrl_clear.clicked.connect(self._on_clear_control_image)
        self.lbl_ctrl_name = QLabel("None")
        self.lbl_ctrl_name.setObjectName("MutedLabel")
        row_ctrl.addWidget(btn_ctrl_browse)
        row_ctrl.addWidget(btn_ctrl_clear)
        row_ctrl.addWidget(self.lbl_ctrl_name, 1)
        cl.addLayout(row_ctrl)

        row_cscale = QHBoxLayout()
        self.lbl_ctrl_scale = QLabel("Control Scale: 0.80")
        self.slider_ctrl_scale = QSlider(Qt.Orientation.Horizontal)
        self.slider_ctrl_scale.setRange(0, 200)
        self.slider_ctrl_scale.setValue(80)
        self.slider_ctrl_scale.valueChanged.connect(
            lambda v: self.lbl_ctrl_scale.setText(f"Control Scale: {v / 100.0:.2f}")
        )
        row_cscale.addWidget(self.lbl_ctrl_scale)
        row_cscale.addWidget(self.slider_ctrl_scale, 1)
        cl.addLayout(row_cscale)
        lay.addWidget(ctrl_box)

        # Video & Resolution Settings
        vid_box = QGroupBox("Video, Resolution & Sampling")
        vg = QGridLayout(vid_box)
        vg.setSpacing(6)

        self.combo_res_preset = QComboBox()
        for label, w, h in RESOLUTION_PRESETS:
            self.combo_res_preset.addItem(label, (w, h))
        self.combo_res_preset.addItem("Custom", None)
        self.combo_res_preset.currentIndexChanged.connect(self._on_res_preset_changed)

        self.spin_width = QSpinBox()
        self.spin_width.setRange(128, 1280)
        self.spin_width.setSingleStep(16)
        self.spin_width.setValue(704)
        self.spin_width.setPrefix("W ")

        self.spin_height = QSpinBox()
        self.spin_height.setRange(128, 1280)
        self.spin_height.setSingleStep(16)
        self.spin_height.setValue(480)
        self.spin_height.setPrefix("H ")

        self.combo_frames = QComboBox()
        for f in FRAME_COUNTS:
            self.combo_frames.addItem(f"{f} frames", f)
        self.combo_frames.setCurrentIndex(2)  # 25 frames

        self.spin_gen_fps = QSpinBox()
        self.spin_gen_fps.setRange(8, 30)
        self.spin_gen_fps.setValue(16)
        self.spin_gen_fps.setSuffix(" fps")
        self.spin_gen_fps.valueChanged.connect(self._on_gen_fps_changed)

        self.combo_scheduler = QComboBox()
        self.combo_scheduler.addItems(["default", "euler_a", "euler", "dpmpp_2m", "ddim"])

        self.combo_variation = QComboBox()
        self.combo_variation.addItem("Parallel Seeds", "seeds")
        self.combo_variation.addItem("Style Lenses", "lenses")

        self.edit_neg_prompt = QLineEdit()
        self.edit_neg_prompt.setPlaceholderText("Negative prompt (e.g. blurry, watermark, low quality)")

        self.edit_extra_kwargs = QPlainTextEdit()
        self.edit_extra_kwargs.setPlaceholderText('Optional extra pipeline kwargs JSON, e.g. {"max_sequence_length": 128}')
        self.edit_extra_kwargs.setMaximumHeight(68)

        vg.addWidget(QLabel("Resolution"), 0, 0)
        vg.addWidget(self.combo_res_preset, 0, 1, 1, 2)

        vg.addWidget(QLabel("W × H"), 1, 0)
        vg.addWidget(self.spin_width, 1, 1)
        vg.addWidget(self.spin_height, 1, 2)

        vg.addWidget(QLabel("Video"), 2, 0)
        vg.addWidget(self.combo_frames, 2, 1)
        vg.addWidget(self.spin_gen_fps, 2, 2)

        vg.addWidget(QLabel("Scheduler"), 3, 0)
        vg.addWidget(self.combo_scheduler, 3, 1, 1, 2)

        vg.addWidget(QLabel("Variation"), 4, 0)
        vg.addWidget(self.combo_variation, 4, 1, 1, 2)

        vg.addWidget(QLabel("Neg Prompt"), 5, 0)
        vg.addWidget(self.edit_neg_prompt, 5, 1, 1, 2)

        vg.addWidget(QLabel("Extra JSON"), 6, 0)
        vg.addWidget(self.edit_extra_kwargs, 6, 1, 1, 2)

        lay.addWidget(vid_box)
        lay.addStretch(1)

        scroll.setWidget(content)
        return scroll

    # ------------------------------------------------------------------
    # Model Presets & Prompt Chips
    # ------------------------------------------------------------------

    def _populate_quick_chips(self, chips: list[str]) -> None:
        while self._chips_layout.count():
            item = self._chips_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()

        lbl = QLabel("Quick:")
        lbl.setObjectName("MutedLabel")
        self._chips_layout.addWidget(lbl)
        for word in chips[:8]:
            btn = QPushButton(word)
            btn.setObjectName("ChipBtn")
            btn.clicked.connect(lambda _=False, w=word: self._trigger_quick_chip(w))
            self._chips_layout.addWidget(btn)
        self._chips_layout.addStretch(1)

    def _trigger_quick_chip(self, word: str) -> None:
        self.edit_prompt.setText(word)
        if not self._busy:
            self._on_visualize_clicked()

    def _on_model_preset_changed(self, idx: int) -> None:
        self._user_changed_model = True
        data = self.combo_model.itemData(idx)
        is_custom = data == "__custom__"
        self.edit_custom_model.setVisible(is_custom)
        if not is_custom and isinstance(data, str) and data in self._preset_by_id:
            self._apply_preset_defaults(self._preset_by_id[data])
        else:
            self._update_local_components_info()

    def _apply_preset_defaults(self, p: dict[str, Any]) -> None:
        self.spin_steps.setValue(int(p.get("default_steps", 20)))
        self.spin_cfg.setValue(float(p.get("default_cfg", 5.0)))

        w = int(p.get("default_width") or p.get("default_size") or 512)
        h = int(p.get("default_height") or p.get("default_size") or 512)
        self._set_resolution(w, h)

        if "default_frames" in p and p["default_frames"]:
            df = int(p["default_frames"])
            best_i = min(range(len(FRAME_COUNTS)), key=lambda i: abs(FRAME_COUNTS[i] - df))
            self.combo_frames.setCurrentIndex(best_i)
        if "default_fps" in p and p["default_fps"]:
            fps = int(p["default_fps"])
            self.spin_gen_fps.setValue(fps)
            self.spin_play_fps.setValue(fps)

        sched = str(p.get("default_scheduler", "default"))
        s_idx = self.combo_scheduler.findText(sched)
        if s_idx >= 0:
            self.combo_scheduler.setCurrentIndex(s_idx)

        if is_video_preset(p):
            self.btn_grid_1.setChecked(True)
            if not self._ab_mode:
                self.viewport.set_grid_mode(1)

        if p.get("input_kind") == "class_labels":
            self.edit_prompt.setPlaceholderText("ImageNet class name or ID (e.g. volcano, coral reef, or 281, 980)...")
            self._populate_quick_chips(CLASS_QUICK_CHIPS)
        elif is_video_preset(p):
            self.edit_prompt.setPlaceholderText("Describe a video scene (optionally load a first frame in Inputs & Video)...")
            self._populate_quick_chips(TEXT_QUICK_CHIPS)
        else:
            self.edit_prompt.setPlaceholderText("Enter a word, scene, or prompt and press Enter...")
            self._populate_quick_chips(TEXT_QUICK_CHIPS)

        self._update_local_components_info()

        desc = p.get("description", "")
        if desc:
            self.statusBar().showMessage(f"{p['name']} — {desc}")

    def _update_local_components_info(self) -> None:
        if not hasattr(self, "lbl_local_components_info"):
            return
        preset = self._current_preset()
        te_override = self._selected_text_encoder_path()
        vae_override = self._selected_vae_path()

        if not preset or not preset.get("is_local"):
            self.lbl_local_components_info.setText(
                "HuggingFace model — uses repo's built-in text encoder + VAE"
            )
            return

        if preset.get("local_kind") == "checkpoint":
            if te_override or vae_override:
                te_name = Path(te_override).name if te_override else "Built-in CLIP"
                vae_name = Path(vae_override).name if vae_override else "Built-in VAE"
                self.lbl_local_components_info.setText(f"Override: {te_name} + {vae_name}")
            else:
                self.lbl_local_components_info.setText("Built-in checkpoint CLIP + VAE")
            return

        te_eff = te_override or preset.get("default_text_encoder")
        vae_eff = vae_override or preset.get("default_vae")
        te_name = Path(te_eff).name if te_eff else "(missing text encoder)"
        vae_name = Path(vae_eff).name if vae_eff else "(missing VAE)"
        prefix = "Override" if (te_override or vae_override) else "Auto"
        self.lbl_local_components_info.setText(f"{prefix}: {te_name} + {vae_name}")

    def _on_browse_local_model(self) -> None:
        if self._busy:
            return
        start_dir = str(Path.home())
        for d in local_backend.LOCAL_MODEL_DIRS:
            if d.is_dir():
                start_dir = str(d)
                break
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Local Model Checkpoint",
            start_dir,
            "Model Files (*.safetensors *.ckpt);;All Files (*)",
        )
        if not path:
            return
        te_files = (
            [Path(e["path"]) for e in (self._local_assets.get("text_encoders") or [])]
            if self._assets_loaded
            else None
        )
        vae_files = (
            [Path(v["path"]) for v in (self._local_assets.get("vaes") or [])]
            if self._assets_loaded
            else None
        )
        meta = local_backend.classify_local_model(Path(path), text_encoder_files=te_files, vae_files=vae_files)
        self._user_changed_model = True
        self._manual_models[meta["id"]] = meta
        self._preset_by_id[meta["id"]] = meta
        existing = self.combo_model.findData(meta["id"])
        if existing >= 0:
            self.combo_model.setCurrentIndex(existing)
            self._apply_preset_defaults(meta)
        else:
            self.combo_model.blockSignals(True)
            self.combo_model.insertItem(0, meta["name"], meta["id"])
            self.combo_model.setItemData(0, meta["id"], Qt.ItemDataRole.ToolTipRole)
            if not self._has_local_separator:
                self.combo_model.insertSeparator(1)
                self._has_local_separator = True
            self.combo_model.setCurrentIndex(0)
            self.combo_model.blockSignals(False)
            self._on_model_preset_changed(0)
        self.statusBar().showMessage(f"Selected local model: {meta['name']} ({Path(path).name})")

    def _on_browse_text_encoder(self) -> None:
        start_dir = str(Path.home())
        for d in local_backend.LOCAL_TEXT_ENCODER_DIRS:
            if d.is_dir():
                start_dir = str(d)
                break
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Local Text Encoder",
            start_dir,
            "Text Encoders (*.safetensors *.pt *.bin *.gguf);;All Files (*)",
        )
        if not path:
            return
        existing = self.combo_text_encoder.findData(path)
        if existing >= 0:
            self.combo_text_encoder.setCurrentIndex(existing)
        else:
            idx = self.combo_text_encoder.count()
            self.combo_text_encoder.addItem(Path(path).name, path)
            self.combo_text_encoder.setItemData(idx, path, Qt.ItemDataRole.ToolTipRole)
            self.combo_text_encoder.setCurrentIndex(idx)
        self._update_local_components_info()

    def _on_browse_vae(self) -> None:
        start_dir = str(Path.home())
        for d in local_backend.LOCAL_VAE_DIRS:
            if d.is_dir():
                start_dir = str(d)
                break
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Local VAE",
            start_dir,
            "VAE Files (*.safetensors *.pt *.bin);;All Files (*)",
        )
        if not path:
            return
        existing = self.combo_vae.findData(path)
        if existing >= 0:
            self.combo_vae.setCurrentIndex(existing)
        else:
            idx = self.combo_vae.count()
            self.combo_vae.addItem(Path(path).name, path)
            self.combo_vae.setItemData(idx, path, Qt.ItemDataRole.ToolTipRole)
            self.combo_vae.setCurrentIndex(idx)
        self._update_local_components_info()

    def _set_resolution(self, w: int, h: int) -> None:
        self.spin_width.blockSignals(True)
        self.spin_height.blockSignals(True)
        self.spin_width.setValue(w)
        self.spin_height.setValue(h)
        self.spin_width.blockSignals(False)
        self.spin_height.blockSignals(False)

        matched = False
        for i, (_, pw, ph) in enumerate(RESOLUTION_PRESETS):
            if pw == w and ph == h:
                self.combo_res_preset.blockSignals(True)
                self.combo_res_preset.setCurrentIndex(i)
                self.combo_res_preset.blockSignals(False)
                matched = True
                break
        if not matched:
            self.combo_res_preset.blockSignals(True)
            self.combo_res_preset.setCurrentIndex(self.combo_res_preset.count() - 1)
            self.combo_res_preset.blockSignals(False)

    def _on_res_preset_changed(self, idx: int) -> None:
        data = self.combo_res_preset.itemData(idx)
        if isinstance(data, tuple) and len(data) == 2:
            self.spin_width.setValue(data[0])
            self.spin_height.setValue(data[1])

    def _on_grid_toggled(self, grid_id: int) -> None:
        if not self._ab_mode:
            self.viewport.set_grid_mode(grid_id)

    def _on_prompt_edited(self, text: str) -> None:
        caps = self.engine.capabilities or {}
        if caps.get("supports_class_labels") and not caps.get("supports_prompt"):
            matches = self.engine.search_class_labels(text, limit=24)
            self._class_completer_model.setStringList([m["name"] for m in matches])
            if self.edit_prompt.completer() is not self._class_completer:
                self.edit_prompt.setCompleter(self._class_completer)
        else:
            if self.edit_prompt.completer() is not None:
                self.edit_prompt.setCompleter(None)

    def _refresh_status_pills(self, status: dict[str, Any] | None) -> None:
        if not isinstance(status, dict):
            return
        dev_name = str(status.get("device_name") or "CPU")
        rocm = bool(status.get("rocm"))
        used = status.get("vram_used_gb")
        total = status.get("vram_total_gb")
        short_dev = dev_name.replace("AMD Radeon ", "").replace("NVIDIA GeForce ", "")
        if used is not None and total is not None:
            vram_txt = f"{short_dev} · {used:.1f}/{total:.1f} GB"
        else:
            vram_txt = short_dev
        if rocm:
            vram_txt += " (ROCm)"
        self.pill_hw.setText(vram_txt)

        caps = status.get("capabilities") or {}
        if status.get("model_id"):
            parts = [str(caps.get("arch") or "Model")]
            if caps.get("is_video") or caps.get("supports_num_frames"):
                parts.append("Video")
            elif caps.get("supports_class_labels") and not caps.get("supports_prompt"):
                parts.append(f"{caps.get('class_count', 1000)} Classes")
            else:
                parts.append("Image")
            if caps.get("is_flow_match"):
                parts.append("Flow")
            if caps.get("is_local"):
                parts.append("Local")
            off = status.get("active_offload")
            if off and off != "gpu":
                parts.append(str(off))
            self.pill_arch.setText(" · ".join(parts))

            # Update prompt placeholder if capabilities indicate class-conditional
            if caps.get("supports_class_labels") and not caps.get("supports_prompt"):
                self.edit_prompt.setPlaceholderText("ImageNet class name or ID (e.g. volcano, jellyfish, 980)...")
                ex = caps.get("class_examples") or CLASS_QUICK_CHIPS
                self._populate_quick_chips(list(ex))
        else:
            self.pill_arch.setText("Not loaded")

    # ------------------------------------------------------------------
    # Request Construction & Primary Actions
    # ------------------------------------------------------------------

    def _collect_request_kwargs(self) -> dict[str, Any] | None:
        model_id = self._selected_model_id()
        if not model_id:
            QMessageBox.warning(self, "Model ID Required", "Please select a model preset or enter a HuggingFace repo ID.")
            return None

        extra_text = self.edit_extra_kwargs.toPlainText().strip()
        extra_kwargs: dict[str, Any] = {}
        if extra_text:
            try:
                parsed = json.loads(extra_text)
                if not isinstance(parsed, dict):
                    raise ValueError("Extra kwargs must be a JSON object.")
                extra_kwargs = parsed
            except Exception as exc:
                QMessageBox.warning(self, "Invalid Extra Kwargs JSON", str(exc))
                return None

        prompt_text = self.edit_prompt.text().strip()
        caps = self.engine.capabilities or {}
        is_class_only = bool(caps.get("supports_class_labels") and not caps.get("supports_prompt"))

        num_frames = int(self.combo_frames.currentData() or 25)
        fps = int(self.spin_gen_fps.value())

        return {
            "run_id": uuid.uuid4().hex[:10],
            "prompt": "" if is_class_only else prompt_text,
            "negative_prompt": self.edit_neg_prompt.text().strip(),
            "class_labels": prompt_text if is_class_only else "",
            "input_image_pil": self.mask_canvas.get_image_pil(),
            "mask_image_pil": self.mask_canvas.get_mask_pil(),
            "control_image_pil": self._control_pil.copy() if self._control_pil is not None else None,
            "strength": self.slider_strength.value() / 100.0,
            "controlnet_conditioning_scale": self.slider_ctrl_scale.value() / 100.0,
            "grid": self._selected_grid(),
            "steps": int(self.spin_steps.value()),
            "guidance_scale": float(self.spin_cfg.value()),
            "width": int(self.spin_width.value()),
            "height": int(self.spin_height.value()),
            "num_frames": num_frames,
            "fps": fps,
            "seed": int(self.spin_seed.value()),
            "preview_decoder": str(self.combo_decoder.currentData() or "taesd"),
            "preview_stage": "x0" if self.btn_stage_x0.isChecked() else "xt",
            "scheduler": self.combo_scheduler.currentText(),
            "variation_mode": str(self.combo_variation.currentData() or "seeds"),
            "model_id": model_id,
            "offload_mode": self.combo_offload.currentText(),
            "text_encoder_path": self._selected_text_encoder_path(),
            "vae_path": self._selected_vae_path(),
            "step_delay_ms": int(self.spin_delay.value()),
            "extra_kwargs": extra_kwargs,
            "capture_spatial_attn": True,
            "bypass_sculptor": False,
        }

    def _on_load_clicked(self) -> None:
        if self._busy:
            return
        model_id = self._selected_model_id()
        if not model_id:
            QMessageBox.warning(self, "Model ID Required", "Enter a valid model path or HuggingFace repo ID.")
            return
        self._set_busy(True)
        self.statusBar().showMessage(f"Loading {model_id}...")
        self.sig_load_model.emit(
            model_id,
            self.combo_offload.currentText(),
            self._selected_text_encoder_path(),
            self._selected_vae_path(),
        )

    def _on_visualize_clicked(self) -> None:
        if self._busy:
            self.engine.cancel()
            self.statusBar().showMessage("Stopping generation...")
            return

        req_kw = self._collect_request_kwargs()
        if req_kw is None:
            return

        self._stop_replay()
        self._stop_video_playback()
        self._ab_mode = False
        self.btn_exit_ab.setVisible(False)
        self.viewport.set_grid_mode(req_kw["grid"])

        self._step_history.clear()
        self._current_step_idx = -1
        self._token_maps.clear()
        self._selected_token_idx = None
        self._rebuild_attention_chips([])
        self.slider_step.setRange(0, 0)
        self.lbl_step_info.setText("Starting...")

        self._set_busy(True)
        self.sig_generate.emit(req_kw)

    def _on_ab_compare_clicked(self) -> None:
        if self._busy:
            return
        req_kw = self._collect_request_kwargs()
        if req_kw is None:
            return

        self._stop_replay()
        self._stop_video_playback()
        self._ab_mode = True
        self.btn_exit_ab.setVisible(True)
        self.viewport.set_ab_mode()

        self._ab_history = {"base": [], "sculpted": []}
        self._ab_token_maps = {"base": [], "sculpted": []}
        self._ab_run_ids = {"base": "", "sculpted": ""}
        self._token_maps.clear()
        self._selected_token_idx = None
        self._rebuild_attention_chips([])
        self.slider_step.setRange(0, 0)
        self.lbl_step_info.setText("A/B Compare — Pass 1 (Base)...")

        self._set_busy(True)
        self.sig_ab_compare.emit(req_kw)

    def _exit_ab_mode(self) -> None:
        self._ab_mode = False
        self.btn_exit_ab.setVisible(False)
        self.viewport.set_grid_mode(self._selected_grid())
        if self._step_history:
            self._render_current_step()

    # ------------------------------------------------------------------
    # Worker Signal Handlers
    # ------------------------------------------------------------------

    @Slot(object)
    def _on_status_event(self, ev: dict[str, Any]) -> None:
        if not isinstance(ev, dict):
            return
        msg = ev.get("message")
        if msg:
            self.statusBar().showMessage(str(msg))
        if "status" in ev:
            self._refresh_status_pills(ev["status"])

    @Slot(object)
    def _on_model_loaded(self, status: dict[str, Any]) -> None:
        self._refresh_status_pills(status)
        if not isinstance(status, dict):
            return
        caps = status.get("capabilities") or {}
        if caps.get("is_local"):
            model_id = str(status.get("model_id") or "")
            model_name = Path(model_id).name if model_id else "Local model"
            arch = str(caps.get("arch") or "Local")
            te = str(caps.get("text_encoder_path") or "")
            vae = str(caps.get("vae_path") or "")
            te_disp = te if (not te or te.startswith("(")) else Path(te).name
            vae_disp = vae if (not vae or vae.startswith("(")) else Path(vae).name
            parts = [f"Loaded {model_name} ({arch})"]
            if te_disp:
                parts.append(f"TE: {te_disp}")
            if vae_disp:
                parts.append(f"VAE: {vae_disp}")
            self.statusBar().showMessage(" · ".join(parts))
            if hasattr(self, "lbl_local_components_info") and (te_disp or vae_disp):
                self.lbl_local_components_info.setText(f"Active: {te_disp or 'none'} + {vae_disp or 'none'}")
        else:
            self.statusBar().showMessage(status.get("status_message") or f"Loaded {status.get('model_id')}")

    def _extract_step_record(self, ev: dict[str, Any]) -> dict[str, Any]:
        is_vid = bool(ev.get("is_video"))
        pil_videos = ev.get("pil_videos") or []
        pil_images = ev.get("pil_images") or []
        if pil_videos:
            is_vid = True

        return {
            "step": int(ev.get("step", 0)),
            "total_steps": int(ev.get("total_steps", 0)),
            "stage": str(ev.get("stage", "")),
            "decoder": str(ev.get("decoder", "")),
            "step_ms": int(ev.get("step_ms", 0)),
            "elapsed_ms": int(ev.get("elapsed_ms", 0)),
            "is_video": is_vid,
            "pil_images": pil_images,
            "pil_videos": pil_videos,
        }

    @Slot(object)
    def _on_stream_event(self, ev: dict[str, Any]) -> None:
        etype = ev.get("type")
        if etype == "status":
            self._on_status_event(ev)
        elif etype == "run_start":
            self._active_run_id = str(ev.get("run_id", ""))
            self._active_labels = list(ev.get("labels") or [])
            self._active_seeds = list(ev.get("seeds") or [])
            grid = int(ev.get("grid", 1))
            self.viewport.set_grid_mode(grid)
            for i, lbl in enumerate(self._active_labels):
                if i < len(self.viewport.tiles):
                    self.viewport.tiles[i].badge_left.setText(str(lbl))
        elif etype == "step":
            rec = self._extract_step_record(ev)
            self._step_history.append(rec)
            self._current_step_idx = len(self._step_history) - 1
            self._active_is_video = rec["is_video"]

            self.slider_step.blockSignals(True)
            self.slider_step.setRange(0, max(0, len(self._step_history) - 1))
            self.slider_step.setValue(self._current_step_idx)
            self.slider_step.blockSignals(False)

            if rec["is_video"] and rec["pil_videos"]:
                self._sync_video_bar(len(rec["pil_videos"][0]), auto_play=True)
            else:
                self.video_bar.setVisible(False)
                self._stop_video_playback()

            self._render_current_step()
        elif etype == "run_complete":
            tmaps = ev.get("token_maps") or []
            self._token_maps = tmaps
            self._rebuild_attention_chips(tmaps)
            elapsed = int(ev.get("elapsed_ms", 0))
            self.statusBar().showMessage(
                f"Completed {ev.get('total_steps', 0)} steps in {elapsed / 1000.0:.2f}s"
            )
            self._refresh_status_pills(self.engine.get_status())
        elif etype == "cancelled":
            self.statusBar().showMessage("Generation cancelled.")
        elif etype == "error":
            self._on_error(str(ev.get("message", "Unknown generation error")))

    @Slot(str, object)
    def _on_ab_stream_event(self, side: str, ev: dict[str, Any]) -> None:
        etype = ev.get("type")
        if etype == "status":
            self._on_status_event(ev)
        elif etype == "run_start":
            self._ab_run_ids[side] = str(ev.get("run_id", ""))
            seeds = ev.get("seeds") or []
            seed_txt = f"Seed {seeds[0]}" if seeds else ""
            tile_idx = 0 if side == "base" else 1
            title = "Base Model (Unmodified)" if side == "base" else "Sculpted (Neg LoRA + X-Ray)"
            if tile_idx < len(self.viewport.tiles):
                self.viewport.tiles[tile_idx].set_labels(title, seed_txt)
        elif etype == "step":
            rec = self._extract_step_record(ev)
            self._ab_history[side].append(rec)
            max_len = max(len(self._ab_history["base"]), len(self._ab_history["sculpted"]))
            self._current_step_idx = max(0, max_len - 1)
            self._active_is_video = rec["is_video"]

            self.slider_step.blockSignals(True)
            self.slider_step.setRange(0, max(0, max_len - 1))
            self.slider_step.setValue(self._current_step_idx)
            self.slider_step.blockSignals(False)

            if rec["is_video"] and rec["pil_videos"]:
                self._sync_video_bar(len(rec["pil_videos"][0]), auto_play=True)
            else:
                self.video_bar.setVisible(False)
                self._stop_video_playback()

            self._render_ab_step(self._current_step_idx)
        elif etype == "run_complete":
            tmaps = ev.get("token_maps") or []
            self._ab_token_maps[side] = tmaps
            if tmaps:
                self._token_maps = tmaps
                self._rebuild_attention_chips(tmaps)
            if side == "base":
                self.statusBar().showMessage("A/B Pass 1 (Base) complete — running Pass 2 (Sculpted)...")
        elif etype == "error":
            self._on_error(str(ev.get("message", "A/B generation error")))

    @Slot(bool)
    def _on_ab_finished(self, cancelled: bool) -> None:
        if cancelled:
            self.statusBar().showMessage("A/B Compare cancelled.")
        else:
            self.statusBar().showMessage("A/B Compare complete — scrub timeline or toggle Attention Overlay to compare!")
            self._refresh_status_pills(self.engine.get_status())

    @Slot(object)
    def _on_xray_finished(self, res: ConceptXRayResult) -> None:
        self._current_xray = res
        sc = self._sculptor()
        self.xray_heatmap.set_data(res, sc.head_scales)
        self._refresh_top_regions_list()
        self._update_shrunk_summary()
        self.statusBar().showMessage(
            f"Brain X-Ray complete for “{res.search_word}” — {len(res.layer_names)} cross-attention layers scanned."
        )

    @Slot(object)
    def _on_lora_rebuilt(self, summary: dict[str, Any]) -> None:
        n_t = summary.get("num_tensors", 0)
        n_r = summary.get("active_rules", 0)
        self.lbl_lora_status.setText(f"{n_t} projections · {n_r} rules")
        self.statusBar().showMessage(f"Negative LoRA built: {n_t} low-rank projections across {n_r} rule(s).")

    @Slot(str)
    def _on_lora_saved(self, path: str) -> None:
        self.statusBar().showMessage(f"Saved Negative LoRA to {path}")
        QMessageBox.information(self, "Negative LoRA Saved", f"Exported .safetensors LoRA:\n{path}")

    @Slot(object)
    def _on_lora_loaded(self, summary: dict[str, Any]) -> None:
        n_m = summary.get("loaded_modules", 0)
        path = summary.get("path", "")
        self.chk_lora_active.setChecked(True)
        self.slider_lora_scale.setValue(100)
        self.lbl_lora_status.setText(f"{n_m} loaded modules")
        self.statusBar().showMessage(f"Loaded Negative LoRA ({n_m} projections) from {Path(path).name}")

    @Slot(str)
    def _on_export_finished(self, path: str) -> None:
        self.statusBar().showMessage(f"Exported video to {path}")

    @Slot(str)
    def _on_error(self, msg: str) -> None:
        from error_recovery import map_exception_to_recovery

        info = map_exception_to_recovery(msg)
        self.statusBar().showMessage(f"Error: {info.title}")
        QMessageBox.warning(self, info.title, f"{info.guidance}\n\n{info.details}" if info.details else info.guidance)

    @Slot(object)
    def _on_dict_finished(self, res: ModelDictionaryResult) -> None:
        self._current_dict = res
        mode_lbl = "Concept Atlas" if res.mode == "concept_atlas" else "Native Vocab"
        self.lbl_dict_meta.setText(
            f"{mode_lbl} · {res.vocab_size:,} words · {len(res.entries)} heads · dim {res.text_dim}"
        )
        self._refresh_dict_list()
        self.statusBar().showMessage(
            f"Decoded {len(res.entries)} attention heads against {res.vocab_size:,} words ({mode_lbl})."
        )

    def _on_decode_dict_clicked(self) -> None:
        if self._busy:
            return
        if getattr(self.engine, "pipe", None) is None:
            QMessageBox.information(self, "Load Model First", "Load a model first before decoding its dictionary.")
            return
        mode = str(self.combo_dict_mode.currentData() or "concept_atlas")
        model_key = str(getattr(self.engine, "model_id", "") or self._selected_model_id())
        self._set_busy(True)
        self.sig_decode_dict.emit(mode, model_key)

    def _refresh_dict_list(self) -> None:
        self.list_dict_heads.clear()
        self._filtered_dict_entries = []
        if self._current_dict is None:
            return
        q = self.edit_dict_filter.text().strip().lower()
        for entry in self._current_dict.entries:
            summary = entry.summary_label()
            haystack = f"{entry.layer_name} H{entry.head_idx} {summary}".lower()
            if q:
                axis_words = " ".join(
                    w for ax in entry.axes for w, _ in (ax.pos_words + ax.neg_words)
                ).lower()
                if q not in haystack and q not in axis_words:
                    continue
            self._filtered_dict_entries.append(entry)
            item = QListWidgetItem(
                f"{entry.layer_name} · H{entry.head_idx}  |  E={entry.total_energy:.2f}\n  {summary}"
            )
            self.list_dict_heads.addItem(item)
        if self._filtered_dict_entries:
            self.list_dict_heads.setCurrentRow(0)
        else:
            self._selected_dict_entry = None
            self.lbl_dict_selected.setText("No matching heads.")
            self.btn_dict_shrink_head.setEnabled(False)
            for aw in self._dict_axis_widgets:
                aw["label"].setText("—")
                aw["btn_raw"].setEnabled(False)
                aw["btn_words"].setEnabled(False)

    def _on_dict_head_selected(self, row: int) -> None:
        if row < 0 or row >= len(self._filtered_dict_entries):
            self._selected_dict_entry = None
            self.btn_dict_shrink_head.setEnabled(False)
            return
        entry = self._filtered_dict_entries[row]
        self._selected_dict_entry = entry
        sc = self._sculptor()
        cur_scale = float(sc.head_scales.get((entry.layer_idx, entry.head_idx), 1.0))
        self.lbl_dict_selected.setText(
            f"<b>{entry.layer_name} · H{entry.head_idx}</b>  (energy {entry.total_energy:.2f}, scale {cur_scale:.2f})"
        )
        self.btn_dict_shrink_head.setEnabled(True)
        for ai, aw in enumerate(self._dict_axis_widgets):
            if ai < len(entry.axes):
                ax = entry.axes[ai]
                pos_s = ", ".join(f"{w} ({s:.2f})" for w, s in ax.pos_words[:4])
                neg_s = ", ".join(f"{w} ({s:.2f})" for w, s in ax.neg_words[:4])
                aw["label"].setText(
                    f"<b>Axis {ai + 1}</b> ({ax.energy_fraction * 100:.1f}% energy)<br>"
                    f"<span style='color:#ffbe6b'>+</span> {pos_s}<br>"
                    f"<span style='color:#7fd4ff'>−</span> {neg_s}"
                )
                aw["btn_raw"].setEnabled(True)
                aw["btn_words"].setEnabled(bool(ax.pos_words))
            else:
                aw["label"].setText(f"Axis {ai + 1}: —")
                aw["btn_raw"].setEnabled(False)
                aw["btn_words"].setEnabled(False)

    def _on_dict_carve_axis(self, axis_idx: int) -> None:
        entry = self._selected_dict_entry
        if entry is None or axis_idx >= len(entry.axes) or self._busy:
            return
        ax = entry.axes[axis_idx]
        top_words = ", ".join(w for w, _ in ax.pos_words[:3])
        rule = SuppressionRule(
            erase="",
            target="",
            preserve="",
            strength=1.0,
            rank=8,
            target_layers=[entry.layer_idx],
            enabled=True,
            axis_vector=ax.vector.tolist(),
            label=f"Axis {entry.layer_name}·H{entry.head_idx} [{top_words}]",
        )
        sc = self._sculptor()
        sc.rules.append(rule)
        self._refresh_rules_list()
        if getattr(self.engine, "pipe", None) is not None:
            self._set_busy(True)
            self.sig_rebuild_lora.emit()

    def _on_dict_carve_words(self, axis_idx: int) -> None:
        entry = self._selected_dict_entry
        if entry is None or axis_idx >= len(entry.axes) or self._busy:
            return
        ax = entry.axes[axis_idx]
        words = ", ".join(w for w, _ in ax.pos_words[:3])
        if not words:
            return
        rule = SuppressionRule(
            erase=words,
            target="",
            preserve="",
            strength=1.0,
            rank=8,
            target_layers=None,
            enabled=True,
        )
        sc = self._sculptor()
        sc.rules.append(rule)
        self._refresh_rules_list()
        if getattr(self.engine, "pipe", None) is not None:
            self._set_busy(True)
            self.sig_rebuild_lora.emit()

    def _on_dict_shrink_head_clicked(self) -> None:
        entry = self._selected_dict_entry
        if entry is None:
            return
        target = self.slider_brush_scale.value() / 100.0
        self._on_heatmap_cell_sculpted(entry.layer_idx, entry.head_idx, target)
        self._on_dict_head_selected(self.list_dict_heads.currentRow())
        self.statusBar().showMessage(
            f"Shrunk {entry.layer_name} · H{entry.head_idx} to scale {target:.2f}."
        )

    def _on_next_seeds_clicked(self) -> None:
        if self._busy:
            return
        grid = self._selected_grid()
        step = grid * grid
        cur = int(self.spin_seed.value())
        if cur < 0:
            next_seed = random.randint(0, 999999)
        else:
            next_seed = (cur + step) % 2147483647
        self.spin_seed.setValue(next_seed)
        self._on_visualize_clicked()

    def _on_undo_lora_clicked(self) -> None:
        if self._busy:
            return
        sc = self._sculptor()
        if not sc.rules:
            self.statusBar().showMessage("No negative rules to undo.")
            return
        removed = sc.rules.pop()
        self._refresh_rules_list()
        label = removed.label or removed.erase or "rule"
        self.statusBar().showMessage(f"Undid negative rule: {label}")
        if getattr(self.engine, "pipe", None) is not None:
            self._set_busy(True)
            self.sig_rebuild_lora.emit()

    @Slot()
    def _on_task_finished(self) -> None:
        self._set_busy(False)
        self._refresh_status_pills(self.engine.get_status())

    # ------------------------------------------------------------------
    # Viewport Rendering, Step Scrubbing, Video Playback & Attention Overlay
    # ------------------------------------------------------------------

    def _apply_overlay_if_selected(
        self,
        img: Image.Image,
        tile_idx: int,
        tmaps: list[dict[str, Any]],
    ) -> Image.Image:
        if self._selected_token_idx is None or not tmaps:
            return img
        for entry in tmaps:
            if entry.get("token_idx") == self._selected_token_idx:
                maps = entry.get("maps")
                if maps is not None and len(maps) > 0:
                    bi = min(tile_idx, len(maps) - 1)
                    return blend_attention_heatmap(img, maps[bi], opacity=self._attn_opacity)
        return img

    def _render_current_step(self) -> None:
        if self._ab_mode:
            self._render_ab_step(self._current_step_idx)
            return
        if not (0 <= self._current_step_idx < len(self._step_history)):
            return

        rec = self._step_history[self._current_step_idx]
        step_num = rec["step"]
        total = rec["total_steps"]
        stage = rec["stage"]
        step_ms = rec["step_ms"]
        elapsed_s = rec["elapsed_ms"] / 1000.0
        self.lbl_step_info.setText(f"Step {step_num}/{total} · {stage} · {step_ms}ms · {elapsed_s:.1f}s")

        is_vid = rec["is_video"]
        if is_vid and rec["pil_videos"]:
            vids = rec["pil_videos"]
            for i, frames in enumerate(vids):
                if not frames:
                    continue
                fi = min(self._video_frame_idx, len(frames) - 1)
                frame = self._apply_overlay_if_selected(frames[fi], i, self._token_maps)
                lbl = self._active_labels[i] if i < len(self._active_labels) else f"Video {i + 1}"
                self.viewport.update_tile(i, frame, lbl, f"F{fi + 1}/{len(frames)}", is_video=True)
        else:
            imgs = rec["pil_images"]
            for i, im in enumerate(imgs):
                vis = self._apply_overlay_if_selected(im, i, self._token_maps)
                lbl = self._active_labels[i] if i < len(self._active_labels) else f"Tile {i + 1}"
                self.viewport.update_tile(i, vis, lbl, f"{stage} {step_num}/{total}", is_video=False)

    def _render_ab_step(self, idx: int) -> None:
        info_parts = []
        for tile_idx, side in ((0, "base"), (1, "sculpted")):
            hist = self._ab_history[side]
            if not hist:
                continue
            si = min(max(0, idx), len(hist) - 1)
            rec = hist[si]
            title = "Base Model (Unmodified)" if side == "base" else "Sculpted (Neg LoRA + X-Ray)"
            tmaps = self._ab_token_maps[side] or self._token_maps
            is_vid = rec["is_video"]

            if is_vid and rec["pil_videos"]:
                frames = rec["pil_videos"][0]
                if frames:
                    fi = min(self._video_frame_idx, len(frames) - 1)
                    vis = self._apply_overlay_if_selected(frames[fi], 0, tmaps)
                    self.viewport.update_tile(tile_idx, vis, title, f"Step {rec['step']} · F{fi + 1}/{len(frames)}", is_video=True)
            elif rec["pil_images"]:
                vis = self._apply_overlay_if_selected(rec["pil_images"][0], 0, tmaps)
                self.viewport.update_tile(tile_idx, vis, title, f"{rec['stage']} {rec['step']}/{rec['total_steps']}", is_video=False)
            info_parts.append(f"{side[:4].title()} {rec['step']}/{rec['total_steps']}")

        if info_parts:
            self.lbl_step_info.setText("A/B · " + " | ".join(info_parts))

    def _on_step_scrubbed(self, val: int) -> None:
        self._current_step_idx = val
        # Update video slider range if scrubbed step has video frames
        frames = self._get_current_video_frames(self.viewport.selected_index)
        if frames:
            self._sync_video_bar(len(frames), auto_play=self._video_playing)
        self._render_current_step()

    def _toggle_replay(self) -> None:
        max_steps = (
            max(len(self._ab_history["base"]), len(self._ab_history["sculpted"]))
            if self._ab_mode
            else len(self._step_history)
        )
        if max_steps <= 1:
            return
        if self._replaying:
            self._stop_replay()
        else:
            self._replaying = True
            self.btn_replay.setText("⏸ Pause")
            if self._current_step_idx >= max_steps - 1:
                self._current_step_idx = 0
                self.slider_step.setValue(0)
            self._replay_timer.start()

    def _stop_replay(self) -> None:
        self._replaying = False
        self._replay_timer.stop()
        self.btn_replay.setText("▶ Replay")

    def _on_replay_tick(self) -> None:
        max_steps = (
            max(len(self._ab_history["base"]), len(self._ab_history["sculpted"]))
            if self._ab_mode
            else len(self._step_history)
        )
        if max_steps <= 1:
            self._stop_replay()
            return
        nxt = self._current_step_idx + 1
        if nxt >= max_steps:
            nxt = 0
        self.slider_step.setValue(nxt)

    # --- Video playback ---

    def _sync_video_bar(self, num_frames: int, auto_play: bool = False) -> None:
        self._video_frame_count = max(0, num_frames)
        self.video_bar.setVisible(num_frames > 0)
        if num_frames <= 0:
            return
        self._video_frame_idx = min(self._video_frame_idx, num_frames - 1)
        self.slider_vid_frame.blockSignals(True)
        self.slider_vid_frame.setRange(0, max(0, num_frames - 1))
        self.slider_vid_frame.setValue(self._video_frame_idx)
        self.slider_vid_frame.blockSignals(False)
        self.lbl_vid_frame.setText(f"Frame {self._video_frame_idx + 1}/{num_frames}")

        if auto_play and not self._video_playing:
            self._start_video_playback()

    def _start_video_playback(self) -> None:
        if self._video_frame_count <= 1:
            return
        fps = max(1, int(self.spin_play_fps.value()))
        self._video_playing = True
        self.btn_vid_play.setText("⏸ Pause")
        self._video_timer.start(max(16, int(round(1000.0 / fps))))

    def _stop_video_playback(self) -> None:
        self._video_playing = False
        self._video_timer.stop()
        self.btn_vid_play.setText("▶ Play")

    def _toggle_video_playback(self) -> None:
        if self._video_playing:
            self._stop_video_playback()
        else:
            self._start_video_playback()

    def _on_play_fps_changed(self, fps: int) -> None:
        if self._video_playing:
            self._video_timer.setInterval(max(16, int(round(1000.0 / max(1, fps)))))

    def _on_gen_fps_changed(self, fps: int) -> None:
        self.spin_play_fps.setValue(fps)

    def _on_video_frame_scrubbed(self, val: int) -> None:
        self._video_frame_idx = val
        self.lbl_vid_frame.setText(f"Frame {val + 1}/{max(1, self._video_frame_count)}")
        self._render_current_step()

    def _on_video_tick(self) -> None:
        if self._video_frame_count <= 1:
            return
        nxt = (self._video_frame_idx + 1) % self._video_frame_count
        self.slider_vid_frame.setValue(nxt)

    # --- Spatial Cross-Attention Overlay Chips ---

    def _rebuild_attention_chips(self, token_maps: list[dict[str, Any]]) -> None:
        while self._attn_chips_lay.count():
            item = self._attn_chips_lay.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()

        if not token_maps:
            lbl = QLabel("No spatial attention maps for this run")
            lbl.setObjectName("MutedLabel")
            self._attn_chips_lay.addWidget(lbl)
            self._attn_chips_lay.addStretch(1)
            self._selected_token_idx = None
            return

        grp = QButtonGroup(self)
        grp.setExclusive(True)
        self._attn_btn_group = grp

        btn_off = QPushButton("Off")
        btn_off.setObjectName("AttnChip")
        btn_off.setCheckable(True)
        btn_off.setChecked(True)
        grp.addButton(btn_off, -1)
        self._attn_chips_lay.addWidget(btn_off)

        for entry in token_maps:
            tok = str(entry.get("token", "")).strip()
            tidx = int(entry.get("token_idx", 0))
            if not tok:
                continue
            b = QPushButton(tok)
            b.setObjectName("AttnChip")
            b.setCheckable(True)
            grp.addButton(b, tidx)
            self._attn_chips_lay.addWidget(b)

        self._attn_chips_lay.addStretch(1)
        grp.idClicked.connect(self._on_attn_token_selected)

    def _on_attn_token_selected(self, tidx: int) -> None:
        self._selected_token_idx = None if tidx < 0 else tidx
        self._render_current_step()

    def _on_attn_opacity_changed(self, val: int) -> None:
        self._attn_opacity = val / 100.0
        if self._selected_token_idx is not None:
            self._render_current_step()

    # ------------------------------------------------------------------
    # Tile Actions: Save PNG, Export MP4/GIF, Use as Input Image
    # ------------------------------------------------------------------

    def _get_current_tile_pil(self, tile_idx: int) -> Image.Image | None:
        if self._ab_mode:
            side = "base" if tile_idx == 0 else "sculpted"
            hist = self._ab_history[side]
            if not hist:
                return None
            rec = hist[min(max(0, self._current_step_idx), len(hist) - 1)]
            if rec["is_video"] and rec["pil_videos"]:
                frames = rec["pil_videos"][0]
                return frames[min(self._video_frame_idx, len(frames) - 1)] if frames else None
            return rec["pil_images"][0] if rec["pil_images"] else None

        if not (0 <= self._current_step_idx < len(self._step_history)):
            return None
        rec = self._step_history[self._current_step_idx]
        if rec["is_video"] and rec["pil_videos"]:
            if tile_idx < len(rec["pil_videos"]) and rec["pil_videos"][tile_idx]:
                frames = rec["pil_videos"][tile_idx]
                return frames[min(self._video_frame_idx, len(frames) - 1)]
        elif tile_idx < len(rec["pil_images"]):
            return rec["pil_images"][tile_idx]
        return None

    def _get_current_video_frames(self, tile_idx: int) -> list[Image.Image]:
        if self._ab_mode:
            side = "base" if tile_idx == 0 else "sculpted"
            hist = self._ab_history[side]
            if not hist:
                return []
            rec = hist[min(max(0, self._current_step_idx), len(hist) - 1)]
            if rec["is_video"] and rec["pil_videos"]:
                return list(rec["pil_videos"][0])
            return []

        if not (0 <= self._current_step_idx < len(self._step_history)):
            return []
        rec = self._step_history[self._current_step_idx]
        if rec["is_video"] and tile_idx < len(rec["pil_videos"]):
            return list(rec["pil_videos"][tile_idx])
        return []

    def _save_tile_png(self, tile_idx: int) -> None:
        img = self._get_current_tile_pil(tile_idx)
        if img is None:
            self.statusBar().showMessage("No image available on selected tile yet.")
            return
        out_path, _ = QFileDialog.getSaveFileName(
            self, "Save Tile PNG", f"diffusion_tile_{tile_idx + 1}.png", "PNG Images (*.png)"
        )
        if out_path:
            if not out_path.lower().endswith(".png"):
                out_path += ".png"
            img.save(out_path, format="PNG")
            self.statusBar().showMessage(f"Saved PNG to {out_path}")

    def _export_tile_video(self, tile_idx: int, fmt: str) -> None:
        frames = self._get_current_video_frames(tile_idx)
        if not frames:
            self.statusBar().showMessage("No video frames available to export.")
            return
        ext = "mp4" if fmt == "mp4" else "gif"
        filt = "MP4 Video (*.mp4)" if fmt == "mp4" else "Animated GIF (*.gif)"
        out_path, _ = QFileDialog.getSaveFileName(
            self, f"Export {ext.upper()}", f"diffusion_video_{tile_idx + 1}.{ext}", filt
        )
        if not out_path:
            return
        if not out_path.lower().endswith(f".{ext}"):
            out_path += f".{ext}"

        if self._ab_mode:
            side = "base" if tile_idx == 0 else "sculpted"
            run_id = self._ab_run_ids.get(side, "")
            export_idx = 0
        else:
            run_id = self._active_run_id
            export_idx = tile_idx

        fps = int(self.spin_play_fps.value())
        self.statusBar().showMessage(f"Exporting {ext.upper()} ({len(frames)} frames @ {fps} fps)...")
        self.sig_export_video.emit(run_id, export_idx, frames, out_path, fps, fmt)

    def _use_tile_as_input(self, tile_idx: int) -> None:
        img = self._get_current_tile_pil(tile_idx)
        if img is None:
            return
        self.mask_canvas.set_image(img)
        self.studio_tabs.setCurrentIndex(2)
        self.statusBar().showMessage("Loaded selected tile into Inputs & Video as Reference / First-Frame image.")

    # ------------------------------------------------------------------
    # Tab 1: Brain X-Ray Handlers
    # ------------------------------------------------------------------

    def _on_scan_xray_clicked(self) -> None:
        if self._busy:
            return
        word = self.edit_xray_word.text().strip()
        if not word:
            QMessageBox.information(self, "Brain X-Ray", "Enter a concept word to scan inside the model.")
            return
        if getattr(self.engine, "pipe", None) is None:
            QMessageBox.information(self, "Load Model First", "Click Load (or run a visualization) before X-Ray scanning.")
            return
        self._set_busy(True)
        self.sig_scan_xray.emit(word, self.edit_xray_base.text().strip())

    def _on_brush_scale_changed(self, val: int) -> None:
        scale = val / 100.0
        self.lbl_brush_scale.setText(f"Brush Target Scale: {scale:.2f}")
        self.xray_heatmap.set_brush_scale(scale)

    def _on_heatmap_cell_sculpted(self, layer_idx: int, head_idx: int, scale: float) -> None:
        sc = self._sculptor()
        sc.set_head_scale(layer_idx, head_idx, scale)
        if getattr(self.engine, "pipe", None) is not None and not sc._handles:
            sc.attach(self.engine.pipe)
        self.xray_heatmap.head_scales = sc.head_scales
        self.xray_heatmap.update()
        self._update_shrunk_summary()
        self._refresh_top_regions_list()

    def _on_dampen_settings_changed(self) -> None:
        sc = self._sculptor()
        sc.dampen_mode = str(self.combo_dampen_mode.currentData() or "neighbors")
        sc.dampen_enabled = self.chk_dampen_enabled.isChecked()
        self._update_shrunk_summary()

    def _on_auto_shrink_clicked(self) -> None:
        if self._current_xray is None:
            QMessageBox.information(self, "Brain X-Ray", "Run Scan Model first to find hot concept heads.")
            return
        sc = self._sculptor()
        pct = float(self.spin_auto_pct.value())
        target = self.slider_brush_scale.value() / 100.0
        count = sc.auto_shrink_hot_regions(self._current_xray, top_percent=pct, target_scale=target)
        if getattr(self.engine, "pipe", None) is not None and not sc._handles:
            sc.attach(self.engine.pipe)
        self.xray_heatmap.head_scales = sc.head_scales
        self.xray_heatmap.update()
        self._update_shrunk_summary()
        self._refresh_top_regions_list()
        self.statusBar().showMessage(f"Auto-shrunk top {count} hot attention heads to scale {target:.2f}.")

    def _on_reset_regions_clicked(self) -> None:
        sc = self._sculptor()
        sc.reset_head_scales()
        self.xray_heatmap.head_scales = sc.head_scales
        self.xray_heatmap.update()
        self._update_shrunk_summary()
        self._refresh_top_regions_list()
        self.statusBar().showMessage("Reset all X-Ray region scales back to 1.00.")

    def _update_shrunk_summary(self) -> None:
        sc = self._sculptor()
        n = len(sc.head_scales)
        state = "active" if sc.dampen_enabled else "paused"
        mode = "Smooth→Neighbors" if sc.dampen_mode == "neighbors" else "Zero"
        self.lbl_shrunk_summary.setText(f"{n} head(s) shrunk ({mode}, {state})")
        if hasattr(self, "lbl_sculpt_summary"):
            active_r = sum(1 for r in sc.rules if r.enabled)
            self.lbl_sculpt_summary.setText(f"{active_r} negative rule(s) · {n} shrunk head(s)")

    def _refresh_top_regions_list(self) -> None:
        self.list_top_regions.clear()
        if self._current_xray is None:
            return
        sc = self._sculptor()
        for reg in self._current_xray.top_regions[:6]:
            li = int(reg["layer_idx"])
            hi = int(reg["head_idx"])
            score = float(reg["score"])
            scale = float(sc.head_scales.get((li, hi), 1.0))
            txt = f"{reg['layer_name']} · H{hi}  |  score {score:.2f}  |  scale {scale:.2f}"
            item = QListWidgetItem(txt)
            item.setData(Qt.ItemDataRole.UserRole, (li, hi))
            self.list_top_regions.addItem(item)

    def _on_top_region_clicked(self, item: QListWidgetItem) -> None:
        data = item.data(Qt.ItemDataRole.UserRole)
        if not isinstance(data, tuple):
            return
        li, hi = data
        target = self.slider_brush_scale.value() / 100.0
        self._on_heatmap_cell_sculpted(li, hi, target)
        self._refresh_top_regions_list()

    # ------------------------------------------------------------------
    # Tab 2: Negative LoRA Handlers
    # ------------------------------------------------------------------

    def _on_lora_target_mode_changed(self) -> None:
        mode = self.combo_lora_layers.currentData()
        self.spin_lora_topk.setEnabled(mode == "top_k")

    def _resolve_lora_target_layers(self) -> list[int] | None:
        mode = self.combo_lora_layers.currentData()
        if mode == "all":
            return None
        if mode == "top_k":
            if self._current_xray is None:
                QMessageBox.information(
                    self,
                    "X-Ray Required",
                    "Run a Brain X-Ray scan first to target Top-K hot layers (falling back to all layers otherwise).",
                )
                return None
            k = int(self.spin_lora_topk.value())
            order = np.argsort(self._current_xray.layer_scores)[::-1]
            return sorted(int(i) for i in order[:k])
        if mode == "shrunk":
            sc = self._sculptor()
            layers = sorted({li for (li, _hi), s in sc.head_scales.items() if s < 0.999})
            if not layers:
                QMessageBox.information(
                    self,
                    "No Shrunk Layers",
                    "Shrink at least one region on the Brain X-Ray heatmap first.",
                )
                return None
            return layers
        return None

    def _on_add_lora_rule_clicked(self) -> None:
        if self._busy:
            return
        erase = self.edit_lora_erase.text().strip()
        if not erase:
            QMessageBox.information(self, "Negative LoRA", "Enter one or more words to erase or suppress.")
            return
        if getattr(self.engine, "pipe", None) is None:
            QMessageBox.information(self, "Load Model First", "Load a model first before building a Negative LoRA.")
            return

        mode = self.combo_lora_layers.currentData()
        target_layers = self._resolve_lora_target_layers()
        if mode in ("top_k", "shrunk") and target_layers is None:
            return

        rule = SuppressionRule(
            erase=erase,
            target=self.edit_lora_target.text().strip(),
            preserve=self.edit_lora_preserve.text().strip(),
            strength=float(self.spin_lora_strength.value()),
            rank=int(self.spin_lora_rank.value()),
            target_layers=target_layers,
            enabled=True,
        )
        sc = self._sculptor()
        sc.rules.append(rule)
        self._refresh_rules_list()

        self.edit_lora_erase.clear()
        self.edit_lora_target.clear()
        self.edit_lora_preserve.clear()

        self._set_busy(True)
        self.sig_rebuild_lora.emit()

    def _refresh_rules_list(self) -> None:
        self.list_lora_rules.clear()
        sc = self._sculptor()
        for idx, rule in enumerate(sc.rules):
            item = QListWidgetItem(self.list_lora_rules)
            w = RuleItemWidget(idx, rule)
            w.toggled.connect(self._on_rule_toggled)
            w.deleted.connect(self._on_rule_deleted)
            item.setSizeHint(w.sizeHint())
            self.list_lora_rules.addItem(item)
            self.list_lora_rules.setItemWidget(item, w)
        if hasattr(self, "lbl_sculpt_summary"):
            active_r = sum(1 for r in sc.rules if r.enabled)
            self.lbl_sculpt_summary.setText(f"{active_r} negative rule(s) · {len(sc.head_scales)} shrunk head(s)")

    def _on_rule_toggled(self, idx: int, enabled: bool) -> None:
        sc = self._sculptor()
        if 0 <= idx < len(sc.rules):
            sc.rules[idx].enabled = enabled
            if not self._busy and getattr(self.engine, "pipe", None) is not None:
                self._set_busy(True)
                self.sig_rebuild_lora.emit()

    def _on_rule_deleted(self, idx: int) -> None:
        sc = self._sculptor()
        if 0 <= idx < len(sc.rules):
            sc.rules.pop(idx)
            self._refresh_rules_list()
            if not self._busy and getattr(self.engine, "pipe", None) is not None:
                self._set_busy(True)
                self.sig_rebuild_lora.emit()

    def _on_global_lora_changed(self) -> None:
        sc = self._sculptor()
        sc.lora_enabled = self.chk_lora_active.isChecked()
        scale = self.slider_lora_scale.value() / 100.0
        sc.global_lora_scale = scale
        self.lbl_lora_scale.setText(f"Global Scale: {scale:.2f}")

    def _on_save_lora_clicked(self) -> None:
        if self._busy:
            return
        out_path, _ = QFileDialog.getSaveFileName(
            self, "Save Negative LoRA (.safetensors)", "negative_lora.safetensors", "SafeTensors (*.safetensors)"
        )
        if not out_path:
            return
        self._set_busy(True)
        self.sig_save_lora.emit(
            out_path,
            str(self.engine.model_id or self._selected_model_id()),
            self.chk_bake_dampen.isChecked(),
        )

    def _on_load_lora_clicked(self) -> None:
        if self._busy:
            return
        if getattr(self.engine, "pipe", None) is None:
            QMessageBox.information(self, "Load Model First", "Load a model first before loading a Negative LoRA.")
            return
        in_path, _ = QFileDialog.getOpenFileName(
            self, "Load Negative LoRA (.safetensors)", "", "SafeTensors (*.safetensors)"
        )
        if not in_path:
            return
        self._set_busy(True)
        self.sig_load_lora.emit(in_path)

    # ------------------------------------------------------------------
    # Tab 3: Input & Mask Handlers
    # ------------------------------------------------------------------

    def _on_browse_input_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Reference / First-Frame Image", "", "Images (*.png *.jpg *.jpeg *.webp *.bmp)"
        )
        if not path:
            return
        try:
            img = Image.open(path).convert("RGB")
            self.mask_canvas.set_image(img)
            self.statusBar().showMessage(f"Loaded input image: {Path(path).name} ({img.width}×{img.height})")
        except Exception as exc:
            QMessageBox.warning(self, "Image Load Error", str(exc))

    def _on_paint_mask_toggled(self, checked: bool) -> None:
        self.mask_canvas.paint_enabled = checked
        self.mask_canvas.setCursor(
            Qt.CursorShape.CrossCursor if checked else Qt.CursorShape.ArrowCursor
        )
        self.mask_canvas.update()

    def _on_mask_brush_changed(self, val: int) -> None:
        self.mask_canvas.brush_radius = val
        self.lbl_mask_brush.setText(f"Mask Brush: {val}px")

    def _on_browse_control_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Control Image", "", "Images (*.png *.jpg *.jpeg *.webp *.bmp)"
        )
        if not path:
            return
        try:
            self._control_pil = Image.open(path).convert("RGB")
            self.lbl_ctrl_name.setText(f"{Path(path).name} ({self._control_pil.width}×{self._control_pil.height})")
        except Exception as exc:
            QMessageBox.warning(self, "Control Image Error", str(exc))

    def _on_clear_control_image(self) -> None:
        self._control_pil = None
        self.lbl_ctrl_name.setText("None")

    # ------------------------------------------------------------------
    # Clean Shutdown
    # ------------------------------------------------------------------

    def closeEvent(self, event: Any) -> None:
        """Stop replay timers, cancel active generation, and join background threads on close."""
        self._stop_replay()
        self._stop_video_playback()
        self.engine.cancel()
        if hasattr(self, "_discovery_thread") and self._discovery_thread.isRunning():
            if not self._discovery_thread.wait(3000):
                self._discovery_thread.setParent(None)
                self._discovery_thread.finished.connect(self._discovery_thread.deleteLater)
        self._worker_thread.quit()
        self._worker_thread.wait(3000)
        super().closeEvent(event)


def main() -> int:
    """Launch the legacy Magic Mirror Qt viewer application and return its exit code."""
    configure_logging()
    install_qt_log_handler()
    app = QApplication(sys.argv)
    app.setApplicationName("Magic Mirror")
    app.setStyleSheet(DARK_STYLESHEET)

    win = MainWindow()
    win.show()
    return app.exec()


__all__ = [
    "INFERNO_LUT",
    "TEXT_QUICK_CHIPS",
    "CLASS_QUICK_CHIPS",
    "RESOLUTION_PRESETS",
    "FRAME_COUNTS",
    "pil_to_qpixmap",
    "blend_attention_heatmap",
    "save_frames_as_gif",
    "save_frames_as_mp4_fallback",
    "build_generate_request",
    "is_video_preset",
    "DARK_STYLESHEET",
    "GPUWorker",
    "ImageCanvas",
    "TileWidget",
    "TileGridViewport",
    "InfernoLegendBar",
    "XRayHeatmapWidget",
    "MaskCanvasWidget",
    "RuleItemWidget",
    "MainWindow",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
