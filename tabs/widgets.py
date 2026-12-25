"""Shared interactive visual widgets ported from classic viewer.py: MaskCanvasWidget, InfernoLegendBar, XRayHeatmapWidget."""
from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QFontMetrics,
    QKeySequence,
    QLinearGradient,
    QMouseEvent,
    QPainter,
    QPen,
    QPixmap,
    QShortcut,
)
from PySide6.QtWidgets import (
    QButtonGroup,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from xray import ConceptXRayResult

from .common import MAGIC_MIRROR_STYLE, _INFERNO, pil_to_qpixmap


class InfernoLegendBar(QWidget):
    """Horizontal Inferno color legend bar (0.0 -> 1.0) for 2D Brain X-Ray."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedHeight(16)

    def paintEvent(self, _event: Any) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = self.rect().adjusted(0, 2, 0, -2)
        grad = QLinearGradient(rect.left(), 0, rect.right(), 0)
        for i in range(0, 256, 16):
            r, g, b = _INFERNO[i]
            grad.setColorAt(i / 255.0, QColor(int(r), int(g), int(b)))
        r, g, b = _INFERNO[255]
        grad.setColorAt(1.0, QColor(int(r), int(g), int(b)))
        p.setPen(QPen(QColor("#2c344a"), 1))
        p.setBrush(QBrush(grad))
        p.drawRoundedRect(rect, 3, 3)


class XRayHeatmapWidget(QWidget):
    """
    Interactive Layer x Attention-Head Concept X-Ray Heatmap.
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
        if hit is None or hit == self._last_painted_cell:
            return
        self._last_painted_cell = hit
        li, hi = hit
        target = self.brush_scale if button == Qt.MouseButton.LeftButton else 1.0
        self.cell_sculpted.emit(li, hi, target)
        self.update()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() in (Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton):
            self._drag_button = event.button()
            self._last_painted_cell = None
            self._apply_brush_at(event.position(), event.button())
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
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
        self._drag_button = None
        self._last_painted_cell = None
        super().mouseReleaseEvent(event)

    def leaveEvent(self, event: Any) -> None:
        self._hover_cell = None
        self.update()
        super().leaveEvent(event)

    def paintEvent(self, _event: Any) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.fillRect(self.rect(), QColor("#0d1018"))

        if self.xray_result is None:
            p.setPen(QColor("#697592"))
            p.drawText(
                self.rect().adjusted(16, 16, -16, -16),
                Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                "Enter a concept word above and click “Scan X-Ray” to inspect cross-attention heads.\n\n"
                "Left-click/drag shrinks hot heads (strictly negative).\n"
                "Right-click/drag restores heads to 1.00.",
            )
            return

        res = self.xray_result
        n_layers = len(res.layer_names)
        max_heads = max(1, int(res.scores_norm.shape[1]))
        grid_w = max(40.0, float(self.width() - self._left_margin - self._right_margin))
        cell_w = grid_w / max_heads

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
                r, g, b = _INFERNO[int(round(score * 255.0))]
                rect = QRectF(
                    self._left_margin + hi * cell_w + 0.5,
                    y + 0.5,
                    max(2.0, cell_w - 1.0),
                    max(2.0, self._row_height - 1.0),
                )
                p.fillRect(rect, QColor(int(r), int(g), int(b)))

                scale = float(self.head_scales.get((li, hi), 1.0))
                if scale < 0.999:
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

        if self._hover_cell is not None:
            li, hi = self._hover_cell
            hrect = self._cell_rect(li, hi).adjusted(0.5, 0.5, -0.5, -0.5)
            p.setPen(QPen(QColor("#ffffff"), 1.8))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRect(hrect)


class MaskCanvasWidget(QWidget):
    """Displays a loaded reference image and supports painting a white inpaint mask (L-click paint, R-click erase)."""

    mask_changed = Signal()

    _MAX_UNDO = 25

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        fixed_height_bounds: bool = True,
    ) -> None:
        super().__init__(parent)
        self.base_pil: Image.Image | None = None
        self.mask_pil: Image.Image | None = None  # L mode, 0 = keep, 255 = inpaint
        self._mask_dirty: bool = False
        self._paint_enabled: bool = False
        self.brush_radius: int = 24
        self._drawing: bool = False
        self._draw_value: int = 255
        self._last_img_pt: tuple[float, float] | None = None
        self._hover_pos: QPointF | None = None
        self._display_rect = QRectF()
        self._undo_stack: list[Image.Image] = []
        self._zoom_mode: str = "fit"
        self._comp_pixmap: QPixmap | None = None

        self.setMouseTracking(True)
        if fixed_height_bounds:
            self.setMinimumHeight(110)
            self.setMaximumHeight(150)
            self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        else:
            self.setMinimumSize(320, 320)
            self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    @property
    def paint_enabled(self) -> bool:
        return self._paint_enabled

    @paint_enabled.setter
    def paint_enabled(self, enabled: bool) -> None:
        self.set_paint_enabled(enabled)

    def set_paint_enabled(self, enabled: bool) -> None:
        flag = bool(enabled)
        self._paint_enabled = flag
        self.setCursor(Qt.CursorShape.CrossCursor if flag else Qt.CursorShape.ArrowCursor)
        self.update()

    def set_zoom_mode(self, mode: str) -> None:
        self._zoom_mode = "100%" if mode == "100%" else "fit"
        self.update()

    def _invalidate_comp_cache(self) -> None:
        self._comp_pixmap = None

    def _push_undo_snapshot(self) -> None:
        if self.mask_pil is None:
            return
        self._undo_stack.append(self.mask_pil.copy())
        if len(self._undo_stack) > self._MAX_UNDO:
            del self._undo_stack[:-self._MAX_UNDO]

    def can_undo(self) -> bool:
        return bool(self._undo_stack)

    def undo_stroke(self) -> bool:
        if not self._undo_stack or self.base_pil is None:
            return False
        self.mask_pil = self._undo_stack.pop()
        extrema = self.mask_pil.getextrema()
        self._mask_dirty = bool(extrema and extrema[1] > 0)
        self._invalidate_comp_cache()
        self.update()
        self.mask_changed.emit()
        return True

    def set_image(self, img: Image.Image | None) -> None:
        self._undo_stack.clear()
        if img is None:
            self.base_pil = None
            self.mask_pil = None
            self._mask_dirty = False
        else:
            self.base_pil = img.convert("RGB")
            self.mask_pil = Image.new("L", self.base_pil.size, 0)
            self._mask_dirty = False
        self._invalidate_comp_cache()
        self.update()
        self.mask_changed.emit()

    def set_mask_pil(self, mask: Image.Image | None) -> None:
        """Replace the current mask with a PIL L-mode mask matching base_pil.size."""
        self._undo_stack.clear()
        if self.base_pil is None:
            self.mask_pil = None
            self._mask_dirty = False
        elif mask is None:
            self.mask_pil = Image.new("L", self.base_pil.size, 0)
            self._mask_dirty = False
        else:
            m = mask.convert("L")
            if m.size != self.base_pil.size:
                m = m.resize(self.base_pil.size, Image.Resampling.NEAREST)
            self.mask_pil = m
            extrema = self.mask_pil.getextrema()
            self._mask_dirty = bool(extrema and extrema[1] > 0)
        self._invalidate_comp_cache()
        self.update()
        self.mask_changed.emit()

    def clear_mask(self) -> None:
        if self.base_pil is not None:
            if self.has_mask_strokes():
                self._push_undo_snapshot()
            self.mask_pil = Image.new("L", self.base_pil.size, 0)
        else:
            self.mask_pil = None
        self._mask_dirty = False
        self._invalidate_comp_cache()
        self.update()
        self.mask_changed.emit()

    def has_mask_strokes(self) -> bool:
        if self.mask_pil is None or not self._mask_dirty:
            return False
        extrema = self.mask_pil.getextrema()
        return bool(extrema and extrema[1] > 0)

    def get_image_pil(self) -> Image.Image | None:
        return self.base_pil.copy() if self.base_pil is not None else None

    def get_mask_pil(self) -> Image.Image | None:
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
        scale = self.base_pil.width / max(1.0, self._display_rect.width())
        rad = max(2.0, self.brush_radius * scale * 0.5)
        draw.line([pt0, pt1], fill=val, width=int(round(rad * 2)))
        x1, y1 = pt1
        draw.ellipse([x1 - rad, y1 - rad, x1 + rad, y1 + rad], fill=val)
        extrema = self.mask_pil.getextrema()
        self._mask_dirty = bool(extrema and extrema[1] > 0)
        self._invalidate_comp_cache()
        self.update()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        self._hover_pos = event.position()
        if self._paint_enabled and self.base_pil is not None:
            if event.button() in (Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton):
                pt = self._widget_to_image(event.position())
                if pt is not None:
                    self._push_undo_snapshot()
                    self._drawing = True
                    self._draw_value = 255 if event.button() == Qt.MouseButton.LeftButton else 0
                    self._last_img_pt = pt
                    self._stamp_stroke(pt, pt, self._draw_value)
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        self._hover_pos = event.position()
        if self._drawing and self._paint_enabled and self._last_img_pt is not None:
            pt = self._widget_to_image(event.position())
            if pt is not None:
                self._stamp_stroke(self._last_img_pt, pt, self._draw_value)
                self._last_img_pt = pt
        elif self._paint_enabled and self.base_pil is not None:
            self.update()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._drawing:
            self._drawing = False
            self._last_img_pt = None
            self.mask_changed.emit()
        super().mouseReleaseEvent(event)

    def leaveEvent(self, event: Any) -> None:
        if self._hover_pos is not None:
            self._hover_pos = None
            if self._paint_enabled:
                self.update()
        super().leaveEvent(event)

    def _get_composite_pixmap(self) -> QPixmap:
        if self._comp_pixmap is not None:
            return self._comp_pixmap
        assert self.base_pil is not None
        vis = self.base_pil.copy()
        if self.mask_pil is not None and self.has_mask_strokes():
            base_arr = np.asarray(vis, dtype=np.float32)
            m_arr = (np.asarray(self.mask_pil, dtype=np.float32) / 255.0)[..., None]
            tint = np.array([152.0, 128.0, 255.0], dtype=np.float32)
            comp = np.clip(base_arr * (1.0 - 0.55 * m_arr) + tint * (0.55 * m_arr), 0, 255).astype(np.uint8)
            vis = Image.fromarray(comp, mode="RGB")
        self._comp_pixmap = pil_to_qpixmap(vis)
        return self._comp_pixmap

    def paintEvent(self, _event: Any) -> None:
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
                "No reference image loaded\n(Click Input Image… or right-click any tile → Use as Input Image)",
            )
            return

        pix = self._get_composite_pixmap()
        inner = rect.adjusted(4, 4, -4, -4)
        if self._zoom_mode == "100%":
            scaled = pix
        else:
            scaled = pix.scaled(
                inner.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        x = inner.left() + (inner.width() - scaled.width()) // 2
        y = inner.top() + (inner.height() - scaled.height()) // 2
        self._display_rect = QRectF(x, y, scaled.width(), scaled.height())
        p.drawPixmap(int(x), int(y), scaled)

        if self._paint_enabled:
            p.setPen(QPen(QColor("#7c6cff"), 1.5, Qt.PenStyle.DashLine))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRect(self._display_rect)

            if self._hover_pos is not None and self._display_rect.contains(self._hover_pos):
                r_px = max(2.0, float(self.brush_radius) * 0.5)
                p.save()
                p.setClipRect(self._display_rect)
                p.setPen(QPen(QColor("#c0c1ff"), 1.8))
                p.setBrush(QColor(124, 108, 255, 42))
                p.drawEllipse(self._hover_pos, r_px, r_px)
                p.restore()


class MaskEditorDialog(QDialog):
    """Full-size modal Inpainting Mask Studio dialog with Fit/100% zoom, hover ring, and stroke undo."""

    def __init__(
        self,
        base_pil: Image.Image,
        *,
        mask_pil: Image.Image | None = None,
        brush_radius: int = 24,
        strength: int = 75,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._base_pil = base_pil.convert("RGB")
        self._zoom_mode = "fit"

        self.setWindowTitle("Inpainting Mask Studio")
        self.setModal(True)
        self.setMinimumSize(760, 560)
        self.resize(920, 640)
        self.setStyleSheet(MAGIC_MIRROR_STYLE)

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(10)

        # 1) Modal Header Bar
        header = QFrame()
        header.setObjectName("TopBar")
        hl = QHBoxLayout(header)
        hl.setContentsMargins(12, 8, 12, 8)
        hl.setSpacing(8)

        lbl_title = QLabel("Inpainting Mask Studio")
        lbl_title.setObjectName("CardTitle")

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

        self.btn_undo = QPushButton("Undo")
        self.btn_undo.setObjectName("GhostBtn")
        self.btn_undo.setEnabled(False)
        self.btn_undo.setToolTip("Undo last mask stroke (Ctrl+Z)")
        self.btn_undo.clicked.connect(self._on_undo)

        self.btn_clear = QPushButton("Clear Mask")
        self.btn_clear.setObjectName("GhostBtn")
        self.btn_clear.clicked.connect(self._on_clear)

        self.btn_close_top = QPushButton("✕")
        self.btn_close_top.setObjectName("GhostBtn")
        self.btn_close_top.setFixedWidth(32)
        self.btn_close_top.setToolTip("Cancel (Esc)")
        self.btn_close_top.clicked.connect(self.reject)

        hl.addWidget(lbl_title)
        hl.addStretch(1)
        hl.addWidget(self.btn_zoom_fit)
        hl.addWidget(self.btn_zoom_100)
        hl.addSpacing(6)
        hl.addWidget(self.btn_undo)
        hl.addWidget(self.btn_clear)
        hl.addWidget(self.btn_close_top)
        root.addWidget(header)

        # 2) Spacious Central Mask Canvas
        self.scroll_area = QScrollArea()
        self.scroll_area.setObjectName("MetaCard")
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.scroll_area.setMinimumHeight(440)
        self.scroll_area.setFrameShape(QFrame.Shape.NoFrame)

        self.canvas = MaskCanvasWidget(fixed_height_bounds=False)
        self.canvas.set_image(self._base_pil)
        if mask_pil is not None:
            self.canvas.set_mask_pil(mask_pil)
        self.canvas.brush_radius = max(4, min(80, int(brush_radius)))
        self.canvas.set_paint_enabled(True)
        self.canvas.mask_changed.connect(self._sync_undo_state)
        self.scroll_area.setWidget(self.canvas)
        root.addWidget(self.scroll_area, 1)

        # 3) Bottom Tool Strip
        footer = QFrame()
        footer.setObjectName("BottomBar")
        fl = QHBoxLayout(footer)
        fl.setContentsMargins(10, 8, 10, 8)
        fl.setSpacing(8)

        self.btn_paint = QPushButton("Paint Mask")
        self.btn_paint.setObjectName("ChipBtn")
        self.btn_paint.setCheckable(True)
        self.btn_paint.setChecked(True)
        self.btn_paint.toggled.connect(self.canvas.set_paint_enabled)

        self.lbl_brush = QLabel(f"Mask Brush: {self.canvas.brush_radius}px")
        self.lbl_brush.setObjectName("MutedText")
        self.slider_brush = QSlider(Qt.Orientation.Horizontal)
        self.slider_brush.setRange(4, 80)
        self.slider_brush.setValue(self.canvas.brush_radius)
        self.slider_brush.setFixedWidth(84)
        self.slider_brush.valueChanged.connect(self._on_brush_changed)

        init_strength = max(5, min(100, int(strength)))
        self.lbl_strength = QLabel(f"Strength: {init_strength / 100.0:.2f}")
        self.lbl_strength.setObjectName("MutedText")
        self.slider_strength = QSlider(Qt.Orientation.Horizontal)
        self.slider_strength.setRange(5, 100)
        self.slider_strength.setValue(init_strength)
        self.slider_strength.setFixedWidth(84)
        self.slider_strength.valueChanged.connect(
            lambda v: self.lbl_strength.setText(f"Strength: {v / 100.0:.2f}")
        )

        lbl_hint = QLabel("Left-click paint, Right-click erase")
        lbl_hint.setObjectName("MutedText")

        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.setObjectName("GhostBtn")
        self.btn_cancel.clicked.connect(self.reject)

        self.btn_apply = QPushButton("Apply Mask")
        self.btn_apply.setObjectName("PrimaryBtn")
        self.btn_apply.clicked.connect(self.accept)

        fl.addWidget(self.btn_paint)
        fl.addWidget(self.lbl_brush)
        fl.addWidget(self.slider_brush)
        fl.addWidget(self.lbl_strength)
        fl.addWidget(self.slider_strength)
        fl.addWidget(lbl_hint)
        fl.addStretch(1)
        fl.addWidget(self.btn_cancel)
        fl.addWidget(self.btn_apply)
        root.addWidget(footer)

        self._undo_shortcut = QShortcut(QKeySequence("Ctrl+Z"), self)
        self._undo_shortcut.activated.connect(self._on_undo)

    @property
    def zoom_mode(self) -> str:
        return self._zoom_mode

    def set_zoom_mode(self, mode: str) -> None:
        self._zoom_mode = "100%" if mode == "100%" else "fit"
        self.btn_zoom_fit.setChecked(self._zoom_mode == "fit")
        self.btn_zoom_100.setChecked(self._zoom_mode == "100%")
        self.canvas.set_zoom_mode(self._zoom_mode)
        if self._zoom_mode == "100%":
            self.scroll_area.setWidgetResizable(False)
            w, h = self._base_pil.size
            self.canvas.setFixedSize(w + 16, h + 16)
        else:
            self.canvas.setMinimumSize(320, 320)
            self.canvas.setMaximumSize(16777215, 16777215)
            self.scroll_area.setWidgetResizable(True)
        self.canvas.update()

    def _on_brush_changed(self, val: int) -> None:
        self.canvas.brush_radius = int(val)
        self.lbl_brush.setText(f"Mask Brush: {val}px")
        self.canvas.update()

    def _on_undo(self) -> None:
        self.canvas.undo_stroke()
        self._sync_undo_state()

    def _on_clear(self) -> None:
        self.canvas.clear_mask()
        self._sync_undo_state()

    def _sync_undo_state(self) -> None:
        self.btn_undo.setEnabled(self.canvas.can_undo())

    def get_mask_pil(self) -> Image.Image | None:
        """Return PIL L-mode mask matching base_pil.size, or None if no strokes are painted."""
        return self.canvas.get_mask_pil()

    def get_brush_radius(self) -> int:
        return int(self.slider_brush.value())

    def get_strength(self) -> int:
        return int(self.slider_strength.value())
