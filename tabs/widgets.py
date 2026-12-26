"""Shared interactive visual widgets: MaskCanvasWidget, InfernoLegendBar, XRayHeatmapWidget."""
from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from PySide6.QtCore import QEvent, QPointF, QRect, QRectF, QSize, Qt, Signal
from PySide6.QtGui import (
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
    QResizeEvent,
)
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QLabel,
    QPushButton,
    QSizePolicy,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from xray import ConceptXRayResult

from .common import _INFERNO, pil_to_qpixmap


class EmptyStateOverlay(QFrame):
    """Reusable dark-studio empty-state card with badge, heading, body, hint, and primary action button."""

    action_clicked = Signal()

    def __init__(
        self,
        badge: str,
        title: str,
        body: str,
        action_text: str,
        *,
        hint: str = "",
        action_object_name: str = "PrimaryBtn",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("EmptyStateOverlay")
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(20, 20, 20, 20)
        outer.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.card = QFrame(self)
        self.card.setObjectName("EmptyStateCard")
        self.card.setMaximumWidth(440)
        self.card.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)

        card_lay = QVBoxLayout(self.card)
        card_lay.setContentsMargins(24, 22, 24, 22)
        card_lay.setSpacing(10)
        card_lay.setAlignment(Qt.AlignmentFlag.AlignHCenter)

        self.lbl_badge = QLabel(badge)
        self.lbl_badge.setObjectName("EmptyStateBadge")
        self.lbl_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_badge.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        card_lay.addWidget(self.lbl_badge, 0, Qt.AlignmentFlag.AlignHCenter)

        self.lbl_title = QLabel(title)
        self.lbl_title.setObjectName("EmptyStateTitle")
        self.lbl_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_title.setWordWrap(True)
        card_lay.addWidget(self.lbl_title)

        self.lbl_body = QLabel(body)
        self.lbl_body.setObjectName("EmptyStateBody")
        self.lbl_body.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_body.setWordWrap(True)
        card_lay.addWidget(self.lbl_body)

        self.btn_action = QPushButton(action_text)
        self.btn_action.setObjectName(action_object_name)
        self.btn_action.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_action.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        self.btn_action.clicked.connect(self.action_clicked.emit)
        card_lay.addSpacing(4)
        card_lay.addWidget(self.btn_action, 0, Qt.AlignmentFlag.AlignHCenter)

        self.lbl_hint = QLabel(hint)
        self.lbl_hint.setObjectName("EmptyStateHint")
        self.lbl_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_hint.setWordWrap(True)
        self.lbl_hint.setVisible(bool(hint))
        card_lay.addWidget(self.lbl_hint)

        outer.addWidget(self.card, 0, Qt.AlignmentFlag.AlignCenter)

    def set_action_enabled(self, enabled: bool) -> None:
        self.btn_action.setEnabled(bool(enabled))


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
    cells_sculpted = Signal(object)  # list[tuple[int, int, float]]

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.xray_result: ConceptXRayResult | None = None
        self.head_scales: dict[tuple[int, int], float] = {}
        self.brush_scale: float = 0.20
        self._hover_cell: tuple[int, int] | None = None
        self._drag_button: Qt.MouseButton | None = None
        self._last_painted_cell: tuple[int, int] | None = None
        self._pending_stroke: dict[tuple[int, int], float] = {}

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
        if xray_result is not self.xray_result:
            self._reset_drag_state()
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

    def _reset_drag_state(self) -> None:
        self._drag_button = None
        self._last_painted_cell = None
        self._pending_stroke.clear()
        self.update()

    def _effective_scale(self, li: int, hi: int) -> float:
        key = (li, hi)
        if key in self._pending_stroke:
            return float(self._pending_stroke[key])
        return float(self.head_scales.get(key, 1.0))

    def _apply_brush_at(self, pos: QPointF, button: Qt.MouseButton) -> None:
        hit = self._hit_test(pos)
        if hit is None or hit == self._last_painted_cell:
            return
        self._last_painted_cell = hit
        li, hi = hit
        target = self.brush_scale if button == Qt.MouseButton.LeftButton else 1.0
        self._pending_stroke[(li, hi)] = target
        self.update()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() in (Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton):
            self._drag_button = event.button()
            self._last_painted_cell = None
            self._pending_stroke.clear()
            self._apply_brush_at(event.position(), event.button())
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        pos = event.position()
        hit = self._hit_test(pos)
        if hit != self._hover_cell:
            self._hover_cell = hit
            self.update()

        if self._drag_button is not None:
            if bool(event.buttons() & self._drag_button):
                self._apply_brush_at(pos, self._drag_button)
            else:
                self._reset_drag_state()

        if hit is not None and self.xray_result is not None:
            li, hi = hit
            lname = self.xray_result.layer_names[li]
            score = float(self.xray_result.scores_norm[li, hi])
            raw = float(self.xray_result.scores_raw[li, hi])
            scale = self._effective_scale(li, hi)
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
        if self._drag_button is not None and event.button() == self._drag_button:
            batch = [(li, hi, scale) for (li, hi), scale in self._pending_stroke.items()]
            self._drag_button = None
            self._last_painted_cell = None
            self._pending_stroke.clear()
            self.update()
            if batch:
                self.cells_sculpted.emit(batch)
        super().mouseReleaseEvent(event)

    def leaveEvent(self, event: Any) -> None:
        self._hover_cell = None
        if self._drag_button is not None and not bool(QApplication.mouseButtons() & self._drag_button):
            self._reset_drag_state()
        else:
            self.update()
        super().leaveEvent(event)

    def changeEvent(self, event: QEvent) -> None:
        if event.type() == QEvent.Type.EnabledChange and not self.isEnabled():
            self._reset_drag_state()
        super().changeEvent(event)

    def focusOutEvent(self, event: Any) -> None:
        self._reset_drag_state()
        super().focusOutEvent(event)

    def hideEvent(self, event: Any) -> None:
        self._reset_drag_state()
        super().hideEvent(event)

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

                scale = self._effective_scale(li, hi)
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
    _MASK_TINT_COLOR = QColor(152, 128, 255, 140)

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
        self._base_pix: QPixmap | None = None
        self._scaled_base_pix: QPixmap | None = None
        self._mask_overlay: QImage | None = None
        self._cached_inner_size = QSize()

        self.setMinimumHeight(110)
        self.setMaximumHeight(150)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)

    def _inner_rect(self) -> QRect:
        return self.rect().adjusted(5, 5, -5, -5)

    def _invalidate_display_caches(self) -> None:
        self._scaled_base_pix = None
        self._mask_overlay = None
        self._cached_inner_size = QSize()

    def _rebuild_mask_overlay(self, w: int, h: int) -> None:
        if w <= 0 or h <= 0:
            self._mask_overlay = None
            return
        if not self._mask_dirty or self.mask_pil is None:
            overlay = QImage(w, h, QImage.Format.Format_ARGB32_Premultiplied)
            overlay.fill(Qt.GlobalColor.transparent)
            self._mask_overlay = overlay
            return
        small_mask = self.mask_pil.resize((w, h), Image.Resampling.BILINEAR)
        m = np.asarray(small_mask, dtype=np.float32) / 255.0
        alpha = np.clip(np.round(m * self._MASK_TINT_COLOR.alpha()), 0, 255).astype(np.uint8)
        rgba = np.empty((h, w, 4), dtype=np.uint8)
        rgba[..., 0] = self._MASK_TINT_COLOR.red()
        rgba[..., 1] = self._MASK_TINT_COLOR.green()
        rgba[..., 2] = self._MASK_TINT_COLOR.blue()
        rgba[..., 3] = alpha
        self._mask_overlay = QImage(
            rgba.data, w, h, w * 4, QImage.Format.Format_RGBA8888
        ).convertToFormat(QImage.Format.Format_ARGB32_Premultiplied)

    def _ensure_display_caches(self) -> None:
        if self.base_pil is None or self._base_pix is None or self._base_pix.isNull():
            self._invalidate_display_caches()
            self._display_rect = QRectF()
            return
        inner = self._inner_rect()
        if inner.width() <= 0 or inner.height() <= 0:
            self._invalidate_display_caches()
            self._display_rect = QRectF()
            return
        if (
            self._scaled_base_pix is not None
            and self._mask_overlay is not None
            and self._cached_inner_size == inner.size()
        ):
            return
        scaled = self._base_pix.scaled(
            inner.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        x = inner.left() + (inner.width() - scaled.width()) // 2
        y = inner.top() + (inner.height() - scaled.height()) // 2
        self._scaled_base_pix = scaled
        self._cached_inner_size = QSize(inner.size())
        self._display_rect = QRectF(x, y, scaled.width(), scaled.height())
        self._rebuild_mask_overlay(scaled.width(), scaled.height())

    def set_image(self, img: Image.Image | None) -> None:
        if img is None:
            self.base_pil = None
            self.mask_pil = None
            self._base_pix = None
            self._mask_dirty = False
            self._display_rect = QRectF()
        else:
            self.base_pil = img.convert("RGB")
            self.mask_pil = Image.new("L", self.base_pil.size, 0)
            self._base_pix = pil_to_qpixmap(self.base_pil)
            self._mask_dirty = False
        self._invalidate_display_caches()
        self.update()
        self.mask_changed.emit()

    def clear_mask(self) -> None:
        if self.base_pil is not None:
            self.mask_pil = Image.new("L", self.base_pil.size, 0)
        else:
            self.mask_pil = None
        self._mask_dirty = False
        if self._mask_overlay is not None:
            self._mask_overlay.fill(Qt.GlobalColor.transparent)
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
        if self._mask_overlay is None:
            self._ensure_display_caches()
        draw = ImageDraw.Draw(self.mask_pil)
        scale = self.base_pil.width / max(1.0, self._display_rect.width())
        rad = max(2.0, self.brush_radius * scale * 0.5)
        draw.line([pt0, pt1], fill=val, width=int(round(rad * 2)))
        x1, y1 = pt1
        draw.ellipse([x1 - rad, y1 - rad, x1 + rad, y1 + rad], fill=val)

        if self._mask_overlay is not None and not self._mask_overlay.isNull():
            bw, bh = self.base_pil.size
            sx = self._mask_overlay.width() / max(1.0, float(bw))
            sy = self._mask_overlay.height() / max(1.0, float(bh))
            p0 = QPointF(pt0[0] * sx, pt0[1] * sy)
            p1 = QPointF(pt1[0] * sx, pt1[1] * sy)
            disp_rad = max(1.0, rad * sx)

            op = QPainter(self._mask_overlay)
            op.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            if val > 0:
                op.setCompositionMode(QPainter.CompositionMode.CompositionMode_Source)
                color = self._MASK_TINT_COLOR
            else:
                op.setCompositionMode(QPainter.CompositionMode.CompositionMode_Clear)
                color = QColor(0, 0, 0, 0)

            if p0 == p1:
                op.setPen(Qt.PenStyle.NoPen)
                op.setBrush(color)
                op.drawEllipse(p1, disp_rad, disp_rad)
            else:
                pen = QPen(
                    color,
                    disp_rad * 2.0,
                    Qt.PenStyle.SolidLine,
                    Qt.PenCapStyle.RoundCap,
                    Qt.PenJoinStyle.RoundJoin,
                )
                op.setPen(pen)
                op.drawLine(p0, p1)
            op.end()

        self._mask_dirty = True
        self.update()

    def resizeEvent(self, event: QResizeEvent) -> None:
        if self._cached_inner_size != self._inner_rect().size():
            self._invalidate_display_caches()
        super().resizeEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:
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
        if self._drawing and self.paint_enabled and self._last_img_pt is not None:
            pt = self._widget_to_image(event.position())
            if pt is not None:
                self._stamp_stroke(self._last_img_pt, pt, self._draw_value)
                self._last_img_pt = pt
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._drawing:
            self._drawing = False
            self._last_img_pt = None
            self.mask_changed.emit()
        super().mouseReleaseEvent(event)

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

        self._ensure_display_caches()
        if self._scaled_base_pix is None:
            return

        x = int(self._display_rect.left())
        y = int(self._display_rect.top())
        p.drawPixmap(x, y, self._scaled_base_pix)
        if self._mask_dirty and self._mask_overlay is not None:
            p.drawImage(x, y, self._mask_overlay)

        if self.paint_enabled:
            p.setPen(QPen(QColor("#7c6cff"), 1.5, Qt.PenStyle.DashLine))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRect(self._display_rect)
