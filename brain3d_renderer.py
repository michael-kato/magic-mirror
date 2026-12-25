"""QPainter rendering phases for Embedding3DCanvas (backdrop, primitives, labels, HUD)."""
from __future__ import annotations

import math
from typing import Any

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFontMetrics,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QRadialGradient,
)

from brain3d_scene import _inferno_color, _lerp_color

_HALO_SRC = QRectF(0.0, 0.0, 48.0, 48.0)


def get_halo_pixmap(halo_cache: dict[tuple[int, int, int], QPixmap], color: QColor) -> QPixmap:
    """Return a cached 48x48 radial halo sprite quantized to the top 4 bits of RGB."""
    key = (color.red() & 0xF0, color.green() & 0xF0, color.blue() & 0xF0)
    pix = halo_cache.get(key)
    if pix is None:
        size = 48
        half = size * 0.5
        pix = QPixmap(size, size)
        pix.fill(Qt.GlobalColor.transparent)
        hp = QPainter(pix)
        hp.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        grad = QRadialGradient(half, half, half)
        grad.setColorAt(0.0, QColor(key[0], key[1], key[2], 255))
        grad.setColorAt(1.0, QColor(key[0], key[1], key[2], 0))
        hp.setPen(Qt.PenStyle.NoPen)
        hp.setBrush(QBrush(grad))
        hp.drawEllipse(0, 0, size, size)
        hp.end()
        if len(halo_cache) >= 256:
            halo_cache.clear()
        halo_cache[key] = pix
    return pix


def draw_backdrop_and_dust(
    p: QPainter,
    canvas: Any,
    w_px: int,
    h_px: int,
    trig: tuple[float, float, float, float],
) -> None:
    """Draw the cached atmospheric gradient backdrop and floating cosmic dust."""
    w = float(w_px)
    h = float(h_px)
    p.drawPixmap(0, 0, canvas._get_bg_pixmap(w_px, h_px))

    dsx, dsy, dsz, _ = canvas._project_batch(canvas._dust_scaled, w, h, trig)
    p.setPen(Qt.PenStyle.NoPen)
    for sx, sy, sz, da in zip(dsx.tolist(), dsy.tolist(), dsz.tolist(), canvas._dust_alpha.tolist()):
        if 0.0 <= sx <= w and 0.0 <= sy <= h:
            a = int(255 * da * max(0.2, 1.0 - sz / 7.5))
            p.setBrush(QColor(175, 198, 255, a))
            p.drawEllipse(QPointF(sx, sy), 1.25, 1.25)


def _draw_billboard(
    p: QPainter,
    canvas: Any,
    it: dict[str, Any],
    depth_fade: float,
    deferred_labels: list[tuple[QPointF, float, str, bool, float, str]],
) -> None:
    """Draw a rounded 3D image-snippet billboard with glow halo and border."""
    pos: QPointF = it["pos"]
    sz_px: float = it["size"]
    pix: QPixmap = it["pixmap"]
    bc: QColor = it["border_color"]
    selected: bool = it.get("selected", False)
    hovered: bool = it.get("hovered", False)
    erased: bool = it.get("erased", False)
    half = sz_px * 0.5
    card_rect = QRectF(pos.x() - half, pos.y() - half, sz_px, sz_px)

    glow_r = half * (1.85 if (selected or hovered) else 1.45)
    halo_pix = canvas._get_halo_pixmap(bc)
    p.setOpacity(min(1.0, ((145 if (selected or hovered) else 76) * depth_fade) / 255.0))
    p.drawPixmap(
        QRectF(pos.x() - glow_r, pos.y() - glow_r, glow_r * 2.0, glow_r * 2.0),
        halo_pix,
        _HALO_SRC,
    )
    p.setOpacity(1.0)

    p.save()
    p.setOpacity(max(0.42, min(1.0, depth_fade + 0.12)))
    clip = QPainterPath()
    clip.addRoundedRect(card_rect, 7.0, 7.0)
    p.setClipPath(clip)
    p.drawPixmap(card_rect.toRect(), pix)
    p.restore()

    border_w = 2.4 if selected else (1.9 if hovered else 1.35)
    b_col = QColor(255, 255, 255, 240) if selected else QColor(bc.red(), bc.green(), bc.blue(), int(225 * depth_fade))
    if erased:
        p.setPen(QPen(QColor(255, 92, 120, 230), 2.0, Qt.PenStyle.DashLine))
    else:
        p.setPen(QPen(b_col, border_w))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawRoundedRect(card_rect, 7.0, 7.0)

    if sz_px >= 38.0:
        pip_col = QColor(70, 224, 205, 230) if it.get("tier") == "crisp" else QColor(145, 132, 255, 205)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(pip_col)
        p.drawEllipse(QPointF(card_rect.right() - 7.0, card_rect.top() + 7.0), 3.0, 3.0)

    lbl = it.get("label", "")
    if lbl:
        deferred_labels.append(
            (pos, half + 2.0, lbl, bool(selected or hovered or it.get("heat", 0) > 0.78), depth_fade, "billboard")
        )


def _draw_orb_or_star(
    p: QPainter,
    canvas: Any,
    it: dict[str, Any],
    kind: str,
    depth_fade: float,
    deferred_labels: list[tuple[QPointF, float, str, bool, float, str]],
) -> None:
    """Draw a glowing attention-head orb or embedding star primitive."""
    pos: QPointF = it["pos"]
    r: float = it["r"]
    base_c: QColor = it["color"]
    selected: bool = it.get("selected", False)
    hovered: bool = it.get("hovered", False)
    erased: bool = it.get("erased", False) or it.get("scale", 1.0) < 0.99
    resolving: bool = it.get("resolving", False)

    halo_r = r * (3.2 if (selected or hovered or it.get("highlight") or it.get("heat", 0) > 0.55) else 2.2)
    halo_pix = canvas._get_halo_pixmap(base_c)
    p.setOpacity(min(1.0, ((130 if (selected or hovered) else 72) * depth_fade) / 255.0))
    p.drawPixmap(
        QRectF(pos.x() - halo_r, pos.y() - halo_r, halo_r * 2.0, halo_r * 2.0),
        halo_pix,
        _HALO_SRC,
    )
    p.setOpacity(1.0)
    p.setPen(Qt.PenStyle.NoPen)

    if kind == "orb":
        core_grad = QRadialGradient(QPointF(pos.x() - r * 0.3, pos.y() - r * 0.35), r * 1.25)
        hi_c = _lerp_color(base_c, QColor(255, 255, 255), 0.65)
        hi_c.setAlpha(int(245 * depth_fade))
        mid_c = QColor(base_c)
        mid_c.setAlpha(int(225 * depth_fade))
        dk_c = _lerp_color(base_c, QColor(10, 12, 24), 0.55)
        dk_c.setAlpha(int(210 * depth_fade))
        core_grad.setColorAt(0.0, hi_c)
        core_grad.setColorAt(0.45, mid_c)
        core_grad.setColorAt(1.0, dk_c)
        p.setBrush(QBrush(core_grad))
        p.drawEllipse(pos, r, r)
    else:
        sc_c = QColor(base_c)
        sc_c.setAlpha(int((248 if (selected or hovered or it.get("highlight")) else 192) * depth_fade))
        p.setBrush(sc_c)
        p.drawEllipse(pos, r, r)

    if resolving:
        p.setPen(QPen(QColor(70, 224, 205, 210), 1.6, Qt.PenStyle.DotLine))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(pos, r + 5.5, r + 5.5)

    if erased:
        p.setPen(QPen(QColor(255, 92, 120, 210), 1.4, Qt.PenStyle.DashLine))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(pos, r + 4.0, r + 4.0)

    if selected or hovered:
        p.setPen(QPen(QColor(255, 255, 255, 235 if selected else 160), 1.8 if selected else 1.2))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(pos, r + 6.5, r + 6.5)

    lbl = it.get("label", "")
    if lbl:
        deferred_labels.append((pos, r, lbl, bool(selected or hovered or it.get("highlight")), depth_fade, kind))


def draw_scene_primitives(
    p: QPainter,
    canvas: Any,
    items: list[dict[str, Any]],
) -> list[tuple[QPointF, float, str, bool, float, str]]:
    """Dispatch depth-sorted scene primitives and collect deferred floating labels."""
    deferred_labels: list[tuple[QPointF, float, str, bool, float, str]] = []
    for it in items:
        kind = it["kind"]
        depth_fade = max(0.28, min(1.0, 1.25 - (it["z"] - (canvas.distance - 1.5)) * 0.24))

        if kind == "ring":
            p.setPen(QPen(it["color"], it["width"]))
            p.setBrush(Qt.BrushStyle.NoBrush)
            path = QPainterPath()
            pts = it["pts"]
            if pts:
                path.moveTo(pts[0])
                for pt in pts[1:]:
                    path.lineTo(pt)
                p.drawPath(path)

        elif kind == "line":
            c = QColor(it["color"])
            c.setAlpha(int(c.alpha() * depth_fade))
            p.setPen(QPen(c, it["width"]))
            p.drawLine(it["p1"], it["p2"])

        elif kind == "layer_label":
            c = QColor(150, 168, 210, int(130 * depth_fade))
            p.setPen(c)
            p.drawText(it["pos"], it["text"])

        elif kind == "billboard":
            _draw_billboard(p, canvas, it, depth_fade, deferred_labels)

        elif kind in ("orb", "star"):
            _draw_orb_or_star(p, canvas, it, kind, depth_fade, deferred_labels)

    return deferred_labels


def draw_deferred_labels(
    p: QPainter,
    canvas: Any,
    fm: QFontMetrics,
    deferred_labels: list[tuple[QPointF, float, str, bool, float, str]],
) -> None:
    """Draw non-occluded floating labels using 2D screen-space grid bucket collision checks."""
    cell_w = 64.0
    cell_h = 24.0
    label_grid: dict[tuple[int, int], list[QRectF]] = {}
    fm_ascent = fm.ascent()
    fm_height = fm.height()
    deferred_labels.sort(key=lambda x: (0 if x[3] else 1, -x[4]))
    label_widths = canvas._label_width_cache

    for pos, r, lbl, is_pill, depth_fade, kind in deferred_labels:
        tw = label_widths.get(lbl)
        if tw is None:
            tw = fm.horizontalAdvance(lbl)
            if len(label_widths) >= 2048:
                label_widths.clear()
            label_widths[lbl] = tw
        tx = pos.x() - tw * 0.5
        ty = pos.y() - r - 8.0
        rx = tx - 6.0
        ry = ty - fm_ascent - 2.0
        rw = tw + 12.0
        rh = fm_height + 4.0
        rect = QRectF(rx, ry, rw, rh)
        gx0 = int(math.floor(rx / cell_w))
        gx1 = int(math.floor((rx + rw) / cell_w))
        gy0 = int(math.floor(ry / cell_h))
        gy1 = int(math.floor((ry + rh) / cell_h))
        if not is_pill:
            occluded = False
            for gx in range(gx0, gx1 + 1):
                for gy in range(gy0, gy1 + 1):
                    bucket = label_grid.get((gx, gy))
                    if bucket is not None:
                        for pr in bucket:
                            if rect.intersects(pr):
                                occluded = True
                                break
                    if occluded:
                        break
                if occluded:
                    break
            if occluded:
                continue
        for gx in range(gx0, gx1 + 1):
            for gy in range(gy0, gy1 + 1):
                label_grid.setdefault((gx, gy), []).append(rect)
        if is_pill:
            p.setPen(QPen(QColor(255, 255, 255, 85), 1))
            p.setBrush(QColor(10, 14, 24, 228))
            p.drawRoundedRect(rect, 6, 6)
            p.setPen(QColor(248, 250, 255, 255))
        else:
            alpha_t = int(208 * depth_fade) if kind == "star" else int(230 * depth_fade)
            p.setPen(QColor(218, 228, 248, alpha_t))
        p.drawText(QPointF(tx, ty), lbl)


def draw_hud_overlay(p: QPainter, canvas: Any) -> None:
    """Draw the top-left Probe Mode badge or Inferno heatmap legend overlay."""
    if canvas.probe_mode and canvas.view_mode != "layers":
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(14, 42, 46, 220))
        badge = QRectF(12, 12, 278, 24)
        p.drawRoundedRect(badge, 8, 8)
        p.setPen(QColor("#5af2df"))
        p.drawText(badge, Qt.AlignmentFlag.AlignCenter, "◎ Probe Mode: Click space between words to blend")
    elif canvas.active_query and canvas.view_mode != "layers":
        leg_rect = QRectF(12, 12, 198, 24)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(12, 16, 28, 215))
        p.drawRoundedRect(leg_rect, 8, 8)
        p.setPen(QColor("#dbe4fa"))
        p.drawText(QPointF(20, 28), f"Heat: “{canvas.active_query[:18]}”")
        for bi in range(44):
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(_inferno_color(bi / 43.0))
            p.drawRect(QRectF(156 + bi, 20, 1.5, 8))


def render_canvas_frame(p: QPainter, canvas: Any) -> None:
    """Render a full 3D canvas frame across backdrop, primitives, labels, and HUD phases."""
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
    w_px = canvas.width()
    h_px = canvas.height()
    w = float(w_px)
    h = float(h_px)

    trig = canvas._camera_trig()
    draw_backdrop_and_dust(p, canvas, w_px, h_px, trig)

    if canvas.view_mode == "layers":
        items, hits = canvas._build_layers_scene(w, h, trig)
    else:
        items, hits = canvas._build_embedding_scene(w, h, trig)

    canvas._hit_targets = sorted(hits, key=lambda t: t["z"])
    items.sort(key=lambda d: d["z"], reverse=True)

    p.setFont(canvas._label_font)
    fm = QFontMetrics(canvas._label_font)
    deferred_labels = draw_scene_primitives(p, canvas, items)
    draw_deferred_labels(p, canvas, fm, deferred_labels)
    draw_hud_overlay(p, canvas)
