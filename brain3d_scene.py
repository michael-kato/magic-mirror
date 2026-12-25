"""Pure 3D scene builders and color utilities for Embedding3DCanvas."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from PySide6.QtCore import QPointF
from PySide6.QtGui import QColor

# Category colors for semantic browsing when no active word-search heatmap is applied
CAT_COLORS: dict[str, QColor] = {
    "color": QColor(255, 138, 92),
    "light": QColor(255, 224, 102),
    "material": QColor(96, 224, 232),
    "nature": QColor(78, 224, 152),
    "place": QColor(112, 162, 255),
    "style": QColor(198, 124, 255),
    "artifact": QColor(255, 92, 124),
    "other": QColor(175, 190, 220),
}

CAT_LABELS: dict[str, str] = {
    "color": "Color",
    "light": "Lighting",
    "material": "Material",
    "nature": "Nature",
    "place": "Place / Object",
    "style": "Art Style",
    "artifact": "Artifact / Flaw",
    "other": "Concept",
}


def _lerp_color(c1: QColor, c2: QColor, t: float) -> QColor:
    t = max(0.0, min(1.0, float(t)))
    return QColor(
        int(c1.red() + (c2.red() - c1.red()) * t),
        int(c1.green() + (c2.green() - c1.green()) * t),
        int(c1.blue() + (c2.blue() - c1.blue()) * t),
        int(c1.alpha() + (c2.alpha() - c1.alpha()) * t),
    )


def _inferno_color_compute(t: float) -> QColor:
    """Smooth Inferno-like heatmap ramp in [0, 1]: deep indigo -> magenta -> ember -> blazing gold."""
    t = max(0.0, min(1.0, float(t)))
    stops = (
        (0.00, QColor(36, 44, 88)),
        (0.28, QColor(110, 34, 146)),
        (0.55, QColor(208, 66, 94)),
        (0.80, QColor(252, 154, 48)),
        (1.00, QColor(255, 246, 174)),
    )
    for i in range(len(stops) - 1):
        t0, c0 = stops[i]
        t1, c1 = stops[i + 1]
        if t <= t1:
            frac = (t - t0) / max(t1 - t0, 1e-6)
            return _lerp_color(c0, c1, frac)
    return stops[-1][1]


_INFERNO_LUT: tuple[QColor, ...] = tuple(_inferno_color_compute(i / 255.0) for i in range(256))


def _inferno_color(t: float) -> QColor:
    """Fast LUT lookup for smooth Inferno-like heatmap ramp in [0, 1]."""
    idx = int(t * 255.0 + 0.5)
    if idx <= 0:
        return _INFERNO_LUT[0]
    if idx >= 255:
        return _INFERNO_LUT[255]
    return _INFERNO_LUT[idx]


# ------------------------------------------------------------------
# 3D Layers Scene Builder
# ------------------------------------------------------------------


def _build_layer_heads(
    canvas: Any,
    li: int,
    n_layers: int,
    frac: float,
    y: float,
    radius: float,
    layer_names: list[str],
    n_h: int,
    entry_map: dict[tuple[int, int], Any],
    max_energy: float,
    is_demo: bool,
    prev_ring: list[tuple[float, float, float, float]] | None,
    w: float,
    h: float,
    trig: tuple[float, float, float, float],
    draw_items: list[dict[str, Any]],
    hit_targets: list[dict[str, Any]],
) -> list[tuple[float, float, float, float]]:
    """Build head orb and vertical connection primitives for one cross-attention layer."""
    cur_ring_pts: list[tuple[float, float, float, float]] = []
    for hi in range(n_h):
        ang = (hi / max(1, n_h)) * math.pi * 2.0 + li * 0.18
        sx, sy, sz, sc = canvas._project(math.cos(ang) * radius, y, math.sin(ang) * radius, w, h, trig)
        cur_ring_pts.append((sx, sy, sz, sc))

        entry = entry_map.get((li, hi))
        scale_val = float(canvas.head_scales.get((li, hi), 1.0))
        heat = canvas._head_heat(li, hi, entry)
        if is_demo:
            heat = max(0.0, 0.5 + 0.5 * math.sin(li * 0.7 + hi * 1.1 + canvas.pulse_phase * 0.4) - 0.4)

        e_frac = (entry.total_energy / max_energy) if entry is not None else 0.7
        base_r = (0.048 + 0.036 * e_frac) * sc
        if heat > 0.45:
            base_r *= 1.0 + 0.35 * heat + (0.08 * math.sin(canvas.pulse_phase + hi) if not is_demo else 0.0)
        if scale_val < 0.99:
            base_r *= 0.62 + 0.38 * scale_val
        base_r = max(4.5, min(26.0, base_r))

        base_col = _lerp_color(QColor(118, 108, 255), QColor(56, 214, 196), frac)
        orb_col = _lerp_color(base_col, _inferno_color(heat), min(1.0, heat * 1.15)) if heat > 0.15 else base_col
        if scale_val < 0.99:
            orb_col = _lerp_color(QColor(255, 92, 118, 135), orb_col, scale_val * 0.5)

        key = ("head", li, hi)
        short_words = ", ".join(word for word, _ in entry.axes[0].pos_words[:3]) if (entry and entry.axes) else ""
        info = {
            "kind": "head",
            "key": key,
            "layer_idx": li,
            "layer_name": layer_names[li],
            "total_layers": n_layers,
            "head_idx": hi,
            "entry": entry,
            "heat": heat,
            "scale": scale_val,
            "short_words": short_words,
            "prompt": short_words,
            "is_demo": is_demo,
        }

        if prev_ring is not None:
            pj = int((hi / max(1, n_h)) * len(prev_ring)) % len(prev_ring)
            px, py, pz, _ = prev_ring[pj]
            pulse = 0.5 + 0.5 * math.sin(canvas.pulse_phase * 1.3 - frac * 6.0 + hi)
            alpha = int(18 + (58 * heat) + (42 * pulse if canvas.is_generating else 0))
            if scale_val < 0.5:
                alpha = int(alpha * 0.25)
            tcol = QColor(255, 200, 110, min(190, alpha)) if heat > 0.45 else QColor(110, 160, 255, min(140, alpha))
            draw_items.append(
                {
                    "kind": "line",
                    "z": (sz + pz) * 0.5 + 0.14,
                    "p1": QPointF(px, py),
                    "p2": QPointF(sx, sy),
                    "color": tcol,
                    "width": 1.0 + 1.4 * heat,
                }
            )

        draw_items.append(
            {
                "kind": "orb",
                "z": sz,
                "pos": QPointF(sx, sy),
                "r": base_r,
                "color": orb_col,
                "heat": heat,
                "scale": scale_val,
                "selected": key == canvas.selected_key,
                "hovered": key == canvas.hover_key,
                "label": short_words if (key == canvas.selected_key or key == canvas.hover_key) else "",
                "info": info,
            }
        )
        hit_targets.append({"pos": QPointF(sx, sy), "r": max(11.0, base_r + 4.0), "z": sz, "info": info})
    return cur_ring_pts


def build_layers_scene(
    canvas: Any,
    w: float,
    h: float,
    trig: tuple[float, float, float, float] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Build 3D stacked cross-attention layer tower primitives, hit targets, and visible word nodes."""
    if trig is None:
        trig = canvas._camera_trig()
    draw_items: list[dict[str, Any]] = []
    hit_targets: list[dict[str, Any]] = []

    if canvas.dict_res is not None:
        layer_names = canvas.dict_res.layer_names
        layer_heads = canvas.dict_res.layer_heads
        entry_map = canvas.dict_res.entry_map
        is_demo = False
    elif canvas.xray_res is not None:
        layer_names = canvas.xray_res.layer_names
        layer_heads = canvas.xray_res.layer_heads
        entry_map = {}
        is_demo = False
    else:
        layer_names = [f"Layer {i + 1}" for i in range(canvas._demo_layers)]
        layer_heads = [canvas._demo_heads] * canvas._demo_layers
        entry_map = {}
        is_demo = True

    n_layers = max(1, len(layer_names))
    y_span = 1.95
    ring_positions: list[list[tuple[float, float, float, float]]] = []

    spine_pts = [
        canvas._project(0.0, -y_span * 0.56, 0.0, w, h, trig),
        canvas._project(0.0, y_span * 0.56, 0.0, w, h, trig),
    ]
    draw_items.append(
        {
            "kind": "line",
            "z": (spine_pts[0][2] + spine_pts[1][2]) * 0.5 + 0.5,
            "p1": QPointF(spine_pts[0][0], spine_pts[0][1]),
            "p2": QPointF(spine_pts[1][0], spine_pts[1][1]),
            "color": QColor(120, 140, 220, 38),
            "width": 1.6,
        }
    )

    max_energy = 1.0
    if canvas.dict_res and canvas.dict_res.entries:
        max_energy = max(e.total_energy for e in canvas.dict_res.entries) or 1.0

    for li in range(n_layers):
        frac = li / max(1, n_layers - 1)
        y = -y_span * 0.5 + frac * y_span
        radius = 0.88 + 0.16 * math.cos(frac * math.pi * 2.0)

        segs = 44
        pts_2d = []
        z_avg = 0.0
        for si in range(segs + 1):
            ang = (si / segs) * math.pi * 2.0
            sx, sy, sz, _ = canvas._project(math.cos(ang) * radius, y, math.sin(ang) * radius, w, h, trig)
            pts_2d.append(QPointF(sx, sy))
            z_avg += sz
        z_avg /= len(pts_2d)

        ring_col = _lerp_color(QColor(82, 128, 255, 62), QColor(56, 214, 196, 62), frac)
        draw_items.append({"kind": "ring", "z": z_avg + 0.08, "pts": pts_2d, "color": ring_col, "width": 1.25})

        stride = 1 if n_layers <= 16 else (2 if n_layers <= 28 else 4)
        if li % stride == 0 or li == n_layers - 1:
            lx, ly, lz, _ = canvas._project(-radius - 0.18, y, 0.0, w, h, trig)
            label_txt = "Input" if li == 0 else ("Output" if li == n_layers - 1 else f"L{li + 1}")
            draw_items.append({"kind": "layer_label", "z": lz + 0.2, "pos": QPointF(lx, ly), "text": label_txt})

        prev_ring = ring_positions[-1] if (li > 0 and ring_positions) else None
        cur_ring_pts = _build_layer_heads(
            canvas, li, n_layers, frac, y, radius, layer_names, layer_heads[li], entry_map,
            max_energy, is_demo, prev_ring, w, h, trig, draw_items, hit_targets,
        )
        ring_positions.append(cur_ring_pts)

    return draw_items, hit_targets, []


# ------------------------------------------------------------------
# 3D Embedding & Neighborhood Scene Builder
# ------------------------------------------------------------------


def _build_demo_constellation(
    canvas: Any,
    w: float,
    h: float,
    trig: tuple[float, float, float, float],
    q_typed: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build deterministic demo constellation before a model is scanned."""
    draw_items: list[dict[str, Any]] = []
    hit_targets: list[dict[str, Any]] = []
    rng = np.random.default_rng(77)
    cats = ["nature", "light", "color", "material", "place", "style", "artifact"]
    demo_words = [
        ("forest", "nature"), ("ocean", "nature"), ("volcano", "nature"), ("jellyfish", "nature"),
        ("glow", "light"), ("moonlight", "light"), ("aurora", "light"), ("neon", "light"),
        ("emerald", "color"), ("crimson", "color"), ("gold", "color"), ("indigo", "color"),
        ("glass", "material"), ("marble", "material"), ("chrome", "material"), ("silk", "material"),
        ("cathedral", "place"), ("temple", "place"), ("city", "place"), ("lighthouse", "place"),
        ("anime", "style"), ("watercolor", "style"), ("oil painting", "style"), ("cinema", "style"),
        ("watermark", "artifact"), ("blurry", "artifact"), ("text", "artifact"), ("grid", "artifact"),
    ]
    for word, cat in demo_words:
        ci = cats.index(cat)
        ang = (ci / len(cats)) * math.pi * 2.0 + rng.uniform(-0.35, 0.35)
        rad = 0.72 + rng.uniform(-0.22, 0.28)
        wy = rng.uniform(-0.55, 0.55)
        sx, sy, sz, sc = canvas._project(math.cos(ang) * rad, wy, math.sin(ang) * rad, w, h, trig)
        col = CAT_COLORS.get(cat, CAT_COLORS["other"])
        erased = canvas._is_word_erased(word)
        r = max(4.5, min(14.0, 0.032 * sc))
        info = {
            "kind": "word",
            "key": ("word", word),
            "word": word,
            "category": cat,
            "heat": 0.4,
            "weight_energy": 0.5,
            "erased": erased,
            "is_demo": True,
        }
        draw_items.append(
            {
                "kind": "star",
                "z": sz,
                "pos": QPointF(sx, sy),
                "r": r,
                "color": QColor(255, 92, 118, 90) if erased else col,
                "highlight": bool(q_typed and q_typed in word),
                "heat": 0.0,
                "erased": erased,
                "selected": info["key"] == canvas.selected_key,
                "hovered": info["key"] == canvas.hover_key,
                "label": word,
                "info": info,
            }
        )
        hit_targets.append({"pos": QPointF(sx, sy), "r": max(12.0, r + 5.0), "z": sz, "info": info})
    return draw_items, hit_targets


def _collect_embedding_nodes(
    canvas: Any,
) -> tuple[list[tuple[int, str, str, tuple[float, float, float], float, float]], np.ndarray | None]:
    """Gather node metadata and 3D coordinates from the active Atlas or Galaxy."""
    nodes_to_draw: list[tuple[int, str, str, tuple[float, float, float], float, float]] = []
    coords_arr: np.ndarray | None = None
    if canvas.atlas is not None:
        heat_arr = (
            canvas.heatmap_values
            if (canvas.heatmap_values is not None and len(canvas.heatmap_values) == len(canvas.atlas.words))
            else canvas.atlas.weight_energy
        )
        if canvas.view_mode == "neighborhood" and canvas.nbr_indices is not None and canvas.nbr_coords is not None:
            valid_pos: list[int] = []
            for pos_i, idx in enumerate(canvas.nbr_indices):
                if idx < len(canvas.atlas.words):
                    xyz = canvas.nbr_coords[pos_i]
                    valid_pos.append(pos_i)
                    nodes_to_draw.append(
                        (
                            idx,
                            canvas.atlas.words[idx],
                            canvas.atlas.categories[idx],
                            (float(xyz[0]), float(xyz[1]), float(xyz[2])),
                            float(heat_arr[idx]),
                            float(canvas.atlas.weight_energy[idx]),
                        )
                    )
            if valid_pos:
                coords_arr = np.asarray(canvas.nbr_coords, dtype=np.float64)[valid_pos]
        else:
            n_words = len(canvas.atlas.words)
            for idx in range(n_words):
                xyz = canvas.atlas.global_coords[idx]
                nodes_to_draw.append(
                    (
                        idx,
                        canvas.atlas.words[idx],
                        canvas.atlas.categories[idx],
                        (float(xyz[0]), float(xyz[1]), float(xyz[2])),
                        float(heat_arr[idx]),
                        float(canvas.atlas.weight_energy[idx]),
                    )
                )
            if n_words > 0:
                coords_arr = np.asarray(canvas.atlas.global_coords[:n_words], dtype=np.float64)
    elif canvas.galaxy is not None:
        for idx, st in enumerate(canvas.galaxy.stars):
            nodes_to_draw.append((idx, st.word, st.category, st.pos, 0.35, 0.5))
        if nodes_to_draw:
            coords_arr = np.array([n[3] for n in nodes_to_draw], dtype=np.float64)
    return nodes_to_draw, coords_arr


def _build_axis_crosshair(
    canvas: Any,
    w: float,
    h: float,
    trig: tuple[float, float, float, float],
) -> list[dict[str, Any]]:
    """Build subtle 3D coordinate axis crosshair lines."""
    items: list[dict[str, Any]] = []
    origin = canvas._project(0.0, 0.0, 0.0, w, h, trig)
    for axis_end, col in (
        ((1.15, 0.0, 0.0), QColor(120, 145, 220, 26)),
        ((0.0, 1.15, 0.0), QColor(70, 210, 195, 26)),
        ((0.0, 0.0, 1.15), QColor(190, 120, 255, 26)),
    ):
        p_end = canvas._project(*axis_end, w, h, trig)
        items.append(
            {
                "kind": "line",
                "z": (origin[2] + p_end[2]) * 0.5 + 0.8,
                "p1": QPointF(origin[0], origin[1]),
                "p2": QPointF(p_end[0], p_end[1]),
                "color": col,
                "width": 1.0,
            }
        )
    return items


def _build_embedding_node_item(
    canvas: Any,
    rank_i: int,
    node: tuple[int, str, str, tuple[float, float, float], float, float],
    proj: tuple[float, float, float, float],
    q_typed: str,
    q_active: str,
    has_heatmap: bool,
    center_proj: tuple[float, float, float] | None,
    draw_items: list[dict[str, Any]],
    hit_targets: list[dict[str, Any]],
    visible_nodes: list[dict[str, Any]],
) -> None:
    """Append draw primitives and hit targets for a single projected embedding word node."""
    atlas_idx, word, cat, pos3, heat, w_energy = node
    sx, sy, sz, sc = proj
    wl = word.lower()

    is_exact = bool(q_active and wl == q_active) or bool(q_typed and q_typed in wl)
    erased = canvas._is_word_erased(word)
    key = ("word", wl)
    is_sel = key == canvas.selected_key
    is_hov = key == canvas.hover_key
    is_resolving = wl in canvas.resolving_keys
    snip = canvas.snippets.get(wl)

    if erased:
        col = QColor(255, 86, 112, 130)
    elif is_exact:
        col = QColor(255, 246, 174)
    elif has_heatmap:
        col = _inferno_color(heat)
    else:
        cat_c = CAT_COLORS.get(cat, CAT_COLORS["other"])
        col = _lerp_color(cat_c, QColor(255, 244, 195), max(0.0, (w_energy - 0.55) * 0.65))

    info = {
        "kind": "word",
        "key": key,
        "atlas_idx": atlas_idx,
        "word": word,
        "category": cat,
        "heat": heat,
        "weight_energy": w_energy,
        "pos3": pos3,
        "erased": erased,
        "snippet_tier": snip[0] if snip else None,
        "snippet_pil": snip[2] if snip else None,
        "is_demo": False,
    }
    visible_nodes.append({"word": word, "sx": sx, "sy": sy, "sz": sz, "heat": heat, "selected": is_sel})

    if center_proj is not None and 0 < rank_i <= 14:
        a_f = int(28 + 85 * heat)
        draw_items.append(
            {
                "kind": "line",
                "z": (sz + center_proj[2]) * 0.5 + 0.12,
                "p1": QPointF(center_proj[0], center_proj[1]),
                "p2": QPointF(sx, sy),
                "color": QColor(255, 198, 108, min(145, a_f)),
                "width": 0.9 + 1.1 * heat,
            }
        )

    _append_embedding_billboard_or_star(
        canvas, word, sx, sy, sz, sc, heat, col, snip,
        is_sel, is_hov, is_exact, is_resolving, erased, has_heatmap,
        info, draw_items, hit_targets,
    )


def _append_embedding_billboard_or_star(
    canvas: Any,
    word: str,
    sx: float,
    sy: float,
    sz: float,
    sc: float,
    heat: float,
    col: QColor,
    snip: Any,
    is_sel: bool,
    is_hov: bool,
    is_exact: bool,
    is_resolving: bool,
    erased: bool,
    has_heatmap: bool,
    info: dict[str, Any],
    draw_items: list[dict[str, Any]],
    hit_targets: list[dict[str, Any]],
) -> None:
    """Append either a 3D billboard card or glowing star primitive for an embedding node."""
    if canvas.show_billboards and (snip is not None):
        tier, pix, _ = snip
        base_card = (0.145 + 0.085 * heat) * sc * canvas.billboard_scale
        if is_sel or is_hov:
            base_card *= 1.38
        elif is_exact:
            base_card *= 1.22
        card_sz = max(24.0, min(132.0, base_card))
        show_lbl = is_sel or is_hov or is_exact or card_sz >= 42.0
        draw_items.append(
            {
                "kind": "billboard",
                "z": sz,
                "pos": QPointF(sx, sy),
                "size": card_sz,
                "pixmap": pix,
                "tier": tier,
                "border_color": col,
                "heat": heat,
                "erased": erased,
                "selected": is_sel,
                "hovered": is_hov,
                "label": word if show_lbl else "",
                "info": info,
            }
        )
        hit_targets.append({"pos": QPointF(sx, sy), "r": max(16.0, card_sz * 0.56), "z": sz, "info": info})
    else:
        base_r = (0.019 + 0.022 * heat) * sc
        if is_exact:
            base_r *= 1.5
        elif is_resolving:
            base_r *= 1.25 + 0.2 * math.sin(canvas.pulse_phase * 2.2)
        r = max(3.2, min(16.0, base_r))
        show_lbl = (
            is_exact or erased or is_sel or is_hov or is_resolving
            or (has_heatmap and heat > 0.68)
            or sz < canvas.distance * 0.78
        )
        draw_items.append(
            {
                "kind": "star",
                "z": sz,
                "pos": QPointF(sx, sy),
                "r": r,
                "color": col,
                "highlight": is_exact or (has_heatmap and heat > 0.72),
                "heat": heat,
                "resolving": is_resolving,
                "erased": erased,
                "selected": is_sel,
                "hovered": is_hov,
                "label": word if show_lbl else "",
                "info": info,
            }
        )
        hit_targets.append({"pos": QPointF(sx, sy), "r": max(10.0, r + 5.0), "z": sz, "info": info})


def _append_probe_primitives(
    canvas: Any,
    w: float,
    h: float,
    trig: tuple[float, float, float, float],
    word_proj_map: dict[str, tuple[float, float, float]],
    draw_items: list[dict[str, Any]],
    hit_targets: list[dict[str, Any]],
) -> None:
    """Append draw primitives and hit target for the active 3D Space Probe."""
    if canvas.probe_info is None:
        return
    px3, py3, pz3 = canvas.probe_info["pos"]
    sx, sy, sz, sc = canvas._project(px3, py3, pz3, w, h, trig)
    pkey = str(canvas.probe_info["key"]).lower()
    snip = canvas.snippets.get(pkey)
    recipe = canvas.probe_info.get("recipe") or []

    for bw, bw_val in recipe:
        lp = word_proj_map.get(bw.lower())
        if lp is not None:
            draw_items.append(
                {
                    "kind": "line",
                    "z": (sz + lp[2]) * 0.5 + 0.02,
                    "p1": QPointF(sx, sy),
                    "p2": QPointF(lp[0], lp[1]),
                    "color": QColor(70, 224, 205, int(80 + 150 * bw_val)),
                    "width": 1.2 + 1.5 * bw_val,
                }
            )

    probe_lbl = " + ".join(f"{bw} {int(bw_val * 100)}%" for bw, bw_val in recipe[:2])
    p_info = {
        "kind": "probe",
        "key": ("probe", pkey),
        "probe_key": pkey,
        "pos3": (px3, py3, pz3),
        "recipe": recipe,
        "snippet_tier": snip[0] if snip else None,
        "snippet_pil": snip[2] if snip else None,
        "is_demo": False,
    }
    if snip is not None:
        card_sz = max(56.0, min(140.0, 0.24 * sc * canvas.billboard_scale))
        draw_items.append(
            {
                "kind": "billboard",
                "z": sz - 0.02,
                "pos": QPointF(sx, sy),
                "size": card_sz,
                "pixmap": snip[1],
                "tier": snip[0],
                "border_color": QColor(70, 224, 205),
                "heat": 1.0,
                "erased": False,
                "selected": True,
                "hovered": False,
                "label": f"◎ {probe_lbl}",
                "info": p_info,
            }
        )
        hit_targets.append({"pos": QPointF(sx, sy), "r": card_sz * 0.58, "z": sz - 0.02, "info": p_info})
    else:
        draw_items.append(
            {
                "kind": "star",
                "z": sz - 0.02,
                "pos": QPointF(sx, sy),
                "r": 10.0 + 2.0 * math.sin(canvas.pulse_phase * 2.0),
                "color": QColor(70, 224, 205),
                "highlight": True,
                "heat": 1.0,
                "resolving": True,
                "erased": False,
                "selected": True,
                "hovered": False,
                "label": f"◎ {probe_lbl}",
                "info": p_info,
            }
        )
        hit_targets.append({"pos": QPointF(sx, sy), "r": 16.0, "z": sz - 0.02, "info": p_info})


def build_embedding_scene(
    canvas: Any,
    w: float,
    h: float,
    trig: tuple[float, float, float, float] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Build the 3D Word-Search Heatmap + Resolving Image-Snippet Billboard Cloud."""
    if trig is None:
        trig = canvas._camera_trig()
    q_typed = canvas.search_text.strip().lower()
    q_active = canvas.active_query.strip().lower()
    has_heatmap = bool(q_active) and canvas.heatmap_values is not None

    if canvas.atlas is None and canvas.galaxy is None:
        draw_items, hit_targets = _build_demo_constellation(canvas, w, h, trig, q_typed)
        return draw_items, hit_targets, []

    nodes_to_draw, coords_arr = _collect_embedding_nodes(canvas)
    draw_items = _build_axis_crosshair(canvas, w, h, trig)
    hit_targets: list[dict[str, Any]] = []
    visible_nodes: list[dict[str, Any]] = []

    if coords_arr is not None and len(coords_arr) > 0:
        sx_arr, sy_arr, sz_arr, sc_arr = canvas._project_batch(coords_arr, w, h, trig)
        sx_list, sy_list, sz_list, sc_list = sx_arr.tolist(), sy_arr.tolist(), sz_arr.tolist(), sc_arr.tolist()
    else:
        sx_list = sy_list = sz_list = sc_list = []

    center_proj: tuple[float, float, float] | None = None
    if canvas.view_mode == "neighborhood" and nodes_to_draw:
        center_proj = (sx_list[0], sy_list[0], sz_list[0])

    word_proj_map: dict[str, tuple[float, float, float]] = {}
    for rank_i, node in enumerate(nodes_to_draw):
        proj = (sx_list[rank_i], sy_list[rank_i], sz_list[rank_i], sc_list[rank_i])
        word_proj_map[node[1].lower()] = (proj[0], proj[1], proj[2])
        _build_embedding_node_item(
            canvas, rank_i, node, proj, q_typed, q_active, has_heatmap,
            center_proj, draw_items, hit_targets, visible_nodes,
        )

    _append_probe_primitives(canvas, w, h, trig, word_proj_map, draw_items, hit_targets)
    return draw_items, hit_targets, visible_nodes
