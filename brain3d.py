from __future__ import annotations

import math
from typing import Any

import numpy as np
from PIL import Image
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QFontMetrics,
    QImage,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QRadialGradient,
)
from PySide6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from model_atlas import EmbeddingAtlas
from reverse_lens import ConceptGalaxyLayout, HeadDictionaryEntry, ModelDictionaryResult
from xray import ConceptXRayResult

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


def _pil_to_qpixmap(img: Image.Image) -> QPixmap:
    rgb = img if img.mode == "RGB" else img.convert("RGB")
    raw = rgb.tobytes()
    qimg = QImage(raw, rgb.width, rgb.height, rgb.width * 3, QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(qimg)


def _friendly_layer_label(layer_idx: int, total_layers: int) -> str:
    if total_layers <= 1:
        return "Core Layer"
    frac = layer_idx / max(1, total_layers - 1)
    if frac < 0.28:
        zone = "Early · Big Shapes"
    elif frac < 0.72:
        zone = "Middle · Meaning & Style"
    else:
        zone = "Late · Fine Detail"
    return f"Layer {layer_idx + 1} of {total_layers}  ({zone})"


class Embedding3DCanvas(QWidget):
    """
    Pure-QPainter 60 FPS interactive 3D projection canvas (zero GL driver crash risk)
    supporting:
      - `embedding`: Global 3D Embedding Cloud + Word-Search Heatmap + 3D Image-Snippet Billboards
      - `neighborhood`: Search-Centered Local 3D Neighborhood radiating from query
      - `layers`: Stacked 3D Cross-Attention Layers / Heads Weight X-Ray Tower
      - 3D Space Probe (Shift+Click or Probe Mode) to sample interpolated points between words
    """

    selection_changed = Signal(object)       # dict describing selected node/head/probe, or None
    hover_changed = Signal(object)           # dict describing hovered node/head, or None
    probe_dropped = Signal(object)           # {"key", "pos", "recipe": [(word, w), ...]}
    viewport_settled = Signal()              # emitted briefly after user stops orbiting/zooming

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMinimumSize(460, 380)

        # Camera state
        self.yaw: float = 0.42
        self.pitch: float = 0.26
        self.distance: float = 3.15
        self.pan_x: float = 0.0
        self.pan_y: float = 0.0
        self.auto_rotate: bool = True

        self._dragging: bool = False
        self._drag_pan: bool = False
        self._drag_moved: bool = False
        self._last_pos: QPointF = QPointF()

        # Modes: "embedding" | "neighborhood" | "layers"
        self.view_mode: str = "embedding"
        self.probe_mode: bool = False
        self.show_billboards: bool = True
        self.billboard_scale: float = 1.0

        # Data
        self.atlas: EmbeddingAtlas | None = None
        self.dict_res: ModelDictionaryResult | None = None
        self.xray_res: ConceptXRayResult | None = None
        self.galaxy: ConceptGalaxyLayout | None = None
        self.head_scales: dict[tuple[int, int], float] = {}
        self.erased_words: set[str] = set()
        self.search_text: str = ""
        self.active_query: str = ""
        self.heatmap_values: np.ndarray | None = None  # [N] in [0, 1] aligned to atlas.words
        self.nbr_indices: list[int] | None = None
        self.nbr_coords: np.ndarray | None = None

        # Resolved image snippets: key (word.lower() or probe_key) -> (tier, QPixmap, PIL)
        self.snippets: dict[str, tuple[str, QPixmap, Image.Image]] = {}
        self.resolving_keys: set[str] = set()

        # Active 3D space probe
        self.probe_info: dict[str, Any] | None = None  # {"key", "pos": (x,y,z), "recipe": [...]}

        self.pulse_phase: float = 0.0
        self.is_generating: bool = False

        # Background ambient star dust (deterministic)
        rng = np.random.default_rng(2026)
        self._dust = rng.uniform(-1.0, 1.0, (110, 3))
        self._dust_scaled = self._dust * 2.1
        self._dust_alpha = rng.uniform(0.10, 0.36, 110)

        # Cached background radial gradient pixmap keyed by (width, height)
        self._bg_cache_pixmap: QPixmap | None = None
        self._bg_cache_size: tuple[int, int] = (0, 0)
        self._halo_cache: dict[tuple[int, int, int], QPixmap] = {}
        self._label_width_cache: dict[str, int] = {}
        self._label_font = QFont()
        self._label_font.setPointSize(8)
        self._label_font.setWeight(QFont.Weight.Medium)

        # Hit targets & viewport visibility cache rebuilt on paint
        self._hit_targets: list[dict[str, Any]] = []
        self._visible_word_nodes: list[dict[str, Any]] = []
        self.selected_key: tuple[Any, ...] | None = None
        self.hover_key: tuple[Any, ...] | None = None

        # Demo state when no model is scanned yet
        self._demo_layers = 10
        self._demo_heads = 8

        # Smooth animation timer (started only when visible and animation is active)
        self._anim_timer = QTimer(self)
        self._anim_timer.setInterval(33)
        self._anim_timer.timeout.connect(self._on_tick)

        # Debounce timer to notify parent when camera settles (for Auto-Resolve Visible!)
        self._settle_timer = QTimer(self)
        self._settle_timer.setSingleShot(True)
        self._settle_timer.setInterval(620)
        self._settle_timer.timeout.connect(self.viewport_settled.emit)

    def _needs_animation(self) -> bool:
        return bool(
            self.auto_rotate
            or self.is_generating
            or self.search_text
            or self.active_query
            or self.resolving_keys
            or self.xray_res is not None
        )

    def _sync_anim_timer(self) -> None:
        if self.isVisible() and self._needs_animation():
            if not self._anim_timer.isActive():
                self._anim_timer.start()
        else:
            if self._anim_timer.isActive():
                self._anim_timer.stop()

    def pause_timers(self) -> None:
        self._anim_timer.stop()
        self._settle_timer.stop()

    def resume_timers(self) -> None:
        self._sync_anim_timer()

    def set_auto_rotate(self, enabled: bool) -> None:
        self.auto_rotate = bool(enabled)
        self._sync_anim_timer()

    def set_generating(self, active: bool) -> None:
        self.is_generating = bool(active)
        self._sync_anim_timer()

    def set_search_text(self, text: str) -> None:
        self.search_text = text.strip()
        self._sync_anim_timer()
        self.update()

    def showEvent(self, event: Any) -> None:
        super().showEvent(event)
        self._sync_anim_timer()

    def hideEvent(self, event: Any) -> None:
        self.pause_timers()
        super().hideEvent(event)

    def _on_tick(self) -> None:
        if not self.isVisible() or not self._needs_animation():
            self._anim_timer.stop()
            return
        dirty = False
        if self.auto_rotate and not self._dragging and self.hover_key is None and self.probe_info is None:
            self.yaw += 0.0032
            dirty = True
        if self.is_generating or self.search_text or self.active_query or self.resolving_keys or self.xray_res is not None:
            self.pulse_phase += 0.12 if (self.is_generating or self.resolving_keys) else 0.06
            dirty = True
        if dirty:
            self.update()

    def reset_camera(self) -> None:
        if self.view_mode == "layers":
            self.yaw = -0.58
            self.pitch = 0.34
            self.distance = 4.25
        elif self.view_mode == "neighborhood":
            self.yaw = 0.32
            self.pitch = 0.22
            self.distance = 2.65
        else:
            self.yaw = 0.42
            self.pitch = 0.26
            self.distance = 3.15
        self.pan_x = 0.0
        self.pan_y = 0.0
        self.update()
        if self.isVisible():
            self._settle_timer.start()

    def set_view_mode(self, mode: str) -> None:
        if mode == "galaxy":
            mode = "embedding"
        if mode not in ("embedding", "neighborhood", "layers"):
            return
        self.view_mode = mode
        self.selected_key = None
        self.selection_changed.emit(None)
        self.reset_camera()

    def set_scene_data(
        self,
        dict_res: ModelDictionaryResult | None,
        xray_res: ConceptXRayResult | None,
        galaxy: ConceptGalaxyLayout | None,
        head_scales: dict[tuple[int, int], float],
        erased_words: set[str],
        atlas: EmbeddingAtlas | None = None,
    ) -> None:
        self.dict_res = dict_res
        self.xray_res = xray_res
        self.galaxy = galaxy
        self.head_scales = head_scales
        self.erased_words = {w.strip().lower() for w in erased_words if w.strip()}
        if atlas is not None:
            self.atlas = atlas
            if self.heatmap_values is None or len(self.heatmap_values) != len(atlas.words):
                self.heatmap_values = atlas.weight_energy.copy()
        self._sync_anim_timer()
        self.update()

    def set_atlas(self, atlas: EmbeddingAtlas | None) -> None:
        self.atlas = atlas
        self.probe_info = None
        if atlas is not None:
            self.heatmap_values = atlas.weight_energy.copy()
            self.nbr_indices = None
            self.nbr_coords = None
        else:
            self.heatmap_values = None
        self.update()

    def set_heatmap_query_result(self, res: dict[str, Any]) -> None:
        self.active_query = str(res.get("query", "") or "")
        self.heatmap_values = res.get("heat")
        self.nbr_indices = res.get("nbr_indices")
        self.nbr_coords = res.get("nbr_coords")
        self._sync_anim_timer()
        self.update()
        if self.isVisible():
            self._settle_timer.start()

    def set_snippet(self, key: str, tier: str, pil_img: Image.Image) -> None:
        kl = key.strip().lower()
        self.snippets[kl] = (tier, _pil_to_qpixmap(pil_img), pil_img)
        self.resolving_keys.discard(kl)
        self._sync_anim_timer()
        self.update()

    def clear_snippets(self) -> None:
        self.snippets.clear()
        self.resolving_keys.clear()
        self._sync_anim_timer()
        self.update()

    def focus_word(self, word: str) -> None:
        wl = word.strip().lower()
        self.selected_key = ("word", wl)
        # Find matching info if currently visible
        for t in self._hit_targets:
            if t["info"].get("key") == self.selected_key:
                self.selection_changed.emit(t["info"])
                break
        self.update()

    def get_visible_unresolved_nodes(self, limit: int = 6, tier: str = "glimpse") -> list[dict[str, Any]]:
        """
        Return up to `limit` best visible concept nodes in the current viewport that
        don't yet have a snippet at `tier`, prioritized by (search heat, proximity to center & camera).
        """
        candidates: list[tuple[float, dict[str, Any]]] = []
        w = max(1.0, float(self.width()))
        h = max(1.0, float(self.height()))
        cx, cy = w * 0.5, h * 0.5

        for node in self._visible_word_nodes:
            wl = str(node["word"]).lower()
            if wl in self.resolving_keys:
                continue
            existing = self.snippets.get(wl)
            if existing is not None and (tier == "glimpse" or existing[0] == "crisp"):
                continue
            sx, sy, sz = node["sx"], node["sy"], node["sz"]
            if not (24 <= sx <= w - 24 and 24 <= sy <= h - 24):
                continue
            center_dist = math.hypot((sx - cx) / w, (sy - cy) / h)
            heat = float(node.get("heat", 0.0))
            depth_score = max(0.0, 1.5 - (sz / max(self.distance, 1.0)))
            priority = (heat * 2.2) + depth_score - (center_dist * 1.1)
            if node.get("selected"):
                priority += 5.0
            candidates.append((priority, {"key": wl, "prompt": node["word"], "blend": None}))

        candidates.sort(key=lambda x: x[0], reverse=True)
        return [c[1] for c in candidates[:limit]]

    # ------------------------------------------------------------------
    # 3D Projection & Unprojection
    # ------------------------------------------------------------------

    def _camera_trig(self) -> tuple[float, float, float, float]:
        return (
            math.cos(self.yaw),
            math.sin(self.yaw),
            math.cos(self.pitch),
            math.sin(self.pitch),
        )

    def _project(
        self,
        x: float,
        y: float,
        z: float,
        w: float,
        h: float,
        trig: tuple[float, float, float, float] | None = None,
    ) -> tuple[float, float, float, float]:
        if trig is None:
            cy, sy, cp, sp = self._camera_trig()
        else:
            cy, sy, cp, sp = trig

        x1 = x * cy - z * sy
        z1 = x * sy + z * cy
        y2 = y * cp - z1 * sp
        z2 = y * sp + z1 * cp

        dz = z2 + self.distance
        if dz < 0.25:
            dz = 0.25
        fov = min(w, h) * 1.18
        sc = fov / dz
        sx = w * 0.5 + self.pan_x + x1 * sc
        sy_s = h * 0.5 + self.pan_y - y2 * sc
        return sx, sy_s, dz, sc

    def _project_batch(
        self,
        coords: np.ndarray,
        w: float,
        h: float,
        trig: tuple[float, float, float, float] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if trig is None:
            cy, sy, cp, sp = self._camera_trig()
        else:
            cy, sy, cp, sp = trig

        x = coords[:, 0]
        y = coords[:, 1]
        z = coords[:, 2]

        x1 = x * cy - z * sy
        z1 = x * sy + z * cy
        y2 = y * cp - z1 * sp
        z2 = y * sp + z1 * cp

        dz = np.maximum(z2 + self.distance, 0.25)
        fov = min(w, h) * 1.18
        sc = fov / dz
        sx = w * 0.5 + self.pan_x + x1 * sc
        sy_s = h * 0.5 + self.pan_y - y2 * sc
        return sx, sy_s, dz, sc

    def _unproject_to_focal_plane(self, sx: float, sy: float, w: float, h: float) -> tuple[float, float, float]:
        """Invert screen click onto the z_cam = 0 plane in world space for 3D space probing."""
        fov = max(1.0, min(w, h) * 1.18)
        sc = fov / max(0.25, self.distance)
        x1 = (sx - (w * 0.5 + self.pan_x)) / sc
        y2 = -((sy - (h * 0.5 + self.pan_y)) / sc)
        z2 = 0.0

        # Inverse pitch (around X by -pitch)
        cp = math.cos(-self.pitch)
        sp = math.sin(-self.pitch)
        y_w = y2 * cp - z2 * sp
        z1 = y2 * sp + z2 * cp

        # Inverse yaw (around Y by -yaw)
        cy = math.cos(-self.yaw)
        sy_r = math.sin(-self.yaw)
        x_w = x1 * cy - z1 * sy_r
        z_w = x1 * sy_r + z1 * cy
        return (float(x_w), float(y_w), float(z_w))

    def _head_heat(self, li: int, hi: int, entry: HeadDictionaryEntry | None) -> float:
        if self.xray_res is not None:
            if 0 <= li < self.xray_res.scores_norm.shape[0] and 0 <= hi < self.xray_res.layer_heads[li]:
                return float(self.xray_res.scores_norm[li, hi])
        q = (self.active_query or self.search_text).strip().lower()
        if q and entry is not None:
            for ax in entry.axes:
                for w, sim in ax.pos_words:
                    if q in w.lower():
                        return min(1.0, max(0.55, sim * 6.0))
                for w, _ in ax.neg_words:
                    if q in w.lower():
                        return 0.4
        return 0.0

    def _is_word_erased(self, word: str) -> bool:
        if not self.erased_words:
            return False
        wl = word.strip().lower()
        for ew in self.erased_words:
            if ew == wl or (len(ew) >= 3 and ew in wl):
                return True
        return False

    # ------------------------------------------------------------------
    # Scene Builders
    # ------------------------------------------------------------------

    def _build_layers_scene(
        self,
        w: float,
        h: float,
        trig: tuple[float, float, float, float] | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        if trig is None:
            trig = self._camera_trig()
        draw_items: list[dict[str, Any]] = []
        hit_targets: list[dict[str, Any]] = []
        self._visible_word_nodes = []

        if self.dict_res is not None:
            layer_names = self.dict_res.layer_names
            layer_heads = self.dict_res.layer_heads
            entry_map = self.dict_res.entry_map
            is_demo = False
        elif self.xray_res is not None:
            layer_names = self.xray_res.layer_names
            layer_heads = self.xray_res.layer_heads
            entry_map = {}
            is_demo = False
        else:
            layer_names = [f"Layer {i + 1}" for i in range(self._demo_layers)]
            layer_heads = [self._demo_heads] * self._demo_layers
            entry_map = {}
            is_demo = True

        n_layers = max(1, len(layer_names))
        y_span = 1.95
        ring_positions: list[list[tuple[float, float, float, float]]] = []

        spine_pts = [
            self._project(0.0, -y_span * 0.56, 0.0, w, h, trig),
            self._project(0.0, y_span * 0.56, 0.0, w, h, trig),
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
        if self.dict_res and self.dict_res.entries:
            max_energy = max(e.total_energy for e in self.dict_res.entries) or 1.0

        for li in range(n_layers):
            frac = li / max(1, n_layers - 1)
            y = -y_span * 0.5 + frac * y_span
            radius = 0.88 + 0.16 * math.cos(frac * math.pi * 2.0)

            segs = 44
            pts_2d = []
            z_avg = 0.0
            for si in range(segs + 1):
                ang = (si / segs) * math.pi * 2.0
                sx, sy, sz, _ = self._project(math.cos(ang) * radius, y, math.sin(ang) * radius, w, h, trig)
                pts_2d.append(QPointF(sx, sy))
                z_avg += sz
            z_avg /= len(pts_2d)

            ring_col = _lerp_color(QColor(82, 128, 255, 62), QColor(56, 214, 196, 62), frac)
            draw_items.append({"kind": "ring", "z": z_avg + 0.08, "pts": pts_2d, "color": ring_col, "width": 1.25})

            stride = 1 if n_layers <= 16 else (2 if n_layers <= 28 else 4)
            if li % stride == 0 or li == n_layers - 1:
                lx, ly, lz, _ = self._project(-radius - 0.18, y, 0.0, w, h, trig)
                label_txt = "Input" if li == 0 else ("Output" if li == n_layers - 1 else f"L{li + 1}")
                draw_items.append({"kind": "layer_label", "z": lz + 0.2, "pos": QPointF(lx, ly), "text": label_txt})

            n_h = layer_heads[li]
            cur_ring_pts: list[tuple[float, float, float, float]] = []
            for hi in range(n_h):
                ang = (hi / max(1, n_h)) * math.pi * 2.0 + li * 0.18
                wx = math.cos(ang) * radius
                wz = math.sin(ang) * radius
                sx, sy, sz, sc = self._project(wx, y, wz, w, h, trig)
                cur_ring_pts.append((sx, sy, sz, sc))

                entry = entry_map.get((li, hi))
                scale_val = float(self.head_scales.get((li, hi), 1.0))
                heat = self._head_heat(li, hi, entry)
                if is_demo:
                    heat = max(0.0, 0.5 + 0.5 * math.sin(li * 0.7 + hi * 1.1 + self.pulse_phase * 0.4) - 0.4)

                e_frac = (entry.total_energy / max_energy) if entry is not None else 0.7
                base_r = (0.048 + 0.036 * e_frac) * sc
                if heat > 0.45:
                    base_r *= 1.0 + 0.35 * heat + (0.08 * math.sin(self.pulse_phase + hi) if not is_demo else 0.0)
                if scale_val < 0.99:
                    base_r *= 0.62 + 0.38 * scale_val
                base_r = max(4.5, min(26.0, base_r))

                base_col = _lerp_color(QColor(118, 108, 255), QColor(56, 214, 196), frac)
                if heat > 0.15:
                    orb_col = _lerp_color(base_col, _inferno_color(heat), min(1.0, heat * 1.15))
                else:
                    orb_col = base_col
                if scale_val < 0.99:
                    orb_col = _lerp_color(QColor(255, 92, 118, 135), orb_col, scale_val * 0.5)

                key = ("head", li, hi)
                short_words = ", ".join(w for w, _ in entry.axes[0].pos_words[:3]) if (entry and entry.axes) else ""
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

                if li > 0 and ring_positions:
                    prev_ring = ring_positions[-1]
                    pj = int((hi / max(1, n_h)) * len(prev_ring)) % len(prev_ring)
                    px, py, pz, _ = prev_ring[pj]
                    pulse = 0.5 + 0.5 * math.sin(self.pulse_phase * 1.3 - frac * 6.0 + hi)
                    alpha = int(18 + (58 * heat) + (42 * pulse if self.is_generating else 0))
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
                        "selected": key == self.selected_key,
                        "hovered": key == self.hover_key,
                        "label": short_words if (key == self.selected_key or key == self.hover_key) else "",
                        "info": info,
                    }
                )
                hit_targets.append({"pos": QPointF(sx, sy), "r": max(11.0, base_r + 4.0), "z": sz, "info": info})

            ring_positions.append(cur_ring_pts)

        return draw_items, hit_targets

    def _build_embedding_scene(
        self,
        w: float,
        h: float,
        trig: tuple[float, float, float, float] | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """
        Build the 3D Word-Search Heatmap + Resolving Image-Snippet Billboard Cloud!
        Supports both `embedding` (global) and `neighborhood` (search-centered local 3D).
        """
        if trig is None:
            trig = self._camera_trig()
        draw_items: list[dict[str, Any]] = []
        hit_targets: list[dict[str, Any]] = []
        self._visible_word_nodes = []
        q_typed = self.search_text.strip().lower()
        q_active = self.active_query.strip().lower()
        has_heatmap = bool(q_active) and self.heatmap_values is not None

        # Demo constellation before a model is scanned
        if self.atlas is None and self.galaxy is None:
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
                sx, sy, sz, sc = self._project(math.cos(ang) * rad, wy, math.sin(ang) * rad, w, h, trig)
                col = CAT_COLORS.get(cat, CAT_COLORS["other"])
                erased = self._is_word_erased(word)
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
                        "selected": info["key"] == self.selected_key,
                        "hovered": info["key"] == self.hover_key,
                        "label": word,
                        "info": info,
                    }
                )
                hit_targets.append({"pos": QPointF(sx, sy), "r": max(12.0, r + 5.0), "z": sz, "info": info})
            return draw_items, hit_targets

        # Build coordinate list from Atlas (preferred) or legacy Galaxy fallback
        nodes_to_draw: list[tuple[int, str, str, tuple[float, float, float], float, float]] = []
        coords_arr: np.ndarray | None = None
        if self.atlas is not None:
            heat_arr = self.heatmap_values if (self.heatmap_values is not None and len(self.heatmap_values) == len(self.atlas.words)) else self.atlas.weight_energy
            if self.view_mode == "neighborhood" and self.nbr_indices is not None and self.nbr_coords is not None:
                valid_pos: list[int] = []
                for pos_i, idx in enumerate(self.nbr_indices):
                    if idx < len(self.atlas.words):
                        xyz = self.nbr_coords[pos_i]
                        valid_pos.append(pos_i)
                        nodes_to_draw.append(
                            (
                                idx,
                                self.atlas.words[idx],
                                self.atlas.categories[idx],
                                (float(xyz[0]), float(xyz[1]), float(xyz[2])),
                                float(heat_arr[idx]),
                                float(self.atlas.weight_energy[idx]),
                            )
                        )
                if valid_pos:
                    coords_arr = np.asarray(self.nbr_coords, dtype=np.float64)[valid_pos]
            else:
                n_words = len(self.atlas.words)
                for idx in range(n_words):
                    xyz = self.atlas.global_coords[idx]
                    nodes_to_draw.append(
                        (
                            idx,
                            self.atlas.words[idx],
                            self.atlas.categories[idx],
                            (float(xyz[0]), float(xyz[1]), float(xyz[2])),
                            float(heat_arr[idx]),
                            float(self.atlas.weight_energy[idx]),
                        )
                    )
                if n_words > 0:
                    coords_arr = np.asarray(self.atlas.global_coords[:n_words], dtype=np.float64)
        elif self.galaxy is not None:
            for idx, st in enumerate(self.galaxy.stars):
                nodes_to_draw.append((idx, st.word, st.category, st.pos, 0.35, 0.5))
            if nodes_to_draw:
                coords_arr = np.array([n[3] for n in nodes_to_draw], dtype=np.float64)

        # Subtle coordinate axis crosshair for spatial grounding in 3D
        origin = self._project(0.0, 0.0, 0.0, w, h, trig)
        for axis_end, col in (
            ((1.15, 0.0, 0.0), QColor(120, 145, 220, 26)),
            ((0.0, 1.15, 0.0), QColor(70, 210, 195, 26)),
            ((0.0, 0.0, 1.15), QColor(190, 120, 255, 26)),
        ):
            p_end = self._project(*axis_end, w, h, trig)
            draw_items.append(
                {
                    "kind": "line",
                    "z": (origin[2] + p_end[2]) * 0.5 + 0.8,
                    "p1": QPointF(origin[0], origin[1]),
                    "p2": QPointF(p_end[0], p_end[1]),
                    "color": col,
                    "width": 1.0,
                }
            )

        # Batch-project all node coordinates with NumPy
        if coords_arr is not None and len(coords_arr) > 0:
            sx_arr, sy_arr, sz_arr, sc_arr = self._project_batch(coords_arr, w, h, trig)
            sx_list = sx_arr.tolist()
            sy_list = sy_arr.tolist()
            sz_list = sz_arr.tolist()
            sc_list = sc_arr.tolist()
        else:
            sx_list = sy_list = sz_list = sc_list = []

        # In neighborhood mode, connect center query node to its hottest semantic neighbors
        center_proj: tuple[float, float, float] | None = None
        if self.view_mode == "neighborhood" and nodes_to_draw:
            center_proj = (sx_list[0], sy_list[0], sz_list[0])

        word_proj_map: dict[str, tuple[float, float, float]] = {}

        for rank_i, (atlas_idx, word, cat, pos3, heat, w_energy) in enumerate(nodes_to_draw):
            sx = sx_list[rank_i]
            sy = sy_list[rank_i]
            sz = sz_list[rank_i]
            sc = sc_list[rank_i]
            wl = word.lower()
            word_proj_map[wl] = (sx, sy, sz)

            is_exact = bool(q_active and wl == q_active) or bool(q_typed and q_typed in wl)
            erased = self._is_word_erased(word)
            key = ("word", wl)
            is_sel = key == self.selected_key
            is_hov = key == self.hover_key
            is_resolving = wl in self.resolving_keys
            snip = self.snippets.get(wl)  # (tier, QPixmap, PIL) or None

            # Color: Inferno heatmap when searching, category color when browsing
            if erased:
                col = QColor(255, 86, 112, 130)
            elif is_exact:
                col = QColor(255, 246, 174)
            elif has_heatmap:
                col = _inferno_color(heat)
            else:
                cat_c = CAT_COLORS.get(cat, CAT_COLORS["other"])
                # Gently brighten high-weight-energy concepts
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

            self._visible_word_nodes.append(
                {
                    "word": word,
                    "sx": sx,
                    "sy": sy,
                    "sz": sz,
                    "heat": heat,
                    "selected": is_sel,
                }
            )

            # Soft radial filaments in neighborhood mode for the hottest 14 neighbors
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

            # Should this node render as a resolved 3D image-snippet billboard?
            use_billboard = self.show_billboards and (snip is not None)
            if use_billboard:
                assert snip is not None
                tier, pix, _ = snip
                # Perspective-scaled card size boosted for hot/selected/hovered cards
                base_card = (0.145 + 0.085 * heat) * sc * self.billboard_scale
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
                # Glowing heatmap star / orb
                base_r = (0.019 + 0.022 * heat) * sc
                if is_exact:
                    base_r *= 1.5
                elif is_resolving:
                    base_r *= 1.25 + 0.2 * math.sin(self.pulse_phase * 2.2)
                r = max(3.2, min(16.0, base_r))
                show_lbl = (
                    is_exact
                    or erased
                    or is_sel
                    or is_hov
                    or is_resolving
                    or (has_heatmap and heat > 0.68)
                    or sz < self.distance * 0.78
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

        # Draw active 3D Space Probe (interpolated point between words!)
        if self.probe_info is not None:
            px3, py3, pz3 = self.probe_info["pos"]
            sx, sy, sz, sc = self._project(px3, py3, pz3, w, h, trig)
            pkey = str(self.probe_info["key"]).lower()
            snip = self.snippets.get(pkey)
            recipe = self.probe_info.get("recipe") or []

            # Connect probe to its blended donor words with glowing cyan threads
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
                card_sz = max(56.0, min(140.0, 0.24 * sc * self.billboard_scale))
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
                        "r": 10.0 + 2.0 * math.sin(self.pulse_phase * 2.0),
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

        return draw_items, hit_targets

    # ------------------------------------------------------------------
    # Painting
    # ------------------------------------------------------------------

    def _get_bg_pixmap(self, w_px: int, h_px: int) -> QPixmap:
        w_i = max(1, int(w_px))
        h_i = max(1, int(h_px))
        if self._bg_cache_pixmap is None or self._bg_cache_size != (w_i, h_i):
            pix = QPixmap(w_i, h_i)
            bp = QPainter(pix)
            wf = float(w_i)
            hf = float(h_i)
            bg = QRadialGradient(wf * 0.5, hf * 0.46, max(wf, hf) * 0.74)
            bg.setColorAt(0.0, QColor("#11172a"))
            bg.setColorAt(0.55, QColor("#090c16"))
            bg.setColorAt(1.0, QColor("#05060c"))
            bp.fillRect(0, 0, w_i, h_i, QBrush(bg))
            bp.end()
            self._bg_cache_pixmap = pix
            self._bg_cache_size = (w_i, h_i)
        return self._bg_cache_pixmap

    def _get_halo_pixmap(self, color: QColor) -> QPixmap:
        key = (color.red() & 0xF0, color.green() & 0xF0, color.blue() & 0xF0)
        pix = self._halo_cache.get(key)
        if pix is None:
            size = 48
            half = size * 0.5
            pix = QPixmap(size, size)
            pix.fill(Qt.GlobalColor.transparent)
            hp = QPainter(pix)
            hp.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            grad = QRadialGradient(half, half, half)
            c0 = QColor(key[0], key[1], key[2], 255)
            c1 = QColor(key[0], key[1], key[2], 0)
            grad.setColorAt(0.0, c0)
            grad.setColorAt(1.0, c1)
            hp.setPen(Qt.PenStyle.NoPen)
            hp.setBrush(QBrush(grad))
            hp.drawEllipse(0, 0, size, size)
            hp.end()
            if len(self._halo_cache) >= 256:
                self._halo_cache.clear()
            self._halo_cache[key] = pix
        return pix

    def paintEvent(self, _event: Any) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        w_px = self.width()
        h_px = self.height()
        w = float(w_px)
        h = float(h_px)

        # Deep atmospheric space backdrop (cached per widget size)
        p.drawPixmap(0, 0, self._get_bg_pixmap(w_px, h_px))

        # Precompute camera rotation trig once per frame
        trig = self._camera_trig()

        # Subtle floating cosmic dust (batch-projected with NumPy)
        dsx, dsy, dsz, _ = self._project_batch(self._dust_scaled, w, h, trig)
        p.setPen(Qt.PenStyle.NoPen)
        for sx, sy, sz, da in zip(dsx.tolist(), dsy.tolist(), dsz.tolist(), self._dust_alpha.tolist()):
            if 0.0 <= sx <= w and 0.0 <= sy <= h:
                a = int(255 * da * max(0.2, 1.0 - sz / 7.5))
                p.setBrush(QColor(175, 198, 255, a))
                p.drawEllipse(QPointF(sx, sy), 1.25, 1.25)

        if self.view_mode == "layers":
            items, hits = self._build_layers_scene(w, h, trig)
        else:
            items, hits = self._build_embedding_scene(w, h, trig)

        self._hit_targets = sorted(hits, key=lambda t: t["z"])
        items.sort(key=lambda d: d["z"], reverse=True)

        p.setFont(self._label_font)
        fm = QFontMetrics(self._label_font)
        deferred_labels: list[tuple[QPointF, float, str, bool, float, str]] = []
        halo_src = QRectF(0.0, 0.0, 48.0, 48.0)

        for it in items:
            kind = it["kind"]
            depth_fade = max(0.28, min(1.0, 1.25 - (it["z"] - (self.distance - 1.5)) * 0.24))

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
                pos: QPointF = it["pos"]
                sz_px: float = it["size"]
                pix: QPixmap = it["pixmap"]
                bc: QColor = it["border_color"]
                selected: bool = it.get("selected", False)
                hovered: bool = it.get("hovered", False)
                erased: bool = it.get("erased", False)
                half = sz_px * 0.5
                card_rect = QRectF(pos.x() - half, pos.y() - half, sz_px, sz_px)

                # Soft heatmap glow behind the 3D image card (cached radial halo sprite)
                glow_r = half * (1.85 if (selected or hovered) else 1.45)
                halo_pix = self._get_halo_pixmap(bc)
                p.setOpacity(min(1.0, ((145 if (selected or hovered) else 76) * depth_fade) / 255.0))
                p.drawPixmap(
                    QRectF(pos.x() - glow_r, pos.y() - glow_r, glow_r * 2.0, glow_r * 2.0),
                    halo_pix,
                    halo_src,
                )
                p.setOpacity(1.0)

                # Rounded-corner 3D image snippet billboard
                p.save()
                p.setOpacity(max(0.42, min(1.0, depth_fade + 0.12)))
                clip = QPainterPath()
                clip.addRoundedRect(card_rect, 7.0, 7.0)
                p.setClipPath(clip)
                p.drawPixmap(card_rect.toRect(), pix)
                p.restore()

                # Crisp frame colored by heatmap / selection
                border_w = 2.4 if selected else (1.9 if hovered else 1.35)
                b_col = QColor(255, 255, 255, 240) if selected else QColor(bc.red(), bc.green(), bc.blue(), int(225 * depth_fade))
                if erased:
                    p.setPen(QPen(QColor(255, 92, 120, 230), 2.0, Qt.PenStyle.DashLine))
                else:
                    p.setPen(QPen(b_col, border_w))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawRoundedRect(card_rect, 7.0, 7.0)

                # Tiny quality pip (teal dot = crisp, violet = glimpse)
                if sz_px >= 38.0:
                    pip_col = QColor(70, 224, 205, 230) if it.get("tier") == "crisp" else QColor(145, 132, 255, 205)
                    p.setPen(Qt.PenStyle.NoPen)
                    p.setBrush(pip_col)
                    p.drawEllipse(QPointF(card_rect.right() - 7.0, card_rect.top() + 7.0), 3.0, 3.0)

                lbl = it.get("label", "")
                if lbl:
                    deferred_labels.append((pos, half + 2.0, lbl, bool(selected or hovered or it.get("heat", 0) > 0.78), depth_fade, "billboard"))

            elif kind in ("orb", "star"):
                pos = it["pos"]
                r: float = it["r"]
                base_c: QColor = it["color"]
                selected = it.get("selected", False)
                hovered = it.get("hovered", False)
                erased = it.get("erased", False) or it.get("scale", 1.0) < 0.99
                resolving = it.get("resolving", False)

                halo_r = r * (3.2 if (selected or hovered or it.get("highlight") or it.get("heat", 0) > 0.55) else 2.2)
                halo_pix = self._get_halo_pixmap(base_c)
                p.setOpacity(min(1.0, ((130 if (selected or hovered) else 72) * depth_fade) / 255.0))
                p.drawPixmap(
                    QRectF(pos.x() - halo_r, pos.y() - halo_r, halo_r * 2.0, halo_r * 2.0),
                    halo_pix,
                    halo_src,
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

        # Crisp non-occluded floating labels on top (2D screen-space grid bucket for near-O(1) collision checks)
        cell_w = 64.0
        cell_h = 24.0
        label_grid: dict[tuple[int, int], list[QRectF]] = {}
        fm_ascent = fm.ascent()
        fm_height = fm.height()
        deferred_labels.sort(key=lambda x: (0 if x[3] else 1, -x[4]))
        label_widths = self._label_width_cache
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

        # Subtle HUD legend in top-left corner of canvas
        if self.probe_mode and self.view_mode != "layers":
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(14, 42, 46, 220))
            badge = QRectF(12, 12, 278, 24)
            p.drawRoundedRect(badge, 8, 8)
            p.setPen(QColor("#5af2df"))
            p.drawText(badge, Qt.AlignmentFlag.AlignCenter, "◎ Probe Mode: Click space between words to blend")
        elif self.active_query and self.view_mode != "layers":
            # Compact Inferno heatmap legend
            leg_rect = QRectF(12, 12, 198, 24)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(12, 16, 28, 215))
            p.drawRoundedRect(leg_rect, 8, 8)
            p.setPen(QColor("#dbe4fa"))
            p.drawText(QPointF(20, 28), f"Heat: “{self.active_query[:18]}”")
            # Mini ramp bar
            for bi in range(44):
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(_inferno_color(bi / 43.0))
                p.drawRect(QRectF(156 + bi, 20, 1.5, 8))

        p.end()

    # ------------------------------------------------------------------
    # Mouse & Wheel Interaction
    # ------------------------------------------------------------------

    def _find_hit(self, pos: QPointF) -> dict[str, Any] | None:
        for t in self._hit_targets:
            dx = pos.x() - t["pos"].x()
            dy = pos.y() - t["pos"].y()
            if dx * dx + dy * dy <= t["r"] * t["r"]:
                return t["info"]
        return None

    def mousePressEvent(self, event: Any) -> None:
        pos = event.position()
        self._last_pos = pos
        self._dragging = True
        self._drag_moved = False
        self._drag_pan = (event.button() == Qt.MouseButton.RightButton) or (
            event.button() == Qt.MouseButton.MiddleButton
        )

    def mouseMoveEvent(self, event: Any) -> None:
        pos = event.position()
        if self._dragging:
            dx = pos.x() - self._last_pos.x()
            dy = pos.y() - self._last_pos.y()
            if abs(dx) + abs(dy) > 2:
                self._drag_moved = True
            self._last_pos = pos
            if self._drag_pan:
                self.pan_x += dx
                self.pan_y += dy
            else:
                self.yaw += dx * 0.0085
                self.pitch = max(-1.25, min(1.25, self.pitch + dy * 0.0075))
            self.update()
            return

        hit = self._find_hit(pos)
        new_key = hit["key"] if hit is not None else None
        if new_key != self.hover_key:
            self.hover_key = new_key
            if self.probe_mode and self.view_mode != "layers" and hit is None:
                self.setCursor(Qt.CursorShape.CrossCursor)
            else:
                self.setCursor(Qt.CursorShape.PointingHandCursor if hit else Qt.CursorShape.OpenHandCursor)
            self.hover_changed.emit(hit)
            self.update()

    def mouseReleaseEvent(self, event: Any) -> None:
        pos = event.position()
        was_drag = self._drag_moved
        self._dragging = False
        if was_drag:
            self._settle_timer.start()
            return

        if event.button() == Qt.MouseButton.LeftButton:
            shift_down = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
            hit = self._find_hit(pos)

            # Drop a 3D Space Probe when in Probe Mode or Shift+Click on empty embedding space
            if (self.probe_mode or shift_down) and self.view_mode != "layers" and self.atlas is not None and hit is None:
                wpos = self._unproject_to_focal_plane(pos.x(), pos.y(), float(self.width()), float(self.height()))
                if self.view_mode == "neighborhood" and self.nbr_indices is not None and self.nbr_coords is not None:
                    recipe = self.atlas.blend_3d_point(wpos, self.nbr_indices, self.nbr_coords, k=4)
                else:
                    recipe = self.atlas.blend_3d_point(wpos, k=4)
                if recipe:
                    pkey = "probe:" + "|".join(f"{w}:{round(wt, 2)}" for w, wt in recipe)
                    self.probe_info = {"key": pkey, "pos": wpos, "recipe": recipe}
                    self.selected_key = ("probe", pkey)
                    self.probe_dropped.emit(self.probe_info)
                    self.update()
                    return

            if hit is not None:
                self.selected_key = hit["key"]
                self.selection_changed.emit(hit)
            else:
                self.selected_key = None
                self.selection_changed.emit(None)
            self.update()

    def mouseDoubleClickEvent(self, _event: Any) -> None:
        self.reset_camera()

    def wheelEvent(self, event: Any) -> None:
        delta = event.angleDelta().y()
        factor = 0.89 if delta > 0 else 1.12
        self.distance = max(1.15, min(7.0, self.distance * factor))
        self.update()
        self._settle_timer.start()


# Alias for backward compatibility
_Brain3DCanvas = Embedding3DCanvas


class Brain3DWidget(QWidget):
    """
    Compact standalone 3D widget (kept compatible with classic viewer.py if needed).
    """

    decode_requested = Signal()
    search_requested = Signal(str)
    erase_word_requested = Signal(str)
    carve_axis_requested = Signal(int, int, str, object)
    shrink_head_requested = Signal(int, int, float)
    restore_head_requested = Signal(int, int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._selected_info: dict[str, Any] | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(6)

        hud = QHBoxLayout()
        hud.setSpacing(6)

        self.btn_layers = QPushButton("3D Layers")
        self.btn_galaxy = QPushButton("Embedding Space")
        self._mode_group = QButtonGroup(self)
        self._mode_group.setExclusive(True)
        for b in (self.btn_layers, self.btn_galaxy):
            b.setObjectName("SegBtn")
            b.setCheckable(True)
            self._mode_group.addButton(b)
        self.btn_galaxy.setChecked(True)
        self.btn_layers.clicked.connect(lambda: self._switch_mode("layers"))
        self.btn_galaxy.clicked.connect(lambda: self._switch_mode("embedding"))

        self.edit_search = QLineEdit()
        self.edit_search.setPlaceholderText("Find a concept in 3D (e.g. green, text, fog)…")
        self.edit_search.setObjectName("Search3D")
        self.edit_search.textChanged.connect(self._on_search_typed)
        self.edit_search.returnPressed.connect(self._on_search_submit)

        self.btn_scan = QPushButton("Scan 3D")
        self.btn_scan.setObjectName("GhostBtn")
        self.btn_scan.clicked.connect(self.decode_requested.emit)

        self.btn_reset = QPushButton("↺")
        self.btn_reset.setObjectName("GhostBtn")
        self.btn_reset.setFixedWidth(34)
        self.btn_reset.clicked.connect(lambda: self.canvas.reset_camera())

        hud.addWidget(self.btn_galaxy)
        hud.addWidget(self.btn_layers)
        hud.addWidget(self.edit_search, 1)
        hud.addWidget(self.btn_scan)
        hud.addWidget(self.btn_reset)
        root.addLayout(hud)

        frame = QFrame()
        frame.setObjectName("Canvas3DFrame")
        f_lay = QVBoxLayout(frame)
        f_lay.setContentsMargins(0, 0, 0, 0)
        f_lay.setSpacing(0)

        self.canvas = Embedding3DCanvas()
        self.canvas.selection_changed.connect(self._on_selection_changed)
        f_lay.addWidget(self.canvas, 1)

        self.inspector_card = QFrame()
        self.inspector_card.setObjectName("InspectorCard")
        ic_lay = QHBoxLayout(self.inspector_card)
        ic_lay.setContentsMargins(12, 8, 12, 8)
        ic_lay.setSpacing(10)

        txt_col = QVBoxLayout()
        txt_col.setSpacing(2)
        self.lbl_card_title = QLabel("Drag to rotate · Scroll to zoom · Click any glowing node to inspect")
        self.lbl_card_title.setObjectName("CardTitle")
        self.lbl_card_title.setWordWrap(True)
        self.lbl_card_sub = QLabel("Waiting for a model scan — click Scan 3D or load a model.")
        self.lbl_card_sub.setObjectName("CardSub")
        self.lbl_card_sub.setWordWrap(True)
        txt_col.addWidget(self.lbl_card_title)
        txt_col.addWidget(self.lbl_card_sub)

        self.btn_erase = QPushButton("Erase Concept")
        self.btn_erase.setObjectName("EraseBtn")
        self.btn_erase.setVisible(False)
        self.btn_erase.clicked.connect(self._on_erase_clicked)

        self.btn_fade = QPushButton("Fade Orb")
        self.btn_fade.setObjectName("GhostBtn")
        self.btn_fade.setVisible(False)
        self.btn_fade.clicked.connect(self._on_fade_clicked)

        self.btn_restore = QPushButton("Restore")
        self.btn_restore.setObjectName("GhostBtn")
        self.btn_restore.setVisible(False)
        self.btn_restore.clicked.connect(self._on_restore_clicked)

        ic_lay.addLayout(txt_col, 1)
        ic_lay.addWidget(self.btn_fade)
        ic_lay.addWidget(self.btn_erase)
        ic_lay.addWidget(self.btn_restore)
        f_lay.addWidget(self.inspector_card)

        root.addWidget(frame, 1)

    def _switch_mode(self, mode: str) -> None:
        self.canvas.set_view_mode(mode)

    def _on_search_typed(self, text: str) -> None:
        self.canvas.set_search_text(text)

    def _on_search_submit(self) -> None:
        txt = self.edit_search.text().strip()
        if txt:
            self.search_requested.emit(txt)

    def set_generating(self, active: bool) -> None:
        self.canvas.set_generating(active)

    def update_scene(
        self,
        dict_res: ModelDictionaryResult | None,
        xray_res: ConceptXRayResult | None,
        galaxy: ConceptGalaxyLayout | None,
        head_scales: dict[tuple[int, int], float],
        erased_words: set[str],
    ) -> None:
        self.canvas.set_scene_data(dict_res, xray_res, galaxy, head_scales, erased_words)

    def _on_selection_changed(self, info: dict[str, Any] | None) -> None:
        self._selected_info = info
        if info is None:
            self.btn_erase.setVisible(False)
            self.btn_fade.setVisible(False)
            self.btn_restore.setVisible(False)
            self.lbl_card_title.setText("Drag to rotate · Scroll to zoom · Click any glowing node to inspect")
            self.lbl_card_sub.setText("Orbs and cards show what the model knows inside.")
            return
        if info.get("is_demo"):
            label = info.get("word") or f"Cluster {info.get('head_idx', 0) + 1}"
            self.lbl_card_title.setText(f"Preview: “{label}”")
            self.lbl_card_sub.setText("Load a model and click Scan 3D to unlock real weights.")
            self.btn_erase.setVisible(False)
            self.btn_fade.setVisible(False)
            self.btn_restore.setVisible(False)
            return
        if info["kind"] == "word":
            word = info["word"]
            cat = CAT_LABELS.get(info.get("category", "other"), "Concept")
            erased = info.get("erased", False)
            self.lbl_card_title.setText(f"“{word}”  —  {cat}")
            self.lbl_card_sub.setText("Currently erased." if erased else "Click Erase Word to subtract this concept.")
            self.btn_erase.setText("Erase Word")
            self.btn_erase.setVisible(not erased)
            self.btn_fade.setVisible(False)
            self.btn_restore.setVisible(False)
            return
        if info["kind"] == "head":
            entry: HeadDictionaryEntry | None = info.get("entry")
            li = int(info["layer_idx"])
            hi = int(info["head_idx"])
            total_l = int(info.get("total_layers", 1))
            scale_val = float(info.get("scale", 1.0))
            friendly = _friendly_layer_label(li, total_l)
            if entry is not None and entry.axes:
                ax = entry.axes[0]
                pos = ", ".join(w for w, _ in ax.pos_words[:4])
                neg = ", ".join(w for w, _ in ax.neg_words[:3])
                self.lbl_card_title.setText(f"This orb thinks about: {pos}")
                self.lbl_card_sub.setText(f"{friendly}  ·  Opposite of: {neg}  ·  Strength: {int(scale_val * 100)}%")
                self.btn_erase.setText("Erase This Idea")
                self.btn_erase.setVisible(True)
            else:
                self.lbl_card_title.setText(f"Neural Orb #{hi + 1}")
                self.lbl_card_sub.setText(f"{friendly}  ·  Strength: {int(scale_val * 100)}%")
                self.btn_erase.setVisible(False)
            self.btn_fade.setVisible(scale_val > 0.25)
            self.btn_restore.setVisible(scale_val < 0.99)

    def _on_erase_clicked(self) -> None:
        info = self._selected_info
        if not info or info.get("is_demo"):
            return
        if info["kind"] == "word":
            self.erase_word_requested.emit(info["word"])
            return
        entry: HeadDictionaryEntry | None = info.get("entry")
        if entry is not None and entry.axes:
            ax = entry.axes[0]
            words = ", ".join(w for w, _ in ax.pos_words[:3])
            self.carve_axis_requested.emit(entry.layer_idx, entry.head_idx, words, ax.vector.tolist())

    def _on_fade_clicked(self) -> None:
        info = self._selected_info
        if not info or info["kind"] != "head" or info.get("is_demo"):
            return
        li, hi = int(info["layer_idx"]), int(info["head_idx"])
        self.shrink_head_requested.emit(li, hi, 0.20)
        info["scale"] = 0.20
        self._on_selection_changed(info)

    def _on_restore_clicked(self) -> None:
        info = self._selected_info
        if not info or info["kind"] != "head" or info.get("is_demo"):
            return
        li, hi = int(info["layer_idx"]), int(info["head_idx"])
        self.restore_head_requested.emit(li, hi)
        info["scale"] = 1.0
        self._on_selection_changed(info)
