from __future__ import annotations

import math
from typing import Any

import numpy as np
from PIL import Image
from PySide6.QtCore import QPointF, Qt, QTimer, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QImage,
    QPainter,
    QPixmap,
    QRadialGradient,
)
from PySide6.QtWidgets import QWidget

from brain3d_renderer import get_halo_pixmap, render_canvas_frame
from brain3d_scene import (
    CAT_COLORS,
    CAT_LABELS,
    _inferno_color,
    _inferno_color_compute,
    _lerp_color,
    build_embedding_scene,
    build_layers_scene,
)
from model_atlas import EmbeddingAtlas
from reverse_lens import ConceptGalaxyLayout, HeadDictionaryEntry, ModelDictionaryResult
from xray import ConceptXRayResult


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
        draw_items, hit_targets, visible_nodes = build_layers_scene(self, w, h, trig)
        self._visible_word_nodes = visible_nodes
        return draw_items, hit_targets

    def _build_embedding_scene(
        self,
        w: float,
        h: float,
        trig: tuple[float, float, float, float] | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        draw_items, hit_targets, visible_nodes = build_embedding_scene(self, w, h, trig)
        self._visible_word_nodes = visible_nodes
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
        return get_halo_pixmap(self._halo_cache, color)

    def paintEvent(self, _event: Any) -> None:
        p = QPainter(self)
        render_canvas_frame(p, self)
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
