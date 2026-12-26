"""Interactive 3D PySide6 canvas (`Embedding3DCanvas`) for visualizing embedding atlas word-search heatmaps, concept galaxy layouts, and Brain X-Ray activations with smooth Inferno color ramps and throttled paint/timer lifecycles."""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

import numpy as np
from PIL import Image
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QFontMetrics,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QPolygonF,
    QRadialGradient,
)
from PySide6.QtWidgets import QWidget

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


def friendly_layer_label(layer_idx: int, total_layers: int) -> str:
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


_friendly_layer_label = friendly_layer_label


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
        self._orb_cache: dict[tuple[int, int, int], QPixmap] = {}
        self._billboard_cache: dict[tuple[str, str, int], QPixmap] = {}
        self._label_width_cache: dict[str, int] = {}
        self._label_font = QFont()
        self._label_font.setPointSize(8)
        self._label_font.setWeight(QFont.Weight.Medium)

        # Cached layers 3D geometry (keyed by tuple(layer_heads))
        self._layers_geom_key: tuple[int, ...] | None = None
        self._layers_all_coords: np.ndarray | None = None
        self._layers_geom_meta: dict[str, Any] = {}
        self._layers_head_infos: list[dict[str, Any]] = []
        self._layers_head_infos_key: tuple[int, int, tuple[int, ...]] | None = None
        self._layers_head_infos_refs: tuple[ModelDictionaryResult | None, ConceptXRayResult | None] = (None, None)

        # Cached dictionary metadata and per-head query heat
        self._dict_meta_source: ModelDictionaryResult | None = None
        self._dict_max_energy: float = 1.0
        self._head_short_words: dict[tuple[int, int], str] = {}
        self._head_heat_cache: dict[tuple[int, int], float] = {}
        self._head_heat_cache_key: tuple[int, int, str] | None = None
        self._head_heat_cache_refs: tuple[ModelDictionaryResult | None, ConceptXRayResult | None] = (None, None)
        self._pulsing_heads_cache: bool | None = None
        self._pulsing_heads_cache_key: tuple[int, int, str] | None = None
        self._pulsing_heads_cache_refs: tuple[ModelDictionaryResult | None, ConceptXRayResult | None] = (None, None)

        # Cached contiguous float64 coordinates & static word metadata for embedding/neighborhood modes
        self._atlas_cache_source: EmbeddingAtlas | None = None
        self._atlas_coords_f64: np.ndarray | None = None
        self._atlas_static_nodes: list[
            tuple[int, str, str, tuple[Any, ...], str, tuple[float, float, float], float, QColor]
        ] = []
        self._atlas_base_infos: list[dict[str, Any]] = []
        self._atlas_visible_nodes: list[dict[str, Any]] = []
        self._nbr_cache_source: tuple[Any, Any, Any] | None = None
        self._nbr_valid_indices: list[int] = []
        self._nbr_coords_f64: np.ndarray | None = None
        self._nbr_pos3: list[tuple[float, float, float]] = []
        self._nbr_infos: list[dict[str, Any]] = []
        self._nbr_visible_nodes: list[dict[str, Any]] = []
        self._galaxy_cache_source: ConceptGalaxyLayout | None = None
        self._galaxy_coords_f64: np.ndarray | None = None
        self._galaxy_static_nodes: list[
            tuple[int, str, str, tuple[Any, ...], str, tuple[float, float, float], float, QColor]
        ] = []
        self._galaxy_base_infos: list[dict[str, Any]] = []
        self._galaxy_visible_nodes: list[dict[str, Any]] = []
        self._heatmap_values_source: np.ndarray | None = None
        self._heatmap_values_list: list[float] | None = None

        # Hit targets & viewport visibility cache rebuilt on paint
        self._hit_targets: list[dict[str, Any]] = []
        self._hit_targets_dirty: bool = False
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

    def _has_unresolved_probe(self) -> bool:
        if self.probe_info is None:
            return False
        pkey = str(self.probe_info.get("key", "")).strip().lower()
        return pkey not in self.snippets

    def _has_pulsing_layer_heads(self) -> bool:
        if self.dict_res is None and self.xray_res is None:
            return False
        q = (self.active_query or self.search_text).strip().lower()
        cache_key = (id(self.dict_res), id(self.xray_res), q)
        if self._pulsing_heads_cache is not None and self._pulsing_heads_cache_key == cache_key:
            return self._pulsing_heads_cache

        has_hot = False
        if self.xray_res is not None or q:
            if self.dict_res is not None:
                layer_heads = self.dict_res.layer_heads
                entry_map = self.dict_res.entry_map
            else:
                assert self.xray_res is not None
                layer_heads = self.xray_res.layer_heads
                entry_map = {}

            for li, n_h in enumerate(layer_heads):
                for hi in range(n_h):
                    if self._head_heat(li, hi, entry_map.get((li, hi))) > 0.45:
                        has_hot = True
                        break
                if has_hot:
                    break

        self._pulsing_heads_cache = has_hot
        self._pulsing_heads_cache_key = cache_key
        self._pulsing_heads_cache_refs = (self.dict_res, self.xray_res)
        return has_hot

    def _needs_pulse(self) -> bool:
        if self.view_mode == "layers":
            return bool(self.is_generating or self._has_pulsing_layer_heads())
        return bool(self.resolving_keys or self._has_unresolved_probe())

    def _needs_animation(self) -> bool:
        return bool(self.auto_rotate or self._needs_pulse())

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

    def mark_resolving(self, keys: str | Iterable[str], *, update: bool = True) -> None:
        """Mark one or more snippet keys as actively resolving and sync animation timer."""
        if isinstance(keys, str):
            self.resolving_keys.add(keys.lower())
        else:
            for key in keys:
                self.resolving_keys.add(str(key).lower())
        self._sync_anim_timer()
        if update:
            self.update()

    def clear_resolving_keys(self) -> None:
        """Clear any pending resolving snippet indicators and sync animation timer."""
        if self.resolving_keys:
            self.resolving_keys.clear()
            self._sync_anim_timer()
            self.update()

    def set_auto_rotate(self, enabled: bool) -> None:
        self.auto_rotate = bool(enabled)
        self._sync_anim_timer()

    def set_generating(self, active: bool) -> None:
        self.is_generating = bool(active)
        self._sync_anim_timer()

    def set_search_text(self, text: str) -> None:
        self.search_text = text.strip()
        self._invalidate_head_heat_cache()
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
        if self._needs_pulse():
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
        self._sync_anim_timer()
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
        self._refresh_dict_metadata()
        self._invalidate_head_heat_cache()
        if atlas is not None:
            self.atlas = atlas
            if self.heatmap_values is None or len(self.heatmap_values) != len(atlas.words):
                self.heatmap_values = atlas.weight_energy.copy()
            self._rebuild_atlas_cache()
            self._rebuild_nbr_cache()
        self._rebuild_galaxy_cache()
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
            self.nbr_indices = None
            self.nbr_coords = None
        self._rebuild_atlas_cache()
        self._rebuild_nbr_cache()
        self._sync_anim_timer()
        self.update()

    def set_heatmap_query_result(self, res: dict[str, Any]) -> None:
        self.active_query = str(res.get("query", "") or "")
        self.heatmap_values = res.get("heat")
        self.nbr_indices = res.get("nbr_indices")
        self.nbr_coords = res.get("nbr_coords")
        self._invalidate_head_heat_cache()
        self._rebuild_nbr_cache()
        self._sync_anim_timer()
        self.update()
        if self.isVisible():
            self._settle_timer.start()

    def set_snippet(self, key: str, tier: str, pil_img: Image.Image) -> None:
        kl = key.strip().lower()
        self.snippets[kl] = (tier, _pil_to_qpixmap(pil_img), pil_img)
        if self._billboard_cache:
            stale_keys = [ck for ck in self._billboard_cache if ck[0] == kl]
            for ck in stale_keys:
                del self._billboard_cache[ck]
        self.resolving_keys.discard(kl)
        self._sync_anim_timer()
        self.update()

    def clear_snippets(self) -> None:
        self.snippets.clear()
        self._billboard_cache.clear()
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
                self.update()
                return

        # Fall back to cached base info dicts when the focused word is off-screen
        if self.atlas is not None and self._atlas_cache_source is not self.atlas:
            self._rebuild_atlas_cache()
        if self.galaxy is not None and self._galaxy_cache_source is not self.galaxy:
            self._rebuild_galaxy_cache()

        candidate_lists: list[list[dict[str, Any]]] = []
        if self.view_mode == "neighborhood" and self._nbr_infos:
            candidate_lists.append(self._nbr_infos)
        if self._atlas_base_infos:
            candidate_lists.append(self._atlas_base_infos)
        elif self._galaxy_base_infos:
            candidate_lists.append(self._galaxy_base_infos)

        for info_list in candidate_lists:
            for info in info_list:
                if info.get("key") == self.selected_key:
                    atlas_idx = info.get("atlas_idx")
                    if (
                        self.atlas is not None
                        and self.heatmap_values is not None
                        and isinstance(atlas_idx, int)
                        and 0 <= atlas_idx < len(self.heatmap_values)
                    ):
                        info["heat"] = float(self.heatmap_values[atlas_idx])
                    info["erased"] = self._is_word_erased(str(info.get("word", word)))
                    snip = self.snippets.get(wl)
                    if snip is not None:
                        info["snippet_tier"] = snip[0]
                        info["snippet_pil"] = snip[2]
                    else:
                        info["snippet_tier"] = None
                        info["snippet_pil"] = None
                    self.selection_changed.emit(info)
                    self.update()
                    return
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

    def _invalidate_head_heat_cache(self) -> None:
        self._head_heat_cache.clear()
        self._head_heat_cache_key = None
        self._head_heat_cache_refs = (None, None)
        self._pulsing_heads_cache = None
        self._pulsing_heads_cache_key = None
        self._pulsing_heads_cache_refs = (None, None)

    def _refresh_dict_metadata(self) -> None:
        self._dict_meta_source = self.dict_res
        self._layers_head_infos = []
        self._layers_head_infos_key = None
        self._layers_head_infos_refs = (None, None)
        if self.dict_res is not None and self.dict_res.entries:
            self._dict_max_energy = max(e.total_energy for e in self.dict_res.entries) or 1.0
        else:
            self._dict_max_energy = 1.0
        if self.dict_res is not None:
            self._head_short_words = {
                key: (", ".join(w for w, _ in entry.axes[0].pos_words[:3]) if entry.axes else "")
                for key, entry in self.dict_res.entry_map.items()
            }
        else:
            self._head_short_words = {}

    def _rebuild_atlas_cache(self) -> None:
        atlas = self.atlas
        self._atlas_cache_source = atlas
        self._heatmap_values_source = None
        self._heatmap_values_list = None
        raw_coords = getattr(atlas, "global_coords", None)
        if atlas is None or raw_coords is None:
            self._atlas_coords_f64 = None
            self._atlas_static_nodes = []
            self._atlas_base_infos = []
            self._atlas_visible_nodes = []
            return
        n_words = min(len(atlas.words), len(raw_coords))
        if n_words > 0:
            coords_f64 = np.ascontiguousarray(raw_coords[:n_words], dtype=np.float64)
        else:
            coords_f64 = np.empty((0, 3), dtype=np.float64)
        self._atlas_coords_f64 = coords_f64
        we_list = np.asarray(atlas.weight_energy[:n_words], dtype=np.float64).tolist() if n_words > 0 else []
        coords_list = coords_f64.tolist()
        static_nodes: list[
            tuple[int, str, str, tuple[Any, ...], str, tuple[float, float, float], float, QColor]
        ] = []
        base_infos: list[dict[str, Any]] = []
        visible_nodes: list[dict[str, Any]] = []
        bright_target = QColor(255, 244, 195)
        for idx in range(n_words):
            word = atlas.words[idx]
            wl = word.lower()
            key = ("word", wl)
            cat = atlas.categories[idx]
            xyz = coords_list[idx]
            pos3 = (float(xyz[0]), float(xyz[1]), float(xyz[2]))
            w_energy = float(we_list[idx])
            cat_c = CAT_COLORS.get(cat, CAT_COLORS["other"])
            browse_col = _lerp_color(cat_c, bright_target, max(0.0, (w_energy - 0.55) * 0.65))
            static_nodes.append((idx, word, wl, key, cat, pos3, w_energy, browse_col))
            base_infos.append(
                {
                    "kind": "word",
                    "key": key,
                    "atlas_idx": idx,
                    "word": word,
                    "category": cat,
                    "heat": w_energy,
                    "weight_energy": w_energy,
                    "pos3": pos3,
                    "erased": False,
                    "snippet_tier": None,
                    "snippet_pil": None,
                    "is_demo": False,
                }
            )
            visible_nodes.append(
                {
                    "word": word,
                    "sx": 0.0,
                    "sy": 0.0,
                    "sz": 0.0,
                    "heat": w_energy,
                    "selected": False,
                }
            )
        self._atlas_static_nodes = static_nodes
        self._atlas_base_infos = base_infos
        self._atlas_visible_nodes = visible_nodes

    def _rebuild_nbr_cache(self) -> None:
        atlas = self.atlas
        nbr_indices = self.nbr_indices
        nbr_coords = self.nbr_coords
        self._nbr_cache_source = (atlas, nbr_indices, nbr_coords)
        self._heatmap_values_source = None
        self._heatmap_values_list = None
        if atlas is None or nbr_indices is None or nbr_coords is None:
            self._nbr_valid_indices = []
            self._nbr_coords_f64 = None
            self._nbr_pos3 = []
            self._nbr_infos = []
            self._nbr_visible_nodes = []
            return
        if self._atlas_cache_source is not atlas:
            self._rebuild_atlas_cache()
        n_words = len(atlas.words)
        valid_pos: list[int] = []
        valid_indices: list[int] = []
        for pos_i, idx in enumerate(nbr_indices):
            if 0 <= idx < n_words:
                valid_pos.append(pos_i)
                valid_indices.append(idx)
        if not valid_pos:
            self._nbr_valid_indices = []
            self._nbr_coords_f64 = None
            self._nbr_pos3 = []
            self._nbr_infos = []
            self._nbr_visible_nodes = []
            return
        coords_f64 = np.ascontiguousarray(np.asarray(nbr_coords, dtype=np.float64)[valid_pos], dtype=np.float64)
        coords_list = coords_f64.tolist()
        nbr_pos3: list[tuple[float, float, float]] = []
        nbr_infos: list[dict[str, Any]] = []
        nbr_visible: list[dict[str, Any]] = []
        static_nodes = self._atlas_static_nodes
        for rank_i, idx in enumerate(valid_indices):
            _, word, _wl, key, cat, _gpos, w_energy, _bcol = static_nodes[idx]
            xyz = coords_list[rank_i]
            pos3 = (float(xyz[0]), float(xyz[1]), float(xyz[2]))
            nbr_pos3.append(pos3)
            nbr_infos.append(
                {
                    "kind": "word",
                    "key": key,
                    "atlas_idx": idx,
                    "word": word,
                    "category": cat,
                    "heat": w_energy,
                    "weight_energy": w_energy,
                    "pos3": pos3,
                    "erased": False,
                    "snippet_tier": None,
                    "snippet_pil": None,
                    "is_demo": False,
                }
            )
            nbr_visible.append(
                {
                    "word": word,
                    "sx": 0.0,
                    "sy": 0.0,
                    "sz": 0.0,
                    "heat": w_energy,
                    "selected": False,
                }
            )
        self._nbr_valid_indices = valid_indices
        self._nbr_coords_f64 = coords_f64
        self._nbr_pos3 = nbr_pos3
        self._nbr_infos = nbr_infos
        self._nbr_visible_nodes = nbr_visible

    def _rebuild_galaxy_cache(self) -> None:
        galaxy = self.galaxy
        self._galaxy_cache_source = galaxy
        if galaxy is None or not galaxy.stars:
            self._galaxy_coords_f64 = None
            self._galaxy_static_nodes = []
            self._galaxy_base_infos = []
            self._galaxy_visible_nodes = []
            return
        coords_f64 = np.ascontiguousarray([st.pos for st in galaxy.stars], dtype=np.float64)
        static_nodes: list[
            tuple[int, str, str, tuple[Any, ...], str, tuple[float, float, float], float, QColor]
        ] = []
        base_infos: list[dict[str, Any]] = []
        visible_nodes: list[dict[str, Any]] = []
        for idx, st in enumerate(galaxy.stars):
            wl = st.word.lower()
            key = ("word", wl)
            cat_c = CAT_COLORS.get(st.category, CAT_COLORS["other"])
            static_nodes.append((idx, st.word, wl, key, st.category, st.pos, 0.5, cat_c))
            base_infos.append(
                {
                    "kind": "word",
                    "key": key,
                    "atlas_idx": idx,
                    "word": st.word,
                    "category": st.category,
                    "heat": 0.35,
                    "weight_energy": 0.5,
                    "pos3": st.pos,
                    "erased": False,
                    "snippet_tier": None,
                    "snippet_pil": None,
                    "is_demo": False,
                }
            )
            visible_nodes.append(
                {
                    "word": st.word,
                    "sx": 0.0,
                    "sy": 0.0,
                    "sz": 0.0,
                    "heat": 0.35,
                    "selected": False,
                }
            )
        self._galaxy_coords_f64 = coords_f64
        self._galaxy_static_nodes = static_nodes
        self._galaxy_base_infos = base_infos
        self._galaxy_visible_nodes = visible_nodes

    def _ensure_layers_geometry_cache(self, layer_heads: list[int]) -> None:
        geom_key = tuple(layer_heads)
        if self._layers_geom_key == geom_key and self._layers_all_coords is not None:
            return

        n_layers = max(1, len(layer_heads))
        y_span = 1.95
        segs = 44
        pts_per_ring = segs + 1
        stride = 1 if n_layers <= 16 else (2 if n_layers <= 28 else 4)

        coords_rows: list[tuple[float, float, float]] = [
            (0.0, -y_span * 0.56, 0.0),
            (0.0, y_span * 0.56, 0.0),
        ]

        ring_start = len(coords_rows)
        layer_fracs: list[float] = []
        layer_ys: list[float] = []
        layer_radii: list[float] = []
        layer_ring_colors: list[QColor] = []
        layer_base_colors: list[QColor] = []
        ring_c0 = QColor(82, 128, 255, 62)
        ring_c1 = QColor(56, 214, 196, 62)
        orb_c0 = QColor(118, 108, 255)
        orb_c1 = QColor(56, 214, 196)

        ring_angles = [(si / segs) * math.pi * 2.0 for si in range(pts_per_ring)]
        ring_cos = [math.cos(a) for a in ring_angles]
        ring_sin = [math.sin(a) for a in ring_angles]

        for li in range(n_layers):
            frac = li / max(1, n_layers - 1)
            y = -y_span * 0.5 + frac * y_span
            radius = 0.88 + 0.16 * math.cos(frac * math.pi * 2.0)
            layer_fracs.append(frac)
            layer_ys.append(y)
            layer_radii.append(radius)
            layer_ring_colors.append(_lerp_color(ring_c0, ring_c1, frac))
            layer_base_colors.append(_lerp_color(orb_c0, orb_c1, frac))
            for si in range(pts_per_ring):
                coords_rows.append((ring_cos[si] * radius, y, ring_sin[si] * radius))

        label_start = len(coords_rows)
        label_texts: list[str] = []
        for li in range(n_layers):
            if li % stride == 0 or li == n_layers - 1:
                coords_rows.append((-layer_radii[li] - 0.18, layer_ys[li], 0.0))
                label_texts.append("Input" if li == 0 else ("Output" if li == n_layers - 1 else f"L{li + 1}"))

        head_start = len(coords_rows)
        head_offsets: list[tuple[int, int]] = []
        prev_head_indices: list[int] = []
        for li in range(n_layers):
            n_h = layer_heads[li] if li < len(layer_heads) else 0
            start_i = len(coords_rows) - head_start
            head_offsets.append((start_i, n_h))
            radius = layer_radii[li]
            y = layer_ys[li]
            prev_start, prev_count = head_offsets[li - 1] if li > 0 else (0, 0)
            for hi in range(n_h):
                ang = (hi / max(1, n_h)) * math.pi * 2.0 + li * 0.18
                coords_rows.append((math.cos(ang) * radius, y, math.sin(ang) * radius))
                if li > 0 and prev_count > 0:
                    pj = int((hi / max(1, n_h)) * prev_count) % prev_count
                    prev_head_indices.append(prev_start + pj)
                else:
                    prev_head_indices.append(-1)

        ring_polys = [QPolygonF([QPointF(0.0, 0.0) for _ in range(pts_per_ring)]) for _ in range(n_layers)]
        self._layers_all_coords = np.ascontiguousarray(coords_rows, dtype=np.float64)
        self._layers_geom_meta = {
            "n_layers": n_layers,
            "pts_per_ring": pts_per_ring,
            "ring_start": ring_start,
            "ring_polys": ring_polys,
            "label_start": label_start,
            "label_texts": label_texts,
            "head_start": head_start,
            "head_offsets": head_offsets,
            "prev_head_indices": prev_head_indices,
            "layer_fracs": layer_fracs,
            "layer_ring_colors": layer_ring_colors,
            "layer_base_colors": layer_base_colors,
        }
        self._layers_geom_key = geom_key

    def _ensure_layers_head_infos(
        self,
        layer_names: list[str],
        head_offsets: list[tuple[int, int]],
        entry_map: dict[tuple[int, int], HeadDictionaryEntry],
        is_demo: bool,
    ) -> list[dict[str, Any]]:
        assert self._layers_geom_key is not None
        cache_key = (id(self.dict_res), id(self.xray_res), self._layers_geom_key)
        if self._layers_head_infos_key == cache_key and self._layers_head_infos:
            return self._layers_head_infos
        n_layers = len(layer_names)
        short_words_map = self._head_short_words
        head_infos: list[dict[str, Any]] = []
        for li in range(n_layers):
            layer_name = layer_names[li]
            _h_offset, n_h = head_offsets[li]
            for hi in range(n_h):
                entry = entry_map.get((li, hi))
                short_words = short_words_map.get((li, hi), "")
                head_infos.append(
                    {
                        "kind": "head",
                        "key": ("head", li, hi),
                        "layer_idx": li,
                        "layer_name": layer_name,
                        "total_layers": n_layers,
                        "head_idx": hi,
                        "entry": entry,
                        "heat": 0.0,
                        "scale": 1.0,
                        "short_words": short_words,
                        "prompt": short_words,
                        "is_demo": is_demo,
                    }
                )
        self._layers_head_infos = head_infos
        self._layers_head_infos_key = cache_key
        self._layers_head_infos_refs = (self.dict_res, self.xray_res)
        return head_infos

    def _head_heat(self, li: int, hi: int, entry: HeadDictionaryEntry | None) -> float:
        q = (self.active_query or self.search_text).strip().lower()
        cache_key = (id(self.dict_res), id(self.xray_res), q)
        if self._head_heat_cache_key != cache_key:
            self._head_heat_cache.clear()
            self._head_heat_cache_key = cache_key
            self._head_heat_cache_refs = (self.dict_res, self.xray_res)

        head_key = (li, hi)
        cached = self._head_heat_cache.get(head_key)
        if cached is not None:
            return cached

        heat = 0.0
        if self.xray_res is not None:
            if 0 <= li < self.xray_res.scores_norm.shape[0] and 0 <= hi < self.xray_res.layer_heads[li]:
                heat = float(self.xray_res.scores_norm[li, hi])
                self._head_heat_cache[head_key] = heat
                return heat
        if q and entry is not None:
            for ax in entry.axes:
                for w, sim in ax.pos_words:
                    if q in w.lower():
                        heat = min(1.0, max(0.55, sim * 6.0))
                        self._head_heat_cache[head_key] = heat
                        return heat
                for w, _ in ax.neg_words:
                    if q in w.lower():
                        heat = 0.4
                        self._head_heat_cache[head_key] = heat
                        return heat
        self._head_heat_cache[head_key] = heat
        return heat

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
        self._ensure_layers_geometry_cache(layer_heads)
        assert self._layers_all_coords is not None
        meta = self._layers_geom_meta

        if self._dict_meta_source is not self.dict_res:
            self._refresh_dict_metadata()
        max_energy = self._dict_max_energy

        # Batch-project spine, all ring vertices, all layer labels, and all heads in one NumPy pass
        sx_arr, sy_arr, sz_arr, sc_arr = self._project_batch(self._layers_all_coords, w, h, trig)
        sx_list = sx_arr.tolist()
        sy_list = sy_arr.tolist()
        sz_list = sz_arr.tolist()
        sc_list = sc_arr.tolist()

        if max(sx_list[0], sx_list[1]) >= -2.0 and min(sx_list[0], sx_list[1]) <= w + 2.0 and max(sy_list[0], sy_list[1]) >= -2.0 and min(sy_list[0], sy_list[1]) <= h + 2.0:
            draw_items.append(
                {
                    "kind": "line",
                    "z": (sz_list[0] + sz_list[1]) * 0.5 + 0.5,
                    "p1": QPointF(sx_list[0], sy_list[0]),
                    "p2": QPointF(sx_list[1], sy_list[1]),
                    "color": QColor(120, 140, 220, 38),
                    "width": 1.6,
                }
            )

        pts_per_ring: int = meta["pts_per_ring"]
        ring_start: int = meta["ring_start"]
        ring_polys: list[QPolygonF] = meta["ring_polys"]
        label_start: int = meta["label_start"]
        label_texts: list[str] = meta["label_texts"]
        head_start: int = meta["head_start"]
        head_offsets: list[tuple[int, int]] = meta["head_offsets"]
        prev_head_indices: list[int] = meta["prev_head_indices"]
        layer_fracs: list[float] = meta["layer_fracs"]
        layer_ring_colors: list[QColor] = meta["layer_ring_colors"]
        layer_base_colors: list[QColor] = meta["layer_base_colors"]

        head_infos = self._ensure_layers_head_infos(layer_names, head_offsets, entry_map, is_demo)

        for li in range(n_layers):
            r0 = ring_start + li * pts_per_ring
            r1 = r0 + pts_per_ring
            xs = sx_list[r0:r1]
            ys = sy_list[r0:r1]
            if max(xs) < -2.0 or min(xs) > w + 2.0 or max(ys) < -2.0 or min(ys) > h + 2.0:
                continue
            poly = ring_polys[li]
            for si in range(pts_per_ring):
                poly[si] = QPointF(xs[si], ys[si])
            z_avg = sum(sz_list[r0:r1]) / pts_per_ring
            draw_items.append(
                {"kind": "ring", "z": z_avg + 0.08, "pts": poly, "color": layer_ring_colors[li], "width": 1.25}
            )

        for idx_l, label_txt in enumerate(label_texts):
            lk = label_start + idx_l
            lx = sx_list[lk]
            ly = sy_list[lk]
            if lx < -80.0 or lx > w + 20.0 or ly < -20.0 or ly > h + 24.0:
                continue
            draw_items.append(
                {
                    "kind": "layer_label",
                    "z": sz_list[lk] + 0.2,
                    "pos": QPointF(lx, ly),
                    "text": label_txt,
                }
            )

        erased_tint = QColor(255, 92, 118, 135)
        head_scales = self.head_scales
        selected_key = self.selected_key
        hover_key = self.hover_key
        pulse_phase = self.pulse_phase
        is_generating = self.is_generating

        for li in range(n_layers):
            frac = layer_fracs[li]
            base_col = layer_base_colors[li]
            h_offset, n_h = head_offsets[li]
            for hi in range(n_h):
                h_local = h_offset + hi
                hk = head_start + h_local
                sx = sx_list[hk]
                sy = sy_list[hk]
                sz = sz_list[hk]
                sc = sc_list[hk]

                # Conservative orb visibility (max halo_r = 26.0 * 3.2 = 83.2) and cross-layer edge AABB
                orb_maybe_visible = -84.0 <= sx <= w + 84.0 and -84.0 <= sy <= h + 84.0
                prev_local = prev_head_indices[h_local]
                edge_visible = False
                pk = -1
                if prev_local >= 0:
                    pk = head_start + prev_local
                    px = sx_list[pk]
                    py = sy_list[pk]
                    edge_visible = (
                        max(px, sx) >= -3.0
                        and min(px, sx) <= w + 3.0
                        and max(py, sy) >= -3.0
                        and min(py, sy) <= h + 3.0
                    )
                if not orb_maybe_visible and not edge_visible:
                    continue

                entry = entry_map.get((li, hi))
                scale_val = float(head_scales.get((li, hi), 1.0))
                heat = self._head_heat(li, hi, entry)
                if is_demo:
                    heat = max(0.0, 0.5 + 0.5 * math.sin(li * 0.7 + hi * 1.1 + pulse_phase * 0.4) - 0.4)

                pos_pt: QPointF | None = None

                if edge_visible:
                    pulse = 0.5 + 0.5 * math.sin(pulse_phase * 1.3 - frac * 6.0 + hi)
                    alpha = int(18 + (58 * heat) + (42 * pulse if is_generating else 0))
                    if scale_val < 0.5:
                        alpha = int(alpha * 0.25)
                    tcol = QColor(255, 200, 110, min(190, alpha)) if heat > 0.45 else QColor(110, 160, 255, min(140, alpha))
                    pos_pt = QPointF(sx, sy)
                    draw_items.append(
                        {
                            "kind": "line",
                            "z": (sz + sz_list[pk]) * 0.5 + 0.14,
                            "p1": QPointF(sx_list[pk], sy_list[pk]),
                            "p2": pos_pt,
                            "color": tcol,
                            "width": 1.0 + 1.4 * heat,
                        }
                    )

                if not orb_maybe_visible:
                    continue

                e_frac = (entry.total_energy / max_energy) if entry is not None else 0.7
                base_r = (0.048 + 0.036 * e_frac) * sc
                if heat > 0.45:
                    base_r *= 1.0 + 0.35 * heat + (0.08 * math.sin(pulse_phase + hi) if not is_demo else 0.0)
                if scale_val < 0.99:
                    base_r *= 0.62 + 0.38 * scale_val
                base_r = max(4.5, min(26.0, base_r))

                info = head_infos[h_local]
                key = info["key"]
                is_sel = key == selected_key
                is_hov = key == hover_key
                halo_r = base_r * (3.2 if (is_sel or is_hov or heat > 0.55) else 2.2)
                margin = max(halo_r, base_r + 7.0, 11.0)
                if sx + margin < 0.0 or sx - margin > w or sy + margin < 0.0 or sy - margin > h:
                    continue

                if heat > 0.15:
                    orb_col = _lerp_color(base_col, _inferno_color(heat), min(1.0, heat * 1.15))
                else:
                    orb_col = base_col
                if scale_val < 0.99:
                    orb_col = _lerp_color(erased_tint, orb_col, scale_val * 0.5)

                info["heat"] = heat
                info["scale"] = scale_val

                if pos_pt is None:
                    pos_pt = QPointF(sx, sy)
                short_words = info["short_words"]
                draw_items.append(
                    {
                        "kind": "orb",
                        "z": sz,
                        "pos": pos_pt,
                        "r": base_r,
                        "color": orb_col,
                        "heat": heat,
                        "scale": scale_val,
                        "selected": is_sel,
                        "hovered": is_hov,
                        "label": short_words if (is_sel or is_hov) else "",
                        "info": info,
                    }
                )
                hit_targets.append({"pos": pos_pt, "r": max(11.0, base_r + 4.0), "z": sz, "info": info})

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

        # Reuse cached contiguous float64 coordinates and static node metadata
        coords_arr: np.ndarray | None = None
        is_nbr_mode = False
        use_atlas = False
        heat_list: list[float] = []
        static_nodes: list[
            tuple[int, str, str, tuple[Any, ...], str, tuple[float, float, float], float, QColor]
        ] = []
        base_infos: list[dict[str, Any]] = []
        vis_nodes: list[dict[str, Any]] = []
        nbr_indices_valid: list[int] = []

        if self.atlas is not None:
            use_atlas = True
            if self._atlas_cache_source is not self.atlas:
                self._rebuild_atlas_cache()
            heat_arr = (
                self.heatmap_values
                if (self.heatmap_values is not None and len(self.heatmap_values) == len(self.atlas.words))
                else self.atlas.weight_energy
            )
            if self._heatmap_values_source is not heat_arr or self._heatmap_values_list is None:
                self._heatmap_values_source = heat_arr
                self._heatmap_values_list = np.asarray(heat_arr, dtype=np.float64).tolist()
            heat_list = self._heatmap_values_list
            static_nodes = self._atlas_static_nodes

            if self.view_mode == "neighborhood" and self.nbr_indices is not None and self.nbr_coords is not None:
                if self._nbr_cache_source != (self.atlas, self.nbr_indices, self.nbr_coords):
                    self._rebuild_nbr_cache()
                is_nbr_mode = True
                nbr_indices_valid = self._nbr_valid_indices
                coords_arr = self._nbr_coords_f64
                base_infos = self._nbr_infos
                vis_nodes = self._nbr_visible_nodes
            else:
                coords_arr = self._atlas_coords_f64
                base_infos = self._atlas_base_infos
                vis_nodes = self._atlas_visible_nodes
        elif self.galaxy is not None:
            if self._galaxy_cache_source is not self.galaxy:
                self._rebuild_galaxy_cache()
            coords_arr = self._galaxy_coords_f64
            static_nodes = self._galaxy_static_nodes
            base_infos = self._galaxy_base_infos
            vis_nodes = self._galaxy_visible_nodes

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

        # Batch-project all cached node coordinates with NumPy
        n_nodes = len(nbr_indices_valid) if is_nbr_mode else len(static_nodes)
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
        if is_nbr_mode and n_nodes > 0:
            center_proj = (sx_list[0], sy_list[0], sz_list[0])

        word_proj_map: dict[str, tuple[float, float, float]] = {}
        has_probe = self.probe_info is not None
        has_erased = bool(self.erased_words)
        has_snippets = bool(self.snippets)
        has_resolving = bool(self.resolving_keys)
        snippets = self.snippets
        resolving_keys = self.resolving_keys
        selected_key = self.selected_key
        hover_key = self.hover_key
        show_billboards = self.show_billboards
        billboard_scale = self.billboard_scale
        pulse_phase = self.pulse_phase
        near_z_cutoff = self.distance * 0.78
        erased_col = QColor(255, 86, 112, 130)
        exact_col = QColor(255, 246, 174)
        self._visible_word_nodes = vis_nodes if n_nodes > 0 else []

        for rank_i in range(n_nodes):
            node_idx = nbr_indices_valid[rank_i] if is_nbr_mode else rank_i
            _atlas_idx, word, wl, key, _cat, _pos3, _w_energy, browse_col = static_nodes[node_idx]
            heat = heat_list[node_idx] if use_atlas else 0.35

            sx = sx_list[rank_i]
            sy = sy_list[rank_i]
            sz = sz_list[rank_i]
            sc = sc_list[rank_i]
            if has_probe:
                word_proj_map[wl] = (sx, sy, sz)

            is_sel = key == selected_key

            # Keep _visible_word_nodes coordinates updated for get_visible_unresolved_nodes
            vnode = vis_nodes[rank_i]
            vnode["sx"] = sx
            vnode["sy"] = sy
            vnode["sz"] = sz
            vnode["heat"] = heat
            vnode["selected"] = is_sel

            pos_pt: QPointF | None = None

            # Soft radial filaments in neighborhood mode for the hottest 14 neighbors (segment AABB culled)
            if center_proj is not None and 0 < rank_i <= 14:
                cx_p, cy_p, cz_p = center_proj
                if max(cx_p, sx) >= -2.0 and min(cx_p, sx) <= w + 2.0 and max(cy_p, sy) >= -2.0 and min(cy_p, sy) <= h + 2.0:
                    a_f = int(28 + 85 * heat)
                    pos_pt = QPointF(sx, sy)
                    draw_items.append(
                        {
                            "kind": "line",
                            "z": (sz + cz_p) * 0.5 + 0.12,
                            "p1": QPointF(cx_p, cy_p),
                            "p2": pos_pt,
                            "color": QColor(255, 198, 108, min(145, a_f)),
                            "width": 0.9 + 1.1 * heat,
                        }
                    )

            snip = snippets.get(wl) if has_snippets else None  # (tier, QPixmap, PIL) or None
            is_hov = key == hover_key
            is_exact = bool(q_active and wl == q_active) or bool(q_typed and q_typed in wl)

            # Should this node render as a resolved 3D image-snippet billboard?
            if show_billboards and (snip is not None):
                tier, pix, _ = snip
                # Perspective-scaled card size boosted for hot/selected/hovered cards
                base_card = (0.145 + 0.085 * heat) * sc * billboard_scale
                if is_sel or is_hov:
                    base_card *= 1.38
                elif is_exact:
                    base_card *= 1.22
                card_sz = max(24.0, min(132.0, base_card))
                glow_r = (card_sz * 0.5) * (1.85 if (is_sel or is_hov) else 1.45)
                margin = glow_r + 2.0
                if sx + margin < 0.0 or sx - margin > w or sy + margin < 0.0 or sy - margin > h:
                    continue

                erased = self._is_word_erased(word) if has_erased else False
                if erased:
                    col = erased_col
                elif is_exact:
                    col = exact_col
                elif has_heatmap:
                    col = _inferno_color(heat)
                else:
                    col = browse_col

                info = base_infos[rank_i]
                info["heat"] = heat
                info["erased"] = erased
                info["snippet_tier"] = snip[0]
                info["snippet_pil"] = snip[2]

                if pos_pt is None:
                    pos_pt = QPointF(sx, sy)
                show_lbl = is_sel or is_hov or is_exact or card_sz >= 42.0
                draw_items.append(
                    {
                        "kind": "billboard",
                        "z": sz,
                        "pos": pos_pt,
                        "size": card_sz,
                        "pixmap": pix,
                        "snippet_key": wl,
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
                hit_targets.append({"pos": pos_pt, "r": max(16.0, card_sz * 0.56), "z": sz, "info": info})
            else:
                # Glowing heatmap star / orb
                is_resolving = (wl in resolving_keys) if has_resolving else False
                base_r = (0.019 + 0.022 * heat) * sc
                if is_exact:
                    base_r *= 1.5
                elif is_resolving:
                    base_r *= 1.25 + 0.2 * math.sin(pulse_phase * 2.2)
                r = max(3.2, min(16.0, base_r))
                highlight = is_exact or (has_heatmap and heat > 0.72)
                halo_r = r * (3.2 if (is_sel or is_hov or highlight or heat > 0.55) else 2.2)
                margin = max(halo_r, r + 7.0, 10.0)
                if sx + margin < 0.0 or sx - margin > w or sy + margin < 0.0 or sy - margin > h:
                    continue

                erased = self._is_word_erased(word) if has_erased else False
                if erased:
                    col = erased_col
                elif is_exact:
                    col = exact_col
                elif has_heatmap:
                    col = _inferno_color(heat)
                else:
                    col = browse_col

                info = base_infos[rank_i]
                info["heat"] = heat
                info["erased"] = erased
                if snip is not None:
                    info["snippet_tier"] = snip[0]
                    info["snippet_pil"] = snip[2]
                elif info["snippet_tier"] is not None:
                    info["snippet_tier"] = None
                    info["snippet_pil"] = None

                if pos_pt is None:
                    pos_pt = QPointF(sx, sy)
                show_lbl = (
                    is_exact
                    or erased
                    or is_sel
                    or is_hov
                    or is_resolving
                    or (has_heatmap and heat > 0.68)
                    or sz < near_z_cutoff
                )
                draw_items.append(
                    {
                        "kind": "star",
                        "z": sz,
                        "pos": pos_pt,
                        "r": r,
                        "color": col,
                        "highlight": highlight,
                        "heat": heat,
                        "resolving": is_resolving,
                        "erased": erased,
                        "selected": is_sel,
                        "hovered": is_hov,
                        "label": word if show_lbl else "",
                        "info": info,
                    }
                )
                hit_targets.append({"pos": pos_pt, "r": max(10.0, r + 5.0), "z": sz, "info": info})

        # Draw active 3D Space Probe (interpolated point between words!)
        if self.probe_info is not None:
            px3, py3, pz3 = self.probe_info["pos"]
            sx, sy, sz, sc = self._project(px3, py3, pz3, w, h, trig)
            pkey = str(self.probe_info["key"]).lower()
            snip = self.snippets.get(pkey)
            recipe = self.probe_info.get("recipe") or []

            # Connect probe to its blended donor words with glowing cyan threads (segment AABB culled)
            probe_pt: QPointF | None = None
            for bw, bw_val in recipe:
                lp = word_proj_map.get(bw.lower())
                if lp is not None:
                    if max(sx, lp[0]) >= -3.0 and min(sx, lp[0]) <= w + 3.0 and max(sy, lp[1]) >= -3.0 and min(sy, lp[1]) <= h + 3.0:
                        if probe_pt is None:
                            probe_pt = QPointF(sx, sy)
                        draw_items.append(
                            {
                                "kind": "line",
                                "z": (sz + lp[2]) * 0.5 + 0.02,
                                "p1": probe_pt,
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
                probe_margin = (card_sz * 0.5) * 1.85 + 2.0
                if sx + probe_margin >= 0.0 and sx - probe_margin <= w and sy + probe_margin >= 0.0 and sy - probe_margin <= h:
                    if probe_pt is None:
                        probe_pt = QPointF(sx, sy)
                    draw_items.append(
                        {
                            "kind": "billboard",
                            "z": sz - 0.02,
                            "pos": probe_pt,
                            "size": card_sz,
                            "pixmap": snip[1],
                            "snippet_key": pkey,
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
                    hit_targets.append({"pos": probe_pt, "r": card_sz * 0.58, "z": sz - 0.02, "info": p_info})
            else:
                probe_r = 10.0 + 2.0 * math.sin(self.pulse_phase * 2.0)
                probe_margin = max(probe_r * 3.2, probe_r + 7.0, 16.0)
                if sx + probe_margin >= 0.0 and sx - probe_margin <= w and sy + probe_margin >= 0.0 and sy - probe_margin <= h:
                    if probe_pt is None:
                        probe_pt = QPointF(sx, sy)
                    draw_items.append(
                        {
                            "kind": "star",
                            "z": sz - 0.02,
                            "pos": probe_pt,
                            "r": probe_r,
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
                    hit_targets.append({"pos": probe_pt, "r": 16.0, "z": sz - 0.02, "info": p_info})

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

    def _get_orb_pixmap(self, color: QColor) -> QPixmap:
        key = (color.red() & 0xF0, color.green() & 0xF0, color.blue() & 0xF0)
        pix = self._orb_cache.get(key)
        if pix is None:
            size = 64
            half = size * 0.5
            pix = QPixmap(size, size)
            pix.fill(Qt.GlobalColor.transparent)
            op = QPainter(pix)
            op.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            base_c = QColor(key[0], key[1], key[2])
            core_grad = QRadialGradient(QPointF(half - half * 0.3, half - half * 0.35), half * 1.25)
            hi_c = _lerp_color(base_c, QColor(255, 255, 255), 0.65)
            hi_c.setAlpha(245)
            mid_c = QColor(base_c)
            mid_c.setAlpha(225)
            dk_c = _lerp_color(base_c, QColor(10, 12, 24), 0.55)
            dk_c.setAlpha(210)
            core_grad.setColorAt(0.0, hi_c)
            core_grad.setColorAt(0.45, mid_c)
            core_grad.setColorAt(1.0, dk_c)
            op.setPen(Qt.PenStyle.NoPen)
            op.setBrush(QBrush(core_grad))
            op.drawEllipse(QPointF(half, half), half - 0.5, half - 0.5)
            op.end()
            if len(self._orb_cache) >= 256:
                self._orb_cache.clear()
            self._orb_cache[key] = pix
        return pix

    def _get_billboard_pixmap(self, snippet_key: str, tier: str, pix: QPixmap, sz_px: float) -> QPixmap:
        bucket_px = max(24, min(140, (int(sz_px + 4.0) // 8) * 8))
        cache_key = (snippet_key, tier, bucket_px)
        cached = self._billboard_cache.get(cache_key)
        if cached is not None:
            return cached
        rounded = QPixmap(bucket_px, bucket_px)
        rounded.fill(Qt.GlobalColor.transparent)
        bp = QPainter(rounded)
        bp.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        bp.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        clip = QPainterPath()
        clip.addRoundedRect(QRectF(0.0, 0.0, float(bucket_px), float(bucket_px)), 7.0, 7.0)
        bp.setClipPath(clip)
        bp.drawPixmap(0, 0, bucket_px, bucket_px, pix)
        bp.end()
        if len(self._billboard_cache) >= 256:
            self._billboard_cache.pop(next(iter(self._billboard_cache)))
        self._billboard_cache[cache_key] = rounded
        return rounded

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
        for sx, sy, sz, da in zip(dsx.tolist(), dsy.tolist(), dsz.tolist(), self._dust_alpha.tolist(), strict=True):
            if 0.0 <= sx <= w and 0.0 <= sy <= h:
                a = int(255 * da * max(0.2, 1.0 - sz / 7.5))
                p.setBrush(QColor(175, 198, 255, a))
                p.drawEllipse(QPointF(sx, sy), 1.25, 1.25)

        if self.view_mode == "layers":
            items, hits = self._build_layers_scene(w, h, trig)
        else:
            items, hits = self._build_embedding_scene(w, h, trig)

        self._hit_targets = hits
        self._hit_targets_dirty = True
        items.sort(key=lambda d: d["z"], reverse=True)

        p.setFont(self._label_font)
        fm = QFontMetrics(self._label_font)
        deferred_labels: list[tuple[QPointF, float, str, bool, float, str]] = []
        halo_src = QRectF(0.0, 0.0, 48.0, 48.0)
        orb_src = QRectF(0.0, 0.0, 64.0, 64.0)

        for it in items:
            kind = it["kind"]
            depth_fade = max(0.28, min(1.0, 1.25 - (it["z"] - (self.distance - 1.5)) * 0.24))

            if kind == "ring":
                pts = it["pts"]
                if pts:
                    p.setPen(QPen(it["color"], it["width"]))
                    p.setBrush(Qt.BrushStyle.NoBrush)
                    p.drawPolyline(pts)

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

                # Pre-clipped rounded-corner 3D image snippet billboard (cached)
                snippet_key = it.get("snippet_key") or f"pix:{pix.cacheKey()}"
                rounded_pix = self._get_billboard_pixmap(str(snippet_key), str(it.get("tier", "")), pix, sz_px)
                p.setOpacity(max(0.42, min(1.0, depth_fade + 0.12)))
                p.drawPixmap(
                    card_rect,
                    rounded_pix,
                    QRectF(0.0, 0.0, float(rounded_pix.width()), float(rounded_pix.height())),
                )
                p.setOpacity(1.0)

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
                    orb_pix = self._get_orb_pixmap(base_c)
                    p.setOpacity(depth_fade)
                    p.drawPixmap(
                        QRectF(pos.x() - r, pos.y() - r, r * 2.0, r * 2.0),
                        orb_pix,
                        orb_src,
                    )
                    p.setOpacity(1.0)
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
            if rx + rw < 0.0 or rx > w or ry + rh < 0.0 or ry > h:
                continue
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
        if self._hit_targets_dirty:
            self._hit_targets.sort(key=lambda t: t["z"])
            self._hit_targets_dirty = False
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
                    self._sync_anim_timer()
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


from tabs.common import pil_to_qpixmap  # noqa: E402

_pil_to_qpixmap = pil_to_qpixmap
