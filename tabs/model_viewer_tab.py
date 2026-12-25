"""
Model Viewer Tab — Full-Viewport 3D Embedding Word-Search Heatmap & Resolving Image-Snippet Explorer.
"""
from __future__ import annotations

from typing import Any

from PIL import Image
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QListWidgetItem, QWidget

from brain3d import CAT_LABELS, _friendly_layer_label
from model_atlas import EmbeddingAtlas, clear_snippet_cache
from reverse_lens import ConceptGalaxyLayout, HeadDictionaryEntry, ModelDictionaryResult
from xray import ConceptXRayResult

from .common import BaseWorkspaceTab, pil_to_qpixmap
from .model_viewer_subviews import (
    build_model_viewer_ui,
    build_subview_model_dictionary,
    build_subview_xray,
    on_auto_shrink_clicked,
    on_brush_scale_changed,
    on_dampen_settings_changed,
    on_decode_dict_clicked,
    on_dict_carve_axis,
    on_dict_carve_words,
    on_dict_head_selected,
    on_dict_shrink_head_clicked,
    on_heatmap_cell_sculpted,
    on_reset_regions_clicked,
    on_scan_xray_clicked,
    on_top_region_clicked,
    refresh_dict_list,
    refresh_top_regions_list,
    update_shrunk_summary,
)


class ModelViewerTab(BaseWorkspaceTab):
    """
    Explore the loaded diffusion model's text-embedding space and cross-attention weights in 3D:
      - Word-search heatmap (Combined Text + Weights / Text Embeddings / Weight Sensitivity)
      - Progressive 3D image-snippet billboards (Glimpse -> Crisp, disk-cached per model)
      - Search-Centered Local 3D Neighborhood & 3D Attention Layers views
      - 3D Space Probe: click empty space between words to preview blended embeddings
    """

    tab_id = "model_viewer"
    tab_title = "Model Viewer 3D"

    scan_requested = Signal()
    search_heatmap_requested = Signal(str, str)             # (query, heatmap_mode)
    resolve_snippets_requested = Signal(object, str, bool)  # (items_list, tier, is_background)
    scan_xray_2d_requested = Signal(str, str)               # (concept_word, baseline_word)
    decode_dictionary_requested = Signal(str)               # (mode: 'concept_atlas' | 'raw_vocab')
    send_to_image_requested = Signal(str)
    send_to_video_requested = Signal(str)
    erase_word_requested = Signal(str)
    carve_axis_requested = Signal(int, int, str, object)
    shrink_head_requested = Signal(int, int, float)
    restore_head_requested = Signal(int, int)
    sculpt_changed = Signal()
    toast_requested = Signal(str)

    def __init__(self, engine: Any, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.engine = engine
        self._busy = False
        self._selected_info: dict[str, Any] | None = None
        self._atlas: EmbeddingAtlas | None = None
        self._dict_res: ModelDictionaryResult | None = None
        self._xray_res: ConceptXRayResult | None = None
        self._galaxy: ConceptGalaxyLayout | None = None
        self._filtered_dict_entries: list[HeadDictionaryEntry] = []
        self._selected_dict_entry: HeadDictionaryEntry | None = None
        self._build_ui()

    def _build_ui(self) -> None:
        build_model_viewer_ui(self)

    def _switch_subview(self, idx: int) -> None:
        if 0 <= idx < self.subview_stack.count():
            self.subview_stack.setCurrentIndex(idx)

    def _build_subview_xray(self) -> QWidget:
        """Ported 2D Brain X-Ray attention-head heatmap & strictly-negative region sculptor."""
        return build_subview_xray(self)

    def _build_subview_model_dictionary(self) -> QWidget:
        """Ported Reverse Model Dictionary (SVD of cross-attention K/V mapped back to words)."""
        return build_subview_model_dictionary(self)

    # ------------------------------------------------------------------
    # Lifecycle & Public Hooks
    # ------------------------------------------------------------------

    def on_activated(self) -> None:
        super().on_activated()
        self.canvas.resume_timers()

    def on_deactivated(self) -> None:
        super().on_deactivated()
        self.canvas.pause_timers()

    def stop_timers(self) -> None:
        self.canvas.pause_timers()

    def on_busy_changed(self, busy: bool) -> None:
        self._busy = busy
        self.canvas.set_generating(busy)
        self.btn_scan.setEnabled(not busy)
        self.btn_search.setEnabled(not busy)
        self.btn_xray_scan.setEnabled(not busy)
        self.btn_dict_decode.setEnabled(not busy)
        self.btn_resolve_visible.setEnabled(not busy and self._atlas is not None)

    def on_model_loaded(self, _status: dict[str, Any]) -> None:
        self._atlas = None
        self._dict_res = None
        self._xray_res = None
        self._galaxy = None
        self._selected_info = None
        self._filtered_dict_entries = []
        self._selected_dict_entry = None
        self.canvas.clear_snippets()
        self.canvas.set_atlas(None)
        self.list_matches.clear()
        self.xray_heatmap.set_data(None, self.engine.sculptor.head_scales)
        self.list_top_regions.clear()
        self.list_dict_heads.clear()
        self.lbl_dict_meta.setText("Not decoded yet — click Decode Model or Scan Model.")
        self.lbl_atlas_stats.setText("Model loaded — scanning 3D embedding space…")
        self._show_preview_image(None, "No Preview")

    def set_scan_results(
        self,
        atlas: EmbeddingAtlas | None,
        dict_res: ModelDictionaryResult | None,
        galaxy: ConceptGalaxyLayout | None,
        cached_snippets: dict[str, tuple[str, Image.Image]],
        head_scales: dict[tuple[int, int], float],
        erased_words: set[str],
    ) -> None:
        self._atlas = atlas
        self._dict_res = dict_res
        self._galaxy = galaxy
        self.canvas.clear_snippets()
        for k, (tier, im) in cached_snippets.items():
            self.canvas.set_snippet(k, tier, im)
        self.canvas.set_scene_data(dict_res, self._xray_res, galaxy, head_scales, erased_words, atlas=atlas)
        if dict_res is not None:
            self.set_dictionary_result(dict_res)
        if atlas is not None:
            self.lbl_atlas_stats.setText(
                f"{len(atlas.words)} concepts · {len(cached_snippets)} cached cards · {len(dict_res.entries) if dict_res else 0} heads"
            )
            _, top = atlas.compute_heatmap(None, mode="weights")
            self._populate_matches(top, "Hottest Concepts by Weight Energy")
            self.btn_resolve_visible.setEnabled(not self._busy)
            if self.chk_auto_resolve.isChecked() and not self._busy:
                self._request_resolve_visible(limit=4, is_background=True)

    def set_heatmap_results(
        self,
        heat_res: dict[str, Any],
        xray_res: ConceptXRayResult | None,
        head_scales: dict[tuple[int, int], float],
        erased_words: set[str],
    ) -> None:
        self._xray_res = xray_res
        self.canvas.set_scene_data(self._dict_res, xray_res, self._galaxy, head_scales, erased_words, atlas=self._atlas)
        self.canvas.set_heatmap_query_result(heat_res)
        if xray_res is not None:
            self.set_xray_2d_result(xray_res)
        q = str(heat_res.get("query", "") or "")
        top = heat_res.get("top_matches") or []
        self._populate_matches(top, f"Heatmap Matches for “{q}”" if q else "Hottest Concepts")
        if q:
            self.canvas.focus_word(q)
            if self.chk_auto_resolve.isChecked() and not self._busy:
                self._request_resolve_visible(limit=4, is_background=True)

    def set_xray_2d_result(self, res: ConceptXRayResult) -> None:
        self._xray_res = res
        self.xray_heatmap.set_data(res, self.engine.sculptor.head_scales)
        self._refresh_top_regions_list()
        self._update_shrunk_summary()

    def set_dictionary_result(self, res: ModelDictionaryResult) -> None:
        self._dict_res = res
        mode_lbl = "Concept Atlas" if res.mode == "concept_atlas" else "Native Vocab"
        self.lbl_dict_meta.setText(
            f"{mode_lbl} · {res.vocab_size:,} words · {len(res.entries)} heads · dim {res.text_dim}"
        )
        self._refresh_dict_list()

    def sync_sculpt_state(self, head_scales: dict[tuple[int, int], float], erased_words: set[str]) -> None:
        self.canvas.set_scene_data(self._dict_res, self._xray_res, self._galaxy, head_scales, erased_words, atlas=self._atlas)
        self.xray_heatmap.head_scales = head_scales
        self.xray_heatmap.update()
        self._update_shrunk_summary()
        self._refresh_top_regions_list()
        if self._selected_dict_entry is not None:
            self._on_dict_head_selected(self.list_dict_heads.currentRow())

    def clear_pending_resolving(self) -> None:
        if self.canvas.resolving_keys:
            self.canvas.resolving_keys.clear()
            self.canvas._sync_anim_timer()
            self.canvas.update()

    def on_snippet_resolved(self, key: str, tier: str, pil_img: Image.Image, elapsed_ms: int) -> None:
        self.canvas.set_snippet(key, tier, pil_img)
        if self._atlas is not None:
            self.lbl_atlas_stats.setText(
                f"{len(self._atlas.words)} concepts · {len(self.canvas.snippets)} cards in 3D"
            )
        # Update right preview card immediately if this matches the selected item
        sel = self._selected_info
        if sel is not None:
            sel_key = self._item_snippet_key(sel)
            if sel_key == key.lower():
                sel["snippet_tier"] = tier
                sel["snippet_pil"] = pil_img
                badge = f"{'Crisp' if tier == 'crisp' else 'Glimpse'}" + (f" · {elapsed_ms} ms" if elapsed_ms > 0 else " · cached")
                self._show_preview_image(pil_img, badge)

    # ------------------------------------------------------------------
    # Internal Handlers
    # ------------------------------------------------------------------

    def _switch_mode(self, mode: str) -> None:
        self.canvas.set_view_mode(mode)
        if mode == "neighborhood" and self._atlas is not None and self.canvas.nbr_indices is None:
            # Build a neighborhood around currently selected word or hottest concept
            q = self.edit_search.text().strip()
            if not q and self._selected_info and self._selected_info.get("kind") == "word":
                q = str(self._selected_info.get("word", ""))
            if not q and self._atlas.words:
                q = self._atlas.words[int(self._atlas.weight_energy.argmax())]
            if q:
                self.search_heatmap_requested.emit(q, str(self.combo_heat_mode.currentData() or "combined"))

    def _on_search_typed(self, text: str) -> None:
        self.canvas.set_search_text(text)

    def _on_search_submit(self) -> None:
        q = self.edit_search.text().strip()
        mode = str(self.combo_heat_mode.currentData() or "combined")
        if self._atlas is None and getattr(self.engine, "pipe", None) is None:
            self.toast_requested.emit("Load a model first to search its 3D embeddings")
            return
        self.search_heatmap_requested.emit(q, mode)

    def _on_heat_mode_changed(self) -> None:
        if self._atlas is None:
            return
        q = self.edit_search.text().strip() or self.canvas.active_query
        mode = str(self.combo_heat_mode.currentData() or "combined")
        self.search_heatmap_requested.emit(q, mode)

    def _on_probe_toggled(self, checked: bool) -> None:
        self.canvas.probe_mode = checked
        self.canvas.update()
        if checked:
            self.toast_requested.emit("Probe Mode ON — click empty 3D space between words to blend & preview")

    def _on_billboards_toggled(self, checked: bool) -> None:
        self.canvas.show_billboards = checked
        self.canvas.update()

    def _on_autorot_toggled(self, checked: bool) -> None:
        self.canvas.set_auto_rotate(checked)

    def _on_card_size_changed(self, val: int) -> None:
        self.canvas.billboard_scale = val / 100.0
        self.canvas.update()

    def _on_viewport_settled(self) -> None:
        if not self.isVisible() or self._busy or self._atlas is None:
            return
        if self.chk_auto_resolve.isChecked() and self.canvas.view_mode != "layers":
            self._request_resolve_visible(limit=4, is_background=True)

    def _request_resolve_visible(self, limit: int = 4, is_background: bool = False) -> None:
        if self._busy or self._atlas is None or getattr(self.engine, "pipe", None) is None:
            return
        items = self.canvas.get_visible_unresolved_nodes(limit=limit, tier="glimpse")
        if not items:
            return
        for it in items:
            self.canvas.resolving_keys.add(str(it["key"]).lower())
        self.canvas._sync_anim_timer()
        self.canvas.update()
        self.resolve_snippets_requested.emit(items, "glimpse", is_background)

    def _on_probe_dropped(self, probe: dict[str, Any]) -> None:
        recipe = probe.get("recipe") or []
        pkey = str(probe["key"]).lower()
        recipe_txt = " + ".join(f"{w} ({int(wt * 100)}%)" for w, wt in recipe)
        prompt_blend = ", ".join(w for w, _ in recipe[:3])
        info = {
            "kind": "probe",
            "key": ("probe", pkey),
            "probe_key": pkey,
            "pos3": probe["pos"],
            "recipe": recipe,
            "prompt": prompt_blend,
            "is_demo": False,
        }
        self._on_selection_changed(info)
        self.lbl_sel_title.setText("◎ 3D Space Probe")
        self.lbl_sel_sub.setText(f"Blended embeddings: {recipe_txt}")
        if not self._busy and getattr(self.engine, "pipe", None) is not None:
            self.canvas.resolving_keys.add(pkey)
            self.canvas._sync_anim_timer()
            self.resolve_snippets_requested.emit(
                [{"key": pkey, "prompt": prompt_blend, "blend": recipe}],
                "glimpse",
                False,
            )

    def _item_snippet_key(self, info: dict[str, Any]) -> str:
        kind = info.get("kind")
        if kind == "word":
            return str(info.get("word", "")).lower()
        if kind == "probe":
            return str(info.get("probe_key", "")).lower()
        if kind == "head":
            return f"head_{info.get('layer_idx', 0)}_{info.get('head_idx', 0)}"
        return ""

    def _item_prompt(self, info: dict[str, Any]) -> str:
        kind = info.get("kind")
        if kind == "word":
            return str(info.get("word", ""))
        if kind == "probe":
            recipe = info.get("recipe") or []
            return ", ".join(w for w, _ in recipe[:3])
        if kind == "head":
            return str(info.get("short_words", "") or "")
        return ""

    def _show_preview_image(self, pil_img: Image.Image | None, badge: str) -> None:
        self.lbl_tier_badge.setText(badge)
        if pil_img is None:
            self.lbl_preview.setPixmap(QPixmap())
            self.lbl_preview.setText("Click any word or glowing node in 3D\nto resolve its image snippet here.")
            return
        pix = pil_to_qpixmap(pil_img).scaled(
            246, 246, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
        )
        self.lbl_preview.setText("")
        self.lbl_preview.setPixmap(pix)

    def _on_hover_changed(self, info: dict[str, Any] | None) -> None:
        # While hovering a card that already has a cached snippet, show instant zero-cost preview if nothing selected
        if self._selected_info is not None or info is None:
            return
        k = self._item_snippet_key(info)
        snip = self.canvas.snippets.get(k)
        if snip is not None:
            self._show_preview_image(snip[2], f"{'Crisp' if snip[0] == 'crisp' else 'Glimpse'} (hover)")
            self.lbl_sel_title.setText(f"“{info.get('word', '')}”" if info.get("kind") == "word" else "Hovered node")

    def _on_selection_changed(self, info: dict[str, Any] | None) -> None:
        self._selected_info = info
        self.btn_fade_head.setVisible(False)
        self.btn_restore_head.setVisible(False)

        if info is None:
            self.lbl_sel_title.setText("No node selected")
            self.lbl_sel_sub.setText("Search a word to ignite the 3D heatmap, or click any node to inspect & preview.")
            self.bar_heat.setValue(0)
            self.bar_weight.setValue(0)
            self.lbl_heat_m.setText("Search Heat: —")
            self.lbl_weight_m.setText("Weight Energy: —")
            for b in (self.btn_resolve_one, self.btn_refine_crisp, self.btn_send_img, self.btn_send_vid, self.btn_erase):
                b.setEnabled(False)
            self._show_preview_image(None, "No Preview")
            return

        if info.get("is_demo"):
            self.lbl_sel_title.setText(f"Preview: “{info.get('word', 'node')}”")
            self.lbl_sel_sub.setText("Load a model and click Scan Model to map real weights & resolve image snippets.")
            for b in (self.btn_resolve_one, self.btn_refine_crisp, self.btn_send_img, self.btn_send_vid, self.btn_erase):
                b.setEnabled(False)
            self._show_preview_image(None, "Demo")
            return

        has_model = getattr(self.engine, "pipe", None) is not None
        skey = self._item_snippet_key(info)
        snip = self.canvas.snippets.get(skey)
        if snip is not None:
            self._show_preview_image(snip[2], "Crisp · cached" if snip[0] == "crisp" else "Glimpse · cached")
        else:
            self._show_preview_image(None, "Resolving…" if skey in self.canvas.resolving_keys else "Heatmap Only")

        kind = info["kind"]
        if kind == "word":
            word = str(info["word"])
            cat = CAT_LABELS.get(info.get("category", "other"), "Concept")
            heat = float(info.get("heat", 0.0))
            we = float(info.get("weight_energy", 0.0))
            erased = bool(info.get("erased", False))
            self.lbl_sel_title.setText(f"“{word}”  ·  {cat}")
            self.lbl_sel_sub.setText(
                "Carved out of model weights." if erased else "Click Refine Crisp to sharpen this 3D snippet, or send straight to Image/Video Gen."
            )
            self.bar_heat.setValue(int(round(heat * 100)))
            self.bar_weight.setValue(int(round(we * 100)))
            self.lbl_heat_m.setText(f"Search Heat: {int(round(heat * 100))}%")
            self.lbl_weight_m.setText(f"Weight Energy: {int(round(we * 100))}%")
            self.btn_resolve_one.setEnabled(has_model and not self._busy)
            self.btn_refine_crisp.setEnabled(has_model and not self._busy)
            self.btn_send_img.setEnabled(True)
            self.btn_send_vid.setEnabled(True)
            self.btn_erase.setEnabled(not erased)
            # Auto-resolve clicked node immediately if not cached yet!
            if snip is None and has_model and not self._busy and skey not in self.canvas.resolving_keys:
                self.canvas.resolving_keys.add(skey)
                self.canvas._sync_anim_timer()
                self.canvas.update()
                self.resolve_snippets_requested.emit([{"key": skey, "prompt": word, "blend": None}], "glimpse", False)

        elif kind == "probe":
            recipe = info.get("recipe") or []
            recipe_txt = " + ".join(f"{w} {int(wt * 100)}%" for w, wt in recipe)
            self.lbl_sel_title.setText("◎ 3D Space Probe")
            self.lbl_sel_sub.setText(f"Interpolated point: {recipe_txt}")
            self.bar_heat.setValue(100)
            self.bar_weight.setValue(80)
            self.lbl_heat_m.setText("Probe Blend: Active")
            self.lbl_weight_m.setText(f"Donors: {len(recipe)} words")
            self.btn_resolve_one.setEnabled(has_model and not self._busy)
            self.btn_refine_crisp.setEnabled(has_model and not self._busy)
            self.btn_send_img.setEnabled(True)
            self.btn_send_vid.setEnabled(True)
            self.btn_erase.setEnabled(False)

        elif kind == "head":
            entry: HeadDictionaryEntry | None = info.get("entry")
            li, hi = int(info["layer_idx"]), int(info["head_idx"])
            total_l = int(info.get("total_layers", 1))
            scale_val = float(info.get("scale", 1.0))
            heat = float(info.get("heat", 0.0))
            friendly = _friendly_layer_label(li, total_l)
            if entry is not None and entry.axes:
                pos = ", ".join(w for w, _ in entry.axes[0].pos_words[:4])
                neg = ", ".join(w for w, _ in entry.axes[0].neg_words[:3])
                self.lbl_sel_title.setText(f"Head #{hi + 1}: {pos}")
                self.lbl_sel_sub.setText(f"{friendly}\nOpposite of: {neg}  ·  Strength: {int(scale_val * 100)}%")
                self.btn_erase.setEnabled(True)
            else:
                self.lbl_sel_title.setText(f"Layer {li + 1} · Head #{hi + 1}")
                self.lbl_sel_sub.setText(f"{friendly}  ·  Strength: {int(scale_val * 100)}%")
                self.btn_erase.setEnabled(False)
            self.bar_heat.setValue(int(round(heat * 100)))
            self.bar_weight.setValue(int(round(scale_val * 100)))
            self.lbl_heat_m.setText(f"X-Ray Heat: {int(round(heat * 100))}%")
            self.lbl_weight_m.setText(f"Head Strength: {int(round(scale_val * 100))}%")
            self.btn_resolve_one.setEnabled(has_model and not self._busy and bool(self._item_prompt(info)))
            self.btn_refine_crisp.setEnabled(has_model and not self._busy and bool(self._item_prompt(info)))
            self.btn_send_img.setEnabled(bool(self._item_prompt(info)))
            self.btn_send_vid.setEnabled(bool(self._item_prompt(info)))
            self.btn_fade_head.setVisible(scale_val > 0.25)
            self.btn_restore_head.setVisible(scale_val < 0.99)

    def _resolve_selected(self, tier: str) -> None:
        info = self._selected_info
        if not info or info.get("is_demo") or self._busy:
            return
        skey = self._item_snippet_key(info)
        prompt = self._item_prompt(info)
        if not skey or not prompt:
            return
        blend = info.get("recipe") if info.get("kind") == "probe" else None
        self.canvas.resolving_keys.add(skey)
        self.canvas._sync_anim_timer()
        self.lbl_tier_badge.setText("Refining…" if tier == "crisp" else "Resolving…")
        self.canvas.update()
        self.resolve_snippets_requested.emit([{"key": skey, "prompt": prompt, "blend": blend}], tier, False)

    def _on_send_image(self) -> None:
        if self._selected_info:
            p = self._item_prompt(self._selected_info)
            if p:
                self.send_to_image_requested.emit(p)

    def _on_send_video(self) -> None:
        if self._selected_info:
            p = self._item_prompt(self._selected_info)
            if p:
                self.send_to_video_requested.emit(p)

    def _on_erase_clicked(self) -> None:
        info = self._selected_info
        if not info or info.get("is_demo"):
            return
        if info["kind"] == "word":
            self.erase_word_requested.emit(str(info["word"]))
        elif info["kind"] == "head":
            entry: HeadDictionaryEntry | None = info.get("entry")
            if entry is not None and entry.axes:
                ax = entry.axes[0]
                lbl = ", ".join(w for w, _ in ax.pos_words[:3])
                self.carve_axis_requested.emit(entry.layer_idx, entry.head_idx, lbl, ax.vector.tolist())

    def _on_fade_head(self) -> None:
        info = self._selected_info
        if not info or info.get("kind") != "head":
            return
        li, hi = int(info["layer_idx"]), int(info["head_idx"])
        self.shrink_head_requested.emit(li, hi, 0.20)
        info["scale"] = 0.20
        self._on_selection_changed(info)

    def _on_restore_head(self) -> None:
        info = self._selected_info
        if not info or info.get("kind") != "head":
            return
        li, hi = int(info["layer_idx"]), int(info["head_idx"])
        self.restore_head_requested.emit(li, hi)
        info["scale"] = 1.0
        self._on_selection_changed(info)

    def _populate_matches(self, matches: list[tuple[int, str, float]], title: str) -> None:
        self.lbl_nbr_title.setText(title)
        self.list_matches.clear()
        for _idx, word, score in matches[:28]:
            has_card = "🖼 " if word.lower() in self.canvas.snippets else "● "
            item = QListWidgetItem(f"{has_card}{word}   ({int(round(score * 100))}%)")
            item.setData(Qt.ItemDataRole.UserRole, word)
            self.list_matches.addItem(item)

    def _on_match_clicked(self, item: QListWidgetItem) -> None:
        word = item.data(Qt.ItemDataRole.UserRole)
        if not word:
            return
        self.canvas.focus_word(str(word))

    def _on_clear_model_snippets(self) -> None:
        mid = str(getattr(self.engine, "model_id", "") or "")
        n = clear_snippet_cache(mid if mid else None)
        self.canvas.clear_snippets()
        self._show_preview_image(None, "Cleared")
        self.toast_requested.emit(f"Cleared {n} cached 3D image snippets")

    # ------------------------------------------------------------------
    # 2D Brain X-Ray Handlers
    # ------------------------------------------------------------------

    def _on_scan_xray_clicked(self) -> None:
        on_scan_xray_clicked(self)

    def _on_brush_scale_changed(self, val: int) -> None:
        on_brush_scale_changed(self, val)

    def _on_heatmap_cell_sculpted(self, layer_idx: int, head_idx: int, scale: float) -> None:
        on_heatmap_cell_sculpted(self, layer_idx, head_idx, scale)

    def _on_dampen_settings_changed(self) -> None:
        on_dampen_settings_changed(self)

    def _on_auto_shrink_clicked(self) -> None:
        on_auto_shrink_clicked(self)

    def _on_reset_regions_clicked(self) -> None:
        on_reset_regions_clicked(self)

    def _update_shrunk_summary(self) -> None:
        update_shrunk_summary(self)

    def _refresh_top_regions_list(self) -> None:
        refresh_top_regions_list(self)

    def _on_top_region_clicked(self, item: QListWidgetItem) -> None:
        on_top_region_clicked(self, item)

    # ------------------------------------------------------------------
    # Reverse Model Dictionary Handlers
    # ------------------------------------------------------------------

    def _on_decode_dict_clicked(self) -> None:
        on_decode_dict_clicked(self)

    def _refresh_dict_list(self) -> None:
        refresh_dict_list(self)

    def _on_dict_head_selected(self, row: int) -> None:
        on_dict_head_selected(self, row)

    def _on_dict_carve_axis(self, axis_idx: int) -> None:
        on_dict_carve_axis(self, axis_idx)

    def _on_dict_carve_words(self, axis_idx: int) -> None:
        on_dict_carve_words(self, axis_idx)

    def _on_dict_shrink_head_clicked(self) -> None:
        on_dict_shrink_head_clicked(self)
