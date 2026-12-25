"""Worker dispatchers, worker result handlers, and cross-tab handoffs for MagicMirrorWindow."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtWidgets import QMessageBox

from error_recovery import RecoveryInfo, map_exception_to_recovery
from logging_utils import record_diagnostic
from reverse_lens import ModelDictionaryResult
from xray import ConceptXRayResult, SuppressionRule


# ------------------------------------------------------------------
# Signal Wiring
# ------------------------------------------------------------------


def wire_worker_signals(win: Any) -> None:
    """Connect MagicMirrorWindow dispatch signals to MirrorWorker slots and vice versa."""
    win.sig_load.connect(win._worker.load_model)
    win.sig_generate.connect(win._worker.generate)
    win.sig_compare.connect(win._worker.compare_ab)
    win.sig_scan_3d.connect(win._worker.scan_3d)
    win.sig_search_heatmap.connect(win._worker.search_heatmap)
    win.sig_scan_xray_2d.connect(win._worker.scan_xray_2d)
    win.sig_decode_dictionary.connect(win._worker.decode_dictionary)
    win.sig_resolve_snippets.connect(win._worker.resolve_snippets)
    win.sig_rebuild_lora.connect(win._worker.rebuild_lora)
    win.sig_save_lora.connect(win._worker.save_lora)
    win.sig_load_lora.connect(win._worker.load_lora)
    win.sig_export_video.connect(win._worker.export_video)
    win.sig_generate_comic.connect(win._worker.generate_comic)
    win.sig_probe_activations.connect(win._worker.probe_activations)

    win._worker.status_msg.connect(win._set_status_text)
    win._worker.model_loaded.connect(win._on_model_loaded)
    win._worker.stream_ev.connect(win._on_stream_ev)
    win._worker.ab_ev.connect(win._on_ab_ev)
    win._worker.ab_done.connect(lambda: win._set_status_text("Compare complete — Original vs Sculpted"))
    win._worker.scan_3d_done.connect(win._on_scan_3d_done)
    win._worker.heatmap_done.connect(win._on_heatmap_done)
    win._worker.xray_2d_done.connect(win._on_xray_2d_done)
    win._worker.dict_done.connect(win._on_dict_done)
    win._worker.snippet_ready.connect(win._on_snippet_ready)
    win._worker.lora_rebuilt.connect(win._on_lora_rebuilt)
    win._worker.lora_saved.connect(lambda p: QMessageBox.information(win, "Magic Mirror", f"Saved Negative LoRA:\n{p}"))
    win._worker.lora_loaded.connect(win._on_lora_loaded)
    win._worker.video_exported.connect(lambda p: win._show_toast(f"Saved video: {Path(p).name}"))
    win._worker.comic_ev.connect(win._on_comic_ev)
    win._worker.probe_done.connect(win._on_probe_done)
    win._worker.error.connect(win._on_error)
    win._worker.busy_done.connect(win._on_busy_done)


def wire_tab_signals(win: Any) -> None:
    """Connect workspace tab action signals to window dispatchers and handoffs."""
    # Image Generation tab
    win.image_tab.load_model_requested.connect(lambda *args: start_load_model(win, *args))
    win.image_tab.generate_requested.connect(lambda kw: start_generate(win, "image_gen", kw))
    win.image_tab.compare_requested.connect(lambda kw: start_compare(win, kw))
    win.image_tab.cancel_requested.connect(win._cancel_active)
    win.image_tab.send_frame_to_video_requested.connect(lambda im, lbl: handoff_image_to_video(win, im, lbl))
    win.image_tab.probe_model_requested.connect(lambda: start_probe_activations(win))
    win.image_tab.toast_requested.connect(win._show_toast)

    # Video Generation tab
    win.video_tab.load_model_requested.connect(lambda *args: start_load_model(win, *args))
    win.video_tab.generate_requested.connect(lambda kw: start_generate(win, "video_gen", kw))
    win.video_tab.cancel_requested.connect(win._cancel_active)
    win.video_tab.export_video_requested.connect(lambda r, ti, p, f: start_export_video(win, r, ti, p, f))
    win.video_tab.grab_from_image_requested.connect(lambda: grab_image_for_video(win))
    win.video_tab.probe_model_requested.connect(lambda: start_probe_activations(win))
    win.video_tab.toast_requested.connect(win._show_toast)

    # Comic & Character Sheet tab
    win.comic_tab.load_model_requested.connect(
        lambda mid, off, te, vae: start_load_model(win, mid, off, te, vae, False)
    )
    win.comic_tab.generate_comic_requested.connect(lambda kw: start_generate_comic(win, kw))
    win.comic_tab.cancel_requested.connect(win._cancel_active)
    win.comic_tab.send_frame_to_video_requested.connect(lambda im, lbl: handoff_image_to_video(win, im, lbl))
    win.comic_tab.compare_panel_requested.connect(lambda prompt: handoff_comic_compare_in_image(win, prompt))
    win.comic_tab.toast_requested.connect(win._show_toast)

    # Model Viewer 3D tab (3D Atlas, 2D Brain X-Ray, Model Dictionary)
    win.viewer_tab.scan_requested.connect(lambda: start_scan_3d(win))
    win.viewer_tab.search_heatmap_requested.connect(lambda q, m: start_search_heatmap(win, q, m))
    win.viewer_tab.scan_xray_2d_requested.connect(lambda w, b: start_scan_xray_2d(win, w, b))
    win.viewer_tab.decode_dictionary_requested.connect(lambda m: start_decode_dictionary(win, m))
    win.viewer_tab.resolve_snippets_requested.connect(lambda it, t, bg: start_resolve_snippets(win, it, t, bg))
    win.viewer_tab.send_to_image_requested.connect(lambda p: handoff_prompt_to_image(win, p))
    win.viewer_tab.send_to_video_requested.connect(lambda p: handoff_prompt_to_video(win, p))
    win.viewer_tab.erase_word_requested.connect(lambda w: on_erase_word(win, w))
    win.viewer_tab.carve_axis_requested.connect(lambda li, hi, lbl, vec: on_carve_axis(win, li, hi, lbl, vec))
    win.viewer_tab.shrink_head_requested.connect(lambda li, hi, sc: on_shrink_head(win, li, hi, sc))
    win.viewer_tab.restore_head_requested.connect(lambda li, hi: on_restore_head(win, li, hi))
    win.viewer_tab.sculpt_changed.connect(win._sync_sculpt_across_tabs)
    win.viewer_tab.toast_requested.connect(win._show_toast)

    # Negative Sculpt tab
    win.sculpt_tab.rebuild_requested.connect(win._start_rebuild_lora)
    win.sculpt_tab.save_lora_requested.connect(lambda p: start_save_lora(win, p))
    win.sculpt_tab.load_lora_requested.connect(lambda p: start_load_lora(win, p))
    win.sculpt_tab.compare_in_image_requested.connect(lambda: handoff_compare_in_image(win))
    win.sculpt_tab.sculpt_changed.connect(win._sync_sculpt_across_tabs)


# ------------------------------------------------------------------
# Worker Dispatchers
# ------------------------------------------------------------------


def cancel_active(win: Any) -> None:
    win._worker.snippet_cancel.set()
    win.engine.cancel()


def start_load_model(
    win: Any,
    mid: str,
    offload: str,
    te: Any,
    vae: Any,
    allow_online: bool = False,
) -> None:
    if win._busy:
        return
    win._last_operation = "load_model"
    win._last_retry_cb = lambda m=mid, o=offload, t=te, v=vae: start_load_model(win, m, o, t, v)
    win._dismiss_recovery_banner()
    if not win._preflight_or_notify("load_model", model_path=mid):
        return
    win._pending_auto_scan = True
    win._set_busy(True)
    win.sig_load.emit(mid, offload, te, vae, bool(allow_online))


def start_generate(win: Any, tab_id: str, kw: dict[str, Any]) -> None:
    if win._busy:
        win._cancel_active()
        return
    win._last_operation = "generate"
    win._last_retry_cb = (
        win.video_tab._on_generate_clicked if tab_id == "video_gen" else win.image_tab.trigger_generate
    )
    win._dismiss_recovery_banner()
    action = "video_gen" if tab_id == "video_gen" else "image_gen"
    caps = getattr(win.engine, "capabilities", None) or {}
    spatial_stride = int(caps.get("spatial_stride", 16))
    if tab_id == "video_gen" and spatial_stride == 16:
        sel_mid = win.video_tab.selected_model_id().lower()
        if "wan2.2" in sel_mid or "ti2v" in sel_mid:
            spatial_stride = 32
    if not win._preflight_or_notify(
        action,
        width=int(kw.get("width", 512)),
        height=int(kw.get("height", 512)),
        grid=int(kw.get("grid", 1)),
        num_frames=int(kw.get("num_frames", 1)),
        is_video=(tab_id == "video_gen"),
        use_liteca=bool(kw.get("teacache", False)),
        spatial_stride=spatial_stride,
    ):
        return
    win._set_busy(True)
    win.sig_generate.emit(tab_id, kw)


def start_compare(win: Any, kw: dict[str, Any]) -> None:
    if win._busy:
        return
    win._last_operation = "compare_ab"
    win._last_retry_cb = win.image_tab.trigger_compare
    win._dismiss_recovery_banner()
    if not win._preflight_or_notify(
        "image_gen",
        width=int(kw.get("width", 512)),
        height=int(kw.get("height", 512)),
        grid=1,
    ):
        return
    win._set_busy(True)
    win.sig_compare.emit(kw)


def start_scan_3d(win: Any) -> None:
    if win._busy:
        return
    win._last_operation = "scan_3d"
    win._last_retry_cb = lambda: start_scan_3d(win)
    win._dismiss_recovery_banner()
    if getattr(win.engine, "pipe", None) is None:
        mid = win.image_tab.selected_model_id() or win.video_tab.selected_model_id()
        if not mid:
            info = map_exception_to_recovery("Load a model first.", operation="scan_3d")
            win._show_recovery_banner(info, retry_cb=lambda: win.switch_to_tab("image_gen"))
            return
        start_load_model(win, mid, "auto", None, None)
        return
    if not win._preflight_or_notify("scan_3d"):
        return
    win._set_busy(True)
    win.sig_scan_3d.emit()


def start_search_heatmap(win: Any, query: str, heat_mode: str) -> None:
    if win._busy:
        return
    if getattr(win.engine, "pipe", None) is None:
        info = map_exception_to_recovery("Load a model first.", operation="search_heatmap")
        win._show_recovery_banner(info, retry_cb=lambda: win.switch_to_tab("image_gen"))
        return
    win._last_operation = "search_heatmap"
    win._last_retry_cb = lambda q=query, m=heat_mode: start_search_heatmap(win, q, m)
    win._dismiss_recovery_banner()
    if not win._preflight_or_notify("scan_3d"):
        return
    win._set_busy(True)
    win.sig_search_heatmap.emit(query, heat_mode)


def start_scan_xray_2d(win: Any, word: str, baseline: str) -> None:
    if win._busy or getattr(win.engine, "pipe", None) is None:
        return
    if not win._preflight_or_notify("scan_3d"):
        return
    win._set_busy(True)
    win.sig_scan_xray_2d.emit(word, baseline)


def start_decode_dictionary(win: Any, mode: str) -> None:
    if win._busy or getattr(win.engine, "pipe", None) is None:
        return
    if not win._preflight_or_notify("scan_3d"):
        return
    win._set_busy(True)
    win.sig_decode_dictionary.emit(mode)


def start_resolve_snippets(
    win: Any,
    items: list[dict[str, Any]],
    tier: str,
    is_background: bool = False,
) -> None:
    if win._busy or getattr(win.engine, "pipe", None) is None or not items:
        win.viewer_tab.clear_pending_resolving()
        return
    if not is_background:
        win._last_operation = "resolve_snippets"
        win._last_retry_cb = lambda it=list(items), t=tier: start_resolve_snippets(win, it, t, False)
        win._dismiss_recovery_banner()
    if not win._preflight_or_notify("resolve_snippets", is_background=is_background, snippet_count=len(items)):
        win.viewer_tab.clear_pending_resolving()
        return
    win._set_busy(True)
    win.sig_resolve_snippets.emit(items, tier)


def start_rebuild_lora(win: Any) -> None:
    if win._busy:
        return
    if getattr(win.engine, "pipe", None) is None:
        info = map_exception_to_recovery("Load a model first.", operation="rebuild_lora")
        win._show_recovery_banner(info, retry_cb=lambda: win.switch_to_tab("image_gen"))
        return
    win._last_operation = "rebuild_lora"
    win._last_retry_cb = win._start_rebuild_lora
    win._dismiss_recovery_banner()
    if not win._preflight_or_notify("rebuild_lora"):
        return
    win._set_busy(True)
    win.sig_rebuild_lora.emit()


def start_save_lora(win: Any, path: str) -> None:
    if win._busy:
        return
    win._last_operation = "save_lora"
    win._last_retry_cb = lambda p=path: start_save_lora(win, p)
    win._dismiss_recovery_banner()
    win._set_busy(True)
    win.sig_save_lora.emit(path, str(win.engine.model_id or ""))


def start_load_lora(win: Any, path: str) -> None:
    if win._busy:
        return
    if getattr(win.engine, "pipe", None) is None:
        info = map_exception_to_recovery("Load a model first.", operation="load_lora")
        win._show_recovery_banner(info, retry_cb=lambda: win.switch_to_tab("image_gen"))
        return
    win._last_operation = "load_lora"
    win._last_retry_cb = lambda p=path: start_load_lora(win, p)
    win._dismiss_recovery_banner()
    win._set_busy(True)
    win.sig_load_lora.emit(path)


def start_export_video(win: Any, run_id: str, tile_idx: int, path: str, fps: int) -> None:
    if win._busy:
        return
    win._last_operation = "export_video"
    win._last_retry_cb = lambda r=run_id, ti=tile_idx, p=path, f=fps: start_export_video(win, r, ti, p, f)
    win._dismiss_recovery_banner()
    win._set_busy(True)
    win.sig_export_video.emit(run_id, tile_idx, path, fps)


def start_generate_comic(win: Any, kw: dict[str, Any]) -> None:
    if win._busy:
        win._cancel_active()
        return
    win._last_operation = "generate_comic"
    win._last_retry_cb = win.comic_tab._on_generate_clicked
    win._dismiss_recovery_banner()
    if not win._preflight_or_notify(
        "image_gen",
        width=int(kw.get("width", 512)),
        height=int(kw.get("height", 512)),
        grid=2,
    ):
        return
    win._set_busy(True)
    win.sig_generate_comic.emit(kw)


def start_probe_activations(win: Any) -> None:
    if win._busy:
        return
    if getattr(win.engine, "pipe", None) is None:
        info = map_exception_to_recovery("Load an image or video model first.", operation="probe_activations")
        win._show_recovery_banner(info, retry_cb=lambda: win.switch_to_tab("image_gen"))
        return
    win._last_operation = "probe_activations"
    win._last_retry_cb = lambda: start_probe_activations(win)
    win._dismiss_recovery_banner()
    win._set_busy(True)
    win.sig_probe_activations.emit()


# ------------------------------------------------------------------
# Worker Result Handlers
# ------------------------------------------------------------------


def on_comic_ev(win: Any, ev: dict[str, Any]) -> None:
    win.comic_tab.handle_comic_event(ev)


def on_probe_done(win: Any, report: Any) -> None:
    win.image_tab.set_probe_report(report)
    win.video_tab.set_probe_report(report)
    win._set_status_text(f"Probed {Path(str(report.model_id)).name} · Best: {report.best_style}")
    win._show_toast(f"Activation probe complete — best style: {report.best_style}")


def on_model_loaded(win: Any, status: dict[str, Any]) -> None:
    win._refresh_hw_pill()
    for spec in win._tab_specs:
        spec.widget.on_model_loaded(status)
    win.sculpt_tab.refresh_view()


def on_busy_done(win: Any) -> None:
    win._set_busy(False)
    win._refresh_hw_pill()
    if win._pending_auto_scan and getattr(win.engine, "pipe", None) is not None:
        win._pending_auto_scan = False
        if win._preflight_or_notify("scan_3d", is_background=True):
            win._set_busy(True)
            win.sig_scan_3d.emit()


def on_stream_ev(win: Any, target_tab: str, ev: dict[str, Any]) -> None:
    if ev.get("type") == "error":
        msg = str(ev.get("message", "Unknown error"))
        record_diagnostic(f"stream:{target_tab}", "StreamError", msg, level="error")
        win._on_error(map_exception_to_recovery(msg, operation="generate"))
        return
    if target_tab == "video_gen" or ev.get("is_video"):
        win.video_tab.handle_stream_event(ev)
    else:
        win.image_tab.handle_stream_event(ev)


def on_ab_ev(win: Any, side: str, ev: dict[str, Any]) -> None:
    win.image_tab.handle_ab_event(side, ev)


def erased_word_set(win: Any) -> set[str]:
    erased: set[str] = set()
    for r in win.engine.sculptor.rules:
        if not r.enabled:
            continue
        src = r.erase or r.label or ""
        for tok in src.split(","):
            if tok.strip():
                erased.add(tok.strip().lower())
    return erased


def on_scan_3d_done(win: Any, atlas: Any, dict_res: Any, galaxy: Any, cached: Any) -> None:
    win.viewer_tab.set_scan_results(
        atlas, dict_res, galaxy, cached or {}, win.engine.sculptor.head_scales, erased_word_set(win)
    )
    if win._guard_dialog is not None:
        win._guard_dialog.refresh_diagnostics()
    win._show_toast(f"3D Model Viewer ready — {len(atlas.words)} concepts mapped")


def on_heatmap_done(win: Any, heat_res: dict[str, Any], xray_res: Any) -> None:
    win.viewer_tab.set_heatmap_results(
        heat_res, xray_res, win.engine.sculptor.head_scales, erased_word_set(win)
    )


def on_xray_2d_done(win: Any, xray_res: ConceptXRayResult) -> None:
    win.viewer_tab.set_xray_2d_result(xray_res)
    win._set_status_text(f"2D X-Ray complete for “{xray_res.search_word}”")
    win._show_toast(f"2D Brain X-Ray scanned {len(xray_res.layer_names)} layers")


def on_dict_done(win: Any, dict_res: ModelDictionaryResult) -> None:
    win.viewer_tab.set_dictionary_result(dict_res)
    win._set_status_text(f"Decoded {len(dict_res.entries)} heads ({dict_res.mode})")
    win._show_toast(f"Decoded {len(dict_res.entries)} attention heads")


def on_snippet_ready(win: Any, key: str, tier: str, pil_img: Any, elapsed_ms: int) -> None:
    win.viewer_tab.on_snippet_resolved(key, tier, pil_img, elapsed_ms)


def on_lora_rebuilt(win: Any, summary: dict[str, Any]) -> None:
    win.sculpt_tab.refresh_view()
    win._set_status_text(f"Negative LoRA updated · {summary.get('active_rules', 0)} rules")


def on_lora_loaded(win: Any, info: dict[str, Any]) -> None:
    win.sculpt_tab.refresh_view()
    win._show_toast(f"Loaded Negative LoRA ({info.get('loaded_modules', 0)} layers)")


def on_error(win: Any, err: Any) -> None:
    if isinstance(err, RecoveryInfo):
        info = err
    else:
        info = map_exception_to_recovery(err, operation=win._last_operation)
    retry_cb = (
        (lambda: win.switch_to_tab("image_gen"))
        if info.category == "model_missing"
        else win._last_retry_cb
    )
    win._show_recovery_banner(info, retry_cb=retry_cb)


# ------------------------------------------------------------------
# Cross-Tab Handoffs & Sculpt Sync
# ------------------------------------------------------------------


def handoff_prompt_to_image(win: Any, prompt: str) -> None:
    win.image_tab.set_prompt(prompt)
    win.switch_to_tab("image_gen")
    win._show_toast(f"Sent “{prompt[:28]}” → Image Generation")


def handoff_prompt_to_video(win: Any, prompt: str) -> None:
    win.video_tab.set_prompt(prompt)
    win.switch_to_tab("video_gen")
    win._show_toast(f"Sent “{prompt[:28]}” → Video Generation")


def handoff_image_to_video(win: Any, pil_img: Any, label: str) -> None:
    win.video_tab.set_start_frame(pil_img, label)
    win.switch_to_tab("video_gen")
    win._show_toast("Loaded start frame in Video Generation (I2V)")


def grab_image_for_video(win: Any) -> None:
    im = win.image_tab.get_current_pil()
    if im is None:
        win._show_toast("Generate an image in the Image tab first")
        return
    win.video_tab.set_start_frame(im, "Latest Image Tab frame")
    win._show_toast("Grabbed image from Image tab as I2V start frame")


def handoff_compare_in_image(win: Any) -> None:
    win.switch_to_tab("image_gen")
    win.image_tab.trigger_compare()


def handoff_comic_compare_in_image(win: Any, panel_prompt: str) -> None:
    if panel_prompt.strip():
        win.image_tab.set_prompt(panel_prompt.strip())
    win.switch_to_tab("image_gen")
    win.image_tab.trigger_compare()


def sync_sculpt_across_tabs(win: Any) -> None:
    win.sculpt_tab.refresh_view()
    win.viewer_tab.sync_sculpt_state(win.engine.sculptor.head_scales, erased_word_set(win))


def on_erase_word(win: Any, word: str) -> None:
    win.engine.sculptor.rules.append(
        SuppressionRule(erase=word, strength=1.0, rank=8, enabled=True, label=word)
    )
    win._sync_sculpt_across_tabs()
    win._show_toast(f"Erased “{word}”  (Ctrl+Z to undo)")
    win._start_rebuild_lora()


def on_carve_axis(win: Any, layer_idx: int, _head_idx: int, label: str, vec: list[float]) -> None:
    win.engine.sculptor.rules.append(
        SuppressionRule(erase="", axis_vector=vec, target_layers=[layer_idx], strength=1.0, rank=8, enabled=True, label=label)
    )
    win._sync_sculpt_across_tabs()
    win._show_toast(f"Carved axis: {label[:26]}  (Ctrl+Z to undo)")
    win._start_rebuild_lora()


def on_shrink_head(win: Any, li: int, hi: int, scale: float) -> None:
    win.engine.sculptor.set_head_scale(li, hi, scale)
    win._sync_sculpt_across_tabs()


def on_restore_head(win: Any, li: int, hi: int) -> None:
    win.engine.sculptor.set_head_scale(li, hi, 1.0)
    win._sync_sculpt_across_tabs()


def on_undo_sculpt(win: Any) -> None:
    if win._busy:
        return
    if win.engine.sculptor.rules:
        removed = win.engine.sculptor.rules.pop()
        win._sync_sculpt_across_tabs()
        win._show_toast(f"Restored “{(removed.label or removed.erase)[:24]}”")
        win._start_rebuild_lora()
    elif win.engine.sculptor.head_scales:
        win.engine.sculptor.reset_head_scales()
        win._sync_sculpt_across_tabs()
        win._show_toast("Restored all faded heads")


# ------------------------------------------------------------------
# Telemetry, Preflight, Asset Hydration & Status Helpers
# ------------------------------------------------------------------


def on_telemetry_snapshot(win: Any, snap: Any) -> None:
    icon = "🟢" if snap.health == "ok" else ("🟠" if snap.health == "warn" else "🔴")
    win.pill_health.setText(f"{icon} {snap.compact_label()} ▾")
    if snap.health == "critical":
        win.pill_health.setStyleSheet(
            "background-color:#381620; border:1px solid #ef5369; border-radius:12px; padding:4px 12px; font-size:11px; color:#ffd0d7; font-weight:700;"
        )
    elif snap.health == "warn":
        win.pill_health.setStyleSheet(
            "background-color:#2f2414; border:1px solid #e6a84c; border-radius:12px; padding:4px 12px; font-size:11px; color:#ffe2a8; font-weight:600;"
        )
    else:
        win.pill_health.setStyleSheet("")
    if win._guard_dialog is not None:
        win._guard_dialog.update_telemetry(snap)


def preflight_or_notify(win: Any, action: str, is_background: bool = False, **kwargs: Any) -> bool:
    dec = win.guard.check_preflight(
        action,
        model_loaded=(getattr(win.engine, "pipe", None) is not None),
        is_background=is_background,
        **kwargs,
    )
    if dec.allowed:
        return True
    if is_background:
        win._set_status_text(dec.reason[:54])
        return False
    record_diagnostic("preflight", action, dec.reason, level="warn")
    info = map_exception_to_recovery(
        dec.reason,
        operation="preflight",
        context={"suggestion": dec.suggestion},
    )
    win._show_recovery_banner(info, retry_cb=win._last_retry_cb)
    return False


def on_local_assets_ready(win: Any, assets: dict[str, Any]) -> None:
    win._local_assets = assets
    win._assets_ready = True
    win.image_tab.set_local_assets(assets)
    win.video_tab.set_local_assets(assets)
    win.comic_tab.set_local_assets(assets)
    if not win._busy:
        win._refresh_hw_pill()
        st = win.engine.get_status()
        if st.get("vram_used_gb") is None or st.get("vram_total_gb") is None:
            n_models = len(assets.get("models") or [])
            win._set_status_text(f"Local-only · Ready ({n_models} models)")


def active_prompt_redactions(win: Any) -> list[str]:
    prompts: list[str] = []
    for widget_name in ("edit_prompt", "edit_neg", "edit_char"):
        for tab in (win.image_tab, win.video_tab, win.comic_tab):
            w = getattr(tab, widget_name, None)
            if w is not None and hasattr(w, "text"):
                txt = str(w.text() or "").strip()
                if len(txt) >= 3:
                    prompts.append(txt)
    for ed in getattr(win.comic_tab, "_panel_edits", ()):
        txt = str(ed.text() or "").strip()
        if len(txt) >= 3:
            prompts.append(txt)
    return prompts


def refresh_hw_pill(win: Any) -> None:
    st = win.engine.get_status()
    mid = st.get("model_id")
    if mid:
        arch = (st.get("capabilities") or {}).get("arch", st.get("family", ""))
        win.lbl_active_model.setText(f"Loaded: {Path(str(mid)).name}  ({arch})")
    else:
        win.lbl_active_model.setText("No model loaded yet — load a model from Image or Video tab")
    if st.get("vram_used_gb") is not None and st.get("vram_total_gb") is not None:
        short = Path(str(mid)).stem[:18] if mid else "Idle"
        win.pill_status.setText(f"● {short}  ·  {st['vram_used_gb']:.1f}/{st['vram_total_gb']:.0f} GB")
