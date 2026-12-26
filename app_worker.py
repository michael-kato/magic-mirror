"""Background Qt worker (`MirrorWorker`) and startup asset discovery thread (`_AssetDiscoveryThread`)."""

from __future__ import annotations

import random
import threading
import uuid
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, QThread, Signal, Slot

from domain_types import ModelFamily, StreamEventType
from engine import DiffusionEngine, GenerateRequest, VideoRedrawRequest
from error_recovery import RecoveryOperation, map_exception_to_recovery
from hosted_backend import HostedPipelineFacade, is_hosted_model_id
from logging_utils import record_diagnostic
from model_atlas import (
    EmbeddingAtlas,
    SnippetResolver,
    build_or_load_embedding_atlas,
    clear_snippet_cache,
    query_embedding_atlas,
)
from native_runtime.sampler import CancelledError
from prompt_generator import clear_prompt_bank_cache, extract_weight_prompt_bank
from prompt_probe import probe_model_text_activations
from resource_guard import ResourceGuard, apply_safe_vram_ceiling
from reverse_lens import (
    ConceptGalaxyLayout,
    ModelDictionaryResult,
    compute_3d_galaxy_layout,
    decode_model_dictionary,
)
from xray import ConceptXRayResult, scan_concept_xray


class MirrorWorker(QObject):
    status_msg = Signal(str)
    model_loaded = Signal(object)
    model_unloaded = Signal(object, object)                 # (status, ResourceSnapshot | None)
    device_switched = Signal(object, str, bool, object)     # (status, requested, had_model, ResourceSnapshot | None)
    device_switch_failed = Signal(str)
    stream_ev = Signal(str, object)                         # (target_tab_id, ev)
    ab_ev = Signal(str, object)                             # (side, ev)
    ab_done = Signal(object)                                # {"status": "ok"|"error"|"cancelled", "side": str|None, "message": str}
    scan_3d_done = Signal(object, object, object, object)   # (atlas, dict_res, galaxy, cached_snippets)
    heatmap_done = Signal(object, object)                   # (heat_res, xray_res)
    xray_2d_done = Signal(object)                           # ConceptXRayResult
    dict_done = Signal(object)                              # ModelDictionaryResult
    snippet_ready = Signal(str, str, object, int)           # (key, tier, PIL, elapsed_ms)
    snippets_cleared = Signal(int, str)                     # (removed_count, error_message)
    lora_rebuilt = Signal(object)
    lora_saved = Signal(str)
    lora_loaded = Signal(object)
    video_exported = Signal(str)
    redraw_ev = Signal(object)
    comic_ev = Signal(object)
    probe_done = Signal(object)
    prompt_bank_done = Signal(object)
    error = Signal(object)
    busy_done = Signal()

    def __init__(self, engine: DiffusionEngine, guard: ResourceGuard) -> None:
        super().__init__()
        self.engine = engine
        self.guard = guard
        self.resolver = SnippetResolver()
        self.active_atlas: EmbeddingAtlas | None = None
        self.snippet_cancel = threading.Event()

    def _emit_error(self, operation: str, exc: BaseException) -> None:
        record_diagnostic(f"worker:{operation}", type(exc).__name__, str(exc), level="error")
        self.error.emit(map_exception_to_recovery(exc, operation=operation))

    def clear_model_caches(self) -> None:
        """Cancel pending 3D snippet jobs and drop cached 3D atlas state."""
        self.snippet_cancel.set()
        self.active_atlas = None
        clear_prompt_bank_cache()

    @Slot(str, str, object, object, bool)
    def load_model(
        self,
        model_id: str,
        offload: str,
        te_path: str | None,
        vae_path: str | None,
        allow_online: bool = False,
    ) -> None:
        try:
            self.clear_model_caches()
            self.status_msg.emit(f"Loading {Path(model_id).name}…")
            st = self.engine.load_model(
                model_id,
                emit=lambda ev: self.status_msg.emit(ev.get("message", "")),
                offload_mode=offload,
                text_encoder_path=te_path,
                vae_path=vae_path,
                allow_online=allow_online,
            )
            self.model_loaded.emit(st)
        except Exception as exc:
            if getattr(self.engine, "pipe", None) is None and not getattr(self.engine, "model_id", None):
                st = (
                    self.engine.get_status()
                    if hasattr(self.engine, "get_status")
                    else {"device": getattr(self.engine, "device", "cpu"), "model_id": None, "capabilities": {}}
                )
                snap = self.guard.sample_now() if self.guard is not None else None
                self.model_unloaded.emit(st, snap)
            self._emit_error(RecoveryOperation.LOAD_MODEL, exc)
        finally:
            self.busy_done.emit()

    @Slot(float)
    def compress_model_for_cpu(self, sparsity: float = 0.0) -> None:
        try:
            self.snippet_cancel.set()
            self.active_atlas = None
            st = self.engine.compress_loaded_for_cpu(
                sparsity=float(sparsity),
                quantize_int8=True,
                emit=lambda ev: self.status_msg.emit(ev.get("message", "")),
            )
            self.guard.set_execution_device("cpu")
            self.model_loaded.emit(st)
        except Exception as exc:
            self._emit_error(RecoveryOperation.LOAD_MODEL, exc)
        finally:
            self.busy_done.emit()

    @Slot(str, object)
    def generate(self, target_tab: str, kw: dict[str, Any]) -> None:
        try:
            self.snippet_cancel.set()
            req = GenerateRequest(**kw)
            self.engine.generate_stream(req, emit=lambda ev: self.stream_ev.emit(target_tab, ev))
        except Exception as exc:
            self._emit_error(RecoveryOperation.GENERATE, exc)
        finally:
            self.busy_done.emit()

    @Slot(object)
    def compare_ab(self, kw: dict[str, Any]) -> None:
        current_side = "base"
        cancelled = False
        cancelled_side: str | None = None
        error_msg: str | None = None
        error_side: str | None = None
        error_reported = False
        done_emitted = False

        def _emit_ab_done(status: str, side: str | None = None, message: str = "") -> None:
            nonlocal done_emitted
            if not done_emitted:
                done_emitted = True
                self.ab_done.emit({"status": status, "side": side, "message": message})

        def _report_stream_error(side: str, msg: str) -> None:
            nonlocal error_msg, error_side, error_reported
            if error_msg is None:
                error_msg = msg
                error_side = side
            if not error_reported:
                error_reported = True
                record_diagnostic("worker:compare_ab", "StreamError", msg, level="error")
                self.error.emit(map_exception_to_recovery(msg, operation=RecoveryOperation.COMPARE_AB))

        try:
            self.snippet_cancel.set()
            req_mid = str(kw.get("model_id") or "")
            pipe = getattr(self.engine, "pipe", None)
            if is_hosted_model_id(req_mid) or (not req_mid and self._is_hosted_pipe(pipe)):
                raise RuntimeError(
                    "A/B Compare requires a local model with Negative Sculpt support and cannot run on a remote hosted model. "
                    "Download a free local model via '⬇ Get Models' to compare sculpted edits."
                )
            base_id = uuid.uuid4().hex[:8]
            seed = int(kw.get("seed", -1))
            if seed < 0:
                seed = random.randint(0, 999999)

            b_kw = dict(kw, run_id=f"{base_id}_a", seed=seed, grid=1, bypass_sculptor=True)

            def _emit_a(ev: dict[str, Any]) -> None:
                nonlocal cancelled, cancelled_side
                ev_type = ev.get("type")
                if ev_type == StreamEventType.CANCELLED:
                    cancelled = True
                    cancelled_side = "base"
                elif ev_type == StreamEventType.ERROR:
                    msg = str(ev.get("message") or "Unknown error")
                    _report_stream_error("base", msg)
                self.ab_ev.emit("base", ev)

            self.engine.generate_stream(GenerateRequest(**b_kw), emit=_emit_a)
            if error_msg is not None:
                _emit_ab_done("error", side=error_side, message=error_msg)
                return
            if cancelled:
                _emit_ab_done("cancelled", side=cancelled_side)
                return

            current_side = "edited"
            s_kw = dict(kw, run_id=f"{base_id}_b", seed=seed, grid=1, bypass_sculptor=False)

            def _emit_b(ev: dict[str, Any]) -> None:
                nonlocal cancelled, cancelled_side
                ev_type = ev.get("type")
                if ev_type == StreamEventType.CANCELLED:
                    cancelled = True
                    cancelled_side = "edited"
                elif ev_type == StreamEventType.ERROR:
                    msg = str(ev.get("message") or "Unknown error")
                    _report_stream_error("edited", msg)
                self.ab_ev.emit("edited", ev)

            self.engine.generate_stream(GenerateRequest(**s_kw), emit=_emit_b)
            if error_msg is not None:
                _emit_ab_done("error", side=error_side, message=error_msg)
            elif cancelled:
                _emit_ab_done("cancelled", side=cancelled_side)
            else:
                _emit_ab_done("ok")
        except Exception as exc:
            if not error_reported:
                error_reported = True
                self._emit_error(RecoveryOperation.COMPARE_AB, exc)
                self.ab_ev.emit(current_side, {"type": StreamEventType.ERROR, "message": str(exc)})
            _emit_ab_done("error", side=error_side or current_side, message=error_msg or str(exc))
        finally:
            self.busy_done.emit()

    @staticmethod
    def _is_hosted_pipe(pipe: Any) -> bool:
        return isinstance(pipe, HostedPipelineFacade) or getattr(pipe, "is_hosted", False) is True

    def _require_local_pipe(self, feature: str) -> Any:
        from forensics_contract import adapt_pipeline, require_capability

        pipe = getattr(self.engine, "pipe", None)
        if pipe is None:
            raise RuntimeError("Load a model first.")
        if self._is_hosted_pipe(pipe):
            raise RuntimeError(
                f"{feature} inspects local model weights and cannot run on a remote hosted model. "
                "Download a free local model via '⬇ Get Models' to inspect its weights."
            )
        adapter = adapt_pipeline(pipe)
        if not adapter.capabilities().supports_weight_inspection:
            require_capability(adapter, "weight_inspection", feature=feature)
        return pipe

    @Slot()
    def scan_3d(self) -> None:
        try:
            pipe = self._require_local_pipe("3D Model Viewer")
            key = str(self.engine.model_id or "model")

            # 1) Build or load dense 3D Embedding Atlas + weight energies
            self.status_msg.emit("Building 3D embedding & weight heatmap atlas…")
            atlas = build_or_load_embedding_atlas(
                pipe,
                model_key=key,
                device=self.engine.device,
                status_cb=lambda m: self.status_msg.emit(m),
            )
            self.active_atlas = atlas

            # 2) Decode attention-head dictionary for 3D Layers mode (best-effort)
            dict_res: ModelDictionaryResult | None = None
            galaxy: ConceptGalaxyLayout | None = None
            try:
                self.status_msg.emit("Mapping cross-attention layers & heads…")
                precomputed = (
                    (atlas.words, atlas.raw_embeddings)
                    if atlas.raw_embeddings is not None and atlas.model_key == key
                    else None
                )
                dict_res = decode_model_dictionary(
                    pipe,
                    model_key=key,
                    mode="concept_atlas",
                    top_axes=3,
                    top_words=5,
                    device=self.engine.device,
                    precomputed_embeddings=precomputed,
                )
                galaxy = compute_3d_galaxy_layout(pipe, dict_res, model_key=key, device=self.engine.device)
            except Exception:
                dict_res = None
                galaxy = None

            # 3) Load any previously disk-cached 3D image snippets for instant 60 FPS recall!
            cached = self.resolver.load_all_cached_for_model(key, atlas.words)
            self.scan_3d_done.emit(atlas, dict_res, galaxy, cached)
        except Exception as exc:
            self._emit_error(RecoveryOperation.SCAN_3D, exc)
        finally:
            self.busy_done.emit()

    @Slot(str, str)
    def search_heatmap(self, query: str, heat_mode: str) -> None:
        try:
            pipe = self._require_local_pipe("3D Heatmap Search")
            key = str(self.engine.model_id or "model")
            if self.active_atlas is None:
                self.active_atlas = build_or_load_embedding_atlas(pipe, model_key=key, device=self.engine.device)

            self.status_msg.emit(f"Searching 3D heatmap for “{query}”…" if query else "Refreshing weight heatmap…")
            heat_res = query_embedding_atlas(
                pipe,
                self.active_atlas,
                query=query,
                mode=heat_mode,
                device=self.engine.device,
            )
            xray_res: ConceptXRayResult | None = None
            if query.strip():
                try:
                    xray_res = scan_concept_xray(pipe, search_word=query, baseline_word="", device=self.engine.device)
                except Exception:
                    xray_res = None
            self.heatmap_done.emit(heat_res, xray_res)
        except Exception as exc:
            self._emit_error(RecoveryOperation.SEARCH_HEATMAP, exc)
        finally:
            self.busy_done.emit()

    @Slot(object, str)
    def resolve_snippets(self, items: list[dict[str, Any]], tier: str) -> None:
        try:
            if not items:
                return
            self._require_local_pipe("3D Image Snippets")
            self.snippet_cancel.clear()
            self.status_msg.emit(f"Resolving {len(items)} 3D image snippet(s) ({tier})…")
            self.resolver.resolve_items(
                self.engine,
                items=items,
                tier=tier,
                cancel_event=self.snippet_cancel,
                on_snippet=lambda k, t, im, ms: self.snippet_ready.emit(k, t, im, ms),
                guard=self.guard,
            )
        except Exception as exc:
            self._emit_error(RecoveryOperation.RESOLVE_SNIPPETS, exc)
        finally:
            self.busy_done.emit()

    @Slot(str)
    def clear_snippets(self, model_key: str) -> None:
        key = model_key or None
        try:
            self.snippet_cancel.set()
            self.resolver.clear_memory_cache(key)
            removed = clear_snippet_cache(key)
            self.snippets_cleared.emit(removed, "")
        except Exception as exc:
            self.snippets_cleared.emit(0, str(exc))

    @Slot()
    def unload_model(self) -> None:
        try:
            self.clear_model_caches()
            self.status_msg.emit("Unloading model…")
            st = self.engine.unload_model(
                emit=lambda ev: self.status_msg.emit(ev.get("message", "")),
            )
            snap = self.guard.sample_now() if self.guard is not None else None
            self.model_unloaded.emit(st, snap)
        except Exception as exc:
            self._emit_error("unload_model", exc)
        finally:
            self.busy_done.emit()

    @Slot(str, bool)
    def set_device(self, requested: str, had_model: bool) -> None:
        try:
            prev_device = str(getattr(self.engine, "device", "cpu"))
            self.status_msg.emit(f"Switching device to {requested}…")
            st = self.engine.set_device(requested)
            new_device = str(st.get("device") or self.engine.device)
            device_changed = new_device != prev_device
            unloaded_local = (
                bool(had_model)
                and device_changed
                and getattr(self.engine, "pipe", None) is None
                and not st.get("model_id")
            )
            if device_changed and (unloaded_local or getattr(self.engine, "pipe", None) is None):
                self.clear_model_caches()
            if self.guard is not None:
                self.guard.set_execution_device(new_device)
            if new_device == "cuda" and self.guard is not None:
                apply_safe_vram_ceiling(self.guard.policy.process_vram_fraction)
            snap = self.guard.sample_now() if self.guard is not None else None
            self.device_switched.emit(st, requested, unloaded_local, snap)
        except Exception as exc:
            record_diagnostic("worker:set_device", type(exc).__name__, str(exc), level="error")
            self.device_switch_failed.emit(str(exc))
        finally:
            self.busy_done.emit()

    @Slot()
    def attach_sculptor(self) -> None:
        try:
            pipe = getattr(self.engine, "pipe", None)
            if pipe is not None:
                self.engine.sculptor.attach(pipe)
        except Exception as exc:
            self._emit_error("attach_sculptor", exc)
        finally:
            self.busy_done.emit()

    @Slot()
    def rebuild_lora(self) -> None:
        try:
            pipe = self._require_local_pipe("Negative Sculpt")
            summary = self.engine.sculptor.rebuild_negative_lora(pipe, device=self.engine.device)
            self.lora_rebuilt.emit(summary)
        except Exception as exc:
            self._emit_error(RecoveryOperation.REBUILD_LORA, exc)
        finally:
            self.busy_done.emit()

    @Slot(str, str)
    def save_lora(self, path: str, model_id: str) -> None:
        try:
            self._require_local_pipe("Save Negative LoRA")
            saved = self.engine.sculptor.save_lora(path, model_id=model_id, bake_head_dampening=True)
            self.lora_saved.emit(str(saved))
        except Exception as exc:
            self._emit_error(RecoveryOperation.SAVE_LORA, exc)
        finally:
            self.busy_done.emit()

    @Slot(str)
    def load_lora(self, path: str) -> None:
        try:
            pipe = self._require_local_pipe("Load Negative LoRA")
            info = self.engine.sculptor.load_lora(path, pipe)
            self.lora_loaded.emit(info)
        except Exception as exc:
            self._emit_error(RecoveryOperation.LOAD_LORA, exc)
        finally:
            self.busy_done.emit()

    @Slot(str, int, str, int)
    def export_video(self, run_id: str, tile_idx: int, path: str, fps: int) -> None:
        try:
            out = self.engine.export_video(run_id, tile_idx, path, fps=fps)
            self.video_exported.emit(out)
        except Exception as exc:
            self._emit_error(RecoveryOperation.EXPORT_VIDEO, exc)
        finally:
            self.busy_done.emit()

    @Slot(object)
    def redraw_video(self, kw: dict[str, Any]) -> None:
        try:
            self.snippet_cancel.set()
            req = VideoRedrawRequest(**kw)
            self.engine.redraw_video(req, emit=self._emit_redraw_event)
        except (CancelledError, InterruptedError):
            self.status_msg.emit("Video redraw cancelled")
        except Exception as exc:
            self._emit_error(RecoveryOperation.REDRAW_VIDEO, exc)
        finally:
            self.busy_done.emit()

    def _emit_redraw_event(self, ev: dict[str, Any]) -> None:
        if ev.get("type") == "status":
            msg = str(ev.get("message") or "")
            if msg:
                self.status_msg.emit(msg)
        self.redraw_ev.emit(ev)

    @Slot(str, str, bool)
    def export_redrawn_video(self, run_id: str, path: str, keep_audio: bool) -> None:
        try:
            out = self.engine.export_redrawn_video(run_id, path, keep_audio=keep_audio)
            self.video_exported.emit(out)
        except Exception as exc:
            self._emit_error(RecoveryOperation.EXPORT_VIDEO, exc)
        finally:
            self.busy_done.emit()

    @Slot(object)
    def generate_comic(self, kw: dict[str, Any]) -> None:
        try:
            self.snippet_cancel.set()
            mid = str(kw.get("model_id") or "")
            if is_hosted_model_id(mid):
                raise RuntimeError(
                    "Comic & Sheet requires a local Cosmos Image model and cannot run on a remote hosted model. "
                    "Download a free local model via '⬇ Get Models' to generate consistent comic panels."
                )
            if mid and (getattr(self.engine, "pipe", None) is None or str(self.engine.model_id or "") != mid):
                self.status_msg.emit(f"Loading {Path(mid).name}…")
                st = self.engine.load_model(
                    mid,
                    emit=lambda ev: self.status_msg.emit(ev.get("message", "")),
                    offload_mode="auto",
                )
                self.model_loaded.emit(st)
            self.engine.generate_comic(kw, emit=lambda ev: self.comic_ev.emit(ev))
        except (CancelledError, InterruptedError):
            self.status_msg.emit("Comic panel run cancelled")
        except Exception as exc:
            self._emit_error(RecoveryOperation.GENERATE_COMIC, exc)
        finally:
            self.busy_done.emit()

    @Slot(str, str)
    def scan_xray_2d(self, word: str, baseline: str) -> None:
        try:
            pipe = self._require_local_pipe("2D Brain X-Ray")
            self.status_msg.emit(f"Running 2D Brain X-Ray for “{word}”…")
            res = scan_concept_xray(pipe, search_word=word, baseline_word=baseline, device=self.engine.device)
            self.xray_2d_done.emit(res)
        except Exception as exc:
            self._emit_error(RecoveryOperation.SCAN_XRAY_2D, exc)
        finally:
            self.busy_done.emit()

    @Slot(str)
    def decode_dictionary(self, mode: str) -> None:
        try:
            pipe = self._require_local_pipe("Model Dictionary")
            key = str(self.engine.model_id or "model")
            self.status_msg.emit(f"Decoding Model Dictionary ({mode})…")
            res = decode_model_dictionary(
                pipe, model_key=key, mode=mode, top_axes=3, top_words=5, device=self.engine.device
            )
            self.dict_done.emit(res)
        except Exception as exc:
            self._emit_error(RecoveryOperation.DECODE_DICTIONARY, exc)
        finally:
            self.busy_done.emit()

    @Slot()
    @Slot(bool)
    def probe_activations(self, use_cache: bool = False) -> None:
        try:
            pipe = self._require_local_pipe("Prompt Activation Probe")
            st = self.engine.get_status()
            rep = probe_model_text_activations(
                pipe,
                model_id=str(st.get("model_id") or ""),
                family=str(st.get("family") or ModelFamily.CUSTOM),
                use_cache=bool(use_cache),
                status_cb=lambda m: self.status_msg.emit(m),
                device=self.engine.device,
            )
            self.probe_done.emit(rep)
        except Exception as exc:
            self._emit_error(RecoveryOperation.PROBE_ACTIVATIONS, exc)
        finally:
            self.busy_done.emit()

    @Slot()
    @Slot(bool)
    def build_prompt_bank(self, use_cache: bool = True) -> None:
        try:
            pipe = self._require_local_pipe("Weight Prompt Generator")
            st = self.engine.get_status()
            bank = extract_weight_prompt_bank(
                pipe,
                model_id=str(st.get("model_id") or ""),
                family=str(st.get("family") or ModelFamily.CUSTOM),
                use_cache=bool(use_cache),
                status_cb=lambda m: self.status_msg.emit(m),
                device=self.engine.device,
            )
            self.prompt_bank_done.emit(bank)
        except Exception as exc:
            self._emit_error(RecoveryOperation.PROBE_ACTIVATIONS, exc)
        finally:
            self.busy_done.emit()


class _AssetDiscoveryThread(QThread):
    """Lightweight background thread for startup local model/encoder/VAE discovery."""

    assets_ready = Signal(object)

    def __init__(self, discover_fn: Any, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._discover_fn = discover_fn

    def run(self) -> None:
        try:
            assets = self._discover_fn()
            if isinstance(assets, dict):
                self.assets_ready.emit(assets)
                return
        except Exception:
            pass
        self.assets_ready.emit({"models": [], "text_encoders": [], "vaes": [], "native_runtime": True})


__all__ = ["MirrorWorker", "_AssetDiscoveryThread"]
