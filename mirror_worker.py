"""Background GPU worker and startup local asset discovery thread for Magic Mirror."""
from __future__ import annotations

import random
import sys
import threading
import uuid
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, QThread, Signal, Slot

from engine import DiffusionEngine, GenerateRequest
from error_recovery import map_exception_to_recovery
from logging_utils import record_diagnostic
from model_atlas import (
    EmbeddingAtlas,
    SnippetResolver,
    build_or_load_embedding_atlas,
    query_embedding_atlas,
)
from native_runtime.consistent_char import run_consistent_cosmos_panels
from native_runtime.sampler import CancelledError
from prompt_probe import probe_model_text_activations
from resource_guard import ResourceGuard
from reverse_lens import (
    ConceptGalaxyLayout,
    ModelDictionaryResult,
    compute_3d_galaxy_layout,
    decode_model_dictionary,
)
from xray import ConceptXRayResult, scan_concept_xray


def _resolve_hook(name: str, fallback: Any) -> Any:
    """Resolve optional monkeypatched callables on magic_mirror when imported."""
    mm = sys.modules.get("magic_mirror")
    if mm is not None and hasattr(mm, name):
        return getattr(mm, name)
    return fallback


class MirrorWorker(QObject):
    """Single background GPU worker shared across all Magic Mirror tabs."""

    status_msg = Signal(str)
    model_loaded = Signal(object)
    stream_ev = Signal(str, object)                         # (target_tab_id, ev)
    ab_ev = Signal(str, object)                             # (side, ev)
    ab_done = Signal()
    scan_3d_done = Signal(object, object, object, object)   # (atlas, dict_res, galaxy, cached_snippets)
    heatmap_done = Signal(object, object)                   # (heat_res, xray_res)
    xray_2d_done = Signal(object)                           # ConceptXRayResult
    dict_done = Signal(object)                              # ModelDictionaryResult
    snippet_ready = Signal(str, str, object, int)           # (key, tier, PIL, elapsed_ms)
    lora_rebuilt = Signal(object)
    lora_saved = Signal(str)
    lora_loaded = Signal(object)
    video_exported = Signal(str)
    comic_ev = Signal(object)
    probe_done = Signal(object)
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
            self.snippet_cancel.set()
            self.active_atlas = None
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
            self._emit_error("load_model", exc)
        finally:
            self.busy_done.emit()

    @Slot(str, object)
    def generate(self, target_tab: str, kw: dict[str, Any]) -> None:
        try:
            self.snippet_cancel.set()
            req = GenerateRequest(**kw)
            self.engine.generate_stream(req, emit=lambda ev: self.stream_ev.emit(target_tab, ev))
        except Exception as exc:
            self._emit_error("generate", exc)
        finally:
            self.busy_done.emit()

    @Slot(object)
    def compare_ab(self, kw: dict[str, Any]) -> None:
        try:
            self.snippet_cancel.set()
            base_id = uuid.uuid4().hex[:8]
            seed = int(kw.get("seed", -1))
            if seed < 0:
                seed = random.randint(0, 999999)

            b_kw = dict(kw, run_id=f"{base_id}_a", seed=seed, grid=1, bypass_sculptor=True)
            cancelled = False

            def _emit_a(ev: dict[str, Any]) -> None:
                nonlocal cancelled
                if ev.get("type") == "cancelled":
                    cancelled = True
                self.ab_ev.emit("base", ev)

            self.engine.generate_stream(GenerateRequest(**b_kw), emit=_emit_a)
            if cancelled:
                return

            s_kw = dict(kw, run_id=f"{base_id}_b", seed=seed, grid=1, bypass_sculptor=False)

            def _emit_b(ev: dict[str, Any]) -> None:
                nonlocal cancelled
                if ev.get("type") == "cancelled":
                    cancelled = True
                self.ab_ev.emit("edited", ev)

            self.engine.generate_stream(GenerateRequest(**s_kw), emit=_emit_b)
            if not cancelled:
                self.ab_done.emit()
        except Exception as exc:
            self._emit_error("compare_ab", exc)
        finally:
            self.busy_done.emit()

    @Slot()
    def scan_3d(self) -> None:
        try:
            pipe = getattr(self.engine, "pipe", None)
            if pipe is None:
                raise RuntimeError("Load a model first.")
            key = str(self.engine.model_id or "model")

            # 1) Build or load dense 3D Embedding Atlas + weight energies
            self.status_msg.emit("Building 3D embedding & weight heatmap atlas…")
            build_atlas = _resolve_hook("build_or_load_embedding_atlas", build_or_load_embedding_atlas)
            atlas = build_atlas(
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
                dict_res = decode_model_dictionary(
                    pipe, model_key=key, mode="concept_atlas", top_axes=3, top_words=5, device=self.engine.device
                )
                galaxy = compute_3d_galaxy_layout(pipe, dict_res, model_key=key, device=self.engine.device)
            except Exception:
                dict_res = None
                galaxy = None

            # 3) Load any previously disk-cached 3D image snippets for instant 60 FPS recall!
            cached = self.resolver.load_all_cached_for_model(key, atlas.words)
            self.scan_3d_done.emit(atlas, dict_res, galaxy, cached)
        except Exception as exc:
            self._emit_error("scan_3d", exc)
        finally:
            self.busy_done.emit()

    @Slot(str, str)
    def search_heatmap(self, query: str, heat_mode: str) -> None:
        try:
            pipe = getattr(self.engine, "pipe", None)
            if pipe is None:
                raise RuntimeError("Load a model first.")
            key = str(self.engine.model_id or "model")
            build_atlas = _resolve_hook("build_or_load_embedding_atlas", build_or_load_embedding_atlas)
            query_atlas = _resolve_hook("query_embedding_atlas", query_embedding_atlas)
            if self.active_atlas is None:
                self.active_atlas = build_atlas(pipe, model_key=key, device=self.engine.device)

            self.status_msg.emit(f"Searching 3D heatmap for “{query}”…" if query else "Refreshing weight heatmap…")
            heat_res = query_atlas(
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
            self._emit_error("search_heatmap", exc)
        finally:
            self.busy_done.emit()

    @Slot(object, str)
    def resolve_snippets(self, items: list[dict[str, Any]], tier: str) -> None:
        try:
            if getattr(self.engine, "pipe", None) is None or not items:
                return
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
            self._emit_error("resolve_snippets", exc)
        finally:
            self.busy_done.emit()

    @Slot()
    def rebuild_lora(self) -> None:
        try:
            pipe = getattr(self.engine, "pipe", None)
            if pipe is None:
                raise RuntimeError("Load a model first.")
            summary = self.engine.sculptor.rebuild_negative_lora(pipe, device=self.engine.device)
            self.lora_rebuilt.emit(summary)
        except Exception as exc:
            self._emit_error("rebuild_lora", exc)
        finally:
            self.busy_done.emit()

    @Slot(str, str)
    def save_lora(self, path: str, model_id: str) -> None:
        try:
            saved = self.engine.sculptor.save_lora(path, model_id=model_id, bake_head_dampening=True)
            self.lora_saved.emit(str(saved))
        except Exception as exc:
            self._emit_error("save_lora", exc)
        finally:
            self.busy_done.emit()

    @Slot(str)
    def load_lora(self, path: str) -> None:
        try:
            pipe = getattr(self.engine, "pipe", None)
            if pipe is None:
                raise RuntimeError("Load a model first.")
            info = self.engine.sculptor.load_lora(path, pipe)
            self.lora_loaded.emit(info)
        except Exception as exc:
            self._emit_error("load_lora", exc)
        finally:
            self.busy_done.emit()

    @Slot(str, int, str, int)
    def export_video(self, run_id: str, tile_idx: int, path: str, fps: int) -> None:
        try:
            out = self.engine.export_video(run_id, tile_idx, path, fps=fps)
            self.video_exported.emit(out)
        except Exception as exc:
            self._emit_error("export_video", exc)
        finally:
            self.busy_done.emit()

    @Slot(object)
    def generate_comic(self, kw: dict[str, Any]) -> None:
        try:
            self.snippet_cancel.set()
            self.engine._cancel_event.clear()
            mid = str(kw.get("model_id") or "")
            if mid and (getattr(self.engine, "pipe", None) is None or str(self.engine.model_id or "") != mid):
                self.status_msg.emit(f"Loading {Path(mid).name}…")
                st = self.engine.load_model(
                    mid,
                    emit=lambda ev: self.status_msg.emit(ev.get("message", "")),
                    offload_mode="auto",
                )
                self.model_loaded.emit(st)
            pipe = getattr(self.engine, "pipe", None)
            if pipe is None:
                raise RuntimeError("Load a native Cosmos Image model first.")
            run_panels = _resolve_hook("run_consistent_cosmos_panels", run_consistent_cosmos_panels)
            final_pils = run_panels(
                pipe,
                panel_prompts=list(kw["panel_prompts"]),
                character_prompt=str(kw.get("character_prompt", "")),
                negative_prompt=str(kw.get("negative_prompt", "")),
                seeds=list(kw["seeds"]),
                width=int(kw.get("width", 512)),
                height=int(kw.get("height", 512)),
                steps=int(kw.get("steps", 16)),
                cfg=float(kw.get("cfg", 4.5)),
                consistency=float(kw.get("consistency", 0.65)),
                style=str(kw.get("style", "concat_rope")),
                reference_pil=kw.get("reference_pil"),
                chunk_size=2,
                cancel_event=self.engine._cancel_event,
                emit=lambda ev: self.comic_ev.emit(ev),
                run_id=str(kw.get("run_id", "comic")),
            )
            if final_pils and not self.engine._cancel_event.is_set():
                self.comic_ev.emit({
                    "type": "step",
                    "run_id": str(kw.get("run_id", "comic")),
                    "step": int(kw.get("steps", 16)),
                    "total_steps": int(kw.get("steps", 16)),
                    "stage": "final",
                    "decoder": "vae",
                    "step_ms": 0,
                    "pil_images": final_pils,
                })
        except CancelledError:
            self.status_msg.emit("Comic panel run cancelled")
        except Exception as exc:
            self._emit_error("generate_comic", exc)
        finally:
            self.busy_done.emit()

    @Slot(str, str)
    def scan_xray_2d(self, word: str, baseline: str) -> None:
        try:
            pipe = getattr(self.engine, "pipe", None)
            if pipe is None:
                raise RuntimeError("Load a model first.")
            self.status_msg.emit(f"Running 2D Brain X-Ray for “{word}”…")
            res = scan_concept_xray(pipe, search_word=word, baseline_word=baseline, device=self.engine.device)
            self.xray_2d_done.emit(res)
        except Exception as exc:
            self.error.emit(f"2D Brain X-Ray failed: {exc}")
        finally:
            self.busy_done.emit()

    @Slot(str)
    def decode_dictionary(self, mode: str) -> None:
        try:
            pipe = getattr(self.engine, "pipe", None)
            if pipe is None:
                raise RuntimeError("Load a model first.")
            key = str(self.engine.model_id or "model")
            self.status_msg.emit(f"Decoding Model Dictionary ({mode})…")
            res = decode_model_dictionary(
                pipe, model_key=key, mode=mode, top_axes=3, top_words=5, device=self.engine.device
            )
            self.dict_done.emit(res)
        except Exception as exc:
            self.error.emit(f"Model Dictionary decode failed: {exc}")
        finally:
            self.busy_done.emit()

    @Slot()
    def probe_activations(self) -> None:
        try:
            pipe = getattr(self.engine, "pipe", None)
            if pipe is None:
                raise RuntimeError("Load an image or video model first.")
            st = self.engine.get_status()
            probe_fn = _resolve_hook("probe_model_text_activations", probe_model_text_activations)
            rep = probe_fn(
                pipe,
                model_id=str(st.get("model_id") or ""),
                family=str(st.get("family") or "custom"),
                use_cache=False,
                status_cb=lambda m: self.status_msg.emit(m),
            )
            self.probe_done.emit(rep)
        except Exception as exc:
            self._emit_error("probe_activations", exc)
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
