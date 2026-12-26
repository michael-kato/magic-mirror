"""Multi-backend live step streaming orchestration for hosted, native/external, and Diffusers pipelines."""

from __future__ import annotations

import random
import time
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from backend_contracts import LocalPipelineFacade
from domain_types import PreviewDecoder, StreamEventType
from engine_core.catalog import (
    STYLE_LENSES,
    GenerateRequest,
    StreamRunMetadata,
    StreamRunResult,
    StreamStepEvent,
)
from engine_core.loader import get_call_params
from engine_core.preview import _normalize_video_frames
from logging_utils import log_warning
from stream_contracts import _UNSET


class _GenerationCancelled(Exception):
    """Internal exception raised inside scheduler.step to stop any pipeline immediately."""


@dataclass(frozen=True)
class StreamDeps:
    is_hosted_model_id: Callable[[str], bool]
    hosted_facade_cls: type
    run_hosted_stream: Callable[..., Any]
    native_facade_cls: type
    run_native_stream: Callable[..., Any]
    stream_dispatch_request_cls: type
    spatial_attention_capture_cls: type
    builtin_facade_cls: type | None = None
    run_builtin_stream: Callable[..., Any] | None = None


def prepare_grid_and_seeds(
    engine: Any,
    req: GenerateRequest,
    *,
    default_size: int,
    align: int,
    min_dim: int,
    max_dim: int,
) -> tuple[int, int, int, int, int, list[int]]:
    grid = max(1, min(8, int(req.grid)))
    batch_size = grid * grid
    steps = max(1, min(80, int(req.steps)))
    default_sz = int(engine.capabilities.get("default_size", default_size))
    width = max(min_dim, min(max_dim, (int(req.width or default_sz) // align) * align))
    height = max(min_dim, min(max_dim, (int(req.height or default_sz) // align) * align))
    rng_seed = random.SystemRandom()
    if req.seed >= 0:
        seeds = [int(req.seed) + i for i in range(batch_size)]
    else:
        seeds = [rng_seed.randint(0, 2**31 - 1) for _ in range(batch_size)]
    return grid, batch_size, steps, width, height, seeds


def abort_setup_error(
    engine: Any,
    emit: Callable[[dict[str, Any]], None],
    run_id: str,
    exc: Exception,
) -> None:
    engine.generating = False
    emit({"type": "error", "run_id": run_id, "message": str(exc)})
    emit({"type": "status", "message": engine.status_message, "status": engine.get_status()})


def emit_run_start(
    engine: Any,
    emit: Callable[[dict[str, Any]], None],
    req: GenerateRequest,
    metadata: StreamRunMetadata | None = None,
    *,
    display_prompt: str = _UNSET,
    grid: int = _UNSET,
    batch_size: int = _UNSET,
    total_steps: int = _UNSET,
    width: int = _UNSET,
    height: int = _UNSET,
    is_video: bool = _UNSET,
    seeds: list[int] = _UNSET,
    labels: list[str] = _UNSET,
    num_frames: int | None = _UNSET,
) -> None:
    legacy: dict[str, Any] = {
        "display_prompt": display_prompt,
        "grid": grid,
        "batch_size": batch_size,
        "total_steps": total_steps,
        "width": width,
        "height": height,
        "is_video": is_video,
        "seeds": seeds,
        "labels": labels,
        "num_frames": num_frames,
    }
    if metadata is not None:
        if not isinstance(metadata, StreamRunMetadata):
            raise TypeError(f"metadata must be a StreamRunMetadata instance, got {type(metadata).__name__}")
        provided = [k for k, v in legacy.items() if v is not _UNSET]
        if provided:
            raise TypeError(
                f"Cannot specify both 'metadata' and legacy run-start argument(s): {', '.join(provided)}"
            )
        resolved = metadata
    else:
        required = {k: v for k, v in legacy.items() if k != "num_frames"}
        missing = [k for k, v in required.items() if v is _UNSET]
        if missing:
            raise TypeError(f"_emit_run_start() missing required argument(s): {', '.join(missing)}")
        resolved = StreamRunMetadata(
            display_prompt=display_prompt,
            grid=grid,
            batch_size=batch_size,
            total_steps=total_steps,
            width=width,
            height=height,
            is_video=is_video,
            seeds=seeds,
            labels=labels,
            num_frames=(None if num_frames is _UNSET else num_frames),
        )
    emit(
        {
            "type": StreamEventType.RUN_START,
            "run_id": req.run_id,
            "prompt": resolved.display_prompt,
            "grid": resolved.grid,
            "batch_size": resolved.batch_size,
            "total_steps": resolved.total_steps,
            "width": resolved.width,
            "height": resolved.height,
            "is_video": resolved.is_video,
            "num_frames": int(req.num_frames) if resolved.num_frames is None else resolved.num_frames,
            "fps": int(req.fps),
            "seeds": resolved.seeds,
            "labels": resolved.labels,
            "model_id": engine.model_id,
            "decoder": req.preview_decoder,
            "stage": req.preview_stage,
        }
    )


@contextmanager
def sculptor_context(engine: Any, pipe: Any, *, bypass: bool) -> Iterator[None]:
    with engine.sculptor._lock:
        if bypass:
            prev_lora_enabled, prev_dampen_enabled = engine.sculptor.set_enabled_flags(
                lora_enabled=False,
                dampen_enabled=False,
            )
        else:
            prev_lora_enabled, prev_dampen_enabled = engine.sculptor.set_enabled_flags()
        engine.sculptor.attach(pipe)
    try:
        yield
    finally:
        if bypass:
            with engine.sculptor._lock:
                engine.sculptor.set_enabled_flags(
                    lora_enabled=prev_lora_enabled,
                    dampen_enabled=prev_dampen_enabled,
                )
                engine.sculptor.attach(pipe)


def spatial_attention_context(
    pipe: Any,
    prompt: str,
    *,
    enabled: bool,
    batch_size: int,
    capture_cls: type,
) -> AbstractContextManager[Any]:
    clean_prompt = prompt.strip()
    if enabled and clean_prompt:
        return capture_cls(pipe, clean_prompt, batch_size=batch_size)
    return nullcontext(None)


def build_step_payload(
    event: StreamStepEvent | None = None,
    *,
    run_id: str = _UNSET,
    step: int = _UNSET,
    total_steps: int = _UNSET,
    stage: str = _UNSET,
    decoder: str = _UNSET,
    elapsed_ms: int = _UNSET,
    step_ms: int = _UNSET,
    is_video: bool = _UNSET,
    media: Any = _UNSET,
    fps: int | None = _UNSET,
) -> dict[str, Any]:
    legacy: dict[str, Any] = {
        "run_id": run_id,
        "step": step,
        "total_steps": total_steps,
        "stage": stage,
        "decoder": decoder,
        "elapsed_ms": elapsed_ms,
        "step_ms": step_ms,
        "is_video": is_video,
        "media": media,
        "fps": fps,
    }
    if event is not None:
        if not isinstance(event, StreamStepEvent):
            raise TypeError(f"event must be a StreamStepEvent instance, got {type(event).__name__}")
        provided = [k for k, v in legacy.items() if v is not _UNSET]
        if provided:
            raise TypeError(
                f"Cannot specify both 'event' and legacy step argument(s): {', '.join(provided)}"
            )
        resolved = event
    else:
        required = {k: v for k, v in legacy.items() if k != "fps"}
        missing = [k for k, v in required.items() if v is _UNSET]
        if missing:
            raise TypeError(f"_build_step_payload() missing required argument(s): {', '.join(missing)}")
        resolved = StreamStepEvent(
            run_id=run_id,
            step=step,
            total_steps=total_steps,
            stage=stage,
            decoder=decoder,
            elapsed_ms=elapsed_ms,
            step_ms=step_ms,
            is_video=is_video,
            media=media,
            fps=(None if fps is _UNSET else fps),
        )
    payload: dict[str, Any] = {
        "type": StreamEventType.STEP,
        "run_id": resolved.run_id,
        "step": resolved.step,
        "total_steps": resolved.total_steps,
        "stage": resolved.stage,
        "decoder": resolved.decoder,
        "elapsed_ms": resolved.elapsed_ms,
        "step_ms": resolved.step_ms,
        "is_video": resolved.is_video,
    }
    if resolved.is_video:
        if resolved.fps is not None:
            payload["fps"] = int(resolved.fps)
        payload["pil_videos"] = resolved.media
    else:
        payload["pil_images"] = resolved.media
    return payload


def finalize_stream_run(
    engine: Any,
    emit: Callable[[dict[str, Any]], None],
    req: GenerateRequest,
    result: StreamRunResult | None = None,
    *,
    is_video: bool = _UNSET,
    media: Any = _UNSET,
    total_steps: int = _UNSET,
    elapsed_ms: int = _UNSET,
    step_ms: int = _UNSET,
    seeds: list[int] = _UNSET,
    labels: list[str] = _UNSET,
    stage: str = _UNSET,
    token_maps: list[dict[str, Any]] | None = _UNSET,
    decoder: str = _UNSET,
) -> None:
    legacy: dict[str, Any] = {
        "is_video": is_video,
        "media": media,
        "total_steps": total_steps,
        "elapsed_ms": elapsed_ms,
        "step_ms": step_ms,
        "seeds": seeds,
        "labels": labels,
        "stage": stage,
        "token_maps": token_maps,
    }
    if result is not None:
        if not isinstance(result, StreamRunResult):
            raise TypeError(f"result must be a StreamRunResult instance, got {type(result).__name__}")
        provided = [k for k, v in legacy.items() if v is not _UNSET]
        if decoder is not _UNSET:
            provided.append("decoder")
        if provided:
            raise TypeError(
                f"Cannot specify both 'result' and legacy finalize argument(s): {', '.join(provided)}"
            )
        resolved = result
    else:
        missing = [k for k, v in legacy.items() if v is _UNSET]
        if missing:
            raise TypeError(f"_finalize_stream_run() missing required argument(s): {', '.join(missing)}")
        resolved = StreamRunResult(
            is_video=is_video,
            media=media,
            total_steps=total_steps,
            elapsed_ms=elapsed_ms,
            step_ms=step_ms,
            seeds=seeds,
            labels=labels,
            stage=stage,
            token_maps=token_maps,
            decoder=(PreviewDecoder.VAE if decoder is _UNSET else decoder),
        )

    if resolved.is_video:
        engine._last_run_videos[req.run_id] = resolved.media
        while len(engine._last_run_videos) > engine._MAX_CACHED_RUN_VIDEOS:
            del engine._last_run_videos[next(iter(engine._last_run_videos))]

    emit(
        build_step_payload(
            StreamStepEvent(
                run_id=req.run_id,
                step=resolved.total_steps,
                total_steps=resolved.total_steps,
                stage="final",
                decoder=resolved.decoder or PreviewDecoder.VAE,
                elapsed_ms=resolved.elapsed_ms,
                step_ms=resolved.step_ms,
                is_video=resolved.is_video,
                media=resolved.media,
                fps=int(req.fps) if resolved.is_video else None,
            )
        )
    )

    complete_payload: dict[str, Any] = {
        "type": StreamEventType.RUN_COMPLETE,
        "run_id": req.run_id,
        "total_steps": resolved.total_steps,
        "elapsed_ms": resolved.elapsed_ms,
        "seeds": resolved.seeds,
        "labels": resolved.labels,
        "stage": resolved.stage,
        "is_video": resolved.is_video,
        "fps": int(req.fps),
    }
    if resolved.token_maps is not None:
        complete_payload["token_maps"] = resolved.token_maps
    emit(complete_payload)


def emit_cancelled(
    emit: Callable[[dict[str, Any]], None],
    run_id: str,
    t_start: float,
) -> None:
    emit(
        {
            "type": "cancelled",
            "run_id": run_id,
            "elapsed_ms": int((time.perf_counter() - t_start) * 1000),
        }
    )


def handle_stream_exception(
    engine: Any,
    emit: Callable[[dict[str, Any]], None],
    run_id: str,
    exc: Exception,
    t_start: float,
) -> None:
    if (
        isinstance(exc, _GenerationCancelled)
        or exc.__class__.__name__ == "InterruptProcessingException"
        or engine._cancel_event.is_set()
    ):
        emit_cancelled(emit, run_id, t_start)
    else:
        emit(
            {
                "type": "error",
                "run_id": run_id,
                "message": str(exc),
            }
        )


def finish_stream_status(
    engine: Any,
    emit: Callable[[dict[str, Any]], None],
    status_message: str,
) -> None:
    engine.generating = False
    engine.status_message = status_message
    emit({"type": "status", "message": engine.status_message, "status": engine.get_status()})


def _build_prompt_variations(
    base_prompt: str,
    batch_size: int,
    variation_mode: str,
    seeds: list[int],
) -> tuple[list[str], list[str]]:
    if batch_size > 1 and variation_mode == "lenses" and base_prompt:
        lenses = STYLE_LENSES[:batch_size]
        prompts = [tpl.format(prompt=base_prompt) for _, tpl in lenses]
        labels = [name for name, _ in lenses]
        return prompts, labels
    return [base_prompt] * batch_size, [f"Seed {s}" for s in seeds]


def _needs_model_reload(engine: Any, req: GenerateRequest) -> bool:
    if not req.model_id:
        return False
    if req.model_id != engine.model_id or req.offload_mode != engine.offload_mode:
        return True
    return Path(req.model_id).is_file() and (
        req.text_encoder_path != engine.text_encoder_path or req.vae_path != engine.vae_path
    )


def _run_builtin_generation(
    engine: Any,
    req: GenerateRequest,
    emit: Callable[[dict[str, Any]], None],
    deps: StreamDeps,
) -> None:
    assert deps.run_builtin_stream is not None
    is_video = bool(getattr(req, "is_video", False))
    grid, batch_size, steps, width, height, seeds = prepare_grid_and_seeds(
        engine,
        req,
        default_size=int(engine.capabilities.get("default_size", 512)),
        align=8,
        min_dim=64,
        max_dim=1024,
    )
    base_prompt = req.prompt.strip()
    has_image = req.input_image_pil is not None
    try:
        if not base_prompt and not has_image:
            raise ValueError("Enter a prompt to generate on CPU.")
        prompts, labels = _build_prompt_variations(base_prompt, batch_size, req.variation_mode, seeds)
    except Exception as exc:
        abort_setup_error(engine, emit, req.run_id, exc)
        return

    engine.status_message = f"{engine.pipe.short_name}: generating {'video ' if is_video else ''}offline…"
    t_start = time.perf_counter()
    emit_run_start(
        engine,
        emit,
        req,
        StreamRunMetadata(
            display_prompt=base_prompt or "(image input)",
            grid=grid,
            batch_size=batch_size,
            total_steps=steps * batch_size,
            width=width,
            height=height,
            is_video=is_video,
            seeds=seeds,
            labels=labels,
            num_frames=int(getattr(req, "num_frames", 16) or 16) if is_video else None,
        ),
    )
    try:
        final_media, total_actual = deps.run_builtin_stream(
            engine.pipe,
            engine.capabilities,
            req,
            prompts,
            labels,
            seeds,
            width,
            height,
            steps,
            engine._cancel_event,
            emit,
        )
        if engine._cancel_event.is_set():
            emit_cancelled(emit, req.run_id, t_start)
            return
        elapsed_ms = int((time.perf_counter() - t_start) * 1000)
        step_ms = int(elapsed_ms / max(1, total_actual))
        finalize_stream_run(
            engine,
            emit,
            req,
            StreamRunResult(
                is_video=is_video,
                media=final_media,
                total_steps=total_actual,
                elapsed_ms=elapsed_ms,
                step_ms=step_ms,
                seeds=seeds,
                labels=labels,
                stage="cpu",
                token_maps=None,
                decoder=PreviewDecoder.TINY_CPU,
            ),
        )
    except InterruptedError:
        emit_cancelled(emit, req.run_id, t_start)
    except Exception as exc:
        handle_stream_exception(engine, emit, req.run_id, exc, t_start)
    finally:
        finish_stream_status(engine, emit, f"Ready — {engine.pipe.short_name} (Offline)")


def _run_hosted_generation(
    engine: Any,
    req: GenerateRequest,
    emit: Callable[[dict[str, Any]], None],
    deps: StreamDeps,
) -> None:
    if bool(getattr(req, "is_video", False)):
        abort_setup_error(
            engine,
            emit,
            req.run_id,
            ValueError(
                "Video generation requires a local video model (such as Wan 2.1 or Wan 2.2) "
                "and cannot run on a free hosted image model. Download a local video model "
                "via '⬇ Get Models' or select one in the Video tab."
            ),
        )
        return
    grid, batch_size, _steps, width, height, seeds = prepare_grid_and_seeds(
        engine,
        req,
        default_size=int(engine.capabilities.get("default_size", 768)),
        align=64,
        min_dim=256,
        max_dim=1024,
    )
    base_prompt = req.prompt.strip()
    try:
        if not base_prompt:
            raise ValueError("Enter a prompt to generate with the free hosted model.")
        prompts, labels = _build_prompt_variations(base_prompt, batch_size, req.variation_mode, seeds)
    except Exception as exc:
        abort_setup_error(engine, emit, req.run_id, exc)
        return

    engine.status_message = f"{engine.pipe.short_name}: generating…"
    t_start = time.perf_counter()
    emit_run_start(
        engine,
        emit,
        req,
        StreamRunMetadata(
            display_prompt=base_prompt,
            grid=grid,
            batch_size=batch_size,
            total_steps=batch_size,
            width=width,
            height=height,
            is_video=False,
            seeds=seeds,
            labels=labels,
        ),
    )
    try:
        dispatch = deps.stream_dispatch_request_cls(
            facade=engine.pipe,
            caps=engine.capabilities,
            req=req,
            prompts=prompts,
            labels=labels,
            seeds=seeds,
            width=width,
            height=height,
            input_pil=None,
            mask_pil=None,
            cancel_event=engine._cancel_event,
            emit=emit,
        )
        final_pils, total_actual = deps.run_hosted_stream(dispatch)
        if engine._cancel_event.is_set():
            emit_cancelled(emit, req.run_id, t_start)
            return
        elapsed_ms = int((time.perf_counter() - t_start) * 1000)
        finalize_stream_run(
            engine,
            emit,
            req,
            StreamRunResult(
                is_video=False,
                media=final_pils,
                total_steps=total_actual,
                elapsed_ms=elapsed_ms,
                step_ms=0,
                seeds=seeds,
                labels=labels,
                stage="hosted",
                token_maps=None,
            ),
        )
    except InterruptedError:
        emit_cancelled(emit, req.run_id, t_start)
    except Exception as exc:
        handle_stream_exception(engine, emit, req.run_id, exc, t_start)
    finally:
        finish_stream_status(engine, emit, f"Ready — {engine.pipe.short_name} (Free Hosted · No Sign-Up)")


def _prepare_native_inputs(
    req: GenerateRequest,
    batch_size: int,
    seeds: list[int],
) -> tuple[str, str, list[str], list[str], Image.Image | None, Image.Image | None]:
    has_image = req.input_image_pil is not None
    base_prompt = req.prompt.strip()
    display_prompt = base_prompt or "(image input)"
    if not base_prompt and not has_image:
        raise ValueError("Enter a word, prompt, or input image to visualize.")
    prompts, labels = _build_prompt_variations(base_prompt, batch_size, req.variation_mode, seeds)
    input_pil = req.input_image_pil.convert("RGB") if req.input_image_pil is not None else None
    mask_pil = req.mask_image_pil.convert("L") if req.mask_image_pil is not None else None
    return base_prompt, display_prompt, prompts, labels, input_pil, mask_pil


def _resolve_native_stream_fn(pipe: Any, deps: StreamDeps) -> Callable[..., Any]:
    if isinstance(pipe, deps.native_facade_cls):
        return deps.run_native_stream
    from ext_backend import run_external_stream

    return run_external_stream


def _run_native_or_external_generation(
    engine: Any,
    req: GenerateRequest,
    emit: Callable[[dict[str, Any]], None],
    deps: StreamDeps,
) -> None:
    is_native_video = bool(getattr(engine.pipe, "is_video_model", False))
    native_align = 32 if is_native_video else 16
    grid, batch_size, steps, width, height, seeds = prepare_grid_and_seeds(
        engine,
        req,
        default_size=768,
        align=native_align,
        min_dim=native_align,
        max_dim=2048,
    )
    try:
        base_prompt, display_prompt, prompts, labels, input_pil, mask_pil = _prepare_native_inputs(
            req, batch_size, seeds
        )
    except Exception as exc:
        abort_setup_error(engine, emit, req.run_id, exc)
        return

    engine.status_message = f"Visualizing “{display_prompt[:48]}”..."
    t_start = time.perf_counter()
    emit_run_start(
        engine,
        emit,
        req,
        display_prompt=display_prompt,
        grid=grid,
        batch_size=batch_size,
        total_steps=steps,
        width=width,
        height=height,
        is_video=is_native_video,
        seeds=seeds,
        labels=labels,
    )

    try:
        with sculptor_context(engine, engine.pipe, bypass=req.bypass_sculptor):
            try:
                stream_fn = _resolve_native_stream_fn(engine.pipe, deps)
                dispatch = deps.stream_dispatch_request_cls(
                    facade=engine.pipe,
                    caps=engine.capabilities,
                    req=req,
                    prompts=prompts,
                    labels=labels,
                    seeds=seeds,
                    width=width,
                    height=height,
                    input_pil=input_pil,
                    mask_pil=mask_pil,
                    cancel_event=engine._cancel_event,
                    emit=emit,
                )
                with spatial_attention_context(
                    engine.pipe,
                    base_prompt,
                    enabled=req.capture_spatial_attn,
                    batch_size=batch_size,
                    capture_cls=deps.spatial_attention_capture_cls,
                ) as spatial_cap:
                    final_pils, total_actual = stream_fn(dispatch)
                    token_maps = spatial_cap.build_token_maps() if spatial_cap is not None else None

                if engine._cancel_event.is_set():
                    emit_cancelled(emit, req.run_id, t_start)
                    return

                elapsed_ms = int((time.perf_counter() - t_start) * 1000)
                finalize_stream_run(
                    engine,
                    emit,
                    req,
                    is_video=is_native_video,
                    media=final_pils,
                    total_steps=total_actual,
                    elapsed_ms=elapsed_ms,
                    step_ms=0,
                    seeds=seeds,
                    labels=labels,
                    stage=req.preview_stage,
                    token_maps=token_maps,
                )
            except Exception as exc:
                handle_stream_exception(engine, emit, req.run_id, exc, t_start)
    finally:
        model_label = Path(engine.model_id).name if engine.model_id else "Local"
        finish_stream_status(engine, emit, f"Ready — {model_label} ({engine.capabilities.get('arch', 'Local')})")


def _should_pass_negative_prompt(params: set[str], req: GenerateRequest) -> bool:
    return "negative_prompt" in params and bool(req.negative_prompt.strip()) and float(req.guidance_scale) > 1.0


def _apply_prompt_conditioning(
    call_kwargs: dict[str, Any],
    params: set[str],
    req: GenerateRequest,
    *,
    has_image: bool,
    has_control: bool,
    batch_size: int,
    seeds: list[int],
) -> list[str]:
    if not req.prompt.strip() and not has_image and not has_control:
        raise ValueError("Enter a word, prompt, or input image to visualize.")
    base_prompt = req.prompt.strip()
    per_prompt_key = (
        "num_videos_per_prompt"
        if "num_videos_per_prompt" in params
        else ("num_images_per_prompt" if "num_images_per_prompt" in params else None)
    )
    pass_neg = _should_pass_negative_prompt(params, req)

    if batch_size > 1 and req.variation_mode == "lenses" and base_prompt:
        prompts, labels = _build_prompt_variations(base_prompt, batch_size, req.variation_mode, seeds)
        call_kwargs["prompt"] = prompts
        if pass_neg:
            call_kwargs["negative_prompt"] = [req.negative_prompt] * batch_size
        return labels

    if batch_size > 1 and req.variation_mode != "lenses" and per_prompt_key is not None:
        call_kwargs["prompt"] = base_prompt
        call_kwargs[per_prompt_key] = batch_size
        if pass_neg:
            call_kwargs["negative_prompt"] = req.negative_prompt
        return [f"Seed {s}" for s in seeds]

    call_kwargs["prompt"] = [base_prompt] * batch_size if batch_size > 1 else base_prompt
    if pass_neg:
        call_kwargs["negative_prompt"] = [req.negative_prompt] * batch_size if batch_size > 1 else req.negative_prompt
    return [f"Seed {s}" for s in seeds]


def _apply_visual_conditioning(
    call_kwargs: dict[str, Any],
    params: set[str],
    req: GenerateRequest,
    *,
    has_image: bool,
    has_mask: bool,
    has_control: bool,
    batch_size: int,
    width: int,
    height: int,
    replicate_cond: bool,
) -> None:
    if has_image:
        pil_img = req.input_image_pil.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
        if "image" in params:
            call_kwargs["image"] = [pil_img] * batch_size if replicate_cond else pil_img
        elif "input_images" in params:
            call_kwargs["input_images"] = [pil_img]
        if "strength" in params:
            call_kwargs["strength"] = max(0.05, min(1.0, float(req.strength)))

    if has_mask and "mask_image" in params:
        pil_mask = req.mask_image_pil.convert("L").resize((width, height), Image.Resampling.NEAREST)
        call_kwargs["mask_image"] = [pil_mask] * batch_size if replicate_cond else pil_mask

    if has_control:
        pil_ctrl = req.control_image_pil.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
        if "control_image" in params:
            call_kwargs["control_image"] = [pil_ctrl] * batch_size if replicate_cond else pil_ctrl
        elif "image" in params and not has_image:
            call_kwargs["image"] = [pil_ctrl] * batch_size if replicate_cond else pil_ctrl
        if "controlnet_conditioning_scale" in params:
            call_kwargs["controlnet_conditioning_scale"] = float(req.controlnet_conditioning_scale)


def _apply_common_diffusers_kwargs(
    call_kwargs: dict[str, Any],
    params: set[str],
    req: GenerateRequest,
    *,
    batch_size: int,
    steps: int,
    width: int,
    height: int,
    seeds: list[int],
) -> None:
    if "num_frames" in params:
        raw_frames = max(1, int(req.num_frames))
        call_kwargs["num_frames"] = ((raw_frames - 1) // 4) * 4 + 1
    if "num_inference_steps" in params:
        call_kwargs["num_inference_steps"] = steps
    if "guidance_scale" in params:
        call_kwargs["guidance_scale"] = float(req.guidance_scale)
    if "width" in params and "height" in params:
        call_kwargs["width"] = width
        call_kwargs["height"] = height
    if "generator" in params:
        generators = [torch.Generator(device="cpu").manual_seed(s) for s in seeds]
        call_kwargs["generator"] = generators if batch_size > 1 else generators[0]
    if isinstance(req.extra_kwargs, dict):
        for k, v in req.extra_kwargs.items():
            if k in params and k not in call_kwargs:
                call_kwargs[k] = v


def _build_diffusers_call_kwargs(
    engine: Any,
    active_pipe: Any,
    params: set[str],
    req: GenerateRequest,
    *,
    has_image: bool,
    has_mask: bool,
    has_control: bool,
    batch_size: int,
    steps: int,
    width: int,
    height: int,
    seeds: list[int],
) -> tuple[dict[str, Any], list[str], str, int, int]:
    call_kwargs: dict[str, Any] = {}
    display_prompt = req.prompt.strip() or req.class_labels.strip() or "(image input)"

    if "class_labels" in params and "prompt" not in params:
        raw_cls = req.class_labels.strip() or req.prompt.strip()
        class_ids, labels = engine._resolve_class_labels(active_pipe, raw_cls, batch_size, req.variation_mode)
        call_kwargs["class_labels"] = class_ids
        display_prompt = raw_cls or labels[0]
        width = height = engine.capabilities.get("default_size", 256)
    elif "prompt" in params:
        labels = _apply_prompt_conditioning(
            call_kwargs,
            params,
            req,
            has_image=has_image,
            has_control=has_control,
            batch_size=batch_size,
            seeds=seeds,
        )
    else:
        labels = [f"Seed {s}" for s in seeds]

    replicate_cond = batch_size > 1 and not (
        "prompt" in params
        and (
            call_kwargs.get("num_images_per_prompt") == batch_size
            or call_kwargs.get("num_videos_per_prompt") == batch_size
        )
    )
    _apply_visual_conditioning(
        call_kwargs,
        params,
        req,
        has_image=has_image,
        has_mask=has_mask,
        has_control=has_control,
        batch_size=batch_size,
        width=width,
        height=height,
        replicate_cond=replicate_cond,
    )
    _apply_common_diffusers_kwargs(
        call_kwargs,
        params,
        req,
        batch_size=batch_size,
        steps=steps,
        width=width,
        height=height,
        seeds=seeds,
    )
    return call_kwargs, labels, display_prompt, width, height


def _extract_step0_sample(args: tuple[Any, ...], kwargs: dict[str, Any]) -> torch.Tensor | None:
    if args and isinstance(args[0], torch.Tensor):
        return args[0]
    for key in ("hidden_states", "sample", "x"):
        val = kwargs.get(key)
        if isinstance(val, torch.Tensor):
            return val
    return None


def _get_total_scheduler_steps(scheduler: Any, fallback_steps: int) -> int:
    ts = getattr(scheduler, "timesteps", None)
    return len(ts) if ts is not None and len(ts) > 0 else fallback_steps


def _decode_step_media(
    engine: Any,
    active_pipe: Any,
    latents: torch.Tensor,
    preview_decoder: str,
    width: int,
    height: int,
) -> tuple[bool, Any]:
    is_vid = latents.ndim == 5
    media = (
        engine._decode_video_preview(active_pipe, latents, preview_decoder, width, height)
        if is_vid
        else engine._decode_preview(active_pipe, latents, preview_decoder, width, height)
    )
    return is_vid, media


def _make_step0_hook(
    engine: Any,
    active_pipe: Any,
    req: GenerateRequest,
    emit: Callable[[dict[str, Any]], None],
    *,
    batch_size: int,
    steps: int,
    width: int,
    height: int,
    t_start: float,
    step_state: dict[str, Any],
) -> Callable[[Any, tuple[Any, ...], dict[str, Any]], None]:
    def capture_step0(_module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        if step_state["step0_done"]:
            return
        step_state["step0_done"] = True
        try:
            sample = _extract_step0_sample(args, kwargs)
            if sample is None or sample.ndim not in (3, 4, 5):
                return
            init_latents = sample[:batch_size].detach()
            actual_total = _get_total_scheduler_steps(active_pipe.scheduler, steps)
            is_vid, media = _decode_step_media(
                engine, active_pipe, init_latents, req.preview_decoder, width, height
            )
            emit(
                build_step_payload(
                    run_id=req.run_id,
                    step=0,
                    total_steps=actual_total,
                    stage="noise",
                    decoder=req.preview_decoder,
                    elapsed_ms=int((time.perf_counter() - t_start) * 1000),
                    step_ms=0,
                    is_video=is_vid,
                    media=media,
                )
            )
        except Exception:
            log_warning("preview failed")

    return capture_step0


def _compute_flow_x0(
    scheduler: Any,
    preview_stage: str,
    model_output: Any,
    timestep: Any,
    sample: Any,
) -> torch.Tensor | None:
    pred_type = str(getattr(getattr(scheduler, "config", None), "prediction_type", "")).lower()
    is_flow_sched = "flowmatch" in scheduler.__class__.__name__.lower() or "flow" in pred_type
    if not (
        preview_stage == "x0"
        and is_flow_sched
        and isinstance(model_output, torch.Tensor)
        and isinstance(sample, torch.Tensor)
        and hasattr(scheduler, "sigmas")
    ):
        return None
    try:
        if getattr(scheduler, "step_index", None) is None and hasattr(scheduler, "_init_step_index"):
            scheduler._init_step_index(timestep)
        sig_idx = getattr(scheduler, "step_index", None)
        if sig_idx is not None and sig_idx < len(scheduler.sigmas):
            sigma = scheduler.sigmas[sig_idx]
            return (sample.float() - sigma * model_output.float()).detach()
    except Exception:
        return None
    return None


def _invoke_scheduler_step(
    orig_scheduler_step: Callable[..., Any],
    s_args: tuple[Any, ...],
    s_kwargs: dict[str, Any],
) -> tuple[Any, Any, Any]:
    want_tuple = s_kwargs.get("return_dict", True) is False
    call_s_kwargs = dict(s_kwargs)
    call_s_kwargs["return_dict"] = True
    try:
        out = orig_scheduler_step(*s_args, **call_s_kwargs)
        prev_sample = out.prev_sample
        pred_x0 = getattr(out, "pred_original_sample", None)
        return ((prev_sample,) if want_tuple else out), prev_sample, pred_x0
    except TypeError:
        out = orig_scheduler_step(*s_args, **s_kwargs)
        prev_sample = out[0] if isinstance(out, tuple) else out.prev_sample
        pred_x0 = None if isinstance(out, tuple) else getattr(out, "pred_original_sample", None)
        return out, prev_sample, pred_x0


def _emit_intermediate_step_preview(
    engine: Any,
    active_pipe: Any,
    req: GenerateRequest,
    emit: Callable[[dict[str, Any]], None],
    *,
    prev_sample: torch.Tensor,
    pred_x0: Any,
    flow_x0: torch.Tensor | None,
    batch_size: int,
    step_num: int,
    total_actual: int,
    width: int,
    height: int,
    t_start: float,
    step_state: dict[str, Any],
) -> None:
    chosen_x0 = pred_x0 if pred_x0 is not None else flow_x0
    use_x0 = req.preview_stage == "x0" and isinstance(chosen_x0, torch.Tensor)
    target = (chosen_x0 if use_x0 else prev_sample)[:batch_size].detach()
    actual_stage = "x0" if use_x0 else "xt"
    step_state["stage"] = actual_stage
    try:
        is_vid, media = _decode_step_media(engine, active_pipe, target, req.preview_decoder, width, height)
        now = time.perf_counter()
        step_ms = int((now - step_state["last_step_t"]) * 1000)
        step_state["last_step_t"] = now
        emit(
            build_step_payload(
                run_id=req.run_id,
                step=step_num,
                total_steps=total_actual,
                stage=actual_stage,
                decoder=req.preview_decoder,
                elapsed_ms=int((now - t_start) * 1000),
                step_ms=step_ms,
                is_video=is_vid,
                media=media,
            )
        )
    except Exception:
        log_warning("preview decode failed")

    if req.step_delay_ms > 0:
        time.sleep(min(2.0, req.step_delay_ms / 1000.0))


def _make_wrapped_scheduler_step(
    engine: Any,
    active_pipe: Any,
    scheduler: Any,
    orig_scheduler_step: Callable[..., Any],
    req: GenerateRequest,
    emit: Callable[[dict[str, Any]], None],
    *,
    batch_size: int,
    steps: int,
    width: int,
    height: int,
    t_start: float,
    step_state: dict[str, Any],
) -> Callable[..., Any]:
    def wrapped_scheduler_step(*s_args: Any, **s_kwargs: Any) -> Any:
        if engine._cancel_event.is_set():
            raise _GenerationCancelled()

        model_output = s_args[0] if len(s_args) > 0 else s_kwargs.get("model_output")
        timestep = s_args[1] if len(s_args) > 1 else s_kwargs.get("timestep")
        sample = s_args[2] if len(s_args) > 2 else s_kwargs.get("sample")
        flow_x0 = _compute_flow_x0(scheduler, req.preview_stage, model_output, timestep, sample)

        ret_val, prev_sample, pred_x0 = _invoke_scheduler_step(orig_scheduler_step, s_args, s_kwargs)
        if engine._cancel_event.is_set():
            raise _GenerationCancelled()

        step_state["count"] += 1
        step_num = step_state["count"]
        total_actual = _get_total_scheduler_steps(scheduler, steps)
        if step_num < total_actual and isinstance(prev_sample, torch.Tensor):
            _emit_intermediate_step_preview(
                engine,
                active_pipe,
                req,
                emit,
                prev_sample=prev_sample,
                pred_x0=pred_x0,
                flow_x0=flow_x0,
                batch_size=batch_size,
                step_num=step_num,
                total_actual=total_actual,
                width=width,
                height=height,
                t_start=t_start,
                step_state=step_state,
            )
        return ret_val

    return wrapped_scheduler_step


def _run_diffusers_generation(
    engine: Any,
    req: GenerateRequest,
    emit: Callable[[dict[str, Any]], None],
    deps: StreamDeps,
) -> None:
    has_image = req.input_image_pil is not None
    has_mask = req.mask_image_pil is not None
    has_control = req.control_image_pil is not None

    try:
        active_pipe = engine._get_active_pipeline(has_image=has_image, has_mask=has_mask)
    except Exception as exc:
        abort_setup_error(engine, emit, req.run_id, exc)
        return

    params = get_call_params(active_pipe)
    try:
        active_pipe._interrupt = False
    except Exception:
        pass

    is_video = bool("num_frames" in params or engine.capabilities.get("is_video", False))
    diff_align = 32 if is_video else 64
    grid, batch_size, steps, width, height, seeds = prepare_grid_and_seeds(
        engine,
        req,
        default_size=512,
        align=diff_align,
        min_dim=diff_align,
        max_dim=1280 if is_video else 1024,
    )

    try:
        call_kwargs, labels, display_prompt, width, height = _build_diffusers_call_kwargs(
            engine,
            active_pipe,
            params,
            req,
            has_image=has_image,
            has_mask=has_mask,
            has_control=has_control,
            batch_size=batch_size,
            steps=steps,
            width=width,
            height=height,
            seeds=seeds,
        )
    except Exception as exc:
        abort_setup_error(engine, emit, req.run_id, exc)
        return

    engine.status_message = f"Visualizing “{display_prompt[:48]}”..."
    engine._apply_scheduler(active_pipe, req.scheduler)

    denoiser = getattr(active_pipe, "transformer", None) or getattr(active_pipe, "unet", None)
    t_start = time.perf_counter()
    step_state: dict[str, Any] = {
        "count": 0,
        "stage": req.preview_stage,
        "step0_done": False,
        "last_step_t": t_start,
    }

    emit_run_start(
        engine,
        emit,
        req,
        display_prompt=display_prompt,
        grid=grid,
        batch_size=batch_size,
        total_steps=steps,
        width=width,
        height=height,
        is_video=is_video,
        seeds=seeds,
        labels=labels,
        num_frames=call_kwargs.get("num_frames", int(req.num_frames)),
    )

    hook_handle = None
    if denoiser is not None:
        capture_step0 = _make_step0_hook(
            engine,
            active_pipe,
            req,
            emit,
            batch_size=batch_size,
            steps=steps,
            width=width,
            height=height,
            t_start=t_start,
            step_state=step_state,
        )
        hook_handle = denoiser.register_forward_pre_hook(capture_step0, with_kwargs=True)

    scheduler = active_pipe.scheduler
    orig_scheduler_step = scheduler.step
    scheduler.step = _make_wrapped_scheduler_step(
        engine,
        active_pipe,
        scheduler,
        orig_scheduler_step,
        req,
        emit,
        batch_size=batch_size,
        steps=steps,
        width=width,
        height=height,
        t_start=t_start,
        step_state=step_state,
    )

    try:
        with sculptor_context(engine, active_pipe, bypass=req.bypass_sculptor):
            try:
                with spatial_attention_context(
                    active_pipe,
                    req.prompt,
                    enabled=req.capture_spatial_attn,
                    batch_size=batch_size,
                    capture_cls=deps.spatial_attention_capture_cls,
                ) as spatial_cap:
                    result = active_pipe(**call_kwargs)
                    token_maps = spatial_cap.build_token_maps() if spatial_cap is not None else None

                if engine._cancel_event.is_set():
                    emit_cancelled(emit, req.run_id, t_start)
                    return

                now = time.perf_counter()
                elapsed_ms = int((now - t_start) * 1000)
                step_ms = int((now - step_state["last_step_t"]) * 1000)
                total_actual = _get_total_scheduler_steps(scheduler, steps)
                has_video_frames = hasattr(result, "frames") and result.frames is not None
                media = _normalize_video_frames(result.frames) if has_video_frames else list(result.images)
                finalize_stream_run(
                    engine,
                    emit,
                    req,
                    is_video=has_video_frames,
                    media=media,
                    total_steps=total_actual,
                    elapsed_ms=elapsed_ms,
                    step_ms=step_ms,
                    seeds=seeds,
                    labels=labels,
                    stage=step_state["stage"],
                    token_maps=token_maps,
                )
            except Exception as exc:
                handle_stream_exception(engine, emit, req.run_id, exc, t_start)
    finally:
        if hook_handle is not None:
            hook_handle.remove()
        scheduler.step = orig_scheduler_step
        offload_note = f" [{engine.active_offload}]" if engine.active_offload != "gpu" else ""
        finish_stream_status(
            engine,
            emit,
            f"Ready — {engine.model_id} ({engine.capabilities.get('arch', 'UNet')}{offload_note})",
        )


def generate_stream_for_engine(
    engine: Any,
    req: GenerateRequest,
    emit: Callable[[dict[str, Any]], None],
    deps: StreamDeps,
) -> None:
    if _needs_model_reload(engine, req):
        engine.load_model(
            req.model_id,
            emit=emit,
            offload_mode=req.offload_mode,
            text_encoder_path=req.text_encoder_path,
            vae_path=req.vae_path,
            allow_online=bool(req.allow_online or deps.is_hosted_model_id(req.model_id)),
        )
    elif engine.pipe is None:
        raise ValueError(
            "No model loaded yet. Select a local model, a Free Hosted model (no sign-up), "
            "or open Get Models to download one."
        )

    with engine._lock:
        engine._cancel_event.clear()
        engine.generating = True

        if deps.builtin_facade_cls is not None and isinstance(engine.pipe, deps.builtin_facade_cls):
            _run_builtin_generation(engine, req, emit, deps)
            return

        if isinstance(engine.pipe, deps.hosted_facade_cls):
            _run_hosted_generation(engine, req, emit, deps)
            return

        if isinstance(engine.pipe, deps.native_facade_cls) or isinstance(engine.pipe, LocalPipelineFacade):
            _run_native_or_external_generation(engine, req, emit, deps)
            return

        _run_diffusers_generation(engine, req, emit, deps)
