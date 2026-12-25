"""Streaming generation orchestration for native, external, and Diffusers pipelines."""
from __future__ import annotations

import random
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from engine_presets import GenerateRequest, STYLE_LENSES, _get_call_params
from engine_preview import _normalize_video_frames
from logging_utils import log_warning
from xray import SpatialAttentionCapture


class _GenerationCancelled(Exception):
    """Internal exception raised inside scheduler.step to stop any pipeline immediately."""


def _make_seeds(seed: int, batch_size: int) -> list[int]:
    if seed >= 0:
        return [int(seed) + i for i in range(batch_size)]
    rng_seed = random.SystemRandom()
    return [rng_seed.randint(0, 2**31 - 1) for _ in range(batch_size)]


def _emit_run_start(
    emit: Callable[[dict[str, Any]], None],
    req: GenerateRequest,
    *,
    display_prompt: str,
    grid: int,
    batch_size: int,
    steps: int,
    width: int,
    height: int,
    is_video: bool,
    num_frames: int,
    seeds: list[int],
    labels: list[str],
    model_id: str | None,
) -> None:
    emit(
        {
            "type": "run_start",
            "run_id": req.run_id,
            "prompt": display_prompt,
            "grid": grid,
            "batch_size": batch_size,
            "total_steps": steps,
            "width": width,
            "height": height,
            "is_video": is_video,
            "num_frames": num_frames,
            "fps": int(req.fps),
            "seeds": seeds,
            "labels": labels,
            "model_id": model_id,
            "decoder": req.preview_decoder,
            "stage": req.preview_stage,
        }
    )


def _emit_step_event(
    emit: Callable[[dict[str, Any]], None],
    run_id: str,
    *,
    step: int,
    total_steps: int,
    stage: str,
    decoder: str,
    elapsed_ms: int,
    step_ms: int,
    is_video: bool,
    payload: Any,
    fps: int | None = None,
) -> None:
    ev: dict[str, Any] = {
        "type": "step",
        "run_id": run_id,
        "step": step,
        "total_steps": total_steps,
        "stage": stage,
        "decoder": decoder,
        "elapsed_ms": elapsed_ms,
        "step_ms": step_ms,
        "is_video": is_video,
    }
    if fps is not None:
        ev["fps"] = fps
    ev["pil_videos" if is_video else "pil_images"] = payload
    emit(ev)


def _emit_complete(
    emit: Callable[[dict[str, Any]], None],
    req: GenerateRequest,
    *,
    total_steps: int,
    elapsed_ms: int,
    seeds: list[int],
    labels: list[str],
    stage: str,
    is_video: bool,
    token_maps: list[dict[str, Any]] | None,
) -> None:
    payload: dict[str, Any] = {
        "type": "run_complete",
        "run_id": req.run_id,
        "total_steps": total_steps,
        "elapsed_ms": elapsed_ms,
        "seeds": seeds,
        "labels": labels,
        "stage": stage,
        "is_video": is_video,
        "fps": int(req.fps),
    }
    if token_maps is not None:
        payload["token_maps"] = token_maps
    emit(payload)


def _emit_early_error(engine: Any, emit: Callable[[dict[str, Any]], None], run_id: str, exc: Exception) -> None:
    engine.generating = False
    emit({"type": "error", "run_id": run_id, "message": str(exc)})
    emit({"type": "status", "message": engine.status_message, "status": engine.get_status()})


def run_native_or_external_stream(
    engine: Any,
    req: GenerateRequest,
    emit: Callable[[dict[str, Any]], None],
    *,
    is_native: bool,
    run_native_stream_fn: Callable[..., tuple[list[Any], int]],
) -> None:
    grid = max(1, min(8, int(req.grid)))
    batch_size = grid * grid
    steps = max(1, min(80, int(req.steps)))
    default_sz = int(engine.capabilities.get("default_size", 768))
    width = max(256, min(2048, (int(req.width or default_sz) // 16) * 16))
    height = max(256, min(2048, (int(req.height or default_sz) // 16) * 16))
    seeds = _make_seeds(req.seed, batch_size)

    has_image = req.input_image_pil is not None
    base_prompt = req.prompt.strip()
    display_prompt = base_prompt or "(image input)"

    try:
        if not base_prompt and not has_image:
            raise ValueError("Enter a word, prompt, or input image to visualize.")
        if batch_size > 1 and req.variation_mode == "lenses" and base_prompt:
            lenses = STYLE_LENSES[:batch_size]
            prompts = [tpl.format(prompt=base_prompt) for _, tpl in lenses]
            labels = [name for name, _ in lenses]
        else:
            prompts = [base_prompt] * batch_size
            labels = [f"Seed {s}" for s in seeds]
        input_pil = req.input_image_pil.convert("RGB") if req.input_image_pil is not None else None
        mask_pil = req.mask_image_pil.convert("L") if req.mask_image_pil is not None else None
    except Exception as exc:
        _emit_early_error(engine, emit, req.run_id, exc)
        return

    engine.status_message = f"Visualizing “{display_prompt[:48]}”..."
    t_start = time.perf_counter()
    is_native_video = bool(getattr(engine.pipe, "is_video_model", False))
    _emit_run_start(
        emit, req, display_prompt=display_prompt, grid=grid, batch_size=batch_size, steps=steps,
        width=width, height=height, is_video=is_native_video, num_frames=int(req.num_frames),
        seeds=seeds, labels=labels, model_id=engine.model_id,
    )

    prev_lora_enabled = engine.sculptor.lora_enabled
    prev_dampen_enabled = engine.sculptor.dampen_enabled
    if req.bypass_sculptor:
        engine.sculptor.lora_enabled = False
        engine.sculptor.dampen_enabled = False
    engine.sculptor.attach(engine.pipe)

    try:
        token_maps: list[dict[str, Any]] | None = None
        if is_native:
            stream_fn = run_native_stream_fn
        else:
            from ext_backend import run_external_stream

            stream_fn = run_external_stream

        stream_args = (
            engine.pipe, engine.capabilities, req, prompts, labels, seeds,
            width, height, input_pil, mask_pil, engine._cancel_event, emit,
        )
        if req.capture_spatial_attn and base_prompt:
            with SpatialAttentionCapture(engine.pipe, base_prompt, batch_size=batch_size) as spatial_cap:
                final_pils, total_actual = stream_fn(*stream_args)
                token_maps = spatial_cap.build_token_maps()
        else:
            final_pils, total_actual = stream_fn(*stream_args)

        if engine._cancel_event.is_set():
            emit({"type": "cancelled", "run_id": req.run_id, "elapsed_ms": int((time.perf_counter() - t_start) * 1000)})
            return

        elapsed_ms = int((time.perf_counter() - t_start) * 1000)
        if is_native_video:
            engine._last_run_videos[req.run_id] = final_pils
            if len(engine._last_run_videos) > 4:
                del engine._last_run_videos[next(iter(engine._last_run_videos))]
        _emit_step_event(
            emit, req.run_id, step=total_actual, total_steps=total_actual, stage="final",
            decoder="vae", elapsed_ms=elapsed_ms, step_ms=0, is_video=is_native_video, payload=final_pils,
        )
        _emit_complete(
            emit, req, total_steps=total_actual, elapsed_ms=elapsed_ms, seeds=seeds,
            labels=labels, stage=req.preview_stage, is_video=is_native_video, token_maps=token_maps,
        )
    except Exception as exc:
        if (
            isinstance(exc, _GenerationCancelled)
            or exc.__class__.__name__ == "InterruptProcessingException"
            or engine._cancel_event.is_set()
        ):
            emit({"type": "cancelled", "run_id": req.run_id, "elapsed_ms": int((time.perf_counter() - t_start) * 1000)})
        else:
            emit({"type": "error", "run_id": req.run_id, "message": str(exc)})
    finally:
        if req.bypass_sculptor:
            engine.sculptor.lora_enabled = prev_lora_enabled
            engine.sculptor.dampen_enabled = prev_dampen_enabled
            engine.sculptor.attach(engine.pipe)
        engine.generating = False
        model_label = Path(engine.model_id).name if engine.model_id else "Local"
        engine.status_message = f"Ready — {model_label} ({engine.capabilities.get('arch', 'Local')})"
        emit({"type": "status", "message": engine.status_message, "status": engine.get_status()})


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
        if not req.prompt.strip() and not has_image and not has_control:
            raise ValueError("Enter a word, prompt, or input image to visualize.")
        base_prompt = req.prompt.strip()
        per_prompt_key = (
            "num_videos_per_prompt"
            if "num_videos_per_prompt" in params
            else ("num_images_per_prompt" if "num_images_per_prompt" in params else None)
        )
        use_single_prompt_batch = batch_size > 1 and req.variation_mode != "lenses" and per_prompt_key is not None
        want_neg = "negative_prompt" in params and req.negative_prompt.strip() and float(req.guidance_scale) > 1.0
        if batch_size > 1 and req.variation_mode == "lenses" and base_prompt:
            lenses = STYLE_LENSES[:batch_size]
            call_kwargs["prompt"] = [tpl.format(prompt=base_prompt) for _, tpl in lenses]
            labels = [name for name, _ in lenses]
            if want_neg:
                call_kwargs["negative_prompt"] = [req.negative_prompt] * batch_size
        elif use_single_prompt_batch and per_prompt_key is not None:
            labels = [f"Seed {s}" for s in seeds]
            call_kwargs["prompt"] = base_prompt
            call_kwargs[per_prompt_key] = batch_size
            if want_neg:
                call_kwargs["negative_prompt"] = req.negative_prompt
        else:
            labels = [f"Seed {s}" for s in seeds]
            call_kwargs["prompt"] = [base_prompt] * batch_size if batch_size > 1 else base_prompt
            if want_neg:
                call_kwargs["negative_prompt"] = (
                    [req.negative_prompt] * batch_size if batch_size > 1 else req.negative_prompt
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

    if "num_frames" in params:
        call_kwargs["num_frames"] = max(5, ((int(req.num_frames) - 1) // 4) * 4 + 1)
    if "num_inference_steps" in params:
        call_kwargs["num_inference_steps"] = steps
    if "guidance_scale" in params:
        call_kwargs["guidance_scale"] = float(req.guidance_scale)
    if "width" in params and "height" in params:
        call_kwargs["width"], call_kwargs["height"] = width, height
    if "generator" in params:
        generators = [torch.Generator(device="cpu").manual_seed(s) for s in seeds]
        call_kwargs["generator"] = generators if batch_size > 1 else generators[0]

    if isinstance(req.extra_kwargs, dict):
        for k, v in req.extra_kwargs.items():
            if k in params and k not in call_kwargs:
                call_kwargs[k] = v

    return call_kwargs, labels, display_prompt, width, height


def run_diffusers_stream(
    engine: Any,
    req: GenerateRequest,
    emit: Callable[[dict[str, Any]], None],
) -> None:
    has_image = req.input_image_pil is not None
    has_mask = req.mask_image_pil is not None
    has_control = req.control_image_pil is not None

    try:
        active_pipe = engine._get_active_pipeline(has_image=has_image, has_mask=has_mask)
    except Exception as exc:
        _emit_early_error(engine, emit, req.run_id, exc)
        return

    params = _get_call_params(active_pipe)
    try:
        active_pipe._interrupt = False
    except Exception:
        pass

    is_video = bool("num_frames" in params or engine.capabilities.get("is_video", False))
    grid = max(1, min(8, int(req.grid)))
    batch_size = grid * grid
    steps = max(1, min(80, int(req.steps)))
    default_sz = engine.capabilities.get("default_size", 512)
    align, max_dim = (32, 1280) if is_video else (64, 1024)
    width = max(128, min(max_dim, (int(req.width or default_sz) // align) * align))
    height = max(128, min(max_dim, (int(req.height or default_sz) // align) * align))
    seeds = _make_seeds(req.seed, batch_size)

    try:
        call_kwargs, labels, display_prompt, width, height = _build_diffusers_call_kwargs(
            engine, active_pipe, params, req, has_image=has_image, has_mask=has_mask,
            has_control=has_control, batch_size=batch_size, steps=steps, width=width, height=height, seeds=seeds,
        )
    except Exception as exc:
        _emit_early_error(engine, emit, req.run_id, exc)
        return

    engine.status_message = f"Visualizing “{display_prompt[:48]}”..."
    engine._apply_scheduler(active_pipe, req.scheduler)

    denoiser = getattr(active_pipe, "transformer", None) or getattr(active_pipe, "unet", None)
    t_start = time.perf_counter()
    last_step_t = t_start
    step_state = {"count": 0, "stage": req.preview_stage, "step0_done": False}

    _emit_run_start(
        emit, req, display_prompt=display_prompt, grid=grid, batch_size=batch_size, steps=steps,
        width=width, height=height, is_video=is_video, num_frames=call_kwargs.get("num_frames", int(req.num_frames)),
        seeds=seeds, labels=labels, model_id=engine.model_id,
    )

    hook_handle = None

    def capture_step0(_module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        if step_state["step0_done"]:
            return
        step_state["step0_done"] = True
        try:
            sample = args[0] if args and isinstance(args[0], torch.Tensor) else None
            if sample is None:
                for key in ("hidden_states", "sample", "x"):
                    val = kwargs.get(key)
                    if isinstance(val, torch.Tensor):
                        sample = val
                        break
            if sample is not None and sample.ndim in (3, 4, 5):
                init_latents = sample[:batch_size].detach()
                ts0 = getattr(active_pipe.scheduler, "timesteps", None)
                actual_total = len(ts0) if ts0 is not None and len(ts0) > 0 else steps
                is_vid_lat = init_latents.ndim == 5
                decoded = (
                    engine._decode_video_preview(active_pipe, init_latents, req.preview_decoder, width, height)
                    if is_vid_lat
                    else engine._decode_preview(active_pipe, init_latents, req.preview_decoder, width, height)
                )
                _emit_step_event(
                    emit, req.run_id, step=0, total_steps=actual_total, stage="noise",
                    decoder=req.preview_decoder, elapsed_ms=int((time.perf_counter() - t_start) * 1000),
                    step_ms=0, is_video=is_vid_lat, payload=decoded,
                )
        except Exception:
            log_warning("preview failed")

    if denoiser is not None:
        hook_handle = denoiser.register_forward_pre_hook(capture_step0, with_kwargs=True)

    scheduler = active_pipe.scheduler
    orig_scheduler_step = scheduler.step

    def wrapped_scheduler_step(*s_args: Any, **s_kwargs: Any) -> Any:
        nonlocal last_step_t
        if engine._cancel_event.is_set():
            raise _GenerationCancelled()

        model_output = s_args[0] if len(s_args) > 0 else s_kwargs.get("model_output")
        timestep = s_args[1] if len(s_args) > 1 else s_kwargs.get("timestep")
        sample = s_args[2] if len(s_args) > 2 else s_kwargs.get("sample")

        flow_x0: torch.Tensor | None = None
        pred_type = str(getattr(getattr(scheduler, "config", None), "prediction_type", "")).lower()
        is_flow_sched = "flowmatch" in scheduler.__class__.__name__.lower() or "flow" in pred_type
        if (
            req.preview_stage == "x0"
            and is_flow_sched
            and isinstance(model_output, torch.Tensor)
            and isinstance(sample, torch.Tensor)
            and hasattr(scheduler, "sigmas")
        ):
            try:
                if getattr(scheduler, "step_index", None) is None and hasattr(scheduler, "_init_step_index"):
                    scheduler._init_step_index(timestep)
                sig_idx = getattr(scheduler, "step_index", None)
                if sig_idx is not None and sig_idx < len(scheduler.sigmas):
                    flow_x0 = (sample.float() - scheduler.sigmas[sig_idx] * model_output.float()).detach()
            except Exception:
                flow_x0 = None

        want_tuple = s_kwargs.get("return_dict", True) is False
        call_s_kwargs = dict(s_kwargs)
        call_s_kwargs["return_dict"] = True
        try:
            out = orig_scheduler_step(*s_args, **call_s_kwargs)
            prev_sample = out.prev_sample
            pred_x0 = getattr(out, "pred_original_sample", None)
            ret_val = (prev_sample,) if want_tuple else out
        except TypeError:
            out = orig_scheduler_step(*s_args, **s_kwargs)
            prev_sample = out[0] if isinstance(out, tuple) else out.prev_sample
            pred_x0 = None if isinstance(out, tuple) else getattr(out, "pred_original_sample", None)
            ret_val = out

        if engine._cancel_event.is_set():
            raise _GenerationCancelled()

        step_state["count"] += 1
        step_num = step_state["count"]
        ts = getattr(scheduler, "timesteps", None)
        total_actual = len(ts) if ts is not None and len(ts) > 0 else steps

        if step_num < total_actual and isinstance(prev_sample, torch.Tensor):
            chosen_x0 = pred_x0 if pred_x0 is not None else flow_x0
            use_x0 = req.preview_stage == "x0" and isinstance(chosen_x0, torch.Tensor)
            target = (chosen_x0 if use_x0 else prev_sample)[:batch_size].detach()
            actual_stage = "x0" if use_x0 else "xt"
            step_state["stage"] = actual_stage
            try:
                is_vid_lat = target.ndim == 5
                decoded = (
                    engine._decode_video_preview(active_pipe, target, req.preview_decoder, width, height)
                    if is_vid_lat
                    else engine._decode_preview(active_pipe, target, req.preview_decoder, width, height)
                )
                now = time.perf_counter()
                step_ms = int((now - last_step_t) * 1000)
                last_step_t = now
                _emit_step_event(
                    emit, req.run_id, step=step_num, total_steps=total_actual, stage=actual_stage,
                    decoder=req.preview_decoder, elapsed_ms=int((now - t_start) * 1000),
                    step_ms=step_ms, is_video=is_vid_lat, payload=decoded,
                )
            except Exception:
                log_warning("preview decode failed")
            if req.step_delay_ms > 0:
                time.sleep(min(2.0, req.step_delay_ms / 1000.0))

        return ret_val

    scheduler.step = wrapped_scheduler_step

    prev_lora_enabled = engine.sculptor.lora_enabled
    prev_dampen_enabled = engine.sculptor.dampen_enabled
    if req.bypass_sculptor:
        engine.sculptor.lora_enabled = False
        engine.sculptor.dampen_enabled = False
    engine.sculptor.attach(active_pipe)

    try:
        token_maps: list[dict[str, Any]] | None = None
        if req.capture_spatial_attn and req.prompt.strip():
            with SpatialAttentionCapture(active_pipe, req.prompt.strip(), batch_size=batch_size) as spatial_cap:
                result = active_pipe(**call_kwargs)
                token_maps = spatial_cap.build_token_maps()
        else:
            result = active_pipe(**call_kwargs)

        if engine._cancel_event.is_set():
            emit({"type": "cancelled", "run_id": req.run_id, "elapsed_ms": int((time.perf_counter() - t_start) * 1000)})
            return

        now = time.perf_counter()
        step_ms = int((now - last_step_t) * 1000)
        ts = getattr(scheduler, "timesteps", None)
        total_actual = len(ts) if ts is not None and len(ts) > 0 else steps
        has_video_frames = hasattr(result, "frames") and result.frames is not None

        if has_video_frames:
            final_payload: Any = _normalize_video_frames(result.frames)
            engine._last_run_videos[req.run_id] = final_payload
            if len(engine._last_run_videos) > 3:
                del engine._last_run_videos[next(iter(engine._last_run_videos))]
        else:
            final_payload = list(result.images)

        _emit_step_event(
            emit, req.run_id, step=total_actual, total_steps=total_actual, stage="final",
            decoder="vae", elapsed_ms=int((now - t_start) * 1000), step_ms=step_ms,
            is_video=has_video_frames, payload=final_payload, fps=int(req.fps) if has_video_frames else None,
        )
        _emit_complete(
            emit, req, total_steps=total_actual, elapsed_ms=int((now - t_start) * 1000), seeds=seeds,
            labels=labels, stage=step_state["stage"], is_video=has_video_frames, token_maps=token_maps,
        )
    except _GenerationCancelled:
        emit({"type": "cancelled", "run_id": req.run_id, "elapsed_ms": int((time.perf_counter() - t_start) * 1000)})
    except Exception as exc:
        emit({"type": "error", "run_id": req.run_id, "message": str(exc)})
    finally:
        if req.bypass_sculptor:
            engine.sculptor.lora_enabled = prev_lora_enabled
            engine.sculptor.dampen_enabled = prev_dampen_enabled
            engine.sculptor.attach(active_pipe)
        if hook_handle is not None:
            hook_handle.remove()
        scheduler.step = orig_scheduler_step
        engine.generating = False
        offload_note = f" [{engine.active_offload}]" if engine.active_offload != "gpu" else ""
        engine.status_message = f"Ready — {engine.model_id} ({engine.capabilities.get('arch', 'UNet')}{offload_note})"
        emit({"type": "status", "message": engine.status_message, "status": engine.get_status()})


__all__ = ["_GenerationCancelled", "run_diffusers_stream", "run_native_or_external_stream"]
