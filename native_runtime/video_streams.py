"""Native pure-PyTorch image and video streaming loops (Cosmos Image, Cosmos Video2World, Wan 2.2 TI2V)."""
from __future__ import annotations

import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from PIL import Image

from resource_guard import ResourceGuard, apply_safe_vram_ceiling, protect_host_from_oom

from .cosmos_video import CosmosPredict2VideoDiT, sample_cosmos_video_streaming
from .presenters import (
    _AsyncFramePresenter,
    _AsyncVideoFramePresenter,
    _vae_tensor_to_pils,
    _vae_tensor_to_uint8_gpu,
    _vae_video_to_pils,
)
from .sampler import CancelledError, sample_flow_streaming
from .wan22_dit import Wan22TI2VDiT, sample_wan22_video_streaming
from .wan22_vae import latent_video_to_rgb_48ch_u8_gpu
from .wan_vae import latent_to_rgb_pils

if TYPE_CHECKING:
    from .backend import NativeLocalPipelineFacade


def _encode_prompts_cpu(
    facade: NativeLocalPipelineFacade, prompts: list[str], negative_prompt: str, batch_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    if len(set(prompts)) == 1:
        pos_cpu = facade.encode_prompt_cached(prompts[0]).repeat(batch_size, 1, 1)
    else:
        pos_cpu = torch.cat([facade.encode_prompt_cached(p) for p in prompts], dim=0)
    neg_cpu = facade.encode_prompt_cached(negative_prompt.strip()).repeat(batch_size, 1, 1)
    return pos_cpu, neg_cpu


def _encode_input_latent(
    facade: NativeLocalPipelineFacade, input_pil: Image.Image, width: int, height: int, batch_size: int
) -> torch.Tensor:
    facade._move_only("vae")
    arr = np.asarray(input_pil.resize((width, height), Image.Resampling.LANCZOS), dtype=np.float32) / 127.5 - 1.0
    img_t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).unsqueeze(2).to(device=facade.device, dtype=facade.dtype)
    with torch.inference_mode():
        enc = facade.vae.encode(img_t).float()
        return facade.latent_fmt.process_in(enc).repeat(batch_size, 1, 1, 1, 1).cpu()


def _finalize_video_decode(
    facade: NativeLocalPipelineFacade, final_lat_in: torch.Tensor, presenter: _AsyncVideoFramePresenter
) -> list[list[Image.Image]]:
    """Offload DiT before final 3D Causal VAE decode so video decode has maximum VRAM headroom."""
    try:
        final_lat_out = facade.latent_fmt.process_out(final_lat_in).detach().cpu()
        if facade.device.type == "cuda":
            facade.dit.to("cpu")
            torch.cuda.empty_cache()
        facade._move_only("vae")
        with torch.inference_mode():
            dec = facade.vae.decode(final_lat_out.to(device=facade.device, dtype=facade.dtype))
        final_videos = _vae_video_to_pils(dec)
        del dec, final_lat_out
        if facade.device.type == "cuda":
            if hasattr(facade.vae, "to"):
                facade.vae.to("cpu")
            torch.cuda.empty_cache()
    except Exception:
        presenter.flush(drop_pending=True)
        raise
    presenter.flush()
    return final_videos


def run_native_stream(
    facade: NativeLocalPipelineFacade,
    caps: dict[str, Any],
    req: Any,
    prompts: list[str],
    labels: list[str],
    seeds: list[int],
    width: int,
    height: int,
    input_pil: Image.Image | None,
    mask_pil: Image.Image | None,
    cancel_event: Any,
    emit: Callable[[dict[str, Any]], None],
    *,
    protect_host_from_oom_fn: Callable[..., Any] = protect_host_from_oom,
    apply_safe_vram_ceiling_fn: Callable[..., Any] = apply_safe_vram_ceiling,
    resource_guard_cls: type[ResourceGuard] = ResourceGuard,
    sample_flow_streaming_fn: Callable[..., torch.Tensor] = sample_flow_streaming,
    sample_cosmos_video_streaming_fn: Callable[..., torch.Tensor] = sample_cosmos_video_streaming,
    sample_wan22_video_streaming_fn: Callable[..., torch.Tensor] = sample_wan22_video_streaming,
) -> tuple[list[Any], int]:
    """Run pure-PyTorch Cosmos Image, Cosmos-Predict2 Video2World, or Wan 2.2 TI2V-5B with live streaming."""
    if facade.is_wan22_video:
        return _run_wan22_video_stream(
            facade, caps, req, prompts, labels, seeds, width, height, input_pil, cancel_event, emit,
            protect_host_from_oom_fn=protect_host_from_oom_fn,
            apply_safe_vram_ceiling_fn=apply_safe_vram_ceiling_fn,
            resource_guard_cls=resource_guard_cls,
            sample_wan22_video_streaming_fn=sample_wan22_video_streaming_fn,
        )
    if facade.is_video_model:
        return _run_cosmos_video_stream(
            facade, caps, req, prompts, labels, seeds, width, height, input_pil, cancel_event, emit,
            protect_host_from_oom_fn=protect_host_from_oom_fn,
            apply_safe_vram_ceiling_fn=apply_safe_vram_ceiling_fn,
            resource_guard_cls=resource_guard_cls,
            sample_cosmos_video_streaming_fn=sample_cosmos_video_streaming_fn,
        )
    width = max(256, (width // 16) * 16)
    height = max(256, (height // 16) * 16)
    steps = max(1, min(80, int(req.steps)))
    cfg = float(req.guidance_scale)
    batch_size = len(seeds)
    sampler_name = str(getattr(req, "scheduler", "euler") or "euler")
    if sampler_name == "default":
        sampler_name = "euler"

    use_half_step = bool(getattr(req, "half_step_cfg", True))
    use_teacache = bool(getattr(req, "teacache", False))
    liteca_mode = str(getattr(req, "liteca_mode", "balanced") or "balanced")
    if liteca_mode == "off":
        use_teacache = False
    use_crisp_stages = bool(getattr(req, "crisp_stages", True)) and batch_size <= 4

    t_start = time.perf_counter()
    last_emit_t = t_start

    pos_cpu, neg_cpu = _encode_prompts_cpu(facade, prompts, req.negative_prompt, batch_size)

    base_latent_in: torch.Tensor | None = None
    denoise_strength = 1.0
    if input_pil is not None:
        base_latent_in = _encode_input_latent(facade, input_pil, width, height, batch_size)
        denoise_strength = max(0.05, min(1.0, float(req.strength)))

    if facade.device.type == "cuda" and facade._module_on_gpu(facade.text_encoder):
        facade.text_encoder.to("cpu")
        torch.cuda.empty_cache()
    facade._move_only("dit")
    has_tae = facade.tae is not None
    if use_crisp_stages and not has_tae:
        facade._move_only("vae")
    cond_pos = pos_cpu.to(device=facade.device, dtype=facade.dtype)
    cond_neg = neg_cpu.to(device=facade.device, dtype=facade.dtype)
    presenter = _AsyncFramePresenter(emit)

    def _emit_preview(lat_tensor: torch.Tensor, step_num: float, stage_label: str, cw: int, ch: int) -> None:
        nonlocal last_emit_t
        if cancel_event.is_set():
            return
        if use_crisp_stages and has_tae and step_num > 0:
            with torch.inference_mode():
                u8_gpu = facade.tae.decode_to_uint8_gpu(lat_tensor.detach().to(device=facade.device, dtype=facade.dtype))
            now = time.perf_counter()
            step_ms = int((now - last_emit_t) * 1000)
            last_emit_t = now
            presenter.submit_gpu_uint8(
                u8_gpu,
                {
                    "type": "step", "run_id": req.run_id, "step": step_num, "total_steps": steps,
                    "stage": stage_label, "decoder": "taew21", "elapsed_ms": int((now - t_start) * 1000),
                    "step_ms": step_ms, "is_video": False,
                },
            )
            return

        pils = latent_to_rgb_pils(lat_tensor, cw, ch, max_preview_side=256)
        now = time.perf_counter()
        step_ms = int((now - last_emit_t) * 1000)
        last_emit_t = now
        presenter.submit_pils(
            pils,
            {
                "type": "step", "run_id": req.run_id, "step": step_num, "total_steps": steps,
                "stage": stage_label, "decoder": "latent_rgb", "elapsed_ms": int((now - t_start) * 1000),
                "step_ms": step_ms, "is_video": False,
            },
        )

    def _emit_crisp_stage(lat_tensor: torch.Tensor, step_num: float, stage_label: str, cw: int, ch: int) -> None:
        """Ultra-fast live neural decode: TAEW2.1 (6-48ms) when present, else 2D WanVAE (63-150ms)!"""
        nonlocal last_emit_t
        if cancel_event.is_set():
            return
        if has_tae:
            with torch.inference_mode():
                u8_gpu = facade.tae.decode_to_uint8_gpu(lat_tensor.detach().to(device=facade.device, dtype=facade.dtype))
            dec_name = "taew21"
        else:
            facade._move_only("vae")
            with torch.inference_mode():
                z_out = facade.latent_fmt.process_out(lat_tensor.detach()).to(device=facade.device, dtype=facade.dtype)
                dec = facade.vae.decode_2d(z_out.squeeze(2) if z_out.ndim == 5 else z_out)
                u8_gpu = _vae_tensor_to_uint8_gpu(dec)
            facade._move_only("dit")
            dec_name = "vae"
        now = time.perf_counter()
        step_ms = int((now - last_emit_t) * 1000)
        last_emit_t = now
        presenter.submit_gpu_uint8(
            u8_gpu,
            {
                "type": "step", "run_id": req.run_id, "step": step_num, "total_steps": steps,
                "stage": stage_label, "decoder": dec_name, "elapsed_ms": int((now - t_start) * 1000),
                "step_ms": step_ms, "is_video": False,
            },
        )

    try:
        final_lat_in = sample_flow_streaming_fn(
            dit=facade.dit, cond_pos=cond_pos, cond_neg=cond_neg, seeds=seeds, width=width, height=height,
            steps=steps, cfg=cfg, sampler_name=sampler_name, half_step_cfg=use_half_step,
            preview_stage=req.preview_stage, step_delay_ms=req.step_delay_ms, device=facade.device,
            dtype=facade.dtype, cancel_event=cancel_event, emit_preview=_emit_preview,
            emit_crisp_stage=(_emit_crisp_stage if use_crisp_stages else None),
            has_fast_tae=(use_crisp_stages and has_tae), use_teacache=use_teacache, liteca_mode=liteca_mode,
            base_latent_in=base_latent_in, denoise_strength=denoise_strength, shift=3.0, multiplier=1.0,
        )
    except CancelledError:
        presenter.flush()
        return [], 0

    if cancel_event.is_set():
        presenter.flush()
        return [], 0

    final_lat_out = facade.latent_fmt.process_out(final_lat_in).detach()
    del cond_pos, cond_neg, final_lat_in
    facade._move_only("vae")
    with torch.inference_mode():
        dec = facade.vae.decode_2d(final_lat_out.squeeze(2).to(device=facade.device, dtype=facade.dtype))
    final_pils = _vae_tensor_to_pils(dec)
    presenter.flush()
    return final_pils, steps


def _run_cosmos_video_stream(
    facade: NativeLocalPipelineFacade,
    caps: dict[str, Any],
    req: Any,
    prompts: list[str],
    labels: list[str],
    seeds: list[int],
    width: int,
    height: int,
    input_pil: Image.Image | None,
    cancel_event: Any,
    emit: Callable[[dict[str, Any]], None],
    *,
    protect_host_from_oom_fn: Callable[..., Any] = protect_host_from_oom,
    apply_safe_vram_ceiling_fn: Callable[..., Any] = apply_safe_vram_ceiling,
    resource_guard_cls: type[ResourceGuard] = ResourceGuard,
    sample_cosmos_video_streaming_fn: Callable[..., torch.Tensor] = sample_cosmos_video_streaming,
) -> tuple[list[list[Image.Image]], int]:
    """
    Standalone pure-PyTorch Cosmos-Predict2 2B Video2World streaming loop:
      - Runs OldT5-XXL on CPU RAM (0 GB VRAM overlap!)
      - Supports both Image-to-Video (locks frame 0 from input_pil) and Text-to-Video
      - Streams ALL frames live via TAEW2.1 multi-frame video decoder (~40-90 ms!)
      - Decodes final crisp 5D clip through 3D Causal WanVAE
    """
    width = max(256, (width // 16) * 16)
    height = max(256, (height // 16) * 16)
    steps = max(1, min(80, int(req.steps)))
    num_frames = max(5, min(41, int(getattr(req, "num_frames", 17))))

    use_teacache_preflight = (
        bool(getattr(req, "teacache", False))
        and str(getattr(req, "liteca_mode", "balanced") or "balanced").lower() != "off"
    )

    protect_host_from_oom_fn()
    if facade.device.type == "cuda":
        apply_safe_vram_ceiling_fn(0.75, reserve_gb=2.5)
        dec_guard = resource_guard_cls().check_preflight(
            "video_gen", model_loaded=True, width=width, height=height,
            num_frames=num_frames, is_video=True, use_liteca=use_teacache_preflight,
        )
        if not dec_guard.allowed:
            raise RuntimeError(f"{dec_guard.reason} {dec_guard.suggestion}".strip())
    cfg = float(req.guidance_scale)
    batch_size = len(seeds)
    use_half_step = bool(getattr(req, "half_step_cfg", True))
    use_teacache = bool(getattr(req, "teacache", False))
    liteca_mode = str(getattr(req, "liteca_mode", "balanced") or "balanced")
    if liteca_mode == "off":
        use_teacache = False

    t_start = time.perf_counter()
    last_emit_t = t_start

    pos_cpu, neg_cpu = _encode_prompts_cpu(facade, prompts, req.negative_prompt, batch_size)
    cond_frame0_lat_in = _encode_input_latent(facade, input_pil, width, height, batch_size) if input_pil is not None else None

    facade._move_only("dit")
    cond_pos = pos_cpu.to(device=facade.device, dtype=facade.dtype)
    cond_neg = neg_cpu.to(device=facade.device, dtype=facade.dtype)
    has_tae = facade.tae is not None
    presenter = _AsyncVideoFramePresenter(emit, cancel_event=cancel_event)

    def _emit_video_preview(lat_5d: torch.Tensor, step_num: float, stage_label: str, cw: int, ch: int) -> None:
        nonlocal last_emit_t
        if cancel_event.is_set():
            return
        if has_tae and step_num > 0:
            assert facade.tae is not None
            with torch.inference_mode():
                u8_gpu = facade.tae.decode_video_to_uint8_gpu(lat_5d.detach().to(device=facade.device, dtype=facade.dtype))
            now = time.perf_counter()
            step_ms = int((now - last_emit_t) * 1000)
            last_emit_t = now
            presenter.submit_gpu_uint8(
                u8_gpu,
                {
                    "type": "step", "run_id": req.run_id, "step": step_num, "total_steps": steps,
                    "stage": stage_label, "decoder": "taew21", "elapsed_ms": int((now - t_start) * 1000),
                    "step_ms": step_ms, "is_video": True,
                },
            )
            return

        t_l = lat_5d.shape[2]
        per_t = [latent_to_rgb_pils(lat_5d[:, :, ti : ti + 1], cw, ch, max_preview_side=256) for ti in range(t_l)]
        vids = [[per_t[ti][bi] for ti in range(t_l)] for bi in range(batch_size)]
        now = time.perf_counter()
        step_ms = int((now - last_emit_t) * 1000)
        last_emit_t = now
        presenter.submit_pil_videos(
            vids,
            {
                "type": "step", "run_id": req.run_id, "step": step_num, "total_steps": steps,
                "stage": stage_label, "decoder": "latent_rgb", "elapsed_ms": int((now - t_start) * 1000),
                "step_ms": step_ms, "is_video": True, "pil_videos": vids,
            },
        )

    try:
        assert isinstance(facade.dit, CosmosPredict2VideoDiT)
        final_lat_in = sample_cosmos_video_streaming_fn(
            dit=facade.dit, cond_pos=cond_pos, cond_neg=cond_neg, seeds=seeds, width=width, height=height,
            num_frames=num_frames, steps=steps, cfg=cfg, half_step_cfg=use_half_step, use_teacache=use_teacache,
            liteca_mode=liteca_mode, device=facade.device, dtype=facade.dtype, cancel_event=cancel_event,
            emit_video_preview=_emit_video_preview, cond_frame0_lat_in=cond_frame0_lat_in,
            sampler_name=str(getattr(req, "scheduler", "res_multistep") or "res_multistep"),
        )
    except CancelledError:
        presenter.flush(drop_pending=True)
        return [], 0
    except Exception:
        presenter.flush(drop_pending=True)
        raise

    if cancel_event.is_set():
        presenter.flush(drop_pending=True)
        return [], 0

    del cond_pos, cond_neg
    final_videos = _finalize_video_decode(facade, final_lat_in, presenter)
    return final_videos, steps


def _run_wan22_video_stream(
    facade: NativeLocalPipelineFacade,
    caps: dict[str, Any],
    req: Any,
    prompts: list[str],
    labels: list[str],
    seeds: list[int],
    width: int,
    height: int,
    input_pil: Image.Image | None,
    cancel_event: Any,
    emit: Callable[[dict[str, Any]], None],
    *,
    protect_host_from_oom_fn: Callable[..., Any] = protect_host_from_oom,
    apply_safe_vram_ceiling_fn: Callable[..., Any] = apply_safe_vram_ceiling,
    resource_guard_cls: type[ResourceGuard] = ResourceGuard,
    sample_wan22_video_streaming_fn: Callable[..., torch.Tensor] = sample_wan22_video_streaming,
) -> tuple[list[list[Image.Image]], int]:
    """
    Standalone pure-PyTorch Wan 2.2 TI2V-5B streaming loop:
      - Runs UMT5-XXL on CPU RAM (0 GB VRAM overlap!)
      - Supports both Image-to-Video (locks clean frame 0 + t=0) and Text-to-Video
      - Streams ALL latent frames live via true-color 48-channel Wan 2.2 RGB projection
      - Offloads DiT before final 3D Causal 48-channel Wan 2.2 VAE decode
    """
    width = max(256, (int(width) // 32) * 32)
    height = max(256, (int(height) // 32) * 32)
    steps = max(1, min(80, int(req.steps)))
    num_frames = ((max(5, min(81, int(getattr(req, "num_frames", 25)))) - 1) // 4) * 4 + 1

    protect_host_from_oom_fn()
    if facade.device.type == "cuda":
        apply_safe_vram_ceiling_fn(0.78, reserve_gb=2.2)
        dec_guard = resource_guard_cls().check_preflight(
            "video_gen", model_loaded=True, width=width, height=height,
            num_frames=num_frames, is_video=True, spatial_stride=32,
        )
        if not dec_guard.allowed:
            raise RuntimeError(f"{dec_guard.reason} {dec_guard.suggestion}".strip())

    cfg = float(req.guidance_scale)
    batch_size = len(seeds)
    use_half_step = bool(getattr(req, "half_step_cfg", True))
    t_start = time.perf_counter()
    last_emit_t = t_start

    pos_cpu, neg_cpu = _encode_prompts_cpu(facade, prompts, req.negative_prompt, batch_size)

    cond_frame0_lat_in: torch.Tensor | None = None
    if input_pil is not None:
        if facade.device.type == "cuda" and facade._module_on_gpu(facade.dit):
            facade.dit.to("cpu")
            torch.cuda.empty_cache()
        cond_frame0_lat_in = _encode_input_latent(facade, input_pil, width, height, batch_size)
        if facade.device.type == "cuda":
            if hasattr(facade.vae, "to"):
                facade.vae.to("cpu")
            torch.cuda.empty_cache()

    facade._move_only("dit")
    cond_pos = pos_cpu.to(device=facade.device, dtype=facade.dtype)
    cond_neg = neg_cpu.to(device=facade.device, dtype=facade.dtype)
    presenter = _AsyncVideoFramePresenter(emit, cancel_event=cancel_event)

    def _emit_video_preview(lat_5d: torch.Tensor, step_num: float, stage_label: str, cw: int, ch: int) -> None:
        nonlocal last_emit_t
        if cancel_event.is_set():
            return
        with torch.inference_mode():
            u8_gpu = latent_video_to_rgb_48ch_u8_gpu(lat_5d, cw, ch, max_preview_side=320)
        now = time.perf_counter()
        step_ms = int((now - last_emit_t) * 1000)
        last_emit_t = now
        presenter.submit_gpu_uint8(
            u8_gpu,
            {
                "type": "step", "run_id": req.run_id, "step": step_num, "total_steps": steps,
                "stage": stage_label, "decoder": "latent_rgb", "elapsed_ms": int((now - t_start) * 1000),
                "step_ms": step_ms, "is_video": True,
            },
        )

    try:
        assert isinstance(facade.dit, Wan22TI2VDiT)
        final_lat_in = sample_wan22_video_streaming_fn(
            dit=facade.dit, cond_pos=cond_pos, cond_neg=cond_neg, seeds=seeds, width=width, height=height,
            num_frames=num_frames, steps=steps, cfg=cfg, half_step_cfg=use_half_step, device=facade.device,
            dtype=facade.dtype, cancel_event=cancel_event, emit_video_preview=_emit_video_preview,
            cond_frame0_lat_in=cond_frame0_lat_in,
            sampler_name=str(getattr(req, "scheduler", "euler") or "euler"), shift=5.0,
        )
    except CancelledError:
        presenter.flush(drop_pending=True)
        return [], 0
    except Exception:
        presenter.flush(drop_pending=True)
        raise

    if cancel_event.is_set():
        presenter.flush(drop_pending=True)
        return [], 0

    del cond_pos, cond_neg
    final_videos = _finalize_video_decode(facade, final_lat_in, presenter)
    return final_videos, steps


__all__ = ["_run_cosmos_video_stream", "_run_wan22_video_stream", "run_native_stream"]
