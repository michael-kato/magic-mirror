"""
Pure-PyTorch Flow-Matching (CONST) sampler with native real-time streaming:
  - Default: deterministic euler / simple (with shift=3.0 for Cosmos DiT)
  - Also supports: euler_a, dpmpp_2m, er_sde, ddim
  - Full CFG on every step at native target resolution (zero trajectory-altering shortcuts)
  - Lossless CFG Half-Step Preview (streams positive x0 at step + 0.5)
"""
from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from domain_types import ModelFamily, PreviewDecoder
from resource_guard import MemoryWatchdogContext, ResourceGuard, emergency_release_memory
from stream_contracts import (
    UNSET,
    StreamDispatchRequest,  # noqa: F401
    UnsetType as UnsetType,
    resolve_stream_dispatch_request,  # noqa: F401
)

_UNSET = UNSET
_UnsetType = UnsetType
_resolve_stream_dispatch_request = resolve_stream_dispatch_request

from .liteca import LiteCaConfig, LiteCaSchedule, LiteCaState, should_skip_step


def build_flow_sigmas(
    steps: int,
    shift: float = 3.0,
    schedule: str = "simple",
    num_timesteps: int = 1000,
) -> torch.Tensor:
    """Build exact ModelSamplingDiscreteFlow sigma schedule."""
    steps = max(1, int(steps))
    t_table = torch.arange(1, num_timesteps + 1, dtype=torch.float32) / float(num_timesteps)
    if shift != 1.0:
        sig_table = (shift * t_table) / (1.0 + (shift - 1.0) * t_table)
    else:
        sig_table = t_table

    if schedule == "karras":
        s_max = float(sig_table[-1])
        s_min = float(sig_table[0])
        rho = 7.0
        ramp = torch.linspace(0, 1, steps, dtype=torch.float32)
        sigs = (s_max ** (1.0 / rho) + ramp * (s_min ** (1.0 / rho) - s_max ** (1.0 / rho))) ** rho
        return torch.cat([sigs, torch.zeros(1, dtype=torch.float32)])

    # Default "simple" schedule: evenly indexed from sig_table high -> low + 0.0
    stride = float(len(sig_table)) / float(steps)
    sigs = [float(sig_table[-(1 + int(i * stride))]) for i in range(steps)]
    sigs.append(0.0)
    return torch.tensor(sigs, dtype=torch.float32)


def _make_seeded_noise(shape: tuple[int, ...], seeds: list[int], offset: int = 0) -> torch.Tensor:
    slices = []
    for s in seeds:
        g = torch.Generator(device="cpu").manual_seed(int(s) + offset)
        slices.append(torch.randn((1, *shape[1:]), dtype=torch.float32, generator=g))
    return torch.cat(slices, dim=0)


class CancelledError(RuntimeError):
    pass


@dataclass(frozen=True)
class FlowSamplingConfig:
    """Immutable flow-matching sampling hyperparameters for `sample_flow_streaming`."""

    width: int
    height: int
    steps: int
    cfg: float
    sampler_name: str = "euler"
    half_step_cfg: bool = True
    preview_stage: str = "both"
    step_delay_ms: int = 0
    has_fast_tae: bool = False
    use_teacache: bool = False
    denoise_strength: float = 1.0
    shift: float = 3.0
    multiplier: float = 1.0
    liteca_mode: str = "balanced"
    liteca_config: LiteCaConfig | None = None


@dataclass(frozen=True)
class VideoSamplingConfig:
    """Immutable video sampling hyperparameters shared by Cosmos-Predict2 and Wan 2.2 samplers."""

    width: int
    height: int
    num_frames: int
    steps: int
    cfg: float
    half_step_cfg: bool = True
    use_teacache: bool = False
    sampler_name: str | None = None
    liteca_mode: str = "balanced"
    liteca_config: LiteCaConfig | None = None
    shift: float = 5.0


def sample_flow_streaming(
    dit: Any,
    cond_pos: torch.Tensor,
    cond_neg: torch.Tensor,
    seeds: list[int],
    width: int = UNSET,
    height: int = UNSET,
    steps: int = UNSET,
    cfg: float = UNSET,
    sampler_name: str = UNSET,
    half_step_cfg: bool = UNSET,
    preview_stage: str = UNSET,
    step_delay_ms: int = UNSET,
    device: torch.device = UNSET,
    dtype: torch.dtype = UNSET,
    cancel_event: Any = UNSET,
    emit_preview: Callable[[torch.Tensor, float, str, int, int], None] = UNSET,
    emit_crisp_stage: Callable[[torch.Tensor, float, str, int, int], None] | None = None,
    has_fast_tae: bool = UNSET,
    use_teacache: bool = UNSET,
    base_latent_in: torch.Tensor | None = None,
    denoise_strength: float = UNSET,
    shift: float = UNSET,
    multiplier: float = UNSET,
    liteca_mode: str = UNSET,
    liteca_config: LiteCaConfig | None = UNSET,
    *,
    config: FlowSamplingConfig | None = None,
    guard: ResourceGuard | None = None,
    latent_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Run pure-PyTorch flow-matching sampling at native target resolution with full CFG
    on every step, returning final denoised latent in process_in space.
    """
    legacy_config_args = {
        "width": width,
        "height": height,
        "steps": steps,
        "cfg": cfg,
        "sampler_name": sampler_name,
        "half_step_cfg": half_step_cfg,
        "preview_stage": preview_stage,
        "step_delay_ms": step_delay_ms,
        "has_fast_tae": has_fast_tae,
        "use_teacache": use_teacache,
        "denoise_strength": denoise_strength,
        "shift": shift,
        "multiplier": multiplier,
        "liteca_mode": liteca_mode,
        "liteca_config": liteca_config,
    }
    if config is not None:
        if not isinstance(config, FlowSamplingConfig):
            raise TypeError(f"config must be a FlowSamplingConfig instance, got {type(config).__name__}")
        provided = [k for k, v in legacy_config_args.items() if v is not UNSET]
        if provided:
            raise TypeError(
                f"Cannot specify both 'config' and legacy sampling argument(s): {', '.join(provided)}"
            )
        resolved = config
    else:
        required = ("width", "height", "steps", "cfg", "sampler_name", "half_step_cfg", "preview_stage", "step_delay_ms")
        missing = [k for k in required if legacy_config_args[k] is UNSET]
        if missing:
            raise TypeError(
                f"sample_flow_streaming() missing required argument(s): {', '.join(missing)}"
            )
        optional_kwargs = {
            k: v
            for k, v in legacy_config_args.items()
            if k not in required and v is not UNSET
        }
        resolved = FlowSamplingConfig(
            width=width,
            height=height,
            steps=steps,
            cfg=cfg,
            sampler_name=sampler_name,
            half_step_cfg=half_step_cfg,
            preview_stage=preview_stage,
            step_delay_ms=step_delay_ms,
            **optional_kwargs,
        )

    missing_runtime = [
        name
        for name, val in (
            ("device", device),
            ("dtype", dtype),
            ("cancel_event", cancel_event),
            ("emit_preview", emit_preview),
        )
        if val is UNSET
    ]
    if missing_runtime:
        raise TypeError(
            f"sample_flow_streaming() missing required runtime argument(s): {', '.join(missing_runtime)}"
        )

    width = resolved.width
    height = resolved.height
    steps = resolved.steps
    cfg = resolved.cfg
    sampler_name = resolved.sampler_name
    half_step_cfg = resolved.half_step_cfg
    preview_stage = resolved.preview_stage
    step_delay_ms = resolved.step_delay_ms
    has_fast_tae = resolved.has_fast_tae
    use_teacache = resolved.use_teacache
    denoise_strength = resolved.denoise_strength
    shift = resolved.shift
    multiplier = resolved.multiplier
    liteca_mode = resolved.liteca_mode
    liteca_config = resolved.liteca_config
    batch_size = len(seeds)
    downscale = 8
    latent_ch = 16
    schedule = "karras" if sampler_name == "dpmpp_2m" else "simple"
    full_sigmas = build_flow_sigmas(steps, shift=shift, schedule=schedule)

    # Support img2img partial denoise
    start_idx = 0
    if base_latent_in is not None and denoise_strength < 0.999:
        effective_steps = max(1, int(round(steps * denoise_strength)))
        start_idx = max(0, steps - effective_steps)

    # Initial noise preview (Step 0)
    lh, lw = height // downscale, width // downscale
    init_shape = (batch_size, latent_ch, 1, lh, lw)
    init_noise = _make_seeded_noise(init_shape, seeds, offset=0).to(device=device, dtype=torch.float32)
    emit_preview(init_noise, 0, "noise", width, height)

    crisp_reached = False
    rng_sde = torch.Generator(device="cpu").manual_seed(int(seeds[0]) + 7777)

    mask_active = latent_mask is not None and base_latent_in is not None
    use_liteca = (
        bool(use_teacache)
        and not mask_active
        and str(liteca_mode or "balanced").lower() != "off"
        and hasattr(dit, "t_embedder")
        and hasattr(dit, "blocks")
    )
    lc_cfg: LiteCaConfig | None = None
    lc_sched: LiteCaSchedule | None = None
    if use_liteca:
        lc_cfg = liteca_config or LiteCaConfig.from_mode(liteca_mode, is_video=False)
        if lc_cfg.mode == "off":
            use_liteca = False
        else:
            t_schedule = [float(s) * float(multiplier) for s in full_sigmas[:-1]]
            lc_sched = LiteCaSchedule.from_dit(
                dit,
                t_schedule,
                lc_cfg,
                include_zero_t=False,
                device=device,
                dtype=dtype,
            )

    x: torch.Tensor | None = None
    cache_pos: LiteCaState | None = None
    cache_neg: LiteCaState | None = None
    try:
        with MemoryWatchdogContext(
            cancel_event=cancel_event,
            context=ModelFamily.COSMOS_IMAGE,
            check_gpu=(device.type == "cuda"),
            guard=guard,
        ) as watchdog, torch.inference_mode():
            if cancel_event.is_set():
                if watchdog.abort_reason:
                    raise RuntimeError(watchdog.abort_reason)
                raise CancelledError("Cancelled")
            watchdog.check_or_raise("init")

            sig0 = float(full_sigmas[start_idx])
            lat0: torch.Tensor | None = None
            mask_t: torch.Tensor | None = None
            if base_latent_in is not None:
                lat0 = base_latent_in.to(device=device, dtype=torch.float32)
                x = sig0 * init_noise + (1.0 - sig0) * lat0
                if latent_mask is not None:
                    mask_t = latent_mask.to(device=device, dtype=torch.float32)
                    if mask_t.ndim == 2:
                        mask_t = mask_t.view(1, 1, 1, mask_t.shape[0], mask_t.shape[1])
                    elif mask_t.ndim == 3:
                        mask_t = mask_t.view(mask_t.shape[0], 1, 1, mask_t.shape[1], mask_t.shape[2])
                    elif mask_t.ndim == 4:
                        mask_t = mask_t.unsqueeze(2)
                    if mask_t.shape[-2:] != (lh, lw):
                        mask_t = F.interpolate(
                            mask_t.squeeze(2), size=(lh, lw), mode="bilinear", align_corners=False
                        ).unsqueeze(2)
                    mask_t = mask_t.clamp(0.0, 1.0)
            else:
                x = init_noise

            old_denoised: torch.Tensor | None = None
            h_last: float = 0.0
            if use_liteca and lc_sched is not None and lc_cfg is not None:
                cache_pos = LiteCaState(lc_sched, lc_cfg)
                cache_neg = LiteCaState(lc_sched, lc_cfg)

            try:
                for local_i, g_step in enumerate(range(start_idx, steps)):
                    if cancel_event.is_set():
                        if watchdog.abort_reason:
                            raise RuntimeError(watchdog.abort_reason)
                        raise CancelledError("Cancelled")
                    watchdog.check_or_raise(f"step_{g_step}")

                    sigma = float(full_sigmas[g_step])
                    sigma_next = float(full_sigmas[g_step + 1])
                    t_vec = torch.full((batch_size,), sigma * multiplier, device=device, dtype=torch.float32)

                    allow_cfg = cfg > 1.01
                    want_half_step = allow_cfg and half_step_cfg and g_step < steps and (has_fast_tae or not crisp_reached)
                    # Batched CFG is mathematically identical to separate pos/neg passes; keep pos/neg separate when LiteCa is opted in
                    use_batched_cfg = allow_cfg and (not want_half_step) and (not use_liteca)

                    can_cache = False
                    record_anchor = False
                    if use_liteca and lc_cfg is not None and cache_pos is not None and cache_neg is not None:
                        is_final_polish = g_step >= max(0, steps - lc_cfg.polish_steps)
                        pos_anchor = cache_pos.anchor_step
                        neg_ready = (not allow_cfg) or (cache_neg.anchor_step is not None and cache_neg.anchor_step == pos_anchor)
                        errs = [e for e in (cache_pos.last_rel_error, cache_neg.last_rel_error if allow_cfg else None) if e is not None]
                        joint_err = max(errs) if errs else None
                        can_cache = neg_ready and should_skip_step(
                            g_step,
                            steps,
                            lc_cfg,
                            pos_anchor,
                            local_step=local_i,
                            last_rel_error=joint_err,
                        )
                        record_anchor = (not is_final_polish) and (g_step >= max(0, lc_cfg.warmup_steps - 2))

                    if use_batched_cfg:
                        x_dt = x.to(dtype=dtype)
                        v_both = dit(
                            torch.cat([x_dt, x_dt], dim=0),
                            torch.cat([t_vec, t_vec], dim=0),
                            torch.cat([cond_pos, cond_neg], dim=0),
                        ).float()
                        v_pos, v_neg = v_both.chunk(2, dim=0)
                        x0_pos = x - sigma * v_pos
                        x0_neg = x - sigma * v_neg
                        denoised = x0_neg + cfg * (x0_pos - x0_neg)
                    else:
                        v_pos = dit(
                            x.to(dtype=dtype),
                            t_vec,
                            cond_pos,
                            cache_state=(cache_pos if use_liteca else None),
                            use_cache=can_cache,
                            step_idx=g_step,
                            record_anchor=record_anchor,
                        ).float()
                        x0_pos = x - sigma * v_pos

                        if allow_cfg:
                            if want_half_step:
                                x0_pos_prev = (
                                    mask_t * x0_pos + (1.0 - mask_t) * lat0
                                    if (mask_t is not None and lat0 is not None)
                                    else x0_pos
                                )
                                emit_preview(x0_pos_prev, g_step + 0.5, "cfg½", width, height)
                            if cancel_event.is_set():
                                raise CancelledError("Cancelled")
                            v_neg = dit(
                                x.to(dtype=dtype),
                                t_vec,
                                cond_neg,
                                cache_state=(cache_neg if use_liteca else None),
                                use_cache=can_cache,
                                step_idx=g_step,
                                record_anchor=record_anchor,
                            ).float()
                            x0_neg = x - sigma * v_neg
                            denoised = x0_neg + cfg * (x0_pos - x0_neg)
                        else:
                            denoised = x0_pos

                    # Step integration
                    if sigma_next <= 1e-6:
                        x = denoised
                    elif sampler_name == "euler_a":
                        s_up = min(sigma_next, math.sqrt(max(0.0, (sigma_next**2) * (sigma**2 - sigma_next**2) / max(sigma**2, 1e-8))))
                        s_down = math.sqrt(max(0.0, sigma_next**2 - s_up**2))
                        d = (x - denoised) / max(sigma, 1e-6)
                        x = x + d * (s_down - sigma)
                        if s_up > 1e-6:
                            eps = torch.randn(x.shape, generator=rng_sde, dtype=torch.float32).to(device=device)
                            x = x + eps * s_up
                    elif sampler_name == "dpmpp_2m" and old_denoised is not None and h_last > 1e-6:
                        t_cur = -math.log(max(sigma, 1e-6))
                        t_nxt = -math.log(max(sigma_next, 1e-6))
                        h = t_nxt - t_cur
                        r = h_last / max(h, 1e-6)
                        denoised_d = (1.0 + 1.0 / (2.0 * r)) * denoised - (1.0 / (2.0 * r)) * old_denoised
                        x = (sigma_next / max(sigma, 1e-6)) * x - math.expm1(-h) * denoised_d
                        h_last = h
                    elif sampler_name == "er_sde":
                        d = (x - denoised) / max(sigma, 1e-6)
                        dt = sigma_next - sigma
                        x = x + d * dt
                        if sigma_next > 0.08:
                            s_noise = 0.12 * math.sqrt(abs(dt) * sigma_next)
                            eps = torch.randn(x.shape, generator=rng_sde, dtype=torch.float32).to(device=device)
                            x = x + eps * s_noise
                    else:
                        # Deterministic Euler / DDIM (default! Fast, clean, monotonic)
                        d = (x - denoised) / max(sigma, 1e-6)
                        x = x + d * (sigma_next - sigma)
                        if sampler_name == "dpmpp_2m":
                            h_last = (-math.log(max(sigma_next, 1e-6))) - (-math.log(max(sigma, 1e-6)))

                    if mask_t is not None and lat0 is not None:
                        if sigma_next > 1e-6:
                            unmasked_x = sigma_next * init_noise + (1.0 - sigma_next) * lat0
                        else:
                            unmasked_x = lat0
                        x = mask_t * x + (1.0 - mask_t) * unmasked_x

                    old_denoised = denoised

                    preview_x0 = (
                        mask_t * denoised + (1.0 - mask_t) * lat0
                        if (mask_t is not None and lat0 is not None)
                        else denoised
                    )

                    step_done = g_step + 1
                    if step_done < steps:
                        use_x0 = preview_stage == "x0"
                        target = preview_x0 if use_x0 else x
                        lbl = "x0" if use_x0 else "xt"
                        if emit_crisp_stage is not None and max(width, height) >= 512:
                            tag = PreviewDecoder.TAE if has_fast_tae else PreviewDecoder.VAE
                            emit_crisp_stage(target, step_done, f"{tag}·{lbl}", width, height)
                            crisp_reached = True
                        elif not crisp_reached:
                            emit_preview(target, step_done, lbl, width, height)
                        if step_delay_ms > 0:
                            time.sleep(min(2.0, step_delay_ms / 1000.0))
            finally:
                if cache_pos is not None:
                    cache_pos.clear()
                if cache_neg is not None:
                    cache_neg.clear()
    finally:
        if lc_sched is not None:
            lc_sched.clear()
        emergency_release_memory(execution_device=device.type)

    assert x is not None
    return x
