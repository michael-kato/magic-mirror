"""Pure-PyTorch Flow-Matching T2V/I2V video sampler and sigma schedule for Wan 2.2 TI2V-5B."""
from __future__ import annotations

import gc
from collections.abc import Callable
from typing import Any

import torch

from resource_guard import (
    MemorySafetyError,
    MemoryWatchdogContext,
    ResourceGuard,
    apply_safe_vram_ceiling,
    assert_memory_safe,
    compute_video_token_count,
    get_safe_video_token_limit,
    get_shared_guard,
)
from stream_contracts import resolve_config_shim

from .sampler import CancelledError, VideoSamplingConfig, _UNSET, _make_seeded_noise
from .wan22_dit import Wan22TI2VDiT


def build_wan22_sigmas(steps: int, shift: float = 5.0) -> torch.Tensor:
    """Wan 2.2 TI2V-5B flow-matching shifted sigma schedule from 1.0 -> 0.0."""
    steps = max(1, int(steps))
    t = torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float32)
    # Shift non-zero sigmas via standard flow-matching time shift s*t / (1 + (s-1)*t)
    shifted = (shift * t) / (1.0 + (shift - 1.0) * t)
    shifted[-1] = 0.0
    return shifted


def _conds_compatible_for_batch_cfg(
    cond_pos: torch.Tensor,
    cond_neg: torch.Tensor,
    batch_size: int,
) -> bool:
    """Return True when positive and negative conditioning tensors can be concatenated along dim=0."""
    return (
        isinstance(cond_pos, torch.Tensor)
        and isinstance(cond_neg, torch.Tensor)
        and cond_pos.ndim >= 1
        and cond_pos.shape == cond_neg.shape
        and cond_pos.shape[0] == batch_size
        and cond_pos.device == cond_neg.device
        and cond_pos.dtype == cond_neg.dtype
    )


def _batched_cfg_within_memory_budget(
    *,
    device: torch.device,
    active_guard: ResourceGuard,
    n_tokens: int,
    max_tokens: int | None,
) -> bool:
    """Check 3D token ceiling and live VRAM headroom before doubling batch size for CFG."""
    if device.type != "cuda" or not active_guard.policy.enabled:
        return True
    limit = (
        max_tokens
        if max_tokens is not None
        else get_safe_video_token_limit(default_16g=active_guard.policy.max_safe_video_tokens_16g)
    )
    if 2 * n_tokens > limit:
        return False
    snap = active_guard.sample_now()
    policy = active_guard.policy
    if snap.gtt_used_gb is not None and snap.gtt_used_gb >= policy.emergency_gtt_spill_gb * 0.75:
        return False
    if snap.vram_free_gb is not None:
        est_extra_vram_gb = max(0.5, 1.5 * ((2 * n_tokens) / max(1.0, float(limit))))
        min_required_free_gb = max(
            float(policy.min_vram_free_gb),
            float(policy.emergency_vram_free_gb) + est_extra_vram_gb,
        )
        if snap.vram_free_gb < min_required_free_gb:
            return False
    return True


def sample_wan22_video_streaming(
    dit: Wan22TI2VDiT,
    cond_pos: torch.Tensor,
    cond_neg: torch.Tensor,
    seeds: list[int],
    width: int = _UNSET,
    height: int = _UNSET,
    num_frames: int = _UNSET,
    steps: int = _UNSET,
    cfg: float = _UNSET,
    half_step_cfg: bool = _UNSET,
    device: torch.device = _UNSET,
    dtype: torch.dtype = _UNSET,
    cancel_event: Any = _UNSET,
    emit_video_preview: Callable[[torch.Tensor, float, str, int, int], None] = _UNSET,
    cond_frame0_lat_in: torch.Tensor | None = None,
    sampler_name: str = _UNSET,
    shift: float = _UNSET,
    *,
    config: VideoSamplingConfig | None = None,
    guard: ResourceGuard | None = None,
) -> torch.Tensor:
    """
    Pure-PyTorch Flow-Matching sampler for Wan 2.2 TI2V-5B (T2V & I2V).
    Returns final denoised 5D latent `(B, 48, T_lat, H//16, W//16)` in Wan22 normalized space.
    """
    resolved = resolve_config_shim(
        "sample_wan22_video_streaming",
        config,
        VideoSamplingConfig,
        {
            "width": width,
            "height": height,
            "num_frames": num_frames,
            "steps": steps,
            "cfg": cfg,
            "half_step_cfg": half_step_cfg,
            "sampler_name": sampler_name,
            "shift": shift,
        },
        required_fields=("width", "height", "num_frames", "steps", "cfg", "half_step_cfg"),
        runtime_required={
            "device": device,
            "dtype": dtype,
            "cancel_event": cancel_event,
            "emit_video_preview": emit_video_preview,
        },
    )

    width = resolved.width
    height = resolved.height
    num_frames = resolved.num_frames
    steps = resolved.steps
    cfg = resolved.cfg
    half_step_cfg = resolved.half_step_cfg
    sampler_name = resolved.sampler_name or "euler"
    shift = resolved.shift
    # Wan 2.2 TI2V-5B uses 16x VAE spatial compression * 2x patch_size = 32px spatial alignment!
    width = max(32, (int(width) // 32) * 32)
    height = max(32, (int(height) // 32) * 32)
    batch_size = len(seeds)
    t_lat = max(1, 1 + (max(1, int(num_frames)) - 1) // 4)
    lh, lw = height // 16, width // 16

    active_guard = guard if guard is not None else get_shared_guard()
    n_tokens = compute_video_token_count(width, height, num_frames, spatial_stride=32) * max(1, batch_size)
    max_tokens: int | None = None
    if device.type == "cuda" and active_guard.policy.enabled:
        apply_safe_vram_ceiling(
            active_guard.policy.process_vram_fraction,
            reserve_gb=active_guard.policy.min_vram_free_gb,
        )
        max_tokens = get_safe_video_token_limit(default_16g=active_guard.policy.max_safe_video_tokens_16g)
        if n_tokens > max_tokens:
            raise RuntimeError(
                f"Blocked Wan 2.2 video generation ({num_frames}f @ {width}×{height}, batch={batch_size} -> "
                f"{n_tokens:,} 3D tokens > safe GPU limit {max_tokens:,}). "
                f"Lower resolution or frames to stay safely within 16 GB GPU limits."
            )
        assert_memory_safe("wan22_video_preflight", guard=active_guard)

    sigmas = build_wan22_sigmas(steps, shift=shift)
    x = _make_seeded_noise((batch_size, 48, t_lat, lh, lw), seeds, offset=0).to(device=device, dtype=torch.float32)

    has_i2v = cond_frame0_lat_in is not None
    first_frame_mask: torch.Tensor | None = None
    cond_f0: torch.Tensor | None = None
    if has_i2v:
        assert cond_frame0_lat_in is not None
        cond_f0 = cond_frame0_lat_in.to(device=device, dtype=torch.float32)
        if cond_f0.shape[0] != batch_size:
            cond_f0 = cond_f0.repeat(batch_size, 1, 1, 1, 1)
        first_frame_mask = torch.ones((1, 1, t_lat, lh, lw), device=device, dtype=torch.float32)
        first_frame_mask[:, :, 0] = 0.0
        # Lock clean frame 0 right away so Step 0 preview already shows the anchor frame
        x = (1.0 - first_frame_mask) * cond_f0 + first_frame_mask * x

    emit_video_preview(x.detach(), 0, "noise", width, height)

    do_cfg = float(cfg) > 1.01
    conds_batchable = _conds_compatible_for_batch_cfg(cond_pos, cond_neg, batch_size)
    batched_cfg_disabled = (
        device.type == "cuda"
        and active_guard.policy.enabled
        and max_tokens is not None
        and (2 * n_tokens > max_tokens)
    )
    prev_v: torch.Tensor | None = None
    prev_sigma: float | None = None
    use_heun_like = sampler_name in ("res_multistep", "dpmpp_2m", "unipc")

    with MemoryWatchdogContext(
        cancel_event=cancel_event,
        context="wan22_video_sampling",
        check_gpu=(device.type == "cuda"),
        guard=active_guard,
    ) as watchdog:
        for i in range(steps):
            if cancel_event.is_set():
                if watchdog.abort_reason:
                    raise RuntimeError(watchdog.abort_reason)
                raise CancelledError("Cancelled by user")
            if device.type == "cuda":
                assert_memory_safe(f"wan22_step_{i}", guard=active_guard)

            sig = float(sigmas[i])
            sig_next = float(sigmas[i + 1])
            dt = sig_next - sig  # negative (moving from 1.0 -> 0.0)

            if has_i2v and first_frame_mask is not None and cond_f0 is not None:
                x_in = ((1.0 - first_frame_mask) * cond_f0 + first_frame_mask * x).to(dtype=dtype)
                # Frame 0 timestep = 0.0, frames 1..t_lat-1 = sig * 1000.0
                t_vec = torch.full((batch_size, t_lat), sig * 1000.0, device=device, dtype=torch.float32)
                t_vec[:, 0] = 0.0
            else:
                x_in = x.to(dtype=dtype)
                t_vec = torch.full((batch_size,), sig * 1000.0, device=device, dtype=torch.float32)

            want_half_step = do_cfg and half_step_cfg and i < steps - 1
            use_batched_cfg = (
                do_cfg
                and (not want_half_step)
                and (not batched_cfg_disabled)
                and conds_batchable
                and _batched_cfg_within_memory_budget(
                    device=device,
                    active_guard=active_guard,
                    n_tokens=n_tokens,
                    max_tokens=max_tokens,
                )
            )

            did_batched = False
            if use_batched_cfg:
                x_cat: torch.Tensor | None = None
                t_cat: torch.Tensor | None = None
                cond_cat: torch.Tensor | None = None
                v_both: torch.Tensor | None = None
                v_pos_b: torch.Tensor | None = None
                v_neg_b: torch.Tensor | None = None
                try:
                    x_cat = torch.cat([x_in, x_in], dim=0)
                    t_cat = torch.cat([t_vec, t_vec], dim=0)
                    cond_cat = torch.cat([cond_pos, cond_neg], dim=0)
                    with torch.inference_mode():
                        v_both = dit(x_cat, t_cat, cond_cat).float()
                    v_pos_b, v_neg_b = v_both.chunk(2, dim=0)
                    v_pred = v_neg_b + float(cfg) * (v_pos_b - v_neg_b)
                    did_batched = True
                except (torch.cuda.OutOfMemoryError, MemorySafetyError) as exc:
                    del x_cat, t_cat, cond_cat, v_both, v_pos_b, v_neg_b
                    gc.collect()
                    torch.cuda.empty_cache()
                    batched_cfg_disabled = True
                    if cancel_event.is_set():
                        if watchdog.abort_reason:
                            raise RuntimeError(watchdog.abort_reason) from exc
                        raise CancelledError("Cancelled by user") from exc

            if not did_batched:
                with torch.inference_mode():
                    v_pos = dit(x_in, t_vec, cond_pos).float()

                if do_cfg:
                    if want_half_step:
                        x0_half = x - sig * v_pos
                        if has_i2v and first_frame_mask is not None and cond_f0 is not None:
                            x0_half = (1.0 - first_frame_mask) * cond_f0 + first_frame_mask * x0_half
                        emit_video_preview(x0_half.detach(), i + 0.5, "cfg½", width, height)

                    if cancel_event.is_set():
                        if watchdog.abort_reason:
                            raise RuntimeError(watchdog.abort_reason)
                        raise CancelledError("Cancelled by user")

                    with torch.inference_mode():
                        v_neg = dit(x_in, t_vec, cond_neg).float()
                    v_pred = v_neg + float(cfg) * (v_pos - v_neg)
                else:
                    v_pred = v_pos

            # Predicted clean x0 = x_t - sigma * v
            x0_pred = x - sig * v_pred

            # Multistep 2nd-order flow update (Adams-Bashforth on velocity) or clean Euler
            if use_heun_like and prev_v is not None and prev_sigma is not None and i < steps - 1:
                h_prev = max(1e-5, prev_sigma - sig)
                r = (-dt) / h_prev
                v_eff = v_pred + 0.5 * r * (v_pred - prev_v)
                x = x + dt * v_eff
            else:
                x = x + dt * v_pred

            if has_i2v and first_frame_mask is not None and cond_f0 is not None:
                x = (1.0 - first_frame_mask) * cond_f0 + first_frame_mask * x
                x0_pred = (1.0 - first_frame_mask) * cond_f0 + first_frame_mask * x0_pred

            prev_v = v_pred
            prev_sigma = sig

            if i < steps - 1:
                emit_video_preview(x0_pred.detach(), i + 1, "x0", width, height)

    if has_i2v and first_frame_mask is not None and cond_f0 is not None:
        x = (1.0 - first_frame_mask) * cond_f0 + first_frame_mask * x
    return x
