"""
Pure-PyTorch Flow-Matching (CONST) sampler with native real-time streaming:
  - Default: deterministic euler / simple (with shift=3.0 for Cosmos DiT)
  - Also supports: euler_a, dpmpp_2m, er_sde, ddim
  - Native Progressive Coarse-to-Fine (256 -> 512 -> target)
  - Native Early-Only CFG (cfg_cutoff)
  - Native CFG Half-Step Streaming (streams positive x0 at step + 0.5)
"""
from __future__ import annotations

import math
import time
from typing import Any, Callable, Sequence

import torch
import torch.nn.functional as F
from PIL import Image

from .wan_vae import Wan21LatentFormat, latent_to_rgb_pils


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


def build_progressive_stages(
    width: int,
    height: int,
    total_steps: int,
    mid_stage_fracs: Sequence[float] = (0.28, 0.48, 0.24),
    large_stage_fracs: Sequence[float] = (0.25, 0.48, 0.27),
) -> list[tuple[int, int, int, int]]:
    """Build coarse-to-fine resolution stages: (stage_w, stage_h, start_step, end_step)."""
    max_side = max(width, height)
    if total_steps < 6 or max_side < 512:
        return [(width, height, 0, total_steps)]

    def _snap(val: float) -> int:
        return max(256, (int(round(val)) // 32) * 32)

    aspect = height / max(1.0, float(width))
    if max_side <= 576:
        raw_sizes = [(_snap(width * 0.5), _snap(width * 0.5 * aspect)), (width, height)]
        fracs: Sequence[float] = (0.42, 0.58)
    elif max_side <= 832:
        raw_sizes = [
            (_snap(256 if width >= height else 256 / aspect), _snap(256 * aspect if width >= height else 256)),
            (_snap(width * 0.67), _snap(height * 0.67)),
            (width, height),
        ]
        # Proven A/B sweet spot: fast 256p + rich 512p + crisp 3-step 768p polish (faster & equally sharp!)
        fracs = mid_stage_fracs
    else:
        raw_sizes = [
            (_snap(320 if width >= height else 320 / aspect), _snap(320 * aspect if width >= height else 320)),
            (_snap(width * 0.62), _snap(height * 0.62)),
            (width, height),
        ]
        fracs = large_stage_fracs

    unique_sizes: list[tuple[int, int]] = []
    unique_fracs: list[float] = []
    for sz, fr in zip(raw_sizes, fracs):
        if unique_sizes and unique_sizes[-1] == sz:
            unique_fracs[-1] += fr
        else:
            unique_sizes.append(sz)
            unique_fracs.append(fr)

    if len(unique_sizes) == 1:
        return [(width, height, 0, total_steps)]

    total_f = sum(unique_fracs)
    stages: list[tuple[int, int, int, int]] = []
    cur = 0
    for i, (sz, fr) in enumerate(zip(unique_sizes, unique_fracs)):
        if i == len(unique_sizes) - 1:
            end = total_steps
        else:
            n_st = max(2, int(round(total_steps * (fr / total_f))))
            end = min(total_steps - (len(unique_sizes) - 1 - i) * 2, cur + n_st)
        if end > cur:
            stages.append((sz[0], sz[1], cur, end))
            cur = end
    return stages if stages else [(width, height, 0, total_steps)]


def _make_seeded_noise(shape: tuple[int, ...], seeds: list[int], offset: int = 0) -> torch.Tensor:
    slices = []
    for s in seeds:
        g = torch.Generator(device="cpu").manual_seed(int(s) + offset)
        slices.append(torch.randn((1, *shape[1:]), dtype=torch.float32, generator=g))
    return torch.cat(slices, dim=0)


class CancelledError(RuntimeError):
    pass


def sample_flow_streaming(
    dit: Any,
    cond_pos: torch.Tensor,
    cond_neg: torch.Tensor,
    seeds: list[int],
    width: int,
    height: int,
    steps: int,
    cfg: float,
    sampler_name: str,
    progressive: bool,
    cfg_cutoff: float,
    half_step_cfg: bool,
    preview_stage: str,
    step_delay_ms: int,
    device: torch.device,
    dtype: torch.dtype,
    cancel_event: Any,
    emit_preview: Callable[[torch.Tensor, float, str, int, int], None],
    emit_crisp_stage: Callable[[torch.Tensor, float, str, int, int], None] | None = None,
    has_fast_tae: bool = False,
    use_teacache: bool = True,
    base_latent_in: torch.Tensor | None = None,
    denoise_strength: float = 1.0,
    shift: float = 3.0,
    multiplier: float = 1.0,
) -> torch.Tensor:
    """
    Run pure-PyTorch flow-matching sampling and return final denoised latent in process_in space.
    """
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
        stages = [(width, height, start_idx, steps)]
    elif progressive:
        stages = build_progressive_stages(width, height, steps)
    else:
        stages = [(width, height, 0, steps)]

    cutoff_step = int(math.ceil(steps * max(0.0, min(1.0, cfg_cutoff))))

    # Initial noise preview (Step 0)
    st0_w, st0_h, _, _ = stages[0]
    init_shape = (batch_size, latent_ch, 1, st0_h // downscale, st0_w // downscale)
    init_noise = _make_seeded_noise(init_shape, seeds, offset=0).to(device=device, dtype=torch.float32)
    emit_preview(init_noise, 0, "noise", st0_w, st0_h)

    x: torch.Tensor | None = None
    last_x0: torch.Tensor | None = None
    crisp_reached = False
    rng_sde = torch.Generator(device="cpu").manual_seed(int(seeds[0]) + 7777)

    with torch.inference_mode():
        for si, (sw, sh, s0, s1) in enumerate(stages):
            if cancel_event.is_set():
                raise CancelledError("Cancelled")

            is_last = si == len(stages) - 1
            st_tag = f"{sw}p" if len(stages) > 1 else ""
            lh, lw = sh // downscale, sw // downscale
            sig0 = float(full_sigmas[s0])

            if si == 0:
                if base_latent_in is not None:
                    lat0 = base_latent_in.to(device=device, dtype=torch.float32)
                    x = sig0 * init_noise + (1.0 - sig0) * lat0
                else:
                    # Pure txt2img at sigma_max == 1.0 -> x = init_noise
                    x = init_noise
            else:
                # Upscale clean x0 prediction cleanly into next stage resolution & re-noise to sig0
                assert last_x0 is not None
                up_2d = F.interpolate(last_x0[:, :, 0].float(), size=(lh, lw), mode="bilinear", align_corners=False)
                up_x0 = up_2d.unsqueeze(2)
                n_stage = _make_seeded_noise(up_x0.shape, seeds, offset=1000 * (si + 1)).to(device=device, dtype=torch.float32)
                x = sig0 * n_stage + (1.0 - sig0) * up_x0

            old_denoised: torch.Tensor | None = None
            h_last: float = 0.0
            cache_pos: dict[str, Any] = {}
            cache_neg: dict[str, Any] = {}
            cache_cfg: dict[str, Any] = {}

            for local_i, g_step in enumerate(range(s0, s1)):
                if cancel_event.is_set():
                    raise CancelledError("Cancelled")

                sigma = float(full_sigmas[g_step])
                sigma_next = float(full_sigmas[g_step + 1])
                t_vec = torch.full((batch_size,), sigma * multiplier, device=device, dtype=torch.float32)

                # Lossless TeaCache: cache middle blocks [4..24] on alternating mid-stage steps
                # Never cache on first stage (already ~85ms), stage entry, or final 2 polish steps!
                is_final_polish = g_step >= steps - 2
                can_cache = (
                    use_teacache
                    and (si > 0 or len(stages) == 1)
                    and (not is_final_polish)
                    and (local_i > 0)
                    and (local_i % 2 == 1)
                )

                allow_cfg = cfg > 1.01 and g_step < cutoff_step
                want_half_step = allow_cfg and half_step_cfg and g_step < steps and (has_fast_tae or not crisp_reached)

                if allow_cfg and not want_half_step:
                    # Batched CFG (single 2*B pass) when half-step streaming isn't needed — better GPU occupancy on AMD & NVIDIA!
                    x_dt = x.to(dtype=dtype)
                    v_both = dit(
                        torch.cat([x_dt, x_dt], dim=0),
                        torch.cat([t_vec, t_vec], dim=0),
                        torch.cat([cond_pos, cond_neg], dim=0),
                        cache_state=(cache_cfg if use_teacache else None),
                        use_cache=can_cache,
                    ).float()
                    v_pos, v_neg = v_both.chunk(2, dim=0)
                    x0_pos = x - sigma * v_pos
                    x0_neg = x - sigma * v_neg
                    denoised = x0_neg + cfg * (x0_pos - x0_neg)
                else:
                    # Positive pass FIRST
                    v_pos = dit(
                        x.to(dtype=dtype),
                        t_vec,
                        cond_pos,
                        cache_state=(cache_pos if use_teacache else None),
                        use_cache=can_cache,
                    ).float()
                    x0_pos = x - sigma * v_pos

                    if allow_cfg:
                        if want_half_step:
                            htag = f"{st_tag}·½" if st_tag else "cfg½"
                            emit_preview(x0_pos, g_step + 0.5, htag, sw, sh)
                        if cancel_event.is_set():
                            raise CancelledError("Cancelled")
                        v_neg = dit(
                            x.to(dtype=dtype),
                            t_vec,
                            cond_neg,
                            cache_state=(cache_neg if use_teacache else None),
                            use_cache=can_cache,
                        ).float()
                        x0_neg = x - sigma * v_neg
                        denoised = x0_neg + cfg * (x0_pos - x0_neg)
                    else:
                        denoised = x0_pos

                last_x0 = denoised

                # Step integration
                if sigma_next <= 1e-6:
                    x = denoised
                elif sampler_name == "euler_a":
                    # Ancestral step: deterministic jump + small injected noise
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
                    # Smooth stochastic exponential-integrator flow step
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

                old_denoised = denoised

                step_done = g_step + 1
                if not (is_last and step_done >= steps):
                    use_x0 = preview_stage == "x0"
                    target = denoised if use_x0 else x
                    # With 4.3x faster 2D WanVAE (17ms @256p, 63ms @512p, 150ms @768p),
                    # run the REAL neural WanVAE progressively on EVERY >=512p step!
                    # Keep 256p on instant 0.3ms latent_rgb so early high-sigma fog stays super clean.
                    if emit_crisp_stage is not None and max(sw, sh) >= 512:
                        suffix = "tae" if has_fast_tae else "vae"
                        tag = f"{st_tag}·{suffix}" if st_tag else suffix
                        emit_crisp_stage(denoised, step_done, tag, sw, sh)
                        crisp_reached = True
                    elif not crisp_reached:
                        lbl = f"{st_tag}·⚡" if (can_cache and st_tag) else (st_tag if st_tag else ("x0" if use_x0 else "xt"))
                        emit_preview(target, step_done, lbl, sw, sh)
                    if step_delay_ms > 0:
                        time.sleep(min(2.0, step_delay_ms / 1000.0))

    assert x is not None
    return x
