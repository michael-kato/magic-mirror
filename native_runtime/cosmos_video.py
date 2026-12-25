"""
Standalone pure-PyTorch NVIDIA Cosmos-Predict2 2B Video2World DiT + FLOW_COSMOS video sampler.
Reuses our optimized DiTBlock (fused self-attn QKV + pre-split 3D RoPE + TeaCache) from cosmos_dit.py.
"""
from __future__ import annotations

import math
import time
from typing import Any, Callable

import torch
import torch.nn.functional as F

from resource_guard import apply_safe_vram_ceiling, compute_video_token_count, get_safe_video_token_limit

from .cosmos_dit import _BaseCosmosDiT, _load_cosmos_dit_weights
from .sampler import CancelledError, _make_seeded_noise


class CosmosPredict2VideoDiT(_BaseCosmosDiT):
    """
    Standalone Cosmos-Predict2 2B Video2World DiT (17 input channels = 16 Wan21 latent + 1 I2V mask,
    plus 1 padding mask = 18 channels -> x_embedder 72).
    """

    def __init__(
        self,
        in_channels: int = 17,
        out_channels: int = 16,
        model_channels: int = 2048,
        num_blocks: int = 28,
        num_heads: int = 16,
        crossattn_emb_channels: int = 1024,
        patch_spatial: int = 2,
        patch_temporal: int = 1,
        concat_padding_mask: bool = True,
        adaln_lora_dim: int = 256,
    ) -> None:
        rope_hw = 3.0 if model_channels == 2048 else 2.0
        rope_t = 1.0 if model_channels == 2048 else (10.0 / 12.0)
        super().__init__(
            in_channels=in_channels, out_channels=out_channels, model_channels=model_channels,
            num_blocks=num_blocks, num_heads=num_heads, crossattn_emb_channels=crossattn_emb_channels,
            patch_spatial=patch_spatial, patch_temporal=patch_temporal,
            concat_padding_mask=concat_padding_mask, adaln_lora_dim=adaln_lora_dim,
            h_extrapolation_ratio=rope_hw, w_extrapolation_ratio=rope_hw, t_extrapolation_ratio=rope_t,
        )

    def forward(
        self,
        x_lat: torch.Tensor,
        timesteps: torch.Tensor,
        context: torch.Tensor,
        cond_mask_inv: torch.Tensor | None = None,
        *,
        cache_state: dict[str, Any] | None = None,
        use_cache: bool = False,
        cache_range: tuple[int, int] = (4, 24),
    ) -> torch.Tensor:
        """
        x_lat: (B, 16, T, H, W) scaled model input
        timesteps: (B, T) or (B,) per-frame flow timesteps in [0, 1]
        cond_mask_inv: (B, 1, T, H, W) where 1.0 = conditioned input frame, 0.0 = generated frame
        """
        orig_t, orig_h, orig_w = x_lat.shape[2], x_lat.shape[3], x_lat.shape[4]
        pad_h = (self.patch_spatial - (orig_h % self.patch_spatial)) % self.patch_spatial
        pad_w = (self.patch_spatial - (orig_w % self.patch_spatial)) % self.patch_spatial
        pad_t = (self.patch_temporal - (orig_t % self.patch_temporal)) % self.patch_temporal
        if pad_h or pad_w or pad_t:
            x_lat = F.pad(x_lat, (0, pad_w, 0, pad_h, 0, pad_t))

        b, _, t_p, h_p, w_p = x_lat.shape
        parts = [x_lat]
        if self.in_channels == 17:
            if cond_mask_inv is None:
                m = torch.zeros((b, 1, t_p, h_p, w_p), dtype=x_lat.dtype, device=x_lat.device)
            else:
                m = cond_mask_inv.to(device=x_lat.device, dtype=x_lat.dtype)
                if pad_h or pad_w or pad_t:
                    m = F.pad(m, (0, pad_w, 0, pad_h, 0, pad_t))
            parts.append(m)
        if self.concat_padding_mask:
            parts.append(torch.zeros((b, 1, t_p, h_p, w_p), dtype=x_lat.dtype, device=x_lat.device))
        x_in = torch.cat(parts, dim=1)

        return self._forward_backbone(
            x_in, timesteps, context, orig_t, orig_h, orig_w,
            cache_state=cache_state, use_cache=use_cache, cache_range=cache_range,
        )


def load_cosmos_video_dit(path: str, dtype: torch.dtype = torch.bfloat16) -> CosmosPredict2VideoDiT:
    """Load cosmos_predict2_2B_video2world_*.safetensors purely with PyTorch."""
    return _load_cosmos_dit_weights(
        path,
        dtype=dtype,
        build_model=lambda in_ch, mc, nb, nh, _sd: CosmosPredict2VideoDiT(
            in_channels=in_ch, out_channels=16, model_channels=mc, num_blocks=nb, num_heads=nh
        ),
        skip_key_suffixes=("_extra_state",),
        ignore_missing_suffixes=("dim_spatial_range", "dim_temporal_range", "seq"),
    )


def build_cosmos_sigmas(steps: int, sigma_max: float = 80.0, sigma_min: float = 0.002, rho: float = 7.0) -> torch.Tensor:
    """EDM Karras sigma schedule for Cosmos-Predict2 FLOW_COSMOS."""
    steps = max(1, int(steps))
    ramp = torch.linspace(0.0, 1.0, steps, dtype=torch.float32)
    min_inv = sigma_min ** (1.0 / rho)
    max_inv = sigma_max ** (1.0 / rho)
    sigs = (max_inv + ramp * (min_inv - max_inv)) ** rho
    return torch.cat([sigs, torch.zeros(1, dtype=torch.float32)])


def sample_cosmos_video_streaming(
    dit: CosmosPredict2VideoDiT,
    cond_pos: torch.Tensor,
    cond_neg: torch.Tensor,
    seeds: list[int],
    width: int,
    height: int,
    num_frames: int,
    steps: int,
    cfg: float,
    cfg_cutoff: float,
    half_step_cfg: bool,
    use_teacache: bool,
    device: torch.device,
    dtype: torch.dtype,
    cancel_event: Any,
    emit_video_preview: Callable[[torch.Tensor, float, str, int, int], None],
    cond_frame0_lat_in: torch.Tensor | None = None,
    sampler_name: str = "res_multistep",
) -> torch.Tensor:
    """
    Pure-PyTorch FLOW_COSMOS sampler for Cosmos-Predict2 2B Video2World (T2V & I2V).
    Returns final denoised 5D latent (B, 16, T_lat, H//8, W//8) in Wan21 process_in space.
    """
    batch_size = len(seeds)
    t_lat = max(1, 1 + (max(1, int(num_frames)) - 1) // 4)
    lh, lw = height // 8, width // 8

    # Hard GPU-hang safety guard: prevent oversized 3D attention launches on <=16 GB GPUs
    if device.type == "cuda":
        apply_safe_vram_ceiling(0.85)
        n_tokens = compute_video_token_count(width, height, num_frames) * max(1, batch_size)
        max_tokens = get_safe_video_token_limit()
        if n_tokens > max_tokens:
            raise RuntimeError(
                f"Blocked video generation ({num_frames}f @ {width}×{height}, batch={batch_size} -> {n_tokens:,} 3D tokens > safe GPU limit {max_tokens:,}). "
                f"Use 640×384 (up to 33 frames) or lower resolution/frames to prevent a GPU hang."
            )

    sigmas = build_cosmos_sigmas(steps)
    cutoff_step = int(math.ceil(steps * max(0.0, min(1.0, cfg_cutoff))))

    init_noise = _make_seeded_noise((batch_size, 16, t_lat, lh, lw), seeds, offset=0).to(device=device, dtype=torch.float32)
    # COSMOS_RFLOW noise_scaling: x_start = sigma_max * noise
    x = init_noise * float(sigmas[0])

    # Build I2V conditioning mask (frame 0 = 1.0 conditioned, frames 1..T-1 = 0.0 generated)
    has_i2v = cond_frame0_lat_in is not None
    cond_mask_inv: torch.Tensor | None = None
    frame0_clean: torch.Tensor | None = None
    if has_i2v:
        assert cond_frame0_lat_in is not None
        frame0_clean = cond_frame0_lat_in[:, :, :1].to(device=device, dtype=torch.float32)
        cond_mask_inv = torch.zeros((batch_size, 1, t_lat, lh, lw), device=device, dtype=dtype)
        cond_mask_inv[:, :, 0] = 1.0
        x[:, :, :1] = frame0_clean

    emit_video_preview(init_noise, 0, "noise", width, height)

    cache_pos: dict[str, Any] = {}
    cache_neg: dict[str, Any] = {}
    has_distinct_cond = bool((cond_pos.float() - cond_neg.float()).abs().max().item() > 1e-6)
    use_res_multistep = str(sampler_name or "res_multistep").lower() in ("res_multistep", "res", "default")
    old_denoised: torch.Tensor | None = None
    old_sigma_down: float | None = None

    def _t_fn(s: float) -> float:
        return -math.log(max(s, 1e-8))

    def _phi1(h_val: float) -> float:
        return math.expm1(h_val) / h_val

    def _phi2(h_val: float) -> float:
        return (_phi1(h_val) - 1.0) / h_val

    with torch.inference_mode():
        for step_i in range(steps):
            if cancel_event.is_set():
                raise CancelledError("Cancelled")

            sigma = float(sigmas[step_i])
            sigma_next = float(sigmas[step_i + 1])
            t_flow = sigma / (sigma + 1.0)

            # Build per-frame timesteps (B, T_lat): 0.0 on I2V frame 0, t_flow on generated frames
            t_vec = torch.full((batch_size, t_lat), t_flow, device=device, dtype=torch.float32)
            x_model_in = x * (1.0 - t_flow)
            if has_i2v and frame0_clean is not None:
                t_vec[:, 0] = 0.0
                x_model_in[:, :, :1] = frame0_clean

            is_final_polish = step_i >= steps - 2
            can_cache = use_teacache and (not is_final_polish) and (step_i >= 2) and (step_i % 2 == 1)

            v_pos = dit(
                x_model_in.to(dtype=dtype),
                t_vec,
                cond_pos,
                cond_mask_inv=cond_mask_inv,
                cache_state=(cache_pos if use_teacache else None),
                use_cache=can_cache,
            ).float()
            x0_pos = x * (1.0 - t_flow) - v_pos * t_flow
            if has_i2v and frame0_clean is not None:
                x0_pos[:, :, :1] = frame0_clean

            allow_cfg = has_distinct_cond and cfg > 1.01 and step_i < cutoff_step
            if allow_cfg:
                if half_step_cfg and step_i < steps:
                    emit_video_preview(x0_pos, step_i + 0.5, "vid·½", width, height)
                if cancel_event.is_set():
                    raise CancelledError("Cancelled")
                v_neg = dit(
                    x_model_in.to(dtype=dtype),
                    t_vec,
                    cond_neg,
                    cond_mask_inv=cond_mask_inv,
                    cache_state=(cache_neg if use_teacache else None),
                    use_cache=can_cache,
                ).float()
                x0_neg = x * (1.0 - t_flow) - v_neg * t_flow
                if has_i2v and frame0_clean is not None:
                    x0_neg[:, :, :1] = frame0_clean
                denoised = x0_neg + cfg * (x0_pos - x0_neg)
            else:
                denoised = x0_pos

            if has_i2v and frame0_clean is not None:
                denoised[:, :, :1] = frame0_clean

            # Deterministic EDM step: 2nd-order RES exponential multistep (default) or 1st-order Euler
            if sigma_next <= 1e-6:
                x = denoised
            elif use_res_multistep and old_denoised is not None and old_sigma_down is not None and step_i > 0:
                t_cur = _t_fn(sigma)
                t_old = _t_fn(old_sigma_down)
                t_nxt = _t_fn(sigma_next)
                t_prv = _t_fn(float(sigmas[step_i - 1]))
                h_step = t_nxt - t_cur
                c2 = (t_prv - t_old) / h_step
                phi1_v = _phi1(-h_step)
                phi2_v = _phi2(-h_step)
                b1 = phi1_v - phi2_v / c2
                b2 = phi2_v / c2
                x = math.exp(-h_step) * x + h_step * (b1 * denoised + b2 * old_denoised)
                if has_i2v and frame0_clean is not None:
                    x[:, :, :1] = frame0_clean
            else:
                d = (x - denoised) / max(sigma, 1e-6)
                x = x + d * (sigma_next - sigma)
                if has_i2v and frame0_clean is not None:
                    x[:, :, :1] = frame0_clean

            old_denoised = denoised
            old_sigma_down = sigma_next

            step_done = step_i + 1
            # Drain GPU command ring every step + brief cooperative yield so desktop compositor never starves/hangs
            if device.type == "cuda":
                torch.cuda.synchronize()
                time.sleep(0.005)
            if step_done < steps:
                tag = "vid·⚡" if can_cache else "vid·tae"
                emit_video_preview(denoised, step_done, tag, width, height)

    return x
