"""
Standalone pure-PyTorch NVIDIA Cosmos-Predict2 2B Video2World DiT + FLOW_COSMOS video sampler.
Reuses our optimized DiTBlock (fused self-attn QKV + pre-split 3D RoPE + TeaCache) from cosmos_dit.py.
"""
from __future__ import annotations

import gc
import math
import time
from collections.abc import Callable
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as safetensors_load_file

from gpu_accel import has_active_hooks
from resource_guard import (
    MemoryWatchdogContext,
    apply_safe_vram_ceiling,
    assert_memory_safe,
    assert_ram_for_file,
    compute_video_token_count,
    emergency_release_memory,
    get_safe_video_token_limit,
)

from .cosmos_dit import (
    DiTBlock,
    FinalLayer,
    PatchEmbed,
    SimpleRMSNorm,
    TimestepEmbedding,
    Timesteps,
    VideoRopePosition3DEmb,
    _BlockSegment,
)
from .liteca import LiteCaConfig, LiteCaSchedule, LiteCaState, should_skip_step
from .sampler import CancelledError, VideoSamplingConfig, _UNSET, _make_seeded_noise


class CosmosPredict2VideoDiT(nn.Module):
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
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.model_channels = model_channels
        self.patch_spatial = patch_spatial
        self.patch_temporal = patch_temporal
        self.concat_padding_mask = concat_padding_mask

        rope_hw = 3.0 if model_channels == 2048 else 2.0
        rope_t = 1.0 if model_channels == 2048 else (10.0 / 12.0)

        self.x_embedder = PatchEmbed(patch_spatial, patch_temporal, in_channels + int(concat_padding_mask), model_channels)
        self.t_embedder = nn.Sequential(Timesteps(model_channels), TimestepEmbedding(model_channels, model_channels, use_adaln_lora=True))
        self.t_embedding_norm = SimpleRMSNorm(model_channels, eps=1e-6)
        self.pos_embedder = VideoRopePosition3DEmb(
            head_dim=model_channels // num_heads,
            h_extrapolation_ratio=rope_hw,
            w_extrapolation_ratio=rope_hw,
            t_extrapolation_ratio=rope_t,
        )
        self.blocks = nn.ModuleList([DiTBlock(model_channels, crossattn_emb_channels, num_heads, 4.0, adaln_lora_dim) for _ in range(num_blocks)])
        self.final_layer = FinalLayer(model_channels, patch_spatial, patch_temporal, out_channels, adaln_lora_dim)
        self._rope_cache: dict[tuple[Any, ...], tuple[torch.Tensor, torch.Tensor]] = {}
        self._compiled_segments: dict[tuple[int, int], Any] = {}
        self._compile_enabled: bool = False
        self._compile_mode: str = "default"
        self._compile_dynamic: bool = True

    def prepare_for_inference(self) -> None:
        for blk in self.blocks:
            blk.self_attn.prepare_fused_qkv()

    def enable_compile(self, mode: str = "default", dynamic: bool = True) -> None:
        self.prepare_for_inference()
        self._compile_mode = mode
        self._compile_dynamic = dynamic
        self._compile_enabled = True
        self._compiled_segments.clear()

    def disable_compile(self) -> None:
        self._compile_enabled = False
        self._compiled_segments.clear()

    def _run_block_range(
        self,
        start: int,
        end: int,
        h: torch.Tensor,
        t_emb: torch.Tensor,
        context: torch.Tensor,
        rope: tuple[torch.Tensor, torch.Tensor],
        adaln_lora: torch.Tensor,
        use_compiled: bool,
    ) -> torch.Tensor:
        if use_compiled:
            key = (start, end)
            runner = self._compiled_segments.get(key)
            if runner is None:
                seg = _BlockSegment(list(self.blocks[start:end]))
                runner = torch.compile(seg, mode=self._compile_mode, dynamic=self._compile_dynamic)
                self._compiled_segments[key] = runner
            return runner(h, t_emb, context, rope[0], rope[1], adaln_lora)
        is_gpu_video = (h.device.type == "cuda") and (h.shape[1] > 1)
        for bi in range(start, end):
            h = self.blocks[bi](h, t_emb, context, rope, adaln_lora)
            if is_gpu_video and ((bi + 1) % 4 == 0):
                # Periodic AMD GPU command-ring drain + <0.3ms sysfs OOM check prevents desktop freezes
                torch.cuda.synchronize()
                time.sleep(0.002)
                assert_memory_safe(f"cosmos_video_block_{bi}")
        return h

    def unpatchify(self, x: torch.Tensor) -> torch.Tensor:
        b, t, h, w, _ = x.shape
        p1, p2, pt = self.patch_spatial, self.patch_spatial, self.patch_temporal
        c = x.shape[-1] // (p1 * p2 * pt)
        return (
            x.reshape(b, t, h, w, p1, p2, pt, c)
            .permute(0, 7, 1, 6, 2, 4, 3, 5)
            .reshape(b, c, t * pt, h * p1, w * p2)
        )

    def _get_rope(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        key = (h.shape[1], h.shape[2], h.shape[3], str(h.device), str(h.dtype))
        cached = self._rope_cache.get(key)
        if cached is not None:
            return cached
        rope = self.pos_embedder(h).unsqueeze(1).unsqueeze(0)
        cos = rope[..., 0, 0].to(dtype=h.dtype).contiguous()
        sin = rope[..., 1, 0].to(dtype=h.dtype).contiguous()
        pair = (cos, sin)
        if len(self._rope_cache) > 16:
            self._rope_cache.clear()
        self._rope_cache[key] = pair
        return pair

    def forward(
        self,
        x_lat: torch.Tensor,
        timesteps: torch.Tensor,
        context: torch.Tensor,
        cond_mask_inv: torch.Tensor | None = None,
        *,
        cache_state: LiteCaState | None = None,
        use_cache: bool = False,
        step_idx: int = 0,
        record_anchor: bool = True,
        has_i2v_frame0: bool | None = None,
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

        h = self.x_embedder(x_in)
        rope = self._get_rope(h)

        t_in = timesteps.unsqueeze(1) if timesteps.ndim == 1 else timesteps  # (B, T)
        t_emb, adaln_lora = self.t_embedder[1](self.t_embedder[0](t_in).to(h.dtype))
        t_emb = self.t_embedding_norm(t_emb)

        if h.dtype == torch.float16:
            h = h.float()

        n_b = len(self.blocks)
        has_skv = any(blk.self_attn._shared_kv is not None for blk in self.blocks)
        use_compiled = self._compile_enabled and (h.device.type == "cuda") and (not has_active_hooks(self.blocks)) and (not has_skv)

        if isinstance(cache_state, LiteCaState):
            c_start, c_end = cache_state.cache_range
            i2v_f0 = (cond_mask_inv is not None) if has_i2v_frame0 is None else bool(has_i2v_frame0)
            h = self._run_block_range(0, c_start, h, t_emb, context, rope, adaln_lora, use_compiled)
            if use_cache and cache_state.can_predict(h.shape):
                h = h + cache_state.predict_delta(step_idx, has_i2v_frame0=i2v_f0)
            elif record_anchor:
                h_mid_in = h
                cache_state.begin_anchor(h_mid_in, step_idx, has_i2v_frame0=i2v_f0, defer_c_res=True)
                is_gpu_video = (h.device.type == "cuda") and (h.shape[1] > 1)
                for bi in range(c_start, c_end):
                    h = self.blocks[bi].forward_with_liteca(
                        h, t_emb, context, rope, adaln_lora, cache_state, bi - c_start
                    )
                    if is_gpu_video and ((bi + 1) % 4 == 0):
                        torch.cuda.synchronize()
                        time.sleep(0.002)
                        assert_memory_safe(f"cosmos_video_liteca_block_{bi}")
                cache_state.finish_anchor(true_delta=(h - h_mid_in).detach())
            else:
                h = self._run_block_range(c_start, c_end, h, t_emb, context, rope, adaln_lora, use_compiled)
            h = self._run_block_range(c_end, n_b, h, t_emb, context, rope, adaln_lora, use_compiled)
        elif use_compiled:
            h = self._run_block_range(0, n_b, h, t_emb, context, rope, adaln_lora, True)
        else:
            h = self._run_block_range(0, n_b, h, t_emb, context, rope, adaln_lora, False)

        out = self.final_layer(h.to(context.dtype), t_emb, adaln_lora)
        return self.unpatchify(out)[:, :, :orig_t, :orig_h, :orig_w]


def load_cosmos_video_dit(path: str, dtype: torch.dtype = torch.bfloat16) -> CosmosPredict2VideoDiT:
    """Load cosmos_predict2_2B_video2world_*.safetensors purely with PyTorch."""
    assert_ram_for_file(path, "load_cosmos_video_dit")
    sd = safetensors_load_file(path, device="cpu")
    clean_sd: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if k.endswith("_extra_state"):
            continue
        nk = k
        for pref in ("model.diffusion_model.", "net."):
            if nk.startswith(pref):
                nk = nk[len(pref) :]
        clean_sd[nk] = v

    model_channels = int(clean_sd["x_embedder.proj.1.weight"].shape[0])
    in_ch = int(clean_sd["x_embedder.proj.1.weight"].shape[1]) // 4 - 1
    num_heads = 40 if model_channels == 5120 else (model_channels // 128)
    blk_ids = {int(k.split(".")[1]) for k in clean_sd if k.startswith("blocks.")}
    num_blocks = max(blk_ids) + 1 if blk_ids else 28

    with torch.device("meta"):
        model = CosmosPredict2VideoDiT(
            in_channels=in_ch,
            out_channels=16,
            model_channels=model_channels,
            num_blocks=num_blocks,
            num_heads=num_heads,
        )
    missing, _ = model.load_state_dict(clean_sd, strict=False, assign=True)
    real_missing = [m for m in missing if not m.endswith(("dim_spatial_range", "dim_temporal_range", "seq"))]
    if real_missing:
        raise RuntimeError(f"CosmosPredict2VideoDiT missing weights ({len(real_missing)}): {real_missing[:5]}")

    # Materialize non-persistent RoPE buffers on CPU
    hd = model_channels // num_heads
    dim_h = hd // 6 * 2
    dim_t = hd - 2 * dim_h
    model.pos_embedder.register_buffer("dim_spatial_range", torch.arange(0, dim_h, 2)[: (dim_h // 2)].float() / dim_h, persistent=False)
    model.pos_embedder.register_buffer("dim_temporal_range", torch.arange(0, dim_t, 2)[: (dim_t // 2)].float() / dim_t, persistent=False)
    model.to(dtype=dtype).eval()
    del sd, clean_sd
    gc.collect()
    # Skip duplicating ~704 MB of _qkv_fused weights on <=18 GB GPUs to preserve VRAM headroom
    try:
        if torch.cuda.is_available() and (torch.cuda.mem_get_info()[1] / (1024.0**3)) > 18.0:
            model.prepare_for_inference()
    except Exception:
        pass
    return model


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
    width: int = _UNSET,
    height: int = _UNSET,
    num_frames: int = _UNSET,
    steps: int = _UNSET,
    cfg: float = _UNSET,
    half_step_cfg: bool = _UNSET,
    use_teacache: bool = _UNSET,
    device: torch.device = _UNSET,
    dtype: torch.dtype = _UNSET,
    cancel_event: Any = _UNSET,
    emit_video_preview: Callable[[torch.Tensor, float, str, int, int], None] = _UNSET,
    cond_frame0_lat_in: torch.Tensor | None = None,
    sampler_name: str = _UNSET,
    liteca_mode: str = _UNSET,
    liteca_config: LiteCaConfig | None = _UNSET,
    *,
    config: VideoSamplingConfig | None = None,
) -> torch.Tensor:
    """
    Pure-PyTorch FLOW_COSMOS sampler for Cosmos-Predict2 2B Video2World (T2V & I2V).
    Returns final denoised 5D latent (B, 16, T_lat, H//8, W//8) in Wan21 process_in space.
    """
    legacy_config_args = {
        "width": width,
        "height": height,
        "num_frames": num_frames,
        "steps": steps,
        "cfg": cfg,
        "half_step_cfg": half_step_cfg,
        "use_teacache": use_teacache,
        "sampler_name": sampler_name,
        "liteca_mode": liteca_mode,
        "liteca_config": liteca_config,
    }
    if config is not None:
        if not isinstance(config, VideoSamplingConfig):
            raise TypeError(f"config must be a VideoSamplingConfig instance, got {type(config).__name__}")
        provided = [k for k, v in legacy_config_args.items() if v is not _UNSET]
        if provided:
            raise TypeError(
                f"Cannot specify both 'config' and legacy sampling argument(s): {', '.join(provided)}"
            )
        resolved = config
    else:
        required = ("width", "height", "num_frames", "steps", "cfg", "half_step_cfg", "use_teacache")
        missing = [k for k in required if legacy_config_args[k] is _UNSET]
        if missing:
            raise TypeError(
                f"sample_cosmos_video_streaming() missing required argument(s): {', '.join(missing)}"
            )
        optional_kwargs = {
            k: v
            for k, v in legacy_config_args.items()
            if k not in required and v is not _UNSET
        }
        resolved = VideoSamplingConfig(
            width=width,
            height=height,
            num_frames=num_frames,
            steps=steps,
            cfg=cfg,
            half_step_cfg=half_step_cfg,
            use_teacache=use_teacache,
            **optional_kwargs,
        )

    missing_runtime = [
        name
        for name, val in (
            ("device", device),
            ("dtype", dtype),
            ("cancel_event", cancel_event),
            ("emit_video_preview", emit_video_preview),
        )
        if val is _UNSET
    ]
    if missing_runtime:
        raise TypeError(
            f"sample_cosmos_video_streaming() missing required runtime argument(s): {', '.join(missing_runtime)}"
        )

    width = resolved.width
    height = resolved.height
    num_frames = resolved.num_frames
    steps = resolved.steps
    cfg = resolved.cfg
    half_step_cfg = resolved.half_step_cfg
    use_teacache = resolved.use_teacache
    sampler_name = resolved.sampler_name or "res_multistep"
    liteca_mode = resolved.liteca_mode
    liteca_config = resolved.liteca_config
    batch_size = len(seeds)
    t_lat = max(1, 1 + (max(1, int(num_frames)) - 1) // 4)
    lh, lw = height // 8, width // 8

    # Hard GPU-hang & OOM safety guard: prevent oversized 3D attention launches on <=16 GB GPUs
    if device.type == "cuda":
        apply_safe_vram_ceiling(0.75, reserve_gb=2.5)
        n_tokens = compute_video_token_count(width, height, num_frames) * max(1, batch_size)
        max_tokens = get_safe_video_token_limit()
        if n_tokens > max_tokens:
            raise RuntimeError(
                f"Blocked video generation ({num_frames}f @ {width}×{height}, batch={batch_size} -> {n_tokens:,} 3D tokens > safe GPU limit {max_tokens:,}). "
                f"Use 640×384 (up to 33 frames) or lower resolution/frames to prevent a GPU hang."
            )
        assert_memory_safe("cosmos_video_preflight")

    sigmas = build_cosmos_sigmas(steps)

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

    use_liteca = bool(use_teacache) and str(liteca_mode or "balanced").lower() != "off"
    lc_cfg: LiteCaConfig | None = None
    lc_sched: LiteCaSchedule | None = None
    cache_pos: LiteCaState | None = None
    cache_neg: LiteCaState | None = None
    if use_liteca:
        lc_cfg = liteca_config or LiteCaConfig.from_mode(liteca_mode, is_video=True)
        if lc_cfg.mode == "off":
            use_liteca = False
        else:
            t_flow_schedule = [float(s / (s + 1.0)) for s in sigmas[:-1]]
            lc_sched = LiteCaSchedule.from_dit(
                dit,
                t_flow_schedule,
                lc_cfg,
                include_zero_t=has_i2v,
                device=device,
                dtype=dtype,
            )
            cache_pos = LiteCaState(lc_sched, lc_cfg)
            cache_neg = LiteCaState(lc_sched, lc_cfg)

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

    try:
        with MemoryWatchdogContext(
            cancel_event=cancel_event,
            context="cosmos_video",
            check_gpu=(device.type == "cuda"),
            vram_fraction=0.75,
            vram_reserve_gb=2.5,
        ) as watchdog, torch.inference_mode():
            for step_i in range(steps):
                if cancel_event.is_set():
                    if watchdog.abort_reason:
                        raise RuntimeError(watchdog.abort_reason)
                    raise CancelledError("Cancelled")
                watchdog.check_or_raise(f"step_{step_i}")

                sigma = float(sigmas[step_i])
                sigma_next = float(sigmas[step_i + 1])
                t_flow = sigma / (sigma + 1.0)

                # Build per-frame timesteps (B, T_lat): 0.0 on I2V frame 0, t_flow on generated frames
                t_vec = torch.full((batch_size, t_lat), t_flow, device=device, dtype=torch.float32)
                x_model_in = x * (1.0 - t_flow)
                if has_i2v and frame0_clean is not None:
                    t_vec[:, 0] = 0.0
                    x_model_in[:, :, :1] = frame0_clean

                allow_cfg = has_distinct_cond and cfg > 1.01

                can_cache = False
                record_anchor = False
                if use_liteca and lc_cfg is not None and cache_pos is not None and cache_neg is not None:
                    is_final_polish = step_i >= max(0, steps - lc_cfg.polish_steps)
                    neg_ready = (not allow_cfg) or (cache_neg.anchor_step is not None and cache_neg.anchor_step == cache_pos.anchor_step)
                    errs = [e for e in (cache_pos.last_rel_error, cache_neg.last_rel_error if allow_cfg else None) if e is not None]
                    joint_err = max(errs) if errs else None
                    can_cache = neg_ready and should_skip_step(
                        step_i,
                        steps,
                        lc_cfg,
                        cache_pos.anchor_step,
                        last_rel_error=joint_err,
                    )
                    # Record anchors starting 2 steps before warmup ends so TTC is calibrated before first skip
                    record_anchor = (not is_final_polish) and (step_i >= max(0, lc_cfg.warmup_steps - 2))

                v_pos = dit(
                    x_model_in.to(dtype=dtype),
                    t_vec,
                    cond_pos,
                    cond_mask_inv=cond_mask_inv,
                    cache_state=(cache_pos if use_liteca else None),
                    use_cache=can_cache,
                    step_idx=step_i,
                    record_anchor=record_anchor,
                    has_i2v_frame0=has_i2v,
                ).float()
                x0_pos = x * (1.0 - t_flow) - v_pos * t_flow
                if has_i2v and frame0_clean is not None:
                    x0_pos[:, :, :1] = frame0_clean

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
                        cache_state=(cache_neg if use_liteca else None),
                        use_cache=can_cache,
                        step_idx=step_i,
                        record_anchor=record_anchor,
                        has_i2v_frame0=has_i2v,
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
    finally:
        if cache_pos is not None:
            cache_pos.clear()
        if cache_neg is not None:
            cache_neg.clear()
        if lc_sched is not None:
            lc_sched.clear()
        emergency_release_memory()

    return x
