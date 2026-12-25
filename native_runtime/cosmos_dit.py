"""
Standalone pure-PyTorch Cosmos Image DiT (Cosmos-Predict2 MiniTrainDIT + LLMAdapter).
Auto-detects 2B and 2.9B Cosmos-Image checkpoints directly from safetensors.
"""
from __future__ import annotations

import gc
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as safetensors_load_file

from gpu_accel import has_active_hooks
from resource_guard import assert_ram_for_file
from .liteca import LiteCaState


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    # Native F.rms_norm accumulates variance in FP32 internally without allocating full FP32 tensor copies.
    w = weight if weight.dtype == x.dtype else weight.to(dtype=x.dtype)
    return F.rms_norm(x, (x.shape[-1],), w, eps)


class SimpleRMSNorm(nn.Module):
    """Lightweight RMS normalization layer over the trailing channel dimension."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply RMS normalization to ``x``."""
        return _rms_norm(x, self.weight, self.eps)


def _safe_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_mask: torch.Tensor | None = None,
    q_chunk: int = 1024,
) -> torch.Tensor:
    """
    Chunked scaled_dot_product_attention for long 3D video sequences.
    Mathematically identical to monolithic SDPA, but breaks long attention launches
    (S > 2048) into short GPU kernels (q_chunk=1024) so AMD ROCm / amdgpu never hits
    a ring-timeout GPU hang or spikes scratch VRAM.
    """
    q_len = q.shape[-2]
    if q_len <= 2048 or q_len <= q_chunk:
        return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
    out = torch.empty_like(q)
    for start in range(0, q_len, q_chunk):
        end = min(start + q_chunk, q_len)
        m_slice = attn_mask[..., start:end, :] if (attn_mask is not None and attn_mask.ndim >= 2 and attn_mask.shape[-2] == q_len) else attn_mask
        out[..., start:end, :] = F.scaled_dot_product_attention(q[..., start:end, :], k, v, attn_mask=m_slice)
    return out


def apply_rms_rope_split_half(
    q: torch.Tensor,
    k: torch.Tensor,
    rope_cos_sin: tuple[torch.Tensor, torch.Tensor],
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fast pure-PyTorch RMSNorm + split-half RoPE using pre-split contiguous (cos, sin)."""
    cos, sin = rope_cos_sin

    def _one(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        b, n_h, d = orig_shape[0], orig_shape[-2], orig_shape[-1]
        # F.rms_norm accumulates variance in fp32 internally while avoiding full fp32 tensor copies!
        xn = F.rms_norm(x, (d,), w, eps).reshape(b, -1, n_h, 2, d // 2)
        x0, x1 = xn[..., 0, :], xn[..., 1, :]
        out0 = x0 * cos - x1 * sin
        out1 = x0 * sin + x1 * cos
        return torch.cat([out0, out1], dim=-1).reshape(orig_shape)

    return _one(q, q_weight), _one(k, k_weight)


class VideoRopePosition3DEmb(nn.Module):
    """3D axial rotary position embedding generator for video and image latents."""

    def __init__(
        self,
        head_dim: int,
        h_extrapolation_ratio: float = 4.0,
        w_extrapolation_ratio: float = 4.0,
        t_extrapolation_ratio: float = 1.0,
    ) -> None:
        super().__init__()
        dim_h = head_dim // 6 * 2
        dim_w = dim_h
        dim_t = head_dim - 2 * dim_h
        self.register_buffer("dim_spatial_range", torch.arange(0, dim_h, 2)[: (dim_h // 2)].float() / dim_h, persistent=False)
        self.register_buffer("dim_temporal_range", torch.arange(0, dim_t, 2)[: (dim_t // 2)].float() / dim_t, persistent=False)
        self.h_ntk_factor = h_extrapolation_ratio ** (dim_h / (dim_h - 2))
        self.w_ntk_factor = w_extrapolation_ratio ** (dim_w / (dim_w - 2))
        self.t_ntk_factor = t_extrapolation_ratio ** (dim_t / (dim_t - 2))

    def forward(self, x_B_T_H_W_D: torch.Tensor) -> torch.Tensor:
        """Compute 3D RoPE rotation matrices for the spatiotemporal grid of ``x_B_T_H_W_D``."""
        _, T, H, W, _ = x_B_T_H_W_D.shape
        device = x_B_T_H_W_D.device
        h_freqs = 1.0 / ((10000.0 * self.h_ntk_factor) ** self.dim_spatial_range.to(device))
        w_freqs = 1.0 / ((10000.0 * self.w_ntk_factor) ** self.dim_spatial_range.to(device))
        t_freqs = 1.0 / ((10000.0 * self.t_ntk_factor) ** self.dim_temporal_range.to(device))
        seq = torch.arange(max(H, W, T), dtype=torch.float32, device=device)

        eh = torch.outer(seq[:H], h_freqs)
        ew = torch.outer(seq[:W], w_freqs)
        et = torch.outer(seq[:T], t_freqs)

        eh = torch.stack([eh.cos(), -eh.sin(), eh.sin(), eh.cos()], dim=-1)
        ew = torch.stack([ew.cos(), -ew.sin(), ew.sin(), ew.cos()], dim=-1)
        et = torch.stack([et.cos(), -et.sin(), et.sin(), et.cos()], dim=-1)

        em = torch.cat(
            [
                et[:, None, None, :, :].expand(T, H, W, et.shape[1], 4),
                eh[None, :, None, :, :].expand(T, H, W, eh.shape[1], 4),
                ew[None, None, :, :, :].expand(T, H, W, ew.shape[1], 4),
            ],
            dim=-2,
        )
        return em.reshape(T * H * W, -1, 2, 2).float()


# ---------------------------------------------------------------------------
# MiniTrainDIT building blocks (matches Cosmos-Predict2 checkpoint state_dict keys 1:1)
# ---------------------------------------------------------------------------

class GPT2FeedForward(nn.Module):
    """Two-layer GELU feed-forward network used inside Cosmos DiT blocks."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.activation = nn.GELU()
        self.layer1 = nn.Linear(d_model, d_ff, bias=False)
        self.layer2 = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the feed-forward projection to ``x``."""
        return self.layer2(self.activation(self.layer1(x)))


class DiTAttention(nn.Module):
    """Multi-head self- or cross-attention block with QK RMSNorm, RoPE, and shared-KV support."""

    def __init__(self, query_dim: int, context_dim: int | None = None, n_heads: int = 16, head_dim: int = 128) -> None:
        super().__init__()
        self.is_selfattn = context_dim is None
        context_dim = query_dim if context_dim is None else context_dim
        inner_dim = head_dim * n_heads
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.heads = n_heads  # alias for xray.py / reverse_lens.py compatibility

        self.q_proj = nn.Linear(query_dim, inner_dim, bias=False)
        self.q_norm = SimpleRMSNorm(head_dim, eps=1e-6)
        self.k_proj = nn.Linear(context_dim, inner_dim, bias=False)
        self.k_norm = SimpleRMSNorm(head_dim, eps=1e-6)
        self.v_proj = nn.Linear(context_dim, inner_dim, bias=False)
        self.output_proj = nn.Linear(inner_dim, query_dim, bias=False)
        self.register_buffer("_qkv_fused", None, persistent=False)
        self._shared_kv: dict[str, Any] | None = None

    def prepare_fused_qkv(self) -> None:
        """Pre-materialize fused QKV weight buffer for self-attention (torch.compile / zero-guard safe)."""
        if not self.is_selfattn:
            return
        w_qkv = torch.cat([self.q_proj.weight, self.k_proj.weight, self.v_proj.weight], dim=0).detach().contiguous()
        self.register_buffer("_qkv_fused", w_qkv, persistent=False)

    def invalidate_fused_qkv(self) -> None:
        """Clear any pre-materialized fused QKV buffer."""
        self.register_buffer("_qkv_fused", None, persistent=False)

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor | None = None,
        rope_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Compute multi-head attention over ``x`` with optional ``context`` and RoPE embeddings."""
        if self.is_selfattn and context is None and self._qkv_fused is not None:
            # Fused 1-GEMM QKV projection for self-attention when pre-materialized
            qkv = F.linear(x, self._qkv_fused)
            q, k, v = qkv.chunk(3, dim=-1)
        else:
            ctx = x if context is None else context
            q = self.q_proj(x)
            k = self.k_proj(ctx)
            v = self.v_proj(ctx)

        q = q.reshape(*q.shape[:-1], self.n_heads, self.head_dim)
        k = k.reshape(*k.shape[:-1], self.n_heads, self.head_dim)
        v = v.reshape(*v.shape[:-1], self.n_heads, self.head_dim)

        skv = self._shared_kv if self.is_selfattn else None
        q_norm_pre: torch.Tensor | None = None
        k_norm_pre: torch.Tensor | None = None

        if self.is_selfattn and rope_emb is not None:
            if skv is not None and skv.get("position_free", True):
                q_norm_pre = F.rms_norm(q, (self.head_dim,), self.q_norm.weight, self.q_norm.eps)
                k_norm_pre = F.rms_norm(k, (self.head_dim,), self.k_norm.weight, self.k_norm.eps)
            q, k = apply_rms_rope_split_half(q, k, rope_emb, self.q_norm.weight, self.k_norm.weight, self.q_norm.eps)
        else:
            q = self.q_norm(q)
            k = self.k_norm(k)

        b = q.shape[0]
        q_sdpa = q.reshape(b, -1, self.n_heads, self.head_dim).transpose(1, 2)
        k_sdpa = k.reshape(b, -1, self.n_heads, self.head_dim).transpose(1, 2)
        v_sdpa = v.reshape(b, -1, self.n_heads, self.head_dim).transpose(1, 2)

        if skv is not None:
            mode = skv.get("mode")
            bid = skv.get("block_idx", 0)
            bank = skv.get("bank")
            pos_free = bool(skv.get("position_free", True))
            if mode == "record" and bank is not None:
                k_store = (
                    k_norm_pre.reshape(b, -1, self.n_heads, self.head_dim).transpose(1, 2)
                    if (pos_free and k_norm_pre is not None)
                    else k_sdpa
                )
                # Store anchor slice 0 (1, H, S, D)
                bank[bid] = (k_store[:1].detach(), v_sdpa[:1].detach())
                out = _safe_sdpa(q_sdpa, k_sdpa, v_sdpa)
            elif mode == "inject" and bank is not None and bid in bank:
                k_ref, v_ref = bank[bid]
                k_ref = k_ref.to(device=k_sdpa.device, dtype=k_sdpa.dtype).expand(b, -1, -1, -1)
                v_ref = v_ref.to(device=v_sdpa.device, dtype=v_sdpa.dtype).expand(b, -1, -1, -1)
                alpha = float(skv.get("alpha", 0.35))
                ref_bias = float(skv.get("ref_bias", -0.5))
                style = str(skv.get("style", "hybrid"))
                if style == "blend" and pos_free and q_norm_pre is not None:
                    q_nf = q_norm_pre.reshape(b, -1, self.n_heads, self.head_dim).transpose(1, 2)
                    out_self = F.scaled_dot_product_attention(q_sdpa, k_sdpa, v_sdpa)
                    out_ref = F.scaled_dot_product_attention(q_nf, k_ref, v_ref)
                    out = (1.0 - alpha) * out_self + alpha * out_ref
                elif style == "hybrid" and pos_free and q_norm_pre is not None:
                    # RoPE self-attention logits + position-free semantic reference logits in one unified softmax!
                    q_nf = q_norm_pre.reshape(b, -1, self.n_heads, self.head_dim).transpose(1, 2)
                    scale = 1.0 / math.sqrt(self.head_dim)
                    logits_self = torch.matmul(q_sdpa, k_sdpa.transpose(-2, -1)) * scale
                    logits_ref = torch.matmul(q_nf, k_ref.transpose(-2, -1)) * scale + ref_bias
                    logits = torch.cat([logits_self, logits_ref], dim=-1)
                    probs = F.softmax(logits.float(), dim=-1).to(dtype=v_sdpa.dtype)
                    v_all = torch.cat([v_sdpa, v_ref], dim=-2)
                    out = torch.matmul(probs, v_all)
                else:
                    # Standard concatenated RoPE KV with logit bias on ref tokens
                    k_all = torch.cat([k_sdpa, k_ref], dim=-2)
                    v_all = torch.cat([v_sdpa, v_ref], dim=-2)
                    s_self = k_sdpa.shape[-2]
                    s_ref = k_ref.shape[-2]
                    mask = torch.zeros((1, 1, 1, s_self + s_ref), device=q_sdpa.device, dtype=q_sdpa.dtype)
                    mask[..., s_self:] = ref_bias
                    out = _safe_sdpa(q_sdpa, k_all, v_all, attn_mask=mask)
            else:
                out = _safe_sdpa(q_sdpa, k_sdpa, v_sdpa)
        else:
            out = _safe_sdpa(q_sdpa, k_sdpa, v_sdpa)
        out = out.transpose(1, 2).reshape(*x.shape[:-1], self.n_heads * self.head_dim)
        return self.output_proj(out)


class Timesteps(nn.Module):
    """Sinusoidal timestep encoder producing cosine/sine embeddings."""

    def __init__(self, num_channels: int) -> None:
        super().__init__()
        self.num_channels = num_channels

    def forward(self, timesteps_B_T: torch.Tensor) -> torch.Tensor:
        """Encode scalar or per-frame timesteps into sinusoidal feature vectors."""
        timesteps = timesteps_B_T.flatten().float()
        half_dim = self.num_channels // 2
        exponent = -math.log(10000) * torch.arange(half_dim, dtype=torch.float32, device=timesteps.device) / half_dim
        emb = timesteps[:, None] * torch.exp(exponent)[None, :]
        emb = torch.cat([emb.cos(), emb.sin()], dim=-1)
        return emb.view(timesteps_B_T.shape[0], timesteps_B_T.shape[1], -1)


class TimestepEmbedding(nn.Module):
    """Two-layer MLP projecting sinusoidal timestep embeddings with optional AdaLN-LoRA output."""

    def __init__(self, in_features: int, out_features: int, use_adaln_lora: bool = True) -> None:
        super().__init__()
        self.use_adaln_lora = use_adaln_lora
        self.linear_1 = nn.Linear(in_features, out_features, bias=not use_adaln_lora)
        self.activation = nn.SiLU()
        self.linear_2 = nn.Linear(out_features, 3 * out_features if use_adaln_lora else out_features, bias=False)

    def forward(self, sample: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Project ``sample`` and return ``(t_emb, adaln_lora)``."""
        emb = self.linear_2(self.activation(self.linear_1(sample)))
        if self.use_adaln_lora:
            return sample, emb
        return emb, None


class _PatchRearrange(nn.Module):
    def __init__(self, r: int, m: int, n: int) -> None:
        super().__init__()
        self.r = r
        self.m = m
        self.n = n

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Rearrange a 5D latent tensor into patchified spatiotemporal tokens."""
        b, c, tr, hm, wn = x.shape
        t, h, w = tr // self.r, hm // self.m, wn // self.n
        return (
            x.reshape(b, c, t, self.r, h, self.m, w, self.n)
            .permute(0, 2, 4, 6, 1, 3, 5, 7)
            .reshape(b, t, h, w, c * self.r * self.m * self.n)
        )


class PatchEmbed(nn.Module):
    """Spatiotemporal patch embedding layer for 5D Cosmos latents."""

    def __init__(self, spatial_patch_size: int, temporal_patch_size: int, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            _PatchRearrange(temporal_patch_size, spatial_patch_size, spatial_patch_size),
            nn.Linear(in_channels * spatial_patch_size * spatial_patch_size * temporal_patch_size, out_channels, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Patchify and linearly project the 5D latent input ``x``."""
        return self.proj(x)


class FinalLayer(nn.Module):
    """AdaLN-modulated output projection mapping DiT hidden states back to patch space."""

    def __init__(self, hidden_size: int, spatial_patch_size: int, temporal_patch_size: int, out_channels: int, adaln_lora_dim: int = 256) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.layer_norm = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, spatial_patch_size * spatial_patch_size * temporal_patch_size * out_channels, bias=False)
        self.adaln_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, adaln_lora_dim, bias=False),
            nn.Linear(adaln_lora_dim, 2 * hidden_size, bias=False),
        )

    def forward(self, x: torch.Tensor, emb: torch.Tensor, adaln_lora: torch.Tensor) -> torch.Tensor:
        """Modulate and project ``x`` into output patch channels."""
        shift, scale = (self.adaln_modulation(emb) + adaln_lora[:, :, : 2 * self.hidden_size]).chunk(2, dim=-1)
        shift = shift.view(shift.shape[0], shift.shape[1], 1, 1, -1)
        scale = scale.view(scale.shape[0], scale.shape[1], 1, 1, -1)
        return self.linear(self.layer_norm(x) * (1 + scale) + shift)


class DiTBlock(nn.Module):
    """Transformer block combining AdaLN-modulated self-attention, cross-attention, and MLP."""

    def __init__(self, x_dim: int, context_dim: int, num_heads: int, mlp_ratio: float = 4.0, adaln_lora_dim: int = 256) -> None:
        super().__init__()
        self.layer_norm_self_attn = nn.LayerNorm(x_dim, elementwise_affine=False, eps=1e-6)
        self.self_attn = DiTAttention(x_dim, None, num_heads, x_dim // num_heads)
        self.layer_norm_cross_attn = nn.LayerNorm(x_dim, elementwise_affine=False, eps=1e-6)
        self.cross_attn = DiTAttention(x_dim, context_dim, num_heads, x_dim // num_heads)
        self.layer_norm_mlp = nn.LayerNorm(x_dim, elementwise_affine=False, eps=1e-6)
        self.mlp = GPT2FeedForward(x_dim, int(x_dim * mlp_ratio))

        self.adaln_modulation_self_attn = nn.Sequential(nn.SiLU(), nn.Linear(x_dim, adaln_lora_dim, bias=False), nn.Linear(adaln_lora_dim, 3 * x_dim, bias=False))
        self.adaln_modulation_cross_attn = nn.Sequential(nn.SiLU(), nn.Linear(x_dim, adaln_lora_dim, bias=False), nn.Linear(adaln_lora_dim, 3 * x_dim, bias=False))
        self.adaln_modulation_mlp = nn.Sequential(nn.SiLU(), nn.Linear(x_dim, adaln_lora_dim, bias=False), nn.Linear(adaln_lora_dim, 3 * x_dim, bias=False))

    def forward(
        self,
        x: torch.Tensor,
        emb: torch.Tensor,
        context: torch.Tensor,
        rope_emb: torch.Tensor,
        adaln_lora: torch.Tensor,
    ) -> torch.Tensor:
        """Run one DiT block pass over ``x`` conditioned on ``emb`` and ``context``."""
        residual_dtype = x.dtype
        compute_dtype = emb.dtype

        s_sa, sc_sa, g_sa = (self.adaln_modulation_self_attn(emb) + adaln_lora).chunk(3, dim=-1)
        s_ca, sc_ca, g_ca = (self.adaln_modulation_cross_attn(emb) + adaln_lora).chunk(3, dim=-1)
        s_ml, sc_ml, g_ml = (self.adaln_modulation_mlp(emb) + adaln_lora).chunk(3, dim=-1)

        def _b(t: torch.Tensor) -> torch.Tensor:
            return t.view(t.shape[0], t.shape[1], 1, 1, -1)

        h = (self.layer_norm_self_attn(x.to(compute_dtype)) * (1 + _b(sc_sa)) + _b(s_sa)).to(compute_dtype)
        x = x + (_b(g_sa) * self.self_attn(h, rope_emb=rope_emb)).to(residual_dtype)

        h = (self.layer_norm_cross_attn(x.to(compute_dtype)) * (1 + _b(sc_ca)) + _b(s_ca)).to(compute_dtype)
        x = x + (_b(g_ca) * self.cross_attn(h, context=context)).to(residual_dtype)

        h = (self.layer_norm_mlp(x.to(compute_dtype)) * (1 + _b(sc_ml)) + _b(s_ml)).to(compute_dtype)
        x = x + (_b(g_ml) * self.mlp(h)).to(residual_dtype)
        return x

    def forward_with_liteca(
        self,
        x: torch.Tensor,
        emb: torch.Tensor,
        context: torch.Tensor,
        rope_emb: tuple[torch.Tensor, torch.Tensor],
        adaln_lora: torch.Tensor,
        liteca_acc: LiteCaState,
        block_offset: int,
    ) -> torch.Tensor:
        """Anchor-step forward that accumulates (g_m, f_m) into LiteCaState in-place."""
        residual_dtype = x.dtype
        compute_dtype = emb.dtype

        s_sa, sc_sa, g_sa = (self.adaln_modulation_self_attn(emb) + adaln_lora).chunk(3, dim=-1)
        s_ca, sc_ca, g_ca = (self.adaln_modulation_cross_attn(emb) + adaln_lora).chunk(3, dim=-1)
        s_ml, sc_ml, g_ml = (self.adaln_modulation_mlp(emb) + adaln_lora).chunk(3, dim=-1)

        def _b(t: torch.Tensor) -> torch.Tensor:
            return t.view(t.shape[0], t.shape[1], 1, 1, -1)

        mod_base = 3 * int(block_offset)

        h = (self.layer_norm_self_attn(x.to(compute_dtype)) * (1 + _b(sc_sa)) + _b(s_sa)).to(compute_dtype)
        g_sa_b = _b(g_sa)
        out_sa = self.self_attn(h, rope_emb=rope_emb)
        del h
        if liteca_acc._defer_c_res:
            x = x + (g_sa_b * out_sa).to(residual_dtype)
            liteca_acc.accumulate(mod_base, g_sa_b, out_sa)
        else:
            gated_sa = (g_sa_b * out_sa).to(residual_dtype)
            x = x + gated_sa
            liteca_acc.accumulate(mod_base, g_sa_b, out_sa, gated_out=gated_sa)
            del gated_sa
        del out_sa

        h = (self.layer_norm_cross_attn(x.to(compute_dtype)) * (1 + _b(sc_ca)) + _b(s_ca)).to(compute_dtype)
        g_ca_b = _b(g_ca)
        out_ca = self.cross_attn(h, context=context)
        del h
        if liteca_acc._defer_c_res:
            x = x + (g_ca_b * out_ca).to(residual_dtype)
            liteca_acc.accumulate(mod_base + 1, g_ca_b, out_ca)
        else:
            gated_ca = (g_ca_b * out_ca).to(residual_dtype)
            x = x + gated_ca
            liteca_acc.accumulate(mod_base + 1, g_ca_b, out_ca, gated_out=gated_ca)
            del gated_ca
        del out_ca

        h = (self.layer_norm_mlp(x.to(compute_dtype)) * (1 + _b(sc_ml)) + _b(s_ml)).to(compute_dtype)
        g_ml_b = _b(g_ml)
        out_ml = self.mlp(h)
        del h
        if liteca_acc._defer_c_res:
            x = x + (g_ml_b * out_ml).to(residual_dtype)
            liteca_acc.accumulate(mod_base + 2, g_ml_b, out_ml)
        else:
            gated_ml = (g_ml_b * out_ml).to(residual_dtype)
            x = x + gated_ml
            liteca_acc.accumulate(mod_base + 2, g_ml_b, out_ml, gated_out=gated_ml)
            del gated_ml
        del out_ml
        return x


# ---------------------------------------------------------------------------
# Cosmos LLMAdapter (Qwen3 hidden states + T5 token IDs -> 512 cross-attn tokens)
# ---------------------------------------------------------------------------

def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    d2 = x.shape[-1] // 2
    return torch.cat((-x[..., d2:], x[..., :d2]), dim=-1)


def _apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return (x * cos.unsqueeze(1)) + (_rotate_half(x) * sin.unsqueeze(1))


class AdapterRotary(nn.Module):
    """1D rotary position embedding generator for the Cosmos LLM adapter."""

    def __init__(self, head_dim: int) -> None:
        super().__init__()
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    @torch.no_grad()
    def forward(self, x: torch.Tensor, pos_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(cos, sin)`` rotary tables for ``pos_ids`` matching ``x``'s device and dtype."""
        inv = self.inv_freq[None, :, None].float().expand(pos_ids.shape[0], -1, 1).to(x.device)
        freqs = (inv @ pos_ids[:, None, :].float()).transpose(1, 2)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(x.dtype), emb.sin().to(x.dtype)


class AdapterAttention(nn.Module):
    """Multi-head attention layer used inside Cosmos ``LLMAdapter`` blocks."""

    def __init__(self, query_dim: int, context_dim: int, n_heads: int, head_dim: int) -> None:
        super().__init__()
        inner = n_heads * head_dim
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.q_proj = nn.Linear(query_dim, inner, bias=False)
        self.q_norm = SimpleRMSNorm(head_dim, eps=1e-6)
        self.k_proj = nn.Linear(context_dim, inner, bias=False)
        self.k_norm = SimpleRMSNorm(head_dim, eps=1e-6)
        self.v_proj = nn.Linear(context_dim, inner, bias=False)
        self.o_proj = nn.Linear(inner, query_dim, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor | None = None,
        pos_q: tuple[torch.Tensor, torch.Tensor] | None = None,
        pos_k: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Compute rotary self- or cross-attention over ``x`` and optional ``context``."""
        ctx = x if context is None else context
        q = self.q_norm(self.q_proj(x).view(*x.shape[:-1], self.n_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(ctx).view(*ctx.shape[:-1], self.n_heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(ctx).view(*ctx.shape[:-1], self.n_heads, self.head_dim).transpose(1, 2)
        if pos_q is not None and pos_k is not None:
            q = _apply_rotary(q, *pos_q)
            k = _apply_rotary(k, *pos_k)
        out = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(*x.shape[:-1], -1).contiguous()
        return self.o_proj(out)


class AdapterBlock(nn.Module):
    """Transformer block aligning LLM hidden states with target token embeddings."""

    def __init__(self, source_dim: int = 1024, model_dim: int = 1024, num_heads: int = 16, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        hd = model_dim // num_heads
        self.norm_self_attn = SimpleRMSNorm(model_dim, eps=1e-6)
        self.self_attn = AdapterAttention(model_dim, model_dim, num_heads, hd)
        self.norm_cross_attn = SimpleRMSNorm(model_dim, eps=1e-6)
        self.cross_attn = AdapterAttention(model_dim, source_dim, num_heads, hd)
        self.norm_mlp = SimpleRMSNorm(model_dim, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(model_dim, int(model_dim * mlp_ratio)),
            nn.GELU(),
            nn.Linear(int(model_dim * mlp_ratio), model_dim),
        )

    def forward(self, x: torch.Tensor, context: torch.Tensor, pos_q: Any, pos_k: Any) -> torch.Tensor:
        """Run self-attention, cross-attention to ``context``, and the MLP residual branch."""
        x = x + self.self_attn(self.norm_self_attn(x), pos_q=pos_q, pos_k=pos_q)
        x = x + self.cross_attn(self.norm_cross_attn(x), context=context, pos_q=pos_q, pos_k=pos_k)
        x = x + self.mlp(self.norm_mlp(x))
        return x


class LLMAdapter(nn.Module):
    """Cross-attention adapter translating Qwen3 hidden states and T5 token IDs into DiT conditioning."""

    def __init__(self, source_dim: int = 1024, target_dim: int = 1024, model_dim: int = 1024, num_layers: int = 6, num_heads: int = 16) -> None:
        super().__init__()
        self.embed = nn.Embedding(32128, target_dim)
        self.in_proj = nn.Linear(target_dim, model_dim) if model_dim != target_dim else nn.Identity()
        self.rotary_emb = AdapterRotary(model_dim // num_heads)
        self.blocks = nn.ModuleList([AdapterBlock(source_dim, model_dim, num_heads) for _ in range(num_layers)])
        self.out_proj = nn.Linear(model_dim, target_dim)
        self.norm = SimpleRMSNorm(target_dim, eps=1e-6)

    def forward(self, source_hidden: torch.Tensor, target_ids: torch.Tensor) -> torch.Tensor:
        """Project ``source_hidden`` and ``target_ids`` into cross-attention conditioning tokens."""
        x = self.in_proj(self.embed(target_ids).to(dtype=source_hidden.dtype))
        pos_q = self.rotary_emb(x, torch.arange(x.shape[1], device=x.device).unsqueeze(0))
        pos_k = self.rotary_emb(x, torch.arange(source_hidden.shape[1], device=x.device).unsqueeze(0))
        for blk in self.blocks:
            x = blk(x, source_hidden, pos_q, pos_k)
        return self.norm(self.out_proj(x))


class _BlockSegment(nn.Module):
    """Sequential runner over a contiguous slice of DiTBlocks (cleanly compilable for TeaCache)."""

    def __init__(self, blocks: list[nn.Module]) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(blocks)

    def forward(
        self,
        h: torch.Tensor,
        t_emb: torch.Tensor,
        context: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        adaln_lora: torch.Tensor,
    ) -> torch.Tensor:
        """Run all DiT blocks in this segment sequentially."""
        rope = (rope_cos, rope_sin)
        for blk in self.blocks:
            h = blk(h, t_emb, context, rope, adaln_lora)
        return h


class CosmosImageDiT(nn.Module):
    """Standalone Cosmos Image DiT (Cosmos-Predict2 MiniTrainDIT + LLMAdapter)."""

    def __init__(
        self,
        in_channels: int = 16,
        out_channels: int = 16,
        model_channels: int = 2048,
        num_blocks: int = 28,
        num_heads: int = 16,
        crossattn_emb_channels: int = 1024,
        patch_spatial: int = 2,
        patch_temporal: int = 1,
        concat_padding_mask: bool = True,
        adaln_lora_dim: int = 256,
        adapter_layers: int = 6,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.model_channels = model_channels
        self.patch_spatial = patch_spatial
        self.patch_temporal = patch_temporal
        self.concat_padding_mask = concat_padding_mask

        self.x_embedder = PatchEmbed(patch_spatial, patch_temporal, in_channels + int(concat_padding_mask), model_channels)
        self.t_embedder = nn.Sequential(Timesteps(model_channels), TimestepEmbedding(model_channels, model_channels, use_adaln_lora=True))
        self.t_embedding_norm = SimpleRMSNorm(model_channels, eps=1e-6)
        self.pos_embedder = VideoRopePosition3DEmb(head_dim=model_channels // num_heads, h_extrapolation_ratio=4.0, w_extrapolation_ratio=4.0, t_extrapolation_ratio=1.0)
        self.blocks = nn.ModuleList([DiTBlock(model_channels, crossattn_emb_channels, num_heads, 4.0, adaln_lora_dim) for _ in range(num_blocks)])
        self.final_layer = FinalLayer(model_channels, patch_spatial, patch_temporal, out_channels, adaln_lora_dim)
        self.llm_adapter = LLMAdapter(source_dim=crossattn_emb_channels, target_dim=crossattn_emb_channels, model_dim=crossattn_emb_channels, num_layers=adapter_layers, num_heads=16)
        self._rope_cache: dict[tuple[Any, ...], tuple[torch.Tensor, torch.Tensor]] = {}
        self._compiled_segments: dict[tuple[int, int], Any] = {}
        self._compile_enabled: bool = False
        self._compile_mode: str = "default"
        self._compile_dynamic: bool = True

    def prepare_for_inference(self) -> None:
        """Pre-materialize fused self-attention QKV buffers across all DiT blocks."""
        for blk in self.blocks:
            blk.self_attn.prepare_fused_qkv()

    def enable_compile(self, mode: str = "default", dynamic: bool = True) -> None:
        """Enable hook-safe torch.compile over TeaCache block segments (CUDA & ROCm)."""
        self.prepare_for_inference()
        self._compile_mode = mode
        self._compile_dynamic = dynamic
        self._compile_enabled = True
        self._compiled_segments.clear()

    def disable_compile(self) -> None:
        """Disable compiled block execution and clear cached compiled segments."""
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
        for bi in range(start, end):
            h = self.blocks[bi](h, t_emb, context, rope, adaln_lora)
        return h

    def preprocess_text_embeds(self, text_embeds: torch.Tensor, text_ids: torch.Tensor, t5_weights: torch.Tensor | None = None, pad_to: int = 512) -> torch.Tensor:
        """Run the LLM adapter, optional weighting, and padding on text conditioning."""
        out = self.llm_adapter(text_embeds, text_ids)
        if t5_weights is not None:
            out = out * t5_weights.to(out)
        if pad_to > 0 and out.shape[1] < pad_to:
            out = F.pad(out, (0, 0, 0, pad_to - out.shape[1]))
        return out

    def unpatchify(self, x: torch.Tensor) -> torch.Tensor:
        """Restore patchified DiT output tokens back to 5D latent shape ``(B, C, T, H, W)``."""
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
        x: torch.Tensor,
        timesteps: torch.Tensor,
        context: torch.Tensor,
        *,
        cache_state: LiteCaState | None = None,
        use_cache: bool = False,
        step_idx: int = 0,
        record_anchor: bool = True,
    ) -> torch.Tensor:
        """Predict denoised output over 5D latent ``x`` for ``timesteps`` and ``context``."""
        orig_t, orig_h, orig_w = x.shape[2], x.shape[3], x.shape[4]
        pad_h = (self.patch_spatial - (orig_h % self.patch_spatial)) % self.patch_spatial
        pad_w = (self.patch_spatial - (orig_w % self.patch_spatial)) % self.patch_spatial
        pad_t = (self.patch_temporal - (orig_t % self.patch_temporal)) % self.patch_temporal
        if pad_h or pad_w or pad_t:
            x = F.pad(x, (0, pad_w, 0, pad_h, 0, pad_t))

        if self.concat_padding_mask:
            pm = torch.zeros((x.shape[0], 1, x.shape[2], x.shape[3], x.shape[4]), dtype=x.dtype, device=x.device)
            x_in = torch.cat([x, pm], dim=1)
        else:
            x_in = x

        h = self.x_embedder(x_in)
        rope = self._get_rope(h)

        t_in = timesteps.unsqueeze(1) if timesteps.ndim == 1 else timesteps
        t_emb, adaln_lora = self.t_embedder[1](self.t_embedder[0](t_in).to(h.dtype))
        t_emb = self.t_embedding_norm(t_emb)

        if h.dtype == torch.float16:
            h = h.float()

        n_b = len(self.blocks)
        has_skv = any(blk.self_attn._shared_kv is not None for blk in self.blocks)
        use_compiled = self._compile_enabled and (h.device.type == "cuda") and (not has_active_hooks(self.blocks)) and (not has_skv)

        if isinstance(cache_state, LiteCaState):
            c_start, c_end = cache_state.cache_range
            h = self._run_block_range(0, c_start, h, t_emb, context, rope, adaln_lora, use_compiled)
            if use_cache and cache_state.can_predict(h.shape):
                h = h + cache_state.predict_delta(step_idx, has_i2v_frame0=False)
            elif record_anchor:
                h_mid_in = h
                cache_state.begin_anchor(h_mid_in, step_idx, has_i2v_frame0=False, defer_c_res=True)
                for bi in range(c_start, c_end):
                    h = self.blocks[bi].forward_with_liteca(
                        h, t_emb, context, rope, adaln_lora, cache_state, bi - c_start
                    )
                cache_state.finish_anchor(true_delta=(h - h_mid_in).detach())
            else:
                h = self._run_block_range(c_start, c_end, h, t_emb, context, rope, adaln_lora, use_compiled)
            h = self._run_block_range(c_end, n_b, h, t_emb, context, rope, adaln_lora, use_compiled)
        elif use_compiled:
            h = self._run_block_range(0, n_b, h, t_emb, context, rope, adaln_lora, True)
        else:
            for blk in self.blocks:
                h = blk(h, t_emb, context, rope, adaln_lora)

        out = self.final_layer(h.to(context.dtype), t_emb, adaln_lora)
        return self.unpatchify(out)[:, :, :orig_t, :orig_h, :orig_w]


def load_cosmos_image_dit(path: str, dtype: torch.dtype = torch.bfloat16) -> CosmosImageDiT:
    """Load any local Cosmos-Image 2B / 2.9B .safetensors checkpoint purely with PyTorch."""
    assert_ram_for_file(path, "load_cosmos_image_dit")
    sd = safetensors_load_file(path, device="cpu")
    # Support optional "model.diffusion_model." prefix if present
    clean_sd: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if k.startswith("model.diffusion_model."):
            clean_sd[k[len("model.diffusion_model.") :]] = v
        elif k.startswith("net."):
            clean_sd[k[len("net.") :]] = v
        else:
            clean_sd[k] = v

    model_channels = int(clean_sd["x_embedder.proj.1.weight"].shape[0])
    in_ch = int(clean_sd["x_embedder.proj.1.weight"].shape[1]) // 4 - 1
    num_heads = 40 if model_channels == 5120 else (model_channels // 128)
    block_ids = {int(k.split(".")[1]) for k in clean_sd if k.startswith("blocks.")}
    num_blocks = max(block_ids) + 1 if block_ids else 28
    ad_ids = {int(k.split(".")[2]) for k in clean_sd if k.startswith("llm_adapter.blocks.")}
    adapter_layers = max(ad_ids) + 1 if ad_ids else 6

    with torch.device("meta"):
        model = CosmosImageDiT(
            in_channels=in_ch,
            out_channels=16,
            model_channels=model_channels,
            num_blocks=num_blocks,
            num_heads=num_heads,
            adapter_layers=adapter_layers,
        )
    missing, _unexpected = model.load_state_dict(clean_sd, strict=False, assign=True)
    real_missing = [m for m in missing if not m.endswith(("dim_spatial_range", "dim_temporal_range", "inv_freq"))]
    if real_missing:
        raise RuntimeError(f"CosmosImageDiT missing weights ({len(real_missing)}): {real_missing[:5]}")
    # Always materialize non-persistent RoPE buffers on CPU (meta context leaves them on meta device)
    hd = model_channels // num_heads
    dim_h = hd // 6 * 2
    dim_t = hd - 2 * dim_h
    model.pos_embedder.register_buffer("dim_spatial_range", torch.arange(0, dim_h, 2)[: (dim_h // 2)].float() / dim_h, persistent=False)
    model.pos_embedder.register_buffer("dim_temporal_range", torch.arange(0, dim_t, 2)[: (dim_t // 2)].float() / dim_t, persistent=False)
    ad_hd = 1024 // 16
    model.llm_adapter.rotary_emb.register_buffer("inv_freq", 1.0 / (10000.0 ** (torch.arange(0, ad_hd, 2, dtype=torch.float32) / ad_hd)), persistent=False)

    model.to(dtype=dtype).eval()
    del sd, clean_sd
    gc.collect()
    # Only pre-materialize duplicate _qkv_fused buffers (~0.7–1.0 GB) when VRAM > 18 GB
    try:
        if torch.cuda.is_available() and (torch.cuda.mem_get_info()[1] / (1024.0**3)) > 18.0:
            model.prepare_for_inference()
    except Exception:
        pass
    return model


__all__ = [
    "SimpleRMSNorm",
    "apply_rms_rope_split_half",
    "VideoRopePosition3DEmb",
    "GPT2FeedForward",
    "DiTAttention",
    "Timesteps",
    "TimestepEmbedding",
    "PatchEmbed",
    "FinalLayer",
    "DiTBlock",
    "AdapterRotary",
    "AdapterAttention",
    "AdapterBlock",
    "LLMAdapter",
    "CosmosImageDiT",
    "load_cosmos_image_dit",
]

