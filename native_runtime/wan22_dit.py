"""
Standalone pure-PyTorch Wan 2.2 TI2V-5B Diffusion Transformer.

Checkpoint loading lives in `native_runtime.wan22_loader` and flow-matching video
sampling lives in `native_runtime.wan22_sampler`; both are re-exported here for
backward compatibility.
"""
from __future__ import annotations

import math
import os
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from .gguf_loader import GGUFLinear
from .torch_primitives import BaseRMSNorm


def _should_drain_gpu_ring(device: torch.device, t_lat: int) -> bool:
    """Return True only when Wan 2.2 DiT blocks should drain the GPU ring for desktop responsiveness."""
    if device.type != "cuda" or t_lat <= 1:
        return False
    override = os.environ.get("MAGIC_MIRROR_WAN22_RING_DRAIN", "").strip().lower()
    if override in ("1", "true", "yes", "on"):
        return True
    if override in ("0", "false", "no", "off"):
        return False
    if not sys.platform.startswith("linux"):
        return False
    if not getattr(torch.version, "hip", None):
        return False
    return bool(os.environ.get("DISPLAY", "").strip() or os.environ.get("WAYLAND_DISPLAY", "").strip())


def sinusoidal_embedding_1d(dim: int, position: torch.Tensor) -> torch.Tensor:
    """Official Wan 2.x 1D sinusoidal timestep embedding (cos first, then sin)."""
    half = dim // 2
    pos = position.float()
    freqs = torch.pow(10000.0, -torch.arange(half, device=pos.device, dtype=torch.float32) / half)
    angles = torch.outer(pos, freqs)
    return torch.cat([torch.cos(angles), torch.sin(angles)], dim=1)


def _use_fp32_modulation() -> bool:
    """Return True when strict FP32 LayerNorm and modulation accumulation is requested via env var."""
    override = os.environ.get("MAGIC_MIRROR_WAN22_FP32_MODULATION", "").strip().lower()
    return override in ("1", "true", "yes", "on")


class WanRMSNorm(BaseRMSNorm):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__(
            dim,
            eps=eps,
            cast_mode="native",
            weight_dtype=torch.bfloat16,
            requires_grad=False,
        )


class WanFP32LayerNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6, affine: bool = False) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.affine = affine
        if affine:
            self.weight: nn.Parameter | None = nn.Parameter(torch.ones(dim, dtype=torch.float32), requires_grad=False)
            self.bias: nn.Parameter | None = nn.Parameter(torch.zeros(dim, dtype=torch.float32), requires_grad=False)
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if _use_fp32_modulation():
            w = self.weight.to(device=x.device, dtype=torch.float32) if self.weight is not None else None
            b = self.bias.to(device=x.device, dtype=torch.float32) if self.bias is not None else None
            return F.layer_norm(x.float(), (self.dim,), w, b, self.eps)
        w = (
            self.weight
            if (self.weight is not None and self.weight.device == x.device and self.weight.dtype == x.dtype)
            else (self.weight.to(device=x.device, dtype=x.dtype) if self.weight is not None else None)
        )
        b = (
            self.bias
            if (self.bias is not None and self.bias.device == x.device and self.bias.dtype == x.dtype)
            else (self.bias.to(device=x.device, dtype=x.dtype) if self.bias is not None else None)
        )
        return F.layer_norm(x, (self.dim,), w, b, self.eps)


def _apply_wan_rope(x: torch.Tensor, freqs_cos: torch.Tensor, freqs_sin: torch.Tensor) -> torch.Tensor:
    """
    Apply Wan 3D RoPE to x of shape (B, S, H, D) in `x.dtype`.
    freqs_cos / freqs_sin have shape (1, S, 1, D // 2).
    """
    cos = (
        freqs_cos
        if (freqs_cos.device == x.device and freqs_cos.dtype == x.dtype)
        else freqs_cos.to(device=x.device, dtype=x.dtype)
    )
    sin = (
        freqs_sin
        if (freqs_sin.device == x.device and freqs_sin.dtype == x.dtype)
        else freqs_sin.to(device=x.device, dtype=x.dtype)
    )
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)


class WanSelfAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q = GGUFLinear(dim, dim, bias=True)
        self.k = GGUFLinear(dim, dim, bias=True)
        self.v = GGUFLinear(dim, dim, bias=True)
        self.o = GGUFLinear(dim, dim, bias=True)
        self.norm_q = WanRMSNorm(dim, eps=eps)
        self.norm_k = WanRMSNorm(dim, eps=eps)

    def forward(self, x: torch.Tensor, freqs_cos: torch.Tensor, freqs_sin: torch.Tensor) -> torch.Tensor:
        b, s, _ = x.shape
        n, d = self.num_heads, self.head_dim
        q = _apply_wan_rope(self.norm_q(self.q(x)).view(b, s, n, d), freqs_cos, freqs_sin).transpose(1, 2)
        k = _apply_wan_rope(self.norm_k(self.k(x)).view(b, s, n, d), freqs_cos, freqs_sin).transpose(1, 2)
        v = self.v(x).view(b, s, n, d).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).reshape(b, s, n * d)
        return self.o(out)


class WanCrossAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q = GGUFLinear(dim, dim, bias=True)
        self.k = GGUFLinear(dim, dim, bias=True)
        self.v = GGUFLinear(dim, dim, bias=True)
        self.o = GGUFLinear(dim, dim, bias=True)
        self.norm_q = WanRMSNorm(dim, eps=eps)
        self.norm_k = WanRMSNorm(dim, eps=eps)

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        b, s, _ = x.shape
        sc = context.shape[1]
        n, d = self.num_heads, self.head_dim
        q = self.norm_q(self.q(x)).view(b, s, n, d).transpose(1, 2)
        k = self.norm_k(self.k(context)).view(b, sc, n, d).transpose(1, 2)
        v = self.v(context).view(b, sc, n, d).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).reshape(b, s, n * d)
        return self.o(out)


class WanFFN(nn.Module):
    def __init__(self, dim: int, ffn_dim: int) -> None:
        super().__init__()
        self.fc1 = GGUFLinear(dim, ffn_dim, bias=True)
        self.fc2 = GGUFLinear(ffn_dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x), approximate="tanh"))


def _apply_per_frame_shift_scale(
    x: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor:
    """
    Apply per-frame `(shift, scale)` modulation of shape `(B, T, C)` to `x` of shape
    `(B, seq_len, C)` via 4D broadcasting over `(B, T, S_spatial, C)` without
    materializing full-sequence modulation copies. Runs in native `x.dtype` by default,
    or in float32 when `MAGIC_MIRROR_WAN22_FP32_MODULATION=1` is set.
    """
    b, seq_len, c = x.shape
    t = shift.shape[1]
    if scale.shape[1] != t:
        raise ValueError(f"shift and scale frame count mismatch: {t} vs {scale.shape[1]}")
    if _use_fp32_modulation():
        x_work = x.float()
        shift_work = shift.to(device=x.device, dtype=torch.float32)
        scale_work = scale.to(device=x.device, dtype=torch.float32)
    else:
        x_work = x
        shift_work = (
            shift
            if (shift.device == x.device and shift.dtype == x.dtype)
            else shift.to(device=x.device, dtype=x.dtype)
        )
        scale_work = (
            scale
            if (scale.device == x.device and scale.dtype == x.dtype)
            else scale.to(device=x.device, dtype=x.dtype)
        )
    if t == 1 or t == seq_len:
        return x_work * (1.0 + scale_work) + shift_work
    if t <= 0 or seq_len % t != 0:
        raise ValueError(
            f"Sequence length {seq_len} is not divisible by per-frame modulation length {t}"
        )
    s_spatial = seq_len // t
    x_4d = x_work.reshape(b, t, s_spatial, c)
    out = x_4d * (1.0 + scale_work.unsqueeze(2)) + shift_work.unsqueeze(2)
    return out.reshape(b, seq_len, c)


def _apply_per_frame_gate_residual(
    x: torch.Tensor,
    y: torch.Tensor,
    gate: torch.Tensor,
) -> torch.Tensor:
    """
    Apply per-frame gated residual `x + y * gate` via 4D broadcasting over
    `(B, T, S_spatial, C)` without materializing full-sequence gate copies, returning
    `x.dtype`. Accumulates in native `x.dtype` by default, or in float32 when
    `MAGIC_MIRROR_WAN22_FP32_MODULATION=1` is set.
    """
    b, seq_len, c = x.shape
    t = gate.shape[1]
    if _use_fp32_modulation():
        gate_f = gate.to(device=x.device, dtype=torch.float32)
        if t == 1 or t == seq_len:
            return (x.float() + y.float() * gate_f).to(x.dtype)
        if t <= 0 or seq_len % t != 0:
            raise ValueError(
                f"Sequence length {seq_len} is not divisible by per-frame modulation length {t}"
            )
        s_spatial = seq_len // t
        x_4d = x.float().reshape(b, t, s_spatial, c)
        y_4d = y.float().reshape(b, t, s_spatial, c)
        out = x_4d + y_4d * gate_f.unsqueeze(2)
        return out.reshape(b, seq_len, c).to(x.dtype)

    y_work = y if (y.device == x.device and y.dtype == x.dtype) else y.to(device=x.device, dtype=x.dtype)
    gate_work = (
        gate
        if (gate.device == x.device and gate.dtype == x.dtype)
        else gate.to(device=x.device, dtype=x.dtype)
    )
    if t == 1 or t == seq_len:
        return x + y_work * gate_work
    if t <= 0 or seq_len % t != 0:
        raise ValueError(
            f"Sequence length {seq_len} is not divisible by per-frame modulation length {t}"
        )
    s_spatial = seq_len // t
    x_4d = x.reshape(b, t, s_spatial, c)
    y_4d = y_work.reshape(b, t, s_spatial, c)
    out = x_4d + y_4d * gate_work.unsqueeze(2)
    return out.reshape(b, seq_len, c)


class Wan22Block(nn.Module):
    def __init__(self, dim: int, ffn_dim: int, num_heads: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.norm1 = WanFP32LayerNorm(dim, eps=eps, affine=False)
        self.self_attn = WanSelfAttention(dim, num_heads, eps=eps)
        self.norm3 = WanFP32LayerNorm(dim, eps=eps, affine=True)
        self.cross_attn = WanCrossAttention(dim, num_heads, eps=eps)
        self.norm2 = WanFP32LayerNorm(dim, eps=eps, affine=False)
        self.ffn = WanFFN(dim, ffn_dim)
        self.modulation = nn.Parameter(torch.zeros(1, 6, dim, dtype=torch.float32), requires_grad=False)

    def forward(
        self,
        x: torch.Tensor,
        e: torch.Tensor,
        freqs_cos: torch.Tensor,
        freqs_sin: torch.Tensor,
        context: torch.Tensor,
    ) -> torch.Tensor:
        """
        x: (B, L, C)
        e: (B, 6, C) [uniform timestep] OR (B, T, 6, C) [per-frame TI2V timestep]
        """
        mod_p = self.modulation.to(device=x.device, dtype=torch.float32)
        if e.ndim == 4:
            # (B, T, 6, C) -> 6 x (B, T, C)
            s0, sc0, g0, s1, sc1, g1 = (mod_p.unsqueeze(0) + e.float()).unbind(dim=2)
        else:
            # (B, 6, C) -> 6 x (B, 1, C)
            s0, sc0, g0, s1, sc1, g1 = (mod_p + e.float()).chunk(6, dim=1)

        # 1. Self-attention
        h = _apply_per_frame_shift_scale(self.norm1(x), s0, sc0).to(x.dtype)
        y = self.self_attn(h, freqs_cos, freqs_sin)
        x = _apply_per_frame_gate_residual(x, y, g0)
        del h, y

        # 2. Cross-attention
        x = x + self.cross_attn(self.norm3(x).to(x.dtype), context)

        # 3. Feed-forward
        h = _apply_per_frame_shift_scale(self.norm2(x), s1, sc1).to(x.dtype)
        y = self.ffn(h)
        x = _apply_per_frame_gate_residual(x, y, g1)
        return x


class Wan22Head(nn.Module):
    def __init__(self, dim: int, out_dim: int, patch_size: tuple[int, int, int], eps: float = 1e-6) -> None:
        super().__init__()
        self.norm = WanFP32LayerNorm(dim, eps=eps, affine=False)
        self.head = GGUFLinear(dim, out_dim * math.prod(patch_size), bias=True)
        self.modulation = nn.Parameter(torch.zeros(1, 2, dim, dtype=torch.float32), requires_grad=False)

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        """
        x: (B, L, C)
        t_emb: (B, C) or (B, T, C)
        """
        mod_p = self.modulation.to(device=x.device, dtype=torch.float32)
        if t_emb.ndim == 3:
            shift, scale = (mod_p.unsqueeze(0) + t_emb.float().unsqueeze(2)).unbind(dim=2)
        else:
            shift, scale = (mod_p + t_emb.float().unsqueeze(1)).chunk(2, dim=1)
        h = _apply_per_frame_shift_scale(self.norm(x), shift, scale).to(x.dtype)
        return self.head(h)


class Wan22TI2VDiT(nn.Module):
    """
    Standalone pure-PyTorch Wan 2.2 TI2V-5B Diffusion Transformer:
      - 48 input/output latent channels, patch_size=(1, 2, 2)
      - 30 transformer blocks, dim=3072, num_heads=24 (head_dim=128), ffn_dim=14336
      - text_dim=4096 (UMT5-XXL), freq_dim=256
    """

    def __init__(
        self,
        in_channels: int = 48,
        out_channels: int = 48,
        dim: int = 3072,
        ffn_dim: int = 14336,
        num_heads: int = 24,
        num_layers: int = 30,
        text_dim: int = 4096,
        freq_dim: int = 256,
        patch_size: tuple[int, int, int] = (1, 2, 2),
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.num_layers = num_layers
        self.text_dim = text_dim
        self.freq_dim = freq_dim
        self.patch_size = patch_size

        self.patch_embedding = nn.Conv3d(in_channels, dim, kernel_size=patch_size, stride=patch_size)
        self.text_fc1 = GGUFLinear(text_dim, dim, bias=True)
        self.text_fc2 = GGUFLinear(dim, dim, bias=True)
        self.time_fc1 = GGUFLinear(freq_dim, dim, bias=True)
        self.time_fc2 = GGUFLinear(dim, dim, bias=True)
        self.time_proj = GGUFLinear(dim, dim * 6, bias=True)

        self.blocks = nn.ModuleList([Wan22Block(dim, ffn_dim, num_heads, eps=eps) for _ in range(num_layers)])
        self.head = Wan22Head(dim, out_channels, patch_size, eps=eps)

        self._rope_cache: dict[tuple[int, int, int, str, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}

    def _get_rope_3d(
        self,
        ppf: int,
        pph: int,
        ppw: int,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute Wan 3D axial RoPE (cos, sin) of shape (1, ppf*pph*ppw, 1, head_dim // 2) in `dtype`."""
        key = (ppf, pph, ppw, str(device), dtype)
        cached = self._rope_cache.get(key)
        if cached is not None:
            return cached

        hd = self.head_dim
        h_dim = w_dim = 2 * (hd // 6)
        t_dim = hd - h_dim - w_dim

        def _freqs_1d(dim_axis: int, length: int) -> tuple[torch.Tensor, torch.Tensor]:
            inv_freq = 1.0 / (10000.0 ** (torch.arange(0, dim_axis, 2, dtype=torch.float64) / dim_axis))
            pos = torch.arange(length, dtype=torch.float64)
            angles = torch.outer(pos, inv_freq)
            return torch.cos(angles).to(device=device, dtype=dtype), torch.sin(angles).to(device=device, dtype=dtype)

        cf, sf = _freqs_1d(t_dim, ppf)
        ch, sh = _freqs_1d(h_dim, pph)
        cw, sw = _freqs_1d(w_dim, ppw)

        cos_3d = torch.cat(
            [
                cf.view(ppf, 1, 1, -1).expand(ppf, pph, ppw, -1),
                ch.view(1, pph, 1, -1).expand(ppf, pph, ppw, -1),
                cw.view(1, 1, ppw, -1).expand(ppf, pph, ppw, -1),
            ],
            dim=-1,
        ).reshape(1, ppf * pph * ppw, 1, -1).contiguous()
        sin_3d = torch.cat(
            [
                sf.view(ppf, 1, 1, -1).expand(ppf, pph, ppw, -1),
                sh.view(1, pph, 1, -1).expand(ppf, pph, ppw, -1),
                sw.view(1, 1, ppw, -1).expand(ppf, pph, ppw, -1),
            ],
            dim=-1,
        ).reshape(1, ppf * pph * ppw, 1, -1).contiguous()

        if len(self._rope_cache) > 12:
            self._rope_cache.clear()
        self._rope_cache[key] = (cos_3d, sin_3d)
        return cos_3d, sin_3d

    def forward(
        self,
        x_lat: torch.Tensor,
        timesteps: torch.Tensor,
        context: torch.Tensor,
    ) -> torch.Tensor:
        """
        x_lat: (B, 48, T_lat, H_lat, W_lat)
        timesteps: (B,) or (B, T_lat) in [0, 1000]
        context: (B, S_txt, 4096) UMT5-XXL embeddings
        Returns velocity prediction of shape (B, 48, T_lat, H_lat, W_lat).
        """
        b, _, t_lat, h_lat, w_lat = x_lat.shape
        pt, ph, pw = self.patch_size
        ppf, pph, ppw = t_lat // pt, h_lat // ph, w_lat // pw

        # 1. Patchify
        x = self.patch_embedding(x_lat.to(dtype=self.patch_embedding.weight.dtype))
        x = x.flatten(2).transpose(1, 2).contiguous()  # (B, ppf*pph*ppw, dim)

        # 2. Time embedding: (B,) or (B, T_lat)
        if timesteps.ndim == 2:
            b_t, n_t = timesteps.shape
            sin_t = sinusoidal_embedding_1d(self.freq_dim, timesteps.reshape(-1)).to(device=x.device, dtype=x.dtype)
            t_emb = self.time_fc2(F.silu(self.time_fc1(sin_t))).view(b_t, n_t, self.dim)
            e_proj = self.time_proj(F.silu(t_emb)).view(b_t, n_t, 6, self.dim)
        else:
            sin_t = sinusoidal_embedding_1d(self.freq_dim, timesteps).to(device=x.device, dtype=x.dtype)
            t_emb = self.time_fc2(F.silu(self.time_fc1(sin_t)))  # (B, dim)
            e_proj = self.time_proj(F.silu(t_emb)).view(b, 6, self.dim)

        # 3. Text projection
        ctx = self.text_fc2(F.gelu(self.text_fc1(context.to(device=x.device, dtype=x.dtype)), approximate="tanh"))

        # 4. 3D RoPE
        freqs_cos, freqs_sin = self._get_rope_3d(ppf, pph, ppw, x.device, dtype=x.dtype)

        # 5. Transformer blocks (Linux ROCm desktop ring drain keeps Xorg/Cinnamon responsive)
        should_drain = _should_drain_gpu_ring(x.device, t_lat)
        for bi, blk in enumerate(self.blocks):
            x = blk(x, e_proj, freqs_cos, freqs_sin, ctx)
            if should_drain and ((bi + 1) % 3 == 0):
                torch.cuda.synchronize()
                time.sleep(0.003)

        # 6. Head & unpatchify
        out = self.head(x, t_emb)  # (B, ppf*pph*ppw, 48*pt*ph*pw)
        out = out.view(b, ppf, pph, ppw, pt, ph, pw, self.out_channels)
        out = out.permute(0, 7, 1, 4, 2, 5, 3, 6).contiguous()
        return out.view(b, self.out_channels, t_lat, h_lat, w_lat)


# Backward-compatible re-exports (imported after Wan22TI2VDiT definition to avoid cycles)
from .wan22_loader import (
    detect_wan22_ti2v_arch as detect_wan22_ti2v_arch,
    load_wan22_ti2v_dit as load_wan22_ti2v_dit,
)
from .wan22_sampler import (
    build_wan22_sigmas as build_wan22_sigmas,
    sample_wan22_video_streaming as sample_wan22_video_streaming,
)
