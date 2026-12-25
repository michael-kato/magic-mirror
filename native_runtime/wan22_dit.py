"""
Standalone pure-PyTorch Wan 2.2 TI2V-5B Diffusion Transformer + Flow-Matching Video Sampler.

Supports:
  - GGUF (Q8_0 / Q4_0 / F16 / BF16) and safetensors checkpoints directly with zero external deps
  - Compact on-GPU Q8_0 weights (~5.0 GiB VRAM) with on-the-fly dequantization
  - Native Image-to-Video (frame-0 clean latent + per-frame timestep t=0 on frame 0) & Text-to-Video
  - Live per-step true-color 48-channel latent RGB previews + periodic ROCm GPU ring drain
  - Optional flow-matching Euler and UniPC/second-order multistep solvers (default shift=5.0)
"""
from __future__ import annotations

import gc
import math
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as safetensors_load_file

from resource_guard import (
    MemoryWatchdogContext,
    apply_safe_vram_ceiling,
    assert_memory_safe,
    assert_ram_for_file,
    compute_video_token_count,
    get_safe_video_token_limit,
)

from .gguf_loader import (
    GGUFLinear,
    dequantize_gguf_tensor,
    load_gguf_tensor_raw,
    read_gguf_header,
)
from .sampler import CancelledError, _make_seeded_noise


def sinusoidal_embedding_1d(dim: int, position: torch.Tensor) -> torch.Tensor:
    """Official Wan 2.x 1D sinusoidal timestep embedding (cos first, then sin)."""
    half = dim // 2
    pos = position.float()
    freqs = torch.pow(10000.0, -torch.arange(half, device=pos.device, dtype=torch.float32) / half)
    angles = torch.outer(pos, freqs)
    return torch.cat([torch.cos(angles), torch.sin(angles)], dim=1)


class WanRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.bfloat16), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * inv).to(x.dtype) * self.weight.to(device=x.device, dtype=x.dtype)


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
        w = self.weight.float().to(x.device) if self.weight is not None else None
        b = self.bias.float().to(x.device) if self.bias is not None else None
        return F.layer_norm(x.float(), (self.dim,), w, b, self.eps)


def _apply_wan_rope(x: torch.Tensor, freqs_cos: torch.Tensor, freqs_sin: torch.Tensor) -> torch.Tensor:
    """
    Apply Wan 3D RoPE to x of shape (B, S, H, D).
    freqs_cos / freqs_sin have shape (1, S, 1, D // 2) in float32.
    """
    xf = x.float()
    x1 = xf[..., 0::2]
    x2 = xf[..., 1::2]
    out = torch.empty_like(xf)
    out[..., 0::2] = x1 * freqs_cos - x2 * freqs_sin
    out[..., 1::2] = x1 * freqs_sin + x2 * freqs_cos
    return out.to(x.dtype)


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

    def project_kv(self, context: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b_ctx, sc, _ = context.shape
        n, d = self.num_heads, self.head_dim
        k = self.norm_k(self.k(context)).view(b_ctx, sc, n, d).transpose(1, 2)
        v = self.v(context).view(b_ctx, sc, n, d).transpose(1, 2)
        return k, v

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor | None = None,
        cross_attn_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        b, s, _ = x.shape
        n, d = self.num_heads, self.head_dim
        q = self.norm_q(self.q(x)).view(b, s, n, d).transpose(1, 2)
        if cross_attn_kv is not None:
            k, v = cross_attn_kv
            if k.shape[0] != v.shape[0]:
                raise ValueError(f"Precomputed cross-attention k/v batch sizes do not match: {k.shape[0]} vs {v.shape[0]}")
            if k.shape[0] == 1 and b > 1:
                k = k.expand(b, -1, -1, -1)
                v = v.expand(b, -1, -1, -1)
            elif k.shape[0] != b:
                raise ValueError(f"Precomputed cross-attention batch size {k.shape[0]} does not match input batch size {b}")
            if k.device != q.device or k.dtype != q.dtype:
                k = k.to(device=q.device, dtype=q.dtype)
            if v.device != q.device or v.dtype != q.dtype:
                v = v.to(device=q.device, dtype=q.dtype)
        else:
            if context is None:
                raise ValueError("Either context or cross_attn_kv must be provided to WanCrossAttention.forward")
            k, v = self.project_kv(context)
            if k.shape[0] == 1 and b > 1:
                k = k.expand(b, -1, -1, -1)
                v = v.expand(b, -1, -1, -1)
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


def _expand_per_frame_mod(mod: torch.Tensor, seq_len: int) -> torch.Tensor:
    """
    Expand per-frame modulation `(B, T, C)` -> `(B, T * S_spatial, C)` without materializing
    huge intermediate tensors before chunking. If `mod` is `(B, 1, C)`, broadcasts natively.
    """
    if mod.shape[1] == 1 or mod.shape[1] == seq_len:
        return mod
    rep = seq_len // mod.shape[1]
    return mod.repeat_interleave(rep, dim=1)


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
        context: torch.Tensor | None = None,
        cross_attn_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """
        x: (B, L, C)
        e: (B, 6, C) [uniform timestep] OR (B, T, 6, C) [per-frame TI2V timestep]
        """
        seq_len = x.shape[1]
        mod_p = self.modulation.to(device=x.device, dtype=torch.float32)
        if e.ndim == 4:
            # (B, T, 6, C) -> 6 x (B, T, C)
            m0, m1, m2, m3, m4, m5 = (mod_p.unsqueeze(0) + e.float()).unbind(dim=2)
            s0 = _expand_per_frame_mod(m0, seq_len)
            sc0 = _expand_per_frame_mod(m1, seq_len)
            g0 = _expand_per_frame_mod(m2, seq_len)
            s1 = _expand_per_frame_mod(m3, seq_len)
            sc1 = _expand_per_frame_mod(m4, seq_len)
            g1 = _expand_per_frame_mod(m5, seq_len)
        else:
            # (B, 6, C) -> 6 x (B, 1, C)
            s0, sc0, g0, s1, sc1, g1 = (mod_p + e.float()).chunk(6, dim=1)

        # 1. Self-attention
        h = (self.norm1(x) * (1.0 + sc0) + s0).to(x.dtype)
        y = self.self_attn(h, freqs_cos, freqs_sin)
        x = (x.float() + y.float() * g0).to(x.dtype)
        del h, y

        # 2. Cross-attention
        x = x + self.cross_attn(self.norm3(x).to(x.dtype), context, cross_attn_kv=cross_attn_kv)

        # 3. Feed-forward
        h = (self.norm2(x) * (1.0 + sc1) + s1).to(x.dtype)
        y = self.ffn(h)
        x = (x.float() + y.float() * g1).to(x.dtype)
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
        seq_len = x.shape[1]
        mod_p = self.modulation.to(device=x.device, dtype=torch.float32)
        if t_emb.ndim == 3:
            m0, m1 = (mod_p.unsqueeze(0) + t_emb.float().unsqueeze(2)).unbind(dim=2)
            shift = _expand_per_frame_mod(m0, seq_len)
            scale = _expand_per_frame_mod(m1, seq_len)
        else:
            shift, scale = (mod_p + t_emb.float().unsqueeze(1)).chunk(2, dim=1)
        h = (self.norm(x) * (1.0 + scale) + shift).to(x.dtype)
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

        self._rope_cache: dict[tuple[int, int, int, str], tuple[torch.Tensor, torch.Tensor]] = {}

    def _get_rope_3d(self, ppf: int, pph: int, ppw: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute Wan 3D axial RoPE (cos, sin) of shape (1, ppf*pph*ppw, 1, head_dim // 2) in float32."""
        key = (ppf, pph, ppw, str(device))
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
            return torch.cos(angles).float().to(device), torch.sin(angles).float().to(device)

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

    def prepare_cross_attn_kv(
        self,
        context: torch.Tensor,
        *,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
        """
        Precompute per-block cross-attention `(k, v)` tensors once for a constant prompt tensor.
        Returns an immutable tuple of `(k, v)` pairs shaped `(B_ctx, num_heads, S_txt, head_dim)`
        ready for `F.scaled_dot_product_attention`. When all batch items in `context` are identical,
        deduplicates to `B_ctx=1` so cache VRAM stays constant across batch size.
        """
        target_device = self.patch_embedding.weight.device if device is None else device
        target_dtype = self.patch_embedding.weight.dtype if dtype is None else dtype
        ctx_src = context
        if ctx_src.shape[0] > 1 and torch.equal(ctx_src[1:], ctx_src[:1].expand_as(ctx_src[1:])):
            ctx_src = ctx_src[:1]
        ctx_in = ctx_src.to(device=target_device, dtype=target_dtype)
        ctx = self.text_fc2(F.gelu(self.text_fc1(ctx_in), approximate="tanh"))
        kv_list: list[tuple[torch.Tensor, torch.Tensor]] = []
        for blk in self.blocks:
            kv_list.append(blk.cross_attn.project_kv(ctx))
        del ctx, ctx_in
        return tuple(kv_list)

    def forward(
        self,
        x_lat: torch.Tensor,
        timesteps: torch.Tensor,
        context: torch.Tensor | None = None,
        cross_attn_kv: tuple[tuple[torch.Tensor, torch.Tensor], ...] | list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> torch.Tensor:
        """
        x_lat: (B, 48, T_lat, H_lat, W_lat)
        timesteps: (B,) or (B, T_lat) in [0, 1000]
        context: (B, S_txt, 4096) UMT5-XXL embeddings (optional when `cross_attn_kv` is provided)
        cross_attn_kv: optional precomputed per-block `(k, v)` pairs from `prepare_cross_attn_kv`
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

        # 3. Text projection (skipped when precomputed cross-attention K/V are supplied)
        ctx: torch.Tensor | None
        if cross_attn_kv is not None:
            if len(cross_attn_kv) != len(self.blocks):
                raise ValueError(f"Expected cross_attn_kv length {len(self.blocks)}, got {len(cross_attn_kv)}")
            ctx = None
        else:
            if context is None:
                raise ValueError("Either context or cross_attn_kv must be provided to Wan22TI2VDiT.forward")
            ctx = self.text_fc2(F.gelu(self.text_fc1(context.to(device=x.device, dtype=x.dtype)), approximate="tanh"))

        # 4. 3D RoPE
        freqs_cos, freqs_sin = self._get_rope_3d(ppf, pph, ppw, x.device)

        # 5. Transformer blocks (frequent AMD RDNA3 ring drain keeps Xorg/Cinnamon responsive)
        is_gpu_video = (x.device.type == "cuda") and (t_lat > 1)
        for bi, blk in enumerate(self.blocks):
            blk_kv = cross_attn_kv[bi] if cross_attn_kv is not None else None
            x = blk(x, e_proj, freqs_cos, freqs_sin, ctx, cross_attn_kv=blk_kv)
            if is_gpu_video and ((bi + 1) % 3 == 0):
                torch.cuda.synchronize()
                time.sleep(0.003)
                assert_memory_safe(f"wan22_block_{bi}")

        # 6. Head & unpatchify
        out = self.head(x, t_emb)  # (B, ppf*pph*ppw, 48*pt*ph*pw)
        out = out.view(b, ppf, pph, ppw, pt, ph, pw, self.out_channels)
        out = out.permute(0, 7, 1, 4, 2, 5, 3, 6).contiguous()
        return out.view(b, self.out_channels, t_lat, h_lat, w_lat)


def _strip_wan_prefix(k: str) -> str:
    for pref in ("model.diffusion_model.", "diffusion_model.", "model."):
        if k.startswith(pref):
            return k[len(pref) :]
    return k


def _assign_wan_tensor(
    model: Wan22TI2VDiT,
    key: str,
    data: torch.Tensor,
    scale: torch.Tensor | None,
    qtype: int,
    dtype: torch.dtype,
) -> bool:
    """Assign one loaded tensor (quantized or dense) into Wan22TI2VDiT. Returns True if consumed."""
    k = _strip_wan_prefix(key)

    if k == "patch_embedding.weight":
        w = dequantize_gguf_tensor(data, scale, qtype, dtype=dtype)
        model.patch_embedding.weight = nn.Parameter(w.contiguous(), requires_grad=False)
        return True
    if k == "patch_embedding.bias":
        b = dequantize_gguf_tensor(data, scale, qtype, dtype=dtype)
        model.patch_embedding.bias = nn.Parameter(b.contiguous(), requires_grad=False)
        return True

    linear_map: dict[str, GGUFLinear] = {
        "text_embedding.0": model.text_fc1,
        "text_embedding.2": model.text_fc2,
        "time_embedding.0": model.time_fc1,
        "time_embedding.2": model.time_fc2,
        "time_projection.1": model.time_proj,
        "head.head": model.head.head,
    }
    for prefix, mod in linear_map.items():
        if k == f"{prefix}.weight":
            mod.set_gguf_weight(data, scale, qtype, dtype)
            return True
        if k == f"{prefix}.bias":
            mod.set_bias(dequantize_gguf_tensor(data, scale, qtype, dtype=dtype), dtype)
            return True

    if k == "head.modulation":
        t = dequantize_gguf_tensor(data, scale, qtype, dtype=torch.float32)
        model.head.modulation = nn.Parameter(t.contiguous(), requires_grad=False)
        return True

    if k.startswith("blocks."):
        parts = k.split(".")
        bi = int(parts[1])
        blk = model.blocks[bi]
        sub = ".".join(parts[2:])

        if sub == "modulation":
            t = dequantize_gguf_tensor(data, scale, qtype, dtype=torch.float32)
            blk.modulation = nn.Parameter(t.contiguous(), requires_grad=False)
            return True
        if sub == "norm3.weight":
            t = dequantize_gguf_tensor(data, scale, qtype, dtype=torch.float32)
            blk.norm3.weight = nn.Parameter(t.contiguous(), requires_grad=False)
            return True
        if sub == "norm3.bias":
            t = dequantize_gguf_tensor(data, scale, qtype, dtype=torch.float32)
            blk.norm3.bias = nn.Parameter(t.contiguous(), requires_grad=False)
            return True

        blk_linears: dict[str, GGUFLinear] = {
            "self_attn.q": blk.self_attn.q,
            "self_attn.k": blk.self_attn.k,
            "self_attn.v": blk.self_attn.v,
            "self_attn.o": blk.self_attn.o,
            "cross_attn.q": blk.cross_attn.q,
            "cross_attn.k": blk.cross_attn.k,
            "cross_attn.v": blk.cross_attn.v,
            "cross_attn.o": blk.cross_attn.o,
            "ffn.0": blk.ffn.fc1,
            "ffn.2": blk.ffn.fc2,
        }
        for prefix, mod in blk_linears.items():
            if sub == f"{prefix}.weight":
                mod.set_gguf_weight(data, scale, qtype, dtype)
                return True
            if sub == f"{prefix}.bias":
                mod.set_bias(dequantize_gguf_tensor(data, scale, qtype, dtype=dtype), dtype)
                return True

        if sub == "self_attn.norm_q.weight":
            blk.self_attn.norm_q.weight = nn.Parameter(dequantize_gguf_tensor(data, scale, qtype, dtype=dtype).contiguous(), requires_grad=False)
            return True
        if sub == "self_attn.norm_k.weight":
            blk.self_attn.norm_k.weight = nn.Parameter(dequantize_gguf_tensor(data, scale, qtype, dtype=dtype).contiguous(), requires_grad=False)
            return True
        if sub == "cross_attn.norm_q.weight":
            blk.cross_attn.norm_q.weight = nn.Parameter(dequantize_gguf_tensor(data, scale, qtype, dtype=dtype).contiguous(), requires_grad=False)
            return True
        if sub == "cross_attn.norm_k.weight":
            blk.cross_attn.norm_k.weight = nn.Parameter(dequantize_gguf_tensor(data, scale, qtype, dtype=dtype).contiguous(), requires_grad=False)
            return True

    return False


def detect_wan22_ti2v_arch(path: str | Path) -> bool:
    """Return True if `path` is a Wan 2.2 TI2V-5B (48-ch) GGUF or safetensors checkpoint."""
    p = Path(path)
    if not p.is_file():
        return False
    suf = p.suffix.lower()
    if suf == ".gguf":
        try:
            hdr = read_gguf_header(p)
            arch = str(hdr.metadata.get("general.architecture", "")).lower()
            pe = hdr.tensors.get("patch_embedding.weight") or hdr.tensors.get("model.diffusion_model.patch_embedding.weight")
            if pe is None:
                return False
            # PyTorch shape (dim, in_channels, pt, ph, pw) -> in_channels == 48 for TI2V-5B
            if len(pe.shape) == 5 and pe.shape[1] == 48 and (arch == "wan" or "blocks.0.self_attn.q.weight" in hdr.tensors):
                return True
        except Exception:
            return False
    elif suf == ".safetensors":
        try:
            import json
            import struct

            with open(p, "rb") as f:
                hdr_len = struct.unpack("<Q", f.read(8))[0]
                if hdr_len > 64 * 1024 * 1024:
                    return False
                hdr = json.loads(f.read(hdr_len))
            for k in ("patch_embedding.weight", "model.diffusion_model.patch_embedding.weight"):
                entry = hdr.get(k)
                if isinstance(entry, dict) and entry.get("shape") and len(entry["shape"]) == 5 and entry["shape"][1] == 48:
                    return True
        except Exception:
            return False
    return False


def load_wan22_ti2v_dit(path: str | Path, dtype: torch.dtype = torch.bfloat16) -> Wan22TI2VDiT:
    """Load Wan 2.2 TI2V-5B DiT from a `.gguf` (Q8_0/Q4_0/F16) or `.safetensors` file on CPU."""
    p = Path(path)
    assert_ram_for_file(str(p), "load_wan22_ti2v_dit", multiplier=1.6)

    if p.suffix.lower() == ".gguf":
        hdr = read_gguf_header(p)
        pe = hdr.tensors.get("patch_embedding.weight") or hdr.tensors.get("model.diffusion_model.patch_embedding.weight")
        if pe is None or len(pe.shape) != 5:
            raise ValueError(f"Not a valid Wan 2.2 GGUF checkpoint: {p}")
        dim, in_ch, pt, ph, pw = pe.shape
        ffn_info = hdr.tensors.get("blocks.0.ffn.0.weight") or hdr.tensors.get("model.diffusion_model.blocks.0.ffn.0.weight")
        ffn_dim = int(ffn_info.shape[0]) if ffn_info is not None else 14336
        te_info = hdr.tensors.get("text_embedding.0.weight") or hdr.tensors.get("model.diffusion_model.text_embedding.0.weight")
        text_dim = int(te_info.shape[1]) if te_info is not None else 4096
        blk_ids = {int(_strip_wan_prefix(k).split(".")[1]) for k in hdr.tensors if _strip_wan_prefix(k).startswith("blocks.")}
        num_layers = max(blk_ids) + 1 if blk_ids else 30
        num_heads = dim // 128

        model = Wan22TI2VDiT(
            in_channels=in_ch,
            out_channels=in_ch,
            dim=dim,
            ffn_dim=ffn_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            text_dim=text_dim,
            patch_size=(pt, ph, pw),
        )
        with open(p, "rb") as fh:
            for name, info in hdr.tensors.items():
                data, scale, qtype = load_gguf_tensor_raw(fh, hdr, info)
                _assign_wan_tensor(model, name, data, scale, qtype, dtype)
        model.eval()
        gc.collect()
        return model

    # Safetensors fallback
    sd = safetensors_load_file(str(p), device="cpu")
    clean = {_strip_wan_prefix(k): v for k, v in sd.items()}
    pe_w = clean["patch_embedding.weight"]
    dim, in_ch, pt, ph, pw = pe_w.shape
    ffn_dim = int(clean["blocks.0.ffn.0.weight"].shape[0])
    text_dim = int(clean["text_embedding.0.weight"].shape[1])
    blk_ids = {int(k.split(".")[1]) for k in clean if k.startswith("blocks.")}
    num_layers = max(blk_ids) + 1 if blk_ids else 30
    model = Wan22TI2VDiT(
        in_channels=in_ch,
        out_channels=in_ch,
        dim=dim,
        ffn_dim=ffn_dim,
        num_heads=dim // 128,
        num_layers=num_layers,
        text_dim=text_dim,
        patch_size=(pt, ph, pw),
    )
    for k, v in clean.items():
        _assign_wan_tensor(model, k, v, None, 1, dtype)
    del sd, clean
    model.eval()
    gc.collect()
    return model


def build_wan22_sigmas(steps: int, shift: float = 5.0) -> torch.Tensor:
    """Wan 2.2 TI2V-5B flow-matching shifted sigma schedule from 1.0 -> 0.0."""
    steps = max(1, int(steps))
    t = torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float32)
    # Shift non-zero sigmas via standard flow-matching time shift s*t / (1 + (s-1)*t)
    shifted = (shift * t) / (1.0 + (shift - 1.0) * t)
    shifted[-1] = 0.0
    return shifted


def sample_wan22_video_streaming(
    dit: Wan22TI2VDiT,
    cond_pos: torch.Tensor,
    cond_neg: torch.Tensor,
    seeds: list[int],
    width: int,
    height: int,
    num_frames: int,
    steps: int,
    cfg: float,
    half_step_cfg: bool,
    device: torch.device,
    dtype: torch.dtype,
    cancel_event: Any,
    emit_video_preview: Callable[[torch.Tensor, float, str, int, int], None],
    cond_frame0_lat_in: torch.Tensor | None = None,
    sampler_name: str = "euler",
    shift: float = 5.0,
) -> torch.Tensor:
    """
    Pure-PyTorch Flow-Matching sampler for Wan 2.2 TI2V-5B (T2V & I2V).
    Returns final denoised 5D latent `(B, 48, T_lat, H//16, W//16)` in Wan22 normalized space.
    """
    # Wan 2.2 TI2V-5B uses 16x VAE spatial compression * 2x patch_size = 32px spatial alignment!
    width = max(256, (int(width) // 32) * 32)
    height = max(256, (int(height) // 32) * 32)
    batch_size = len(seeds)
    t_lat = max(1, 1 + (max(1, int(num_frames)) - 1) // 4)
    lh, lw = height // 16, width // 16

    if device.type == "cuda":
        apply_safe_vram_ceiling(0.78, reserve_gb=2.2)
        n_tokens = compute_video_token_count(width, height, num_frames, spatial_stride=32) * max(1, batch_size)
        max_tokens = get_safe_video_token_limit()
        if n_tokens > max_tokens:
            raise RuntimeError(
                f"Blocked Wan 2.2 video generation ({num_frames}f @ {width}×{height}, batch={batch_size} -> "
                f"{n_tokens:,} 3D tokens > safe GPU limit {max_tokens:,}). "
                f"Lower resolution or frames to stay safely within 16 GB GPU limits."
            )
        assert_memory_safe("wan22_video_preflight")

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
    prev_v: torch.Tensor | None = None
    prev_sigma: float | None = None
    use_heun_like = sampler_name in ("res_multistep", "dpmpp_2m", "unipc")

    pos_kv: tuple[tuple[torch.Tensor, torch.Tensor], ...] | None = None
    neg_kv: tuple[tuple[torch.Tensor, torch.Tensor], ...] | None = None

    with MemoryWatchdogContext("wan22_video_sampling"):
        try:
            if cancel_event.is_set():
                raise CancelledError("Cancelled by user")
            with torch.inference_mode():
                pos_kv = dit.prepare_cross_attn_kv(cond_pos, device=device)
                if do_cfg:
                    if cancel_event.is_set():
                        raise CancelledError("Cancelled by user")
                    neg_kv = dit.prepare_cross_attn_kv(cond_neg, device=device)
            if device.type == "cuda":
                assert_memory_safe("wan22_precompute_kv")

            for i in range(steps):
                if cancel_event.is_set():
                    raise CancelledError("Cancelled by user")
                if device.type == "cuda":
                    assert_memory_safe(f"wan22_step_{i}")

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

                with torch.inference_mode():
                    v_pos = dit(x_in, t_vec, cross_attn_kv=pos_kv).float()

                if do_cfg:
                    if half_step_cfg and i < steps - 1:
                        x0_half = x - sig * v_pos
                        if has_i2v and first_frame_mask is not None and cond_f0 is not None:
                            x0_half = (1.0 - first_frame_mask) * cond_f0 + first_frame_mask * x0_half
                        emit_video_preview(x0_half.detach(), i + 0.5, "cfg½", width, height)

                    if cancel_event.is_set():
                        raise CancelledError("Cancelled by user")

                    with torch.inference_mode():
                        v_neg = dit(x_in, t_vec, cross_attn_kv=neg_kv).float()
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
        finally:
            pos_kv = None
            neg_kv = None

    if has_i2v and first_frame_mask is not None and cond_f0 is not None:
        x = (1.0 - first_frame_mask) * cond_f0 + first_frame_mask * x
    return x
