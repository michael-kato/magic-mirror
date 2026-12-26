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
import os
import sys
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as safetensors_load_file

from domain_types import ModelFamily
from gpu_accel import has_active_hooks
from resource_guard import (
    MemorySafetyError,
    MemoryWatchdogContext,
    ResourceGuard,
    apply_safe_vram_ceiling,
    assert_memory_safe,
    assert_ram_for_file,
    compute_video_token_count,
    get_safe_video_token_limit,
    get_shared_guard,
)

from .gguf_loader import (
    GGUFLinear,
    dequantize_gguf_tensor,
    load_gguf_tensor_raw,
    read_gguf_header,
)
from .safetensors_io import (
    DEFAULT_MAX_HEADER_BYTES,
    has_wan22_ti2v_patch_embedding,
    read_safetensors_header,
)
from .sampler import CancelledError, VideoSamplingConfig, _UNSET, _make_seeded_noise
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

    def forward(self, x: torch.Tensor, *, fp32_modulation: bool | None = None) -> torch.Tensor:
        use_fp32 = _use_fp32_modulation() if fp32_modulation is None else fp32_modulation
        if use_fp32:
            w = (
                self.weight
                if (self.weight is not None and self.weight.device == x.device and self.weight.dtype == torch.float32)
                else (self.weight.to(device=x.device, dtype=torch.float32) if self.weight is not None else None)
            )
            b = (
                self.bias
                if (self.bias is not None and self.bias.device == x.device and self.bias.dtype == torch.float32)
                else (self.bias.to(device=x.device, dtype=torch.float32) if self.bias is not None else None)
            )
            x_f = x if x.dtype == torch.float32 else x.float()
            return F.layer_norm(x_f, (self.dim,), w, b, self.eps)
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
    *,
    fp32_modulation: bool | None = None,
) -> torch.Tensor:
    """
    Apply per-frame `(shift, scale)` modulation of shape `(B, T, C)` to `x` of shape
    `(B, seq_len, C)` via 4D broadcasting over `(B, T, S_spatial, C)` using fused
    `torch.addcmul` without materializing full-sequence intermediate buffers. Runs in
    native `x.dtype` by default, or in float32 when `MAGIC_MIRROR_WAN22_FP32_MODULATION=1`
    is set.
    """
    b, seq_len, c = x.shape
    t = shift.shape[1]
    if scale.shape[1] != t:
        raise ValueError(f"shift and scale frame count mismatch: {t} vs {scale.shape[1]}")
    use_fp32 = _use_fp32_modulation() if fp32_modulation is None else fp32_modulation
    if use_fp32:
        work_dtype = torch.float32
        x_work = x if x.dtype == torch.float32 else x.float()
    else:
        work_dtype = x.dtype
        x_work = x
    shift_work = (
        shift
        if (shift.device == x.device and shift.dtype == work_dtype)
        else shift.to(device=x.device, dtype=work_dtype)
    )
    scale_work = (
        scale
        if (scale.device == x.device and scale.dtype == work_dtype)
        else scale.to(device=x.device, dtype=work_dtype)
    )
    scale_plus_one = scale_work + 1.0
    if t == 1 or t == seq_len:
        return torch.addcmul(shift_work, x_work, scale_plus_one)
    if t <= 0 or seq_len % t != 0:
        raise ValueError(
            f"Sequence length {seq_len} is not divisible by per-frame modulation length {t}"
        )
    s_spatial = seq_len // t
    x_4d = x_work.reshape(b, t, s_spatial, c)
    out = torch.addcmul(shift_work.unsqueeze(2), x_4d, scale_plus_one.unsqueeze(2))
    return out.reshape(b, seq_len, c)


def _apply_per_frame_gate_residual(
    x: torch.Tensor,
    y: torch.Tensor,
    gate: torch.Tensor,
    *,
    fp32_modulation: bool | None = None,
) -> torch.Tensor:
    """
    Apply per-frame gated residual `x + y * gate` via 4D broadcasting over
    `(B, T, S_spatial, C)` using fused `torch.addcmul` without materializing
    full-sequence gate or product copies, returning `x.dtype`. Accumulates in native
    `x.dtype` by default, or in float32 when `MAGIC_MIRROR_WAN22_FP32_MODULATION=1` is set.
    """
    b, seq_len, c = x.shape
    t = gate.shape[1]
    use_fp32 = _use_fp32_modulation() if fp32_modulation is None else fp32_modulation
    if use_fp32:
        x_work = x if x.dtype == torch.float32 else x.float()
        y_work = (
            y
            if (y.device == x.device and y.dtype == torch.float32)
            else y.to(device=x.device, dtype=torch.float32)
        )
        gate_work = (
            gate
            if (gate.device == x.device and gate.dtype == torch.float32)
            else gate.to(device=x.device, dtype=torch.float32)
        )
        if t == 1 or t == seq_len:
            out = torch.addcmul(x_work, y_work, gate_work)
            return out if out.dtype == x.dtype else out.to(x.dtype)
        if t <= 0 or seq_len % t != 0:
            raise ValueError(
                f"Sequence length {seq_len} is not divisible by per-frame modulation length {t}"
            )
        s_spatial = seq_len // t
        out = torch.addcmul(
            x_work.reshape(b, t, s_spatial, c),
            y_work.reshape(b, t, s_spatial, c),
            gate_work.unsqueeze(2),
        ).reshape(b, seq_len, c)
        return out if out.dtype == x.dtype else out.to(x.dtype)

    y_work = y if (y.device == x.device and y.dtype == x.dtype) else y.to(device=x.device, dtype=x.dtype)
    gate_work = (
        gate
        if (gate.device == x.device and gate.dtype == x.dtype)
        else gate.to(device=x.device, dtype=x.dtype)
    )
    if t == 1 or t == seq_len:
        return torch.addcmul(x, y_work, gate_work)
    if t <= 0 or seq_len % t != 0:
        raise ValueError(
            f"Sequence length {seq_len} is not divisible by per-frame modulation length {t}"
        )
    s_spatial = seq_len // t
    return torch.addcmul(
        x.reshape(b, t, s_spatial, c),
        y_work.reshape(b, t, s_spatial, c),
        gate_work.unsqueeze(2),
    ).reshape(b, seq_len, c)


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
        fp32_mod = _use_fp32_modulation()
        mod_p = self.modulation
        if mod_p.device != x.device or mod_p.dtype != torch.float32:
            mod_p = mod_p.to(device=x.device, dtype=torch.float32)
        e_f = e if (e.device == x.device and e.dtype == torch.float32) else e.to(device=x.device, dtype=torch.float32)
        if e.ndim == 4:
            # (B, T, 6, C) -> 6 x (B, T, C); single cast before unbind avoids 6 strided casts
            mod = mod_p.unsqueeze(0) + e_f
            if not fp32_mod and x.dtype != torch.float32:
                mod = mod.to(dtype=x.dtype)
            s0, sc0, g0, s1, sc1, g1 = mod.unbind(dim=2)
        else:
            # (B, 6, C) -> 6 x (B, 1, C)
            mod = mod_p + e_f
            if not fp32_mod and x.dtype != torch.float32:
                mod = mod.to(dtype=x.dtype)
            s0, sc0, g0, s1, sc1, g1 = mod.chunk(6, dim=1)

        # 1. Self-attention
        h = _apply_per_frame_shift_scale(
            self.norm1(x, fp32_modulation=fp32_mod), s0, sc0, fp32_modulation=fp32_mod
        )
        if h.dtype != x.dtype:
            h = h.to(x.dtype)
        y = self.self_attn(h, freqs_cos, freqs_sin)
        x = _apply_per_frame_gate_residual(x, y, g0, fp32_modulation=fp32_mod)
        del h, y

        # 2. Cross-attention
        h_cross = self.norm3(x, fp32_modulation=fp32_mod)
        if h_cross.dtype != x.dtype:
            h_cross = h_cross.to(x.dtype)
        x = x + self.cross_attn(h_cross, context)
        del h_cross

        # 3. Feed-forward
        h = _apply_per_frame_shift_scale(
            self.norm2(x, fp32_modulation=fp32_mod), s1, sc1, fp32_modulation=fp32_mod
        )
        if h.dtype != x.dtype:
            h = h.to(x.dtype)
        y = self.ffn(h)
        x = _apply_per_frame_gate_residual(x, y, g1, fp32_modulation=fp32_mod)
        return x


class _Wan22BlockSegment(nn.Module):
    """Sequential runner over a contiguous slice of Wan22Blocks (cleanly compilable around ring-drain boundaries)."""

    def __init__(self, blocks: list[nn.Module]) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(blocks)

    def forward(
        self,
        x: torch.Tensor,
        e: torch.Tensor,
        freqs_cos: torch.Tensor,
        freqs_sin: torch.Tensor,
        context: torch.Tensor,
    ) -> torch.Tensor:
        for blk in self.blocks:
            x = blk(x, e, freqs_cos, freqs_sin, context)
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
        fp32_mod = _use_fp32_modulation()
        mod_p = self.modulation
        if mod_p.device != x.device or mod_p.dtype != torch.float32:
            mod_p = mod_p.to(device=x.device, dtype=torch.float32)
        t_f = (
            t_emb
            if (t_emb.device == x.device and t_emb.dtype == torch.float32)
            else t_emb.to(device=x.device, dtype=torch.float32)
        )
        if t_emb.ndim == 3:
            mod = mod_p.unsqueeze(0) + t_f.unsqueeze(2)
            if not fp32_mod and x.dtype != torch.float32:
                mod = mod.to(dtype=x.dtype)
            shift, scale = mod.unbind(dim=2)
        else:
            mod = mod_p + t_f.unsqueeze(1)
            if not fp32_mod and x.dtype != torch.float32:
                mod = mod.to(dtype=x.dtype)
            shift, scale = mod.chunk(2, dim=1)
        h = _apply_per_frame_shift_scale(
            self.norm(x, fp32_modulation=fp32_mod), shift, scale, fp32_modulation=fp32_mod
        )
        if h.dtype != x.dtype:
            h = h.to(x.dtype)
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
        self._compiled_segments: dict[tuple[int, int], Any] = {}
        self._compiled_head: Any = None
        self._compile_enabled: bool = False
        self._compile_mode: str = "default"
        self._compile_dynamic: bool = True
        self._compile_segment_size: int = 3
        self._compile_fp32_mod: bool | None = None

    def _clear_compiled_cache(self) -> None:
        self._compiled_segments.clear()
        self._compiled_head = None
        self._compile_fp32_mod = None

    def enable_compile(self, mode: str = "default", dynamic: bool = True) -> None:
        """Enable segmented torch.compile over 3-block Wan22Block ranges and Wan22Head (CUDA & ROCm)."""
        self._compile_mode = mode
        self._compile_dynamic = dynamic
        self._compile_enabled = True
        self._clear_compiled_cache()

    def disable_compile(self) -> None:
        """Disable segmented torch.compile and clear cached compiled callables."""
        self._compile_enabled = False
        self._clear_compiled_cache()

    def load_state_dict(self, state_dict: Mapping[str, Any], strict: bool = True, assign: bool = False) -> Any:
        self._clear_compiled_cache()
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def _run_block_range(
        self,
        start: int,
        end: int,
        x: torch.Tensor,
        e_proj: torch.Tensor,
        freqs_cos: torch.Tensor,
        freqs_sin: torch.Tensor,
        ctx: torch.Tensor,
        use_compiled: bool,
    ) -> torch.Tensor:
        if use_compiled:
            key = (start, end)
            runner = self._compiled_segments.get(key)
            if runner is None:
                seg = _Wan22BlockSegment(list(self.blocks[start:end]))
                runner = torch.compile(seg, mode=self._compile_mode, dynamic=self._compile_dynamic)
                self._compiled_segments[key] = runner
            return runner(x, e_proj, freqs_cos, freqs_sin, ctx)
        for bi in range(start, end):
            x = self.blocks[bi](x, e_proj, freqs_cos, freqs_sin, ctx)
        return x

    def _run_head(self, x: torch.Tensor, t_emb: torch.Tensor, use_compiled: bool) -> torch.Tensor:
        if use_compiled:
            runner = self._compiled_head
            if runner is None:
                runner = torch.compile(self.head, mode=self._compile_mode, dynamic=self._compile_dynamic)
                self._compiled_head = runner
            return runner(x, t_emb)
        return self.head(x, t_emb)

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

        # 5. Transformer blocks in 3-block segments (keeps Linux ROCm ring drain outside compiled graphs)
        should_drain = _should_drain_gpu_ring(x.device, t_lat)
        use_compiled = self._compile_enabled and (not has_active_hooks(self.blocks))
        if use_compiled:
            fp32_mod = _use_fp32_modulation()
            if self._compile_fp32_mod is not None and self._compile_fp32_mod != fp32_mod:
                self._clear_compiled_cache()
            self._compile_fp32_mod = fp32_mod

        num_blocks = len(self.blocks)
        seg_size = self._compile_segment_size
        for start in range(0, num_blocks, seg_size):
            end = min(start + seg_size, num_blocks)
            x = self._run_block_range(start, end, x, e_proj, freqs_cos, freqs_sin, ctx, use_compiled)
            if should_drain and (end % seg_size == 0):
                torch.cuda.synchronize()
                time.sleep(0.003)

        # 6. Head & unpatchify
        use_compiled_head = use_compiled and (not has_active_hooks((self.head,)))
        out = self._run_head(x, t_emb, use_compiled_head)  # (B, ppf*pph*ppw, 48*pt*ph*pw)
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
    if model._compiled_segments or model._compiled_head is not None:
        model._clear_compiled_cache()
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
            if len(pe.shape) == 5 and pe.shape[1] == 48 and (arch == ModelFamily.WAN or "blocks.0.self_attn.q.weight" in hdr.tensors):
                return True
        except Exception:
            return False
    elif suf == ".safetensors":
        try:
            tensors, _meta = read_safetensors_header(p, max_header_bytes=DEFAULT_MAX_HEADER_BYTES)
            return has_wan22_ti2v_patch_embedding(tensors)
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
    legacy_config_args = {
        "width": width,
        "height": height,
        "num_frames": num_frames,
        "steps": steps,
        "cfg": cfg,
        "half_step_cfg": half_step_cfg,
        "sampler_name": sampler_name,
        "shift": shift,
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
        required = ("width", "height", "num_frames", "steps", "cfg", "half_step_cfg")
        missing = [k for k in required if legacy_config_args[k] is _UNSET]
        if missing:
            raise TypeError(
                f"sample_wan22_video_streaming() missing required argument(s): {', '.join(missing)}"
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
            f"sample_wan22_video_streaming() missing required runtime argument(s): {', '.join(missing_runtime)}"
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
