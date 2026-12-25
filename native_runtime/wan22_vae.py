"""
Standalone pure-PyTorch Wan 2.2 48-channel 3D Causal VAE (for Wan 2.2 TI2V-5B).

Architecture matches `wan2.2_vae.safetensors` 1-to-1:
  - 2x2 spatial patchify / unpatchify (total spatial compression 16x, temporal 4x)
  - 48-channel latent space (`z_dim=48`, encoder `dim=160`, decoder `dec_dim=256`)
  - Residual AvgDown3D / DupUp3D shortcuts across encoder downblocks and decoder upblocks
  - Official 48-channel `Wan22LatentFormat` mean/std normalization and ultra-fast (<0.5 ms)
    true-color 48-ch latent RGB preview projection.
"""
from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import load_file as safetensors_load_file

from resource_guard import assert_memory_safe, assert_ram_for_file

from .wan_vae import (
    CACHE_T,
    AttentionBlock as WanAttentionBlock,
    CausalConv3d as WanCausalConv3d,
    RMSNormChannel as WanRMSNorm,
    _next_causal_cache,
)

# Official Wan 2.2 48-channel latent -> RGB projection (true-color live previews)
WAN22_LATENT_RGB_48CH: tuple[tuple[float, float, float], ...] = (
    (0.0119, 0.0103, 0.0046),
    (-0.1062, -0.0504, 0.0165),
    (0.0140, 0.0409, 0.0491),
    (-0.0813, -0.0677, 0.0607),
    (0.0656, 0.0851, 0.0808),
    (0.0264, 0.0463, 0.0912),
    (0.0295, 0.0326, 0.0590),
    (-0.0244, -0.0270, 0.0025),
    (0.0443, -0.0102, 0.0288),
    (-0.0465, -0.0090, -0.0205),
    (0.0359, 0.0236, 0.0082),
    (-0.0776, 0.0854, 0.1048),
    (0.0564, 0.0264, 0.0561),
    (0.0006, 0.0594, 0.0418),
    (-0.0319, -0.0542, -0.0637),
    (-0.0268, 0.0024, 0.0260),
    (0.0539, 0.0265, 0.0358),
    (-0.0359, -0.0312, -0.0287),
    (-0.0285, -0.1032, -0.1237),
    (0.1041, 0.0537, 0.0622),
    (-0.0086, -0.0374, -0.0051),
    (0.0390, 0.0670, 0.2863),
    (0.0069, 0.0144, 0.0082),
    (0.0006, -0.0167, 0.0079),
    (0.0313, -0.0574, -0.0232),
    (-0.1454, -0.0902, -0.0481),
    (0.0714, 0.0827, 0.0447),
    (-0.0304, -0.0574, -0.0196),
    (0.0401, 0.0384, 0.0204),
    (-0.0758, -0.0297, -0.0014),
    (0.0568, 0.1307, 0.1372),
    (-0.0055, -0.0310, -0.0380),
    (0.0239, -0.0305, 0.0325),
    (-0.0663, -0.0673, -0.0140),
    (-0.0416, -0.0047, -0.0023),
    (0.0166, 0.0112, -0.0093),
    (-0.0211, 0.0011, 0.0331),
    (0.1833, 0.1466, 0.2250),
    (-0.0368, 0.0370, 0.0295),
    (-0.3441, -0.3543, -0.2008),
    (-0.0479, -0.0489, -0.0420),
    (-0.0660, -0.0153, 0.0800),
    (-0.0101, 0.0068, 0.0156),
    (-0.0690, -0.0452, -0.0927),
    (-0.0145, 0.0041, 0.0015),
    (0.0421, 0.0451, 0.0373),
    (0.0504, -0.0483, -0.0356),
    (-0.0837, 0.0168, 0.0055),
)
WAN22_LATENT_RGB_BIAS: tuple[float, float, float] = (0.0317, -0.0878, -0.1388)

WAN22_LATENTS_MEAN: tuple[float, ...] = (
    -0.2289, -0.0052, -0.1323, -0.2339, -0.2799, 0.0174, 0.1838, 0.1557,
    -0.1382, 0.0542, 0.2813, 0.0891, 0.1570, -0.0098, 0.0375, -0.1825,
    -0.2246, -0.1207, -0.0698, 0.5109, 0.2665, -0.2108, -0.2158, 0.2502,
    -0.2055, -0.0322, 0.1109, 0.1567, -0.0729, 0.0899, -0.2799, -0.1230,
    -0.0313, -0.1649, 0.0117, 0.0723, -0.2839, -0.2083, -0.0520, 0.3748,
    0.0152, 0.1957, 0.1433, -0.2944, 0.3573, -0.0548, -0.1681, -0.0667,
)
WAN22_LATENTS_STD: tuple[float, ...] = (
    0.4765, 1.0364, 0.4514, 1.1677, 0.5313, 0.4990, 0.4818, 0.5013,
    0.8158, 1.0344, 0.5894, 1.0901, 0.6885, 0.6165, 0.8454, 0.4978,
    0.5759, 0.3523, 0.7135, 0.6804, 0.5833, 1.4146, 0.8986, 0.5659,
    0.7069, 0.5338, 0.4889, 0.4917, 0.4069, 0.4999, 0.6866, 0.4093,
    0.5709, 0.6065, 0.6415, 0.4944, 0.5726, 1.2042, 0.5458, 1.6887,
    0.3971, 1.0600, 0.3943, 0.5537, 0.5444, 0.4089, 0.7468, 0.7744,
)

_RGB48_CACHE: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}


class Wan22LatentFormat:
    """Channel-wise mean/std normalization helper for 48-channel Wan 2.2 latents."""

    latent_channels = 48
    latent_dimensions = 3
    spacial_downscale_ratio = 16
    temporal_downscale_ratio = 4

    def __init__(self) -> None:
        self.mean = torch.tensor(WAN22_LATENTS_MEAN, dtype=torch.float32).view(1, 48, 1, 1, 1)
        self.std = torch.tensor(WAN22_LATENTS_STD, dtype=torch.float32).view(1, 48, 1, 1, 1)

    def process_in(self, latent: torch.Tensor) -> torch.Tensor:
        """Normalize raw VAE latents into the DiT input distribution."""
        mean = self.mean.to(device=latent.device, dtype=latent.dtype)
        std = self.std.to(device=latent.device, dtype=latent.dtype)
        if latent.ndim == 4:
            mean = mean.squeeze(2)
            std = std.squeeze(2)
        return (latent - mean) / std

    def process_out(self, latent: torch.Tensor) -> torch.Tensor:
        """Denormalize DiT latents back into raw VAE decoder space."""
        mean = self.mean.to(device=latent.device, dtype=latent.dtype)
        std = self.std.to(device=latent.device, dtype=latent.dtype)
        if latent.ndim == 4:
            mean = mean.squeeze(2)
            std = std.squeeze(2)
        return latent * std + mean


def latent_to_rgb_48ch_pils(
    latents: torch.Tensor,
    width: int,
    height: int,
    max_preview_side: int = 320,
) -> list[Image.Image]:
    """Ultra-fast (<0.5 ms) true-color Wan 2.2 48-channel latent preview."""
    x = latents.detach()
    if x.ndim == 5:
        x = x[:, :, 0]
    xf = x.float()
    dev_key = str(xf.device)
    cached = _RGB48_CACHE.get(dev_key)
    if cached is None:
        mat = torch.tensor(WAN22_LATENT_RGB_48CH, device=xf.device, dtype=torch.float32)
        bias = torch.tensor(WAN22_LATENT_RGB_BIAS, device=xf.device, dtype=torch.float32).view(1, 3, 1, 1)
        cached = (mat, bias)
        _RGB48_CACHE[dev_key] = cached
    mat, bias = cached
    rgb = torch.einsum("bchw,cd->bdhw", xf, mat) + bias
    rgb = ((rgb + 1.0) * 0.5).clamp_(0.0, 1.0)
    scale = min(1.0, float(max_preview_side) / max(1.0, float(max(width, height))))
    pw = max(64, int(round(width * scale)))
    ph = max(64, int(round(height * scale)))
    if rgb.shape[-2] != ph or rgb.shape[-1] != pw:
        rgb = F.interpolate(rgb, size=(ph, pw), mode="bilinear", align_corners=False)
    arr = rgb.mul_(255.0).round_().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
    return [Image.fromarray(f, mode="RGB") for f in arr]


def latent_video_to_rgb_48ch_u8_gpu(
    latents_5d: torch.Tensor,
    width: int,
    height: int,
    max_preview_side: int = 320,
) -> torch.Tensor:
    """Fast GPU 5D -> `(B, T, ph, pw, 3)` uint8 preview for async video frame presenter."""
    xf = latents_5d.detach().float()
    b, c, t, lh, lw = xf.shape
    dev_key = str(xf.device)
    cached = _RGB48_CACHE.get(dev_key)
    if cached is None:
        mat = torch.tensor(WAN22_LATENT_RGB_48CH, device=xf.device, dtype=torch.float32)
        bias = torch.tensor(WAN22_LATENT_RGB_BIAS, device=xf.device, dtype=torch.float32).view(1, 3, 1, 1)
        cached = (mat, bias)
        _RGB48_CACHE[dev_key] = cached
    mat, bias = cached
    flat = xf.permute(0, 2, 1, 3, 4).reshape(b * t, c, lh, lw)
    rgb = torch.einsum("bchw,cd->bdhw", flat, mat) + bias
    rgb = ((rgb + 1.0) * 0.5).clamp_(0.0, 1.0)
    scale = min(1.0, float(max_preview_side) / max(1.0, float(max(width, height))))
    pw = max(64, int(round(width * scale)))
    ph = max(64, int(round(height * scale)))
    if rgb.shape[-2] != ph or rgb.shape[-1] != pw:
        rgb = F.interpolate(rgb, size=(ph, pw), mode="bilinear", align_corners=False)
    return rgb.mul_(255.0).round_().to(torch.uint8).permute(0, 2, 3, 1).reshape(b, t, ph, pw, 3).contiguous()


def patchify_5d(x: torch.Tensor, patch_size: int = 2) -> torch.Tensor:
    """Fold ``patch_size x patch_size`` spatial blocks of a 5D video tensor into channels."""
    if patch_size == 1:
        return x
    b, c, f, h, w = x.shape
    x = x.view(b, c, f, h // patch_size, patch_size, w // patch_size, patch_size)
    # Match official Wan 2.2 rearrange: "b c f (h q) (w r) -> b (c r q) f h w"
    x = x.permute(0, 1, 6, 4, 2, 3, 5).contiguous()
    return x.view(b, c * patch_size * patch_size, f, h // patch_size, w // patch_size)


def unpatchify_5d(x: torch.Tensor, patch_size: int = 2) -> torch.Tensor:
    """Unfold channel-packed spatial patches of a 5D tensor back to full spatial resolution."""
    if patch_size == 1:
        return x
    b, cp, f, h, w = x.shape
    c = cp // (patch_size * patch_size)
    # Match official Wan 2.2 rearrange: "b (c r q) f h w -> b c f (h q) (w r)"
    x = x.view(b, c, patch_size, patch_size, f, h, w)
    x = x.permute(0, 1, 4, 5, 3, 6, 2).contiguous()
    return x.view(b, c, f, h * patch_size, w * patch_size)


class AvgDown3D(nn.Module):
    """Parameter-free spatiotemporal average-pooling shortcut for Wan 2.2 encoder blocks."""

    def __init__(self, in_channels: int, out_channels: int, factor_t: int, factor_s: int = 1) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.factor_t = factor_t
        self.factor_s = factor_s
        self.factor = factor_t * factor_s * factor_s
        self.group_size = (in_channels * self.factor) // out_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Downsample ``x`` spatiotemporally and average grouped channels."""
        pad_t = (self.factor_t - x.shape[2] % self.factor_t) % self.factor_t
        if pad_t:
            x = F.pad(x, (0, 0, 0, 0, pad_t, 0))
        b, c, t, h, w = x.shape
        x = x.view(b, c, t // self.factor_t, self.factor_t, h // self.factor_s, self.factor_s, w // self.factor_s, self.factor_s)
        x = x.permute(0, 1, 3, 5, 7, 2, 4, 6).contiguous()
        x = x.view(b, self.out_channels, self.group_size, t // self.factor_t, h // self.factor_s, w // self.factor_s)
        return x.mean(dim=2)


class DupUp3D(nn.Module):
    """Parameter-free channel-duplication upsampling shortcut for Wan 2.2 decoder blocks."""

    def __init__(self, in_channels: int, out_channels: int, factor_t: int, factor_s: int = 1) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.factor_t = factor_t
        self.factor_s = factor_s
        self.factor = factor_t * factor_s * factor_s
        self.repeats = (out_channels * self.factor) // in_channels

    def forward(self, x: torch.Tensor, first_chunk: bool = False) -> torch.Tensor:
        """Upsample ``x`` by repeating channels and reshaping across space and time."""
        b, _, t, h, w = x.shape
        x = x.repeat_interleave(self.repeats, dim=1)
        x = x.view(b, self.out_channels, self.factor_t, self.factor_s, self.factor_s, t, h, w)
        x = x.permute(0, 1, 5, 2, 6, 3, 7, 4).contiguous()
        x = x.view(b, self.out_channels, t * self.factor_t, h * self.factor_s, w * self.factor_s)
        if first_chunk and self.factor_t > 1:
            x = x[:, :, self.factor_t - 1 :, :, :]
        return x


class Wan22Resample(nn.Module):
    """Wan 2.2 VAE Resample (note: upsample Conv2d keeps `dim -> dim`, NOT `dim -> dim // 2`!)."""

    def __init__(self, dim: int, mode: str) -> None:
        super().__init__()
        self.dim = dim
        self.mode = mode
        if mode == "upsample2d":
            self.resample: nn.Module = nn.Sequential(
                nn.Upsample(scale_factor=(2.0, 2.0), mode="nearest-exact"),
                nn.Conv2d(dim, dim, 3, padding=1),
            )
        elif mode == "upsample3d":
            self.resample = nn.Sequential(
                nn.Upsample(scale_factor=(2.0, 2.0), mode="nearest-exact"),
                nn.Conv2d(dim, dim, 3, padding=1),
            )
            self.time_conv = WanCausalConv3d(dim, dim * 2, (3, 1, 1), padding=(1, 0, 0))
        elif mode == "downsample2d":
            self.resample = nn.Sequential(nn.ZeroPad2d((0, 1, 0, 1)), nn.Conv2d(dim, dim, 3, stride=(2, 2)))
        elif mode == "downsample3d":
            self.resample = nn.Sequential(nn.ZeroPad2d((0, 1, 0, 1)), nn.Conv2d(dim, dim, 3, stride=(2, 2)))
            self.time_conv = WanCausalConv3d(dim, dim, (3, 1, 1), stride=(2, 1, 1), padding=(0, 0, 0))
        else:
            self.resample = nn.Identity()

    def forward(self, x: torch.Tensor, feat_cache: list[Any] | None = None, feat_idx: list[int] | None = None) -> torch.Tensor:
        """Apply 2D or 3D causal resampling to ``x`` with optional streaming feature cache."""
        b, c, t, h, w = x.shape
        if self.mode == "upsample3d" and feat_cache is not None and feat_idx is not None:
            idx = feat_idx[0]
            if feat_cache[idx] is None:
                feat_cache[idx] = "Rep"
                feat_idx[0] += 1
            else:
                cache_x = x[:, :, -CACHE_T:, :, :].clone()
                if cache_x.shape[2] < 2 and feat_cache[idx] != "Rep":
                    cache_x = torch.cat([feat_cache[idx][:, :, -1:, :, :].to(cache_x.device), cache_x], dim=2)
                elif cache_x.shape[2] < 2 and feat_cache[idx] == "Rep":
                    cache_x = torch.cat([torch.zeros_like(cache_x), cache_x], dim=2)
                x = self.time_conv(x) if feat_cache[idx] == "Rep" else self.time_conv(x, feat_cache[idx])
                feat_cache[idx] = cache_x
                feat_idx[0] += 1
                x = x.reshape(b, 2, c, t, h, w)
                x = torch.stack((x[:, 0], x[:, 1]), dim=3).reshape(b, c, t * 2, h, w)

        t2 = x.shape[2]
        x2d = x.permute(0, 2, 1, 3, 4).reshape(b * t2, c, h, w)
        x2d = self.resample(x2d)
        x = x2d.reshape(b, t2, x2d.shape[1], x2d.shape[2], x2d.shape[3]).permute(0, 2, 1, 3, 4)

        if self.mode == "downsample3d" and feat_cache is not None and feat_idx is not None:
            idx = feat_idx[0]
            if feat_cache[idx] is None:
                feat_cache[idx] = x.clone()
                feat_idx[0] += 1
            else:
                cache_x = x[:, :, -1:, :, :].clone()
                x = self.time_conv(torch.cat([feat_cache[idx][:, :, -1:, :, :].to(x.device), x], dim=2))
                feat_cache[idx] = cache_x
                feat_idx[0] += 1
        return x


class Wan22ResidualBlock(nn.Module):
    """3D causal residual block with RMS normalization and SiLU activations."""

    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.residual = nn.Sequential(
            WanRMSNorm(in_dim, images=False),
            nn.SiLU(),
            WanCausalConv3d(in_dim, out_dim, 3, padding=1),
            WanRMSNorm(out_dim, images=False),
            nn.SiLU(),
            nn.Identity(),  # index 5 matches checkpoint dropout slot
            WanCausalConv3d(out_dim, out_dim, 3, padding=1),
        )
        self.shortcut: nn.Module = WanCausalConv3d(in_dim, out_dim, 1) if in_dim != out_dim else nn.Identity()

    def forward(self, x: torch.Tensor, feat_cache: list[Any] | None = None, feat_idx: list[int] | None = None) -> torch.Tensor:
        """Run the causal residual block over ``x`` and add the shortcut branch."""
        h = self.shortcut(x)
        for layer in self.residual:
            if isinstance(layer, WanCausalConv3d) and feat_cache is not None and feat_idx is not None:
                idx = feat_idx[0]
                cache_x = _next_causal_cache(feat_cache[idx], x).clone()
                x = layer(x, feat_cache[idx])
                feat_cache[idx] = cache_x
                feat_idx[0] += 1
            else:
                x = layer(x)
        return x + h


class Wan22DownResidualBlock(nn.Module):
    """Encoder downsampling stage combining residual blocks with an ``AvgDown3D`` shortcut."""

    def __init__(self, in_dim: int, out_dim: int, num_res: int, temporal_down: bool, down_flag: bool) -> None:
        super().__init__()
        self.avg_shortcut = AvgDown3D(in_dim, out_dim, factor_t=2 if temporal_down else 1, factor_s=2 if down_flag else 1)
        layers: list[nn.Module] = []
        cur = in_dim
        for _ in range(num_res):
            layers.append(Wan22ResidualBlock(cur, out_dim))
            cur = out_dim
        if down_flag:
            layers.append(Wan22Resample(out_dim, "downsample3d" if temporal_down else "downsample2d"))
        self.downsamples = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, feat_cache: list[Any] | None = None, feat_idx: list[int] | None = None) -> torch.Tensor:
        """Apply residual downsampling and add the average-pooled shortcut."""
        x_copy = x
        for m in self.downsamples:
            x = m(x, feat_cache, feat_idx)
        return x + self.avg_shortcut(x_copy)


class Wan22UpResidualBlock(nn.Module):
    """Decoder upsampling stage combining residual blocks with an optional ``DupUp3D`` shortcut."""

    def __init__(self, in_dim: int, out_dim: int, num_res: int, temporal_up: bool, up_flag: bool) -> None:
        super().__init__()
        self.avg_shortcut: DupUp3D | None = (
            DupUp3D(in_dim, out_dim, factor_t=2 if temporal_up else 1, factor_s=2) if up_flag else None
        )
        layers: list[nn.Module] = []
        cur = in_dim
        for _ in range(num_res):
            layers.append(Wan22ResidualBlock(cur, out_dim))
            cur = out_dim
        if up_flag:
            layers.append(Wan22Resample(out_dim, "upsample3d" if temporal_up else "upsample2d"))
        self.upsamples = nn.Sequential(*layers)

    def forward(
        self,
        x: torch.Tensor,
        feat_cache: list[Any] | None = None,
        feat_idx: list[int] | None = None,
        first_chunk: bool = False,
    ) -> torch.Tensor:
        """Apply residual upsampling and add the duplicated shortcut when present."""
        x_copy = x
        for m in self.upsamples:
            x = m(x, feat_cache, feat_idx)
        if self.avg_shortcut is not None:
            x = x + self.avg_shortcut(x_copy, first_chunk=first_chunk)
        return x


class Wan22Encoder3d(nn.Module):
    """3D causal encoder network for the Wan 2.2 48-channel VAE."""

    def __init__(
        self,
        dim: int = 160,
        z_dim: int = 96,
        dim_mult: tuple[int, ...] = (1, 2, 4, 4),
        num_res_blocks: int = 2,
        temporal_downsample: tuple[bool, ...] = (False, True, True),
        in_channels: int = 12,
    ) -> None:
        super().__init__()
        dims = [dim * u for u in (1, *dim_mult)]
        self.conv1 = WanCausalConv3d(in_channels, dims[0], 3, padding=1)
        downs: list[nn.Module] = []
        for i, (in_d, out_d) in enumerate(zip(dims[:-1], dims[1:])):
            t_flag = temporal_downsample[i] if i < len(temporal_downsample) else False
            downs.append(Wan22DownResidualBlock(in_d, out_d, num_res_blocks, t_flag, down_flag=(i != len(dim_mult) - 1)))
        self.downsamples = nn.Sequential(*downs)
        out_dim = dims[-1]
        self.middle = nn.Sequential(
            Wan22ResidualBlock(out_dim, out_dim),
            WanAttentionBlock(out_dim),
            Wan22ResidualBlock(out_dim, out_dim),
        )
        self.head = nn.Sequential(
            WanRMSNorm(out_dim, images=False),
            nn.SiLU(),
            WanCausalConv3d(out_dim, z_dim, 3, padding=1),
        )

    def forward(self, x: torch.Tensor, feat_cache: list[Any] | None = None, feat_idx: list[int] | None = None) -> torch.Tensor:
        """Encode patchified video frames ``x`` into latent distribution parameters."""
        if feat_cache is not None and feat_idx is not None:
            idx = feat_idx[0]
            cache_x = _next_causal_cache(feat_cache[idx], x).clone()
            x = self.conv1(x, feat_cache[idx])
            feat_cache[idx] = cache_x
            feat_idx[0] += 1
        else:
            x = self.conv1(x)
        for layer in self.downsamples:
            x = layer(x, feat_cache, feat_idx)
        for layer in self.middle:
            x = layer(x, feat_cache, feat_idx) if isinstance(layer, Wan22ResidualBlock) else layer(x)
        for layer in self.head:
            if isinstance(layer, WanCausalConv3d) and feat_cache is not None and feat_idx is not None:
                idx = feat_idx[0]
                cache_x = _next_causal_cache(feat_cache[idx], x).clone()
                x = layer(x, feat_cache[idx])
                feat_cache[idx] = cache_x
                feat_idx[0] += 1
            else:
                x = layer(x)
        return x


class Wan22Decoder3d(nn.Module):
    """3D causal decoder network for the Wan 2.2 48-channel VAE."""

    def __init__(
        self,
        dim: int = 256,
        z_dim: int = 48,
        dim_mult: tuple[int, ...] = (1, 2, 4, 4),
        num_res_blocks: int = 2,
        temporal_upsample: tuple[bool, ...] = (True, True, False),
        out_channels: int = 12,
    ) -> None:
        super().__init__()
        dims = [dim * u for u in (dim_mult[-1], *dim_mult[::-1])]
        self.conv1 = WanCausalConv3d(z_dim, dims[0], 3, padding=1)
        self.middle = nn.Sequential(
            Wan22ResidualBlock(dims[0], dims[0]),
            WanAttentionBlock(dims[0]),
            Wan22ResidualBlock(dims[0], dims[0]),
        )
        ups: list[nn.Module] = []
        for i, (in_d, out_d) in enumerate(zip(dims[:-1], dims[1:])):
            t_flag = temporal_upsample[i] if i < len(temporal_upsample) else False
            ups.append(Wan22UpResidualBlock(in_d, out_d, num_res_blocks + 1, t_flag, up_flag=(i != len(dim_mult) - 1)))
        self.upsamples = nn.Sequential(*ups)
        out_dim = dims[-1]
        self.head = nn.Sequential(
            WanRMSNorm(out_dim, images=False),
            nn.SiLU(),
            WanCausalConv3d(out_dim, out_channels, 3, padding=1),
        )

    def forward(
        self,
        x: torch.Tensor,
        feat_cache: list[Any] | None = None,
        feat_idx: list[int] | None = None,
        first_chunk: bool = False,
    ) -> torch.Tensor:
        """Decode latent chunk ``x`` into patchified RGB frames."""
        if feat_cache is not None and feat_idx is not None:
            idx = feat_idx[0]
            cache_x = _next_causal_cache(feat_cache[idx], x).clone()
            x = self.conv1(x, feat_cache[idx])
            feat_cache[idx] = cache_x
            feat_idx[0] += 1
        else:
            x = self.conv1(x)
        for layer in self.middle:
            x = layer(x, feat_cache, feat_idx) if isinstance(layer, Wan22ResidualBlock) else layer(x)
        for layer in self.upsamples:
            x = layer(x, feat_cache, feat_idx, first_chunk=first_chunk)
        for layer in self.head:
            if isinstance(layer, WanCausalConv3d) and feat_cache is not None and feat_idx is not None:
                idx = feat_idx[0]
                cache_x = _next_causal_cache(feat_cache[idx], x).clone()
                x = layer(x, feat_cache[idx])
                feat_cache[idx] = cache_x
                feat_idx[0] += 1
            else:
                x = layer(x)
        return x


def _count_causal_conv3d(module: nn.Module) -> int:
    return sum(1 for m in module.modules() if isinstance(m, WanCausalConv3d))


class Wan22VAE(nn.Module):
    """Standalone Wan 2.2 48-channel 3D Causal VAE (`wan2.2_vae.safetensors`)."""

    def __init__(
        self,
        dim: int = 160,
        dec_dim: int = 256,
        z_dim: int = 48,
        dim_mult: tuple[int, ...] = (1, 2, 4, 4),
        num_res_blocks: int = 2,
        temporal_downsample: tuple[bool, ...] = (False, True, True),
        patch_size: int = 2,
    ) -> None:
        super().__init__()
        self.z_dim = z_dim
        self.patch_size = patch_size
        self.encoder = Wan22Encoder3d(
            dim=dim,
            z_dim=z_dim * 2,
            dim_mult=dim_mult,
            num_res_blocks=num_res_blocks,
            temporal_downsample=temporal_downsample,
            in_channels=3 * patch_size * patch_size,
        )
        self.conv1 = WanCausalConv3d(z_dim * 2, z_dim * 2, 1)
        self.conv2 = WanCausalConv3d(z_dim, z_dim, 1)
        self.decoder = Wan22Decoder3d(
            dim=dec_dim,
            z_dim=z_dim,
            dim_mult=dim_mult,
            num_res_blocks=num_res_blocks,
            temporal_upsample=temporal_downsample[::-1],
            out_channels=3 * patch_size * patch_size,
        )
        self._enc_conv_count = _count_causal_conv3d(self.encoder)
        self._dec_conv_count = _count_causal_conv3d(self.decoder)

    @torch.inference_mode()
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode 5D `(B, 3, T, H, W)` in `[-1, 1]` -> mean latent `(B, 48, T_lat, H//16, W//16)`."""
        if x.ndim == 4:
            x = x.unsqueeze(2)
        xp = patchify_5d(x, self.patch_size)
        t = xp.shape[2]
        feat_map: list[Any] = [None] * self._enc_conv_count
        iters = 1 + (t - 1) // 4
        chunks: list[torch.Tensor] = []
        for i in range(iters):
            idx = [0]
            if i == 0:
                out = self.encoder(xp[:, :, :1], feat_cache=feat_map, feat_idx=idx)
            else:
                out = self.encoder(xp[:, :, 1 + 4 * (i - 1) : 1 + 4 * i], feat_cache=feat_map, feat_idx=idx)
            chunks.append(out)
        mu, _logvar = self.conv1(torch.cat(chunks, dim=2)).chunk(2, dim=1)
        return mu

    @staticmethod
    def _blend_v(a: torch.Tensor, b: torch.Tensor, blend_extent: int) -> torch.Tensor:
        ext = min(a.shape[-2], b.shape[-2], blend_extent)
        if ext <= 0:
            return b
        w = torch.arange(ext, device=b.device, dtype=torch.float32).view(1, 1, 1, ext, 1) / float(ext)
        b[:, :, :, :ext, :] = (a[:, :, :, -ext:, :].float() * (1.0 - w) + b[:, :, :, :ext, :].float() * w).to(b.dtype)
        return b

    @staticmethod
    def _blend_h(a: torch.Tensor, b: torch.Tensor, blend_extent: int) -> torch.Tensor:
        ext = min(a.shape[-1], b.shape[-1], blend_extent)
        if ext <= 0:
            return b
        w = torch.arange(ext, device=b.device, dtype=torch.float32).view(1, 1, 1, 1, ext) / float(ext)
        b[:, :, :, :, :ext] = (a[:, :, :, :, -ext:].float() * (1.0 - w) + b[:, :, :, :, :ext].float() * w).to(b.dtype)
        return b

    def _decode_direct(self, z: torch.Tensor) -> torch.Tensor:
        t_lat = z.shape[2]
        x = self.conv2(z)
        feat_map: list[Any] = [None] * self._dec_conv_count
        chunks: list[torch.Tensor] = []
        for i in range(t_lat):
            if x.device.type == "cuda":
                assert_memory_safe(f"wan22_vae_decode_chunk_{i}")
            idx = [0]
            chunk = self.decoder(x[:, :, i : i + 1], feat_cache=feat_map, feat_idx=idx, first_chunk=(i == 0))
            chunk_rgb = unpatchify_5d(chunk, self.patch_size).clamp(-1.0, 1.0)
            chunks.append(chunk_rgb.cpu() if t_lat > 1 and x.device.type == "cuda" else chunk_rgb)
            if x.device.type == "cuda":
                torch.cuda.synchronize()
                time.sleep(0.002)
        return torch.cat(chunks, dim=2)

    @torch.inference_mode()
    def tiled_decode(
        self,
        z: torch.Tensor,
        tile_sample_min_h: int = 256,
        tile_sample_min_w: int = 256,
        tile_sample_stride_h: int = 192,
        tile_sample_stride_w: int = 192,
    ) -> torch.Tensor:
        """
        Spatial tiled 3D causal decode (16x spatial ratio).
        Prevents MIOpen / cuDNN multi-GB 3D-conv workspace spikes on 16 GB GPUs at 480p–720p+.
        """
        _, _, _t_lat, lh, lw = z.shape
        spatial_ratio = 8 * self.patch_size  # 16
        sample_h = lh * spatial_ratio
        sample_w = lw * spatial_ratio

        tile_lh = max(4, tile_sample_min_h // spatial_ratio)
        tile_lw = max(4, tile_sample_min_w // spatial_ratio)
        stride_lh = max(2, tile_sample_stride_h // spatial_ratio)
        stride_lw = max(2, tile_sample_stride_w // spatial_ratio)
        blend_h = tile_sample_min_h - tile_sample_stride_h
        blend_w = tile_sample_min_w - tile_sample_stride_w

        rows: list[list[torch.Tensor]] = []
        for i in range(0, lh, stride_lh):
            row: list[torch.Tensor] = []
            for j in range(0, lw, stride_lw):
                z_tile = z[:, :, :, i : i + tile_lh, j : j + tile_lw]
                dec_tile = self._decode_direct(z_tile).cpu()
                row.append(dec_tile)
            rows.append(row)

        result_rows: list[torch.Tensor] = []
        for i, row in enumerate(rows):
            result_row: list[torch.Tensor] = []
            for j, tile in enumerate(row):
                if i > 0:
                    tile = self._blend_v(rows[i - 1][j], tile, blend_h)
                if j > 0:
                    tile = self._blend_h(row[j - 1], tile, blend_w)
                result_row.append(tile[:, :, :, :tile_sample_stride_h, :tile_sample_stride_w])
            result_rows.append(torch.cat(result_row, dim=-1))
        out = torch.cat(result_rows, dim=-2)[:, :, :, :sample_h, :sample_w]
        return out.clamp(-1.0, 1.0)

    @torch.inference_mode()
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode 5D `(B, 48, T_lat, H//16, W//16)` -> `(B, 3, T, H, W)` in `[-1, 1]`."""
        if z.ndim == 4:
            z = z.unsqueeze(2)
        spatial_ratio = 8 * self.patch_size
        out_h = z.shape[3] * spatial_ratio
        out_w = z.shape[4] * spatial_ratio
        # Always spatially tile GPU decodes above 256px to prevent RDNA3 MIOpen 3D-conv MES hangs
        if z.device.type == "cuda" and (out_h > 256 or out_w > 256):
            return self.tiled_decode(z)
        return self._decode_direct(z)


def find_wan22_vae_path(vae_dirs: list[Path], scanned_files: list[Path] | None = None) -> str | None:
    """Locate `wan2.2_vae.safetensors` (48-channel VAE)."""
    files: list[Path] = []
    if scanned_files is not None:
        files = [f for f in scanned_files if f.suffix.lower() == ".safetensors"]
    else:
        for d in vae_dirs:
            if d.is_dir():
                for f in sorted(d.iterdir()):
                    if f.is_file() and f.suffix.lower() == ".safetensors":
                        files.append(f)
    for pref in ("wan2.2_vae", "wan_2.2_vae", "wan22_vae", "wan2.2"):
        for f in files:
            nl = f.name.lower()
            if pref in nl and "vae" in nl and "tae" not in nl:
                return str(f)
    return None


def load_wan22_vae(path: str | Path, dtype: torch.dtype = torch.bfloat16) -> Wan22VAE:
    """Load `wan2.2_vae.safetensors` purely from safetensors on CPU."""
    p = Path(path)
    assert_ram_for_file(str(p), "load_wan22_vae")
    sd = safetensors_load_file(str(p), device="cpu")
    clean_sd: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        nk = k[len("first_stage_model.") :] if k.startswith("first_stage_model.") else k
        clean_sd[nk] = v

    enc_dim = int(clean_sd["encoder.conv1.weight"].shape[0])
    dec_dim = int(clean_sd["decoder.head.2.weight"].shape[1])
    z_dim = int(clean_sd["conv2.weight"].shape[0])
    if z_dim != 48:
        raise ValueError(
            f"VAE '{p.name}' has {z_dim} latent channels, but Wan 2.2 TI2V-5B requires the 48-channel wan2.2_vae.safetensors."
        )

    # Detect temporal downsample schedule directly from checkpoint keys
    t_down = tuple(f"encoder.downsamples.{i}.downsamples.2.time_conv.weight" in clean_sd for i in range(3))

    with torch.device("meta"):
        vae = Wan22VAE(dim=enc_dim, dec_dim=dec_dim, z_dim=z_dim, temporal_downsample=t_down)
    missing, unexpected = vae.load_state_dict(clean_sd, strict=False, assign=True)
    if missing:
        raise RuntimeError(f"Wan22VAE missing {len(missing)} weights (e.g. {missing[:5]})")
    if unexpected:
        raise RuntimeError(f"Wan22VAE unexpected {len(unexpected)} weights (e.g. {unexpected[:5]})")

    vae.to(dtype=dtype).eval()
    del sd, clean_sd
    gc.collect()
    return vae


__all__ = [
    "WAN22_LATENT_RGB_48CH",
    "WAN22_LATENT_RGB_BIAS",
    "WAN22_LATENTS_MEAN",
    "WAN22_LATENTS_STD",
    "Wan22LatentFormat",
    "latent_to_rgb_48ch_pils",
    "latent_video_to_rgb_48ch_u8_gpu",
    "patchify_5d",
    "unpatchify_5d",
    "AvgDown3D",
    "DupUp3D",
    "Wan22Resample",
    "Wan22ResidualBlock",
    "Wan22DownResidualBlock",
    "Wan22UpResidualBlock",
    "Wan22Encoder3d",
    "Wan22Decoder3d",
    "Wan22VAE",
    "find_wan22_vae_path",
    "load_wan22_vae",
]

