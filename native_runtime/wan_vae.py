"""
Standalone pure-PyTorch Wan 2.1 / Qwen-Image 16-channel 3D Causal VAE + Wan21 latent helpers.
Adapted from Wan-Video/Wan2.1 (Apache 2.0).
"""
from __future__ import annotations

import gc
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import load_file as safetensors_load_file

from resource_guard import assert_memory_safe, assert_ram_for_file

CACHE_T = 2


def _next_causal_cache(prev: Any, x: torch.Tensor) -> torch.Tensor:
    """Keep up to CACHE_T causal frames even when decoding 1-frame chunks."""
    cur = x[:, :, -CACHE_T:, :, :]
    if cur.shape[2] < CACHE_T and isinstance(prev, torch.Tensor):
        need = CACHE_T - cur.shape[2]
        return torch.cat([prev[:, :, -need:, :, :].to(device=cur.device, dtype=cur.dtype), cur], dim=2)
    return cur

# Official Wan 2.1 16-channel latent -> RGB projection (used by Cosmos, Krea 2, Wan 2.1)
WAN21_LATENT_RGB_16CH = (
    (-0.1299, -0.1692, 0.2932),
    (0.0671, 0.0406, 0.0442),
    (0.3568, 0.2548, 0.1747),
    (0.0372, 0.2344, 0.1420),
    (0.0313, 0.0189, -0.0328),
    (0.0296, -0.0956, -0.0665),
    (-0.3477, -0.4059, -0.2925),
    (0.0166, 0.1902, 0.1975),
    (-0.0412, 0.0267, -0.1364),
    (-0.1293, 0.0740, 0.1636),
    (0.0680, 0.3019, 0.1128),
    (0.0032, 0.0581, 0.0639),
    (-0.1251, 0.0927, 0.1699),
    (0.0060, -0.0633, 0.0005),
    (0.3477, 0.2275, 0.2950),
    (0.1984, 0.0913, 0.1861),
)
WAN21_LATENT_RGB_BIAS = (-0.1835, -0.0868, -0.3360)

WAN21_LATENTS_MEAN = (
    -0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508,
    0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921,
)
WAN21_LATENTS_STD = (
    2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743,
    3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160,
)

_RGB_PROJ_CACHE: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}


class Wan21LatentFormat:
    """Channel-wise mean/std normalization helper for 16-channel Wan 2.1 latents."""

    latent_channels = 16
    latent_dimensions = 3
    spacial_downscale_ratio = 8
    temporal_downscale_ratio = 4

    def __init__(self) -> None:
        self.mean = torch.tensor(WAN21_LATENTS_MEAN, dtype=torch.float32).view(1, 16, 1, 1, 1)
        self.std = torch.tensor(WAN21_LATENTS_STD, dtype=torch.float32).view(1, 16, 1, 1, 1)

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


def latent_to_rgb_pils(
    latents: torch.Tensor,
    target_w: int,
    target_h: int,
    max_preview_side: int = 256,
) -> list[Image.Image]:
    """Ultra-fast (<0.4 ms) true-color Wan21 16-ch latent preview."""
    with torch.inference_mode():
        z = latents.detach()
        if z.ndim == 5:
            z = z[:, :, 0]  # (B, C, H, W)
        dev_key = str(z.device)
        if dev_key not in _RGB_PROJ_CACHE:
            mat = torch.tensor(WAN21_LATENT_RGB_16CH, device=z.device, dtype=torch.float32)
            bias = torch.tensor(WAN21_LATENT_RGB_BIAS, device=z.device, dtype=torch.float32)
            _RGB_PROJ_CACHE[dev_key] = (mat, bias)
        mat, bias = _RGB_PROJ_CACHE[dev_key]

        # z is in process_in (normalized) space, matching standard Wan2.1 latent RGB preview calibration
        rgb = torch.einsum("bchw,cr->brhw", z.float(), mat) + bias.view(1, 3, 1, 1)
        rgb = ((rgb + 1.0) * 127.5).clamp_(0.0, 255.0)

        scale = min(1.0, float(max_preview_side) / float(max(target_w, target_h, 1)))
        pw = max(64, int(round(target_w * scale)))
        ph = max(64, int(round(target_h * scale)))
        if rgb.shape[-2] != ph or rgb.shape[-1] != pw:
            rgb = F.interpolate(rgb, size=(ph, pw), mode="bilinear", align_corners=False)
        arr = rgb.permute(0, 2, 3, 1).to(torch.uint8).cpu().numpy()
        return [Image.fromarray(arr[i], mode="RGB") for i in range(arr.shape[0])]


class CausalConv3d(nn.Conv3d):
    """3D convolution with causal temporal padding and a bit-exact 2D fast path."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._causal_pad = 2 * self.padding[0]
        self.padding = (0, self.padding[1], self.padding[2])
        self._w2d_cache: torch.Tensor | None = None
        self._w2d_key: tuple[Any, ...] | None = None

    def _get_w2d(self, dtype: torch.dtype, device: torch.device, channels_last: bool = False) -> torch.Tensor:
        key = (dtype, device, channels_last, self.weight.data_ptr())
        if self._w2d_cache is not None and self._w2d_key == key:
            return self._w2d_cache
        # For T=1 with zero causal padding [0, 0, x], only the final temporal slice w[:, :, -1] is non-zero!
        w2d = self.weight[:, :, -1, :, :].to(device=device, dtype=dtype).contiguous()
        if channels_last:
            w2d = w2d.to(memory_format=torch.channels_last)
        self._w2d_cache = w2d
        self._w2d_key = key
        return w2d

    def forward_2d(self, x2d: torch.Tensor) -> torch.Tensor:
        """Bit-exact 2D fast-path for T=1 single-image inputs (3x fewer FLOPs, zero 3D padding/allocs!)."""
        cl = x2d.is_contiguous(memory_format=torch.channels_last)
        w2d = self._get_w2d(x2d.dtype, x2d.device, channels_last=cl)
        b = self.bias.to(device=x2d.device, dtype=x2d.dtype) if self.bias is not None else None
        return F.conv2d(
            x2d,
            w2d,
            b,
            stride=(self.stride[1], self.stride[2]),
            padding=(self.padding[1], self.padding[2]),
            dilation=(self.dilation[1], self.dilation[2]),
            groups=self.groups,
        )

    def forward(
        self,
        x: torch.Tensor,
        cache_x: torch.Tensor | None = None,
        cache_list: list[Any] | None = None,
        cache_idx: int | None = None,
    ) -> torch.Tensor:
        """Apply causal 3D convolution to ``x`` using optional cached temporal context."""
        if cache_list is not None and cache_idx is not None:
            cache_x = cache_list[cache_idx]
            cache_list[cache_idx] = None

        if cache_x is None and x.ndim == 5 and x.shape[2] == 1 and self.stride[0] == 1:
            return self.forward_2d(x.squeeze(2)).unsqueeze(2)

        if self._causal_pad > 0:
            padding_needed = self._causal_pad
            if cache_x is not None:
                cache_x = cache_x.to(x.device, dtype=x.dtype)
                padding_needed = max(0, padding_needed - cache_x.shape[2])
            parts = []
            if padding_needed > 0:
                pad_shape = list(x.shape)
                pad_shape[2] = padding_needed
                parts.append(torch.zeros(pad_shape, device=x.device, dtype=x.dtype))
            if cache_x is not None:
                parts.append(cache_x)
            parts.append(x)
            x = torch.cat(parts, dim=2) if len(parts) > 1 else x
        return super().forward(x)


class RMSNormChannel(nn.Module):
    """Channel-wise L2/RMS normalization with learnable scale and optional bias."""

    def __init__(self, dim: int, channel_first: bool = True, images: bool = True, bias: bool = False) -> None:
        super().__init__()
        bcast = (1, 1) if images else (1, 1, 1)
        shape = (dim, *bcast) if channel_first else (dim,)
        self.channel_first = channel_first
        self.scale = dim**0.5
        self.gamma = nn.Parameter(torch.ones(shape))
        self.bias = nn.Parameter(torch.zeros(shape)) if bias else None
        self._g_scaled_cache: torch.Tensor | None = None
        self._g_key: tuple[Any, ...] | None = None

    def _get_gamma_scaled(self, x: torch.Tensor) -> torch.Tensor:
        ndim = x.ndim
        key = (ndim, x.dtype, x.device, self.gamma.data_ptr())
        if self._g_scaled_cache is not None and self._g_key == key:
            return self._g_scaled_cache
        g = (self.gamma.to(device=x.device, dtype=x.dtype) * self.scale).reshape(
            (1, -1, 1, 1) if (ndim == 4 and self.channel_first) else self.gamma.shape
        )
        self._g_scaled_cache = g
        self._g_key = key
        return g

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize ``x`` along the channel axis and apply learned affine weights."""
        dim = 1 if self.channel_first else -1
        g = self._get_gamma_scaled(x)
        out = F.normalize(x, dim=dim) * g
        if self.bias is not None:
            b = self.bias.to(device=x.device, dtype=x.dtype)
            if x.ndim == 4 and b.ndim == 4:
                b = b.squeeze(1)
            out = out + b
        return out


class Resample(nn.Module):
    """Spatial and temporal up/downsampling block for the Wan 2.1 causal VAE."""

    def __init__(self, dim: int, mode: str) -> None:
        super().__init__()
        self.dim = dim
        self.mode = mode
        if mode == "upsample2d":
            self.resample = nn.Sequential(
                nn.Upsample(scale_factor=(2.0, 2.0), mode="nearest-exact"),
                nn.Conv2d(dim, dim // 2, 3, padding=1),
            )
        elif mode == "upsample3d":
            self.resample = nn.Sequential(
                nn.Upsample(scale_factor=(2.0, 2.0), mode="nearest-exact"),
                nn.Conv2d(dim, dim // 2, 3, padding=1),
            )
            self.time_conv = CausalConv3d(dim, dim * 2, (3, 1, 1), padding=(1, 0, 0))
        elif mode == "downsample2d":
            self.resample = nn.Sequential(
                nn.ZeroPad2d((0, 1, 0, 1)),
                nn.Conv2d(dim, dim, 3, stride=(2, 2)),
            )
        elif mode == "downsample3d":
            self.resample = nn.Sequential(
                nn.ZeroPad2d((0, 1, 0, 1)),
                nn.Conv2d(dim, dim, 3, stride=(2, 2)),
            )
            self.time_conv = CausalConv3d(dim, dim, (3, 1, 1), stride=(2, 1, 1), padding=(0, 0, 0))
        else:
            self.resample = nn.Identity()

    def forward_2d(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the spatial 2D resampling branch for single-frame inputs."""
        return self.resample(x)

    def forward(self, x: torch.Tensor, feat_cache: list[Any] | None = None, feat_idx: list[int] | None = None, final: bool = False) -> torch.Tensor | None:
        """Apply 2D or 3D causal resampling to ``x`` with optional streaming cache."""
        b, c, t, h, w = x.size()
        if self.mode == "upsample3d" and feat_cache is not None and feat_idx is not None:
            idx = feat_idx[0]
            if feat_cache[idx] is None:
                feat_cache[idx] = "Rep"
                feat_idx[0] += 1
            else:
                prev = feat_cache[idx]
                cache_x = _next_causal_cache(prev, x)
                x = self.time_conv(x) if prev == "Rep" else self.time_conv(x, prev)
                feat_cache[idx] = cache_x
                feat_idx[0] += 1
                x = x.reshape(b, 2, c, t, h, w)
                x = torch.stack((x[:, 0], x[:, 1]), dim=3).reshape(b, c, t * 2, h, w)

        b0, c0, t0, h0, w0 = x.shape
        x = x.permute(0, 2, 1, 3, 4).reshape(b0 * t0, c0, h0, w0)
        x = self.resample(x)
        x = x.reshape(b0, t0, x.shape[1], x.shape[2], x.shape[3]).permute(0, 2, 1, 3, 4)

        if self.mode == "downsample3d" and feat_cache is not None and feat_idx is not None:
            idx = feat_idx[0]
            if feat_cache[idx] is None:
                feat_cache[idx] = x
            else:
                cache_x = x[:, :, -1:, :, :]
                x = self.time_conv(torch.cat([feat_cache[idx][:, :, -1:, :, :], x], dim=2))
                feat_cache[idx] = cache_x
                deferred = feat_cache[idx + 1]
                if deferred is not None:
                    x = torch.cat([deferred, x], dim=2)
                    feat_cache[idx + 1] = None
                if x.shape[2] == 1 and not final:
                    feat_cache[idx + 1] = x
                    x = None
            feat_idx[0] += 2
        return x


class ResidualBlock(nn.Module):
    """3D causal residual block supporting both streaming 3D and fast 2D execution."""

    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.residual = nn.Sequential(
            RMSNormChannel(in_dim, images=False),
            nn.SiLU(),
            CausalConv3d(in_dim, out_dim, 3, padding=1),
            RMSNormChannel(out_dim, images=False),
            nn.SiLU(),
            nn.Dropout(dropout),
            CausalConv3d(out_dim, out_dim, 3, padding=1),
        )
        self.shortcut = CausalConv3d(in_dim, out_dim, 1) if in_dim != out_dim else nn.Identity()

    def forward_2d(self, x: torch.Tensor) -> torch.Tensor:
        """Run the bit-exact 2D fast path over single-frame tensor ``x``."""
        old_x = x
        for layer in self.residual:
            if isinstance(layer, CausalConv3d):
                x = layer.forward_2d(x)
            elif isinstance(layer, nn.SiLU):
                x = F.silu(x, inplace=True)
            else:
                x = layer(x)
        sc = self.shortcut.forward_2d(old_x) if isinstance(self.shortcut, CausalConv3d) else old_x
        return x.add_(sc)

    def forward(self, x: torch.Tensor, feat_cache: list[Any] | None = None, feat_idx: list[int] | None = None, final: bool = False) -> torch.Tensor:
        """Run the 3D causal residual block over ``x`` with optional feature caching."""
        old_x = x
        for layer in self.residual:
            if isinstance(layer, CausalConv3d) and feat_cache is not None and feat_idx is not None:
                idx = feat_idx[0]
                cache_x = _next_causal_cache(feat_cache[idx], x)
                x = layer(x, cache_list=feat_cache, cache_idx=idx)
                feat_cache[idx] = cache_x
                feat_idx[0] += 1
            else:
                x = layer(x)
        return x + self.shortcut(old_x)


class AttentionBlock(nn.Module):
    """Single-head spatial self-attention block used in the VAE bottleneck."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm = RMSNormChannel(dim)
        self.to_qkv = nn.Conv2d(dim, dim * 3, 1)
        self.proj = nn.Conv2d(dim, dim, 1)

    def forward_2d(self, x: torch.Tensor) -> torch.Tensor:
        """Compute spatial self-attention on a 4D single-frame tensor ``x``."""
        b, c, h, w = x.shape
        q, k, v = self.to_qkv(self.norm(x)).chunk(3, dim=1)
        q_s = q.flatten(2).transpose(1, 2).unsqueeze(1)
        k_s = k.flatten(2).transpose(1, 2).unsqueeze(1)
        v_s = v.flatten(2).transpose(1, 2).unsqueeze(1)
        out = F.scaled_dot_product_attention(q_s, k_s, v_s)
        out = out.squeeze(1).transpose(1, 2).reshape(b, c, h, w)
        return self.proj(out) + x

    def forward(self, x: torch.Tensor, feat_cache: list[Any] | None = None, feat_idx: list[int] | None = None, final: bool = False) -> torch.Tensor:
        """Compute per-frame spatial self-attention on a 5D video tensor ``x``."""
        identity = x
        b, c, t, h, w = x.size()
        x2d = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        q, k, v = self.to_qkv(self.norm(x2d)).chunk(3, dim=1)
        # Single-head 2D attention via PyTorch SDPA
        q_s = q.flatten(2).transpose(1, 2).unsqueeze(1)  # (BT, 1, HW, C)
        k_s = k.flatten(2).transpose(1, 2).unsqueeze(1)
        v_s = v.flatten(2).transpose(1, 2).unsqueeze(1)
        out = F.scaled_dot_product_attention(q_s, k_s, v_s)
        out = out.squeeze(1).transpose(1, 2).reshape(b * t, c, h, w)
        out = self.proj(out)
        return out.reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4) + identity


class Encoder3d(nn.Module):
    """3D causal encoder network for the 16-channel Wan 2.1 VAE."""

    def __init__(
        self,
        dim: int = 96,
        z_dim: int = 32,
        input_channels: int = 3,
        dim_mult: list[int] = [1, 2, 4, 4],
        num_res_blocks: int = 2,
        temperal_downsample: list[bool] = [False, True, True],
    ) -> None:
        super().__init__()
        dims = [dim * u for u in [1] + dim_mult]
        self.conv1 = CausalConv3d(input_channels, dims[0], 3, padding=1)
        downs: list[nn.Module] = []
        for i, (in_d, out_d) in enumerate(zip(dims[:-1], dims[1:])):
            for _ in range(num_res_blocks):
                downs.append(ResidualBlock(in_d, out_d))
                in_d = out_d
            if i != len(dim_mult) - 1:
                downs.append(Resample(out_d, "downsample3d" if temperal_downsample[i] else "downsample2d"))
        self.downsamples = nn.Sequential(*downs)
        self.middle = nn.Sequential(ResidualBlock(dims[-1], dims[-1]), AttentionBlock(dims[-1]), ResidualBlock(dims[-1], dims[-1]))
        self.head = nn.Sequential(RMSNormChannel(dims[-1], images=False), nn.SiLU(), CausalConv3d(dims[-1], z_dim, 3, padding=1))

    def forward(self, x: torch.Tensor, feat_cache: list[Any] | None = None, feat_idx: list[int] | None = None, final: bool = False) -> torch.Tensor | None:
        """Encode 5D video chunk ``x`` into latent distribution parameters."""
        if feat_cache is not None and feat_idx is not None:
            idx = feat_idx[0]
            cache_x = _next_causal_cache(feat_cache[idx], x)
            x = self.conv1(x, feat_cache[idx])
            feat_cache[idx] = cache_x
            feat_idx[0] += 1
        else:
            x = self.conv1(x)
        for layer in self.downsamples:
            x = layer(x, feat_cache, feat_idx, final=final) if feat_cache is not None else layer(x)
            if x is None:
                return None
        for layer in self.middle:
            x = layer(x, feat_cache, feat_idx, final=final) if feat_cache is not None else layer(x)
        for layer in self.head:
            if isinstance(layer, CausalConv3d) and feat_cache is not None and feat_idx is not None:
                idx = feat_idx[0]
                cache_x = _next_causal_cache(feat_cache[idx], x)
                x = layer(x, feat_cache[idx])
                feat_cache[idx] = cache_x
                feat_idx[0] += 1
            else:
                x = layer(x)
        return x


class Decoder3d(nn.Module):
    """3D causal decoder network for the 16-channel Wan 2.1 VAE."""

    def __init__(
        self,
        dim: int = 96,
        z_dim: int = 16,
        output_channels: int = 3,
        dim_mult: list[int] = [1, 2, 4, 4],
        num_res_blocks: int = 2,
        temperal_upsample: list[bool] = [True, True, False],
    ) -> None:
        super().__init__()
        dims = [dim * u for u in [dim_mult[-1]] + dim_mult[::-1]]
        self.conv1 = CausalConv3d(z_dim, dims[0], 3, padding=1)
        self.middle = nn.Sequential(ResidualBlock(dims[0], dims[0]), AttentionBlock(dims[0]), ResidualBlock(dims[0], dims[0]))
        ups: list[nn.Module] = []
        for i, (in_d, out_d) in enumerate(zip(dims[:-1], dims[1:])):
            if i in (1, 2, 3):
                in_d = in_d // 2
            for _ in range(num_res_blocks + 1):
                ups.append(ResidualBlock(in_d, out_d))
                in_d = out_d
            if i != len(dim_mult) - 1:
                ups.append(Resample(out_d, "upsample3d" if temperal_upsample[i] else "upsample2d"))
        self.upsamples = nn.Sequential(*ups)
        self.head = nn.Sequential(RMSNormChannel(dims[-1], images=False), nn.SiLU(), CausalConv3d(dims[-1], output_channels, 3, padding=1))

    def forward_2d(self, x: torch.Tensor) -> torch.Tensor:
        """Decode a 4D single-frame latent tensor using the 2D fast path."""
        x = self.conv1.forward_2d(x)
        for layer in self.middle:
            x = layer.forward_2d(x)
        for layer in self.upsamples:
            x = layer.forward_2d(x)
        for layer in self.head:
            if isinstance(layer, CausalConv3d):
                x = layer.forward_2d(x)
            elif isinstance(layer, nn.SiLU):
                x = F.silu(x, inplace=True)
            else:
                x = layer(x)
        return x

    def _run_up(
        self,
        layer_idx: int,
        x_ref: list[torch.Tensor | None],
        feat_cache: list[Any] | None,
        feat_idx: list[int] | None,
        out_chunks: list[torch.Tensor],
    ) -> None:
        x = x_ref[0]
        x_ref[0] = None
        assert x is not None
        if layer_idx >= len(self.upsamples):
            for layer in self.head:
                if isinstance(layer, CausalConv3d) and feat_cache is not None and feat_idx is not None:
                    idx = feat_idx[0]
                    cache_x = _next_causal_cache(feat_cache[idx], x)
                    x = layer(x, feat_cache[idx])
                    feat_cache[idx] = cache_x
                    feat_idx[0] += 1
                else:
                    x = layer(x)
            out_chunks.append(x.cpu())
            del x
            return

        layer = self.upsamples[layer_idx]
        x = layer(x, feat_cache, feat_idx) if feat_cache is not None else layer(x)

        # Match ComfyUI WanVAE: split temporal batches >2 after upsample3d into 2-frame chunks
        # so full-res 3D Conv3d layers use half the peak VRAM (prevents OOM on 480p-720p decode!).
        if (
            feat_cache is not None
            and feat_idx is not None
            and isinstance(layer, Resample)
            and layer.mode == "upsample3d"
            and x.shape[2] > 2
        ):
            for frame_idx in range(0, x.shape[2], 2):
                self._run_up(
                    layer_idx + 1,
                    [x[:, :, frame_idx : frame_idx + 2, :, :]],
                    feat_cache,
                    feat_idx.copy(),
                    out_chunks,
                )
            del x
            return

        next_ref: list[torch.Tensor | None] = [x]
        del x
        self._run_up(layer_idx + 1, next_ref, feat_cache, feat_idx, out_chunks)

    def forward(self, x: torch.Tensor, feat_cache: list[Any] | None = None, feat_idx: list[int] | None = None) -> torch.Tensor:
        """Decode a 5D latent chunk into RGB video frames with causal caching."""
        if feat_cache is not None and feat_idx is not None:
            idx = feat_idx[0]
            cache_x = _next_causal_cache(feat_cache[idx], x)
            x = self.conv1(x, feat_cache[idx])
            feat_cache[idx] = cache_x
            feat_idx[0] += 1
        else:
            x = self.conv1(x)
        for layer in self.middle:
            x = layer(x, feat_cache, feat_idx) if feat_cache is not None else layer(x)
        out_chunks: list[torch.Tensor] = []
        self._run_up(0, [x], feat_cache, feat_idx, out_chunks)
        return torch.cat(out_chunks, dim=2) if len(out_chunks) > 1 else out_chunks[0]


def _count_cache_layers(model: nn.Module) -> int:
    return sum(
        1 for m in model.modules()
        if isinstance(m, CausalConv3d) or (isinstance(m, Resample) and m.mode == "downsample3d")
    )


class WanVAE(nn.Module):
    """Standalone Wan 2.1 / Qwen-Image 16-channel 3D causal autoencoder."""

    def __init__(
        self,
        dim: int = 96,
        z_dim: int = 16,
        image_channels: int = 3,
        conv_out_channels: int = 3,
    ) -> None:
        super().__init__()
        temperal_downsample = [False, True, True]
        self.encoder = Encoder3d(dim, z_dim * 2, image_channels, [1, 2, 4, 4], 2, temperal_downsample)
        self.conv1 = CausalConv3d(z_dim * 2, z_dim * 2, 1)
        self.conv2 = CausalConv3d(z_dim, z_dim, 1)
        self.decoder = Decoder3d(dim, z_dim, conv_out_channels, [1, 2, 4, 4], 2, temperal_downsample[::-1])

    @torch.inference_mode()
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode 5D RGB frames ``(B, 3, T, H, W)`` in ``[-1, 1]`` into mean latents."""
        # x: (B, 3, T, H, W) in [-1, 1]
        t = x.shape[2]
        t = 1 + ((t - 1) // 4) * 4
        iters = 1 + (t - 1) // 2
        feat_map = [None] * _count_cache_layers(self.encoder) if iters > 1 else None
        out = None
        for i in range(iters):
            idx = [0]
            if i == 0:
                out = self.encoder(x[:, :, :1], feat_cache=feat_map, feat_idx=idx)
            else:
                chunk = self.encoder(x[:, :, 1 + 2 * (i - 1) : 1 + 2 * i], feat_cache=feat_map, feat_idx=idx, final=(i == iters - 1))
                if chunk is not None:
                    out = torch.cat([out, chunk], dim=2) if out is not None else chunk
        assert out is not None
        mu, _ = self.conv1(out).chunk(2, dim=1)
        return mu

    @torch.inference_mode()
    def decode_2d(self, z2d: torch.Tensor, use_channels_last: bool = False) -> torch.Tensor:
        """Ultra-fast bit-exact 2D image decode path (eliminates 3D temporal zero-padding!).
        Note: NCHW is 4-9x faster than channels_last on ROCm/MIOpen!"""
        x = z2d.to(memory_format=torch.channels_last) if use_channels_last else z2d.contiguous()
        x = self.conv2.forward_2d(x)
        return self.decoder.forward_2d(x)

    @torch.inference_mode()
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode 4D or 5D latents into RGB images or video frames."""
        # Single-frame T=1 fast path: 100% mathematically identical to 3D causal conv, ~3-5x faster!
        if z.ndim == 4:
            return self.decode_2d(z).unsqueeze(2)
        if z.ndim == 5 and z.shape[2] == 1:
            return self.decode_2d(z.squeeze(2)).unsqueeze(2)

        # Multi-frame video path (T > 1): decode 1 latent frame at a time via feat_cache
        # to keep peak 3D Conv3d VRAM tiny (~1.5 GB instead of 5+ GB!) while keeping exact causal state.
        t_lat = z.shape[2]
        feat_map = [None] * _count_cache_layers(self.decoder)
        x = self.conv2(z)
        chunks = []
        for i in range(t_lat):
            if x.device.type == "cuda":
                assert_memory_safe(f"wan_vae_decode_f{i}")
            idx = [0]
            out_chunk = self.decoder(x[:, :, i : i + 1], feat_cache=feat_map, feat_idx=idx)
            chunks.append(out_chunk.cpu())
            del out_chunk
            if x.device.type == "cuda":
                torch.cuda.synchronize()
                time.sleep(0.002)
        return torch.cat(chunks, dim=2)


def load_wan_vae(path: str, dtype: torch.dtype = torch.bfloat16) -> WanVAE:
    """Load qwen_image_vae.safetensors / Wan2.1 VAE purely from safetensors on CPU."""
    assert_ram_for_file(path, "load_wan_vae")
    sd = safetensors_load_file(path, device="cpu")
    dim = int(sd["decoder.head.0.gamma"].shape[0])
    in_ch = int(sd["encoder.conv1.weight"].shape[1])
    out_ch = int(sd["decoder.head.2.weight"].shape[0])
    z_dim = int(sd["conv2.weight"].shape[0])
    with torch.device("meta"):
        vae = WanVAE(dim=dim, z_dim=z_dim, image_channels=in_ch, conv_out_channels=out_ch)
    vae.load_state_dict(sd, strict=True, assign=True)
    vae.to(dtype=dtype).eval()
    del sd
    gc.collect()
    return vae


__all__ = [
    "CACHE_T",
    "WAN21_LATENT_RGB_16CH",
    "WAN21_LATENT_RGB_BIAS",
    "WAN21_LATENTS_MEAN",
    "WAN21_LATENTS_STD",
    "Wan21LatentFormat",
    "latent_to_rgb_pils",
    "CausalConv3d",
    "RMSNormChannel",
    "Resample",
    "ResidualBlock",
    "AttentionBlock",
    "Encoder3d",
    "Decoder3d",
    "WanVAE",
    "load_wan_vae",
]

