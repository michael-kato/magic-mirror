"""Shared PyTorch runtime primitives: Wan latent normalization, configurable RMSNorm, and tensor-to-PIL conversion."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

RMSNormCastMode = Literal["native", "fp32_fused", "fp32_manual", "fp32_norm_cast_before_weight"]
TensorLayout = Literal["nchw", "nhwc", "ncthw"]
TensorValueRange = Literal["zero_one", "neg_one_one"]


class BaseWanLatentFormat:
    """Shared mean/std normalization base class for Wan 2.1 (16-ch) and Wan 2.2 (48-ch) latents."""

    latent_channels: int
    latent_dimensions: int = 3
    spacial_downscale_ratio: int
    temporal_downscale_ratio: int = 4

    def __init__(self, mean: Sequence[float], std: Sequence[float]) -> None:
        channels = len(mean)
        self.mean = torch.tensor(mean, dtype=torch.float32).view(1, channels, 1, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(1, channels, 1, 1, 1)

    def _stats_for(self, latent: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean = self.mean.to(device=latent.device, dtype=latent.dtype)
        std = self.std.to(device=latent.device, dtype=latent.dtype)
        if latent.ndim == 4:
            mean = mean.squeeze(2)
            std = std.squeeze(2)
        return mean, std

    def process_in(self, latent: torch.Tensor) -> torch.Tensor:
        mean, std = self._stats_for(latent)
        return (latent - mean) / std

    def process_out(self, latent: torch.Tensor) -> torch.Tensor:
        mean, std = self._stats_for(latent)
        return latent * std + mean


class BaseRMSNorm(nn.Module):
    """Configurable RMSNorm primitive preserving exact cast mode, weight dtype, grad flag, and eps attribute."""

    def __init__(
        self,
        dim: int,
        eps: float = 1e-6,
        *,
        cast_mode: RMSNormCastMode = "native",
        weight_dtype: torch.dtype | None = None,
        requires_grad: bool = True,
        eps_attr: str = "eps",
    ) -> None:
        super().__init__()
        if cast_mode not in ("native", "fp32_fused", "fp32_manual", "fp32_norm_cast_before_weight"):
            raise ValueError(f"Unsupported RMSNorm cast_mode: {cast_mode!r}")
        self._cast_mode: RMSNormCastMode = cast_mode
        self._eps_attr: str = eps_attr
        setattr(self, eps_attr, eps)
        w = torch.ones(dim, dtype=weight_dtype) if weight_dtype is not None else torch.ones(dim)
        self.weight = nn.Parameter(w, requires_grad=requires_grad)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        eps = getattr(self, self._eps_attr)
        if self._cast_mode == "native":
            w = self.weight if self.weight.dtype == x.dtype else self.weight.to(dtype=x.dtype)
            return F.rms_norm(x, (x.shape[-1],), w, eps)
        if self._cast_mode == "fp32_fused":
            return F.rms_norm(x.float(), (x.shape[-1],), self.weight.float(), eps).to(x.dtype)
        if self._cast_mode == "fp32_manual":
            var = x.float().pow(2).mean(-1, keepdim=True)
            xn = x.float() * torch.rsqrt(var + eps)
            return (self.weight.to(device=x.device, dtype=torch.float32) * xn).to(x.dtype)
        # fp32_norm_cast_before_weight
        xf = x.float()
        inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
        return (xf * inv).to(x.dtype) * self.weight.to(device=x.device, dtype=x.dtype)


def tensor_to_uint8_gpu(
    tensor: torch.Tensor,
    *,
    layout: TensorLayout = "nchw",
    value_range: TensorValueRange = "zero_one",
    round_values: bool = True,
) -> torch.Tensor:
    """Convert an image or video float tensor to contiguous channel-last uint8 on `tensor.device`."""
    t = tensor.detach()
    if layout == "nchw":
        if t.ndim == 5:
            t = t[:, :, 0]
    elif layout == "nhwc":
        if t.ndim == 5:
            t = t[:, 0]
        if t.ndim == 3:
            t = t.unsqueeze(0)
        t = t[..., :3]
    elif layout != "ncthw":
        raise ValueError(f"Unsupported tensor layout: {layout!r}")

    t = t.float()
    if value_range == "zero_one":
        t = t.clamp(0.0, 1.0).mul_(255.0)
    elif value_range == "neg_one_one":
        t = t.clamp(-1.0, 1.0).add_(1.0).mul_(127.5)
    else:
        raise ValueError(f"Unsupported value_range: {value_range!r}")

    if round_values:
        t = t.round_()
    u8 = t.to(torch.uint8)

    if layout == "nchw":
        return u8.permute(0, 2, 3, 1).contiguous()
    if layout == "ncthw":
        return u8.permute(0, 2, 3, 4, 1).contiguous()
    return u8.contiguous()


def tensor_to_pils(
    tensor: torch.Tensor,
    *,
    layout: TensorLayout = "nchw",
    value_range: TensorValueRange = "zero_one",
    round_values: bool = True,
) -> list[Image.Image] | list[list[Image.Image]]:
    """Convert an image (`nchw`/`nhwc`) or video (`ncthw`) tensor to PIL RGB image(s)."""
    arr = tensor_to_uint8_gpu(
        tensor,
        layout=layout,
        value_range=value_range,
        round_values=round_values,
    ).cpu().numpy()
    if layout == "ncthw":
        return [[Image.fromarray(arr[bi, fi]) for fi in range(arr.shape[1])] for bi in range(arr.shape[0])]
    return [Image.fromarray(frame) for frame in arr]
