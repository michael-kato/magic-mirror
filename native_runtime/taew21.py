"""
Standalone pure-PyTorch Tiny AutoEncoder for Wan 2.1 (taew2_1.safetensors / TAEHV).
Includes a bit-exact T=1 single-image fast-path that prunes the 3 discarded video frames
at full resolution for ~3-4x faster live decoding!
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import load_file as safetensors_load_file


class Clamp(nn.Module):
    """Smooth tanh activation clamping tensor values to (-3, 3)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply scaled tanh clamping to x."""
        return torch.tanh(x / 3.0) * 3.0


class MemBlock(nn.Module):
    """Causal recurrent 2D residual block concatenating current and previous frame features."""

    def __init__(self, n_in: int, n_out: int) -> None:
        super().__init__()
        self.act = nn.ReLU(inplace=True)
        self.conv = nn.Sequential(
            nn.Conv2d(n_in * 2, n_out, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(n_out, n_out, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(n_out, n_out, 3, padding=1),
        )
        self.skip = nn.Conv2d(n_in, n_out, 1, bias=False) if n_in != n_out else nn.Identity()

    def forward(self, x: torch.Tensor, past: torch.Tensor) -> torch.Tensor:
        """Combine current features x with past temporal state via residual convolution."""
        return self.act(self.conv(torch.cat([x, past], dim=1)) + self.skip(x))


class TGrow(nn.Module):
    """Temporal upsampling layer expanding frame count by stride via 1x1 channel projection."""

    def __init__(self, n_f: int, stride: int) -> None:
        super().__init__()
        self.stride = stride
        self.conv = nn.Conv2d(n_f, n_f * stride, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Expand temporal frames by self.stride."""
        _, c, h, w = x.shape
        return self.conv(x).reshape(-1, c, h, w)


class TAEW21Decoder(nn.Module):
    """
    Pure-PyTorch TAEW2.1 decoder (loads `decoder.*` weights from taew2_1.safetensors).
    Input: (B, 16, H, W) Wan2.1 latent (normalized process_in space).
    Output: (B, 3, 8*H, 8*W) RGB in [0, 1].
    """

    def __init__(self, latent_channels: int = 16) -> None:
        super().__init__()
        act = nn.ReLU(inplace=True)
        n_f = [256, 128, 64, 64]
        self.decoder = nn.Sequential(
            Clamp(),                                               # 0
            nn.Conv2d(latent_channels, n_f[0], 3, padding=1),      # 1
            act,                                                   # 2
            MemBlock(n_f[0], n_f[0]),                              # 3
            MemBlock(n_f[0], n_f[0]),                              # 4
            MemBlock(n_f[0], n_f[0]),                              # 5
            nn.Upsample(scale_factor=2, mode="nearest"),           # 6
            TGrow(n_f[0], 1),                                      # 7 (T=1 -> 1)
            nn.Conv2d(n_f[0], n_f[1], 3, padding=1, bias=False),   # 8
            MemBlock(n_f[1], n_f[1]),                              # 9
            MemBlock(n_f[1], n_f[1]),                              # 10
            MemBlock(n_f[1], n_f[1]),                              # 11
            nn.Upsample(scale_factor=2, mode="nearest"),           # 12
            TGrow(n_f[1], 2),                                      # 13 (T=1 -> 2)
            nn.Conv2d(n_f[1], n_f[2], 3, padding=1, bias=False),   # 14
            MemBlock(n_f[2], n_f[2]),                              # 15
            MemBlock(n_f[2], n_f[2]),                              # 16
            MemBlock(n_f[2], n_f[2]),                              # 17
            nn.Upsample(scale_factor=2, mode="nearest"),           # 18
            TGrow(n_f[2], 2),                                      # 19 (T=2 -> 4; final frame is index 3!)
            nn.Conv2d(n_f[2], n_f[3], 3, padding=1, bias=False),   # 20
            act,                                                   # 21
            nn.Conv2d(n_f[3], 3, 3, padding=1),                    # 22
        )
        self._tgrow19_second_half: torch.Tensor | None = None
        self._tgrow19_key: tuple[Any, ...] | None = None

    def _get_tgrow19_last_weight(self, x: torch.Tensor) -> torch.Tensor:
        w = self.decoder[19].conv.weight  # (128, 64, 1, 1)
        key = (w.data_ptr(), x.device, x.dtype)
        if self._tgrow19_second_half is not None and self._tgrow19_key == key:
            return self._tgrow19_second_half
        # Second half of stride-2 TGrow weight produces frame 3 directly from frame 1!
        self._tgrow19_second_half = w[w.shape[0] // 2 :].to(device=x.device, dtype=x.dtype).contiguous()
        self._tgrow19_key = key
        return self._tgrow19_second_half

    @torch.inference_mode()
    def decode_2d(self, z: torch.Tensor) -> torch.Tensor:
        """
        Ultra-fast bit-exact single-frame T=1 decode:
        - Stage 1 (H, W) & Stage 2 (2H, 2W): T=1, zero past memory
        - Stage 3 (4H, 4W): T=2 ([frame0, frame1]) with exact MemBlock recurrence
        - Stage 4 (8H, 8W full resolution!): prunes frames 0..2 and computes ONLY frame 3 directly (4x faster!)
        Returns (B, 3, 8H, 8W) in [0, 1].
        """
        if z.ndim == 5:
            z = z[:, :, 0]
        b = z.shape[0]
        d = self.decoder

        # Stage 1: latent resolution (T=1)
        x = d[2](d[1](d[0](z)))
        z0 = torch.zeros_like(x)
        x = d[3](x, z0)
        x = d[4](x, z0)
        x = d[5](x, z0)

        # Stage 2: 2x resolution (T=1)
        x = d[8](d[7](d[6](x)))
        z1 = torch.zeros_like(x)
        x = d[9](x, z1)
        x = d[10](x, z1)
        x = d[11](x, z1)

        # Stage 3: 4x resolution (T=2: frame0 and frame1 produced by TGrow(128, 2))
        x = d[12](x)  # (B, 128, 4H, 4W)
        # TGrow(128, 2): (B, 256, 4H, 4W) -> (B, 2, 128, 4H, 4W) -> (2B, 128, 4H, 4W)
        x = d[13].conv(x).view(b, 2, -1, x.shape[-2], x.shape[-1]).reshape(b * 2, -1, x.shape[-2], x.shape[-1])
        x = d[14](x)  # (2B, 64, 4H, 4W)

        # MemBlocks 15, 16, 17 with exact temporal shift: past[0]=0, past[1]=frame0
        for bi in (15, 16, 17):
            x_bt = x.view(b, 2, -1, x.shape[-2], x.shape[-1])
            past = torch.cat([torch.zeros_like(x_bt[:, :1]), x_bt[:, :1]], dim=1).reshape_as(x)
            x = d[bi](x, past)

        # Stage 4: 8x FULL resolution — ONLY frame 1 feeds final frame 3 (frames 0,1,2 are trimmed!)
        # Extract frame 1 -> (B, 64, 4H, 4W), upsample 2x -> (B, 64, 8H, 8W), apply second half of TGrow19!
        f1 = x.view(b, 2, -1, x.shape[-2], x.shape[-1])[:, 1]
        f1 = d[18](f1)
        f3 = F.conv2d(f1, self._get_tgrow19_last_weight(f1))
        out = d[22](d[21](d[20](f3)))
        return out.clamp_(0.0, 1.0)

    @torch.inference_mode()
    def decode_to_uint8_gpu(self, z: torch.Tensor) -> torch.Tensor:
        """Decode single-frame latents directly to an NHWC uint8 tensor on the active device."""
        rgb = self.decode_2d(z)
        return rgb.mul_(255.0).to(torch.uint8).permute(0, 2, 3, 1).contiguous()

    @torch.inference_mode()
    def decode_to_pils(self, z: torch.Tensor) -> list[Image.Image]:
        """Decode single-frame latents into a list of RGB PIL images."""
        arr = self.decode_to_uint8_gpu(z).cpu().numpy()
        return [Image.fromarray(arr[i], mode="RGB") for i in range(arr.shape[0])]

    @torch.inference_mode()
    def decode_video(self, z_5d: torch.Tensor) -> torch.Tensor:
        """
        Fast parallel multi-frame video decode for Wan2.1 / Cosmos-Predict2 latents.
        Input:  (B, 16, T_lat, H, W) in process_in space.
        Output: (B, 4*T_lat - 3, 3, 8*H, 8*W) RGB in [0, 1].
        """
        if z_5d.ndim == 4:
            z_5d = z_5d.unsqueeze(2)
        b, c, t_lat, h, w = z_5d.shape
        if t_lat == 1:
            return self.decode_2d(z_5d[:, :, 0]).unsqueeze(1)

        # Reshape to (B*T, C, H, W) for batched 2D convs
        x = z_5d.permute(0, 2, 1, 3, 4).reshape(b * t_lat, c, h, w).contiguous()
        cur_t = t_lat
        for layer in self.decoder:
            if isinstance(layer, MemBlock):
                ch, hh, ww = x.shape[1], x.shape[2], x.shape[3]
                x_bt = x.view(b, cur_t, ch, hh, ww)
                past = torch.cat([torch.zeros_like(x_bt[:, :1]), x_bt[:, :-1]], dim=1).reshape_as(x)
                x = layer(x, past)
            elif isinstance(layer, TGrow):
                ch, hh, ww = x.shape[1], x.shape[2], x.shape[3]
                y = layer.conv(x)  # (B*T, stride*C, H, W)
                cur_t *= layer.stride
                x = y.view(b, cur_t, ch, hh, ww).reshape(b * cur_t, ch, hh, ww)
            else:
                x = layer(x)

        out = x.view(b, cur_t, 3, x.shape[-2], x.shape[-1])
        # Trim the first 3 causal warmup frames (matching TAEHV frames_to_trim = 3)
        out = out[:, 3:] if cur_t > 3 else out[:, -1:]
        return out.clamp_(0.0, 1.0)

    @torch.inference_mode()
    def decode_video_to_uint8_gpu(self, z_5d: torch.Tensor) -> torch.Tensor:
        """Decode (B, 16, T_lat, H, W) -> contiguous (B, T_out, 8*H, 8*W, 3) uint8 tensor on device."""
        rgb = self.decode_video(z_5d)  # (B, T_out, 3, H, W)
        return rgb.mul_(255.0).to(torch.uint8).permute(0, 1, 3, 4, 2).contiguous()

    @torch.inference_mode()
    def decode_video_to_pils(self, z_5d: torch.Tensor) -> list[list[Image.Image]]:
        """Decode (B, 16, T_lat, H, W) -> list[batch][frame] of PIL RGB images."""
        arr = self.decode_video_to_uint8_gpu(z_5d).cpu().numpy()
        return [[Image.fromarray(arr[bi, fi], mode="RGB") for fi in range(arr.shape[1])] for bi in range(arr.shape[0])]


def find_taew21_path(vae_dirs: list[Path]) -> str | None:
    """Auto-discover local taew2_1.safetensors / lighttaew2_1.safetensors in local VAE dirs."""
    for d in vae_dirs:
        if not d.is_dir():
            continue
        for f in sorted(d.iterdir()):
            if f.is_file() and f.suffix.lower() == ".safetensors":
                nl = f.name.lower()
                if "taew2_1" in nl or "taew21" in nl or "lighttaew2" in nl:
                    return str(f)
    return None


def load_taew21(path: str, dtype: torch.dtype = torch.bfloat16) -> TAEW21Decoder:
    """Load decoder weights from local taew2_1.safetensors directly with pure PyTorch."""
    sd = safetensors_load_file(path, device="cpu")
    dec_sd = {k: v for k, v in sd.items() if k.startswith("decoder.")}
    lat_ch = int(dec_sd["decoder.1.weight"].shape[1])
    model = TAEW21Decoder(latent_channels=lat_ch)
    model.load_state_dict(dec_sd, strict=True)
    model.to(dtype=dtype).eval()
    return model


__all__ = [
    "Clamp",
    "MemBlock",
    "TGrow",
    "TAEW21Decoder",
    "find_taew21_path",
    "load_taew21",
]

