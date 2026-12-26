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

from .asset_scan import find_matching_asset


class Clamp(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(x / 3.0) * 3.0


class MemBlock(nn.Module):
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
        return self.act(self.conv(torch.cat([x, past], dim=1)) + self.skip(x))


class TGrow(nn.Module):
    def __init__(self, n_f: int, stride: int) -> None:
        super().__init__()
        self.stride = stride
        self.conv = nn.Conv2d(n_f, n_f * stride, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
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
        use_cl = x.ndim == 4 and x.is_contiguous(memory_format=torch.channels_last) and not x.is_contiguous()
        mem_fmt = torch.channels_last if use_cl else torch.contiguous_format
        key = (w.data_ptr(), x.device, x.dtype, use_cl)
        if self._tgrow19_second_half is not None and self._tgrow19_key == key:
            return self._tgrow19_second_half
        # Second half of stride-2 TGrow weight produces frame 3 directly from frame 1!
        self._tgrow19_second_half = w[w.shape[0] // 2 :].to(device=x.device, dtype=x.dtype).contiguous(
            memory_format=mem_fmt
        )
        self._tgrow19_key = key
        return self._tgrow19_second_half

    def _uses_channels_last(self, x: torch.Tensor | None = None) -> bool:
        if x is not None and x.ndim == 4 and x.is_contiguous(memory_format=torch.channels_last) and not x.is_contiguous():
            return True
        conv1 = self.decoder[1]
        w = getattr(conv1, "qweight", None)
        if w is None:
            w = getattr(conv1, "weight", None)
        if isinstance(w, torch.Tensor) and w.ndim == 4:
            return w.is_contiguous(memory_format=torch.channels_last) and not w.is_contiguous()
        return False

    @staticmethod
    def _apply_tgrow_video(
        layer: TGrow,
        x: torch.Tensor,
        b: int,
        cur_t: int,
        use_cl: bool,
    ) -> tuple[torch.Tensor, int]:
        ch, hh, ww = x.shape[1], x.shape[2], x.shape[3]
        y = layer.conv(x)  # (B*cur_t, stride*C, H, W)
        stride = layer.stride
        new_t = cur_t * stride
        if stride == 1:
            return y, new_t
        if use_cl:
            # y is (B*cur_t, stride*C, H, W) in NHWC -> (B*cur_t, H, W, stride, C) -> (B*cur_t*stride, C, H, W) NHWC
            x_out = (
                y.permute(0, 2, 3, 1)
                .contiguous()
                .view(b * cur_t, hh, ww, stride, ch)
                .permute(0, 3, 1, 2, 4)
                .contiguous()
                .view(b * new_t, hh, ww, ch)
                .permute(0, 3, 1, 2)
            )
            return x_out, new_t
        x_out = y.view(b, new_t, ch, hh, ww).reshape(b * new_t, ch, hh, ww)
        return x_out, new_t

    @staticmethod
    def _apply_memblock_video(
        layer: MemBlock,
        x: torch.Tensor,
        b: int,
        cur_t: int,
        prev_state: torch.Tensor | None,
        use_cl: bool,
        capture_state: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        ch, hh, ww = x.shape[1], x.shape[2], x.shape[3]
        if use_cl:
            if cur_t == 1:
                if prev_state is None:
                    past = torch.zeros((b, hh, ww, ch), dtype=x.dtype, device=x.device).permute(0, 3, 1, 2)
                else:
                    past = prev_state
                new_state = x if capture_state else None
            else:
                x_bt_hwc = x.permute(0, 2, 3, 1).contiguous().view(b, cur_t, hh, ww, ch)
                if prev_state is None:
                    init_hwc = torch.zeros((b, 1, hh, ww, ch), dtype=x.dtype, device=x.device)
                else:
                    init_hwc = prev_state.permute(0, 2, 3, 1).contiguous().unsqueeze(1)
                past = (
                    torch.cat([init_hwc, x_bt_hwc[:, :-1]], dim=1)
                    .view(b * cur_t, hh, ww, ch)
                    .permute(0, 3, 1, 2)
                )
                new_state = x_bt_hwc[:, -1].contiguous().permute(0, 3, 1, 2) if capture_state else None
            return layer(x, past), new_state

        if cur_t == 1:
            past = torch.zeros((b, ch, hh, ww), dtype=x.dtype, device=x.device) if prev_state is None else prev_state
            new_state = x if capture_state else None
        else:
            x_bt = x.view(b, cur_t, ch, hh, ww)
            init_past = (
                torch.zeros((b, 1, ch, hh, ww), dtype=x.dtype, device=x.device)
                if prev_state is None
                else prev_state.unsqueeze(1)
            )
            past = torch.cat([init_past, x_bt[:, :-1]], dim=1).reshape_as(x)
            new_state = x_bt[:, -1].contiguous() if capture_state else None
        return layer(x, past), new_state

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
        rgb = self.decode_2d(z)
        return rgb.mul_(255.0).to(torch.uint8).permute(0, 2, 3, 1).contiguous()

    @torch.inference_mode()
    def decode_to_pils(self, z: torch.Tensor) -> list[Image.Image]:
        arr = self.decode_to_uint8_gpu(z).cpu().numpy()
        return [Image.fromarray(arr[i]) for i in range(arr.shape[0])]

    def _decode_video_core(
        self,
        z_5d: torch.Tensor,
        mem_states: list[torch.Tensor | None] | None,
        *,
        trim_warmup: bool,
        capture_states: bool,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        use_cl = self._uses_channels_last(z_5d if z_5d.ndim == 4 else None)
        if z_5d.ndim == 4:
            z_5d = z_5d.unsqueeze(2)
        b, c, t_lat, h, w = z_5d.shape

        if mem_states is not None:
            if len(mem_states) != 9:
                raise ValueError(f"Expected 9 MemBlock carry states, got {len(mem_states)}")
            in_states: list[torch.Tensor | None] = list(mem_states)
        else:
            in_states = [None] * 9

        # Reshape (B, C, T, H, W) -> (B*T, C, H, W) preserving channels_last when active
        if use_cl:
            x = z_5d.permute(0, 2, 3, 4, 1).contiguous().view(b * t_lat, h, w, c).permute(0, 3, 1, 2)
        else:
            x = z_5d.permute(0, 2, 1, 3, 4).reshape(b * t_lat, c, h, w).contiguous()

        d = self.decoder
        cur_t = t_lat
        mem_idx = 0
        out_states: list[torch.Tensor] = []

        # Stages 1..3: decoder[0..17] (contains all 9 MemBlocks)
        for idx in range(18):
            layer = d[idx]
            if isinstance(layer, MemBlock):
                x, new_state = self._apply_memblock_video(
                    layer, x, b, cur_t, in_states[mem_idx], use_cl, capture_states
                )
                if capture_states:
                    assert new_state is not None
                    out_states.append(new_state)
                mem_idx += 1
            elif isinstance(layer, TGrow):
                x, cur_t = self._apply_tgrow_video(layer, x, b, cur_t, use_cl)
            else:
                x = layer(x)

        # Stage 4: decoder[18..22] (full 8x resolution, no temporal MemBlock)
        if trim_warmup:
            # Drop Stage 3 frame 0 (produces discarded Stage 4 frames 0..1),
            # apply second half of TGrow19 to Stage 3 frame 1 (produces Stage 4 frame 3),
            # and run full TGrow19 on Stage 3 frames 2..end (produces Stage 4 frames 4..end).
            c4, h4, w4 = x.shape[1], x.shape[2], x.shape[3]
            if use_cl:
                x_bt_hwc = x.permute(0, 2, 3, 1).contiguous().view(b, cur_t, h4, w4, c4)
                f1 = x_bt_hwc[:, 1].contiguous().permute(0, 3, 1, 2)
            else:
                x_bt = x.view(b, cur_t, c4, h4, w4)
                f1 = x_bt[:, 1].contiguous()

            f1_up = d[18](f1)
            f3 = F.conv2d(f1_up, self._get_tgrow19_last_weight(f1_up))

            if cur_t == 2:
                out_t = 1
                x = f3
            else:
                rest_t = cur_t - 2
                if use_cl:
                    f_rest = x_bt_hwc[:, 2:].contiguous().view(b * rest_t, h4, w4, c4).permute(0, 3, 1, 2)
                else:
                    f_rest = x_bt[:, 2:].reshape(b * rest_t, c4, h4, w4).contiguous()
                f_rest_up = d[18](f_rest)
                f_rest_grown, grown_t = self._apply_tgrow_video(d[19], f_rest_up, b, rest_t, use_cl)
                out_t = 1 + grown_t
                h8, w8 = f3.shape[2], f3.shape[3]
                if use_cl:
                    f3_hwc = f3.permute(0, 2, 3, 1).contiguous().unsqueeze(1)
                    fr_hwc = f_rest_grown.permute(0, 2, 3, 1).contiguous().view(b, grown_t, h8, w8, c4)
                    x = torch.cat([f3_hwc, fr_hwc], dim=1).view(b * out_t, h8, w8, c4).permute(0, 3, 1, 2)
                else:
                    x = torch.cat([f3.unsqueeze(1), f_rest_grown.view(b, grown_t, c4, h8, w8)], dim=1).reshape(
                        b * out_t, c4, h8, w8
                    )
        else:
            x = d[18](x)
            x, out_t = self._apply_tgrow_video(d[19], x, b, cur_t, use_cl)

        x = d[22](d[21](d[20](x)))
        out_h, out_w = x.shape[-2], x.shape[-1]
        if use_cl:
            out = x.permute(0, 2, 3, 1).contiguous().view(b, out_t, out_h, out_w, 3).permute(0, 1, 4, 2, 3)
        else:
            out = x.view(b, out_t, 3, out_h, out_w)
        return out.clamp_(0.0, 1.0), out_states

    @torch.inference_mode()
    def decode_video_chunk(
        self,
        z_5d: torch.Tensor,
        mem_states: list[torch.Tensor | None] | None = None,
        *,
        trim_warmup: bool | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """
        Causal chunked multi-frame video decode with explicit 9-layer MemBlock carry states.
        Input:
            z_5d: (B, 16, T_chunk, H, W) in process_in space.
            mem_states: Optional list of 9 MemBlock carry tensors (3 Stage 1, 3 Stage 2, 3 Stage 3).
            trim_warmup: If True, prune the 3 causal warmup frames before Stage 4 (defaults to True
                         when mem_states is None or all entries are None, else False).
        Output:
            (frames, next_mem_states) where frames is (B, T_out, 3, 8*H, 8*W) RGB in [0, 1],
            with T_out = 4*T_chunk - 3 when trim_warmup=True else 4*T_chunk.
        """
        if trim_warmup is None:
            trim_warmup = mem_states is None or all(s is None for s in mem_states)
        return self._decode_video_core(
            z_5d,
            mem_states,
            trim_warmup=trim_warmup,
            capture_states=True,
        )

    @torch.inference_mode()
    def decode_video(self, z_5d: torch.Tensor) -> torch.Tensor:
        """
        Fast parallel multi-frame video decode for Wan2.1 latents.
        Input:  (B, 16, T_lat, H, W) in process_in space.
        Output: (B, 4*T_lat - 3, 3, 8*H, 8*W) RGB in [0, 1].
        """
        if z_5d.ndim == 4:
            z_5d = z_5d.unsqueeze(2)
        if z_5d.shape[2] == 1:
            return self.decode_2d(z_5d[:, :, 0]).unsqueeze(1)
        out, _ = self._decode_video_core(
            z_5d,
            mem_states=None,
            trim_warmup=True,
            capture_states=False,
        )
        return out

    @torch.inference_mode()
    def decode_video_to_uint8_gpu(self, z_5d: torch.Tensor) -> torch.Tensor:
        """Decode (B, 16, T_lat, H, W) -> contiguous (B, T_out, 8*H, 8*W, 3) uint8 tensor on device."""
        rgb = self.decode_video(z_5d)  # (B, T_out, 3, H, W)
        return rgb.mul_(255.0).to(torch.uint8).permute(0, 1, 3, 4, 2).contiguous()

    @torch.inference_mode()
    def decode_video_to_pils(self, z_5d: torch.Tensor) -> list[list[Image.Image]]:
        """Decode (B, 16, T_lat, H, W) -> list[batch][frame] of PIL RGB images."""
        arr = self.decode_video_to_uint8_gpu(z_5d).cpu().numpy()
        return [[Image.fromarray(arr[bi, fi]) for fi in range(arr.shape[1])] for bi in range(arr.shape[0])]


def find_taew21_path(vae_dirs: list[Path], scanned_files: list[Path] | None = None) -> str | None:
    """Auto-discover local taew2_1.safetensors / lighttaew2_1.safetensors in local VAE dirs."""
    return find_matching_asset(
        vae_dirs,
        preferred_substrings=("taew2_1", "taew21", "lighttaew2"),
        scanned_files=scanned_files,
        extensions=(".safetensors",),
        fallback_first=False,
    )


def load_taew21(path: str, dtype: torch.dtype = torch.bfloat16) -> TAEW21Decoder:
    """Load decoder weights from local taew2_1.safetensors directly with pure PyTorch."""
    sd = safetensors_load_file(path, device="cpu")
    dec_sd = {k: v for k, v in sd.items() if k.startswith("decoder.")}
    lat_ch = int(dec_sd["decoder.1.weight"].shape[1])
    model = TAEW21Decoder(latent_channels=lat_ch)
    model.load_state_dict(dec_sd, strict=True)
    model.to(dtype=dtype).eval()
    return model
