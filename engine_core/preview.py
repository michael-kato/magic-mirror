"""Frame normalization, video export, and latent preview decoding helpers."""

from __future__ import annotations

import math
import os
from typing import Any

import numpy as np
import torch
from PIL import Image

from domain_types import ModelFamily, PreviewDecoder
from engine_core.catalog import (
    LATENT_RGB_FLUX,
    LATENT_RGB_SD3,
    LATENT_RGB_SD15,
    LATENT_RGB_SDXL,
)
from native_runtime.torch_primitives import tensor_to_pils


def _tensor_to_pils(tensor: torch.Tensor) -> list[Image.Image]:
    return tensor_to_pils(tensor, layout="nchw", value_range="zero_one", round_values=True)  # type: ignore[return-value]


def _frame_to_pil(frame: Any) -> Image.Image:
    if isinstance(frame, Image.Image):
        return frame.convert("RGB")
    if isinstance(frame, torch.Tensor):
        arr = frame.detach().float().cpu().numpy()
    else:
        arr = np.asarray(frame)
    if arr.ndim == 3 and arr.shape[0] in (1, 3, 4) and arr.shape[-1] not in (1, 3, 4):
        arr = np.transpose(arr, (1, 2, 0))
    if arr.dtype != np.uint8:
        if arr.size > 0 and float(arr.min()) < 0.0:
            arr = arr * 0.5 + 0.5
        if arr.size > 0 and float(arr.max()) <= 1.0 + 1e-3:
            arr = arr * 255.0
        arr = np.clip(np.round(arr), 0, 255).astype(np.uint8)
    if arr.ndim == 2:
        return Image.fromarray(arr).convert("RGB")
    if arr.shape[-1] == 1:
        return Image.fromarray(arr[:, :, 0]).convert("RGB")
    return Image.fromarray(arr[:, :, :3])


def _normalize_tensor_video_frames(frames: torch.Tensor) -> list[list[Image.Image]]:
    t = frames.detach().cpu()
    if t.ndim == 5:
        if t.shape[1] in (1, 3, 4) and t.shape[-1] not in (1, 3, 4):
            t = t.permute(0, 2, 3, 4, 1)
        return [[_frame_to_pil(f) for f in vid] for vid in t]
    if t.ndim == 4:
        return [[_frame_to_pil(f) for f in t]]
    return []


def _normalize_ndarray_video_frames(frames: np.ndarray) -> list[list[Image.Image]]:
    if frames.ndim == 5:
        return [[_frame_to_pil(f) for f in vid] for vid in frames]
    if frames.ndim == 4:
        return [[_frame_to_pil(f) for f in frames]]
    return []


def _normalize_video_item(vid: Any) -> list[Image.Image] | None:
    if isinstance(vid, (list, tuple)):
        return [_frame_to_pil(f) for f in vid]
    if isinstance(vid, np.ndarray):
        if vid.ndim == 4:
            return [_frame_to_pil(f) for f in vid]
        if vid.ndim == 3:
            return [_frame_to_pil(vid)]
    if isinstance(vid, torch.Tensor) and vid.ndim == 4:
        return [_frame_to_pil(f) for f in vid]
    return None


def _normalize_sequence_video_frames(frames: list[Any] | tuple[Any, ...]) -> list[list[Image.Image]]:
    if not frames:
        return []
    first = frames[0]
    if isinstance(first, Image.Image) or (isinstance(first, np.ndarray) and first.ndim == 3):
        return [[_frame_to_pil(f) for f in frames]]
    videos: list[list[Image.Image]] = []
    for vid in frames:
        normalized = _normalize_video_item(vid)
        if normalized is not None:
            videos.append(normalized)
    return videos


def _normalize_video_frames(frames: Any) -> list[list[Image.Image]]:
    if isinstance(frames, torch.Tensor):
        return _normalize_tensor_video_frames(frames)
    if isinstance(frames, np.ndarray):
        return _normalize_ndarray_video_frames(frames)
    if isinstance(frames, (list, tuple)):
        return _normalize_sequence_video_frames(frames)
    return []


def export_video_frames(
    frames: list[Image.Image] | None,
    run_id: str,
    tile_index: int,
    out_path: str,
    fps: int = 16,
) -> str:
    if not frames:
        raise ValueError(f"Video not found in cache for run '{run_id}', tile {tile_index}")
    import imageio.v2 as imageio

    out_str = str(out_path)
    ext = os.path.splitext(out_str)[1].lower()
    fps_val = max(1, int(fps))
    arrs = [np.asarray(im.convert("RGB")) for im in frames]

    if ext == ".gif":
        imageio.mimsave(out_str, arrs, fps=fps_val, loop=0)
        return out_str

    last_exc: Exception | None = None
    for writer_kwargs in (
        {"fps": fps_val, "codec": "libx264", "pixelformat": "yuv420p", "macro_block_size": 1},
        {"fps": fps_val, "codec": "libx264"},
        {"fps": fps_val, "codec": "mpeg4"},
    ):
        try:
            with imageio.get_writer(out_str, **writer_kwargs) as writer:
                for frame in arrs:
                    writer.append_data(frame)
            return out_str
        except Exception as exc:
            last_exc = exc
    raise RuntimeError(f"Failed to export video to {out_str}: {last_exc}") from last_exc


def _unpack_dit_patches(
    latents: torch.Tensor,
    width: int,
    height: int,
    latent_ch: int,
) -> torch.Tensor:
    b, seq_len, dim = latents.shape
    p2 = max(1, dim // max(1, latent_ch))
    p = int(round(math.sqrt(p2)))
    if p * p * latent_ch != dim:
        return latents
    aspect = width / max(1, height)
    w_p = max(1, int(round(math.sqrt(seq_len * aspect))))
    while w_p > 1 and seq_len % w_p != 0:
        w_p -= 1
    h_p = seq_len // w_p
    if h_p * w_p != seq_len:
        return latents
    x = latents.view(b, h_p, w_p, latent_ch, p, p)
    return x.permute(0, 3, 1, 4, 2, 5).reshape(b, latent_ch, h_p * p, w_p * p)


def unpack_latents_if_needed(
    pipe: Any,
    latents: torch.Tensor,
    width: int,
    height: int,
    *,
    capabilities: dict[str, Any],
) -> torch.Tensor:
    if latents.ndim != 3:
        return latents
    # FLUX and similar packed-patch DiTs: [B, num_patches, C * p * p]
    if hasattr(pipe, "_unpack_latents"):
        try:
            vae_sf = getattr(pipe, "vae_scale_factor", 8)
            return pipe._unpack_latents(latents, height, width, vae_sf)
        except Exception:
            pass
    latent_ch = capabilities.get("latent_channels", 16)
    return _unpack_dit_patches(latents, width, height, latent_ch)


def get_latent_rgb_matrix(
    family: str | None,
    channels: int,
    device: torch.device,
    fallback_cache: dict[int, torch.Tensor],
) -> torch.Tensor:
    if channels == 4:
        vals = (
            LATENT_RGB_SDXL
            if family in (ModelFamily.SDXL, ModelFamily.PIXART, ModelFamily.AURAFLOW, ModelFamily.HUNYUAN)
            else LATENT_RGB_SD15
        )
        return torch.tensor(vals, device=device, dtype=torch.float32)
    if channels == 16:
        vals = LATENT_RGB_FLUX if family == ModelFamily.FLUX else LATENT_RGB_SD3
        return torch.tensor(vals, device=device, dtype=torch.float32)
    # Deterministic orthogonal projection for arbitrary channel DiTs (e.g. 32-ch Sana DC-AE)
    cached = fallback_cache.get(channels)
    if cached is None or cached.device != device:
        gen = torch.Generator(device="cpu").manual_seed(1337 + channels)
        mat = torch.randn(channels, 3, generator=gen)
        mat = mat / (mat.norm(dim=0, keepdim=True) + 1e-6) * 0.45
        cached = mat.to(device=device, dtype=torch.float32)
        fallback_cache[channels] = cached
    return cached


def _decode_video_with_vae(
    vae: Any,
    latents: torch.Tensor,
    *,
    device: str,
    dtype: torch.dtype,
) -> list[list[Image.Image]]:
    c = latents.shape[1]
    vae_cfg = getattr(vae, "config", None)
    vae_dev = getattr(vae, "device", torch.device(device))
    if getattr(vae_dev, "type", "") == "meta":
        vae_dev = torch.device(device)
    vae_dtype = getattr(vae, "dtype", dtype)
    z = latents.to(device=vae_dev, dtype=vae_dtype)
    latents_mean = getattr(vae_cfg, "latents_mean", None)
    latents_std = getattr(vae_cfg, "latents_std", None)
    if latents_mean is not None and latents_std is not None:
        mean = torch.tensor(latents_mean, device=z.device, dtype=z.dtype).view(1, c, 1, 1, 1)
        std = torch.tensor(latents_std, device=z.device, dtype=z.dtype).view(1, c, 1, 1, 1)
        z = z * std + mean
    else:
        sf = getattr(vae_cfg, "scaling_factor", 1.0) or 1.0
        sh = getattr(vae_cfg, "shift_factor", 0.0) or 0.0
        z = (z / sf) + sh
    vid = vae.decode(z, return_dict=False)[0]  # [B, 3, F, H, W] in [-1, 1]
    vid = (vid.float() / 2.0 + 0.5).clamp(0.0, 1.0)
    vb, _, vf, vh, vw = vid.shape
    flat = vid.permute(0, 2, 1, 3, 4).reshape(vb * vf, 3, vh, vw)
    pils = _tensor_to_pils(flat)
    return [pils[i * vf : (i + 1) * vf] for i in range(vb)]


@torch.inference_mode()
def decode_video_preview(
    active_pipe: Any,
    latents: torch.Tensor,
    decoder_mode: str,
    width: int,
    height: int,
    *,
    device: str,
    dtype: torch.dtype,
    family: str | None,
    fallback_cache: dict[int, torch.Tensor],
) -> list[list[Image.Image]]:
    """Decode 5D video latents [B, C, T, H, W] into list[list[PIL.Image]] (batch x frames)."""
    b, c, t, h, w = latents.shape
    max_w, max_h = min(width, 384), min(height, 384)
    scale = min(max_w / max(1, width), max_h / max(1, height))
    prev_w = max(32, int(round(width * scale)))
    prev_h = max(32, int(round(height * scale)))

    mode = PreviewDecoder.LATENT_RGB if decoder_mode in (PreviewDecoder.TAESD, PreviewDecoder.TINY_CPU) else decoder_mode
    vae = getattr(active_pipe, "vae", None)
    if mode == PreviewDecoder.VAE and vae is not None:
        return _decode_video_with_vae(vae, latents, device=device, dtype=dtype)

    # Fast per-frame latent -> RGB projection for Wan 2.x temporal latents
    mat = get_latent_rgb_matrix(family, c, latents.device, fallback_cache)
    flat = latents.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w).float()
    rgb = torch.einsum("nchw,cd->ndhw", flat, mat)
    rgb = (rgb * 0.5 + 0.5).clamp(0.0, 1.0)
    rgb = torch.nn.functional.interpolate(
        rgb, size=(prev_h, prev_w), mode="bilinear", align_corners=False
    )
    pils = _tensor_to_pils(rgb)
    return [pils[i * t : (i + 1) * t] for i in range(b)]


def _decode_latents_with_rgb(
    latents: torch.Tensor,
    *,
    family: str | None,
    fallback_cache: dict[int, torch.Tensor],
    size: tuple[int, int] | None = None,
) -> list[Image.Image]:
    mat = get_latent_rgb_matrix(family, latents.shape[1], latents.device, fallback_cache)
    rgb = torch.einsum("bchw,cd->bdhw", latents.float(), mat)
    rgb = (rgb * 0.5 + 0.5).clamp(0.0, 1.0)
    if size is not None:
        rgb = torch.nn.functional.interpolate(
            rgb, size=size, mode="bilinear", align_corners=False
        )
    return _tensor_to_pils(rgb)


def _decode_latents_with_taesd(taesd: Any, latents: torch.Tensor) -> list[Image.Image] | None:
    tae_ch = getattr(taesd.config, "latent_channels", latents.shape[1])
    if latents.shape[1] != tae_ch:
        return None
    sf = getattr(taesd.config, "scaling_factor", 1.0) or 1.0
    sh = getattr(taesd.config, "shift_factor", 0.0) or 0.0
    z = (latents.to(device=taesd.device, dtype=taesd.dtype) / sf) + sh
    decoded = taesd.decode(z, return_dict=False)[0]
    decoded = (decoded / 2.0 + 0.5).clamp(0.0, 1.0)
    return _tensor_to_pils(decoded)


def _decode_latents_with_vae(vae: Any, latents: torch.Tensor) -> list[Image.Image]:
    vae_cfg = getattr(vae, "config", None)
    scaling_factor = getattr(vae_cfg, "scaling_factor", 0.18215) or 1.0
    shift_factor = getattr(vae_cfg, "shift_factor", 0.0) or 0.0
    z = latents.to(device=vae.device, dtype=vae.dtype)
    latents_mean = getattr(vae_cfg, "latents_mean", None)
    latents_std = getattr(vae_cfg, "latents_std", None)
    if latents_mean is not None and latents_std is not None:
        mean = torch.tensor(latents_mean, device=z.device, dtype=z.dtype).view(1, -1, 1, 1)
        std = torch.tensor(latents_std, device=z.device, dtype=z.dtype).view(1, -1, 1, 1)
        z = z * std / scaling_factor + mean
    else:
        z = (z / scaling_factor) + shift_factor
    decoded = vae.decode(z, return_dict=False)[0]
    decoded = (decoded / 2.0 + 0.5).clamp(0.0, 1.0)
    return _tensor_to_pils(decoded)


@torch.inference_mode()
def decode_preview(
    active_pipe: Any,
    latents: torch.Tensor,
    decoder_mode: str,
    width: int,
    height: int,
    *,
    taesd: Any,
    device: str,
    dtype: torch.dtype,
    family: str | None,
    capabilities: dict[str, Any],
    fallback_cache: dict[int, torch.Tensor],
) -> list[Image.Image]:
    if latents.ndim == 5:
        videos = decode_video_preview(
            active_pipe,
            latents,
            decoder_mode,
            width,
            height,
            device=device,
            dtype=dtype,
            family=family,
            fallback_cache=fallback_cache,
        )
        return [v[len(v) // 2] for v in videos]

    latents = unpack_latents_if_needed(active_pipe, latents, width, height, capabilities=capabilities)
    if latents.ndim != 4:
        return [Image.new("RGB", (width, height), (20, 20, 26)) for _ in range(latents.shape[0])]

    vae = getattr(active_pipe, "vae", None)
    if vae is None and latents.shape[1] == 3:
        return _tensor_to_pils((latents.float() / 2.0 + 0.5).clamp(0.0, 1.0))

    mode = (
        PreviewDecoder.LATENT_RGB
        if decoder_mode == PreviewDecoder.TINY_CPU or (decoder_mode == PreviewDecoder.TAESD and taesd is None)
        else decoder_mode
    )
    if mode == PreviewDecoder.LATENT_RGB:
        return _decode_latents_with_rgb(latents, family=family, fallback_cache=fallback_cache, size=(height, width))
    if mode == PreviewDecoder.TAESD and taesd is not None:
        decoded = _decode_latents_with_taesd(taesd, latents)
        if decoded is not None:
            return decoded
    if vae is not None:
        return _decode_latents_with_vae(vae, latents)
    return _decode_latents_with_rgb(latents, family=family, fallback_cache=fallback_cache)
