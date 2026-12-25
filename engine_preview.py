"""Preview decoding, latent unpacking, class-label resolution, and video frame conversion helpers."""
from __future__ import annotations

import math
import os
from typing import Any

import numpy as np
import torch
from PIL import Image

from engine_presets import (
    LATENT_RGB_FLUX,
    LATENT_RGB_SD15,
    LATENT_RGB_SD3,
    LATENT_RGB_SDXL,
)


def _tensor_to_pils(tensor: torch.Tensor) -> list[Image.Image]:
    arr = (
        tensor.detach()
        .float()
        .clamp(0.0, 1.0)
        .mul(255.0)
        .round()
        .to(torch.uint8)
        .permute(0, 2, 3, 1)
        .cpu()
        .numpy()
    )
    return [Image.fromarray(frame) for frame in arr]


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
        return Image.fromarray(arr, mode="L").convert("RGB")
    if arr.shape[-1] == 1:
        return Image.fromarray(arr[:, :, 0], mode="L").convert("RGB")
    return Image.fromarray(arr[:, :, :3], mode="RGB")


def _normalize_video_frames(frames: Any) -> list[list[Image.Image]]:
    if isinstance(frames, torch.Tensor):
        t = frames.detach().cpu()
        if t.ndim == 5:
            if t.shape[1] in (1, 3, 4) and t.shape[-1] not in (1, 3, 4):
                t = t.permute(0, 2, 3, 4, 1)
            return [[_frame_to_pil(f) for f in vid] for vid in t]
        if t.ndim == 4:
            return [[_frame_to_pil(f) for f in t]]
    if isinstance(frames, np.ndarray):
        if frames.ndim == 5:
            return [[_frame_to_pil(f) for f in vid] for vid in frames]
        if frames.ndim == 4:
            return [[_frame_to_pil(f) for f in frames]]
    if isinstance(frames, (list, tuple)):
        if not frames:
            return []
        first = frames[0]
        if isinstance(first, Image.Image):
            return [[_frame_to_pil(f) for f in frames]]
        if isinstance(first, np.ndarray) and first.ndim == 3:
            return [[_frame_to_pil(f) for f in frames]]
        videos: list[list[Image.Image]] = []
        for vid in frames:
            if isinstance(vid, (list, tuple)):
                videos.append([_frame_to_pil(f) for f in vid])
            elif isinstance(vid, np.ndarray):
                if vid.ndim == 4:
                    videos.append([_frame_to_pil(f) for f in vid])
                elif vid.ndim == 3:
                    videos.append([_frame_to_pil(vid)])
            elif isinstance(vid, torch.Tensor) and vid.ndim == 4:
                videos.append([_frame_to_pil(f) for f in vid])
        return videos
    return []


def export_video_frames(frames: list[Image.Image], out_path: str, fps: int = 16) -> str:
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


def search_class_labels(pipe: Any, query: str, limit: int = 24) -> list[dict[str, Any]]:
    labels_map = getattr(pipe, "labels", None)
    if not isinstance(labels_map, dict):
        return []
    q = query.strip().lower()
    results: list[tuple[int, str, int]] = []
    for name, idx in labels_map.items():
        nl = name.lower()
        if not q:
            results.append((0, name, int(idx)))
        elif nl == q or str(idx) == q:
            results.append((0, name, int(idx)))
        elif nl.startswith(q):
            results.append((1, name, int(idx)))
        elif q in nl:
            results.append((2, name, int(idx)))
    results.sort(key=lambda t: (t[0], len(t[1]), t[2]))
    return [{"name": n, "id": i} for _, n, i in results[:limit]]


def _resolve_class_labels(
    pipe: Any,
    raw_text: str,
    batch_size: int,
    variation_mode: str,
) -> tuple[list[int], list[str]]:
    labels_map = getattr(pipe, "labels", None)
    id_to_name: dict[int, str] = {}
    if isinstance(labels_map, dict):
        id_to_name = {int(v): k for k, v in labels_map.items()}

    def resolve_one(token: str) -> tuple[int, str]:
        t = token.strip()
        if not t:
            return 980, id_to_name.get(980, "Class 980")
        if t.isdigit():
            cid = int(t)
            return cid, id_to_name.get(cid, f"Class {cid}")
        if isinstance(labels_map, dict):
            tl = t.lower()
            # Exact match
            for name, idx in labels_map.items():
                if name.lower() == tl:
                    return int(idx), name
            # Prefix or substring match
            matches = [(len(name), int(idx), name) for name, idx in labels_map.items() if tl in name.lower()]
            if matches:
                matches.sort()
                _, idx, name = matches[0]
                return idx, name
            # Word overlap match
            words = [w for w in tl.split() if len(w) > 2]
            if words:
                scored = []
                for name, idx in labels_map.items():
                    nl = name.lower()
                    score = sum(1 for w in words if w in nl)
                    if score > 0:
                        scored.append((-score, len(name), int(idx), name))
                if scored:
                    scored.sort()
                    _, _, idx, name = scored[0]
                    return idx, name
        raise ValueError(
            f"Class label '{t}' not found in model labels. Try an integer ID (0–999) or an ImageNet class name "
            "like 'volcano', 'coral reef', or 'jellyfish'."
        )

    tokens = [p.strip() for p in raw_text.split(",") if p.strip()]
    if not tokens:
        tokens = ["volcano"]

    # Multiple comma-separated classes: map across grid tiles
    if len(tokens) > 1:
        resolved = [resolve_one(tok) for tok in tokens]
        cids = [resolved[i % len(resolved)][0] for i in range(batch_size)]
        names = [f"{resolved[i % len(resolved)][1]} (#{cids[i]})" for i in range(batch_size)]
        return cids, names

    # Single query + "lenses" mode in 2x2 / 3x3: find up to batch_size related classes!
    if batch_size > 1 and variation_mode == "lenses" and isinstance(labels_map, dict):
        q = tokens[0].lower()
        related = [(len(n), int(i), n) for n, i in labels_map.items() if q in n.lower()]
        related.sort()
        if len(related) >= 2:
            picked = related[:batch_size]
            cids = [picked[i % len(picked)][1] for i in range(batch_size)]
            names = [f"{picked[i % len(picked)][2]} (#{cids[i]})" for i in range(batch_size)]
            return cids, names

    cid, cname = resolve_one(tokens[0])
    return [cid] * batch_size, [f"{cname} (#{cid})" for _ in range(batch_size)]


def _unpack_latents_if_needed(
    pipe: Any,
    latents: torch.Tensor,
    width: int,
    height: int,
    *,
    latent_channels: int = 16,
) -> torch.Tensor:
    if latents.ndim == 4:
        return latents
    if latents.ndim == 3:
        # FLUX and similar packed-patch DiTs: [B, num_patches, C * p * p]
        if hasattr(pipe, "_unpack_latents"):
            try:
                vae_sf = getattr(pipe, "vae_scale_factor", 8)
                return pipe._unpack_latents(latents, height, width, vae_sf)
            except Exception:
                pass
        # Generic 3D DiT patch unpacker
        b, seq_len, dim = latents.shape
        p2 = max(1, dim // max(1, latent_channels))
        p = int(round(math.sqrt(p2)))
        if p * p * latent_channels == dim:
            aspect = width / max(1, height)
            w_p = max(1, int(round(math.sqrt(seq_len * aspect))))
            while w_p > 1 and seq_len % w_p != 0:
                w_p -= 1
            h_p = seq_len // w_p
            if h_p * w_p == seq_len:
                x = latents.view(b, h_p, w_p, latent_channels, p, p)
                x = x.permute(0, 3, 1, 4, 2, 5).reshape(b, latent_channels, h_p * p, w_p * p)
                return x
    return latents


def _get_latent_rgb_matrix(
    channels: int,
    device: torch.device,
    *,
    family: str,
    fallback_rgb_cache: dict[int, torch.Tensor],
) -> torch.Tensor:
    if channels == 4:
        vals = LATENT_RGB_SDXL if family in ("sdxl", "pixart", "auraflow", "hunyuan") else LATENT_RGB_SD15
        return torch.tensor(vals, device=device, dtype=torch.float32)
    if channels == 16:
        vals = LATENT_RGB_FLUX if family == "flux" else LATENT_RGB_SD3
        return torch.tensor(vals, device=device, dtype=torch.float32)
    # Deterministic orthogonal projection for arbitrary channel DiTs (e.g. 32-ch Sana DC-AE)
    cached = fallback_rgb_cache.get(channels)
    if cached is None or cached.device != device:
        gen = torch.Generator(device="cpu").manual_seed(1337 + channels)
        mat = torch.randn(channels, 3, generator=gen)
        mat = mat / (mat.norm(dim=0, keepdim=True) + 1e-6) * 0.45
        cached = mat.to(device=device, dtype=torch.float32)
        fallback_rgb_cache[channels] = cached
    return cached


@torch.inference_mode()
def _decode_video_preview(
    active_pipe: Any,
    latents: torch.Tensor,
    decoder_mode: str,
    width: int,
    height: int,
    *,
    device: str,
    dtype: torch.dtype,
    family: str,
    fallback_rgb_cache: dict[int, torch.Tensor],
) -> list[list[Image.Image]]:
    """Decode 5D video latents [B, C, T, H, W] into list[list[PIL.Image]] (batch x frames)."""
    b, c, t, h, w = latents.shape
    max_w, max_h = min(width, 384), min(height, 384)
    scale = min(max_w / max(1, width), max_h / max(1, height))
    prev_w = max(32, int(round(width * scale)))
    prev_h = max(32, int(round(height * scale)))

    mode = decoder_mode
    if mode == "taesd":
        mode = "latent_rgb"

    vae = getattr(active_pipe, "vae", None)
    if mode == "vae" and vae is not None:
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

    # Fast per-frame latent -> RGB projection for Wan 2.x temporal latents
    mat = _get_latent_rgb_matrix(c, latents.device, family=family, fallback_rgb_cache=fallback_rgb_cache)
    flat = latents.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w).float()
    rgb = torch.einsum("nchw,cd->ndhw", flat, mat)
    rgb = (rgb * 0.5 + 0.5).clamp(0.0, 1.0)
    rgb = torch.nn.functional.interpolate(
        rgb, size=(prev_h, prev_w), mode="bilinear", align_corners=False
    )
    pils = _tensor_to_pils(rgb)
    return [pils[i * t : (i + 1) * t] for i in range(b)]


@torch.inference_mode()
def _decode_preview(
    active_pipe: Any,
    latents: torch.Tensor,
    decoder_mode: str,
    width: int,
    height: int,
    *,
    taesd: Any,
    device: str,
    dtype: torch.dtype,
    family: str,
    capabilities: dict[str, Any],
    fallback_rgb_cache: dict[int, torch.Tensor],
) -> list[Image.Image]:
    if latents.ndim == 5:
        videos = _decode_video_preview(
            active_pipe,
            latents,
            decoder_mode,
            width,
            height,
            device=device,
            dtype=dtype,
            family=family,
            fallback_rgb_cache=fallback_rgb_cache,
        )
        return [v[len(v) // 2] for v in videos]

    latents = _unpack_latents_if_needed(
        active_pipe,
        latents,
        width,
        height,
        latent_channels=capabilities.get("latent_channels", 16),
    )

    if latents.ndim != 4:
        batch = latents.shape[0]
        return [Image.new("RGB", (width, height), (20, 20, 26)) for _ in range(batch)]

    # Pixel-space diffusion transformers (no VAE, 3-channel RGB latents directly)
    vae = getattr(active_pipe, "vae", None)
    if vae is None and latents.shape[1] == 3:
        rgb = (latents.float() / 2.0 + 0.5).clamp(0.0, 1.0)
        return _tensor_to_pils(rgb)

    mode = decoder_mode
    if mode == "taesd" and taesd is None:
        mode = "latent_rgb"

    if mode == "latent_rgb":
        mat = _get_latent_rgb_matrix(
            latents.shape[1], latents.device, family=family, fallback_rgb_cache=fallback_rgb_cache
        )
        rgb = torch.einsum("bchw,cd->bdhw", latents.float(), mat)
        rgb = (rgb * 0.5 + 0.5).clamp(0.0, 1.0)
        rgb = torch.nn.functional.interpolate(
            rgb, size=(height, width), mode="bilinear", align_corners=False
        )
        return _tensor_to_pils(rgb)

    if mode == "taesd" and taesd is not None:
        tae_ch = getattr(taesd.config, "latent_channels", latents.shape[1])
        if latents.shape[1] == tae_ch:
            sf = getattr(taesd.config, "scaling_factor", 1.0) or 1.0
            sh = getattr(taesd.config, "shift_factor", 0.0) or 0.0
            z = (latents.to(device=taesd.device, dtype=taesd.dtype) / sf) + sh
            decoded = taesd.decode(z, return_dict=False)[0]
            decoded = (decoded / 2.0 + 0.5).clamp(0.0, 1.0)
            return _tensor_to_pils(decoded)

    # Full VAE decode (handles scaling_factor, shift_factor, latents_mean/std)
    if vae is not None:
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

    # Last-resort projection
    mat = _get_latent_rgb_matrix(
        latents.shape[1], latents.device, family=family, fallback_rgb_cache=fallback_rgb_cache
    )
    rgb = torch.einsum("bchw,cd->bdhw", latents.float(), mat)
    rgb = (rgb * 0.5 + 0.5).clamp(0.0, 1.0)
    return _tensor_to_pils(rgb)


__all__ = [
    "_decode_preview",
    "_decode_video_preview",
    "_frame_to_pil",
    "_get_latent_rgb_matrix",
    "_normalize_video_frames",
    "_resolve_class_labels",
    "_tensor_to_pils",
    "_unpack_latents_if_needed",
    "export_video_frames",
    "search_class_labels",
]
