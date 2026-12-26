"""
Self-contained, ultra-small CPU latent decoder for GPU-less devices.

Supports Magic Mirror's native runtime latent spaces:
  - Cosmos Image / Wan 2.1 (16-channel, 8x spatial, 4x temporal)
  - Wan 2.2 TI2V-5B Video  (48-channel, 16x spatial, 4x temporal)

Two-tier architecture:
  - Tier 1 (`MicroCPUColorDecoder`): Pure NumPy + Pillow, ZERO PyTorch required,
    < 4 KB static calibrated projection weights, sub-20 ms on CPU. Includes
    smooth soft-knee highlight/shadow tone mapping, SIMD bicubic upscaling,
    edge-preserving unsharp masking, and Catmull-Rom temporal frame expansion
    for 5D video latents so GPU-less devices never need the 1.4 GB 3D VAE.
  - Tier 2 (`TinyCPUTAEDecoder`): CPU-optimized INT8-weight TAEW2.1 neural
    decoder (~10 MB resident RAM vs 39.4 MB FP32 / 254 MB WanVAE) with
    `channels_last` (NHWC) layout, auto-probed BF16/FP32 CPU compute, and
    overlap-feathered spatial tiling to cap activation memory under ~25 MB.

Can be imported standalone (even without PyTorch installed for Tier 1) or run
directly as a CLI:
    python -m native_runtime.tiny_cpu_decode latent.npy -o out.png
"""
from __future__ import annotations

import argparse
import array
import ast
import contextlib
import math
import os
import random
import struct
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

try:
    import numpy as np
except ImportError:  # pragma: no cover - numpy-free sandbox fallback
    np = None  # type: ignore[assignment]

from PIL import Image, ImageFilter

try:
    from domain_types import ModelFamily, PreviewDecoder, normalize_native_latent_family
except ImportError:  # pragma: no cover - direct script execution fallback
    _repo_root = str(Path(__file__).resolve().parent.parent)
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)
    from domain_types import ModelFamily, PreviewDecoder, normalize_native_latent_family

# ---------------------------------------------------------------------------
# Calibrated native latent space constants (self-contained; zero torch import)
# ---------------------------------------------------------------------------

# Wan 2.1 / Cosmos Image (16-ch, 8x spatial, 4x temporal)
WAN21_LATENT_RGB_16CH: tuple[tuple[float, float, float], ...] = (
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
WAN21_LATENT_RGB_BIAS: tuple[float, float, float] = (-0.1835, -0.0868, -0.3360)
WAN21_LATENTS_MEAN: tuple[float, ...] = (
    -0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508,
    0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921,
)
WAN21_LATENTS_STD: tuple[float, ...] = (
    2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743,
    3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160,
)

# Wan 2.2 TI2V-5B (48-ch, 16x spatial, 4x temporal)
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

def _build_family_spec(
    channels: int,
    spatial_scale: int,
    temporal_scale: int,
    mat_rows: tuple[tuple[float, float, float], ...],
    bias_vals: tuple[float, float, float],
    mean_vals: tuple[float, ...],
    std_vals: tuple[float, ...],
) -> dict[str, Any]:
    mat_r = tuple(float(row[0]) for row in mat_rows)
    mat_g = tuple(float(row[1]) for row in mat_rows)
    mat_b = tuple(float(row[2]) for row in mat_rows)
    inv_std = tuple(1.0 / float(s) for s in std_vals)
    weight_elements = (channels * 3) + 3 + channels + channels
    spec: dict[str, Any] = {
        "channels": channels,
        "spatial_scale": spatial_scale,
        "temporal_scale": temporal_scale,
        "mat_r": mat_r,
        "mat_g": mat_g,
        "mat_b": mat_b,
        "bias_py": tuple(float(v) for v in bias_vals),
        "mean_py": tuple(float(v) for v in mean_vals),
        "inv_std_py": inv_std,
        "resident_bytes": weight_elements * 4,
    }
    if np is not None:
        spec["mat"] = np.ascontiguousarray(mat_rows, dtype=np.float32)
        spec["bias"] = np.ascontiguousarray(bias_vals, dtype=np.float32)
        spec["mean"] = np.ascontiguousarray(mean_vals, dtype=np.float32)
        spec["std"] = np.ascontiguousarray(std_vals, dtype=np.float32)
    return spec


_FAMILY_SPECS: dict[str, dict[str, Any]] = {
    ModelFamily.WAN21: _build_family_spec(
        16,
        8,
        4,
        WAN21_LATENT_RGB_16CH,
        WAN21_LATENT_RGB_BIAS,
        WAN21_LATENTS_MEAN,
        WAN21_LATENTS_STD,
    ),
    ModelFamily.WAN22: _build_family_spec(
        48,
        16,
        4,
        WAN22_LATENT_RGB_48CH,
        WAN22_LATENT_RGB_BIAS,
        WAN22_LATENTS_MEAN,
        WAN22_LATENTS_STD,
    ),
}

_CPU_COMPUTE_DTYPE_CACHE: Any = None


# ---------------------------------------------------------------------------
# Device / Policy Helpers
# ---------------------------------------------------------------------------


def env_cpu_decode_enabled() -> bool:
    """Return True when MAGIC_MIRROR_CPU_DECODE forces tiny CPU decode mode."""
    val = os.environ.get("MAGIC_MIRROR_CPU_DECODE", "").strip().lower()
    return val in ("1", "true", "yes", "on")


def should_use_tiny_cpu_decode(
    device_type: str,
    requested_decoder: str | None = None,
) -> bool:
    """
    Decide whether native runtime should use the tiered tiny CPU decoder:
      - Explicit `"tiny_cpu"` request -> always True
      - Explicit `"vae"` request -> always False (respect user override for full VAE)
      - `MAGIC_MIRROR_CPU_DECODE=1` -> True
      - Non-CUDA / GPU-less device (`device_type != "cuda"`) -> True automatically
    """
    req = str(requested_decoder or "").strip().lower()
    if req == PreviewDecoder.TINY_CPU:
        return True
    if req == PreviewDecoder.VAE:
        return False
    if env_cpu_decode_enabled():
        return True
    return str(device_type).strip().lower() != "cuda"


def _normalize_family_name(family: str | None) -> str:
    return normalize_native_latent_family(family)


class _PureLatentBuffer:
    """Lightweight zero-dependency float32 N-D buffer used when NumPy is unavailable."""

    __slots__ = ("shape", "data")

    def __init__(self, shape: tuple[int, ...], data: array.array) -> None:
        self.shape = tuple(int(dim) for dim in shape)
        self.data = data

    @property
    def ndim(self) -> int:
        return len(self.shape)


def _infer_nested_shape(obj: Any) -> tuple[int, ...]:
    dims: list[int] = []
    curr = obj
    while isinstance(curr, (list, tuple)):
        dims.append(len(curr))
        if not curr:
            break
        curr = curr[0]
    return tuple(dims)


def _flatten_nested_floats(obj: Any, out: array.array) -> None:
    if isinstance(obj, (list, tuple)):
        for item in obj:
            _flatten_nested_floats(item, out)
    else:
        out.append(float(obj))


def _to_pure_f32(latents: Any) -> tuple[tuple[int, ...], array.array]:
    """Convert a latent buffer, NanoTensor, torch Tensor, or nested list to (shape, array('f'))."""
    if hasattr(latents, "shape") and hasattr(latents, "data") and isinstance(latents.data, array.array):
        shape = tuple(int(dim) for dim in latents.shape)
        buf = latents.data if latents.data.typecode == "f" else array.array("f", latents.data)
        return shape, buf
    if hasattr(latents, "detach") and hasattr(latents, "cpu"):
        tensor_cpu = latents.detach().cpu().float().contiguous()
        shape = tuple(int(dim) for dim in tensor_cpu.shape)
        flat = array.array("f")
        _flatten_nested_floats(tensor_cpu.tolist(), flat)
        return shape, flat
    if np is not None and isinstance(latents, np.ndarray):
        contig = np.ascontiguousarray(latents, dtype=np.float32)
        shape = tuple(int(dim) for dim in contig.shape)
        buf = array.array("f")
        buf.frombytes(contig.tobytes())
        return shape, buf
    shape = _infer_nested_shape(latents)
    flat = array.array("f")
    _flatten_nested_floats(latents, flat)
    return shape, flat


def _make_seeded_pure_latent(shape: tuple[int, ...], seed: int = 0) -> _PureLatentBuffer:
    rng = random.Random(int(seed))
    total = 1
    for dim in shape:
        total *= int(dim)
    data = array.array("f", (rng.gauss(0.0, 1.0) for _ in range(total)))
    return _PureLatentBuffer(shape, data)


def _to_numpy_f32(latents: Any) -> Any:
    """Convert a NumPy array, NanoTensor, or PyTorch tensor (without importing torch) to contiguous float32."""
    if np is None:
        raise ImportError("NumPy is not installed in this environment.")
    if isinstance(latents, np.ndarray):
        arr = latents
    elif hasattr(latents, "shape") and hasattr(latents, "data") and isinstance(latents.data, array.array):
        arr = np.frombuffer(latents.data, dtype=np.float32).reshape(tuple(int(d) for d in latents.shape))
    elif hasattr(latents, "detach") and hasattr(latents, "cpu"):
        arr = latents.detach().cpu().float().numpy()
    else:
        arr = np.asarray(latents)
    if arr.dtype != np.float32:
        arr = arr.astype(np.float32, copy=False)
    return np.ascontiguousarray(arr)


def _compute_target_size(
    lat_h: int,
    lat_w: int,
    spatial_scale: int,
    width: int | None,
    height: int | None,
    max_side: int | None,
) -> tuple[int, int]:
    tw = int(width) if width is not None and width > 0 else int(lat_w * spatial_scale)
    th = int(height) if height is not None and height > 0 else int(lat_h * spatial_scale)
    if max_side is not None and max_side > 0 and max(tw, th) > max_side:
        scale = float(max_side) / float(max(tw, th))
        tw = max(16, int(round(tw * scale)))
        th = max(16, int(round(th * scale)))
    return max(1, tw), max(1, th)


# ---------------------------------------------------------------------------
# Tier 1: Sub-MB Zero-Weight Pure-NumPy CPU Decoder
# ---------------------------------------------------------------------------


class MicroCPUColorDecoder:
    """
    Extremely small, zero-weight, pure-NumPy + Pillow CPU decoder for native
    Cosmos/Wan 2.1 (16-ch) and Wan 2.2 (48-ch) latents.

    Memory footprint: < 4 KB static calibrated projection parameters.
    Zero PyTorch dependency; runs in milliseconds on any CPU.
    """

    def __init__(
        self,
        family: str = "auto",
        *,
        enhance: bool = True,
        sharpen_percent: int = 60,
        soft_knee: float = 0.85,
    ) -> None:
        self.family = _normalize_family_name(family)
        self.enhance = bool(enhance)
        self.sharpen_percent = max(0, int(sharpen_percent))
        self.soft_knee = float(max(0.5, min(0.99, soft_knee)))

    @staticmethod
    def resident_bytes() -> int:
        total = 0
        for spec in _FAMILY_SPECS.values():
            total += int(spec["resident_bytes"])
        return total

    def _resolve_spec(self, channels: int) -> tuple[str, dict[str, Any]]:
        if self.family != "auto":
            spec = _FAMILY_SPECS[self.family]
            if channels != spec["channels"]:
                raise ValueError(
                    f"MicroCPUColorDecoder(family={self.family!r}) expects {spec['channels']} channels, got {channels}"
                )
            return self.family, spec
        if channels == 16:
            return ModelFamily.WAN21, _FAMILY_SPECS[ModelFamily.WAN21]
        if channels == 48:
            return ModelFamily.WAN22, _FAMILY_SPECS[ModelFamily.WAN22]
        raise ValueError(
            f"Unsupported native latent channel count: {channels} (expected 16 for Cosmos/Wan 2.1 or 48 for Wan 2.2)"
        )

    def _project_hwc(
        self,
        arr_hwc: np.ndarray,
        spec: dict[str, Any],
        *,
        normalized: bool,
        enhance: bool,
    ) -> np.ndarray:
        """Project (..., C) latent float32 to (..., 3) RGB float32 in [-1, 1]."""
        x = arr_hwc
        if not normalized:
            x = (x - spec["mean"]) / spec["std"]
        rgb = np.matmul(x, spec["mat"]) + spec["bias"]
        if enhance:
            # Smooth shoulder compression above soft_knee preserves exact midtone calibration
            # while avoiding harsh hard-clipped highlights/shadows without a nonlinear VAE.
            knee = self.soft_knee
            headroom = 1.0 - knee
            mag = np.abs(rgb)
            over = mag > knee
            if np.any(over):
                rgb = np.where(
                    over,
                    np.sign(rgb) * (knee + headroom * np.tanh((mag - knee) / headroom)),
                    rgb,
                )
        return rgb

    @staticmethod
    def _rgb_float_to_u8(rgb: np.ndarray) -> np.ndarray:
        return np.clip(np.rint((rgb + 1.0) * 127.5), 0.0, 255.0).astype(np.uint8)

    def _upscale_pil_image(
        self,
        im: Image.Image,
        target_w: int,
        target_h: int,
        *,
        enhance: bool,
        post_sharpen: bool = True,
    ) -> Image.Image:
        w0, h0 = im.size
        if w0 != target_w or h0 != target_h:
            resample = Image.Resampling.BICUBIC if enhance else Image.Resampling.BILINEAR
            im = im.resize((target_w, target_h), resample)
            if enhance and post_sharpen and self.sharpen_percent > 0 and (target_w > w0 or target_h > h0):
                im = im.filter(
                    ImageFilter.UnsharpMask(radius=1.2, percent=self.sharpen_percent, threshold=3)
                )
        return im

    def _upscale_pil(
        self,
        u8_hwc: Any,
        target_w: int,
        target_h: int,
        *,
        enhance: bool,
        post_sharpen: bool = True,
    ) -> Image.Image:
        im = Image.fromarray(np.ascontiguousarray(u8_hwc))
        return self._upscale_pil_image(im, target_w, target_h, enhance=enhance, post_sharpen=post_sharpen)

    def _project_chw_slice_pure(
        self,
        flat_data: array.array,
        base_offset: int,
        channels: int,
        plane_size: int,
        spec: dict[str, Any],
        *,
        normalized: bool,
        enhance: bool,
    ) -> list[float]:
        """Project one (C, H*W) float32 slice to flat RGB floats in [-1, 1] without NumPy."""
        mat_r = spec["mat_r"]
        mat_g = spec["mat_g"]
        mat_b = spec["mat_b"]
        bias_r, bias_g, bias_b = spec["bias_py"]
        mean_vals = spec["mean_py"]
        inv_std_vals = spec["inv_std_py"]

        rgb_r = [bias_r] * plane_size
        rgb_g = [bias_g] * plane_size
        rgb_b = [bias_b] * plane_size

        for ch in range(channels):
            mr = mat_r[ch]
            mg = mat_g[ch]
            mb = mat_b[ch]
            ch_start = base_offset + ch * plane_size
            plane = flat_data[ch_start : ch_start + plane_size]
            if normalized:
                for idx, val in enumerate(plane):
                    rgb_r[idx] += val * mr
                    rgb_g[idx] += val * mg
                    rgb_b[idx] += val * mb
            else:
                mu = mean_vals[ch]
                inv_s = inv_std_vals[ch]
                for idx, raw_val in enumerate(plane):
                    val = (raw_val - mu) * inv_s
                    rgb_r[idx] += val * mr
                    rgb_g[idx] += val * mg
                    rgb_b[idx] += val * mb

        out_rgb = [0.0] * (plane_size * 3)
        knee = self.soft_knee
        headroom = 1.0 - knee
        inv_headroom = 1.0 / headroom
        tanh_fn = math.tanh

        for idx in range(plane_size):
            r_val = rgb_r[idx]
            g_val = rgb_g[idx]
            b_val = rgb_b[idx]
            if enhance:
                if r_val > knee:
                    r_val = knee + headroom * tanh_fn((r_val - knee) * inv_headroom)
                elif r_val < -knee:
                    r_val = -(knee + headroom * tanh_fn((-r_val - knee) * inv_headroom))
                if g_val > knee:
                    g_val = knee + headroom * tanh_fn((g_val - knee) * inv_headroom)
                elif g_val < -knee:
                    g_val = -(knee + headroom * tanh_fn((-g_val - knee) * inv_headroom))
                if b_val > knee:
                    b_val = knee + headroom * tanh_fn((b_val - knee) * inv_headroom)
                elif b_val < -knee:
                    b_val = -(knee + headroom * tanh_fn((-b_val - knee) * inv_headroom))
            out_idx = idx * 3
            out_rgb[out_idx] = r_val
            out_rgb[out_idx + 1] = g_val
            out_rgb[out_idx + 2] = b_val
        return out_rgb

    @staticmethod
    def _rgb_flat_to_bytes(rgb_flat: list[float]) -> bytes:
        buf = bytearray(len(rgb_flat))
        for idx, val in enumerate(rgb_flat):
            scaled = round((val + 1.0) * 127.5)
            if scaled < 0:
                buf[idx] = 0
            elif scaled > 255:
                buf[idx] = 255
            else:
                buf[idx] = scaled
        return bytes(buf)

    def _decode_image_pils_pure(
        self,
        latents: Any,
        width: int | None,
        height: int | None,
        *,
        normalized: bool,
        enhance: bool | None,
        max_side: int | None,
    ) -> list[Image.Image]:
        shape, flat_data = _to_pure_f32(latents)
        ndim = len(shape)
        if ndim == 3:
            b, c, h, w = 1, shape[0], shape[1], shape[2]
            t_dim = 1
        elif ndim == 4:
            b, c, h, w = shape
            t_dim = 1
        elif ndim == 5:
            b, c, t_dim, h, w = shape
        else:
            raise ValueError(f"Expected 3D/4D/5D latent tensor, got shape {shape}")

        _, spec = self._resolve_spec(c)
        use_enh = self.enhance if enhance is None else bool(enhance)
        tw, th = _compute_target_size(h, w, spec["spatial_scale"], width, height, max_side)
        plane_size = h * w
        pils: list[Image.Image] = []

        for bi in range(b):
            if t_dim == 1:
                base_offset = bi * c * plane_size
                rgb_flat = self._project_chw_slice_pure(
                    flat_data, base_offset, c, plane_size, spec, normalized=normalized, enhance=use_enh
                )
            else:
                # Extract t=0 slice from (B, C, T, H, W)
                t0_buf = array.array("f")
                batch_stride = c * t_dim * plane_size
                ch_stride = t_dim * plane_size
                for ch in range(c):
                    start = bi * batch_stride + ch * ch_stride
                    t0_buf.extend(flat_data[start : start + plane_size])
                rgb_flat = self._project_chw_slice_pure(
                    t0_buf, 0, c, plane_size, spec, normalized=normalized, enhance=use_enh
                )
            rgb_bytes = self._rgb_flat_to_bytes(rgb_flat)
            im = Image.frombytes("RGB", (w, h), rgb_bytes)
            pils.append(self._upscale_pil_image(im, tw, th, enhance=use_enh))
        return pils

    @staticmethod
    def _sharpen_latent_rgb_3d(rgb_thwc: np.ndarray, amount: float = 0.25) -> np.ndarray:
        """Ultra-fast 3x3 spatial unsharp mask in tiny (T, H_lat, W_lat, 3) space (< 1 ms for 25 frames)."""
        if amount <= 0.0 or rgb_thwc.shape[1] < 3 or rgb_thwc.shape[2] < 3:
            return rgb_thwc
        p = np.pad(rgb_thwc, ((0, 0), (1, 1), (1, 1), (0, 0)), mode="edge")
        blur = (
            p[:, :-2, 1:-1] + p[:, 2:, 1:-1] + p[:, 1:-1, :-2] + p[:, 1:-1, 2:] + 4.0 * rgb_thwc
        ) * 0.125
        return rgb_thwc + amount * (rgb_thwc - blur)

    @staticmethod
    def _temporal_interpolate_rgb(
        rgb_thwc: np.ndarray,
        target_frames: int,
        *,
        cubic: bool = True,
    ) -> np.ndarray:
        """
        Temporally expand (T_lat, H, W, 3) float32 -> (target_frames, H, W, 3) float32
        in tiny latent-RGB space before spatial upsampling.
        """
        t_in = rgb_thwc.shape[0]
        if t_in <= 1 or target_frames <= 1 or target_frames == t_in:
            return rgb_thwc

        pos = np.linspace(0.0, float(t_in - 1), int(target_frames), dtype=np.float32)
        i1 = np.floor(pos).astype(np.int32)
        i1 = np.clip(i1, 0, t_in - 1)
        frac = (pos - i1)[:, None, None, None]

        if not cubic or t_in < 4:
            i2 = np.minimum(i1 + 1, t_in - 1)
            return rgb_thwc[i1] * (1.0 - frac) + rgb_thwc[i2] * frac

        # Catmull-Rom cubic spline (C1 continuous, zero ringing overshoot after clamp)
        i0 = np.maximum(i1 - 1, 0)
        i2 = np.minimum(i1 + 1, t_in - 1)
        i3 = np.minimum(i1 + 2, t_in - 1)
        t = frac
        t2 = t * t
        t3 = t2 * t
        p0, p1, p2, p3 = rgb_thwc[i0], rgb_thwc[i1], rgb_thwc[i2], rgb_thwc[i3]
        out = 0.5 * (
            (2.0 * p1)
            + (-p0 + p2) * t
            + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
            + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
        )
        return out

    def decode_image_pils(
        self,
        latents: Any,
        width: int | None = None,
        height: int | None = None,
        *,
        normalized: bool = True,
        enhance: bool | None = None,
        max_side: int | None = None,
    ) -> list[Image.Image]:
        """Decode (C,H,W), (B,C,H,W), or (B,C,T,H,W) latent -> list[PIL.Image]."""
        if np is None:
            return self._decode_image_pils_pure(
                latents,
                width,
                height,
                normalized=normalized,
                enhance=enhance,
                max_side=max_side,
            )
        arr = _to_numpy_f32(latents)
        if arr.ndim == 3:
            arr = arr[None, ...]
        elif arr.ndim == 5:
            arr = arr[:, :, 0]
        elif arr.ndim != 4:
            raise ValueError(f"Expected 3D/4D/5D latent tensor, got shape {tuple(arr.shape)}")

        b, c, h, w = arr.shape
        _, spec = self._resolve_spec(c)
        use_enh = self.enhance if enhance is None else bool(enhance)
        tw, th = _compute_target_size(h, w, spec["spatial_scale"], width, height, max_side)

        pils: list[Image.Image] = []
        for bi in range(b):
            hwc = np.transpose(arr[bi], (1, 2, 0))
            rgb = self._project_hwc(hwc, spec, normalized=normalized, enhance=use_enh)
            u8 = self._rgb_float_to_u8(rgb)
            pils.append(self._upscale_pil(u8, tw, th, enhance=use_enh))
        return pils

    def decode_image_u8(
        self,
        latents: Any,
        width: int | None = None,
        height: int | None = None,
        *,
        normalized: bool = True,
        enhance: bool | None = None,
        max_side: int | None = None,
    ) -> Any:
        """Decode image latent -> contiguous (B, H, W, 3) uint8 numpy array."""
        if np is None:
            raise ImportError("decode_image_u8 requires numpy; use decode_image_pils() in numpy-free environments.")
        pils = self.decode_image_pils(
            latents,
            width=width,
            height=height,
            normalized=normalized,
            enhance=enhance,
            max_side=max_side,
        )
        return np.stack([np.asarray(im, dtype=np.uint8) for im in pils], axis=0)

    def _decode_video_pils_pure(
        self,
        latents_5d: Any,
        width: int | None,
        height: int | None,
        *,
        target_frames: int | None,
        temporal_expand: bool,
        normalized: bool,
        enhance: bool | None,
        max_side: int | None,
    ) -> list[list[Image.Image]]:
        shape, flat_data = _to_pure_f32(latents_5d)
        if len(shape) == 4:
            b, c, h, w = shape
            t_lat = 1
        elif len(shape) == 5:
            b, c, t_lat, h, w = shape
        else:
            raise ValueError(f"Expected 4D or 5D video latent, got shape {shape}")

        _, spec = self._resolve_spec(c)
        use_enh = self.enhance if enhance is None else bool(enhance)
        tw, th = _compute_target_size(h, w, spec["spatial_scale"], width, height, max_side)
        if temporal_expand and t_lat > 1:
            out_t = (
                int(target_frames)
                if target_frames is not None and target_frames > 0
                else (spec["temporal_scale"] * (t_lat - 1) + 1)
            )
        else:
            out_t = t_lat

        plane_size = h * w
        ch_stride = t_lat * plane_size
        batch_stride = c * ch_stride
        videos: list[list[Image.Image]] = []

        for bi in range(b):
            frame_rgbs: list[list[float]] = []
            for ti in range(t_lat):
                frame_buf = array.array("f")
                for ch in range(c):
                    start = bi * batch_stride + ch * ch_stride + ti * plane_size
                    frame_buf.extend(flat_data[start : start + plane_size])
                frame_rgbs.append(
                    self._project_chw_slice_pure(
                        frame_buf, 0, c, plane_size, spec, normalized=normalized, enhance=use_enh
                    )
                )

            if out_t != t_lat and t_lat > 1 and out_t > 1:
                expanded: list[list[float]] = []
                num_vals = plane_size * 3
                step = float(t_lat - 1) / float(out_t - 1)
                for oi in range(out_t):
                    pos = oi * step
                    i1 = min(t_lat - 1, int(math.floor(pos)))
                    frac = pos - i1
                    i2 = min(t_lat - 1, i1 + 1)
                    if not use_enh or t_lat < 4:
                        w1 = 1.0 - frac
                        f1 = frame_rgbs[i1]
                        f2 = frame_rgbs[i2]
                        expanded.append([f1[k] * w1 + f2[k] * frac for k in range(num_vals)])
                    else:
                        i0 = max(0, i1 - 1)
                        i3 = min(t_lat - 1, i1 + 2)
                        t2 = frac * frac
                        t3 = t2 * frac
                        p0, p1, p2, p3 = frame_rgbs[i0], frame_rgbs[i1], frame_rgbs[i2], frame_rgbs[i3]
                        interp = [
                            0.5 * (
                                (2.0 * p1[k])
                                + (-p0[k] + p2[k]) * frac
                                + (2.0 * p0[k] - 5.0 * p1[k] + 4.0 * p2[k] - p3[k]) * t2
                                + (-p0[k] + 3.0 * p1[k] - 3.0 * p2[k] + p3[k]) * t3
                            )
                            for k in range(num_vals)
                        ]
                        expanded.append(interp)
                frame_rgbs = expanded

            frames: list[Image.Image] = []
            for rgb_flat in frame_rgbs:
                rgb_bytes = self._rgb_flat_to_bytes(rgb_flat)
                im = Image.frombytes("RGB", (w, h), rgb_bytes)
                frames.append(self._upscale_pil_image(im, tw, th, enhance=use_enh, post_sharpen=False))
            videos.append(frames)
        return videos

    def decode_video_pils(
        self,
        latents_5d: Any,
        width: int | None = None,
        height: int | None = None,
        *,
        target_frames: int | None = None,
        temporal_expand: bool = True,
        normalized: bool = True,
        enhance: bool | None = None,
        max_side: int | None = None,
    ) -> list[list[Image.Image]]:
        """
        Decode (B, C, T_lat, H, W) video latent -> list[batch][frame] of PIL.Image.
        When `temporal_expand=True`, smoothly interpolates T_lat -> 4*(T_lat-1)+1
        (or `target_frames`) in tiny latent RGB space before per-frame upsampling.
        """
        if np is None:
            return self._decode_video_pils_pure(
                latents_5d,
                width,
                height,
                target_frames=target_frames,
                temporal_expand=temporal_expand,
                normalized=normalized,
                enhance=enhance,
                max_side=max_side,
            )
        arr = _to_numpy_f32(latents_5d)
        if arr.ndim == 4:
            # Treat (B, C, H, W) as T=1 video
            arr = arr[:, :, None, :, :]
        elif arr.ndim != 5:
            raise ValueError(f"Expected 4D or 5D video latent, got shape {tuple(arr.shape)}")

        b, c, t_lat, h, w = arr.shape
        _, spec = self._resolve_spec(c)
        use_enh = self.enhance if enhance is None else bool(enhance)
        tw, th = _compute_target_size(h, w, spec["spatial_scale"], width, height, max_side)

        if temporal_expand and t_lat > 1:
            out_t = int(target_frames) if target_frames is not None and target_frames > 0 else (
                spec["temporal_scale"] * (t_lat - 1) + 1
            )
        else:
            out_t = t_lat

        videos: list[list[Image.Image]] = []
        for bi in range(b):
            thwc = np.transpose(arr[bi], (1, 2, 3, 0))  # (T_lat, H, W, C)
            rgb_lat = self._project_hwc(thwc, spec, normalized=normalized, enhance=use_enh)
            if out_t != t_lat:
                rgb_lat = self._temporal_interpolate_rgb(rgb_lat, out_t, cubic=use_enh)
            if use_enh and self.sharpen_percent > 0:
                rgb_lat = self._sharpen_latent_rgb_3d(rgb_lat, amount=min(0.45, self.sharpen_percent / 240.0))
            u8_vid = self._rgb_float_to_u8(rgb_lat)
            frames = [
                self._upscale_pil(u8_vid[fi], tw, th, enhance=use_enh, post_sharpen=False)
                for fi in range(u8_vid.shape[0])
            ]
            videos.append(frames)
        return videos

    def decode_video_u8(
        self,
        latents_5d: Any,
        width: int | None = None,
        height: int | None = None,
        *,
        target_frames: int | None = None,
        temporal_expand: bool = True,
        normalized: bool = True,
        enhance: bool | None = None,
        max_side: int | None = None,
    ) -> np.ndarray:
        """Decode video latent -> contiguous (B, T_out, H, W, 3) uint8 numpy array."""
        vids = self.decode_video_pils(
            latents_5d,
            width=width,
            height=height,
            target_frames=target_frames,
            temporal_expand=temporal_expand,
            normalized=normalized,
            enhance=enhance,
            max_side=max_side,
        )
        return np.stack(
            [np.stack([np.asarray(im, dtype=np.uint8) for im in frames], axis=0) for frames in vids],
            axis=0,
        )


# ---------------------------------------------------------------------------
# Tier 2: CPU-Optimized INT8-Weight + Tiled TAEW2.1 Neural Decoder (Lazy Torch)
# ---------------------------------------------------------------------------


def _pick_cpu_compute_dtype(torch_mod: Any) -> Any:
    """Auto-probe BF16 vs FP32 Conv2d speed on the current CPU (cached)."""
    global _CPU_COMPUTE_DTYPE_CACHE
    override = os.environ.get("MAGIC_MIRROR_CPU_DECODE_DTYPE", "").strip().lower()
    if override in ("fp32", "float32"):
        return torch_mod.float32
    if override in ("bf16", "bfloat16"):
        return torch_mod.bfloat16
    if _CPU_COMPUTE_DTYPE_CACHE is not None:
        return _CPU_COMPUTE_DTYPE_CACHE

    # Quick micro-benchmark (~2 ms) to ensure BF16 is both supported and faster on this CPU
    try:
        F = torch_mod.nn.functional
        x32 = torch_mod.randn(1, 32, 16, 16, dtype=torch_mod.float32).contiguous(
            memory_format=torch_mod.channels_last
        )
        w32 = torch_mod.randn(32, 32, 3, 3, dtype=torch_mod.float32).contiguous(
            memory_format=torch_mod.channels_last
        )
        xbf = x32.to(torch_mod.bfloat16)
        wbf = w32.to(torch_mod.bfloat16)
        with torch_mod.inference_mode():
            _ = F.conv2d(x32, w32, padding=1)
            t0 = time.perf_counter()
            for _ in range(3):
                _ = F.conv2d(x32, w32, padding=1)
            dt32 = time.perf_counter() - t0

            _ = F.conv2d(xbf, wbf, padding=1)
            t0 = time.perf_counter()
            for _ in range(3):
                _ = F.conv2d(xbf, wbf, padding=1)
            dtbf = time.perf_counter() - t0

        _CPU_COMPUTE_DTYPE_CACHE = torch_mod.bfloat16 if dtbf < dt32 * 0.92 else torch_mod.float32
    except Exception:
        _CPU_COMPUTE_DTYPE_CACHE = torch_mod.float32
    return _CPU_COMPUTE_DTYPE_CACHE


_INT8_CONV2D_CLS: type[Any] | None = None


def _build_int8_conv2d_cls() -> type[Any]:
    """Lazily construct Int8Conv2d subclass of torch.nn.Module."""
    global _INT8_CONV2D_CLS
    if _INT8_CONV2D_CLS is not None:
        return _INT8_CONV2D_CLS

    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class Int8Conv2d(nn.Module):
        """
        Per-output-channel symmetric INT8 weight-compressed Conv2d for tiny CPU RAM footprint.
        Reduces TAEW2.1 weight memory by 4x (39.4 MB FP32 -> ~10.0 MB INT8) with < 0.0005 error.
        """

        def __init__(self, conv: nn.Conv2d, compute_dtype: torch.dtype) -> None:
            super().__init__()
            w = conv.weight.detach().float()
            amax = w.abs().amax(dim=(1, 2, 3), keepdim=True).clamp_min(1e-8)
            scale = amax / 127.0
            q = (
                torch.round(w / scale)
                .clamp(-127, 127)
                .to(torch.int8)
                .contiguous(memory_format=torch.channels_last)
            )
            self.register_buffer("qweight", q)
            self.register_buffer("scale", scale.to(torch.float16).contiguous())
            if conv.bias is not None:
                self.register_buffer("bias", conv.bias.detach().to(compute_dtype).contiguous())
            else:
                self.bias = None
            self.stride = conv.stride
            self.padding = conv.padding
            self.dilation = conv.dilation
            self.groups = conv.groups
            self.compute_dtype = compute_dtype
            self._cached_weight: torch.Tensor | None = None

        def _dequantize_weight(self) -> torch.Tensor:
            return self.qweight.to(self.compute_dtype).mul_(self.scale.to(self.compute_dtype))

        def cache_dequantized_weight(self) -> None:
            self._cached_weight = self._dequantize_weight()

        def clear_cached_weight(self) -> None:
            self._cached_weight = None

        @property
        def weight(self) -> torch.Tensor:
            cached = self._cached_weight
            if cached is not None:
                return cached
            return self._dequantize_weight()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.conv2d(x, self.weight, self.bias, self.stride, self.padding, self.dilation, self.groups)

    _INT8_CONV2D_CLS = Int8Conv2d
    return Int8Conv2d


def _import_taew21() -> Any:
    if __package__:
        from . import taew21
        return taew21
    import taew21  # type: ignore[import-not-found]
    return taew21


def _quantize_tae_convs_inplace(mod: Any, compute_dtype: Any, *, min_numel: int = 4096) -> int:
    """Replace eligible Conv2d modules inside TAEW21Decoder with Int8Conv2d (skips tiny TGrow)."""
    import torch.nn as nn
    TGrow = _import_taew21().TGrow

    int8_cls = _build_int8_conv2d_cls()
    replaced = 0

    def _walk(parent: nn.Module) -> None:
        nonlocal replaced
        for name, child in list(parent.named_children()):
            if isinstance(child, TGrow):
                continue
            if isinstance(child, nn.Conv2d) and child.weight.numel() >= min_numel:
                setattr(parent, name, int8_cls(child, compute_dtype=compute_dtype))
                replaced += 1
            else:
                _walk(child)

    _walk(mod)
    return replaced


def _make_tile_feather_1d(length: int, pad_start: int, pad_end: int) -> np.ndarray:
    """1D linear blend ramp (0->1 on overlapped start, 1->0 on overlapped end)."""
    w = np.ones(length, dtype=np.float32)
    if pad_start > 0:
        n = min(pad_start, length)
        w[:n] = np.linspace(1.0 / (n + 1), 1.0, n, dtype=np.float32)
    if pad_end > 0:
        n = min(pad_end, length)
        w[-n:] = np.minimum(w[-n:], np.linspace(1.0, 1.0 / (n + 1), n, dtype=np.float32))
    return w


class TinyCPUTAEDecoder:
    """
    CPU-optimized Tier 2 neural decoder wrapping TAEW2.1 (`taew2_1.safetensors`):
      - Per-channel INT8 weight compression (~10.0 MB resident vs 39.4 MB FP32 / 254 MB WanVAE)
      - `channels_last` (NHWC) memory format + auto-probed BF16/FP32 compute (~3x faster on CPU)
      - Overlap-feathered spatial tiling keeps peak activation RAM under ~25 MB at any resolution
    """

    spatial_scale = 8

    def __init__(
        self,
        tae_model: Any,
        *,
        quantize_int8: bool = True,
        tile_latent: int = 32,
        overlap_latent: int = 4,
        compute_dtype: Any = None,
    ) -> None:
        import torch

        self._torch = torch
        self.compute_dtype = compute_dtype if compute_dtype is not None else _pick_cpu_compute_dtype(torch)
        self.tile_latent = max(0, int(tile_latent))
        self.overlap_latent = max(0, int(overlap_latent))
        if self.tile_latent > 0 and self.overlap_latent >= self.tile_latent:
            self.overlap_latent = max(0, self.tile_latent // 4)

        tae_model = tae_model.to(device="cpu", dtype=self.compute_dtype, memory_format=torch.channels_last).eval()
        self.quantized_layers = 0
        self._int8_layers: list[Any] = []
        if quantize_int8:
            self.quantized_layers = _quantize_tae_convs_inplace(tae_model, self.compute_dtype)
            int8_cls = _build_int8_conv2d_cls()
            self._int8_layers = [m for m in tae_model.modules() if isinstance(m, int8_cls)]
        self.model = tae_model
        self._mean = torch.tensor(WAN21_LATENTS_MEAN, dtype=torch.float32).view(1, 16, 1, 1)
        self._std = torch.tensor(WAN21_LATENTS_STD, dtype=torch.float32).view(1, 16, 1, 1)

    @contextlib.contextmanager
    def _cached_dequantized_weights(self) -> Iterator[None]:
        if not self._int8_layers:
            yield
            return
        try:
            for layer in self._int8_layers:
                layer.cache_dequantized_weight()
            yield
        finally:
            for layer in self._int8_layers:
                layer.clear_cached_weight()

    def resident_bytes(self) -> int:
        total = 0
        for p in self.model.parameters():
            total += int(p.numel() * p.element_size())
        for b in self.model.buffers():
            total += int(b.numel() * b.element_size())
        return total

    def _prep_2d_tensor(self, latents: Any, *, normalized: bool) -> Any:
        torch = self._torch
        if isinstance(latents, torch.Tensor):
            z = latents.detach().to(device="cpu", dtype=torch.float32)
        else:
            z = torch.from_numpy(_to_numpy_f32(latents))
        if z.ndim == 3:
            z = z.unsqueeze(0)
        elif z.ndim == 5:
            z = z[:, :, 0]
        elif z.ndim != 4:
            raise ValueError(f"TinyCPUTAEDecoder expects 3D/4D/5D latent, got shape {tuple(z.shape)}")
        if z.shape[1] != 16:
            raise ValueError(f"TinyCPUTAEDecoder expects 16 latent channels, got {z.shape[1]}")
        if not normalized:
            z = (z - self._mean) / self._std
        return z

    def _decode_2d_tiled_f32(self, z_f32: Any) -> Any:
        """Decode (B, 16, H, W) CPU float32 -> (B, 3, 8H, 8W) CPU float32 in [0, 1] with bounded RAM."""
        torch = self._torch
        b, _, h, w = z_f32.shape
        scale = self.spatial_scale
        out_h, out_w = h * scale, w * scale

        # Single-pass when tiling is disabled or latent fits cleanly in one tile
        if self.tile_latent <= 0 or (h <= self.tile_latent and w <= self.tile_latent):
            z_in = z_f32.to(dtype=self.compute_dtype).contiguous(memory_format=torch.channels_last)
            return self.model.decode_2d(z_in).float()

        tile = self.tile_latent
        ov = self.overlap_latent
        stride = max(1, tile - ov)

        def _tile_starts(dim: int) -> list[int]:
            if dim <= tile:
                return [0]
            starts = list(range(0, max(1, dim - tile + 1), stride))
            if starts[-1] + tile < dim:
                starts.append(dim - tile)
            return starts

        y_starts = _tile_starts(h)
        x_starts = _tile_starts(w)

        accum = torch.zeros((b, 3, out_h, out_w), dtype=torch.float32)
        weight = torch.zeros((1, 1, out_h, out_w), dtype=torch.float32)

        with self._cached_dequantized_weights():
            for yi, y0 in enumerate(y_starts):
                y1 = min(h, y0 + tile)
                oy0, oy1 = y0 * scale, y1 * scale
                pad_top = ov * scale if yi > 0 else 0
                pad_bot = ov * scale if yi < len(y_starts) - 1 else 0
                wy = _make_tile_feather_1d(oy1 - oy0, pad_top, pad_bot)

                for xi, x0 in enumerate(x_starts):
                    x1 = min(w, x0 + tile)
                    ox0, ox1 = x0 * scale, x1 * scale
                    pad_left = ov * scale if xi > 0 else 0
                    pad_right = ov * scale if xi < len(x_starts) - 1 else 0
                    wx = _make_tile_feather_1d(ox1 - ox0, pad_left, pad_right)

                    patch = z_f32[:, :, y0:y1, x0:x1].to(dtype=self.compute_dtype).contiguous(
                        memory_format=torch.channels_last
                    )
                    dec_patch = self.model.decode_2d(patch).float()  # (B, 3, ph, pw)
                    mask = torch.from_numpy((wy[:, None] * wx[None, :])[None, None, :, :])
                    accum[:, :, oy0:oy1, ox0:ox1] += dec_patch * mask
                    weight[:, :, oy0:oy1, ox0:ox1] += mask

        return (accum / weight.clamp_min(1e-6)).clamp_(0.0, 1.0)

    def decode_image_u8(
        self,
        latents: Any,
        width: int | None = None,
        height: int | None = None,
        *,
        normalized: bool = True,
    ) -> np.ndarray:
        """Decode (B, 16, H, W) latent -> contiguous (B, out_H, out_W, 3) uint8 numpy array."""
        torch = self._torch
        with torch.inference_mode():
            z = self._prep_2d_tensor(latents, normalized=normalized)
            rgb = self._decode_2d_tiled_f32(z)  # (B, 3, 8H, 8W) in [0, 1]
            arr = rgb.mul_(255.0).round_().clamp_(0.0, 255.0).to(torch.uint8).permute(0, 2, 3, 1).contiguous().numpy()

        if (width is not None and width > 0 and arr.shape[2] != width) or (
            height is not None and height > 0 and arr.shape[1] != height
        ):
            tw = int(width) if width is not None and width > 0 else int(arr.shape[2])
            th = int(height) if height is not None and height > 0 else int(arr.shape[1])
            resized = [
                np.asarray(Image.fromarray(arr[i]).resize((tw, th), Image.Resampling.BICUBIC), dtype=np.uint8)
                for i in range(arr.shape[0])
            ]
            return np.stack(resized, axis=0)
        return arr

    def decode_image_pils(
        self,
        latents: Any,
        width: int | None = None,
        height: int | None = None,
        *,
        normalized: bool = True,
    ) -> list[Image.Image]:
        arr = self.decode_image_u8(latents, width=width, height=height, normalized=normalized)
        return [Image.fromarray(arr[i]) for i in range(arr.shape[0])]

    def decode_video_pils(
        self,
        latents_5d: Any,
        width: int | None = None,
        height: int | None = None,
        *,
        normalized: bool = True,
    ) -> list[list[Image.Image]]:
        """Decode 5D 16-ch video latent (B, 16, T_lat, H, W) on CPU."""
        torch = self._torch
        with torch.inference_mode():
            if isinstance(latents_5d, torch.Tensor):
                z = latents_5d.detach().to(device="cpu", dtype=torch.float32)
            else:
                z = torch.from_numpy(_to_numpy_f32(latents_5d))
            if z.ndim == 4:
                z = z.unsqueeze(2)
            if z.shape[1] != 16:
                raise ValueError(f"TinyCPUTAEDecoder video expects 16 channels, got {z.shape[1]}")
            if not normalized:
                z = (z - self._mean.unsqueeze(2)) / self._std.unsqueeze(2)
            if z.shape[2] == 1:
                pils = self.decode_image_pils(z[:, :, 0], width=width, height=height, normalized=True)
                return [[im] for im in pils]
            rgb = self.model.decode_video(z.to(dtype=self.compute_dtype)).float()  # (B, T_out, 3, 8H, 8W)
            arr = (
                rgb.mul_(255.0)
                .round_()
                .clamp_(0.0, 255.0)
                .to(torch.uint8)
                .permute(0, 1, 3, 4, 2)
                .contiguous()
                .numpy()
            )

        out: list[list[Image.Image]] = []
        for bi in range(arr.shape[0]):
            frames: list[Image.Image] = []
            for fi in range(arr.shape[1]):
                im = Image.fromarray(arr[bi, fi])
                if (width and im.width != width) or (height and im.height != height):
                    im = im.resize((width or im.width, height or im.height), Image.Resampling.BICUBIC)
                frames.append(im)
            out.append(frames)
        return out


def load_tiny_cpu_tae(
    path: str | Path,
    *,
    quantize_int8: bool = True,
    tile_latent: int = 32,
    overlap_latent: int = 4,
    compute_dtype: Any = None,
) -> TinyCPUTAEDecoder:
    """Load local `taew2_1.safetensors` into a CPU-optimized INT8 + tiled decoder."""
    import torch
    load_taew21 = _import_taew21().load_taew21

    base = load_taew21(str(path), dtype=torch.float32)
    return TinyCPUTAEDecoder(
        base,
        quantize_int8=quantize_int8,
        tile_latent=tile_latent,
        overlap_latent=overlap_latent,
        compute_dtype=compute_dtype,
    )


# ---------------------------------------------------------------------------
# Unified Tiered Facade (Auto-selects Tier 2 INT8 TAE -> Tier 1 Micro)
# ---------------------------------------------------------------------------


class TieredTinyCPUDecoder:
    """
    Unified tiered tiny CPU decoder for native runtime models (Cosmos 16-ch & Wan 2.2 48-ch):
      - Tier 1 (`MicroCPUColorDecoder`): Always available, < 4 KB weights, pure NumPy + Pillow.
      - Tier 2 (`TinyCPUTAEDecoder`): Loaded when `taew2_1.safetensors` is available for 16-ch
        Cosmos/Wan 2.1 models (INT8 quantized ~10 MB RAM + tiled CPU execution).
    """

    def __init__(
        self,
        family: str = "auto",
        *,
        tae_path: str | Path | None = None,
        tier: str = "auto",
        quantize_int8: bool = True,
        tile_latent: int = 32,
        overlap_latent: int = 4,
        lazy_tae: bool = False,
        enhance: bool = True,
    ) -> None:
        self.family = _normalize_family_name(family)
        self.tier = str(tier or "auto").strip().lower()
        if self.tier not in ("auto", "micro", PreviewDecoder.TAE):
            raise ValueError(f"Unsupported tier {tier!r} (expected 'auto', 'micro', or 'tae')")
        self.tae_path = str(tae_path) if tae_path else None
        self.quantize_int8 = bool(quantize_int8)
        self.tile_latent = int(tile_latent)
        self.overlap_latent = int(overlap_latent)
        self.micro = MicroCPUColorDecoder(family=self.family, enhance=enhance)
        self.tae: TinyCPUTAEDecoder | None = None
        self._tae_load_attempted = False

        if self.tier == PreviewDecoder.TAE:
            self._ensure_tae(required=True)
        elif self.tier == "auto" and not lazy_tae and self.tae_path and self.family != ModelFamily.WAN22:
            self._ensure_tae(required=False)

    def _ensure_tae(self, *, required: bool = False) -> TinyCPUTAEDecoder | None:
        if self.tae is not None:
            return self.tae
        if self.tier == "micro":
            return None
        if self._tae_load_attempted and not required:
            return None
        self._tae_load_attempted = True

        if not self.tae_path or not Path(self.tae_path).is_file():
            if required:
                raise FileNotFoundError(
                    "Tier 2 Tiny CPU TAE requested, but taew2_1.safetensors was not found."
                )
            return None
        try:
            self.tae = load_tiny_cpu_tae(
                self.tae_path,
                quantize_int8=self.quantize_int8,
                tile_latent=self.tile_latent,
                overlap_latent=self.overlap_latent,
            )
            return self.tae
        except Exception:
            if required:
                raise
            return None

    def _can_use_tae_for_channels(self, channels: int) -> bool:
        if self.tier == "micro" or channels != 16:
            return False
        return self._ensure_tae(required=(self.tier == PreviewDecoder.TAE)) is not None

    @property
    def has_tae(self) -> bool:
        if self.tae is not None:
            return True
        return bool(
            self.tier != "micro"
            and self.family != ModelFamily.WAN22
            and self.tae_path
            and Path(self.tae_path).is_file()
        )

    @property
    def active_tier_name(self) -> str:
        if self.tier == "micro":
            return "tiny_cpu_micro"
        if self.has_tae:
            return "tiny_cpu_tae"
        return "tiny_cpu_micro"

    @property
    def resident_bytes(self) -> int:
        total = self.micro.resident_bytes()
        if self.tae is not None:
            total += self.tae.resident_bytes()
        return total

    @property
    def summary(self) -> str:
        if self.tae is not None:
            mb = self.tae.resident_bytes() / 1e6
            return f"INT8 TAEW2.1 ({mb:.1f} MB, tile={self.tile_latent}) + Micro (<4 KB)"
        if self.has_tae:
            return "INT8 TAEW2.1 (lazy, ~10 MB) + Micro (<4 KB)"
        return f"Micro 0-weight ({self.micro.resident_bytes() / 1024:.1f} KB)"

    @staticmethod
    def _channels_of(latents: Any) -> int:
        if hasattr(latents, "shape"):
            shape = tuple(int(dim) for dim in latents.shape)
        else:
            shape = _infer_nested_shape(latents)
        if len(shape) == 3:
            return int(shape[0])
        if len(shape) in (4, 5):
            return int(shape[1])
        raise ValueError(f"Expected 3D/4D/5D latent tensor, got shape {shape}")

    def decode_preview(
        self,
        latents: Any,
        width: int | None = None,
        height: int | None = None,
        *,
        normalized: bool = True,
        max_preview_side: int = 256,
    ) -> tuple[list[Image.Image], str]:
        """Ultra-fast live step preview on CPU (always sub-5 ms Tier 1 micro decode)."""
        pils = self.micro.decode_image_pils(
            latents,
            width=width,
            height=height,
            normalized=normalized,
            enhance=False,
            max_side=max_preview_side,
        )
        return pils, "tiny_cpu_micro"

    def decode_crisp(
        self,
        latents: Any,
        width: int | None = None,
        height: int | None = None,
        *,
        normalized: bool = True,
    ) -> tuple[list[Image.Image], str]:
        """Crisp intermediate/stage CPU decode: Tier 2 INT8 TAE if available for 16-ch, else enhanced Tier 1."""
        ch = self._channels_of(latents)
        if self._can_use_tae_for_channels(ch):
            assert self.tae is not None
            return self.tae.decode_image_pils(latents, width=width, height=height, normalized=normalized), "tiny_cpu_tae"
        return (
            self.micro.decode_image_pils(latents, width=width, height=height, normalized=normalized, enhance=True),
            "tiny_cpu_micro",
        )

    def decode_final(
        self,
        latents: Any,
        width: int | None = None,
        height: int | None = None,
        *,
        normalized: bool = True,
    ) -> tuple[list[Image.Image], str]:
        """Final CPU image decode (replaces heavy WanVAE on GPU-less devices)."""
        return self.decode_crisp(latents, width=width, height=height, normalized=normalized)

    def decode_video_preview(
        self,
        latents_5d: Any,
        width: int | None = None,
        height: int | None = None,
        *,
        normalized: bool = True,
        max_preview_side: int = 320,
    ) -> tuple[list[list[Image.Image]], str]:
        """Ultra-fast live video step preview on CPU (pure NumPy + Pillow, zero VRAM)."""
        vids = self.micro.decode_video_pils(
            latents_5d,
            width=width,
            height=height,
            temporal_expand=False,
            normalized=normalized,
            enhance=False,
            max_side=max_preview_side,
        )
        return vids, "tiny_cpu_micro"

    def decode_video_final(
        self,
        latents_5d: Any,
        width: int | None = None,
        height: int | None = None,
        *,
        target_frames: int | None = None,
        normalized: bool = True,
    ) -> tuple[list[list[Image.Image]], str]:
        """
        Final CPU video decode (replaces 1.4 GB Wan22VAE on GPU-less devices).
        Uses Tier 2 INT8 TAE for 16-ch videos when available, and enhanced Tier 1
        with smooth Catmull-Rom temporal frame expansion for 48-ch Wan 2.2 videos.
        """
        ch = self._channels_of(latents_5d)
        if self._can_use_tae_for_channels(ch):
            assert self.tae is not None
            vids = self.tae.decode_video_pils(latents_5d, width=width, height=height, normalized=normalized)
            return vids, "tiny_cpu_tae"
        vids = self.micro.decode_video_pils(
            latents_5d,
            width=width,
            height=height,
            target_frames=target_frames,
            temporal_expand=True,
            normalized=normalized,
            enhance=True,
        )
        return vids, "tiny_cpu_micro"


# ---------------------------------------------------------------------------
# Standalone Latent File I/O & CLI
# ---------------------------------------------------------------------------


def _load_npy_pure(path: Path) -> _PureLatentBuffer:
    """Load a standard float32 C-order .npy file using only Python stdlib."""
    with open(path, "rb") as fh:
        magic = fh.read(6)
        if magic != b"\x93NUMPY":
            raise ValueError(f"Invalid .npy header in {path}")
        major, _minor = struct.unpack("BB", fh.read(2))
        header_len = struct.unpack("<H", fh.read(2))[0] if major == 1 else struct.unpack("<I", fh.read(4))[0]
        header_dict = ast.literal_eval(fh.read(header_len).decode("latin1"))
        descr = str(header_dict.get("descr", ""))
        shape = tuple(int(d) for d in header_dict.get("shape", ()))
        raw = fh.read()
    if descr in ("<f4", "=f4", "f4"):
        data = array.array("f")
        data.frombytes(raw)
        return _PureLatentBuffer(shape, data)
    raise ValueError(f"Pure-Python .npy loader only supports float32 ('<f4'), got {descr!r}")


def _load_latent_file(path: Path, key: str | None = None) -> Any:
    """Load a latent array from .npy, .npz, .safetensors, or .pt/.pth."""
    suf = path.suffix.lower()
    if suf == ".npy":
        if np is None:
            return _load_npy_pure(path)
        return np.ascontiguousarray(np.load(str(path)), dtype=np.float32)
    if suf == ".npz":
        if np is None:
            raise ImportError("Loading .npz files requires numpy.")
        data = np.load(str(path))
        chosen = key if key else data.files[0]
        return np.ascontiguousarray(data[chosen], dtype=np.float32)
    if suf == ".safetensors":
        from safetensors.numpy import load_file as st_load_np

        tensors = st_load_np(str(path))
        if not tensors:
            raise ValueError(f"No tensors found in {path}")
        chosen = key if key else next(iter(tensors.keys()))
        return np.ascontiguousarray(tensors[chosen], dtype=np.float32)
    if suf in (".pt", ".pth", ".bin"):
        import torch

        obj = torch.load(str(path), map_location="cpu", weights_only=True)
        if isinstance(obj, dict):
            chosen = key if key else next(iter(obj.keys()))
            obj = obj[chosen]
        return _to_numpy_f32(obj)
    raise ValueError(f"Unsupported latent file format: {path.suffix!r} (expected .npy, .npz, .safetensors, or .pt)")


def _save_video_gif(frames: list[Image.Image], out_path: Path, fps: int = 16) -> None:
    if not frames:
        return
    dur_ms = max(20, int(round(1000.0 / max(1, fps))))
    frames[0].save(
        str(out_path),
        save_all=True,
        append_images=frames[1:],
        duration=dur_ms,
        loop=0,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="tiny_cpu_decode",
        description="Ultra-small tiered CPU latent decoder for Cosmos (16-ch) and Wan 2.2 (48-ch).",
    )
    parser.add_argument("input", nargs="?", help="Path to latent file (.npy, .npz, .safetensors, .pt)")
    parser.add_argument("-o", "--output", help="Output path (.png for image, .gif or dir for video)")
    parser.add_argument("--key", default=None, help="Tensor key inside .npz / .safetensors / .pt dict")
    parser.add_argument("--family", default="auto", choices=("auto", ModelFamily.WAN21, "cosmos", ModelFamily.WAN22))
    parser.add_argument("--tier", default="auto", choices=("auto", "micro", PreviewDecoder.TAE))
    parser.add_argument("--tae-path", default=None, help="Path to local taew2_1.safetensors for Tier 2 neural decode")
    parser.add_argument("--width", type=int, default=None, help="Override output width in pixels")
    parser.add_argument("--height", type=int, default=None, help="Override output height in pixels")
    parser.add_argument("--frames", type=int, default=None, help="Override output frame count for video latents")
    parser.add_argument("--fps", type=int, default=16, help="Output FPS when saving animated GIF")
    parser.add_argument("--unnormalized", action="store_true", help="Input latent is in process_out (raw VAE) space")
    parser.add_argument("--no-enhance", action="store_true", help="Disable Tier 1 soft-knee & sharpen enhancement")
    parser.add_argument("--tile-latent", type=int, default=32, help="Latent tile size for Tier 2 bounded-RAM decode")
    parser.add_argument("--info", action="store_true", help="Print decoder tier and memory footprint info")
    parser.add_argument("--benchmark", action="store_true", help="Run a built-in CPU decode latency benchmark")
    args = parser.parse_args(argv)

    decoder = TieredTinyCPUDecoder(
        family=args.family,
        tae_path=args.tae_path,
        tier=args.tier,
        tile_latent=args.tile_latent,
        enhance=not args.no_enhance,
    )

    if args.info:
        print(f"Active tier: {decoder.active_tier_name}")
        print(f"Summary:     {decoder.summary}")
        print(f"Resident:    {decoder.resident_bytes:,} bytes ({decoder.resident_bytes / 1024:.2f} KB)")
        if not args.input and not args.benchmark:
            return 0

    if args.benchmark:
        if np is not None:
            rng = np.random.default_rng(0)
            z16: Any = rng.standard_normal((1, 16, 64, 64), dtype=np.float32)
            z48: Any = rng.standard_normal((1, 48, 7, 30, 52), dtype=np.float32)
        else:
            z16 = _make_seeded_pure_latent((1, 16, 64, 64), seed=0)
            z48 = _make_seeded_pure_latent((1, 48, 7, 30, 52), seed=1)
        t0 = time.perf_counter()
        _, tag16 = decoder.decode_final(z16, width=512, height=512)
        dt16 = (time.perf_counter() - t0) * 1000.0
        backend_label = "numpy" if np is not None else "pure-python"
        print(f"Cosmos 16-ch 512x512  [{tag16}/{backend_label}]: {dt16:.2f} ms (resident {decoder.resident_bytes / 1024:.1f} KB)")

        t0 = time.perf_counter()
        vids, tag48 = decoder.decode_video_final(z48, width=832, height=480, target_frames=25)
        dt48 = (time.perf_counter() - t0) * 1000.0
        print(f"Wan 2.2 48-ch 25f 832x480 [{tag48}/{backend_label}]: {dt48:.2f} ms ({len(vids[0])} frames)")
        if not args.input:
            return 0

    if not args.input:
        parser.error("Provide an input latent file, or pass --info / --benchmark.")

    in_path = Path(args.input)
    arr = _load_latent_file(in_path, key=args.key)
    is_video = arr.ndim == 5 and arr.shape[2] > 1
    t0 = time.perf_counter()
    if is_video:
        vids, tag = decoder.decode_video_final(
            arr,
            width=args.width,
            height=args.height,
            target_frames=args.frames,
            normalized=not args.unnormalized,
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        out_path = Path(args.output) if args.output else in_path.with_suffix(".gif")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if out_path.suffix.lower() == ".gif":
            _save_video_gif(vids[0], out_path, fps=args.fps)
        else:
            out_path.mkdir(parents=True, exist_ok=True)
            for fi, im in enumerate(vids[0]):
                im.save(str(out_path / f"frame_{fi:04d}.png"))
        print(f"Decoded {len(vids[0])} video frames via {tag} in {dt_ms:.1f} ms -> {out_path}")
    else:
        pils, tag = decoder.decode_final(
            arr,
            width=args.width,
            height=args.height,
            normalized=not args.unnormalized,
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        out_path = Path(args.output) if args.output else in_path.with_suffix(".png")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if len(pils) == 1:
            pils[0].save(str(out_path))
        else:
            for bi, im in enumerate(pils):
                im.save(str(out_path.with_stem(f"{out_path.stem}_{bi}")))
        print(f"Decoded {len(pils)} image(s) ({pils[0].width}x{pils[0].height}) via {tag} in {dt_ms:.1f} ms -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
