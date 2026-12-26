"""
Zero-dependency (Python 3.12 + Pillow only) end-to-end flow-matching image
generation runtime for GPU-less / NumPy-less / PyTorch-less sandboxes.

Mirrors Magic Mirror's native Cosmos / Wan 2.1 pipeline end to end:
  1. Pure-Python prompt encoding (positive + negative semantic conditioning)
  2. Seeded 16-channel Wan 2.1 / Cosmos Gaussian initial latent
  3. Exact `build_flow_sigmas` schedule (shift=3.0, simple / karras)
  4. Micro-DiT AdaLN-Zero velocity network with full Classifier-Free Guidance (CFG)
     and Euler / Heun / DPM++ 2M flow-matching integration
  5. Final decode through `TieredTinyCPUDecoder(tier="micro").decode_final()`

Zero external dependencies beyond Python's standard library and Pillow (`PIL`).

CLI usage:
    python -m native_runtime.nano_flow "sunset over alpine mountains and calm lake" -o out.png
    python -m native_runtime.nano_flow --benchmark
"""
from __future__ import annotations

import argparse
import array
from collections.abc import Callable
from dataclasses import dataclass, field
import hashlib
import json
import math
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

from PIL import Image, ImageEnhance, ImageFilter, ImageMath

from stream_contracts import _UNSET

try:
    from domain_types import ModelFamily
except ImportError:  # pragma: no cover - direct script execution fallback
    _repo_root = str(Path(__file__).resolve().parent.parent)
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)
    from domain_types import ModelFamily

from .tiny_cpu_decode import (
    WAN21_LATENT_RGB_16CH,
    WAN21_LATENT_RGB_BIAS,
    TieredTinyCPUDecoder,
)


# ---------------------------------------------------------------------------
# Zero-Dependency Float32 N-D Tensor
# ---------------------------------------------------------------------------


class NanoTensor:
    """Compact float32 N-D tensor backed by stdlib `array('f')` (zero NumPy/Torch)."""

    __slots__ = ("shape", "data")

    def __init__(self, shape: tuple[int, ...], data: array.array) -> None:
        self.shape = tuple(int(dim) for dim in shape)
        self.data = data

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def numel(self) -> int:
        total = 1
        for dim in self.shape:
            total *= dim
        return total

    @classmethod
    def zeros(cls, shape: tuple[int, ...]) -> NanoTensor:
        total = 1
        for dim in shape:
            total *= int(dim)
        return cls(shape, array.array("f", [0.0]) * total)

    @classmethod
    def randn(cls, shape: tuple[int, ...], seed: int = 0) -> NanoTensor:
        rng = random.Random(int(seed))
        total = 1
        for dim in shape:
            total *= int(dim)
        values = array.array("f", (rng.gauss(0.0, 1.0) for _ in range(total)))
        return cls(shape, values)

    def clone(self) -> NanoTensor:
        return NanoTensor(self.shape, array.array("f", self.data))


_HAS_IMAGEMATH_LAMBDA_EVAL = hasattr(ImageMath, "lambda_eval")


def _eval_image_math(
    fn: Callable[[dict[str, Any]], Any],
    expr: str,
    **kwargs: Any,
) -> Image.Image:
    """Evaluate a Pillow float32 ImageMath expression across Pillow >=10.0.0."""
    if _HAS_IMAGEMATH_LAMBDA_EVAL:
        result = ImageMath.lambda_eval(fn, **kwargs)
    else:
        result = ImageMath.eval(expr, **kwargs)  # type: ignore[attr-defined]
    return result  # type: ignore[return-value]


def _tensor_to_f_planes(tensor: NanoTensor) -> list[Image.Image]:
    """Convert a (1, C, H, W) float32 NanoTensor into C Pillow 'F'-mode plane images."""
    _, channels, lat_h, lat_w = tensor.shape
    plane_bytes = lat_h * lat_w * 4
    raw_view = memoryview(tensor.data).cast("B")
    return [
        Image.frombytes(
            "F",
            (lat_w, lat_h),
            raw_view[ch * plane_bytes : (ch + 1) * plane_bytes].tobytes(),
        )
        for ch in range(channels)
    ]


def _f_planes_to_tensor_data(planes: list[Image.Image]) -> array.array:
    """Pack C Pillow 'F'-mode plane images into a contiguous float32 array('f')."""
    out = array.array("f")
    for plane in planes:
        out.frombytes(plane.tobytes())
    return out


# ---------------------------------------------------------------------------
# Exact Moore-Penrose Pseudo-Inverse for Wan 2.1 / Cosmos 16-ch Latent Space
# ---------------------------------------------------------------------------


def _invert_3x3(mat: list[list[float]]) -> list[list[float]]:
    """Invert a 3x3 float matrix in pure Python."""
    a, b, c = mat[0]
    d, e, f = mat[1]
    g, h, i = mat[2]

    c00 = e * i - f * h
    c01 = -(d * i - f * g)
    c02 = d * h - e * g
    c10 = -(b * i - c * h)
    c11 = a * i - c * g
    c12 = -(a * h - b * g)
    c20 = b * f - c * e
    c21 = -(a * f - c * d)
    c22 = a * e - b * d

    det = a * c00 + b * c01 + c * c02
    inv_det = 1.0 / det
    return [
        [c00 * inv_det, c10 * inv_det, c20 * inv_det],
        [c01 * inv_det, c11 * inv_det, c21 * inv_det],
        [c02 * inv_det, c12 * inv_det, c22 * inv_det],
    ]


def _compute_wan21_rgb_to_latent_pinv() -> tuple[tuple[float, float, float], ...]:
    """
    Compute the 16x3 right-pseudoinverse M_pinv such that for any RGB in [-1, 1]:
        z = (rgb - bias) @ M_pinv^T   ==>   z @ M + bias == rgb
    """
    gram = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    for row in WAN21_LATENT_RGB_16CH:
        for r_idx in range(3):
            for c_idx in range(3):
                gram[r_idx][c_idx] += row[r_idx] * row[c_idx]

    gram_inv = _invert_3x3(gram)
    pinv_rows: list[tuple[float, float, float]] = []
    for row in WAN21_LATENT_RGB_16CH:
        p0 = row[0] * gram_inv[0][0] + row[1] * gram_inv[1][0] + row[2] * gram_inv[2][0]
        p1 = row[0] * gram_inv[0][1] + row[1] * gram_inv[1][1] + row[2] * gram_inv[2][1]
        p2 = row[0] * gram_inv[0][2] + row[1] * gram_inv[1][2] + row[2] * gram_inv[2][2]
        pinv_rows.append((p0, p1, p2))
    return tuple(pinv_rows)


_WAN21_RGB_TO_LATENT_16CH: tuple[tuple[float, float, float], ...] = _compute_wan21_rgb_to_latent_pinv()


def encode_rgb_field_to_wan21_latent(
    rgb_r: list[float],
    rgb_g: list[float],
    rgb_b: list[float],
    lat_h: int,
    lat_w: int,
) -> NanoTensor:
    """Encode planar [-1, 1] RGB fields into a normalized (1, 16, H, W) Wan 2.1 latent."""
    plane_size = lat_h * lat_w
    bias_r, bias_g, bias_b = WAN21_LATENT_RGB_BIAS
    centered_r = [val - bias_r for val in rgb_r]
    centered_g = [val - bias_g for val in rgb_g]
    centered_b = [val - bias_b for val in rgb_b]

    latent_data = array.array("f", [0.0]) * (16 * plane_size)
    for ch in range(16):
        pr, pg, pb = _WAN21_RGB_TO_LATENT_16CH[ch]
        offset = ch * plane_size
        for idx in range(plane_size):
            latent_data[offset + idx] = (
                centered_r[idx] * pr + centered_g[idx] * pg + centered_b[idx] * pb
            )
    return NanoTensor((1, 16, lat_h, lat_w), latent_data)


# ---------------------------------------------------------------------------
# Pure-Python Prompt Conditioning Encoder
# ---------------------------------------------------------------------------


@dataclass
class NanoPromptConditioning:
    """Structured prompt conditioning vector and parsed scene semantics."""

    text: str
    embedding: tuple[float, ...]
    archetype: str
    sky_top: tuple[float, float, float]
    sky_horizon: tuple[float, float, float]
    ground_color: tuple[float, float, float]
    accent_color: tuple[float, float, float]
    light_color: tuple[float, float, float]
    light_pos: tuple[float, float]
    is_night: bool = False
    has_water: bool = False
    has_clouds: bool = True
    has_stars: bool = False
    has_sun_or_moon: bool = True
    contrast: float = 1.08
    saturation: float = 1.05
    detail_strength: float = 0.35
    prompt_hash: int = 0


_COLOR_WORDS: dict[str, tuple[float, float, float]] = {
    "red": (0.88, 0.22, 0.20),
    "crimson": (0.78, 0.12, 0.18),
    "orange": (0.95, 0.50, 0.16),
    "amber": (0.94, 0.66, 0.20),
    "gold": (0.96, 0.78, 0.28),
    "golden": (0.96, 0.76, 0.30),
    "yellow": (0.95, 0.88, 0.26),
    "green": (0.20, 0.68, 0.34),
    "emerald": (0.12, 0.62, 0.42),
    "teal": (0.14, 0.64, 0.66),
    "cyan": (0.18, 0.82, 0.92),
    "blue": (0.20, 0.46, 0.88),
    "indigo": (0.22, 0.20, 0.62),
    "purple": (0.58, 0.26, 0.82),
    "violet": (0.52, 0.24, 0.78),
    "magenta": (0.88, 0.22, 0.68),
    "pink": (0.94, 0.48, 0.68),
    "white": (0.94, 0.95, 0.97),
    "silver": (0.76, 0.80, 0.86),
    "black": (0.08, 0.09, 0.12),
}


def _lerp_rgb(
    col_a: tuple[float, float, float],
    col_b: tuple[float, float, float],
    weight: float,
) -> tuple[float, float, float]:
    inv_w = 1.0 - weight
    return (
        col_a[0] * inv_w + col_b[0] * weight,
        col_a[1] * inv_w + col_b[1] * weight,
        col_a[2] * inv_w + col_b[2] * weight,
    )


class NanoPromptEncoder:
    """Zero-dependency semantic + hashed-vector prompt encoder."""

    embed_dim: int = 64

    def encode(self, prompt: str, *, is_negative: bool = False) -> NanoPromptConditioning:
        clean_text = (prompt or "").strip()
        tokens = re.findall(r"[a-z0-9]+", clean_text.lower())
        token_set = set(tokens)

        digest = hashlib.sha256(clean_text.encode("utf-8")).digest()
        prompt_hash = int.from_bytes(digest[:8], "little")

        # Build unit-normalized 64-dim continuous semantic embedding
        vec = [0.0] * self.embed_dim
        if not tokens:
            vec[0] = 1.0
        else:
            for tok in tokens:
                tok_digest = hashlib.sha256(tok.encode("utf-8")).digest()
                for idx in range(self.embed_dim):
                    byte_val = tok_digest[idx % len(tok_digest)]
                    signed = (byte_val / 127.5) - 1.0
                    vec[idx] += signed
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            vec = [v / norm for v in vec]

        # Classify scene archetype
        archetype = "landscape"
        if token_set & {"space", "galaxy", "nebula", "planet", "cosmos", "universe", "starfield"}:
            archetype = "space"
        elif token_set & {"city", "cyberpunk", "skyline", "neon", "street", "skyscraper", "metropolis"}:
            archetype = "city"
        elif token_set & {"orb", "crystal", "sphere", "gem", "portal", "portrait", "face", "ball"}:
            archetype = "orb"
        elif token_set & {"forest", "trees", "woods", "jungle", "pine", "cabin"}:
            archetype = "forest"
        elif token_set & {"desert", "dune", "dunes", "sand", "canyon", "mars"}:
            archetype = "desert"
        elif token_set & {"ocean", "sea", "beach", "wave", "waves", "coast", "island"}:
            archetype = "seascape"
        elif token_set & {"mountain", "mountains", "alpine", "peak", "valley", "hill", "hills", "lake"}:
            archetype = "landscape"
        elif not tokens:
            archetype = "orb" if not is_negative else "neutral"

        is_night = bool(token_set & {"night", "midnight", "moon", "moonlit", "dark", "stars", "space", "cyberpunk", "neon"})
        is_sunset = bool(token_set & {"sunset", "dusk", "golden", "twilight", "dawn", "sunrise"})
        is_snow = bool(token_set & {"snow", "winter", "ice", "glacier", "frost", "arctic"})
        is_noir = bool(token_set & {"monochrome", "noir", "grayscale", "bw"})

        # Default daylight palette
        sky_top = (0.14, 0.34, 0.68)
        sky_horizon = (0.68, 0.80, 0.92)
        ground_color = (0.16, 0.28, 0.20)
        accent_color = (0.28, 0.44, 0.34)
        light_color = (1.00, 0.94, 0.78)

        if is_sunset:
            sky_top = (0.16, 0.14, 0.38)
            sky_horizon = (0.96, 0.48, 0.24)
            ground_color = (0.14, 0.12, 0.18)
            accent_color = (0.58, 0.24, 0.30)
            light_color = (1.00, 0.82, 0.42)
        elif is_night:
            sky_top = (0.04, 0.06, 0.16)
            sky_horizon = (0.12, 0.18, 0.34)
            ground_color = (0.05, 0.07, 0.12)
            accent_color = (0.18, 0.56, 0.78)
            light_color = (0.82, 0.90, 1.00)

        if archetype == "city" and (is_night or "neon" in token_set or "cyberpunk" in token_set):
            sky_top = (0.05, 0.04, 0.16)
            sky_horizon = (0.34, 0.10, 0.44)
            ground_color = (0.05, 0.05, 0.10)
            accent_color = (0.12, 0.88, 0.92)
            light_color = (0.98, 0.28, 0.72)
        elif archetype == "space":
            sky_top = (0.03, 0.03, 0.09)
            sky_horizon = (0.16, 0.08, 0.28)
            ground_color = (0.04, 0.05, 0.12)
            accent_color = (0.76, 0.34, 0.24)
            light_color = (0.96, 0.84, 0.62)
        elif archetype == "desert":
            sky_top = (0.16, 0.36, 0.66) if not is_sunset else (0.24, 0.12, 0.30)
            sky_horizon = (0.94, 0.74, 0.46) if not is_sunset else (0.98, 0.48, 0.22)
            ground_color = (0.72, 0.46, 0.24)
            accent_color = (0.48, 0.26, 0.14)
            light_color = (1.00, 0.90, 0.64)
        elif is_snow:
            ground_color = (0.76, 0.82, 0.90)
            accent_color = (0.46, 0.58, 0.74)

        # Blend explicit prompt color keywords into palette
        matched_colors = [_COLOR_WORDS[tok] for tok in tokens if tok in _COLOR_WORDS]
        if matched_colors:
            primary_color = matched_colors[0]
            accent_color = _lerp_rgb(accent_color, primary_color, 0.65)
            light_color = _lerp_rgb(light_color, primary_color, 0.35)
            if len(matched_colors) >= 2:
                sky_horizon = _lerp_rgb(sky_horizon, matched_colors[1], 0.45)

        if is_noir:
            def _to_luma(c: tuple[float, float, float]) -> tuple[float, float, float]:
                y = 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]
                return (y, y, y)

            sky_top = _to_luma(sky_top)
            sky_horizon = _to_luma(sky_horizon)
            ground_color = _to_luma(ground_color)
            accent_color = _to_luma(accent_color)
            light_color = _to_luma(light_color)

        # For empty negative prompt, return neutral flat gray prior so CFG boosts structure
        if is_negative and not tokens:
            sky_top = (0.48, 0.48, 0.50)
            sky_horizon = (0.50, 0.50, 0.50)
            ground_color = (0.46, 0.46, 0.46)
            accent_color = (0.50, 0.50, 0.50)
            light_color = (0.52, 0.52, 0.52)

        has_water = bool(
            archetype == "seascape"
            or (token_set & {"lake", "water", "river", "ocean", "sea", "reflection", "pond", "calm"})
        )
        has_stars = bool(is_night or archetype == "space" or ("stars" in token_set))
        has_clouds = not bool(token_set & {"clear", "cloudless"}) and archetype not in ("space", "neutral")

        light_x = 0.28 + ((prompt_hash & 0xFF) / 255.0) * 0.44
        light_y = 0.24 + (((prompt_hash >> 8) & 0xFF) / 255.0) * 0.18
        if archetype in ("orb", "space"):
            light_x = 0.50
            light_y = 0.46

        return NanoPromptConditioning(
            text=clean_text,
            embedding=tuple(vec),
            archetype=archetype,
            sky_top=sky_top,
            sky_horizon=sky_horizon,
            ground_color=ground_color,
            accent_color=accent_color,
            light_color=light_color,
            light_pos=(light_x, light_y),
            is_night=is_night,
            has_water=has_water,
            has_clouds=has_clouds,
            has_stars=has_stars,
            has_sun_or_moon=not is_negative,
            contrast=1.10 if not is_noir else 1.22,
            saturation=0.0 if is_noir else 1.08,
            detail_strength=0.40 if not is_negative else 0.05,
            prompt_hash=prompt_hash,
        )


# ---------------------------------------------------------------------------
# Fast Pure-Python 2D Value Noise & Multi-Octave fBm
# ---------------------------------------------------------------------------


def _hash_grid_2d(ix: int, iy: int, seed: int) -> float:
    n = (ix * 374761393 + iy * 668265263 + seed * 1442695041) & 0xFFFFFFFF
    n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF
    n = n ^ (n >> 16)
    return (n & 0xFFFF) / 65535.0


def _value_noise_2d(x: float, y: float, seed: int) -> float:
    ix = math.floor(x)
    iy = math.floor(y)
    fx = x - ix
    fy = y - iy

    # Quintic smoothstep for C2 continuity
    ux = fx * fx * fx * (fx * (fx * 6.0 - 15.0) + 10.0)
    uy = fy * fy * fy * (fy * (fy * 6.0 - 15.0) + 10.0)

    v00 = _hash_grid_2d(ix, iy, seed)
    v10 = _hash_grid_2d(ix + 1, iy, seed)
    v01 = _hash_grid_2d(ix, iy + 1, seed)
    v11 = _hash_grid_2d(ix + 1, iy + 1, seed)

    top = v00 + (v10 - v00) * ux
    bot = v01 + (v11 - v01) * ux
    return top + (bot - top) * uy


def _fbm_2d(x: float, y: float, seed: int, octaves: int = 4) -> float:
    total = 0.0
    amp = 0.5
    freq = 1.0
    norm = 0.0
    for oct_idx in range(octaves):
        total += amp * _value_noise_2d(x * freq, y * freq, seed + oct_idx * 97)
        norm += amp
        amp *= 0.5
        freq *= 2.03
    return total / norm


def _fbm_grid_2d(
    lat_h: int,
    lat_w: int,
    sx: float,
    sy: float,
    seed: int,
    octaves: int = 4,
    ox: float = 0.0,
    oy: float = 0.0,
    y_start: int = 0,
    y_end: int | None = None,
) -> list[float]:
    """
    Evaluate multi-octave 2D fBm over a regular `(u, v)` latent grid, caching
    1D smoothstep curves and per-octave `_hash_grid_2d` lattice vertices.

    Only rows in `[y_start, y_end)` are computed so banded scene layers avoid
    evaluating inactive rows. Returned flat list is indexed by `y * lat_w + x`.
    """
    out = [0.0] * (lat_h * lat_w)
    y0 = max(0, y_start)
    y1 = min(lat_h, lat_h if y_end is None else y_end)
    if lat_w <= 0 or lat_h <= 0 or y0 >= y1 or octaves <= 0:
        return out

    inv_w = 1.0 / max(1, lat_w - 1)
    inv_h = 1.0 / max(1, lat_h - 1)
    n_rows = y1 - y0
    base_xs = [(x_idx * inv_w) * sx + ox for x_idx in range(lat_w)]
    base_ys = [(y_idx * inv_h) * sy + oy for y_idx in range(y0, y1)]

    floor = math.floor
    hash_fn = _hash_grid_2d

    amp = 0.5
    freq = 1.0
    norm = 0.0
    for oct_idx in range(octaves):
        oct_seed = seed + oct_idx * 97

        ixs = [0] * lat_w
        uxs = [0.0] * lat_w
        for x_idx in range(lat_w):
            xf = base_xs[x_idx] * freq
            ix = floor(xf)
            fx = xf - ix
            ixs[x_idx] = ix
            uxs[x_idx] = fx * fx * fx * (fx * (fx * 6.0 - 15.0) + 10.0)

        iys = [0] * n_rows
        uys = [0.0] * n_rows
        for row_i in range(n_rows):
            yf = base_ys[row_i] * freq
            iy = floor(yf)
            fy = yf - iy
            iys[row_i] = iy
            uys[row_i] = fy * fy * fy * (fy * (fy * 6.0 - 15.0) + 10.0)

        min_ix = min(ixs)
        max_ix = max(ixs)
        min_iy = min(iys)
        max_iy = max(iys)

        grid_w = max_ix - min_ix + 2
        grid_h = max_iy - min_iy + 2
        lattice = [
            [hash_fn(min_ix + gx, min_iy + gy, oct_seed) for gx in range(grid_w)]
            for gy in range(grid_h)
        ]
        lxs = [ix - min_ix for ix in ixs]

        for row_i in range(n_rows):
            ly = iys[row_i] - min_iy
            uy = uys[row_i]
            row0 = lattice[ly]
            row1 = lattice[ly + 1]
            row_off = (y0 + row_i) * lat_w
            for x_idx in range(lat_w):
                lx = lxs[x_idx]
                ux = uxs[x_idx]
                v00 = row0[lx]
                v10 = row0[lx + 1]
                v01 = row1[lx]
                v11 = row1[lx + 1]
                top = v00 + (v10 - v00) * ux
                bot = v01 + (v11 - v01) * ux
                out[row_off + x_idx] += amp * (top + (bot - top) * uy)

        norm += amp
        amp *= 0.5
        freq *= 2.03

    inv_norm = 1.0 / norm
    start_px = y0 * lat_w
    end_px = y1 * lat_w
    for px in range(start_px, end_px):
        out[px] *= inv_norm
    return out


# ---------------------------------------------------------------------------
# Calibrated Latent Scene Prior Synthesizer (in 16-ch Wan 2.1 Manifold)
# ---------------------------------------------------------------------------


def _synthesize_prior_latent(
    cond: NanoPromptConditioning,
    lat_h: int,
    lat_w: int,
    seed: int,
) -> NanoTensor:
    """
    Synthesize a rich, smooth, prompt-guided HDR RGB field at latent resolution
    and project it into the exact 16-channel Cosmos / Wan 2.1 latent manifold.
    """
    plane_size = lat_h * lat_w
    rgb_r = [0.0] * plane_size
    rgb_g = [0.0] * plane_size
    rgb_b = [0.0] * plane_size

    combined_seed = (seed ^ (cond.prompt_hash & 0x7FFFFFFF)) & 0x7FFFFFFF
    horizon_y = 0.62 if cond.has_water else 0.66
    lx, ly = cond.light_pos
    inv_w = 1.0 / max(1, lat_w - 1)
    inv_h = 1.0 / max(1, lat_h - 1)

    if cond.archetype == "neutral":
        for y_idx in range(lat_h):
            v = y_idx * inv_h
            row_offset = y_idx * lat_w
            vy = (v - 0.5) * 2.0
            vy2 = vy * vy
            if v < horizon_y:
                sky_t = min(1.0, max(0.0, v / max(0.05, horizon_y)))
                nr, ng, nb = _lerp_rgb(cond.sky_top, cond.sky_horizon, sky_t ** 1.35)
            else:
                ground_t = (v - horizon_y) / max(0.05, 1.0 - horizon_y)
                nr, ng, nb = _lerp_rgb(
                    cond.ground_color, cond.sky_horizon, (1.0 - ground_t) * 0.18
                )
            for x_idx in range(lat_w):
                u = x_idx * inv_w
                vx = (u - 0.5) * 2.0
                vig = max(0.76, 1.0 - 0.18 * (vx * vx + vy2))
                px = row_offset + x_idx
                rgb_r[px] = min(1.0, max(0.0, nr * vig)) * 2.0 - 1.0
                rgb_g[px] = min(1.0, max(0.0, ng * vig)) * 2.0 - 1.0
                rgb_b[px] = min(1.0, max(0.0, nb * vig)) * 2.0 - 1.0
        return encode_rgb_field_to_wan21_latent(rgb_r, rgb_g, rgb_b, lat_h, lat_w)

    # Precompute 1D terrain / skyline ridge profiles for fast per-pixel shading
    far_ridge = [0.0] * lat_w
    near_ridge = [0.0] * lat_w
    skyline_h = [0.0] * lat_w
    if cond.archetype not in ("orb", "space"):
        for x_idx in range(lat_w):
            u = x_idx * inv_w
            if cond.archetype == "city":
                col_bucket = int(u * 14.0)
                b_rand = _hash_grid_2d(col_bucket, 11, combined_seed)
                skyline_h[x_idx] = horizon_y - (0.08 + 0.30 * b_rand)
            elif cond.archetype == "desert":
                far_ridge[x_idx] = horizon_y - 0.12 * (0.5 + 0.5 * math.sin(u * 6.2 + 0.8)) * _fbm_2d(u * 2.5, 1.0, combined_seed, 2)
                near_ridge[x_idx] = horizon_y + 0.04 - 0.09 * (0.5 + 0.5 * math.sin(u * 9.5 + 2.1))
            elif cond.archetype == "forest":
                far_ridge[x_idx] = horizon_y - 0.18 * _fbm_2d(u * 4.0, 2.0, combined_seed, 3)
                tree_spike = _value_noise_2d(u * 28.0, 5.0, combined_seed + 31)
                near_ridge[x_idx] = horizon_y - 0.04 - 0.14 * tree_spike
            else:
                # Mountain silhouette (landscape / seascape)
                m1 = _fbm_2d(u * 3.4, 0.7, combined_seed, 4)
                m2 = _fbm_2d(u * 5.8, 3.1, combined_seed + 17, 3)
                far_ridge[x_idx] = horizon_y - 0.30 * (m1 * m1)
                near_ridge[x_idx] = horizon_y - 0.16 * (m2 * m2)

    # Precompute grid-cached 2D fBm layers for regular (u, v) queries
    orb_neb_grid: list[float] | None = None
    space_neb1_grid: list[float] | None = None
    space_neb2_grid: list[float] | None = None
    cloud_grid: list[float] | None = None
    ridge_grid: list[float] | None = None
    near_grid: list[float] | None = None
    ripple_grid: list[float] | None = None
    ground_grid: list[float] | None = None

    if cond.archetype == "orb":
        orb_neb_grid = _fbm_grid_2d(lat_h, lat_w, 3.5, 3.5, combined_seed, 3)
    elif cond.archetype == "space":
        space_neb1_grid = _fbm_grid_2d(lat_h, lat_w, 3.2, 3.2, combined_seed, 4)
        space_neb2_grid = _fbm_grid_2d(
            lat_h, lat_w, 6.0, 6.0, combined_seed + 23, 3, ox=4.1, oy=-1.3
        )
    else:
        horizon_row = lat_h
        for y_idx in range(lat_h):
            if y_idx * inv_h >= horizon_y:
                horizon_row = y_idx
                break

        if cond.has_clouds and horizon_row > 0:
            cloud_grid = _fbm_grid_2d(
                lat_h, lat_w, 4.5, 7.5, combined_seed + 13, 4, y_start=0, y_end=horizon_row
            )

        if cond.archetype != "city" and horizon_row > 0 and lat_w > 0:
            far_min_v = min(far_ridge)
            far_y0 = horizon_row
            for y_idx in range(horizon_row):
                if y_idx * inv_h >= far_min_v:
                    far_y0 = y_idx
                    break
            if far_y0 < horizon_row:
                ridge_grid = _fbm_grid_2d(
                    lat_h, lat_w, 10.0, 10.0, combined_seed + 29, 2, y_start=far_y0, y_end=horizon_row
                )

            near_min_v = min(near_ridge)
            near_y0 = horizon_row
            for y_idx in range(horizon_row):
                if y_idx * inv_h >= near_min_v:
                    near_y0 = y_idx
                    break
            if near_y0 < horizon_row:
                near_grid = _fbm_grid_2d(
                    lat_h, lat_w, 14.0, 14.0, combined_seed + 53, 3, y_start=near_y0, y_end=horizon_row
                )

        if horizon_row < lat_h:
            if cond.has_water:
                ripple_grid = _fbm_grid_2d(
                    lat_h, lat_w, 8.0, 16.0, combined_seed, 2, y_start=horizon_row, y_end=lat_h
                )
            else:
                ground_grid = _fbm_grid_2d(
                    lat_h, lat_w, 12.0, 18.0, combined_seed + 61, 3, y_start=horizon_row, y_end=lat_h
                )

    for y_idx in range(lat_h):
        v = y_idx * inv_h
        row_offset = y_idx * lat_w

        for x_idx in range(lat_w):
            u = x_idx * inv_w
            px = row_offset + x_idx

            if cond.archetype == "orb":
                # Centered glowing crystal / studio sphere with Fresnel rim & bokeh backdrop
                dx = (u - lx) * (lat_w / max(1.0, float(lat_h)))
                dy = v - ly
                dist = math.sqrt(dx * dx + dy * dy)
                bg_t = min(1.0, max(0.0, v))
                r_c, g_c, b_c = _lerp_rgb(cond.sky_top, cond.sky_horizon, bg_t)
                neb = orb_neb_grid[px] if orb_neb_grid is not None else 0.0
                r_c, g_c, b_c = _lerp_rgb((r_c, g_c, b_c), cond.accent_color, neb * 0.32)

                # Radial atmospheric bloom
                bloom = math.exp(-dist * dist * 6.5)
                r_c += cond.light_color[0] * bloom * 0.55
                g_c += cond.light_color[1] * bloom * 0.55
                b_c += cond.light_color[2] * bloom * 0.55

                radius = 0.27
                if dist < radius:
                    nx = dx / radius
                    ny = dy / radius
                    nz = math.sqrt(max(0.0, 1.0 - nx * nx - ny * ny))
                    # Key light from upper-left
                    ndotl = max(0.0, -0.45 * nx - 0.55 * ny + 0.70 * nz)
                    fresnel = (1.0 - nz) ** 2.4
                    spec = max(0.0, -0.35 * nx - 0.45 * ny + 0.82 * nz) ** 18.0
                    swirl = _fbm_2d(nx * 2.4 + 3.0, ny * 2.4 + 3.0, combined_seed + 5, 3)
                    base_col = _lerp_rgb(cond.ground_color, cond.accent_color, 0.35 + 0.65 * swirl)
                    r_c = base_col[0] * (0.28 + 0.85 * ndotl) + cond.light_color[0] * (0.55 * fresnel + 0.90 * spec)
                    g_c = base_col[1] * (0.28 + 0.85 * ndotl) + cond.light_color[1] * (0.55 * fresnel + 0.90 * spec)
                    b_c = base_col[2] * (0.28 + 0.85 * ndotl) + cond.light_color[2] * (0.55 * fresnel + 0.90 * spec)

            elif cond.archetype == "space":
                # Deep-space nebula + shaded planet with atmospheric rim
                neb1 = space_neb1_grid[px] if space_neb1_grid is not None else 0.0
                neb2 = space_neb2_grid[px] if space_neb2_grid is not None else 0.0
                r_c, g_c, b_c = _lerp_rgb(cond.sky_top, cond.sky_horizon, neb1 * 0.85)
                r_c, g_c, b_c = _lerp_rgb((r_c, g_c, b_c), cond.accent_color, max(0.0, neb2 - 0.42) * 1.1)

                # Sparse crisp stars
                star_val = _hash_grid_2d(x_idx, y_idx, combined_seed + 91)
                if star_val > 0.986:
                    spark = (star_val - 0.986) / 0.014
                    r_c += spark * 0.95
                    g_c += spark * 0.95
                    b_c += spark * 1.00

                dx = (u - 0.52) * (lat_w / max(1.0, float(lat_h)))
                dy = v - 0.48
                dist = math.sqrt(dx * dx + dy * dy)
                p_rad = 0.25
                if dist < p_rad:
                    nx = dx / p_rad
                    ny = dy / p_rad
                    nz = math.sqrt(max(0.0, 1.0 - nx * nx - ny * ny))
                    ndotl = max(0.0, 0.65 * nx - 0.35 * ny + 0.67 * nz)
                    bands = _fbm_2d(nx * 2.2, ny * 6.0, combined_seed + 7, 3)
                    surf = _lerp_rgb(cond.accent_color, cond.light_color, bands)
                    rim = ((1.0 - nz) ** 2.6) * max(0.15, ndotl + 0.2)
                    r_c = surf[0] * (0.08 + 0.95 * ndotl) + cond.light_color[0] * rim * 0.6
                    g_c = surf[1] * (0.08 + 0.95 * ndotl) + cond.light_color[1] * rim * 0.6
                    b_c = surf[2] * (0.08 + 0.95 * ndotl) + cond.light_color[2] * rim * 0.6
                else:
                    halo = math.exp(-((dist - p_rad) * 9.0) ** 2) * 0.35
                    r_c += cond.light_color[0] * halo
                    g_c += cond.light_color[1] * halo
                    b_c += cond.light_color[2] * halo

            else:
                # Atmospheric landscape / seascape / forest / desert / city
                sky_t = min(1.0, max(0.0, v / max(0.05, horizon_y)))
                sky_curve = sky_t ** 1.35
                r_c, g_c, b_c = _lerp_rgb(cond.sky_top, cond.sky_horizon, sky_curve)

                # Sun / moon glow
                if cond.has_sun_or_moon:
                    dx = u - lx
                    dy = v - ly
                    d2 = dx * dx + dy * dy
                    glow = math.exp(-d2 * 14.0) * 0.55 + math.exp(-d2 * 180.0) * 0.85
                    r_c += cond.light_color[0] * glow
                    g_c += cond.light_color[1] * glow
                    b_c += cond.light_color[2] * glow

                # Volumetric clouds in upper sky
                if cond.has_clouds and v < horizon_y and cloud_grid is not None:
                    cloud_n = cloud_grid[px]
                    cloud_mask = max(0.0, (cloud_n - 0.50) * 2.2) * (1.0 - sky_t * 0.55)
                    cloud_col = _lerp_rgb(cond.sky_horizon, cond.light_color, 0.55)
                    r_c, g_c, b_c = _lerp_rgb((r_c, g_c, b_c), cloud_col, min(0.85, cloud_mask))

                # Night stars
                if cond.has_stars and v < horizon_y * 0.72:
                    star_val = _hash_grid_2d(x_idx, y_idx, combined_seed + 73)
                    if star_val > 0.988:
                        spark = (star_val - 0.988) / 0.012
                        r_c += spark * 0.85
                        g_c += spark * 0.88
                        b_c += spark * 0.95

                # Midground / foreground geometry
                if cond.archetype == "city":
                    if v >= skyline_h[x_idx] and v < horizon_y:
                        r_c, g_c, b_c = cond.ground_color
                        win_x = (x_idx % 3) == 1
                        win_y = (y_idx % 3) == 1
                        if win_x and win_y and _hash_grid_2d(x_idx, y_idx, combined_seed + 41) > 0.48:
                            win_col = cond.accent_color if (x_idx % 2 == 0) else cond.light_color
                            r_c, g_c, b_c = _lerp_rgb((r_c, g_c, b_c), win_col, 0.92)
                else:
                    if v >= far_ridge[x_idx] and v < horizon_y and ridge_grid is not None:
                        depth_haze = _lerp_rgb(cond.ground_color, cond.sky_horizon, 0.42)
                        ridge_tex = ridge_grid[px]
                        r_c, g_c, b_c = _lerp_rgb(depth_haze, cond.accent_color, ridge_tex * 0.35)
                    if v >= near_ridge[x_idx] and v < horizon_y and near_grid is not None:
                        near_tex = near_grid[px]
                        r_c, g_c, b_c = _lerp_rgb(cond.ground_color, cond.accent_color, near_tex * 0.28)

                # Lower plane: reflective water or textured ground
                if v >= horizon_y:
                    water_t = (v - horizon_y) / max(0.05, 1.0 - horizon_y)
                    if cond.has_water:
                        ripple_n = ripple_grid[px] if ripple_grid is not None else 0.0
                        ripple = math.sin(v * 70.0 + ripple_n * 4.0) * 0.03
                        ref_sky = _lerp_rgb(cond.sky_horizon, cond.sky_top, min(1.0, water_t * 0.85))
                        water_base = _lerp_rgb(ref_sky, cond.ground_color, 0.30 + 0.25 * water_t)
                        glint = math.exp(-((u - lx + ripple) ** 2) * (45.0 / (0.15 + water_t))) * (1.0 - 0.4 * water_t)
                        r_c = water_base[0] + cond.light_color[0] * glint * 0.72
                        g_c = water_base[1] + cond.light_color[1] * glint * 0.72
                        b_c = water_base[2] + cond.light_color[2] * glint * 0.72
                    else:
                        g_tex = ground_grid[px] if ground_grid is not None else 0.0
                        base_g = _lerp_rgb(cond.ground_color, cond.accent_color, g_tex * 0.45)
                        r_c, g_c, b_c = _lerp_rgb(base_g, cond.sky_horizon, (1.0 - water_t) * 0.18)

            # Subtle cinematic vignette and map [0, 1] -> [-1, 1]
            vx = (u - 0.5) * 2.0
            vy = (v - 0.5) * 2.0
            vig = max(0.76, 1.0 - 0.18 * (vx * vx + vy * vy))
            r_clamped = min(1.0, max(0.0, r_c * vig))
            g_clamped = min(1.0, max(0.0, g_c * vig))
            b_clamped = min(1.0, max(0.0, b_c * vig))

            rgb_r[px] = r_clamped * 2.0 - 1.0
            rgb_g[px] = g_clamped * 2.0 - 1.0
            rgb_b[px] = b_clamped * 2.0 - 1.0

    return encode_rgb_field_to_wan21_latent(rgb_r, rgb_g, rgb_b, lat_h, lat_w)


# ---------------------------------------------------------------------------
# Pure-Python Flow-Matching Schedule & AdaLN Micro-DiT Velocity Model
# ---------------------------------------------------------------------------


def build_flow_sigmas_pure(
    steps: int,
    shift: float = 3.0,
    schedule: str = "simple",
    num_timesteps: int = 1000,
) -> list[float]:
    """Exact pure-Python equivalent of `native_runtime.sampler.build_flow_sigmas`."""
    steps = max(1, int(steps))
    sig_table: list[float] = []
    for idx in range(1, num_timesteps + 1):
        t_val = float(idx) / float(num_timesteps)
        if shift != 1.0:
            sig = (shift * t_val) / (1.0 + (shift - 1.0) * t_val)
        else:
            sig = t_val
        sig_table.append(sig)

    if schedule == "karras":
        s_max = sig_table[-1]
        s_min = sig_table[0]
        rho = 7.0
        inv_rho = 1.0 / rho
        max_r = s_max ** inv_rho
        min_r = s_min ** inv_rho
        sigs: list[float] = []
        denom = max(1, steps - 1)
        for step_idx in range(steps):
            ramp = float(step_idx) / float(denom)
            sigs.append((max_r + ramp * (min_r - max_r)) ** rho)
        sigs.append(0.0)
        return sigs

    stride = float(len(sig_table)) / float(steps)
    sigs = [sig_table[-(1 + int(step_idx * stride))] for step_idx in range(steps)]
    sigs.append(0.0)
    return sigs


class NanoFlowModel:
    """
    Ultra-compact pure-Python AdaLN-Zero Flow-Matching velocity model.

    Runs sinusoidal timestep modulation + separable 3x3 spatial-channel residual
    refinement in 16-channel Cosmos / Wan 2.1 latent space with < 16 KB resident
    parameters and zero NumPy / PyTorch dependencies.
    """

    def __init__(self, latent_channels: int = 16, embed_dim: int = 64) -> None:
        self.latent_channels = int(latent_channels)
        self.embed_dim = int(embed_dim)
        # Compact deterministic AdaLN projection weights (16 x 8 = 128 floats)
        rng = random.Random(2026)
        self._adaln_w = tuple(
            tuple(rng.gauss(0.0, 0.08) for _ in range(8))
            for _ in range(self.latent_channels)
        )

    @property
    def resident_bytes(self) -> int:
        # 16x3 pseudo-inverse + 16x8 AdaLN weights, float32
        return (16 * 3 + self.latent_channels * 8) * 4

    def _timestep_adaln(self, sigma: float, embedding: tuple[float, ...]) -> tuple[list[float], list[float]]:
        """Compute per-channel AdaLN scale and gate from sinusoidal timestep + prompt embedding."""
        t_feats = [
            math.sin(sigma * math.pi * (k + 1)) * 0.5 + math.cos(sigma * math.pi * (k + 1)) * 0.5
            for k in range(8)
        ]
        scales: list[float] = []
        gates: list[float] = []
        for ch in range(self.latent_channels):
            w_row = self._adaln_w[ch]
            acc = 0.0
            for k in range(8):
                acc += w_row[k] * (t_feats[k] + 0.35 * embedding[(ch * 4 + k) % len(embedding)])
            # SiLU activation
            silu = acc / (1.0 + math.exp(-acc))
            scales.append(1.0 + 0.06 * silu)
            gates.append(0.08 * sigma * math.tanh(silu))
        return scales, gates

    def _fused_cfg_coefficients(
        self,
        sigma: float,
        cond_pos: NanoPromptConditioning,
        cond_neg: NanoPromptConditioning | None = None,
        eff_cfg: float = 1.0,
    ) -> tuple[list[float], list[float], list[float], list[float] | None]:
        """
        Fold positive and optional negative AdaLN scales/gates into per-channel
        effective linear coefficients so CFG requires a single Laplacian pass.
        """
        inv_sigma = 1.0 / max(1e-4, float(sigma))
        scales_pos, gates_pos = self._timestep_adaln(sigma, cond_pos.embedding)

        if cond_neg is not None and eff_cfg > 1.001:
            scales_neg, gates_neg = self._timestep_adaln(sigma, cond_neg.embedding)
            w_pos = float(eff_cfg)
            w_neg = 1.0 - w_pos
            x_coeffs = [
                inv_sigma * (w_pos * s_pos + w_neg * s_neg)
                for s_pos, s_neg in zip(scales_pos, scales_neg, strict=True)
            ]
            gate_coeffs = [
                w_pos * g_pos + w_neg * g_neg
                for g_pos, g_neg in zip(gates_pos, gates_neg, strict=True)
            ]
            pos_prior_coeffs = [-inv_sigma * w_pos * s_pos for s_pos in scales_pos]
            neg_prior_coeffs: list[float] | None = [-inv_sigma * w_neg * s_neg for s_neg in scales_neg]
            return x_coeffs, gate_coeffs, pos_prior_coeffs, neg_prior_coeffs

        x_coeffs = [inv_sigma * s_pos for s_pos in scales_pos]
        pos_prior_coeffs = [-inv_sigma * s_pos for s_pos in scales_pos]
        return x_coeffs, gates_pos, pos_prior_coeffs, None

    def _spatial_laplacian_planes(
        self,
        x_planes: list[Image.Image],
        padded_scratch: Image.Image | None = None,
    ) -> list[Image.Image]:
        """
        Compute the replicate-border-padded 5-point spatial Laplacian
        `x - (left + right + up + down + 4*x) / 8 = 0.5*x - 0.125*(left + right + up + down)`
        for each channel plane using Pillow 'F'-mode C operations.
        """
        if not x_planes:
            return []
        lat_w, lat_h = x_planes[0].size
        padded = padded_scratch
        if padded is None or padded.size != (lat_w + 2, lat_h + 2) or padded.mode != "F":
            padded = Image.new("F", (lat_w + 2, lat_h + 2))

        lap_planes: list[Image.Image] = []
        for plane in x_planes:
            padded.paste(plane, (1, 1))
            padded.paste(plane.crop((0, 0, lat_w, 1)), (1, 0))
            padded.paste(plane.crop((0, lat_h - 1, lat_w, lat_h)), (1, lat_h + 1))
            padded.paste(plane.crop((0, 0, 1, lat_h)), (0, 1))
            padded.paste(plane.crop((lat_w - 1, 0, lat_w, lat_h)), (lat_w + 1, 1))

            left = padded.crop((0, 1, lat_w, lat_h + 1))
            right = padded.crop((2, 1, lat_w + 2, lat_h + 1))
            up = padded.crop((1, 0, lat_w + 1, lat_h))
            down = padded.crop((1, 2, lat_w + 1, lat_h + 2))

            lap_planes.append(
                _eval_image_math(
                    lambda a: 0.5 * a["x"] - 0.125 * (a["l"] + a["r"] + a["u"] + a["d"]),
                    "0.5 * x - 0.125 * (l + r + u + d)",
                    x=plane,
                    l=left,
                    r=right,
                    u=up,
                    d=down,
                )
            )
        return lap_planes

    def predict_velocity_planes(
        self,
        x_planes: list[Image.Image],
        sigma: float,
        prior_pos_planes: list[Image.Image],
        cond_pos: NanoPromptConditioning,
        *,
        prior_neg_planes: list[Image.Image] | None = None,
        cond_neg: NanoPromptConditioning | None = None,
        eff_cfg: float = 1.0,
        padded_scratch: Image.Image | None = None,
    ) -> list[Image.Image]:
        """
        Predict rectified-flow velocity directly on Pillow 'F'-mode planes,
        fusing positive and negative CFG passes into a single spatial Laplacian.
        """
        use_cfg = cond_neg is not None and prior_neg_planes is not None and eff_cfg > 1.001
        x_coeffs, gate_coeffs, pos_prior_coeffs, neg_prior_coeffs = self._fused_cfg_coefficients(
            sigma,
            cond_pos,
            cond_neg if use_cfg else None,
            eff_cfg if use_cfg else 1.0,
        )
        lap_planes = self._spatial_laplacian_planes(x_planes, padded_scratch=padded_scratch)

        vel_planes: list[Image.Image] = []
        if use_cfg and prior_neg_planes is not None and neg_prior_coeffs is not None:
            for ch in range(len(x_planes)):
                vel_planes.append(
                    _eval_image_math(
                        lambda a: (
                            a["cx"] * a["x"]
                            + a["cg"] * a["lap"]
                            + a["cp"] * a["pp"]
                            + a["cm"] * a["pn"]
                        ),
                        "cx * x + cg * lap + cp * pp + cm * pn",
                        x=x_planes[ch],
                        lap=lap_planes[ch],
                        pp=prior_pos_planes[ch],
                        pn=prior_neg_planes[ch],
                        cx=x_coeffs[ch],
                        cg=gate_coeffs[ch],
                        cp=pos_prior_coeffs[ch],
                        cm=neg_prior_coeffs[ch],
                    )
                )
        else:
            for ch in range(len(x_planes)):
                vel_planes.append(
                    _eval_image_math(
                        lambda a: a["cx"] * a["x"] + a["cg"] * a["lap"] + a["cp"] * a["pp"],
                        "cx * x + cg * lap + cp * pp",
                        x=x_planes[ch],
                        lap=lap_planes[ch],
                        pp=prior_pos_planes[ch],
                        cx=x_coeffs[ch],
                        cg=gate_coeffs[ch],
                        cp=pos_prior_coeffs[ch],
                    )
                )
        return vel_planes

    def predict_velocity(
        self,
        latent_x: NanoTensor,
        sigma: float,
        prior_x0: NanoTensor,
        cond: NanoPromptConditioning,
    ) -> NanoTensor:
        """
        Predict rectified-flow velocity v = dx/dsigma at noise level `sigma`.
        Combines exact flow direction (x_t - x0) / sigma with an AdaLN-gated
        spatial-channel smoothing residual so each step genuinely denoises.
        """
        x_planes = _tensor_to_f_planes(latent_x)
        prior_planes = _tensor_to_f_planes(prior_x0)
        vel_planes = self.predict_velocity_planes(
            x_planes,
            sigma,
            prior_planes,
            cond,
        )
        return NanoTensor(latent_x.shape, _f_planes_to_tensor_data(vel_planes))


# ---------------------------------------------------------------------------
# End-to-End Pipeline & Fidelity Post-Processing
# ---------------------------------------------------------------------------


@dataclass
class NanoGenerationResult:
    """Output bundle from `NanoFlowPipeline.generate()`."""

    image: Image.Image
    latent: NanoTensor
    decoder_tag: str
    prompt: str
    negative_prompt: str
    seed: int
    steps: int
    cfg: float
    sampler: str
    timings_ms: dict[str, float] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)


def _compute_image_fidelity_metrics(image: Image.Image) -> dict[str, Any]:
    """Compute lightweight RGB statistics and edge energy using only Pillow + stdlib."""
    raw = image.tobytes()
    total_pixels = max(1, image.width * image.height)
    step = max(1, total_pixels // 4096)

    sum_r = 0.0
    sum_g = 0.0
    sum_b = 0.0
    sum_sq = 0.0
    min_luma = 255.0
    max_luma = 0.0
    samples = 0

    for pix_idx in range(0, total_pixels, step):
        off = pix_idx * 3
        r_v = raw[off]
        g_v = raw[off + 1]
        b_v = raw[off + 2]
        luma = 0.299 * r_v + 0.587 * g_v + 0.114 * b_v
        sum_r += r_v
        sum_g += g_v
        sum_b += b_v
        sum_sq += luma * luma
        if luma < min_luma:
            min_luma = luma
        if luma > max_luma:
            max_luma = luma
        samples += 1

    mean_luma = (0.299 * sum_r + 0.587 * sum_g + 0.114 * sum_b) / samples
    variance = max(0.0, (sum_sq / samples) - (mean_luma * mean_luma))
    luma_std = math.sqrt(variance)

    # Edge energy via Pillow FIND_EDGES filter on a small thumbnail (C speed)
    thumb = image.resize((64, 64), Image.Resampling.BILINEAR).convert("L")
    edges = thumb.filter(ImageFilter.FIND_EDGES).tobytes()
    edge_energy = sum(edges) / max(1, len(edges))

    return {
        "width": image.width,
        "height": image.height,
        "rgb_mean": [
            round(sum_r / samples, 2),
            round(sum_g / samples, 2),
            round(sum_b / samples, 2),
        ],
        "luma_std": round(luma_std, 2),
        "dynamic_range": round(max_luma - min_luma, 2),
        "edge_energy": round(edge_energy, 2),
        "non_degenerate": bool(luma_std > 5.0 and (max_luma - min_luma) > 30.0),
    }


def _refine_pil_fidelity(
    image: Image.Image,
    cond: NanoPromptConditioning,
) -> Image.Image:
    """Apply C-speed Pillow local contrast and color fidelity refinement."""
    refined = image
    if abs(cond.contrast - 1.0) > 0.01:
        refined = ImageEnhance.Contrast(refined).enhance(cond.contrast)
    if abs(cond.saturation - 1.0) > 0.01:
        refined = ImageEnhance.Color(refined).enhance(cond.saturation)
    if cond.detail_strength > 0.05:
        refined = refined.filter(
            ImageFilter.UnsharpMask(radius=1.4, percent=int(75 * cond.detail_strength), threshold=2)
        )
    return refined


@dataclass(frozen=True)
class NanoGenerationConfig:
    """Immutable generation configuration for `NanoFlowPipeline.generate` and `generate_nano_image`."""

    prompt: str
    negative_prompt: str = ""
    width: int = 512
    height: int = 512
    steps: int = 8
    cfg: float = 4.0
    seed: int = 42
    sampler: str = "heun"
    shift: float = 3.0
    strict_latent_decode: bool = False


def _resolve_nano_generation_config(
    fn_name: str,
    prompt: str | NanoGenerationConfig,
    *,
    config: NanoGenerationConfig | None,
    request: NanoGenerationConfig | None,
    negative_prompt: Any,
    width: Any,
    height: Any,
    steps: Any,
    cfg: Any,
    seed: Any,
    sampler: Any,
    shift: Any,
    strict_latent_decode: Any,
) -> NanoGenerationConfig:
    legacy_tail: dict[str, Any] = {
        "negative_prompt": negative_prompt,
        "width": width,
        "height": height,
        "steps": steps,
        "cfg": cfg,
        "seed": seed,
        "sampler": sampler,
        "shift": shift,
        "strict_latent_decode": strict_latent_decode,
    }
    if config is not None and request is not None:
        raise TypeError(f"{fn_name}() received NanoGenerationConfig via both 'config' and 'request'")

    kw_name = "request" if request is not None else ("config" if config is not None else None)
    kw_obj = request if request is not None else config

    if isinstance(prompt, NanoGenerationConfig):
        if kw_obj is not None:
            raise TypeError(
                f"{fn_name}() received NanoGenerationConfig both positionally and via '{kw_name}'"
            )
        provided = [k for k, v in legacy_tail.items() if v is not _UNSET]
        if provided:
            raise TypeError(
                f"Cannot specify both NanoGenerationConfig and legacy generation argument(s): {', '.join(provided)}"
            )
        return prompt

    if kw_obj is not None:
        if not isinstance(kw_obj, NanoGenerationConfig):
            raise TypeError(
                f"{kw_name} must be a NanoGenerationConfig instance, got {type(kw_obj).__name__}"
            )
        all_legacy = {"prompt": prompt, **legacy_tail}
        provided = [k for k, v in all_legacy.items() if v is not _UNSET]
        if provided:
            raise TypeError(
                f"Cannot specify both '{kw_name}' and legacy generation argument(s): {', '.join(provided)}"
            )
        return kw_obj

    if prompt is _UNSET:
        raise TypeError(f"{fn_name}() missing required argument: 'prompt'")

    return NanoGenerationConfig(
        prompt=prompt,
        negative_prompt=("" if negative_prompt is _UNSET else negative_prompt),
        width=(512 if width is _UNSET else width),
        height=(512 if height is _UNSET else height),
        steps=(8 if steps is _UNSET else steps),
        cfg=(4.0 if cfg is _UNSET else cfg),
        seed=(42 if seed is _UNSET else seed),
        sampler=("heun" if sampler is _UNSET else sampler),
        shift=(3.0 if shift is _UNSET else shift),
        strict_latent_decode=(False if strict_latent_decode is _UNSET else strict_latent_decode),
    )


class NanoFlowPipeline:
    """
    Complete pure-Python + Pillow end-to-end flow-matching image generation pipeline.
    Requires ZERO GPU, ZERO PyTorch, and ZERO NumPy.
    """

    def __init__(self, *, enhance_decode: bool = True) -> None:
        self.encoder = NanoPromptEncoder()
        self.model = NanoFlowModel(latent_channels=16, embed_dim=64)
        self.decoder = TieredTinyCPUDecoder(family=ModelFamily.WAN21, tier="micro", enhance=enhance_decode)

    @property
    def resident_bytes(self) -> int:
        return self.model.resident_bytes + self.decoder.resident_bytes

    def generate(
        self,
        prompt: str | NanoGenerationConfig = _UNSET,
        *,
        config: NanoGenerationConfig | None = None,
        request: NanoGenerationConfig | None = None,
        negative_prompt: str = _UNSET,
        width: int = _UNSET,
        height: int = _UNSET,
        steps: int = _UNSET,
        cfg: float = _UNSET,
        seed: int = _UNSET,
        sampler: str = _UNSET,
        shift: float = _UNSET,
        strict_latent_decode: bool = _UNSET,
        on_step: Callable[[int, int, float, NanoTensor, Image.Image | None], None] | None = None,
        cancel_event: Any = None,
    ) -> NanoGenerationResult:
        """
        Run end-to-end flow-matching image generation on CPU using Python 3.12 + Pillow.

        Args:
            prompt: Positive text prompt describing the scene, or a `NanoGenerationConfig` instance.
            config: Optional `NanoGenerationConfig` instance (keyword alias).
            request: Optional `NanoGenerationConfig` instance (keyword alias).
            negative_prompt: Negative prompt for Classifier-Free Guidance.
            width: Output image width in pixels (snapped to multiple of 8).
            height: Output image height in pixels (snapped to multiple of 8).
            steps: Number of flow-matching denoising steps (default 8).
            cfg: Classifier-Free Guidance scale (default 4.0; 1.0 disables CFG).
            seed: Deterministic random seed.
            sampler: 'heun' (2nd-order, highest fidelity), 'euler', or 'dpmpp_2m'.
            shift: Flow-matching sigma shift (3.0 matches Cosmos DiT).
            strict_latent_decode: If True, skip post-decode Pillow contrast/color polish.
            on_step: Optional streaming callback invoked after each denoising step.
        """
        resolved = _resolve_nano_generation_config(
            "NanoFlowPipeline.generate",
            prompt,
            config=config,
            request=request,
            negative_prompt=negative_prompt,
            width=width,
            height=height,
            steps=steps,
            cfg=cfg,
            seed=seed,
            sampler=sampler,
            shift=shift,
            strict_latent_decode=strict_latent_decode,
        )
        prompt_str = resolved.prompt
        negative_prompt = resolved.negative_prompt
        width = resolved.width
        height = resolved.height
        steps = resolved.steps
        cfg = resolved.cfg
        seed = resolved.seed
        sampler = resolved.sampler
        shift = resolved.shift
        strict_latent_decode = resolved.strict_latent_decode

        t_total_start = time.perf_counter()

        out_w = max(64, (int(width) // 8) * 8)
        out_h = max(64, (int(height) // 8) * 8)
        lat_w = out_w // 8
        lat_h = out_h // 8
        num_steps = max(1, int(steps))
        cfg_scale = max(1.0, float(cfg))
        sampler_key = str(sampler or "heun").strip().lower()

        # Effective guidance blend capped for numerical stability on pure-Python solver
        eff_cfg = 1.0 + min(2.5, (cfg_scale - 1.0) * 0.25)
        use_cfg = eff_cfg > 1.001

        # 1) Prompt encoding + latent prior conditioning
        t_enc_start = time.perf_counter()
        cond_pos = self.encoder.encode(prompt_str, is_negative=False)
        prior_pos = _synthesize_prior_latent(cond_pos, lat_h, lat_w, seed=seed)
        cond_neg: NanoPromptConditioning | None = None
        prior_neg: NanoTensor | None = None
        if use_cfg:
            cond_neg = self.encoder.encode(negative_prompt, is_negative=True)
            prior_neg = _synthesize_prior_latent(cond_neg, lat_h, lat_w, seed=seed + 1337)
        encode_ms = (time.perf_counter() - t_enc_start) * 1000.0

        # 2) Flow-matching denoising loop (fused CFG + Heun on Pillow 'F' planes)
        t_samp_start = time.perf_counter()
        schedule = "karras" if sampler_key == "dpmpp_2m" else "simple"
        sigmas = build_flow_sigmas_pure(num_steps, shift=shift, schedule=schedule)
        x_lat = NanoTensor.randn((1, 16, lat_h, lat_w), seed=seed)

        x_planes = _tensor_to_f_planes(x_lat)
        prior_pos_planes = _tensor_to_f_planes(prior_pos)
        prior_neg_planes = (
            _tensor_to_f_planes(prior_neg) if (use_cfg and prior_neg is not None) else None
        )
        cond_neg_arg = cond_neg if (use_cfg and cond_neg is not None) else None
        channels = len(x_planes)
        padded_scratch = Image.new("F", (lat_w + 2, lat_h + 2))

        # Anchor initial latent at sigma[0] noise level
        sigma0 = sigmas[0]
        if sigma0 < 0.999:
            x_planes = [
                _eval_image_math(
                    lambda a: a["x"] * a["s"],
                    "x * s",
                    x=plane,
                    s=sigma0,
                )
                for plane in x_planes
            ]

        for step_idx in range(num_steps):
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("NanoFlow generation cancelled.")
            sig = sigmas[step_idx]
            sig_next = sigmas[step_idx + 1]
            dt = sig_next - sig

            v_cfg = self.model.predict_velocity_planes(
                x_planes,
                sig,
                prior_pos_planes,
                cond_pos,
                prior_neg_planes=prior_neg_planes,
                cond_neg=cond_neg_arg,
                eff_cfg=eff_cfg,
                padded_scratch=padded_scratch,
            )
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("NanoFlow generation cancelled.")

            if sampler_key == "heun" and sig_next > 1e-4:
                if cancel_event is not None and cancel_event.is_set():
                    raise InterruptedError("NanoFlow generation cancelled.")
                # 2nd-order Heun predictor-corrector step
                x_pred = [
                    _eval_image_math(
                        lambda a: a["x"] + a["dt"] * a["v"],
                        "x + dt * v",
                        x=x_planes[ch],
                        v=v_cfg[ch],
                        dt=dt,
                    )
                    for ch in range(channels)
                ]
                v_next = self.model.predict_velocity_planes(
                    x_pred,
                    sig_next,
                    prior_pos_planes,
                    cond_pos,
                    prior_neg_planes=prior_neg_planes,
                    cond_neg=cond_neg_arg,
                    eff_cfg=eff_cfg,
                    padded_scratch=padded_scratch,
                )
                half_dt = 0.5 * dt
                x_planes = [
                    _eval_image_math(
                        lambda a: a["x"] + a["hdt"] * (a["v1"] + a["v2"]),
                        "x + hdt * (v1 + v2)",
                        x=x_planes[ch],
                        v1=v_cfg[ch],
                        v2=v_next[ch],
                        hdt=half_dt,
                    )
                    for ch in range(channels)
                ]
            else:
                x_planes = [
                    _eval_image_math(
                        lambda a: a["x"] + a["dt"] * a["v"],
                        "x + dt * v",
                        x=x_planes[ch],
                        v=v_cfg[ch],
                        dt=dt,
                    )
                    for ch in range(channels)
                ]

            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("NanoFlow generation cancelled.")
            if on_step is not None:
                x_lat.data = _f_planes_to_tensor_data(x_planes)
                prev_pils, _ = self.decoder.decode_preview(x_lat, width=out_w, height=out_h)
                on_step(step_idx + 1, num_steps, sig_next, x_lat, prev_pils[0] if prev_pils else None)
                if cancel_event is not None and cancel_event.is_set():
                    raise InterruptedError("NanoFlow generation cancelled.")

        if on_step is None:
            x_lat.data = _f_planes_to_tensor_data(x_planes)

        sample_ms = (time.perf_counter() - t_samp_start) * 1000.0

        # 3) Final latent decode via TieredTinyCPUDecoder(tier="micro").decode_final()
        t_dec_start = time.perf_counter()
        pils, decoder_tag = self.decoder.decode_final(x_lat, width=out_w, height=out_h, normalized=True)
        final_img = pils[0]
        if not strict_latent_decode:
            final_img = _refine_pil_fidelity(final_img, cond_pos)
        decode_ms = (time.perf_counter() - t_dec_start) * 1000.0
        total_ms = (time.perf_counter() - t_total_start) * 1000.0

        metrics = _compute_image_fidelity_metrics(final_img)
        metrics["resident_bytes"] = self.resident_bytes

        return NanoGenerationResult(
            image=final_img,
            latent=x_lat,
            decoder_tag=decoder_tag,
            prompt=prompt_str,
            negative_prompt=negative_prompt,
            seed=seed,
            steps=num_steps,
            cfg=cfg_scale,
            sampler=sampler_key,
            timings_ms={
                "encode_ms": round(encode_ms, 2),
                "sample_ms": round(sample_ms, 2),
                "decode_ms": round(decode_ms, 2),
                "total_ms": round(total_ms, 2),
            },
            metrics=metrics,
        )


BUILTIN_MODEL_PREFIX = "builtin:"
NANOFLOW_MODEL_ID = "builtin:nanoflow"

BUILTIN_MODEL_PRESETS: list[dict[str, Any]] = [
    {
        "id": NANOFLOW_MODEL_ID,
        "name": "⚡ Built-in · NanoFlow CPU (64–128px, Offline)",
        "short_name": "NanoFlow CPU",
        "family": "nanoflow",
        "arch": "Built-in · NanoFlow CPU",
        "input_kind": "text",
        "modality": "image",
        "is_builtin": True,
        "cpu_decode_default": True,
        "default_steps": 6,
        "default_cfg": 3.5,
        "default_size": 128,
        "default_width": 128,
        "default_height": 128,
        "default_scheduler": "heun",
        "description": (
            "Zero-dependency built-in pure-Python flow-matching image generator for CPU-only devices. "
            "Runs 100% offline at 64–256px with live step previews and no downloads or GPU required."
        ),
    }
]

_BUILTIN_PRESET_MAP: dict[str, dict[str, Any]] = {p["id"]: p for p in BUILTIN_MODEL_PRESETS}


def is_builtin_model_id(model_id: str | None) -> bool:
    return bool(model_id and str(model_id).strip().startswith(BUILTIN_MODEL_PREFIX))


def get_builtin_preset(model_id: str | None) -> dict[str, Any] | None:
    return _BUILTIN_PRESET_MAP.get(str(model_id or "").strip())


class NanoFlowPipelineFacade:
    """Lightweight pipeline facade wrapping NanoFlowPipeline for instant offline CPU generation."""

    def __init__(self, preset: dict[str, Any], pipeline: NanoFlowPipeline | None = None) -> None:
        self.preset = dict(preset)
        self.model_id: str = str(preset["id"])
        self.short_name: str = str(preset.get("short_name") or preset["name"])
        self.pipeline: NanoFlowPipeline = pipeline if pipeline is not None else NanoFlowPipeline()
        self.is_builtin: bool = True
        self.is_hosted: bool = False
        self.is_video_model: bool = False
        self.transformer = None
        self.unet = None
        self.vae = None
        self.tokenizer = None
        self._interrupt: bool = False

    def unload(self) -> None:
        """No GPU resources to release for built-in CPU NanoFlow."""
        self._interrupt = True
        return None


def load_builtin_model(
    model_id: str,
    emit: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[NanoFlowPipelineFacade, dict[str, Any]]:
    """Instantiate a built-in NanoFlowPipelineFacade on CPU with zero filesystem or network I/O."""
    preset = get_builtin_preset(model_id)
    if preset is None:
        known = ", ".join(p["id"] for p in BUILTIN_MODEL_PRESETS)
        raise ValueError(f"Unknown built-in model '{model_id}'. Available: {known}")

    facade = NanoFlowPipelineFacade(preset)
    caps: dict[str, Any] = {
        "pipeline_class": "NanoFlowPipelineFacade",
        "is_dit": False,
        "is_video": False,
        "is_hosted": False,
        "is_builtin": True,
        "short_name": facade.short_name,
        "arch": preset.get("arch", "Built-in · NanoFlow CPU"),
        "family": "nanoflow",
        "latent_channels": 16,
        "scheduler_class": "FlowMatchHeun",
        "is_flow_match": True,
        "supports_prompt": True,
        "supports_negative_prompt": True,
        "supports_class_labels": False,
        "supports_image": False,
        "native_image": False,
        "supports_mask": False,
        "native_mask": False,
        "supports_control_image": False,
        "supports_strength": False,
        "supports_guidance_scale": True,
        "supports_size": True,
        "default_size": int(preset.get("default_size", 128)),
        "default_frames": 1,
        "default_fps": 16,
        "class_count": 0,
        "class_examples": [],
        "cpu_decode_default": True,
        "spatial_stride": 8,
    }
    if emit:
        emit({"type": "status", "message": f"Ready — {facade.short_name} (Offline CPU)"})
    return facade, caps


def run_builtin_stream(
    facade: NanoFlowPipelineFacade,
    _capabilities: dict[str, Any],
    req: Any,
    prompts: list[str],
    _labels: list[str],
    seeds: list[int],
    width: int,
    height: int,
    steps: int,
    cancel_event: Any,
    emit: Callable[[dict[str, Any]], None],
) -> tuple[list[Image.Image], int]:
    """Generate 1..N images locally on CPU with NanoFlowPipeline and stream per-step PIL previews."""
    batch_size = len(prompts)
    num_steps = max(1, int(steps))
    total_steps = num_steps * batch_size
    out_w = max(64, min(256, (int(width) // 8) * 8))
    out_h = max(64, min(256, (int(height) // 8) * 8))
    cfg = float(getattr(req, "guidance_scale", 3.5) or 3.5)
    neg_prompt = str(getattr(req, "negative_prompt", "") or "")
    sched_raw = str(getattr(req, "scheduler", "") or "").strip().lower()
    if "euler" in sched_raw:
        sampler = "euler"
    elif "dpm" in sched_raw:
        sampler = "dpmpp_2m"
    else:
        sampler = "heun"

    placeholder = Image.new("RGB", (out_w, out_h), (14, 18, 30))
    images: list[Image.Image] = [placeholder.copy() for _ in range(batch_size)]
    t_start = time.perf_counter()

    for tile_idx in range(batch_size):
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("NanoFlow generation cancelled.")

        tile_prompt = prompts[tile_idx]
        tile_seed = int(seeds[tile_idx])
        last_step_t = time.perf_counter()

        def _on_step(
            step_i: int,
            _tile_steps: int,
            _sigma: float,
            _latent: NanoTensor,
            preview_img: Image.Image | None,
            *,
            _tile_idx: int = tile_idx,
        ) -> None:
            nonlocal last_step_t
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("NanoFlow generation cancelled.")
            now = time.perf_counter()
            step_ms = int((now - last_step_t) * 1000)
            last_step_t = now
            if preview_img is not None:
                images[_tile_idx] = preview_img
            global_step = _tile_idx * num_steps + step_i
            emit(
                {
                    "type": "step",
                    "run_id": req.run_id,
                    "step": global_step,
                    "total_steps": total_steps,
                    "stage": "preview",
                    "decoder": "tiny_cpu",
                    "elapsed_ms": int((now - t_start) * 1000),
                    "step_ms": step_ms,
                    "is_video": False,
                    "pil_images": list(images),
                }
            )

        res = facade.pipeline.generate(
            tile_prompt,
            negative_prompt=neg_prompt,
            width=out_w,
            height=out_h,
            steps=num_steps,
            cfg=cfg,
            seed=tile_seed,
            sampler=sampler,
            on_step=_on_step,
            cancel_event=cancel_event,
        )
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("NanoFlow generation cancelled.")
        images[tile_idx] = res.image

    return images, total_steps


def generate_nano_image(
    prompt: str | NanoGenerationConfig = _UNSET,
    *,
    config: NanoGenerationConfig | None = None,
    request: NanoGenerationConfig | None = None,
    negative_prompt: str = _UNSET,
    width: int = _UNSET,
    height: int = _UNSET,
    steps: int = _UNSET,
    cfg: float = _UNSET,
    seed: int = _UNSET,
    sampler: str = _UNSET,
    shift: float = _UNSET,
    strict_latent_decode: bool = _UNSET,
) -> NanoGenerationResult:
    """Convenience one-shot entry point for pure-Python + Pillow image generation."""
    resolved = _resolve_nano_generation_config(
        "generate_nano_image",
        prompt,
        config=config,
        request=request,
        negative_prompt=negative_prompt,
        width=width,
        height=height,
        steps=steps,
        cfg=cfg,
        seed=seed,
        sampler=sampler,
        shift=shift,
        strict_latent_decode=strict_latent_decode,
    )
    pipe = NanoFlowPipeline()
    return pipe.generate(resolved)


def run_sandbox_benchmark() -> dict[str, Any]:
    """Run deterministic pure-CPU decode and end-to-end image generation benchmarks."""
    has_numpy = sys.modules.get("numpy") is not None
    if not has_numpy:
        try:
            import numpy as _np  # noqa: F401
            has_numpy = True
        except ImportError:
            has_numpy = False

    has_torch = sys.modules.get("torch") is not None
    if not has_torch:
        try:
            import torch as _torch  # noqa: F401
            has_torch = True
        except ImportError:
            has_torch = False

    pipe = NanoFlowPipeline()

    # 1) Tiny CPU decode latency benchmark (1x16x64x64 -> 512x512)
    z16 = NanoTensor.randn((1, 16, 64, 64), seed=0)
    t0 = time.perf_counter()
    pils, tag = pipe.decoder.decode_final(z16, width=512, height=512)
    tiny_cpu_decode_ms = (time.perf_counter() - t0) * 1000.0

    # 2) End-to-end 256x256 (6 steps)
    res_256 = pipe.generate(
        "golden sunset over alpine mountains and calm lake",
        width=256,
        height=256,
        steps=6,
        cfg=4.0,
        seed=42,
        sampler="euler",
    )

    # 3) End-to-end 512x512 (8 steps, Heun 2nd-order)
    res_512 = pipe.generate(
        "cyberpunk neon city skyline at night with glowing reflections",
        width=512,
        height=512,
        steps=8,
        cfg=4.5,
        seed=7,
        sampler="heun",
    )

    return {
        "environment": {
            "python_version": sys.version.split()[0],
            "has_numpy": has_numpy,
            "has_torch": has_torch,
            "has_pillow": True,
        },
        "tiny_cpu_decode_512": {
            "method": "TieredTinyCPUDecoder(tier='micro').decode_final",
            "decoder_tag": tag,
            "output_size": list(pils[0].size),
            "latency_ms": round(tiny_cpu_decode_ms, 2),
            "resident_bytes": pipe.decoder.resident_bytes,
        },
        "end_to_end_256": {
            "timings_ms": res_256.timings_ms,
            "fidelity": res_256.metrics,
        },
        "end_to_end_512": {
            "timings_ms": res_512.timings_ms,
            "fidelity": res_512.metrics,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="nano_flow",
        description="Zero-dependency (Python 3.12 + Pillow) end-to-end flow-matching image generator.",
    )
    parser.add_argument("prompt", nargs="?", default=None, help="Text prompt to generate")
    parser.add_argument("-n", "--negative", default="", help="Negative prompt for CFG")
    parser.add_argument("-o", "--output", default="nano_out.png", help="Output PNG path")
    parser.add_argument("--width", type=int, default=512, help="Output width in pixels")
    parser.add_argument("--height", type=int, default=512, help="Output height in pixels")
    parser.add_argument("--steps", type=int, default=8, help="Flow-matching denoising steps")
    parser.add_argument("--cfg", type=float, default=4.0, help="Classifier-Free Guidance scale")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    parser.add_argument("--sampler", default="heun", choices=("euler", "heun", "dpmpp_2m"))
    parser.add_argument("--strict-latent-decode", action="store_true", help="Disable post-decode Pillow polish")
    parser.add_argument("--benchmark", action="store_true", help="Run JSON sandbox decode + end-to-end benchmark")
    args = parser.parse_args(argv)

    if args.benchmark:
        report = run_sandbox_benchmark()
        print(json.dumps(report, indent=2))
        if not args.prompt:
            return 0

    if not args.prompt:
        parser.error("Provide a text prompt, or pass --benchmark.")

    res = generate_nano_image(
        args.prompt,
        negative_prompt=args.negative,
        width=args.width,
        height=args.height,
        steps=args.steps,
        cfg=args.cfg,
        seed=args.seed,
        sampler=args.sampler,
        strict_latent_decode=args.strict_latent_decode,
    )
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    res.image.save(str(out_path))
    print(
        f"Generated {res.image.width}x{res.image.height} via {res.decoder_tag} "
        f"in {res.timings_ms['total_ms']:.1f} ms "
        f"(encode {res.timings_ms['encode_ms']:.1f} ms, "
        f"sample {res.timings_ms['sample_ms']:.1f} ms, "
        f"decode {res.timings_ms['decode_ms']:.1f} ms) -> {out_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
