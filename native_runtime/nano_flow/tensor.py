"""Zero-dependency float32 tensor, Pillow F-plane math, and Wan 2.1 latent encoding."""
from __future__ import annotations

import array
from collections.abc import Callable
import random
import sys
from typing import Any

from PIL import Image, ImageMath

from ..tiny_cpu_decode import (
    WAN21_LATENT_RGB_16CH,
    WAN21_LATENT_RGB_BIAS,
)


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
    pkg = sys.modules.get("native_runtime.nano_flow")
    use_lambda = getattr(pkg, "_HAS_IMAGEMATH_LAMBDA_EVAL", _HAS_IMAGEMATH_LAMBDA_EVAL) if pkg is not None else _HAS_IMAGEMATH_LAMBDA_EVAL
    if use_lambda:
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


def _tensor_to_f_strip(tensor: NanoTensor) -> Image.Image:
    """Pack a (1, C, H, W) float32 NanoTensor into one (W, C * H) Pillow 'F'-mode strip."""
    _, channels, lat_h, lat_w = tensor.shape
    return Image.frombytes("F", (lat_w, channels * lat_h), tensor.data.tobytes())


def _f_strip_to_tensor_data(strip: Image.Image) -> array.array:
    """Unpack a (W, C * H) Pillow 'F'-mode strip into a contiguous float32 array('f')."""
    out = array.array("f")
    out.frombytes(strip.tobytes())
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


