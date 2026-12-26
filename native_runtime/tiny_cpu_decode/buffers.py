"""Device policy helpers and pure-Python/NumPy latent buffer utilities."""
from __future__ import annotations

import array
import math
import os
from pathlib import Path
import random
import statistics
import sys
from typing import Any

try:
    import numpy as np
except ImportError:  # pragma: no cover - numpy-free sandbox fallback
    np = None  # type: ignore[assignment]

try:
    from PIL import Image, ImageMath
except ImportError:  # pragma: no cover - Pillow-free stdlib fallback
    Image = None  # type: ignore[assignment]
    ImageMath = None  # type: ignore[assignment]

try:
    from domain_types import PreviewDecoder, normalize_native_latent_family
except ImportError:  # pragma: no cover - direct script execution fallback
    _repo_root = str(Path(__file__).resolve().parent.parent.parent)
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)
    from domain_types import PreviewDecoder, normalize_native_latent_family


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


def _build_gauss_luts() -> tuple[list[float], tuple[bytes, ...]]:
    """Precompute 256-entry unit-variance inverse-normal LUTs for bulk randbytes sampling."""
    dist = statistics.NormalDist()
    raw = [dist.inv_cdf((i + 0.5) / 256.0) for i in range(256)]
    rms = math.sqrt(sum(v * v for v in raw) / 256.0)
    unit = [v / rms for v in raw]
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    half_lut = [v * inv_sqrt2 for v in unit]
    unit_bytes = tuple(array.array("f", [v]).tobytes() for v in unit)
    return half_lut, unit_bytes


_GAUSS_HALF_LUT, _GAUSS_UNIT_LUT_BYTES = _build_gauss_luts()
_RANDN_CHUNK_SIZE = 65_536


def _randn_f32_array(total: int, seed: int = 0) -> array.array:
    """Generate `total` standard-normal float32 values using bulk randbytes + LUT."""
    remaining = int(total)
    out = array.array("f")
    if remaining <= 0:
        return out

    rng = random.Random(int(seed))
    if Image is not None and ImageMath is not None:
        use_lambda = hasattr(ImageMath, "lambda_eval")
        while remaining > 0:
            chunk = remaining if remaining < _RANDN_CHUNK_SIZE else _RANDN_CHUNK_SIZE
            raw_a = rng.randbytes(chunk)
            raw_b = rng.randbytes(chunk)
            img_a = Image.frombytes("L", (chunk, 1), raw_a).point(_GAUSS_HALF_LUT, mode="F")
            img_b = Image.frombytes("L", (chunk, 1), raw_b).point(_GAUSS_HALF_LUT, mode="F")
            if use_lambda:
                summed = ImageMath.lambda_eval(lambda a: a["a"] + a["b"], a=img_a, b=img_b)
            else:
                summed = ImageMath.eval("a + b", a=img_a, b=img_b)  # type: ignore[attr-defined]
            out.frombytes(summed.tobytes())
            remaining -= chunk
        return out

    lut_get = _GAUSS_UNIT_LUT_BYTES.__getitem__
    while remaining > 0:
        chunk = remaining if remaining < _RANDN_CHUNK_SIZE else _RANDN_CHUNK_SIZE
        raw = rng.randbytes(chunk)
        out.frombytes(b"".join(map(lut_get, raw)))
        remaining -= chunk
    return out


def _make_seeded_pure_latent(shape: tuple[int, ...], seed: int = 0) -> _PureLatentBuffer:
    total = 1
    for dim in shape:
        total *= int(dim)
    data = _randn_f32_array(total, seed=seed)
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
