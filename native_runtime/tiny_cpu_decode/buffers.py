"""Device policy helpers and pure-Python/NumPy latent buffer utilities."""
from __future__ import annotations

import array
import os
from pathlib import Path
import random
import sys
from typing import Any

try:
    import numpy as np
except ImportError:  # pragma: no cover - numpy-free sandbox fallback
    np = None  # type: ignore[assignment]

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
