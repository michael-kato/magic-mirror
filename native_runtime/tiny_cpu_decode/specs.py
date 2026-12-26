"""Calibrated native latent space constants and family specifications (zero torch import)."""
from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

try:
    import numpy as np
except ImportError:  # pragma: no cover - numpy-free sandbox fallback
    np = None  # type: ignore[assignment]

try:
    from domain_types import ModelFamily
except ImportError:  # pragma: no cover - direct script execution fallback
    _repo_root = str(Path(__file__).resolve().parent.parent.parent)
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)
    from domain_types import ModelFamily

try:
    from ..latent_tables import (
        WAN21_LATENT_RGB_16CH,
        WAN21_LATENT_RGB_BIAS,
        WAN21_LATENTS_MEAN,
        WAN21_LATENTS_STD,
        WAN22_LATENT_RGB_48CH,
        WAN22_LATENT_RGB_BIAS,
        WAN22_LATENTS_MEAN,
        WAN22_LATENTS_STD,
    )
except ImportError:  # pragma: no cover - direct script execution fallback
    from native_runtime.latent_tables import (
        WAN21_LATENT_RGB_16CH,
        WAN21_LATENT_RGB_BIAS,
        WAN21_LATENTS_MEAN,
        WAN21_LATENTS_STD,
        WAN22_LATENT_RGB_48CH,
        WAN22_LATENT_RGB_BIAS,
        WAN22_LATENTS_MEAN,
        WAN22_LATENTS_STD,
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
