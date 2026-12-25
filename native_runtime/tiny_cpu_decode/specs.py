"""Calibrated native latent space constants and family specifications (zero torch import)."""
from __future__ import annotations

from typing import Any

try:
    import numpy as np
except ImportError:  # pragma: no cover - numpy-free sandbox fallback
    np = None  # type: ignore[assignment]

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
    "wan21": _build_family_spec(
        16,
        8,
        4,
        WAN21_LATENT_RGB_16CH,
        WAN21_LATENT_RGB_BIAS,
        WAN21_LATENTS_MEAN,
        WAN21_LATENTS_STD,
    ),
    "wan22": _build_family_spec(
        48,
        16,
        4,
        WAN22_LATENT_RGB_48CH,
        WAN22_LATENT_RGB_BIAS,
        WAN22_LATENTS_MEAN,
        WAN22_LATENTS_STD,
    ),
}
