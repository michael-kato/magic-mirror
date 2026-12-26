"""
Self-contained, ultra-small CPU latent decoder subpackage for GPU-less devices.

Supports Magic Mirror's native runtime latent spaces:
  - Cosmos Image / Wan 2.1 (16-channel, 8x spatial, 4x temporal)
  - Wan 2.2 TI2V-5B Video  (48-channel, 16x spatial, 4x temporal)

Two-tier architecture:
  - Tier 1 (`MicroCPUColorDecoder`): Pure NumPy/Python + Pillow, ZERO PyTorch required,
    < 4 KB static calibrated projection weights, sub-20 ms on CPU.
  - Tier 2 (`TinyCPUTAEDecoder`): CPU-optimized INT8-weight TAEW2.1 neural decoder
    (~10 MB resident RAM) with overlap-feathered spatial tiling (lazy torch import).

CLI usage:
    python -m native_runtime.tiny_cpu_decode latent.npy -o out.png
"""
from __future__ import annotations

from typing import Any

from .buffers import (
    _PureLatentBuffer as _PureLatentBuffer,
    _compute_target_size as _compute_target_size,
    _make_seeded_pure_latent as _make_seeded_pure_latent,
    _normalize_family_name as _normalize_family_name,
    _randn_f32_array as _randn_f32_array,
    _to_numpy_f32 as _to_numpy_f32,
    _to_pure_f32 as _to_pure_f32,
    env_cpu_decode_enabled,
    should_use_tiny_cpu_decode,
)
from .micro_decoder import MicroCPUColorDecoder
from .specs import (
    WAN21_LATENT_RGB_16CH,
    WAN21_LATENT_RGB_BIAS,
    WAN21_LATENTS_MEAN,
    WAN21_LATENTS_STD,
    WAN22_LATENT_RGB_48CH,
    WAN22_LATENT_RGB_BIAS,
    WAN22_LATENTS_MEAN,
    WAN22_LATENTS_STD,
    _FAMILY_SPECS as _FAMILY_SPECS,
)
from .tiered_decoder import TieredTinyCPUDecoder

_TAE_EXPORTS = frozenset(
    {
        "TinyCPUTAEDecoder",
        "load_tiny_cpu_tae",
        "_pick_cpu_compute_dtype",
        "_build_int8_conv2d_cls",
        "_quantize_tae_convs_inplace",
        "_make_tile_feather_1d",
    }
)

_CLI_EXPORTS = frozenset(
    {
        "main",
        "_load_npy_pure",
        "_load_latent_file",
        "_save_video_gif",
    }
)


def __getattr__(name: str) -> Any:
    if name in _TAE_EXPORTS:
        from . import tae_decoder

        return getattr(tae_decoder, name)
    if name in _CLI_EXPORTS:
        from . import cli

        return getattr(cli, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "WAN21_LATENT_RGB_16CH",
    "WAN21_LATENT_RGB_BIAS",
    "WAN21_LATENTS_MEAN",
    "WAN21_LATENTS_STD",
    "WAN22_LATENT_RGB_48CH",
    "WAN22_LATENT_RGB_BIAS",
    "WAN22_LATENTS_MEAN",
    "WAN22_LATENTS_STD",
    "MicroCPUColorDecoder",
    "TieredTinyCPUDecoder",
    "TinyCPUTAEDecoder",
    "env_cpu_decode_enabled",
    "load_tiny_cpu_tae",
    "main",
    "should_use_tiny_cpu_decode",
]
