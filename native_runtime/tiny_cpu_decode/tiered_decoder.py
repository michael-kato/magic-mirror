"""Unified tiered CPU decoder facade (auto-selects Tier 2 INT8 TAE -> Tier 1 Micro)."""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from PIL import Image

from domain_types import ModelFamily, PreviewDecoder

from .buffers import _infer_nested_shape, _normalize_family_name
from .micro_decoder import MicroCPUColorDecoder

if TYPE_CHECKING:
    from .tae_decoder import TinyCPUTAEDecoder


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
            from .tae_decoder import load_tiny_cpu_tae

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
