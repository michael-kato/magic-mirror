"""
Authoritative stdlib-only domain vocabularies for Magic Mirror.

Centralizes the four core string vocabularies as Python 3.12 ``enum.StrEnum``
types so LLM agents, human engineers, and runtime modules share a single source
of truth with zero third-party dependencies (safe for CPU-only / PyTorch-less /
NumPy-less sandboxes such as ``native_runtime/tiny_cpu_decode.py`` and
``native_runtime/nano_flow.py``).

Because ``StrEnum`` subclasses ``str``, every member is wire-compatible with
raw strings in JSON payloads, saved presets, Qt signal arguments, dict lookups,
and legacy callers passing plain string literals.

Vocabularies defined here:
  - ``PreflightAction``: ResourceGuard admission check actions.
    (Distinct from UI tab IDs in ``tabs.common.WorkspaceTabId`` and error
    recovery operation keys in ``error_recovery.RecoveryOperation``.)
  - ``ModelFamily``: Canonical diffusion model family identifiers plus central
    alias normalization helpers (``normalize_model_family`` and
    ``normalize_native_latent_family``).
  - ``PreviewDecoder``: Requested preview decoder modes and emitted step-event
    decoder tags, with explicit request-to-emitted mapping documentation.
  - ``StreamEventType``: Live generation streaming event type discriminators.
"""
from __future__ import annotations

from enum import StrEnum
from typing import Final, Literal


class PreflightAction(StrEnum):
    """Actions accepted by ``resource_guard.SystemResourceGuard.check_preflight``."""

    LOAD_MODEL = "load_model"
    IMAGE_GEN = "image_gen"
    VIDEO_GEN = "video_gen"
    SCAN_3D = "scan_3d"
    RESOLVE_SNIPPETS = "resolve_snippets"
    REBUILD_LORA = "rebuild_lora"


class ModelFamily(StrEnum):
    """Canonical diffusion model family identifiers across engine, forensics, and native runtime."""

    WAN = "wan"
    WAN21 = "wan21"
    WAN22 = "wan22"
    WAN22_VIDEO = "wan22_video"
    COSMOS_IMAGE = "cosmos_image"
    ANIMA = "anima"
    SDXL = "sdxl"
    FLUX = "flux"
    DIT = "dit"
    KREA2 = "krea2"
    PIXART = "pixart"
    SANA = "sana"
    SD3 = "sd3"
    HOSTED = "hosted"
    AURAFLOW = "auraflow"
    HUNYUAN = "hunyuan"
    LUMINA = "lumina"
    SD15 = "sd15"
    CUSTOM = "custom"


class PreviewDecoder(StrEnum):
    """
    Preview decoder modes requested by callers and decoder tags emitted in step events.

    Request modes (valid for ``GenerateRequest.preview_decoder`` and UI combo boxes):
      - ``TAESD`` (``"taesd"``): Fast learned tiny autoencoder preview.
      - ``LATENT_RGB`` (``"latent_rgb"``): Zero-overhead linear RGB projection of latents.
      - ``VAE`` (``"vae"``): Full exact VAE decode.
      - ``TINY_CPU`` (``"tiny_cpu"``): Tiered CPU-only latent decoder (no GPU / no full VAE).

    Emitted decoder tags (reported in ``step`` stream events and crisp-stage labels):
      - ``TAEW21`` (``"taew21"``): Emitted by native Cosmos / Wan 2.1 backends
        (``native_runtime/backend.py``, ``native_runtime/consistent_char.py``) when
        the caller requested ``PreviewDecoder.TAESD`` and a Wan 2.1 TAE weight is loaded.
      - ``TAE`` (``"tae"``): Emitted by ``native_runtime/sampler.py`` crisp-stage labels
        and used as the Tier 2 name in ``native_runtime/tiny_cpu_decode.py``.
    """

    # Request modes
    TAESD = "taesd"
    LATENT_RGB = "latent_rgb"
    VAE = "vae"
    TINY_CPU = "tiny_cpu"

    # Emitted decoder tags
    TAE = "tae"
    TAEW21 = "taew21"


class StreamEventType(StrEnum):
    """Event ``"type"`` discriminators emitted by generation/loading streams and handled by UI tabs."""

    RUN_START = "run_start"
    RUN_COMPLETE = "run_complete"
    STEP = "step"
    STATUS = "status"
    CANCELLED = "cancelled"
    ERROR = "error"


# ---------------------------------------------------------------------------
# Family Groupings & Central Alias Normalization
# ---------------------------------------------------------------------------

WAN_FAMILIES: Final[frozenset[ModelFamily]] = frozenset(
    {
        ModelFamily.WAN,
        ModelFamily.WAN21,
        ModelFamily.WAN22,
        ModelFamily.WAN22_VIDEO,
    }
)

COSMOS_ANIMA_FAMILIES: Final[frozenset[ModelFamily]] = frozenset(
    {
        ModelFamily.COSMOS_IMAGE,
        ModelFamily.ANIMA,
    }
)

#: Maps the 13 ad-hoc native latent family aliases (previously in
#: ``native_runtime/tiny_cpu_decode.py``) to canonical Wan 2.1 (16-ch) or
#: Wan 2.2 (48-ch) ``ModelFamily`` members.
NATIVE_LATENT_FAMILY_ALIASES: Final[dict[str, ModelFamily]] = {
    "wan21": ModelFamily.WAN21,
    "wan2.1": ModelFamily.WAN21,
    "cosmos": ModelFamily.WAN21,
    "cosmos_image": ModelFamily.WAN21,
    "qwen": ModelFamily.WAN21,
    "16": ModelFamily.WAN21,
    "16ch": ModelFamily.WAN21,
    "wan22": ModelFamily.WAN22,
    "wan2.2": ModelFamily.WAN22,
    "wan22_video": ModelFamily.WAN22,
    "ti2v": ModelFamily.WAN22,
    "48": ModelFamily.WAN22,
    "48ch": ModelFamily.WAN22,
}

#: General alias table for model family strings and shorthand hints.
MODEL_FAMILY_ALIASES: Final[dict[str, ModelFamily]] = {
    **{member.value: member for member in ModelFamily},
    "wan2.1": ModelFamily.WAN21,
    "wan2_1": ModelFamily.WAN21,
    "wan_2_1": ModelFamily.WAN21,
    "wan2.2": ModelFamily.WAN22,
    "wan2_2": ModelFamily.WAN22,
    "wan_2_2": ModelFamily.WAN22,
    "wan22_t2v": ModelFamily.WAN22_VIDEO,
    "wan_t2v": ModelFamily.WAN,
    "cosmos": ModelFamily.COSMOS_IMAGE,
    "cosmos_predict": ModelFamily.COSMOS_IMAGE,
    "cosmos_predict2": ModelFamily.COSMOS_IMAGE,
    "cosmos2": ModelFamily.COSMOS_IMAGE,
    "krea": ModelFamily.KREA2,
    "sd1.5": ModelFamily.SD15,
    "sd_1_5": ModelFamily.SD15,
    "sd1": ModelFamily.SD15,
    "sd_xl": ModelFamily.SDXL,
    "flux1": ModelFamily.FLUX,
    "flux.1": ModelFamily.FLUX,
    "sd3.5": ModelFamily.SD3,
    "sd35": ModelFamily.SD3,
}

# Ordered substring matchers used when an arbitrary hint or checkpoint label is passed
# to ``normalize_model_family`` (replaces duplicated branches in ``model_forensics.py``
# and ``prompt_probe.py``).
_MODEL_FAMILY_SUBSTRINGS: Final[tuple[tuple[str, ModelFamily], ...]] = (
    ("cosmos_image", ModelFamily.COSMOS_IMAGE),
    ("anima", ModelFamily.ANIMA),
    ("cosmos", ModelFamily.COSMOS_IMAGE),
    ("wan22_video", ModelFamily.WAN22_VIDEO),
    ("wan22", ModelFamily.WAN22),
    ("wan2.2", ModelFamily.WAN22),
    ("wan21", ModelFamily.WAN21),
    ("wan2.1", ModelFamily.WAN21),
    ("wan", ModelFamily.WAN),
    ("krea", ModelFamily.KREA2),
    ("sdxl", ModelFamily.SDXL),
    ("flux", ModelFamily.FLUX),
    ("pixart", ModelFamily.PIXART),
    ("sana", ModelFamily.SANA),
    ("sd3", ModelFamily.SD3),
    ("auraflow", ModelFamily.AURAFLOW),
    ("hunyuan", ModelFamily.HUNYUAN),
    ("lumina", ModelFamily.LUMINA),
    ("sd15", ModelFamily.SD15),
    ("hosted", ModelFamily.HOSTED),
)

#: Request modes accepted by ``GenerateRequest.preview_decoder`` and UI decoder selectors.
PREVIEW_DECODER_REQUEST_MODES: Final[frozenset[PreviewDecoder]] = frozenset(
    {
        PreviewDecoder.TAESD,
        PreviewDecoder.LATENT_RGB,
        PreviewDecoder.VAE,
        PreviewDecoder.TINY_CPU,
    }
)

#: Documents how each requested ``PreviewDecoder`` mode maps to emitted decoder tags.
PREVIEW_DECODER_REQUEST_TO_EMITTED: Final[dict[PreviewDecoder, tuple[PreviewDecoder, ...]]] = {
    PreviewDecoder.TAESD: (PreviewDecoder.TAESD, PreviewDecoder.TAEW21, PreviewDecoder.TAE),
    PreviewDecoder.LATENT_RGB: (PreviewDecoder.LATENT_RGB,),
    PreviewDecoder.VAE: (PreviewDecoder.VAE,),
    PreviewDecoder.TINY_CPU: (PreviewDecoder.TINY_CPU, PreviewDecoder.TAE),
}


def normalize_native_latent_family(family: str | None) -> ModelFamily | Literal["auto"]:
    """
    Normalize a native CPU latent decoder family or alias to ``"auto"``,
    ``ModelFamily.WAN21`` (16-ch), or ``ModelFamily.WAN22`` (48-ch).

    Raises ``ValueError`` if ``family`` is not a recognized native latent family.
    """
    raw = str(family or "auto").strip().lower()
    if raw in ("auto", ""):
        return "auto"
    resolved = NATIVE_LATENT_FAMILY_ALIASES.get(raw)
    if resolved is not None:
        return resolved
    raise ValueError(
        f"Unsupported native latent family: {family!r} "
        f"(expected 'auto', {ModelFamily.WAN21.value!r}, or {ModelFamily.WAN22.value!r})"
    )


def normalize_model_family(
    family: str | None,
    *,
    default: ModelFamily = ModelFamily.CUSTOM,
) -> ModelFamily:
    """
    Normalize a canonical model family name, alias, or hint string into a
    ``ModelFamily`` enum member. Falls back to ``default`` if unrecognized.
    """
    raw = str(family or "").strip().lower()
    if not raw:
        return default
    exact = MODEL_FAMILY_ALIASES.get(raw)
    if exact is not None:
        return exact
    for needle, member in _MODEL_FAMILY_SUBSTRINGS:
        if needle in raw:
            return member
    return default


__all__ = [
    "COSMOS_ANIMA_FAMILIES",
    "MODEL_FAMILY_ALIASES",
    "ModelFamily",
    "NATIVE_LATENT_FAMILY_ALIASES",
    "PREVIEW_DECODER_REQUEST_MODES",
    "PREVIEW_DECODER_REQUEST_TO_EMITTED",
    "PreflightAction",
    "PreviewDecoder",
    "StreamEventType",
    "WAN_FAMILIES",
    "normalize_model_family",
    "normalize_native_latent_family",
]
