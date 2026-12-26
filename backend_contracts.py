"""Typed contracts shared across all Magic Mirror inference backends.

Uses only Python 3.12 standard library typing primitives so lightweight backends
(such as `hosted_backend`) can share contracts without importing PyTorch or
`native_runtime`.
"""
from collections.abc import Mapping
from typing import Any, NotRequired, Protocol, TypedDict, cast, runtime_checkable

from stream_contracts import (
    UNSET,
    StreamDispatchRequest,
    UnsetType,
    resolve_stream_dispatch_request,
)

# Private compatibility aliases kept outside __all__ for legacy callers.
_UNSET = UNSET
_UnsetType = UnsetType
_resolve_stream_dispatch_request = resolve_stream_dispatch_request

DEFAULT_HOSTED_WEIGHT_INSPECTION_REASON = (
    "Weight inspection requires a local PyTorch checkpoint and cannot run on a remote hosted model — "
    "download a local model via '⬇ Get Models'."
)
DEFAULT_BUILTIN_WEIGHT_INSPECTION_REASON = (
    "Weight inspection requires a local PyTorch checkpoint and is not available for the "
    "Built-in NanoFlow CPU preset — download a local model via '⬇ Get Models'."
)
DEFAULT_UNSUPPORTED_WEIGHT_INSPECTION_REASON = (
    "Weight inspection requires a local PyTorch checkpoint and is not supported by the active backend — "
    "download a local model via '⬇ Get Models'."
)

DEFAULT_HOSTED_SCULPT_REASON = (
    "Negative Sculpt and LoRA editing require a local model and cannot run on a remote hosted model — "
    "download a local model via '⬇ Get Models'."
)
DEFAULT_BUILTIN_SCULPT_REASON = (
    "Negative Sculpt and LoRA editing require a local PyTorch checkpoint and are not available for the "
    "Built-in NanoFlow CPU preset — download a local model via '⬇ Get Models'."
)
DEFAULT_UNSUPPORTED_SCULPT_REASON = (
    "Negative Sculpt and LoRA editing require a local PyTorch checkpoint and are not supported by the active backend — "
    "download a local model via '⬇ Get Models'."
)


class BackendCapabilities(TypedDict):
    """Unified capability schema returned by every inference backend loader."""

    # Required shared base keys (25)
    pipeline_class: str
    is_dit: bool
    is_video: bool
    arch: str
    family: str
    latent_channels: int
    scheduler_class: str
    is_flow_match: bool
    supports_prompt: bool
    supports_negative_prompt: bool
    supports_class_labels: bool
    supports_image: bool
    native_image: bool
    supports_mask: bool
    native_mask: bool
    supports_control_image: bool
    supports_strength: bool
    supports_guidance_scale: bool
    supports_size: bool
    default_size: int
    default_frames: int
    default_fps: int
    class_count: int
    class_examples: list[str]
    call_params: list[str]

    # Backend-specific optional keys
    model_id: NotRequired[str]
    input_kind: NotRequired[str]
    modality: NotRequired[str]
    backend: NotRequired[str]
    local_kind: NotRequired[str]
    spatial_stride: NotRequired[int]
    is_5d_latent: NotRequired[bool]
    default_width: NotRequired[int]
    default_height: NotRequired[int]
    text_encoder_path: NotRequired[str | None]
    vae_path: NotRequired[str | None]
    tae_path: NotRequired[str | None]
    vae_loaded: NotRequired[bool]
    cpu_decode_default: NotRequired[bool]
    cpu_decode_tier: NotRequired[str]
    cpu_decode_summary: NotRequired[str]
    sparse_cpu_compressed: NotRequired[bool]
    sparse_cpu_sparsity_pct: NotRequired[float]
    is_local: NotRequired[bool]
    is_hosted: NotRequired[bool]
    is_builtin: NotRequired[bool]
    supports_weight_inspection: NotRequired[bool]
    supports_sculpt: NotRequired[bool]
    weight_inspection_reason: NotRequired[str]
    sculpt_reason: NotRequired[str]
    provider: NotRequired[str]
    remote_model: NotRequired[str]
    short_name: NotRequired[str]


REQUIRED_CAPABILITY_KEYS: frozenset[str] = BackendCapabilities.__required_keys__


def _default_weight_inspection_reason(*, is_hosted: bool, is_builtin: bool) -> str:
    if is_hosted:
        return DEFAULT_HOSTED_WEIGHT_INSPECTION_REASON
    if is_builtin:
        return DEFAULT_BUILTIN_WEIGHT_INSPECTION_REASON
    return DEFAULT_UNSUPPORTED_WEIGHT_INSPECTION_REASON


def _default_sculpt_reason(*, is_hosted: bool, is_builtin: bool) -> str:
    if is_hosted:
        return DEFAULT_HOSTED_SCULPT_REASON
    if is_builtin:
        return DEFAULT_BUILTIN_SCULPT_REASON
    return DEFAULT_UNSUPPORTED_SCULPT_REASON


def _extract_caps_and_flags(
    status_or_caps: Mapping[str, Any] | None,
    *,
    pipe: Any = None,
    model_id: str | None = None,
) -> tuple[Mapping[str, Any], bool, bool]:
    caps: Mapping[str, Any] = {}
    resolved_mid = model_id
    if isinstance(status_or_caps, Mapping):
        inner = status_or_caps.get("capabilities")
        caps = inner if isinstance(inner, Mapping) else status_or_caps
        if not resolved_mid:
            raw_mid = status_or_caps.get("model_id") or caps.get("model_id")
            if isinstance(raw_mid, str):
                resolved_mid = raw_mid

    mid_norm = resolved_mid.strip().lower() if isinstance(resolved_mid, str) else ""
    is_hosted = (
        bool(caps.get("is_hosted", False))
        or bool(getattr(pipe, "is_hosted", False))
        or mid_norm.startswith("hosted:")
    )
    is_builtin = (
        bool(caps.get("is_builtin", False))
        or bool(getattr(pipe, "is_builtin", False))
        or mid_norm.startswith("builtin:")
    )
    return caps, is_hosted, is_builtin


def resolve_weight_inspection_capability(
    status_or_caps: Mapping[str, Any] | None,
    *,
    pipe: Any = None,
    model_id: str | None = None,
) -> tuple[bool, str]:
    """Resolve `(supports_weight_inspection, reason)` with safe defaults for hosted/builtin models."""
    caps, is_hosted, is_builtin = _extract_caps_and_flags(status_or_caps, pipe=pipe, model_id=model_id)
    if "supports_weight_inspection" in caps:
        supported = bool(caps["supports_weight_inspection"])
    else:
        supported = not (is_hosted or is_builtin)
    if supported:
        return True, ""
    reason = str(caps.get("weight_inspection_reason") or "").strip()
    if not reason:
        reason = _default_weight_inspection_reason(is_hosted=is_hosted, is_builtin=is_builtin)
    return False, reason


def resolve_sculpt_capability(
    status_or_caps: Mapping[str, Any] | None,
    *,
    pipe: Any = None,
    model_id: str | None = None,
) -> tuple[bool, str]:
    """Resolve `(supports_sculpt, reason)` with safe defaults for hosted/builtin models."""
    caps, is_hosted, is_builtin = _extract_caps_and_flags(status_or_caps, pipe=pipe, model_id=model_id)
    if "supports_sculpt" in caps:
        supported = bool(caps["supports_sculpt"])
    else:
        supported = not (is_hosted or is_builtin)
    if supported:
        return True, ""
    reason = str(caps.get("sculpt_reason") or "").strip()
    if not reason:
        reason = _default_sculpt_reason(is_hosted=is_hosted, is_builtin=is_builtin)
    return False, reason


def build_backend_capabilities(**overrides: Any) -> BackendCapabilities:
    """Build a normalized `BackendCapabilities` dict with canonical base defaults."""
    is_hosted = bool(overrides.get("is_hosted", False))
    is_builtin = bool(overrides.get("is_builtin", False))
    default_local_forensics = not (is_hosted or is_builtin)
    caps: dict[str, Any] = {
        "pipeline_class": "",
        "is_dit": False,
        "is_video": False,
        "arch": "",
        "family": "custom",
        "latent_channels": 4,
        "scheduler_class": "",
        "is_flow_match": False,
        "supports_prompt": True,
        "supports_negative_prompt": False,
        "supports_class_labels": False,
        "supports_image": False,
        "native_image": False,
        "supports_mask": False,
        "native_mask": False,
        "supports_control_image": False,
        "supports_strength": False,
        "supports_guidance_scale": False,
        "supports_size": True,
        "supports_weight_inspection": default_local_forensics,
        "supports_sculpt": default_local_forensics,
        "default_size": 512,
        "default_frames": 17,
        "default_fps": 16,
        "class_count": 0,
        "class_examples": [],
        "call_params": [],
    }
    caps.update(overrides)
    if not caps["supports_weight_inspection"] and not str(caps.get("weight_inspection_reason") or "").strip():
        caps["weight_inspection_reason"] = _default_weight_inspection_reason(
            is_hosted=is_hosted,
            is_builtin=is_builtin,
        )
    if not caps["supports_sculpt"] and not str(caps.get("sculpt_reason") or "").strip():
        caps["sculpt_reason"] = _default_sculpt_reason(
            is_hosted=is_hosted,
            is_builtin=is_builtin,
        )
    return cast(BackendCapabilities, caps)


@runtime_checkable
class PipelineFacade(Protocol):
    """Runtime-checkable contract satisfied by all Magic Mirror pipeline facades."""

    is_video_model: bool
    transformer: Any
    unet: Any
    vae: Any
    tokenizer: Any

    def unload(self) -> None: ...


@runtime_checkable
class LocalPipelineFacade(PipelineFacade, Protocol):
    """Sub-protocol for local pipeline facades that support prompt encoding."""

    def encode_prompt(self, prompt: str, *args: Any, **kwargs: Any) -> Any: ...


__all__ = [
    "BackendCapabilities",
    "DEFAULT_BUILTIN_SCULPT_REASON",
    "DEFAULT_BUILTIN_WEIGHT_INSPECTION_REASON",
    "DEFAULT_HOSTED_SCULPT_REASON",
    "DEFAULT_HOSTED_WEIGHT_INSPECTION_REASON",
    "DEFAULT_UNSUPPORTED_SCULPT_REASON",
    "DEFAULT_UNSUPPORTED_WEIGHT_INSPECTION_REASON",
    "LocalPipelineFacade",
    "PipelineFacade",
    "REQUIRED_CAPABILITY_KEYS",
    "StreamDispatchRequest",
    "UNSET",
    "UnsetType",
    "build_backend_capabilities",
    "resolve_sculpt_capability",
    "resolve_stream_dispatch_request",
    "resolve_weight_inspection_capability",
]
