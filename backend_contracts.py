"""Typed contracts shared across all Magic Mirror inference backends.

Uses only Python 3.12 standard library typing primitives so lightweight backends
(such as `hosted_backend`) can share contracts without importing PyTorch or
`native_runtime`.
"""
from typing import Any, NotRequired, Protocol, TypedDict, cast, runtime_checkable

from stream_contracts import (
    StreamDispatchRequest,
    _UNSET,
    _UnsetType,
    _resolve_stream_dispatch_request,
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

    # Backend-specific optional keys (21)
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
    is_local: NotRequired[bool]
    is_hosted: NotRequired[bool]
    is_builtin: NotRequired[bool]
    supports_sculpt: NotRequired[bool]
    provider: NotRequired[str]
    remote_model: NotRequired[str]
    short_name: NotRequired[str]


REQUIRED_CAPABILITY_KEYS: frozenset[str] = BackendCapabilities.__required_keys__


def build_backend_capabilities(**overrides: Any) -> BackendCapabilities:
    """Build a normalized `BackendCapabilities` dict with canonical base defaults."""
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
        "default_size": 512,
        "default_frames": 17,
        "default_fps": 16,
        "class_count": 0,
        "class_examples": [],
        "call_params": [],
    }
    caps.update(overrides)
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
    "LocalPipelineFacade",
    "PipelineFacade",
    "REQUIRED_CAPABILITY_KEYS",
    "StreamDispatchRequest",
    "_UNSET",
    "_UnsetType",
    "_resolve_stream_dispatch_request",
    "build_backend_capabilities",
]
