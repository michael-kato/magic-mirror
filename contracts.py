"""Shared TypedDict contracts for Magic Mirror core payloads.

Centralizes zero-runtime-overhead schemas for streaming events, backend
capabilities, local model/asset discovery bundles, and generation request
kwargs so producers and consumers share one self-documenting definition.
"""
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Literal, NotRequired, Required, TypedDict

if TYPE_CHECKING:
    from PIL import Image


# ---------------------------------------------------------------------------
# Streaming Events
# ---------------------------------------------------------------------------


class RunStartEvent(TypedDict):
    type: Literal["run_start"]
    run_id: str
    prompt: str
    grid: int
    batch_size: int
    total_steps: int
    width: int
    height: int
    is_video: bool
    num_frames: int
    fps: int
    seeds: list[int]
    labels: list[str]
    model_id: str | None
    decoder: str
    stage: str


class StepEvent(TypedDict):
    type: Literal["step"]
    run_id: str
    step: int | float
    total_steps: int
    stage: str
    decoder: str
    elapsed_ms: int
    step_ms: int
    is_video: bool
    pil_images: NotRequired[list["Image.Image"]]
    pil_videos: NotRequired[list[list["Image.Image"]]]
    fps: NotRequired[int]


class RunCompleteEvent(TypedDict):
    type: Literal["run_complete"]
    run_id: str
    total_steps: int
    elapsed_ms: int
    seeds: list[int]
    labels: list[str]
    stage: str
    is_video: bool
    fps: int
    token_maps: NotRequired[list[dict[str, Any]]]


class CancelledEvent(TypedDict):
    type: Literal["cancelled"]
    run_id: str
    elapsed_ms: int


class ErrorEvent(TypedDict):
    type: Literal["error"]
    run_id: str
    message: str


class StatusEvent(TypedDict):
    type: Literal["status"]
    message: str
    status: NotRequired[dict[str, Any]]


StreamEvent = (
    RunStartEvent
    | StepEvent
    | RunCompleteEvent
    | CancelledEvent
    | ErrorEvent
    | StatusEvent
)

StreamEmitter = Callable[[StreamEvent], None]


# ---------------------------------------------------------------------------
# Backend Capabilities
# ---------------------------------------------------------------------------


class BackendCapabilities(TypedDict):
    # Unified keys emitted by all three backend loaders (native, external, Diffusers)
    pipeline_class: str
    is_dit: bool
    is_video: bool
    is_flow_match: bool
    arch: str
    family: str
    modality: Literal["image", "video"]
    spatial_stride: int
    latent_channels: int
    scheduler_class: str
    supports_prompt: bool
    supports_negative_prompt: bool
    supports_image: bool
    supports_mask: bool
    supports_strength: bool
    supports_guidance_scale: bool
    supports_size: bool
    default_size: int
    default_frames: int
    default_fps: int
    class_count: int
    class_examples: list[str]
    call_params: list[str]

    # Backend-specific optional metadata
    model_id: NotRequired[str]
    input_kind: NotRequired[str]
    backend: NotRequired[str]
    local_kind: NotRequired[str]
    is_local: NotRequired[bool]
    is_5d_latent: NotRequired[bool]
    supports_class_labels: NotRequired[bool]
    native_image: NotRequired[bool]
    native_mask: NotRequired[bool]
    supports_control_image: NotRequired[bool]
    default_width: NotRequired[int]
    default_height: NotRequired[int]
    text_encoder_path: NotRequired[str | None]
    vae_path: NotRequired[str | None]
    tae_path: NotRequired[str | None]


# ---------------------------------------------------------------------------
# Local Asset Discovery
# ---------------------------------------------------------------------------


class LocalAuxAsset(TypedDict):
    name: str
    path: str


class LocalModelMetadata(TypedDict):
    id: str
    name: str
    family: str
    native_supported: bool
    local_kind: str
    input_kind: str
    modality: Literal["image", "video"]
    clip_type: str
    default_text_encoder: str | None
    default_vae: str | None
    default_steps: int
    default_cfg: float
    default_size: int
    default_teacache: bool
    default_negative_prompt: str
    default_scheduler: str
    size_gb: float
    notes: str

    # Family-specific optional defaults
    spatial_stride: NotRequired[int]
    default_width: NotRequired[int]
    default_height: NotRequired[int]
    default_frames: NotRequired[int]
    default_fps: NotRequired[int]
    default_cfg_cutoff: NotRequired[float]
    arch: NotRequired[str]


class LocalAssetsBundle(TypedDict):
    models: list[LocalModelMetadata]
    text_encoders: list[LocalAuxAsset]
    vaes: list[LocalAuxAsset]
    native_runtime: NotRequired[bool]


# ---------------------------------------------------------------------------
# Generation Request Kwargs (aligned with engine.GenerateRequest)
# ---------------------------------------------------------------------------


class GenerateRequestKwargs(TypedDict, total=False):
    run_id: Required[str]
    prompt: str
    negative_prompt: str
    class_labels: str
    input_image_pil: "Image.Image | None"
    mask_image_pil: "Image.Image | None"
    control_image_pil: "Image.Image | None"
    strength: float
    controlnet_conditioning_scale: float
    grid: int
    steps: int
    guidance_scale: float
    width: int
    height: int
    num_frames: int
    fps: int
    seed: int
    preview_decoder: str
    preview_stage: str
    scheduler: str
    variation_mode: str
    model_id: str | None
    text_encoder_path: str | None
    vae_path: str | None
    offload_mode: str
    step_delay_ms: int
    capture_spatial_attn: bool
    bypass_sculptor: bool
    extra_kwargs: dict[str, Any]
    half_step_cfg: bool
    teacache: bool
    liteca_mode: str
    crisp_stages: bool


__all__ = [
    "BackendCapabilities",
    "CancelledEvent",
    "ErrorEvent",
    "GenerateRequestKwargs",
    "LocalAssetsBundle",
    "LocalAuxAsset",
    "LocalModelMetadata",
    "RunCompleteEvent",
    "RunStartEvent",
    "StatusEvent",
    "StepEvent",
    "StreamEmitter",
    "StreamEvent",
]
