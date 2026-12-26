"""Lightweight, PyTorch-free streaming request, event, and dispatch contracts shared across all backends."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

from domain_types import PreviewDecoder

if TYPE_CHECKING:
    from PIL import Image
    from resource_guard import ResourceGuard


class UnsetType:
    def __repr__(self) -> str:
        return "<UNSET>"


UNSET: Any = UnsetType()


@dataclass
class GenerateRequest:
    run_id: str
    prompt: str = ""
    negative_prompt: str = ""
    class_labels: str = ""  # Class name(s) or ID(s) for class-conditional DiTs (e.g. "volcano" or "281, 980")
    input_image_pil: Any = None  # Direct PIL image for desktop GUI
    mask_image_pil: Any = None  # Direct PIL mask image for desktop GUI
    control_image_pil: Any = None  # Direct PIL control image for desktop GUI
    strength: float = 0.75
    controlnet_conditioning_scale: float = 0.8
    grid: int = 1  # 1 (1x1), 2 (2x2), or 3 (3x3)
    steps: int = 20
    guidance_scale: float = 7.5
    width: int = 512
    height: int = 512
    num_frames: int = 17
    fps: int = 16
    is_video: bool = False
    seed: int = -1
    preview_decoder: str = PreviewDecoder.TAESD  # "taesd" | "latent_rgb" | "vae" | "tiny_cpu"
    preview_stage: str = "x0"  # "x0" (predicted clean) | "xt" (noisy latent)
    scheduler: str = "default"
    variation_mode: str = "seeds"  # "seeds" | "lenses"
    model_id: str | None = None
    text_encoder_path: str | None = None
    vae_path: str | None = None
    offload_mode: str = "auto"  # "auto" | "gpu" | "model_cpu" | "sequential_cpu"
    step_delay_ms: int = 0
    capture_spatial_attn: bool = False  # Capture DAAM-style spatial token attention maps
    bypass_sculptor: bool = False  # Temporarily disable NegativeLoRASculptor for A/B comparison
    extra_kwargs: dict[str, Any] = field(default_factory=dict)
    half_step_cfg: bool = True
    teacache: bool = False
    liteca_mode: str = "balanced"  # "off" | "balanced" | "fast" (only active when teacache=True)
    crisp_stages: bool = True
    allow_online: bool = False


@dataclass(frozen=True)
class StreamRunMetadata:
    """Immutable metadata describing the start of a streaming generation run."""

    display_prompt: str
    grid: int
    batch_size: int
    total_steps: int
    width: int
    height: int
    is_video: bool
    seeds: list[int]
    labels: list[str]
    num_frames: int | None = None


@dataclass(frozen=True)
class StreamStepEvent:
    """Immutable payload fields for an intermediate or final streaming step event."""

    run_id: str
    step: int
    total_steps: int
    stage: str
    decoder: str
    elapsed_ms: int
    step_ms: int
    is_video: bool
    media: Any
    fps: int | None = None


@dataclass(frozen=True)
class StreamRunResult:
    """Immutable summary of a completed streaming generation run."""

    is_video: bool
    media: Any
    total_steps: int
    elapsed_ms: int
    step_ms: int
    seeds: list[int]
    labels: list[str]
    stage: str
    token_maps: list[dict[str, Any]] | None = None
    decoder: str = "vae"


@dataclass(frozen=True)
class StreamDispatchRequest:
    """Immutable bundle of the shared stream dispatch arguments for native, external, and hosted backends."""

    facade: Any
    caps: dict[str, Any]
    req: Any
    prompts: list[str]
    labels: list[str]
    seeds: list[int]
    width: int
    height: int
    input_pil: Image.Image | None
    mask_pil: Image.Image | None
    cancel_event: Any
    emit: Callable[[dict[str, Any]], None]
    guard: ResourceGuard | None = None


def resolve_stream_dispatch_request(
    fn_name: str,
    facade: Any,
    caps: Any,
    req: Any,
    prompts: Any,
    labels: Any,
    seeds: Any,
    width: Any,
    height: Any,
    input_pil: Any,
    mask_pil: Any,
    cancel_event: Any,
    emit: Any,
    request: StreamDispatchRequest | None,
    *,
    include_input: bool = True,
    include_mask: bool = True,
    caps_name: str = "caps",
    labels_name: str = "labels",
    guard: ResourceGuard | None = None,
) -> StreamDispatchRequest:
    legacy_tail: dict[str, Any] = {
        caps_name: caps,
        "req": req,
        "prompts": prompts,
        labels_name: labels,
        "seeds": seeds,
        "width": width,
        "height": height,
        "cancel_event": cancel_event,
        "emit": emit,
    }
    if include_input:
        legacy_tail["input_pil"] = input_pil
    if include_mask:
        legacy_tail["mask_pil"] = mask_pil

    if isinstance(facade, StreamDispatchRequest):
        if request is not None:
            raise TypeError(
                f"{fn_name}() received StreamDispatchRequest both positionally and via 'request'"
            )
        provided = [k for k, v in legacy_tail.items() if v is not UNSET]
        if provided:
            raise TypeError(
                f"Cannot specify both StreamDispatchRequest and legacy stream argument(s): {', '.join(provided)}"
            )
        if guard is not None and facade.guard is None:
            return replace(facade, guard=guard)
        return facade

    if request is not None:
        if not isinstance(request, StreamDispatchRequest):
            raise TypeError(f"request must be a StreamDispatchRequest instance, got {type(request).__name__}")
        all_legacy = {"facade": facade, **legacy_tail}
        provided = [k for k, v in all_legacy.items() if v is not UNSET]
        if provided:
            raise TypeError(
                f"Cannot specify both 'request' and legacy stream argument(s): {', '.join(provided)}"
            )
        if guard is not None and request.guard is None:
            return replace(request, guard=guard)
        return request

    all_legacy = {"facade": facade, **legacy_tail}
    missing = [k for k, v in all_legacy.items() if v is UNSET]
    if missing:
        raise TypeError(f"{fn_name}() missing required argument(s): {', '.join(missing)}")
    return StreamDispatchRequest(
        facade=facade,
        caps=caps,
        req=req,
        prompts=prompts,
        labels=labels,
        seeds=seeds,
        width=width,
        height=height,
        input_pil=(input_pil if include_input else None),
        mask_pil=(mask_pil if include_mask else None),
        cancel_event=cancel_event,
        emit=emit,
        guard=guard,
    )


# Private compatibility aliases kept outside __all__ for legacy callers.
_UnsetType = UnsetType
_UNSET = UNSET
_resolve_stream_dispatch_request = resolve_stream_dispatch_request

__all__ = [
    "GenerateRequest",
    "StreamDispatchRequest",
    "StreamRunMetadata",
    "StreamRunResult",
    "StreamStepEvent",
    "UNSET",
    "UnsetType",
    "resolve_stream_dispatch_request",
]
