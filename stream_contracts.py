"""Lightweight, PyTorch-free streaming dispatch contracts shared across native, external, and hosted backends."""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, fields, replace
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from PIL import Image
    from resource_guard import ResourceGuard


class _UnsetType:
    def __repr__(self) -> str:
        return "<UNSET>"


_UNSET: Any = _UnsetType()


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


def _resolve_stream_dispatch_request(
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
        provided = [k for k, v in legacy_tail.items() if v is not _UNSET]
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
        provided = [k for k, v in all_legacy.items() if v is not _UNSET]
        if provided:
            raise TypeError(
                f"Cannot specify both 'request' and legacy stream argument(s): {', '.join(provided)}"
            )
        if guard is not None and request.guard is None:
            return replace(request, guard=guard)
        return request

    all_legacy = {"facade": facade, **legacy_tail}
    missing = [k for k, v in all_legacy.items() if v is _UNSET]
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


def resolve_config_shim[T](
    fn_name: str,
    config: T | None,
    config_cls: type[T],
    legacy_args: Mapping[str, Any],
    *,
    required_fields: Sequence[str] = (),
    runtime_required: Mapping[str, Any] | None = None,
    legacy_label: str = "sampling",
    missing_qualifier: str = "required",
    allowed_fields: Sequence[str] | None = None,
) -> T:
    """Resolve a frozen config dataclass or validate/build one from legacy `_UNSET` arguments."""
    valid_names = (
        set(allowed_fields)
        if allowed_fields is not None
        else {f.name for f in fields(config_cls)}  # type: ignore[arg-type]
    )
    for key in legacy_args:
        if key not in valid_names:
            raise TypeError(f"{fn_name}() got an unexpected keyword argument {key!r}")

    if config is not None:
        if not isinstance(config, config_cls):
            raise TypeError(f"config must be a {config_cls.__name__} instance, got {type(config).__name__}")
        provided = [k for k, v in legacy_args.items() if v is not _UNSET]
        if provided:
            raise TypeError(
                f"Cannot specify both 'config' and legacy {legacy_label} argument(s): {', '.join(provided)}"
            )
        resolved = config
    else:
        missing = [k for k in required_fields if legacy_args.get(k, _UNSET) is _UNSET]
        if missing:
            raise TypeError(f"{fn_name}() missing {missing_qualifier} argument(s): {', '.join(missing)}")
        init_kwargs = {k: v for k, v in legacy_args.items() if v is not _UNSET}
        resolved = config_cls(**init_kwargs)

    if runtime_required:
        missing_runtime = [name for name, val in runtime_required.items() if val is _UNSET]
        if missing_runtime:
            raise TypeError(
                f"{fn_name}() missing required runtime argument(s): {', '.join(missing_runtime)}"
            )

    return resolved


__all__ = [
    "StreamDispatchRequest",
    "_UNSET",
    "_resolve_stream_dispatch_request",
    "resolve_config_shim",
]
