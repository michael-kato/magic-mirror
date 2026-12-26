"""Internal domain modules backing the `engine.py` facade."""

from __future__ import annotations

import importlib
from typing import Any

__all__ = [
    "GenerateRequest",
    "StreamRunMetadata",
    "StreamStepEvent",
    "StreamRunResult",
    "StreamDeps",
    "generate_stream_for_engine",
    "emit_run_start",
    "build_step_payload",
    "finalize_stream_run",
    "LoaderDeps",
    "detect_single_file_arch",
    "load_single_file_diffusers_pipeline",
]

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "GenerateRequest": ("engine_core.catalog", "GenerateRequest"),
    "StreamRunMetadata": ("engine_core.catalog", "StreamRunMetadata"),
    "StreamStepEvent": ("engine_core.catalog", "StreamStepEvent"),
    "StreamRunResult": ("engine_core.catalog", "StreamRunResult"),
    "StreamDeps": ("engine_core.streaming", "StreamDeps"),
    "generate_stream_for_engine": ("engine_core.streaming", "generate_stream_for_engine"),
    "emit_run_start": ("engine_core.streaming", "emit_run_start"),
    "build_step_payload": ("engine_core.streaming", "build_step_payload"),
    "finalize_stream_run": ("engine_core.streaming", "finalize_stream_run"),
    "LoaderDeps": ("engine_core.loader", "LoaderDeps"),
    "detect_single_file_arch": ("engine_core.single_file_loader", "detect_single_file_arch"),
    "load_single_file_diffusers_pipeline": (
        "engine_core.single_file_loader",
        "load_single_file_diffusers_pipeline",
    ),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    module = importlib.import_module(module_name)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
