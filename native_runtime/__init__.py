from __future__ import annotations

from gpu_accel import configure_gpu_env, configure_torch_backends

configure_gpu_env()
configure_torch_backends()

from .backend import (
    NativeLocalPipelineFacade,
    StreamDispatchRequest,
    discover_local_models,
    is_native_supported,
    load_native_local_model,
    run_native_stream,
)

__all__ = [
    "NativeLocalPipelineFacade",
    "StreamDispatchRequest",
    "discover_local_models",
    "is_native_supported",
    "load_native_local_model",
    "run_native_stream",
]
