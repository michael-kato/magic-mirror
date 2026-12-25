from __future__ import annotations

import os

from gpu_accel import configure_gpu_env, configure_torch_backends

configure_gpu_env()
configure_torch_backends()

from .backend import (
    NativeLocalPipelineFacade,
    add_model_root,
    discover_local_models,
    get_default_browse_dir,
    get_model_root_entries,
    is_native_supported,
    load_native_local_model,
    refresh_model_roots,
    run_native_stream,
)

__all__ = [
    "NativeLocalPipelineFacade",
    "add_model_root",
    "discover_local_models",
    "get_default_browse_dir",
    "get_model_root_entries",
    "is_native_supported",
    "load_native_local_model",
    "refresh_model_roots",
    "run_native_stream",
]
