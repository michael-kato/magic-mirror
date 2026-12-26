from __future__ import annotations

from typing import Any

_CPU_DECODE_EXPORTS = frozenset(
    {
        "CPUColorDecoder",
        "CPUTAEDecoder",
        "TieredCPUDecoder",
        "env_cpu_decode_enabled",
        "load_cpu_tae",
        "should_use_cpu_decode",
    }
)

_BACKEND_EXPORTS = frozenset(
    {
        "NativeLocalPipelineFacade",
        "StreamDispatchRequest",
        "discover_local_models",
        "is_native_supported",
        "load_native_local_model",
        "run_native_stream",
    }
)


def __getattr__(name: str) -> Any:
    if name in _CPU_DECODE_EXPORTS:
        from . import cpu_decode

        return getattr(cpu_decode, name)
    if name in _BACKEND_EXPORTS:
        from gpu_accel import configure_gpu_env, configure_torch_backends

        configure_gpu_env()
        configure_torch_backends()
        from . import backend

        return getattr(backend, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "CPUColorDecoder",
    "CPUTAEDecoder",
    "NativeLocalPipelineFacade",
    "StreamDispatchRequest",
    "TieredCPUDecoder",
    "discover_local_models",
    "env_cpu_decode_enabled",
    "is_native_supported",
    "load_cpu_tae",
    "load_native_local_model",
    "run_native_stream",
    "should_use_cpu_decode",
]
