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

_CPU_FLOW_EXPORTS = frozenset(
    {
        "BUILTIN_MODEL_PREFIX",
        "BUILTIN_MODEL_PRESETS",
        "CPU_MODEL_ID",
        "CPUFlowPipeline",
        "CPUFlowPipelineFacade",
        "CPUGenerationConfig",
        "CPUGenerationResult",
        "CPUTensor",
        "generate_cpu_image",
        "get_builtin_preset",
        "is_builtin_model_id",
        "load_builtin_model",
        "run_builtin_stream",
        "run_sandbox_benchmark",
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
    if name in _CPU_FLOW_EXPORTS:
        from . import cpu_flow

        return getattr(cpu_flow, name)
    if name in _BACKEND_EXPORTS:
        from gpu_accel import configure_gpu_env, configure_torch_backends

        configure_gpu_env()
        configure_torch_backends()
        from . import backend

        return getattr(backend, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "BUILTIN_MODEL_PREFIX",
    "BUILTIN_MODEL_PRESETS",
    "CPUColorDecoder",
    "CPUFlowPipeline",
    "CPUFlowPipelineFacade",
    "CPUGenerationConfig",
    "CPUGenerationResult",
    "CPUTAEDecoder",
    "CPUTensor",
    "CPU_MODEL_ID",
    "NativeLocalPipelineFacade",
    "StreamDispatchRequest",
    "TieredCPUDecoder",
    "discover_local_models",
    "env_cpu_decode_enabled",
    "generate_cpu_image",
    "get_builtin_preset",
    "is_builtin_model_id",
    "is_native_supported",
    "load_builtin_model",
    "load_cpu_tae",
    "load_native_local_model",
    "run_builtin_stream",
    "run_native_stream",
    "run_sandbox_benchmark",
    "should_use_cpu_decode",
]
