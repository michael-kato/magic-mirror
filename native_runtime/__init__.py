from __future__ import annotations

from typing import Any

_TINY_CPU_EXPORTS = frozenset(
    {
        "MicroCPUColorDecoder",
        "TieredTinyCPUDecoder",
        "TinyCPUTAEDecoder",
        "env_cpu_decode_enabled",
        "load_tiny_cpu_tae",
        "should_use_tiny_cpu_decode",
    }
)

_NANO_FLOW_EXPORTS = frozenset(
    {
        "BUILTIN_MODEL_PREFIX",
        "BUILTIN_MODEL_PRESETS",
        "NANOFLOW_MODEL_ID",
        "NanoFlowPipeline",
        "NanoFlowPipelineFacade",
        "NanoGenerationConfig",
        "NanoGenerationResult",
        "NanoTensor",
        "generate_nano_image",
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
    if name in _TINY_CPU_EXPORTS:
        from . import tiny_cpu_decode

        return getattr(tiny_cpu_decode, name)
    if name in _NANO_FLOW_EXPORTS:
        from . import nano_flow

        return getattr(nano_flow, name)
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
    "MicroCPUColorDecoder",
    "NANOFLOW_MODEL_ID",
    "NanoFlowPipeline",
    "NanoFlowPipelineFacade",
    "NanoGenerationConfig",
    "NanoGenerationResult",
    "NanoTensor",
    "NativeLocalPipelineFacade",
    "StreamDispatchRequest",
    "TieredTinyCPUDecoder",
    "TinyCPUTAEDecoder",
    "discover_local_models",
    "env_cpu_decode_enabled",
    "generate_nano_image",
    "get_builtin_preset",
    "is_builtin_model_id",
    "is_native_supported",
    "load_builtin_model",
    "load_native_local_model",
    "load_tiny_cpu_tae",
    "run_builtin_stream",
    "run_native_stream",
    "run_sandbox_benchmark",
    "should_use_tiny_cpu_decode",
]
