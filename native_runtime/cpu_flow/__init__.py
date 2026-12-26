"""
Zero-dependency (Python 3.12 + Pillow only) end-to-end CPU flow-matching image
generation runtime for GPU-less / NumPy-less / PyTorch-less sandboxes.

Mirrors Magic Mirror's native Cosmos / Wan 2.1 pipeline end to end:
  1. Pure-Python prompt encoding (positive + negative semantic conditioning)
  2. Seeded 16-channel Wan 2.1 / Cosmos Gaussian initial latent
  3. Exact `build_flow_sigmas` schedule (shift=3.0, simple / karras)
  4. Lightweight AdaLN-Zero velocity network with full Classifier-Free Guidance (CFG)
     and Euler / Heun / DPM++ 2M flow-matching integration
  5. Final decode through `TieredCPUDecoder(tier="color").decode_final()`

CLI usage:
    python -m native_runtime.cpu_flow "sunset over alpine mountains and calm lake" -o out.png
    python -m native_runtime.cpu_flow --benchmark
"""
from __future__ import annotations

from typing import Any

from .model import CPUFlowModel, build_flow_sigmas_pure
from .noise import (
    _fbm_2d as _fbm_2d,
    _fbm_grid_2d as _fbm_grid_2d,
    _hash_grid_2d as _hash_grid_2d,
    _synthesize_prior_latent as _synthesize_prior_latent,
    _value_noise_2d as _value_noise_2d,
)
from .pipeline import (
    BUILTIN_MODEL_PREFIX,
    BUILTIN_MODEL_PRESETS,
    CPU_MODEL_ID,
    CPUFlowPipeline,
    CPUFlowPipelineFacade,
    CPUGenerationConfig,
    CPUGenerationResult,
    _compute_image_fidelity_metrics as _compute_image_fidelity_metrics,
    _refine_pil_fidelity as _refine_pil_fidelity,
    _resolve_cpu_generation_config as _resolve_cpu_generation_config,
    generate_cpu_image,
    get_builtin_preset,
    is_builtin_model_id,
    load_builtin_model,
    run_builtin_stream,
)
from .prompt import CPUPromptConditioning, CPUPromptEncoder
from .tensor import (
    _HAS_IMAGEMATH_LAMBDA_EVAL as _HAS_IMAGEMATH_LAMBDA_EVAL,
    CPUTensor,
    _eval_image_math as _eval_image_math,
    _f_planes_to_tensor_data as _f_planes_to_tensor_data,
    _f_strip_to_tensor_data as _f_strip_to_tensor_data,
    _tensor_to_f_planes as _tensor_to_f_planes,
    _tensor_to_f_strip as _tensor_to_f_strip,
    encode_rgb_field_to_wan21_latent,
)

_CLI_EXPORTS = frozenset(
    {
        "run_sandbox_benchmark",
        "main",
    }
)


def __getattr__(name: str) -> Any:
    if name in _CLI_EXPORTS:
        from . import cli

        return getattr(cli, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "BUILTIN_MODEL_PREFIX",
    "BUILTIN_MODEL_PRESETS",
    "CPUFlowModel",
    "CPUFlowPipeline",
    "CPUFlowPipelineFacade",
    "CPUGenerationConfig",
    "CPUGenerationResult",
    "CPUPromptConditioning",
    "CPUPromptEncoder",
    "CPUTensor",
    "CPU_MODEL_ID",
    "build_flow_sigmas_pure",
    "encode_rgb_field_to_wan21_latent",
    "generate_cpu_image",
    "get_builtin_preset",
    "is_builtin_model_id",
    "load_builtin_model",
    "main",
    "run_builtin_stream",
    "run_sandbox_benchmark",
]
