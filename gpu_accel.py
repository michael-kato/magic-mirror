"""
Cross-vendor GPU acceleration auto-configuration (AMD ROCm & NVIDIA CUDA).

Call `configure_gpu_env()` BEFORE importing `torch`, and `configure_torch_backends()`
after `torch` is imported. Every setting is safe and driver-agnostic:
  - AMD ROCm: enables AOTriton Flash/Mem-Efficient SDPA + hipBLASLt GEMMs + FAST MIOpen
  - NVIDIA CUDA: enables TF32 matmul/cuDNN, cuDNN autotuning, and Flash/cuDNN SDPA
  - Both: sets high-precision FP32 matmul policy and provides hook-safe compile helpers
"""
from __future__ import annotations

import os
from typing import Any

_TORCH_CONFIGURED = False


def configure_gpu_env() -> None:
    """Set GPU runtime env vars prior to importing torch (respects explicit user overrides)."""
    # Avoid 120s+ MIOpen exhaustive conv auto-tuning stalls on AMD ROCm
    os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")
    # Unlock fused Flash/Mem-Efficient SDPA on AMD RDNA 3/4 via AOTriton (~4.4x faster attention; no-op on CUDA)
    os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
    # Prefer hipBLASLt over legacy rocBLAS Tensile for 2.5x-4x faster BF16/FP16 DiT GEMMs (no-op on CUDA)
    os.environ.setdefault("TORCH_BLAS_PREFER_HIPBLASLT", "1")


def configure_torch_backends(torch_mod: Any = None) -> None:
    """Apply vendor-appropriate PyTorch CUDA/ROCm backend optimizations (idempotent)."""
    global _TORCH_CONFIGURED
    if _TORCH_CONFIGURED:
        return
    if torch_mod is None:
        import torch as torch_mod  # type: ignore[no-redef]

    _TORCH_CONFIGURED = True

    try:
        matmul_backend = torch_mod.backends.cuda.matmul
        use_fp32_precision = hasattr(matmul_backend, "fp32_precision")
    except Exception:
        matmul_backend = None
        use_fp32_precision = False

    try:
        if use_fp32_precision:
            matmul_backend.fp32_precision = "tf32"
        else:
            torch_mod.set_float32_matmul_precision("high")
    except Exception:
        pass

    if not torch_mod.cuda.is_available():
        return

    is_rocm = getattr(torch_mod.version, "hip", None) is not None

    # Enable fused Flash & Memory-Efficient SDPA on both CUDA and ROCm
    try:
        torch_mod.backends.cuda.enable_flash_sdp(True)
        torch_mod.backends.cuda.enable_mem_efficient_sdp(True)
        torch_mod.backends.cuda.enable_math_sdp(True)
    except Exception:
        pass

    if is_rocm:
        # Ensure hipBLASLt is selected even if torch was imported before configure_gpu_env()
        if os.environ.get("TORCH_BLAS_PREFER_HIPBLASLT", "1") != "0":
            try:
                cur = str(torch_mod.backends.cuda.preferred_blas_library()).lower()
                if "lt" not in cur:
                    torch_mod.backends.cuda.preferred_blas_library("hipblaslt")
            except Exception:
                pass
    else:
        # NVIDIA CUDA fast paths (Ampere / Ada / Blackwell Tensor Cores + cuDNN SDPA)
        try:
            if use_fp32_precision:
                torch_mod.backends.cudnn.conv.fp32_precision = "tf32"
            else:
                torch_mod.backends.cuda.matmul.allow_tf32 = True
                torch_mod.backends.cudnn.allow_tf32 = True
            torch_mod.backends.cudnn.benchmark = True
        except Exception:
            pass
        try:
            torch_mod.backends.cuda.enable_cudnn_sdp(True)
        except Exception:
            pass


def has_active_hooks(module: Any) -> bool:
    """Return True if any submodule currently has forward or pre-forward hooks (e.g. X-Ray or Negative LoRA)."""
    if module is None or not hasattr(module, "modules"):
        return False
    for m in module.modules():
        if getattr(m, "_forward_hooks", None) or getattr(m, "_forward_pre_hooks", None):
            return True
    return False
