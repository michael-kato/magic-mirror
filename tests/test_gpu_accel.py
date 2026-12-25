from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import gpu_accel


@pytest.fixture(autouse=True)
def reset_torch_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gpu_accel, "_TORCH_CONFIGURED", False)


class _StrictPyTorch29Matmul:
    """Mock torch.backends.cuda.matmul for PyTorch 2.9+ that rejects allow_tf32 writes."""

    def __init__(self) -> None:
        self.fp32_precision = "ieee"

    @property
    def allow_tf32(self) -> bool:
        raise AssertionError("allow_tf32 must not be accessed when fp32_precision is available")

    @allow_tf32.setter
    def allow_tf32(self, _value: bool) -> None:
        raise AssertionError("allow_tf32 must not be assigned when fp32_precision is available")


class _StrictPyTorch29Cudnn:
    """Mock torch.backends.cudnn for PyTorch 2.9+ that rejects allow_tf32 writes."""

    def __init__(self) -> None:
        self.conv = SimpleNamespace(fp32_precision="ieee")
        self.benchmark = False

    @property
    def allow_tf32(self) -> bool:
        raise AssertionError("cudnn.allow_tf32 must not be accessed when fp32_precision is available")

    @allow_tf32.setter
    def allow_tf32(self, _value: bool) -> None:
        raise AssertionError("cudnn.allow_tf32 must not be assigned when fp32_precision is available")


def _make_mock_torch(
    *,
    cuda_available: bool = True,
    hip_version: str | None = None,
    has_fp32_precision: bool = True,
    preferred_blas_return: str = "rocblas",
) -> SimpleNamespace:
    if has_fp32_precision:
        matmul = _StrictPyTorch29Matmul()
        cudnn = _StrictPyTorch29Cudnn()
    else:
        matmul = SimpleNamespace(allow_tf32=False)
        cudnn = SimpleNamespace(allow_tf32=False, benchmark=False)

    preferred_blas = MagicMock(side_effect=lambda *args: preferred_blas_return if not args else None)

    cuda_backend = SimpleNamespace(
        matmul=matmul,
        enable_flash_sdp=MagicMock(),
        enable_mem_efficient_sdp=MagicMock(),
        enable_math_sdp=MagicMock(),
        enable_cudnn_sdp=MagicMock(),
        preferred_blas_library=preferred_blas,
    )

    return SimpleNamespace(
        set_float32_matmul_precision=MagicMock(),
        cuda=SimpleNamespace(is_available=MagicMock(return_value=cuda_available)),
        version=SimpleNamespace(hip=hip_version),
        backends=SimpleNamespace(cuda=cuda_backend, cudnn=cudnn),
    )


def test_nvidia_cuda_pytorch_29_uses_fp32_precision() -> None:
    torch_mod = _make_mock_torch(cuda_available=True, hip_version=None, has_fp32_precision=True)

    gpu_accel.configure_torch_backends(torch_mod)

    assert torch_mod.backends.cuda.matmul.fp32_precision == "tf32"
    assert torch_mod.backends.cudnn.conv.fp32_precision == "tf32"
    assert torch_mod.backends.cudnn.benchmark is True
    torch_mod.set_float32_matmul_precision.assert_not_called()

    torch_mod.backends.cuda.enable_flash_sdp.assert_called_once_with(True)
    torch_mod.backends.cuda.enable_mem_efficient_sdp.assert_called_once_with(True)
    torch_mod.backends.cuda.enable_math_sdp.assert_called_once_with(True)
    torch_mod.backends.cuda.enable_cudnn_sdp.assert_called_once_with(True)
    torch_mod.backends.cuda.preferred_blas_library.assert_not_called()


def test_nvidia_cuda_pytorch_28_falls_back_to_allow_tf32() -> None:
    torch_mod = _make_mock_torch(cuda_available=True, hip_version=None, has_fp32_precision=False)

    gpu_accel.configure_torch_backends(torch_mod)

    torch_mod.set_float32_matmul_precision.assert_called_once_with("high")
    assert torch_mod.backends.cuda.matmul.allow_tf32 is True
    assert torch_mod.backends.cudnn.allow_tf32 is True
    assert torch_mod.backends.cudnn.benchmark is True
    assert not hasattr(torch_mod.backends.cuda.matmul, "fp32_precision")

    torch_mod.backends.cuda.enable_flash_sdp.assert_called_once_with(True)
    torch_mod.backends.cuda.enable_mem_efficient_sdp.assert_called_once_with(True)
    torch_mod.backends.cuda.enable_math_sdp.assert_called_once_with(True)
    torch_mod.backends.cuda.enable_cudnn_sdp.assert_called_once_with(True)
    torch_mod.backends.cuda.preferred_blas_library.assert_not_called()


@pytest.mark.parametrize("has_fp32_precision", [True, False])
def test_amd_rocm_configures_hipblaslt_and_skips_nvidia_cudnn(
    monkeypatch: pytest.MonkeyPatch,
    has_fp32_precision: bool,
) -> None:
    monkeypatch.setenv("TORCH_BLAS_PREFER_HIPBLASLT", "1")
    torch_mod = _make_mock_torch(
        cuda_available=True,
        hip_version="6.4.0",
        has_fp32_precision=has_fp32_precision,
        preferred_blas_return="rocblas",
    )

    gpu_accel.configure_torch_backends(torch_mod)

    if has_fp32_precision:
        assert torch_mod.backends.cuda.matmul.fp32_precision == "tf32"
        assert torch_mod.backends.cudnn.conv.fp32_precision == "ieee"
        torch_mod.set_float32_matmul_precision.assert_not_called()
    else:
        torch_mod.set_float32_matmul_precision.assert_called_once_with("high")
        assert torch_mod.backends.cuda.matmul.allow_tf32 is False
        assert torch_mod.backends.cudnn.allow_tf32 is False

    assert torch_mod.backends.cudnn.benchmark is False
    torch_mod.backends.cuda.enable_flash_sdp.assert_called_once_with(True)
    torch_mod.backends.cuda.enable_mem_efficient_sdp.assert_called_once_with(True)
    torch_mod.backends.cuda.enable_math_sdp.assert_called_once_with(True)
    torch_mod.backends.cuda.enable_cudnn_sdp.assert_not_called()
    assert torch_mod.backends.cuda.preferred_blas_library.call_count == 2
    torch_mod.backends.cuda.preferred_blas_library.assert_any_call()
    torch_mod.backends.cuda.preferred_blas_library.assert_any_call("hipblaslt")


@pytest.mark.parametrize("has_fp32_precision", [True, False])
def test_cpu_only_mode_returns_early(has_fp32_precision: bool) -> None:
    torch_mod = _make_mock_torch(
        cuda_available=False,
        hip_version=None,
        has_fp32_precision=has_fp32_precision,
    )

    gpu_accel.configure_torch_backends(torch_mod)

    if has_fp32_precision:
        assert torch_mod.backends.cuda.matmul.fp32_precision == "tf32"
        assert torch_mod.backends.cudnn.conv.fp32_precision == "ieee"
        torch_mod.set_float32_matmul_precision.assert_not_called()
    else:
        torch_mod.set_float32_matmul_precision.assert_called_once_with("high")
        assert torch_mod.backends.cuda.matmul.allow_tf32 is False

    assert torch_mod.backends.cudnn.benchmark is False
    torch_mod.backends.cuda.enable_flash_sdp.assert_not_called()
    torch_mod.backends.cuda.enable_mem_efficient_sdp.assert_not_called()
    torch_mod.backends.cuda.enable_math_sdp.assert_not_called()
    torch_mod.backends.cuda.enable_cudnn_sdp.assert_not_called()
    torch_mod.backends.cuda.preferred_blas_library.assert_not_called()


def test_configure_torch_backends_is_idempotent() -> None:
    first_torch = _make_mock_torch(cuda_available=True, hip_version=None, has_fp32_precision=True)
    second_torch = _make_mock_torch(cuda_available=True, hip_version=None, has_fp32_precision=True)

    gpu_accel.configure_torch_backends(first_torch)
    gpu_accel.configure_torch_backends(second_torch)

    assert first_torch.backends.cuda.matmul.fp32_precision == "tf32"
    assert first_torch.backends.cudnn.conv.fp32_precision == "tf32"
    assert first_torch.backends.cudnn.benchmark is True

    assert second_torch.backends.cuda.matmul.fp32_precision == "ieee"
    assert second_torch.backends.cudnn.conv.fp32_precision == "ieee"
    assert second_torch.backends.cudnn.benchmark is False
    second_torch.cuda.is_available.assert_not_called()
    second_torch.set_float32_matmul_precision.assert_not_called()
    second_torch.backends.cuda.enable_flash_sdp.assert_not_called()
    second_torch.backends.cuda.enable_cudnn_sdp.assert_not_called()


def test_partial_backend_errors_do_not_raise() -> None:
    torch_mod = SimpleNamespace(
        set_float32_matmul_precision=MagicMock(side_effect=RuntimeError("boom")),
        cuda=SimpleNamespace(is_available=MagicMock(return_value=True)),
        version=SimpleNamespace(hip=None),
        backends=SimpleNamespace(),
    )

    gpu_accel.configure_torch_backends(torch_mod)

    assert gpu_accel._TORCH_CONFIGURED is True
    torch_mod.set_float32_matmul_precision.assert_called_once_with("high")
