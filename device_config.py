"""Shared compute-device resolution and CLI argument parsing for Magic Mirror.

Precedence:
  1. Explicit request / CLI flag (`--cpu` or `--device <auto|cpu|cuda|mps>`)
  2. Environment variable `MAGIC_MIRROR_DEVICE`
  3. Hardware auto-detection (`cuda` -> `mps` -> `cpu`)

When CPU mode is selected explicitly or via environment, this module NEVER
calls `torch.cuda.is_available()` or initializes a CUDA/ROCm context.
"""
from __future__ import annotations

import argparse
import os
from collections.abc import Mapping, Sequence
from typing import Any

from logging_utils import log_warning

VALID_DEVICE_MODES: tuple[str, ...] = ("auto", "cpu", "cuda", "mps")
DEVICE_ENV_VAR = "MAGIC_MIRROR_DEVICE"


def normalize_device_request(value: str | None) -> str | None:
    """Normalize a requested device string, returning None when unset/blank."""
    if value is None:
        return None
    norm = str(value).strip().lower()
    if not norm:
        return None
    if norm not in VALID_DEVICE_MODES:
        raise ValueError(
            f"Unsupported compute device {value!r}; expected one of: {', '.join(VALID_DEVICE_MODES)}"
        )
    return norm


def parse_device_cli_args(argv: Sequence[str] | None = None) -> tuple[str | None, list[str]]:
    """Parse `--cpu` and `--device <auto|cpu|cuda|mps>` before QApplication init.

    Returns `(requested_device, remaining_args)` so Qt arguments pass through intact.
    """
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "--cpu",
        action="store_true",
        default=False,
        help="Force CPU execution mode (skip CUDA/ROCm initialization).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        choices=VALID_DEVICE_MODES,
        help="Compute device override (auto, cpu, cuda, mps).",
    )
    args, remaining = parser.parse_known_args(list(argv) if argv is not None else [])
    if args.cpu:
        return "cpu", remaining
    return normalize_device_request(args.device), remaining


def resolve_device_name(
    requested: str | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> str:
    """Resolve the active compute device name (`'cpu'`, `'cuda'`, or `'mps'`).

    - Explicit `requested` (`"cpu"`, `"cuda"`, `"mps"`, or `"auto"`) takes precedence
      over `MAGIC_MIRROR_DEVICE`.
    - When `requested` is `None`, `MAGIC_MIRROR_DEVICE` is consulted.
    - When resolved to `"cpu"`, returns `"cpu"` immediately without importing or
      probing CUDA/ROCm.
    """
    req = normalize_device_request(requested)
    if req is None:
        env_map = os.environ if env is None else env
        raw_env = env_map.get(DEVICE_ENV_VAR)
        req = normalize_device_request(raw_env) if raw_env is not None and raw_env.strip() else "auto"

    if req == "cpu":
        return "cpu"

    import torch

    if req == "cuda":
        if torch.cuda.is_available():
            return "cuda"
        log_warning("Requested compute device 'cuda' is unavailable; falling back to CPU.")
        return "cpu"

    if req == "mps":
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        log_warning("Requested compute device 'mps' is unavailable; falling back to CPU.")
        return "cpu"

    # req == "auto": hardware auto-detection (cuda -> mps -> cpu)
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def resolve_compute_device(
    requested: str | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> tuple[str, Any, bool, str]:
    """Resolve `(device_str, default_dtype, bf16_supported, device_name)`.

    Guaranteed not to initialize CUDA/ROCm when CPU mode is selected.
    """
    import torch

    device = resolve_device_name(requested, env=env)
    if device == "cuda":
        name = torch.cuda.get_device_name(0)
        bf16_ok = bool(torch.cuda.is_bf16_supported())
        return "cuda", torch.float16, bf16_ok, name
    if device == "mps":
        return "mps", torch.float16, False, "Apple Silicon MPS"
    return "cpu", torch.float32, False, "CPU"
