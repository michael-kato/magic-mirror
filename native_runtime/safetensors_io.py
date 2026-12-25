"""Canonical safetensors header reader and Wan 2.2 shape probe (pure Python stdlib, zero torch/numpy)."""
from __future__ import annotations

import json
import struct
from collections.abc import Sequence
from pathlib import Path
from typing import Any

DEFAULT_MAX_HEADER_BYTES = 64 * 1024 * 1024
FORENSICS_MAX_HEADER_BYTES = 128 * 1024 * 1024

WAN22_PATCH_EMBEDDING_KEYS: tuple[str, ...] = (
    "patch_embedding.weight",
    "model.diffusion_model.patch_embedding.weight",
)


def read_safetensors_header(
    path: str | Path,
    *,
    max_header_bytes: int = DEFAULT_MAX_HEADER_BYTES,
    required_any_bytes: Sequence[bytes] | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Read and parse only the JSON header of a `.safetensors` file without touching tensor weights.

    Validates the 8-byte header length prefix, zero-length/oversized bounds, and EOF truncation.
    When `required_any_bytes` is provided, skips `json.loads` and returns `({}, {})` if none of
    the byte needles (nor `b"\\\\u"` JSON unicode escapes) appear in the raw header bytes.
    """
    with open(path, "rb") as f:
        len_bytes = f.read(8)
        if len(len_bytes) < 8:
            raise ValueError(f"Truncated safetensors header length prefix: got {len(len_bytes)} bytes")
        hdr_len = struct.unpack("<Q", len_bytes)[0]
        if hdr_len == 0 or hdr_len > max_header_bytes:
            raise ValueError(f"Suspicious safetensors header length: {hdr_len}")
        raw = f.read(hdr_len)
        if len(raw) < hdr_len:
            raise ValueError(f"Truncated safetensors header: expected {hdr_len} bytes, got {len(raw)}")

    if required_any_bytes is not None:
        if not any(needle in raw for needle in required_any_bytes) and b"\\u" not in raw:
            return {}, {}

    hdr = json.loads(raw)
    if not isinstance(hdr, dict):
        raise ValueError("Safetensors header must be a JSON object")

    meta = hdr.pop("__metadata__", {}) or {}
    if not isinstance(meta, dict):
        meta = {}
    return hdr, meta


def has_wan22_ti2v_patch_embedding(tensors: dict[str, Any]) -> bool:
    """Return True if parsed safetensors entries contain Wan 2.2 TI2V-5B 48-ch `patch_embedding.weight`."""
    for key in WAN22_PATCH_EMBEDDING_KEYS:
        entry = tensors.get(key)
        if isinstance(entry, dict):
            shape = entry.get("shape")
            if isinstance(shape, list) and len(shape) == 5 and shape[1] == 48:
                return True
    return False
