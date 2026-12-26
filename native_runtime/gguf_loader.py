"""
Standalone pure-PyTorch GGUF v3 reader and compact quantized Linear layers
(F32, F16, BF16, Q8_0, Q4_0) — zero external gguf package required.

Stores Q8_0 / Q4_0 weights compactly in VRAM and dequantizes on-the-fly during
forward passes so 5B+ video DiTs (e.g. Wan 2.2 TI2V-5B Q8_0 at ~5.0 GiB) stay
comfortably inside 16 GB GPUs with plenty of headroom for 3D attention.
"""
from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

GGUF_MAGIC = b"GGUF"

# GGML tensor type IDs
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q4_0 = 2
GGML_TYPE_Q8_0 = 8
GGML_TYPE_BF16 = 30

# (block_elements, block_bytes)
_GGML_BLOCK_SPEC: dict[int, tuple[int, int]] = {
    GGML_TYPE_F32: (1, 4),
    GGML_TYPE_F16: (1, 2),
    GGML_TYPE_Q4_0: (32, 18),  # 2B fp16 scale + 16B packed nibbles (32 x 4-bit)
    GGML_TYPE_Q8_0: (32, 34),  # 2B fp16 scale + 32B int8 values
    GGML_TYPE_BF16: (1, 2),
}

_SUPPORTED_QT = frozenset(_GGML_BLOCK_SPEC.keys())


@dataclass(frozen=True)
class GGUFTensorInfo:
    name: str
    shape: tuple[int, ...]  # PyTorch row-major shape (reversed from GGUF ne[])
    qtype: int
    offset: int  # byte offset relative to data_offset
    nbytes: int


@dataclass
class GGUFHeader:
    version: int
    metadata: dict[str, Any]
    tensors: dict[str, GGUFTensorInfo]
    data_offset: int
    alignment: int


def _read_u32(f: Any) -> int:
    return int(struct.unpack("<I", f.read(4))[0])


def _read_u64(f: Any) -> int:
    return int(struct.unpack("<Q", f.read(8))[0])


def _read_str(f: Any) -> str:
    n = _read_u64(f)
    return f.read(n).decode("utf-8", errors="replace")


def _read_value(f: Any, vtype: int) -> Any:
    if vtype == 0:
        return struct.unpack("<B", f.read(1))[0]
    if vtype == 1:
        return struct.unpack("<b", f.read(1))[0]
    if vtype == 2:
        return struct.unpack("<H", f.read(2))[0]
    if vtype == 3:
        return struct.unpack("<h", f.read(2))[0]
    if vtype == 4:
        return struct.unpack("<I", f.read(4))[0]
    if vtype == 5:
        return struct.unpack("<i", f.read(4))[0]
    if vtype == 6:
        return struct.unpack("<f", f.read(4))[0]
    if vtype == 7:
        return struct.unpack("<?", f.read(1))[0]
    if vtype == 8:
        return _read_str(f)
    if vtype == 9:
        elem_t = _read_u32(f)
        count = _read_u64(f)
        return [_read_value(f, elem_t) for _ in range(count)]
    if vtype == 10:
        return struct.unpack("<Q", f.read(8))[0]
    if vtype == 11:
        return struct.unpack("<q", f.read(8))[0]
    if vtype == 12:
        return struct.unpack("<d", f.read(8))[0]
    raise ValueError(f"Unsupported GGUF metadata value type: {vtype}")


def read_gguf_header(path: str | Path) -> GGUFHeader:
    """Fast header-only parse of a GGUF file (reads a few KB, never loads tensor payloads)."""
    p = Path(path)
    with open(p, "rb") as f:
        magic = f.read(4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"Not a GGUF file: {p}")
        version, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {version} in {p}")

        metadata: dict[str, Any] = {}
        for _ in range(n_kv):
            key = _read_str(f)
            vtype = _read_u32(f)
            metadata[key] = _read_value(f, vtype)

        alignment = int(metadata.get("general.alignment", 32) or 32)
        tensors: dict[str, GGUFTensorInfo] = {}
        for _ in range(n_tensors):
            name = _read_str(f)
            nd = _read_u32(f)
            raw_dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            qtype, offset = struct.unpack("<IQ", f.read(12))
            # GGUF stores dims in GGML column-major order (innermost first); reverse for PyTorch.
            shape = tuple(int(d) for d in reversed(raw_dims))
            numel = math.prod(shape) if shape else 1
            if qtype in _GGML_BLOCK_SPEC:
                blk_elems, blk_bytes = _GGML_BLOCK_SPEC[qtype]
                nbytes = (numel // blk_elems) * blk_bytes
            else:
                nbytes = 0
            tensors[name] = GGUFTensorInfo(name=name, shape=shape, qtype=qtype, offset=offset, nbytes=nbytes)

        pos = f.tell()
        rem = pos % alignment
        data_offset = pos if rem == 0 else pos + (alignment - rem)
    return GGUFHeader(version=version, metadata=metadata, tensors=tensors, data_offset=data_offset, alignment=alignment)


def load_gguf_tensor_raw(fh: Any, header: GGUFHeader, info: GGUFTensorInfo) -> tuple[torch.Tensor, torch.Tensor | None, int]:
    """
    Read a single tensor from an open GGUF file handle.
    Returns (tensor_or_qweight, scale_or_None, qtype):
      - F32 / F16 / BF16 -> dense PyTorch tensor of shape `info.shape`, scale=None
      - Q8_0             -> (int8 tensor [..., in_dim], float16 scale [..., in_dim // 32], GGML_TYPE_Q8_0)
      - Q4_0             -> (uint8 packed [..., in_dim // 2], float16 scale [..., in_dim // 32], GGML_TYPE_Q4_0)
    """
    if info.qtype not in _SUPPORTED_QT:
        raise NotImplementedError(f"Unsupported GGUF quantization type {info.qtype} for tensor '{info.name}'")

    fh.seek(header.data_offset + info.offset)
    buf = fh.read(info.nbytes)
    if len(buf) != info.nbytes:
        raise EOFError(f"Truncated GGUF tensor '{info.name}': expected {info.nbytes} bytes, got {len(buf)}")

    if info.qtype == GGML_TYPE_F32:
        arr = np.frombuffer(buf, dtype=np.float32).copy()
        return torch.from_numpy(arr).reshape(info.shape), None, GGML_TYPE_F32

    if info.qtype == GGML_TYPE_F16:
        arr = np.frombuffer(buf, dtype=np.float16).copy()
        return torch.from_numpy(arr).reshape(info.shape), None, GGML_TYPE_F16

    if info.qtype == GGML_TYPE_BF16:
        arr = np.frombuffer(buf, dtype=np.uint16).copy()
        return torch.from_numpy(arr).view(torch.bfloat16).reshape(info.shape), None, GGML_TYPE_BF16

    if info.qtype == GGML_TYPE_Q8_0:
        numel = math.prod(info.shape)
        n_blocks = numel // 32
        raw = np.frombuffer(buf, dtype=np.uint8).reshape(n_blocks, 34)
        scales = np.ascontiguousarray(raw[:, :2]).view(np.float16).reshape(*info.shape[:-1], info.shape[-1] // 32).copy()
        quants = np.ascontiguousarray(raw[:, 2:]).view(np.int8).reshape(info.shape).copy()
        return torch.from_numpy(quants), torch.from_numpy(scales), GGML_TYPE_Q8_0

    if info.qtype == GGML_TYPE_Q4_0:
        numel = math.prod(info.shape)
        n_blocks = numel // 32
        raw = np.frombuffer(buf, dtype=np.uint8).reshape(n_blocks, 18)
        scales = np.ascontiguousarray(raw[:, :2]).view(np.float16).reshape(*info.shape[:-1], info.shape[-1] // 32).copy()
        packed = np.ascontiguousarray(raw[:, 2:]).reshape(*info.shape[:-1], info.shape[-1] // 2).copy()
        return torch.from_numpy(packed), torch.from_numpy(scales), GGML_TYPE_Q4_0

    raise NotImplementedError(f"Unsupported GGUF quantization type {info.qtype}")


_Q4_0_CHUNK_BLOCKS = 32768  # 32,768 blocks * 16 B = 512 KiB packed scratch buffer


def _dtype_itemsize(dtype: torch.dtype) -> int:
    itemsize = getattr(dtype, "itemsize", None)
    if isinstance(itemsize, int) and itemsize > 0:
        return itemsize
    return torch.empty((), dtype=dtype).element_size()


def dequantize_gguf_tensor(
    data: torch.Tensor,
    scale: torch.Tensor | None,
    qtype: int,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize a loaded GGUF tensor into dense `dtype`."""
    if scale is None or qtype in (GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16):
        return data.to(dtype=dtype)

    if qtype == GGML_TYPE_Q8_0:
        # data: (..., in_dim) int8; scale: (..., in_dim // 32)
        out_shape = data.shape
        s = scale if scale.dtype == dtype else scale.to(dtype=dtype)
        blocks = data.reshape(*out_shape[:-1], out_shape[-1] // 32, 32).to(
            dtype=dtype, copy=(data.dtype == dtype)
        )
        if blocks.requires_grad or s.requires_grad:
            blocks = blocks * s.unsqueeze(-1)
        else:
            blocks.mul_(s.unsqueeze(-1))
        return blocks.reshape(out_shape)

    if qtype == GGML_TYPE_Q4_0:
        # data: (..., in_dim // 2) uint8 packed (low nibble = first 16, high nibble = second 16 in GGML Q4_0!)
        prefix = data.shape[:-1]
        n_blk = scale.shape[-1]
        n_blk_total = scale.numel()
        out = torch.empty((n_blk_total, 32), dtype=dtype, device=data.device)
        if n_blk_total == 0:
            return out.reshape(*prefix, n_blk * 32)

        p_flat = data.reshape(n_blk_total, 16)
        s_flat = scale.reshape(n_blk_total)
        needs_grad = scale.requires_grad
        same_scale_dtype = scale.dtype == dtype

        # Reuse a small uint8/int8 scratch buffer across chunks to avoid allocating
        # full-size packed temporaries (18+ MB for a 3072x12288 layer) and subtract 8
        # in int8 space before casting into `out` (eliminating a full BF16 sub_ pass).
        step = min(n_blk_total, _Q4_0_CHUNK_BLOCKS)
        buf = torch.empty((step, 16), dtype=torch.uint8, device=data.device)
        buf_i8 = buf.view(torch.int8)

        for start in range(0, n_blk_total, step):
            end = min(start + step, n_blk_total)
            n = end - start
            p_c = p_flat[start:end]
            out_c = out[start:end]
            buf_c = buf if n == step else buf[:n]
            buf_i8_c = buf_i8 if n == step else buf_i8[:n]

            torch.bitwise_and(p_c, 0x0F, out=buf_c)
            buf_i8_c.sub_(8)
            out_c[:, :16].copy_(buf_i8_c)

            torch.bitwise_right_shift(p_c, 4, out=buf_c)
            buf_i8_c.sub_(8)
            out_c[:, 16:].copy_(buf_i8_c)

            if not needs_grad:
                s_c = s_flat[start:end]
                if not same_scale_dtype:
                    s_c = s_c.to(dtype=dtype)
                out_c.mul_(s_c.unsqueeze(-1))

        del buf, buf_i8
        if needs_grad:
            s_all = s_flat if same_scale_dtype else s_flat.to(dtype=dtype)
            out = out * s_all.unsqueeze(-1)
        return out.reshape(*prefix, n_blk * 32)

    raise NotImplementedError(f"Unsupported qtype {qtype}")


class GGUFLinear(nn.Module):
    """
    Drop-in Linear layer that keeps weights quantized (Q8_0 / Q4_0) or dense (BF16/FP16)
    in VRAM and dequantizes on-the-fly during forward(), with optional run-scoped dense
    weight caching keyed by (device, dtype).
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.qtype: int = GGML_TYPE_F16
        self.register_buffer("qweight", None, persistent=True)
        self.register_buffer("qscale", None, persistent=True)
        self.weight: nn.Parameter | None = None
        self._cache_dequantized: bool = False
        self._cached_weight: torch.Tensor | None = None
        self._cached_weight_key: tuple[torch.device, torch.dtype] | None = None
        if bias:
            self.bias: nn.Parameter | None = nn.Parameter(torch.empty(out_features, dtype=torch.bfloat16), requires_grad=False)
        else:
            self.register_parameter("bias", None)

    @property
    def is_quantized(self) -> bool:
        return self.qweight is not None and self.qscale is not None

    def dequantized_nbytes(self, dtype: torch.dtype = torch.bfloat16) -> int:
        if not self.is_quantized:
            return 0
        return self.out_features * self.in_features * _dtype_itemsize(dtype)

    def enable_weight_cache(self, enabled: bool = True) -> None:
        self._cache_dequantized = bool(enabled)
        if not self._cache_dequantized:
            self.clear_weight_cache()

    def clear_weight_cache(self) -> None:
        self._cached_weight = None
        self._cached_weight_key = None

    def _apply(self, fn: Any, recurse: bool = True) -> GGUFLinear:
        self.clear_weight_cache()
        return super()._apply(fn, recurse=recurse)

    def set_gguf_weight(self, data: torch.Tensor, scale: torch.Tensor | None, qtype: int, target_dtype: torch.dtype) -> None:
        self.clear_weight_cache()
        self.qtype = qtype
        if scale is not None and qtype in (GGML_TYPE_Q8_0, GGML_TYPE_Q4_0):
            self.weight = None
            self.register_buffer("qweight", data.contiguous(), persistent=True)
            self.register_buffer("qscale", scale.to(dtype=target_dtype).contiguous(), persistent=True)
        else:
            self.register_buffer("qweight", None, persistent=True)
            self.register_buffer("qscale", None, persistent=True)
            self.weight = nn.Parameter(data.to(dtype=target_dtype).contiguous(), requires_grad=False)

    def set_bias(self, bias: torch.Tensor | None, target_dtype: torch.dtype) -> None:
        if bias is None:
            self.bias = None
        else:
            self.bias = nn.Parameter(bias.to(dtype=target_dtype).contiguous(), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.qweight is not None and self.qscale is not None:
            if self._cache_dequantized:
                key = (x.device, x.dtype)
                w = self._cached_weight
                if w is None or self._cached_weight_key != key:
                    w = dequantize_gguf_tensor(self.qweight, self.qscale, self.qtype, dtype=x.dtype)
                    if w.device != x.device:
                        w = w.to(device=x.device)
                    self._cached_weight = w
                    self._cached_weight_key = key
            else:
                w = dequantize_gguf_tensor(self.qweight, self.qscale, self.qtype, dtype=x.dtype)
                if w.device != x.device:
                    w = w.to(device=x.device)
        else:
            assert self.weight is not None
            w = self.weight.to(device=x.device, dtype=x.dtype)
        b = self.bias.to(device=x.device, dtype=x.dtype) if self.bias is not None else None
        return F.linear(x, w, b)
