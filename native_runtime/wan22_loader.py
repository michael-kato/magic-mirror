"""Checkpoint detection and unified GGUF/safetensors loader for Wan 2.2 TI2V-5B DiT."""
from __future__ import annotations

import gc
from collections.abc import Iterable
from pathlib import Path

import torch
import torch.nn as nn
from safetensors.torch import load_file as safetensors_load_file

from domain_types import ModelFamily
from resource_guard import assert_ram_for_file

from .gguf_loader import (
    GGUFLinear,
    dequantize_gguf_tensor,
    load_gguf_tensor_raw,
    read_gguf_header,
)
from .safetensors_io import (
    DEFAULT_MAX_HEADER_BYTES,
    has_wan22_ti2v_patch_embedding,
    read_safetensors_header,
)
from .wan22_dit import Wan22TI2VDiT


def _strip_wan_prefix(k: str) -> str:
    for pref in ("model.diffusion_model.", "diffusion_model.", "model."):
        if k.startswith(pref):
            return k[len(pref) :]
    return k


def _assign_wan_tensor(
    model: Wan22TI2VDiT,
    key: str,
    data: torch.Tensor,
    scale: torch.Tensor | None,
    qtype: int,
    dtype: torch.dtype,
) -> bool:
    """Assign one loaded tensor (quantized or dense) into Wan22TI2VDiT. Returns True if consumed."""
    k = _strip_wan_prefix(key)

    if k == "patch_embedding.weight":
        w = dequantize_gguf_tensor(data, scale, qtype, dtype=dtype)
        model.patch_embedding.weight = nn.Parameter(w.contiguous(), requires_grad=False)
        return True
    if k == "patch_embedding.bias":
        b = dequantize_gguf_tensor(data, scale, qtype, dtype=dtype)
        model.patch_embedding.bias = nn.Parameter(b.contiguous(), requires_grad=False)
        return True

    linear_map: dict[str, GGUFLinear] = {
        "text_embedding.0": model.text_fc1,
        "text_embedding.2": model.text_fc2,
        "time_embedding.0": model.time_fc1,
        "time_embedding.2": model.time_fc2,
        "time_projection.1": model.time_proj,
        "head.head": model.head.head,
    }
    for prefix, mod in linear_map.items():
        if k == f"{prefix}.weight":
            mod.set_gguf_weight(data, scale, qtype, dtype)
            return True
        if k == f"{prefix}.bias":
            mod.set_bias(dequantize_gguf_tensor(data, scale, qtype, dtype=dtype), dtype)
            return True

    if k == "head.modulation":
        t = dequantize_gguf_tensor(data, scale, qtype, dtype=torch.float32)
        model.head.modulation = nn.Parameter(t.contiguous(), requires_grad=False)
        return True

    if k.startswith("blocks."):
        parts = k.split(".")
        bi = int(parts[1])
        blk = model.blocks[bi]
        sub = ".".join(parts[2:])

        if sub == "modulation":
            t = dequantize_gguf_tensor(data, scale, qtype, dtype=torch.float32)
            blk.modulation = nn.Parameter(t.contiguous(), requires_grad=False)
            return True
        if sub == "norm3.weight":
            t = dequantize_gguf_tensor(data, scale, qtype, dtype=torch.float32)
            blk.norm3.weight = nn.Parameter(t.contiguous(), requires_grad=False)
            return True
        if sub == "norm3.bias":
            t = dequantize_gguf_tensor(data, scale, qtype, dtype=torch.float32)
            blk.norm3.bias = nn.Parameter(t.contiguous(), requires_grad=False)
            return True

        blk_linears: dict[str, GGUFLinear] = {
            "self_attn.q": blk.self_attn.q,
            "self_attn.k": blk.self_attn.k,
            "self_attn.v": blk.self_attn.v,
            "self_attn.o": blk.self_attn.o,
            "cross_attn.q": blk.cross_attn.q,
            "cross_attn.k": blk.cross_attn.k,
            "cross_attn.v": blk.cross_attn.v,
            "cross_attn.o": blk.cross_attn.o,
            "ffn.0": blk.ffn.fc1,
            "ffn.2": blk.ffn.fc2,
        }
        for prefix, mod in blk_linears.items():
            if sub == f"{prefix}.weight":
                mod.set_gguf_weight(data, scale, qtype, dtype)
                return True
            if sub == f"{prefix}.bias":
                mod.set_bias(dequantize_gguf_tensor(data, scale, qtype, dtype=dtype), dtype)
                return True

        if sub == "self_attn.norm_q.weight":
            blk.self_attn.norm_q.weight = nn.Parameter(
                dequantize_gguf_tensor(data, scale, qtype, dtype=dtype).contiguous(), requires_grad=False
            )
            return True
        if sub == "self_attn.norm_k.weight":
            blk.self_attn.norm_k.weight = nn.Parameter(
                dequantize_gguf_tensor(data, scale, qtype, dtype=dtype).contiguous(), requires_grad=False
            )
            return True
        if sub == "cross_attn.norm_q.weight":
            blk.cross_attn.norm_q.weight = nn.Parameter(
                dequantize_gguf_tensor(data, scale, qtype, dtype=dtype).contiguous(), requires_grad=False
            )
            return True
        if sub == "cross_attn.norm_k.weight":
            blk.cross_attn.norm_k.weight = nn.Parameter(
                dequantize_gguf_tensor(data, scale, qtype, dtype=dtype).contiguous(), requires_grad=False
            )
            return True

    return False


def _build_wan22_dit_from_tensors(
    *,
    dim: int,
    in_channels: int,
    patch_size: tuple[int, int, int],
    ffn_dim: int,
    text_dim: int,
    num_layers: int,
    tensors: Iterable[tuple[str, torch.Tensor, torch.Tensor | None, int]],
    dtype: torch.dtype,
) -> Wan22TI2VDiT:
    """Instantiate `Wan22TI2VDiT`, populate tensors via `_assign_wan_tensor`, and switch to eval mode."""
    model = Wan22TI2VDiT(
        in_channels=in_channels,
        out_channels=in_channels,
        dim=dim,
        ffn_dim=ffn_dim,
        num_heads=dim // 128,
        num_layers=num_layers,
        text_dim=text_dim,
        patch_size=patch_size,
    )
    for name, data, scale, qtype in tensors:
        _assign_wan_tensor(model, name, data, scale, qtype, dtype)
    model.eval()
    return model


def detect_wan22_ti2v_arch(path: str | Path) -> bool:
    """Return True if `path` is a Wan 2.2 TI2V-5B (48-ch) GGUF or safetensors checkpoint."""
    p = Path(path)
    if not p.is_file():
        return False
    suf = p.suffix.lower()
    if suf == ".gguf":
        try:
            hdr = read_gguf_header(p)
            arch = str(hdr.metadata.get("general.architecture", "")).lower()
            pe = hdr.tensors.get("patch_embedding.weight") or hdr.tensors.get("model.diffusion_model.patch_embedding.weight")
            if pe is None:
                return False
            # PyTorch shape (dim, in_channels, pt, ph, pw) -> in_channels == 48 for TI2V-5B
            if len(pe.shape) == 5 and pe.shape[1] == 48 and (arch == ModelFamily.WAN or "blocks.0.self_attn.q.weight" in hdr.tensors):
                return True
        except Exception:
            return False
    elif suf == ".safetensors":
        try:
            tensors, _meta = read_safetensors_header(p, max_header_bytes=DEFAULT_MAX_HEADER_BYTES)
            return has_wan22_ti2v_patch_embedding(tensors)
        except Exception:
            return False
    return False


def load_wan22_ti2v_dit(path: str | Path, dtype: torch.dtype = torch.bfloat16) -> Wan22TI2VDiT:
    """Load Wan 2.2 TI2V-5B DiT from a `.gguf` (Q8_0/Q4_0/F16) or `.safetensors` file on CPU."""
    p = Path(path)
    assert_ram_for_file(str(p), "load_wan22_ti2v_dit", multiplier=1.6)

    if p.suffix.lower() == ".gguf":
        hdr = read_gguf_header(p)
        pe = hdr.tensors.get("patch_embedding.weight") or hdr.tensors.get("model.diffusion_model.patch_embedding.weight")
        if pe is None or len(pe.shape) != 5:
            raise ValueError(f"Not a valid Wan 2.2 GGUF checkpoint: {p}")
        dim, in_ch, pt, ph, pw = pe.shape
        ffn_info = hdr.tensors.get("blocks.0.ffn.0.weight") or hdr.tensors.get("model.diffusion_model.blocks.0.ffn.0.weight")
        ffn_dim = int(ffn_info.shape[0]) if ffn_info is not None else 14336
        te_info = hdr.tensors.get("text_embedding.0.weight") or hdr.tensors.get("model.diffusion_model.text_embedding.0.weight")
        text_dim = int(te_info.shape[1]) if te_info is not None else 4096
        blk_ids = {int(_strip_wan_prefix(k).split(".")[1]) for k in hdr.tensors if _strip_wan_prefix(k).startswith("blocks.")}
        num_layers = max(blk_ids) + 1 if blk_ids else 30

        with open(p, "rb") as fh:
            gguf_tensors = (
                (name, *load_gguf_tensor_raw(fh, hdr, info))
                for name, info in hdr.tensors.items()
            )
            model = _build_wan22_dit_from_tensors(
                dim=dim,
                in_channels=in_ch,
                patch_size=(pt, ph, pw),
                ffn_dim=ffn_dim,
                text_dim=text_dim,
                num_layers=num_layers,
                tensors=gguf_tensors,
                dtype=dtype,
            )
        gc.collect()
        return model

    # Safetensors fallback
    sd = safetensors_load_file(str(p), device="cpu")
    clean = {_strip_wan_prefix(k): v for k, v in sd.items()}
    pe_w = clean["patch_embedding.weight"]
    dim, in_ch, pt, ph, pw = pe_w.shape
    ffn_dim = int(clean["blocks.0.ffn.0.weight"].shape[0])
    text_dim = int(clean["text_embedding.0.weight"].shape[1])
    blk_ids = {int(k.split(".")[1]) for k in clean if k.startswith("blocks.")}
    num_layers = max(blk_ids) + 1 if blk_ids else 30
    model = _build_wan22_dit_from_tensors(
        dim=dim,
        in_channels=in_ch,
        patch_size=(pt, ph, pw),
        ffn_dim=ffn_dim,
        text_dim=text_dim,
        num_layers=num_layers,
        tensors=((k, v, None, 1) for k, v in clean.items()),
        dtype=dtype,
    )
    del sd, clean
    gc.collect()
    return model
