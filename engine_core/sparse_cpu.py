"""In-memory Sparse CPU compression for any currently loaded image model.

Overrides the currently loaded model's denoiser weights in RAM (never modifying files on disk)
using selective INT8 dynamic quantization (preserving sensitive AdaLN / time-embedding layers
in FP32) plus optional structured MLP neuron pruning for fast low-resolution CPU rendering.
"""
from __future__ import annotations

import gc
import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn


@dataclass(frozen=True)
class SparseCompressionReport:
    """Summary of an in-place Sparse CPU compression pass on the active model."""

    model_name: str
    arch: str
    sparsity_pct: float
    quantized_layers: int
    pruned_layers: int
    orig_bytes_mb: float
    compressed_bytes_mb: float
    elapsed_s: float
    recommended_size: int

    @property
    def summary(self) -> str:
        parts = [f"INT8 ({self.quantized_layers} layers)"]
        if self.sparsity_pct > 0.0:
            parts.append(f"{self.sparsity_pct:.0f}% MLP pruned")
        return (
            f"Sparse CPU override active on {self.model_name}: "
            f"{' + '.join(parts)} · {self.orig_bytes_mb:.0f} MB → {self.compressed_bytes_mb:.0f} MB "
            f"in {self.elapsed_s:.1f}s (reload model to restore full weights)"
        )


def _estimate_module_bytes(module: nn.Module) -> int:
    total = 0
    seen: set[int] = set()
    for p in module.parameters():
        if id(p) not in seen:
            seen.add(id(p))
            total += p.numel() * p.element_size()
    for b in module.buffers():
        if id(b) not in seen:
            seen.add(id(b))
            total += b.numel() * b.element_size()
    # Account for packed quantized weights inside DynamicQuantizedLinear modules
    for sub in module.modules():
        if hasattr(sub, "_packed_params") and hasattr(sub, "weight"):
            try:
                w = sub.weight()
                total += w.numel() * w.element_size()
            except Exception:
                pass
    return total


def _prune_gpt2_ffn(mlp: nn.Module, keep_ratio: float) -> bool:
    """Physically slice the lowest-energy hidden neurons from a 2-layer GPT2FeedForward MLP."""
    l1 = getattr(mlp, "layer1", None)
    l2 = getattr(mlp, "layer2", None)
    if not isinstance(l1, nn.Linear) or not isinstance(l2, nn.Linear):
        return False
    w1 = l1.weight.data
    w2 = l2.weight.data
    d_ff = int(w1.shape[0])
    if d_ff <= 64 or w2.shape[1] != d_ff:
        return False
    k = max(64, (int(round(d_ff * keep_ratio)) // 16) * 16)
    if k >= d_ff:
        return False

    scores = w1.float().norm(dim=1) * w2.float().norm(dim=0)
    keep_idx = torch.topk(scores, k=k, largest=True, sorted=False).indices.sort().values

    new_l1 = nn.Linear(int(w1.shape[1]), k, bias=(l1.bias is not None), dtype=w1.dtype)
    new_l2 = nn.Linear(k, int(w2.shape[0]), bias=(l2.bias is not None), dtype=w2.dtype)
    new_l1.weight.data.copy_(w1[keep_idx])
    new_l2.weight.data.copy_(w2[:, keep_idx])
    if l1.bias is not None and new_l1.bias is not None:
        new_l1.bias.data.copy_(l1.bias.data[keep_idx])
    if l2.bias is not None and new_l2.bias is not None:
        new_l2.bias.data.copy_(l2.bias.data)

    mlp.layer1 = new_l1
    mlp.layer2 = new_l2
    return True


def _prune_diffusers_ffn(ff: nn.Module, keep_ratio: float) -> bool:
    """Physically slice hidden neurons from a diffusers FeedForward (GEGLU / GELU) block."""
    net = getattr(ff, "net", None)
    if not isinstance(net, nn.ModuleList) or len(net) < 3:
        return False
    act_mod = net[0]
    out_lin = net[2]
    proj = getattr(act_mod, "proj", None)
    if not isinstance(proj, nn.Linear) or not isinstance(out_lin, nn.Linear):
        return False

    w1 = proj.weight.data
    w2 = out_lin.weight.data
    d_inner = int(out_lin.in_features)
    is_gated = int(w1.shape[0]) == 2 * d_inner
    if not is_gated and int(w1.shape[0]) != d_inner:
        return False
    if d_inner <= 64:
        return False

    k = max(64, (int(round(d_inner * keep_ratio)) // 16) * 16)
    if k >= d_inner:
        return False

    if is_gated:
        w1_a, w1_b = w1[:d_inner], w1[d_inner:]
        scores = (w1_a.float().norm(dim=1) + w1_b.float().norm(dim=1)) * w2.float().norm(dim=0)
        keep_idx = torch.topk(scores, k=k, largest=True, sorted=False).indices.sort().values
        proj_idx = torch.cat([keep_idx, keep_idx + d_inner], dim=0)
        new_out_dim = 2 * k
    else:
        scores = w1.float().norm(dim=1) * w2.float().norm(dim=0)
        keep_idx = torch.topk(scores, k=k, largest=True, sorted=False).indices.sort().values
        proj_idx = keep_idx
        new_out_dim = k

    new_proj = nn.Linear(int(w1.shape[1]), new_out_dim, bias=(proj.bias is not None), dtype=w1.dtype)
    new_out = nn.Linear(k, int(w2.shape[0]), bias=(out_lin.bias is not None), dtype=w2.dtype)
    new_proj.weight.data.copy_(w1[proj_idx])
    new_out.weight.data.copy_(w2[:, keep_idx])
    if proj.bias is not None and new_proj.bias is not None:
        new_proj.bias.data.copy_(proj.bias.data[proj_idx])
    if out_lin.bias is not None and new_out.bias is not None:
        new_out.bias.data.copy_(out_lin.bias.data)

    act_mod.proj = new_proj
    net[2] = new_out
    return True


def _quantize_linear_int8(module: nn.Module) -> nn.Module:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        return torch.ao.quantization.quantize_dynamic(module, {nn.Linear}, dtype=torch.qint8)


def compress_loaded_model_for_cpu(
    engine: Any,
    *,
    sparsity: float = 0.0,
    quantize_int8: bool = True,
    emit: Callable[[dict[str, Any]], None] | None = None,
) -> SparseCompressionReport:
    """
    Override the currently loaded image model in RAM with a fast Sparse CPU INT8 build.

    - Preserves AdaLN modulation / time embeddings / convolutions in FP32 so outputs stay coherent.
    - Never touches checkpoint files on disk; reload the model to restore full weights.
    """
    pipe = getattr(engine, "pipe", None)
    if pipe is None:
        raise RuntimeError("Load a local image model first before compressing for CPU.")
    if getattr(pipe, "is_hosted", False):
        raise RuntimeError("Free Hosted models run remotely and cannot be compressed locally.")
    if getattr(pipe, "is_builtin", False):
        raise RuntimeError("Built-in CPU is already a procedural stub — load a real local model (e.g. Anima or SDXL) first.")
    if getattr(pipe, "is_video_model", False):
        raise RuntimeError("Sparse CPU override currently targets loaded image models (Anima/Cosmos or SDXL/SD 1.5).")

    sparsity_clamped = max(0.0, min(0.65, float(sparsity)))
    keep_ratio = 1.0 - sparsity_clamped
    model_name = Path(str(engine.model_id or "model")).name
    t0 = time.perf_counter()

    if emit:
        emit({"type": "status", "message": f"Compressing {model_name} in RAM for fast low-res CPU…"})

    # Clear active sculptor hooks before swapping Linear modules
    if hasattr(engine, "sculptor"):
        engine.sculptor.clear_hooks()

    quantized_layers = 0
    pruned_layers = 0
    orig_bytes = 0
    comp_bytes = 0
    recommended_size = 256

    if getattr(pipe, "is_native_local", False) and hasattr(pipe, "dit"):
        dit = pipe.dit
        dit.to(device="cpu", dtype=torch.float32)
        if getattr(pipe, "text_encoder", None) is not None:
            pipe.text_encoder.to(device="cpu", dtype=torch.float32)
        if getattr(pipe, "vae", None) is not None:
            pipe.vae.to(device="cpu")
        if getattr(pipe, "tae", None) is not None:
            pipe.tae.to(device="cpu")
        pipe.device = torch.device("cpu")
        pipe.dtype = torch.float32
        pipe.cpu_decode_default = True
        if hasattr(pipe, "_cond_cache"):
            pipe._cond_cache.clear()

        orig_bytes = _estimate_module_bytes(dit)
        blocks = getattr(dit, "blocks", [])
        for blk in blocks:
            sa = getattr(blk, "self_attn", None)
            if sa is not None and hasattr(sa, "invalidate_fused_qkv"):
                sa.invalidate_fused_qkv()
            if sparsity_clamped > 0.0:
                mlp = getattr(blk, "mlp", None)
                if mlp is not None and _prune_gpt2_ffn(mlp, keep_ratio):
                    pruned_layers += 1
            if quantize_int8:
                # Preserve adaln_modulation_* in FP32 so faces & structure stay crisp!
                for attr in ("self_attn", "cross_attn", "mlp"):
                    sub = getattr(blk, attr, None)
                    if sub is not None:
                        n_lin = sum(1 for m in sub.modules() if isinstance(m, nn.Linear))
                        setattr(blk, attr, _quantize_linear_int8(sub))
                        quantized_layers += n_lin
        comp_bytes = _estimate_module_bytes(dit)
        arch_label = "Cosmos DiT · Sparse CPU INT8"
        recommended_size = 256
    else:
        denoiser = getattr(pipe, "unet", None) or getattr(pipe, "transformer", None)
        if denoiser is None or not isinstance(denoiser, nn.Module):
            raise RuntimeError(f"Loaded pipeline {pipe.__class__.__name__} has no supported UNet/DiT denoiser.")

        # Move full diffusers pipeline cleanly to CPU FP32
        if hasattr(pipe, "to"):
            pipe.to(device="cpu", dtype=torch.float32)
        orig_bytes = _estimate_module_bytes(denoiser)

        if sparsity_clamped > 0.0:
            for _name, mod in list(denoiser.named_modules()):
                if mod.__class__.__name__ == "FeedForward":
                    if _prune_diffusers_ffn(mod, keep_ratio):
                        pruned_layers += 1

        if quantize_int8:
            for name, mod in list(denoiser.named_modules()):
                if any(tok in name for tok in ("attentions", "transformer_blocks", "ff")):
                    for child_name, child in list(mod.named_children()):
                        if isinstance(child, nn.Linear) and child.in_features >= 256 and child.out_features >= 256:
                            setattr(mod, child_name, _quantize_linear_int8(child))
                            quantized_layers += 1

        comp_bytes = _estimate_module_bytes(denoiser)
        base_arch = str((engine.capabilities or {}).get("arch") or "UNet")
        arch_label = f"{base_arch} · Sparse CPU INT8"
        recommended_size = 384 if engine.family == "sdxl" else 256

    # Switch engine cleanly to CPU mode and release any GPU VRAM
    engine.device = "cpu"
    engine.dtype = torch.float32
    engine.default_fp16 = torch.float32
    engine.device_name = "CPU"
    engine.active_offload = "cpu"
    engine._cached_vram_gb = (None, None)

    caps = dict(engine.capabilities or {})
    caps["arch"] = arch_label
    caps["cpu_decode_default"] = True
    caps["sparse_cpu_compressed"] = True
    caps["sparse_cpu_sparsity_pct"] = round(sparsity_clamped * 100.0, 1)
    caps["default_size"] = recommended_size
    caps["default_width"] = recommended_size
    caps["default_height"] = recommended_size
    engine.capabilities = caps

    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass

    elapsed_s = round(time.perf_counter() - t0, 2)
    report = SparseCompressionReport(
        model_name=model_name,
        arch=arch_label,
        sparsity_pct=round(sparsity_clamped * 100.0, 1),
        quantized_layers=quantized_layers,
        pruned_layers=pruned_layers,
        orig_bytes_mb=round(orig_bytes / (1024 * 1024), 1),
        compressed_bytes_mb=round(comp_bytes / (1024 * 1024), 1),
        elapsed_s=elapsed_s,
        recommended_size=recommended_size,
    )
    engine.status_message = f"Ready — {model_name} (Sparse CPU · {report.compressed_bytes_mb:.0f} MB)"
    return report
