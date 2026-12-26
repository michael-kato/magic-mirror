"""Offline-capable single-file Diffusers loader for local SDXL and SD 1.5 checkpoints.

Allows loading local ``.safetensors`` / ``.ckpt`` checkpoints (Pony, Illustrious, Nova3DCG,
SDXL, SD 1.5, etc.) directly through ``diffusers`` without requiring ComfyUI or internet
downloads when CLIP tokenizer files are available locally.
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

import torch

from engine_core.diffusers_config_templates import (
    DIFFUSERS_CONFIG_TEMPLATES,
    DIFFUSERS_TOKENIZER_SPECS,
)
from native_runtime.safetensors_io import DEFAULT_MAX_HEADER_BYTES, read_safetensors_header

_APP_DIR = Path(__file__).resolve().parent.parent
_CONFIG_CACHE_DIR = _APP_DIR / ".cache" / "diffusers_configs"


def detect_single_file_arch(model_path: str | Path) -> str | None:
    """Inspect a local checkpoint and return ``'sdxl'``, ``'sd15'``, or ``None``."""
    p = Path(model_path)
    suf = p.suffix.lower()
    if suf not in (".safetensors", ".ckpt") or not p.is_file():
        return None

    name_l = p.name.lower()
    if suf == ".safetensors":
        try:
            tensors, _meta = read_safetensors_header(p, max_header_bytes=DEFAULT_MAX_HEADER_BYTES)
        except Exception:
            tensors = {}
        if tensors:
            keys = tensors.keys()
            # SDXL checkpoints contain dual text encoders (conditioner.embedders.1.*) and/or label_emb
            has_sdxl_te2 = any(
                k.startswith("conditioner.embedders.1.")
                or k.startswith("model.diffusion_model.label_emb.")
                for k in keys
            )
            has_unet = any(
                k.startswith("model.diffusion_model.input_blocks.")
                or k.startswith("down_blocks.")
                for k in keys
            )
            if has_sdxl_te2 and has_unet:
                return "sdxl"
            has_sd15_te = any(
                k.startswith("cond_stage_model.transformer.text_model.")
                or k.startswith("cond_stage_model.model.")
                for k in keys
            )
            if has_sd15_te and has_unet:
                return "sd15"
            return None

    # Fallback heuristic for legacy .ckpt files (pickle-based)
    if any(tok in name_l for tok in ("sdxl", "xl", "pony", "illustrious", "nova", "catalyst")):
        return "sdxl"
    if any(tok in name_l for tok in ("sd15", "v1-5", "v1_5", "sd1.5", "dreamshaper", "realisticvision")):
        return "sd15"
    return None


def _find_local_clip_tokenizer_files() -> tuple[Path, Path] | None:
    """Locate OpenAI CLIP ``vocab.json`` and ``merges.txt`` anywhere in local HF cache or model roots."""
    candidates: list[Path] = []
    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")).expanduser()
    candidates.append(hf_home / "hub")

    roots_cfg = _APP_DIR / "model_roots.json"
    if roots_cfg.is_file():
        try:
            raw = json.loads(roots_cfg.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                for entry in raw:
                    rp = Path(str(entry)).expanduser()
                    candidates.append(rp)
                    candidates.append(rp.parent)
        except Exception:
            pass

    seen: set[Path] = set()
    for base in candidates:
        try:
            resolved = base.resolve()
        except OSError:
            continue
        if resolved in seen or not resolved.is_dir():
            continue
        seen.add(resolved)

        # Fast-path well-known ComfyUI tokenizer location first
        for direct in (
            resolved / "comfy" / "sd1_tokenizer",
            resolved / "tokenizer",
        ):
            v = direct / "vocab.json"
            m = direct / "merges.txt"
            if v.is_file() and m.is_file():
                return v, m

        # Search cached HF snapshots (skip unrelated large subtrees)
        if resolved.name == "hub":
            for model_dir in sorted(resolved.iterdir()):
                if not model_dir.is_dir():
                    continue
                ml = model_dir.name.lower()
                if not any(tok in ml for tok in ("stable-diffusion", "clip", "sdxl")):
                    continue
                snaps = model_dir / "snapshots"
                if not snaps.is_dir():
                    continue
                for snap in sorted(snaps.iterdir()):
                    for sub in ("tokenizer", "tokenizer_2", "."):
                        tdir = snap / sub
                        v = tdir / "vocab.json"
                        m = tdir / "merges.txt"
                        if v.is_file() and m.is_file():
                            return v, m
    return None


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _write_clip_tokenizer_dir(target_dir: Path, vocab: Path, merges: Path, *, pad_token: str) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(vocab, target_dir / "vocab.json")
    shutil.copy2(merges, target_dir / "merges.txt")
    _write_json(
        target_dir / "tokenizer_config.json",
        {
            "bos_token": "<|startoftext|>",
            "eos_token": "<|endoftext|>",
            "pad_token": pad_token,
            "unk_token": "<|endoftext|>",
            "model_max_length": 77,
            "tokenizer_class": "CLIPTokenizer",
        },
    )
    _write_json(
        target_dir / "special_tokens_map.json",
        {
            "bos_token": "<|startoftext|>",
            "eos_token": "<|endoftext|>",
            "pad_token": pad_token,
            "unk_token": "<|endoftext|>",
        },
    )


def ensure_local_diffusers_config(arch: str) -> Path | None:
    """Materialize a minimal offline diffusers config folder for ``'sdxl'`` or ``'sd15'``."""
    templates = DIFFUSERS_CONFIG_TEMPLATES.get(arch)
    tokenizer_specs = DIFFUSERS_TOKENIZER_SPECS.get(arch)
    if templates is None or tokenizer_specs is None:
        return None
    tok_files = _find_local_clip_tokenizer_files()
    if tok_files is None:
        return None
    vocab, merges = tok_files

    cfg_dir = _CONFIG_CACHE_DIR / arch
    cfg_dir.mkdir(parents=True, exist_ok=True)

    for rel_path, payload in templates.items():
        _write_json(cfg_dir / rel_path, payload)
    for tok_dir, pad_token in tokenizer_specs:
        _write_clip_tokenizer_dir(cfg_dir / tok_dir, vocab, merges, pad_token=pad_token)
    return cfg_dir


def load_single_file_diffusers_pipeline(
    model_path: str | Path,
    arch: str,
    *,
    target_dtype: torch.dtype,
    allow_online: bool = False,
) -> Any:
    """Load an SDXL or SD 1.5 single-file checkpoint via ``diffusers``."""
    from diffusers import StableDiffusionPipeline, StableDiffusionXLPipeline

    pipe_cls = StableDiffusionXLPipeline if arch == "sdxl" else StableDiffusionPipeline
    local_cfg = ensure_local_diffusers_config(arch)

    kwargs: dict[str, Any] = {
        "torch_dtype": target_dtype,
        "local_files_only": (local_cfg is not None) or (not allow_online),
    }
    if local_cfg is not None:
        kwargs["config"] = str(local_cfg)

    prev_hf_offline = os.environ.get("HF_HUB_OFFLINE")
    try:
        if allow_online and local_cfg is None:
            os.environ["HF_HUB_OFFLINE"] = "0"
        return pipe_cls.from_single_file(str(model_path), **kwargs)
    finally:
        if allow_online and local_cfg is None:
            if prev_hf_offline is None:
                os.environ.pop("HF_HUB_OFFLINE", None)
            else:
                os.environ["HF_HUB_OFFLINE"] = prev_hf_offline
