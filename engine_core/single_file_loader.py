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
    tok_files = _find_local_clip_tokenizer_files()
    if tok_files is None:
        return None
    vocab, merges = tok_files

    cfg_dir = _CONFIG_CACHE_DIR / arch
    cfg_dir.mkdir(parents=True, exist_ok=True)

    if arch == "sdxl":
        _write_json(
            cfg_dir / "model_index.json",
            {
                "_class_name": "StableDiffusionXLPipeline",
                "_diffusers_version": "0.36.0",
                "force_zeros_for_empty_prompt": True,
                "scheduler": ["diffusers", "EulerDiscreteScheduler"],
                "text_encoder": ["transformers", "CLIPTextModel"],
                "text_encoder_2": ["transformers", "CLIPTextModelWithProjection"],
                "tokenizer": ["transformers", "CLIPTokenizer"],
                "tokenizer_2": ["transformers", "CLIPTokenizer"],
                "unet": ["diffusers", "UNet2DConditionModel"],
                "vae": ["diffusers", "AutoencoderKL"],
            },
        )
        _write_json(
            cfg_dir / "scheduler" / "scheduler_config.json",
            {
                "_class_name": "EulerDiscreteScheduler",
                "beta_end": 0.012,
                "beta_schedule": "scaled_linear",
                "beta_start": 0.00085,
                "interpolation_type": "linear",
                "num_train_timesteps": 1000,
                "prediction_type": "epsilon",
                "steps_offset": 1,
                "timestep_spacing": "leading",
            },
        )
        _write_json(
            cfg_dir / "text_encoder" / "config.json",
            {
                "architectures": ["CLIPTextModel"],
                "attention_dropout": 0.0,
                "bos_token_id": 0,
                "dropout": 0.0,
                "eos_token_id": 2,
                "hidden_act": "quick_gelu",
                "hidden_size": 768,
                "initializer_factor": 1.0,
                "initializer_range": 0.02,
                "intermediate_size": 3072,
                "layer_norm_eps": 1e-05,
                "max_position_embeddings": 77,
                "model_type": "clip_text_model",
                "num_attention_heads": 12,
                "num_hidden_layers": 12,
                "pad_token_id": 1,
                "projection_dim": 768,
                "vocab_size": 49408,
            },
        )
        _write_json(
            cfg_dir / "text_encoder_2" / "config.json",
            {
                "architectures": ["CLIPTextModelWithProjection"],
                "attention_dropout": 0.0,
                "bos_token_id": 0,
                "dropout": 0.0,
                "eos_token_id": 2,
                "hidden_act": "gelu",
                "hidden_size": 1280,
                "initializer_factor": 1.0,
                "initializer_range": 0.02,
                "intermediate_size": 5120,
                "layer_norm_eps": 1e-05,
                "max_position_embeddings": 77,
                "model_type": "clip_text_model",
                "num_attention_heads": 20,
                "num_hidden_layers": 32,
                "pad_token_id": 1,
                "projection_dim": 1280,
                "vocab_size": 49408,
            },
        )
        _write_json(
            cfg_dir / "unet" / "config.json",
            {
                "_class_name": "UNet2DConditionModel",
                "act_fn": "silu",
                "addition_embed_type": "text_time",
                "addition_embed_type_num_heads": 64,
                "addition_time_embed_dim": 256,
                "attention_head_dim": [5, 10, 20],
                "block_out_channels": [320, 640, 1280],
                "center_input_sample": False,
                "cross_attention_dim": 2048,
                "down_block_types": ["DownBlock2D", "CrossAttnDownBlock2D", "CrossAttnDownBlock2D"],
                "downsample_padding": 1,
                "flip_sin_to_cos": True,
                "freq_shift": 0,
                "in_channels": 4,
                "layers_per_block": 2,
                "mid_block_scale_factor": 1,
                "norm_eps": 1e-05,
                "norm_num_groups": 32,
                "out_channels": 4,
                "projection_class_embeddings_input_dim": 2816,
                "sample_size": 128,
                "transformer_layers_per_block": [1, 2, 10],
                "up_block_types": ["CrossAttnUpBlock2D", "CrossAttnUpBlock2D", "UpBlock2D"],
                "use_linear_projection": True,
            },
        )
        _write_json(
            cfg_dir / "vae" / "config.json",
            {
                "_class_name": "AutoencoderKL",
                "act_fn": "silu",
                "block_out_channels": [128, 256, 512, 512],
                "down_block_types": [
                    "DownEncoderBlock2D",
                    "DownEncoderBlock2D",
                    "DownEncoderBlock2D",
                    "DownEncoderBlock2D",
                ],
                "force_upcast": True,
                "in_channels": 3,
                "latent_channels": 4,
                "layers_per_block": 2,
                "norm_num_groups": 32,
                "out_channels": 3,
                "sample_size": 1024,
                "scaling_factor": 0.13025,
                "up_block_types": [
                    "UpDecoderBlock2D",
                    "UpDecoderBlock2D",
                    "UpDecoderBlock2D",
                    "UpDecoderBlock2D",
                ],
            },
        )
        _write_clip_tokenizer_dir(cfg_dir / "tokenizer", vocab, merges, pad_token="<|endoftext|>")
        _write_clip_tokenizer_dir(cfg_dir / "tokenizer_2", vocab, merges, pad_token="!")
        return cfg_dir

    if arch == "sd15":
        _write_json(
            cfg_dir / "model_index.json",
            {
                "_class_name": "StableDiffusionPipeline",
                "_diffusers_version": "0.36.0",
                "requires_safety_checker": False,
                "safety_checker": [None, None],
                "feature_extractor": [None, None],
                "scheduler": ["diffusers", "EulerAncestralDiscreteScheduler"],
                "text_encoder": ["transformers", "CLIPTextModel"],
                "tokenizer": ["transformers", "CLIPTokenizer"],
                "unet": ["diffusers", "UNet2DConditionModel"],
                "vae": ["diffusers", "AutoencoderKL"],
            },
        )
        _write_json(
            cfg_dir / "scheduler" / "scheduler_config.json",
            {
                "_class_name": "EulerAncestralDiscreteScheduler",
                "beta_end": 0.012,
                "beta_schedule": "scaled_linear",
                "beta_start": 0.00085,
                "num_train_timesteps": 1000,
                "prediction_type": "epsilon",
                "steps_offset": 1,
                "timestep_spacing": "leading",
            },
        )
        _write_json(
            cfg_dir / "text_encoder" / "config.json",
            {
                "architectures": ["CLIPTextModel"],
                "attention_dropout": 0.0,
                "bos_token_id": 0,
                "dropout": 0.0,
                "eos_token_id": 2,
                "hidden_act": "quick_gelu",
                "hidden_size": 768,
                "initializer_factor": 1.0,
                "initializer_range": 0.02,
                "intermediate_size": 3072,
                "layer_norm_eps": 1e-05,
                "max_position_embeddings": 77,
                "model_type": "clip_text_model",
                "num_attention_heads": 12,
                "num_hidden_layers": 12,
                "pad_token_id": 1,
                "projection_dim": 768,
                "vocab_size": 49408,
            },
        )
        _write_json(
            cfg_dir / "unet" / "config.json",
            {
                "_class_name": "UNet2DConditionModel",
                "act_fn": "silu",
                "attention_head_dim": 8,
                "block_out_channels": [320, 640, 1280, 1280],
                "center_input_sample": False,
                "cross_attention_dim": 768,
                "down_block_types": [
                    "CrossAttnDownBlock2D",
                    "CrossAttnDownBlock2D",
                    "CrossAttnDownBlock2D",
                    "DownBlock2D",
                ],
                "downsample_padding": 1,
                "flip_sin_to_cos": True,
                "freq_shift": 0,
                "in_channels": 4,
                "layers_per_block": 2,
                "mid_block_scale_factor": 1,
                "norm_eps": 1e-05,
                "norm_num_groups": 32,
                "out_channels": 4,
                "sample_size": 64,
                "up_block_types": [
                    "UpBlock2D",
                    "CrossAttnUpBlock2D",
                    "CrossAttnUpBlock2D",
                    "CrossAttnUpBlock2D",
                ],
            },
        )
        _write_json(
            cfg_dir / "vae" / "config.json",
            {
                "_class_name": "AutoencoderKL",
                "act_fn": "silu",
                "block_out_channels": [128, 256, 512, 512],
                "down_block_types": [
                    "DownEncoderBlock2D",
                    "DownEncoderBlock2D",
                    "DownEncoderBlock2D",
                    "DownEncoderBlock2D",
                ],
                "in_channels": 3,
                "latent_channels": 4,
                "layers_per_block": 2,
                "norm_num_groups": 32,
                "out_channels": 3,
                "sample_size": 512,
                "scaling_factor": 0.18215,
                "up_block_types": [
                    "UpDecoderBlock2D",
                    "UpDecoderBlock2D",
                    "UpDecoderBlock2D",
                    "UpDecoderBlock2D",
                ],
            },
        )
        _write_clip_tokenizer_dir(cfg_dir / "tokenizer", vocab, merges, pad_token="<|endoftext|>")
        return cfg_dir

    return None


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
