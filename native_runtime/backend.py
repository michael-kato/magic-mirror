"""
Self-contained native local backend for Magic Mirror.
Standalone pure-PyTorch runtime — loads local Cosmos checkpoints, Qwen3-0.6B / OldT5-XXL, and WanVAE
directly with PyTorch + safetensors.
"""
from __future__ import annotations

import gc
import json
import os
import queue
import stat
import struct
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

# Ensure AMD MIOpen never launches exhaustive 3D-conv autotuning that can wedge RDNA3 MES queues
os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")

from logging_utils import log_warning
from prompt_probe import get_family_presets
from resource_guard import (
    PreflightParams,
    ResourceGuard,
    apply_safe_vram_ceiling,
    assert_memory_safe,
    protect_host_from_oom,
)

from .cosmos_dit import CosmosImageDiT, load_cosmos_image_dit
from .cosmos_video import CosmosPredict2VideoDiT, load_cosmos_video_dit, sample_cosmos_video_streaming
from .qwen3 import Qwen3TextEncoder, load_qwen3_encoder
from .sampler import CancelledError, FlowSamplingConfig, VideoSamplingConfig, _UNSET, sample_flow_streaming
from .t5_old import OldT5XXLEncoder, find_oldt5_path, load_oldt5_xxl
from .taew21 import TAEW21Decoder, find_taew21_path, load_taew21
from .umt5 import UMT5XXLEncoder, find_umt5_path, load_umt5_xxl
from .wan22_dit import Wan22TI2VDiT, detect_wan22_ti2v_arch, load_wan22_ti2v_dit, sample_wan22_video_streaming
from .wan22_vae import Wan22LatentFormat, Wan22VAE, find_wan22_vae_path, latent_video_to_rgb_48ch_u8_gpu, load_wan22_vae
from .wan_vae import Wan21LatentFormat, WanVAE, latent_to_rgb_pils, load_wan_vae

# Model data folders (reads .safetensors weights directly; add extra roots via MAGIC_MIRROR_MODEL_ROOTS)
_APP_DIR = Path(__file__).resolve().parent.parent
_USER_MODELS_ROOT = Path.home() / "models"


def _extra_model_roots() -> list[Path]:
    roots: list[Path] = []
    env_val = os.environ.get("MAGIC_MIRROR_MODEL_ROOTS", "")
    for raw in env_val.split(":"):
        if raw.strip():
            roots.append(Path(raw.strip()).expanduser())
    cfg = _APP_DIR / "model_roots.json"
    if cfg.is_file():
        try:
            data = json.loads(cfg.read_text(encoding="utf-8"))
            if isinstance(data, list):
                roots.extend(Path(str(p)).expanduser() for p in data if str(p).strip())
        except Exception:
            pass
    return roots


_BASE_ROOTS = [_USER_MODELS_ROOT, _APP_DIR / "models", *_extra_model_roots()]

LOCAL_MODEL_DIRS = [
    _USER_MODELS_ROOT,
    _APP_DIR / "models",
    *[r / "diffusion_models" for r in _BASE_ROOTS],
    *[r / "checkpoints" for r in _BASE_ROOTS],
]
LOCAL_TEXT_ENCODER_DIRS = [
    *[r / "text_encoders" for r in _BASE_ROOTS],
    *[r / "clip" for r in _BASE_ROOTS],
]
LOCAL_VAE_DIRS = [
    *[r / "vae" for r in _BASE_ROOTS],
]


_ASSET_FILE_EXTS: tuple[str, ...] = (".safetensors", ".pt", ".ckpt", ".bin", ".gguf")
_TEXT_ENCODER_EXTS: tuple[str, ...] = (".safetensors", ".pt", ".bin", ".gguf")
_VAE_EXTS: tuple[str, ...] = (".safetensors", ".pt", ".bin")

_COSMOS_X_EMB_SUFFIX = "x_embedder.proj.1.weight"
_COSMOS_LLM_ADAPTER_SUFFIX = "llm_adapter.blocks.0.cross_attn.q_proj.weight"
_COSMOS_VIDEO_SUFFIX = "blocks.0.mlp.layer1.weight"
_COSMOS_X_EMB_BYTES = b'x_embedder.proj.1.weight"'
_WAN_PATCH_EMB_BYTES = b'patch_embedding.weight"'
_VALID_NATIVE_ARCHES = (None, "cosmos_image", "cosmos_video", "wan22_video")

_ARCH_CACHE_PATH: Path = _APP_DIR / ".cache" / "native_arch_cache.json"
_ARCH_CACHE_VERSION = 1
_arch_cache_lock = threading.Lock()
_arch_cache: dict[str, dict[str, Any]] | None = None
_arch_cache_dirty = False


def _reset_arch_cache_memory() -> None:
    """Clear the in-memory architecture cache (mainly for tests and warm-restart benchmarks)."""
    global _arch_cache, _arch_cache_dirty
    with _arch_cache_lock:
        _arch_cache = None
        _arch_cache_dirty = False


def _load_arch_cache_locked() -> dict[str, dict[str, Any]]:
    global _arch_cache
    if _arch_cache is not None:
        return _arch_cache
    entries: dict[str, dict[str, Any]] = {}
    cache_path = _ARCH_CACHE_PATH
    if cache_path.is_file():
        try:
            raw = json.loads(cache_path.read_text(encoding="utf-8"))
            if (
                isinstance(raw, dict)
                and raw.get("version") == _ARCH_CACHE_VERSION
                and isinstance(raw.get("entries"), dict)
            ):
                for k, v in raw["entries"].items():
                    if (
                        isinstance(k, str)
                        and isinstance(v, dict)
                        and isinstance(v.get("mtime_ns"), int)
                        and isinstance(v.get("size"), int)
                        and v.get("arch") in _VALID_NATIVE_ARCHES
                    ):
                        entries[k] = {
                            "mtime_ns": v["mtime_ns"],
                            "size": v["size"],
                            "arch": v["arch"],
                        }
        except Exception:
            entries = {}
    _arch_cache = entries
    return _arch_cache


def _save_arch_cache_locked() -> None:
    global _arch_cache_dirty
    if not _arch_cache_dirty or _arch_cache is None:
        return
    cache_path = _ARCH_CACHE_PATH
    tmp_path: str | None = None
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(
            {"version": _ARCH_CACHE_VERSION, "entries": _arch_cache},
            separators=(",", ":"),
        )
        fd, tmp_path = tempfile.mkstemp(prefix=".native_arch_cache_", suffix=".tmp", dir=str(cache_path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
        except Exception:
            try:
                os.close(fd)
            except OSError:
                pass
            raise
        os.replace(tmp_path, cache_path)
        tmp_path = None
        _arch_cache_dirty = False
    except Exception:
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def flush_arch_cache() -> None:
    """Persist any pending in-memory architecture cache updates to disk."""
    with _arch_cache_lock:
        _save_arch_cache_locked()


def _read_safetensors_keys(path: Path) -> set[str]:
    if path.suffix.lower() != ".safetensors" or not path.is_file():
        return set()
    try:
        with open(path, "rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            if hdr_len > 64 * 1024 * 1024:
                return set()
            hdr = json.loads(f.read(hdr_len))
        if not isinstance(hdr, dict):
            return set()
        hdr.pop("__metadata__", None)
        return set(hdr.keys())
    except Exception:
        return set()


def _inspect_safetensors_arch(path: Path) -> str | None:
    """Inspect a safetensors header directly for the three native Cosmos key suffixes."""
    try:
        with open(path, "rb") as f:
            len_bytes = f.read(8)
            if len(len_bytes) < 8:
                return None
            hdr_len = struct.unpack("<Q", len_bytes)[0]
            if hdr_len == 0 or hdr_len > 64 * 1024 * 1024:
                return None
            raw = f.read(hdr_len)
            if len(raw) < hdr_len:
                return None
        # Fast-path bytes pre-filter: without unicode escapes, any JSON key ending with
        # x_embedder.proj.1.weight or patch_embedding.weight must contain the verbatim ASCII bytes.
        if _COSMOS_X_EMB_BYTES not in raw and _WAN_PATCH_EMB_BYTES not in raw and b"\\u" not in raw:
            return None
        hdr = json.loads(raw)
        if not isinstance(hdr, dict):
            return None
        has_x_emb = False
        has_llm_adapter = False
        has_cosmos_vid = False
        for k, entry in hdr.items():
            if k == "__metadata__":
                continue
            if k in ("patch_embedding.weight", "model.diffusion_model.patch_embedding.weight"):
                if isinstance(entry, dict):
                    shape = entry.get("shape")
                    if isinstance(shape, list) and len(shape) == 5 and shape[1] == 48:
                        return "wan22_video"
            if not has_x_emb and k.endswith(_COSMOS_X_EMB_SUFFIX):
                has_x_emb = True
            if not has_llm_adapter and k.endswith(_COSMOS_LLM_ADAPTER_SUFFIX):
                has_llm_adapter = True
            if not has_cosmos_vid and k.endswith(_COSMOS_VIDEO_SUFFIX):
                has_cosmos_vid = True
            if has_x_emb and has_llm_adapter:
                return "cosmos_image"
        if not has_x_emb:
            return None
        if has_cosmos_vid:
            return "cosmos_video"
        return None
    except Exception:
        return None


def _detect_native_arch(model_path: str, *, _defer_save: bool = False) -> str | None:
    """Return 'cosmos_image', 'cosmos_video', 'wan22_video', or None if not natively supported."""
    global _arch_cache_dirty
    p = Path(model_path)
    suf = p.suffix.lower()
    if suf not in (".safetensors", ".gguf"):
        return None
    try:
        st = p.stat()
    except OSError:
        return None
    if not stat.S_ISREG(st.st_mode):
        return None

    try:
        resolved = str(p.resolve())
    except OSError:
        resolved = str(p)
    mtime_ns = st.st_mtime_ns
    size = st.st_size

    with _arch_cache_lock:
        cache = _load_arch_cache_locked()
        entry = cache.get(resolved)
        if entry is not None and entry["mtime_ns"] == mtime_ns and entry["size"] == size:
            return entry["arch"]

    if suf == ".gguf":
        arch: str | None = "wan22_video" if detect_wan22_ti2v_arch(p) else None
    else:
        arch = _inspect_safetensors_arch(p)

    with _arch_cache_lock:
        cache = _load_arch_cache_locked()
        cache[resolved] = {"mtime_ns": mtime_ns, "size": size, "arch": arch}
        _arch_cache_dirty = True
        if not _defer_save:
            _save_arch_cache_locked()
    return arch


def is_native_supported(model_path: str) -> bool:
    """Return True if this local checkpoint is supported natively with pure PyTorch."""
    return _detect_native_arch(model_path) is not None


def _scan_asset_files(dirs: list[Path], extensions: tuple[str, ...] = _ASSET_FILE_EXTS) -> list[Path]:
    files: list[Path] = []
    for d in dirs:
        if d.is_dir():
            for f in sorted(d.iterdir()):
                if f.is_file() and f.suffix.lower() in extensions:
                    files.append(f)
    return files


def _find_matching_file(
    dirs: list[Path],
    preferred_substrings: list[str],
    scanned_files: list[Path] | None = None,
) -> str | None:
    files = scanned_files if scanned_files is not None else _scan_asset_files(dirs, _ASSET_FILE_EXTS)
    for sub in preferred_substrings:
        sub_l = sub.lower()
        for f in files:
            if sub_l in f.name.lower():
                return str(f)
    return str(files[0]) if files else None


def list_local_text_encoders(scanned_files: list[Path] | None = None) -> list[dict[str, str]]:
    files = scanned_files if scanned_files is not None else _scan_asset_files(LOCAL_TEXT_ENCODER_DIRS, _TEXT_ENCODER_EXTS)
    seen: set[str] = set()
    out: list[dict[str, str]] = []
    for f in files:
        if f.suffix.lower() in _TEXT_ENCODER_EXTS and f.name not in seen:
            seen.add(f.name)
            out.append({"name": f.name, "path": str(f)})
    return out


def list_local_vaes(scanned_files: list[Path] | None = None) -> list[dict[str, str]]:
    files = scanned_files if scanned_files is not None else _scan_asset_files(LOCAL_VAE_DIRS, _VAE_EXTS)
    seen: set[str] = set()
    out: list[dict[str, str]] = []
    for f in files:
        if f.suffix.lower() not in _VAE_EXTS:
            continue
        # Keep preview-only TAE decoders separate from full archival VAEs
        nl = f.name.lower()
        if "taew2" in nl or "lighttae" in nl:
            continue
        if f.name not in seen:
            seen.add(f.name)
            out.append({"name": f.name, "path": str(f)})
    return out


def classify_local_model(
    path: Path,
    text_encoder_files: list[Path] | None = None,
    vae_files: list[Path] | None = None,
    *,
    _defer_cache_save: bool = False,
) -> dict[str, Any]:
    name_l = path.name.lower()
    stem = path.stem.strip()
    try:
        st = path.stat()
        size_gb = round(st.st_size / (1024**3), 2) if stat.S_ISREG(st.st_mode) else 0.0
    except OSError:
        size_gb = 0.0
    native_arch = _detect_native_arch(str(path), _defer_save=_defer_cache_save)
    native_ok = native_arch is not None

    if native_arch == "wan22_video":
        te_search_dirs = [*LOCAL_TEXT_ENCODER_DIRS, path.parent] if text_encoder_files is None else LOCAL_TEXT_ENCODER_DIRS
        vae_search_dirs = [*LOCAL_VAE_DIRS, path.parent] if vae_files is None else LOCAL_VAE_DIRS
        return {
            "id": str(path),
            "name": f"[Native Video] {stem}",
            "family": "wan22_video",
            "native_supported": True,
            "local_kind": "diffusion_model",
            "input_kind": "video",
            "modality": "video",
            "clip_type": "WAN",
            "spatial_stride": 32,
            "default_text_encoder": find_umt5_path(te_search_dirs, scanned_files=text_encoder_files),
            "default_vae": find_wan22_vae_path(vae_search_dirs, scanned_files=vae_files),
            "default_steps": 24,
            "default_cfg": 5.0,
            "default_size": 832,
            "default_width": 832,
            "default_height": 480,
            "default_frames": 25,
            "default_fps": 24,
            "default_teacache": False,
            "default_negative_prompt": get_family_presets("wan")["default_negative"],
            "default_scheduler": "euler",
            "size_gb": size_gb,
            "notes": (
                f"Standalone PyTorch Wan 2.2 TI2V-5B ({size_gb:.1f} GB) + UMT5-XXL (CPU RAM) + 48-ch Wan 2.2 VAE. "
                "Supports both Image-to-Video and Text-to-Video comfortably on 16 GB VRAM."
            ),
        }

    if native_arch == "cosmos_video" or "cosmos" in name_l:
        # Cosmos 720p checkpoints degrade severely below ~480p (out-of-distribution spatial patch count).
        # 832x480 @ 17f (7,800 tokens) keeps crisp native quality while staying strictly <= 9,000 tokens on 16 GB GPUs.
        is_720p = "720p" in name_l
        def_w, def_h, def_fr = (832, 480, 17) if is_720p else (640, 384, 25)
        return {
            "id": str(path),
            "name": f"[Native Video] {stem}",
            "family": "cosmos_video",
            "native_supported": native_arch == "cosmos_video",
            "local_kind": "diffusion_model",
            "input_kind": "video",
            "modality": "video",
            "clip_type": "COSMOS",
            "default_text_encoder": find_oldt5_path(LOCAL_TEXT_ENCODER_DIRS, scanned_files=text_encoder_files),
            "default_vae": _find_matching_file(
                LOCAL_VAE_DIRS,
                ["wan_2.1_vae", "wan2.1_vae", "wan", "qwen_image_vae", "qwen_image_hdr_vae"],
                scanned_files=vae_files,
            ),
            "default_steps": 24,
            "default_cfg": 6.5,
            "default_size": def_w,
            "default_width": def_w,
            "default_height": def_h,
            "default_frames": def_fr,
            "default_fps": 16,
            "default_teacache": False,
            "default_negative_prompt": get_family_presets("cosmos_video")["default_negative"],
            "default_scheduler": "res_multistep",
            "size_gb": size_gb,
            "notes": (
                f"Standalone PyTorch Cosmos-Predict2 Video2World ({size_gb:.1f} GB) + OldT5-XXL + WanVAE/TAEW2.1."
                + (" Best at >=832×480 (13–17f) or 1024×576 (9f) on 16 GB." if is_720p else "")
            ),
        }

    if native_arch == "cosmos_image":
        return {
            "id": str(path),
            "name": f"[Native Cosmos] {stem}",
            "family": "cosmos_image",
            "native_supported": native_ok,
            "local_kind": "diffusion_model",
            "input_kind": "text",
            "modality": "image",
            "clip_type": "COSMOS",
            "default_text_encoder": _find_matching_file(
                LOCAL_TEXT_ENCODER_DIRS,
                ["qwen_3_06b", "qwen3_06b", "qwen3.5_0.8b", "qwen"],
                scanned_files=text_encoder_files,
            ),
            "default_vae": _find_matching_file(
                LOCAL_VAE_DIRS,
                ["qwen_image_vae", "qwen_image_hdr_vae", "wan"],
                scanned_files=vae_files,
            ),
            "default_steps": 24,
            "default_cfg": 4.5,
            "default_size": 768,
            "default_teacache": False,
            "default_negative_prompt": get_family_presets("cosmos_image")["default_negative"],
            "default_scheduler": "euler",
            "size_gb": size_gb,
            "notes": f"Standalone PyTorch Cosmos Image DiT ({size_gb:.1f} GB) + Qwen3-0.6B + WanVAE.",
        }

    if "krea" in name_l:
        return {
            "id": str(path),
            "name": f"[Local Krea2] {stem}",
            "family": "krea2",
            "native_supported": False,
            "local_kind": "diffusion_model",
            "input_kind": "text",
            "modality": "image",
            "clip_type": "QWEN_IMAGE",
            "default_text_encoder": _find_matching_file(
                LOCAL_TEXT_ENCODER_DIRS,
                ["qwen3vl_4b", "qwen3.5-4b", "qwen3_4b", "qwen"],
                scanned_files=text_encoder_files,
            ),
            "default_vae": _find_matching_file(
                LOCAL_VAE_DIRS,
                ["qwen_image_vae", "qwen_image_hdr_vae", "flux2-vae"],
                scanned_files=vae_files,
            ),
            "default_steps": 20,
            "default_cfg": 1.0,
            "default_size": 768,
            "default_teacache": False,
            "default_negative_prompt": get_family_presets("krea2")["default_negative"],
            "default_scheduler": "euler",
            "size_gb": size_gb,
            "notes": f"Local Krea 2 int4/convrot ({size_gb:.1f} GB).",
        }

    if "wan" in name_l:
        return {
            "id": str(path),
            "name": f"[Local Wan] {stem}",
            "family": "wan",
            "native_supported": False,
            "local_kind": "diffusion_model",
            "input_kind": "text",
            "modality": "video",
            "clip_type": "WAN",
            "default_text_encoder": _find_matching_file(
                LOCAL_TEXT_ENCODER_DIRS,
                ["umt5", "t5", "qwen"],
                scanned_files=text_encoder_files,
            ),
            "default_vae": _find_matching_file(
                LOCAL_VAE_DIRS,
                ["wan", "qwen_image_vae"],
                scanned_files=vae_files,
            ),
            "default_steps": 24,
            "default_cfg": 5.5,
            "default_size": 640,
            "default_width": 640,
            "default_height": 384,
            "default_frames": 25,
            "default_fps": 16,
            "default_teacache": False,
            "default_negative_prompt": get_family_presets("wan")["default_negative"],
            "default_scheduler": "euler",
            "size_gb": size_gb,
            "notes": f"Local Wan video diffusion model ({size_gb:.1f} GB).",
        }

    if path.parent.name == "checkpoints" or any(tok in name_l for tok in ("pony", "illustrious", "nova", "sdxl", "catalyst")):
        return {
            "id": str(path),
            "name": f"[Local SDXL] {stem}",
            "family": "sdxl",
            "native_supported": False,
            "local_kind": "checkpoint",
            "input_kind": "text",
            "modality": "image",
            "clip_type": "STABLE_DIFFUSION",
            "default_text_encoder": None,
            "default_vae": None,
            "default_steps": 24,
            "default_cfg": 5.5,
            "default_size": 1024,
            "default_teacache": False,
            "default_negative_prompt": get_family_presets("sdxl")["default_negative"],
            "default_scheduler": "euler",
            "size_gb": size_gb,
            "notes": f"Local SDXL checkpoint ({size_gb:.1f} GB).",
        }

    return {
        "id": str(path),
        "name": f"[Local] {stem}",
        "family": "custom",
        "native_supported": native_ok,
        "local_kind": "diffusion_model",
        "input_kind": "text",
        "modality": "image",
        "clip_type": "STABLE_DIFFUSION",
        "default_text_encoder": _find_matching_file(
            LOCAL_TEXT_ENCODER_DIRS,
            ["qwen", "t5", "clip"],
            scanned_files=text_encoder_files,
        ),
        "default_vae": _find_matching_file(
            LOCAL_VAE_DIRS,
            ["qwen_image_vae", "flux2-vae"],
            scanned_files=vae_files,
        ),
        "default_steps": 20,
        "default_cfg": 4.5,
        "default_size": 768,
        "default_cfg_cutoff": 1.0,
        "default_teacache": False,
        "default_negative_prompt": get_family_presets("custom")["default_negative"],
        "default_scheduler": "euler",
        "size_gb": size_gb,
        "notes": f"Local diffusion model ({size_gb:.1f} GB).",
    }


def _is_flat_text_encoder(name_l: str) -> bool:
    return any(
        tok in name_l
        for tok in ("umt5", "oldt5", "t5_xxl", "t5xxl", "qwen_3_", "qwen3_", "qwen3.", "qwen3vl", "clip_l", "clip_g")
    )


def _is_flat_vae(name_l: str) -> bool:
    return ("vae" in name_l) or ("taew2" in name_l) or ("lighttae" in name_l)


def _is_flat_aux_asset(name_l: str) -> bool:
    return ("wav2vec" in name_l) or ("whisper" in name_l)


def discover_local_models() -> dict[str, Any]:
    te_files = _scan_asset_files(LOCAL_TEXT_ENCODER_DIRS, _ASSET_FILE_EXTS)
    vae_files = _scan_asset_files(LOCAL_VAE_DIRS, _ASSET_FILE_EXTS)
    flat_roots = {_USER_MODELS_ROOT, _APP_DIR / "models"}
    seen_names: set[str] = set()
    candidate_models: list[Path] = []
    for d in LOCAL_MODEL_DIRS:
        if not d.is_dir():
            continue
        is_flat_root = d in flat_roots
        for f in sorted(d.iterdir()):
            if not f.is_file() or f.suffix.lower() not in (".safetensors", ".ckpt", ".pt", ".gguf"):
                continue
            if is_flat_root:
                nl = f.name.lower()
                if _is_flat_text_encoder(nl):
                    te_files.append(f)
                    continue
                if _is_flat_vae(nl):
                    vae_files.append(f)
                    continue
                if _is_flat_aux_asset(nl):
                    continue
            if f.name in seen_names:
                continue
            seen_names.add(f.name)
            candidate_models.append(f)

    models: list[dict[str, Any]] = [
        classify_local_model(
            f,
            text_encoder_files=te_files,
            vae_files=vae_files,
            _defer_cache_save=True,
        )
        for f in candidate_models
    ]
    flush_arch_cache()
    # Put native zero-dependency models first so startup defaults straight to native PyTorch!
    models.sort(key=lambda m: (0 if m.get("native_supported") else 1, m["name"].lower()))
    return {
        "models": models,
        "text_encoders": list_local_text_encoders(scanned_files=te_files),
        "vaes": list_local_vaes(scanned_files=vae_files),
    }


class NativeLocalPipelineFacade:
    """
    Standalone pure-PyTorch pipeline facade for Cosmos Image/Video DiTs.
    Exposes `.unet = dit` so xray.py, reverse_lens.py, and NegativeLoRASculptor work natively!
    """

    def __init__(
        self,
        dit: CosmosImageDiT | CosmosPredict2VideoDiT | Wan22TI2VDiT,
        text_encoder: Qwen3TextEncoder | OldT5XXLEncoder | UMT5XXLEncoder | None,
        vae: WanVAE | Wan22VAE,
        meta: dict[str, Any],
        text_encoder_path: str | None,
        vae_path: str,
        device: torch.device,
        dtype: torch.dtype,
        tae: TAEW21Decoder | None = None,
        tae_path: str | None = None,
    ) -> None:
        self.dit = dit
        self.transformer = dit  # xray.py & reverse_lens.py inspect .transformer cross-attention modules
        self.unet = None
        if isinstance(text_encoder, Qwen3TextEncoder):
            self.tokenizer = text_encoder.t5_tokenizer
        elif isinstance(text_encoder, (OldT5XXLEncoder, UMT5XXLEncoder)):
            self.tokenizer = text_encoder.tokenizer
        else:
            self.tokenizer = None
        self.text_encoder = text_encoder
        self.vae = vae
        self.tae = tae
        self.tae_path = tae_path
        self.is_wan22_video = meta.get("family") == "wan22_video"
        self.latent_fmt: Wan21LatentFormat | Wan22LatentFormat = (
            Wan22LatentFormat() if self.is_wan22_video else Wan21LatentFormat()
        )
        self.meta = meta
        self.is_video_model = meta.get("family") in ("cosmos_video", "wan22_video")
        self.text_encoder_path = text_encoder_path
        self.vae_path = vae_path
        self.device = device
        self.dtype = dtype
        self.is_ext_local = False
        self.is_native_local = True
        self.slow_text_encoder = True
        self.scheduler = None
        self._cond_cache: dict[str, torch.Tensor] = {}

    @property
    def denoiser(self) -> torch.nn.Module | None:
        return self.dit

    @torch.inference_mode()
    def encode_prompt(self, prompt: str, device: Any = None, **_kwargs: Any) -> tuple[torch.Tensor]:
        """Diffusers/xray/reverse_lens compatible encoder: returns (cond_tensor,)."""
        if self.is_video_model:
            if isinstance(self.text_encoder, (OldT5XXLEncoder, UMT5XXLEncoder)):
                ctx = self.text_encoder.encode_prompt(prompt, max_len=512, device=torch.device("cpu"), dtype=self.dtype)
            else:
                dim = 4096 if self.is_wan22_video else 1024
                ctx = torch.zeros((1, 512, dim), dtype=self.dtype)
            return (ctx.to(device) if device is not None else ctx,)

        assert isinstance(self.text_encoder, Qwen3TextEncoder)
        self._move_only("te")
        hidden, t5_ids, _t5_w = self.text_encoder.encode_cosmos_dual(prompt, device=self.device, dtype=self.dtype)
        self.dit.llm_adapter.to(self.device)
        ctx = self.dit.llm_adapter(
            hidden.to(self.device, dtype=self.dtype),
            t5_ids.to(self.device),
        ).detach()
        if device is not None:
            ctx = ctx.to(device)
        else:
            ctx = ctx.cpu()
        return (ctx,)

    def _module_on_gpu(self, mod: torch.nn.Module | None) -> bool:
        if mod is None:
            return False
        p = next(mod.parameters(), None)
        if p is not None:
            return p.device.type == "cuda"
        b = next(mod.buffers(), None)
        if b is not None:
            return b.device.type == "cuda"
        return False

    def _move_only(self, active: str) -> None:
        """
        Smart VRAM residency: keep DiT + VAE resident when free VRAM permits,
        evict idle modules first when VRAM gets tight so desktop headroom stays safe.
        """
        if self.device.type != "cuda":
            return
        mods: dict[str, torch.nn.Module | None] = {"te": self.text_encoder, "vae": self.vae, "dit": self.dit}
        target = mods[active]
        if target is None or self._module_on_gpu(target):
            return

        headroom_gb = float(os.environ.get("MAGIC_MIRROR_VRAM_HEADROOM_GB", "2.5"))
        need_gb = {
            "te": 1.3,
            "vae": 1.6 if self.is_wan22_video else 0.4,
            "dit": 5.5 if self.is_wan22_video else 4.2,
        }.get(active, 4.0)

        def _free_gb() -> float:
            try:
                free_b, _ = torch.cuda.mem_get_info()
                return free_b / (1024**3)
            except Exception:
                return 0.0

        if active != "te" and self._module_on_gpu(self.text_encoder) and _free_gb() < (need_gb + headroom_gb):
            assert self.text_encoder is not None
            self.text_encoder.to("cpu")
            torch.cuda.empty_cache()

        if _free_gb() < (need_gb + headroom_gb):
            for k in ("te", "vae", "dit"):
                m = mods[k]
                if k != active and m is not None and self._module_on_gpu(m):
                    m.to("cpu")
                    torch.cuda.empty_cache()
                    if _free_gb() >= (need_gb + headroom_gb):
                        break

        target.to(self.device)

    @torch.inference_mode()
    def encode_prompt_cached(self, text: str) -> torch.Tensor:
        """Encode prompt on CPU RAM (OldT5-XXL for Cosmos, UMT5-XXL for Wan 2.2)."""
        if text in self._cond_cache:
            return self._cond_cache[text]
        if self.is_video_model:
            if isinstance(self.text_encoder, (OldT5XXLEncoder, UMT5XXLEncoder)):
                ctx = self.text_encoder.encode_prompt(text, max_len=512, device=torch.device("cpu"), dtype=self.dtype).detach().cpu()
            else:
                dim = 4096 if self.is_wan22_video else 1024
                ctx = torch.zeros((1, 512, dim), dtype=self.dtype)
            if len(self._cond_cache) > 64:
                self._cond_cache.clear()
            self._cond_cache[text] = ctx
            return ctx

        assert isinstance(self.text_encoder, Qwen3TextEncoder)
        self._move_only("te")
        hidden, t5_ids, t5_w = self.text_encoder.encode_cosmos_dual(text, device=self.device, dtype=self.dtype)
        self.dit.llm_adapter.to(self.device)
        ctx = self.dit.preprocess_text_embeds(
            hidden.to(self.device, dtype=self.dtype),
            t5_ids.to(self.device),
            t5_weights=t5_w.to(self.device, dtype=self.dtype),
        ).detach().cpu()
        if len(self._cond_cache) > 64:
            self._cond_cache.clear()
        self._cond_cache[text] = ctx
        return ctx

    def tokenize_words(self, text: str) -> list[str]:
        toks = self.text_encoder.t5_tokenizer.tokenize(text)
        out = [t.replace("▁", "").strip() for t in toks]
        return [t for t in out if t]

    @torch.inference_mode()
    def encode_concept_batch(self, words: list[str], device: torch.device | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode short concept words for xray.py / reverse_lens.py (3D Brain & Negative LoRA)."""
        self._move_only("te")
        vecs: list[torch.Tensor] = []
        raw_hiddens: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        for w in words:
            h, ids, wt = self.text_encoder.encode_cosmos_dual(w, device=self.device, dtype=self.dtype)
            raw_hiddens.append((h.detach().cpu(), ids.detach().cpu(), wt.detach().cpu()))
        self.text_encoder.to("cpu")
        torch.cuda.empty_cache()

        self.dit.llm_adapter.to(self.device)
        for h_c, ids_c, wt_c in raw_hiddens:
            ctx = self.dit.llm_adapter(
                h_c.to(self.device, dtype=self.dtype),
                ids_c.to(self.device),
            ).float()
            # Mean pool over the actual content tokens (exclude trailing EOS if >1)
            n_tok = ctx.shape[1]
            v = ctx[0, : max(1, n_tok - 1)].mean(dim=0) if n_tok > 1 else ctx[0, 0]
            vecs.append(v.detach().cpu())

        mat = torch.stack(vecs, dim=0)  # (N, 1024)
        # Return (mean_vecs, full_seq_vecs) compatible with xray.py/reverse_lens.py
        return mat, mat.unsqueeze(1)

    def unload(self) -> None:
        self.cleanup()

    def cleanup(self) -> None:
        self._cond_cache.clear()
        self.dit = None  # type: ignore[assignment]
        self.transformer = None  # type: ignore[assignment]
        self.unet = None
        self.text_encoder = None  # type: ignore[assignment]
        self.vae = None  # type: ignore[assignment]
        self.tae = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def load_native_local_model(
    model_path: str,
    text_encoder_path: str | None = None,
    vae_path: str | None = None,
    emit: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[NativeLocalPipelineFacade, dict[str, Any]]:
    protect_host_from_oom()
    assert_memory_safe("load_native_local_model", min_ram_avail_gb=6.0, check_gpu=False)
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"Local model not found: {model_path}")

    meta = classify_local_model(path)
    is_wan22_vid = meta.get("family") == "wan22_video"
    is_cosmos_vid = meta.get("family") == "cosmos_video"
    is_vid = is_wan22_vid or is_cosmos_vid
    v_path = vae_path or meta.get("default_vae")
    if is_wan22_vid and (not v_path or not Path(v_path).is_file()):
        v_path = find_wan22_vae_path([*LOCAL_VAE_DIRS, path.parent])
    if not v_path or not Path(v_path).is_file():
        if is_wan22_vid:
            raise FileNotFoundError(
                "Wan 2.2 48-channel VAE not found. Place wan2.2_vae.safetensors in ~/models/ or models/vae/."
            )
        raise FileNotFoundError("Wan/Qwen VAE not found. Place qwen_image_vae.safetensors in models/vae or select it in More Settings.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    dit: CosmosImageDiT | CosmosPredict2VideoDiT | Wan22TI2VDiT
    te: Qwen3TextEncoder | OldT5XXLEncoder | UMT5XXLEncoder | None = None
    vae: WanVAE | Wan22VAE

    if is_wan22_vid:
        if emit:
            emit({"type": "status", "message": f"[Native Wan 2.2] Loading {path.name}…"})
        dit = load_wan22_ti2v_dit(str(path), dtype=dtype)

        te_path = text_encoder_path or meta.get("default_text_encoder") or find_umt5_path([*LOCAL_TEXT_ENCODER_DIRS, path.parent])
        if te_path and Path(te_path).is_file() and "umt5" in Path(te_path).name.lower():
            if emit:
                emit({"type": "status", "message": f"[Native Wan 2.2] Loading {Path(te_path).name} on CPU RAM…"})
            te = load_umt5_xxl(str(te_path), dtype=dtype)
        else:
            raise FileNotFoundError(
                "UMT5-XXL text encoder not found. Place umt5_xxl_fp8_e4m3fn_scaled.safetensors in ~/models/ or models/text_encoders/."
            )
        if emit:
            emit({"type": "status", "message": f"[Native Wan 2.2] Loading 48-ch VAE {Path(v_path).name}…"})
        vae = load_wan22_vae(str(v_path), dtype=dtype)
        tae: TAEW21Decoder | None = None
        tae_path: str | None = None
    elif is_cosmos_vid:
        if emit:
            emit({"type": "status", "message": f"[Native Video] Loading {path.name}…"})
        dit = load_cosmos_video_dit(str(path), dtype=dtype)

        te_path = text_encoder_path or meta.get("default_text_encoder") or find_oldt5_path(LOCAL_TEXT_ENCODER_DIRS)
        if te_path and Path(te_path).is_file() and "t5" in Path(te_path).name.lower():
            if emit:
                emit({"type": "status", "message": f"[Native Video] Loading {Path(te_path).name} on CPU RAM…"})
            te = load_oldt5_xxl(str(te_path), dtype=dtype)
        else:
            te_path = None
            if emit:
                emit({"type": "status", "message": "Loaded Cosmos Video2World (drop oldt5_xxl_fp8_e4m3fn_scaled.safetensors in text_encoders/ for text prompts; I2V motion works now!)"})
        if emit:
            emit({"type": "status", "message": f"[Native PyTorch] Loading {Path(v_path).name}…"})
        vae = load_wan_vae(str(v_path), dtype=dtype)
        tae = None
        tae_path = find_taew21_path(LOCAL_VAE_DIRS)
        if tae_path:
            try:
                if emit:
                    emit({"type": "status", "message": f"[Native PyTorch] Loading fast preview {Path(tae_path).name}…"})
                tae = load_taew21(tae_path, dtype=dtype).to(device)
            except Exception:
                log_warning("preview decoder unavailable")
                tae = None
                tae_path = None
    else:
        te_path = text_encoder_path or meta.get("default_text_encoder")
        if not te_path or not Path(te_path).is_file():
            raise FileNotFoundError("Qwen3 text encoder not found. Place qwen_3_06b_base.safetensors in models/text_encoders or select it in More Settings.")
        if emit:
            emit({"type": "status", "message": f"[Native PyTorch] Loading {path.name}…"})
        dit = load_cosmos_image_dit(str(path), dtype=dtype)
        if emit:
            emit({"type": "status", "message": f"[Native PyTorch] Loading {Path(te_path).name}…"})
        te = load_qwen3_encoder(str(te_path), dtype=dtype)
        if emit:
            emit({"type": "status", "message": f"[Native PyTorch] Loading {Path(v_path).name}…"})
        vae = load_wan_vae(str(v_path), dtype=dtype)
        tae = None
        tae_path = find_taew21_path(LOCAL_VAE_DIRS)
        if tae_path:
            try:
                if emit:
                    emit({"type": "status", "message": f"[Native PyTorch] Loading fast preview {Path(tae_path).name}…"})
                tae = load_taew21(tae_path, dtype=dtype).to(device)
            except Exception:
                log_warning("preview decoder unavailable")
                tae = None
                tae_path = None

    facade = NativeLocalPipelineFacade(dit, te, vae, meta, str(te_path) if te_path else None, str(v_path), device, dtype, tae=tae, tae_path=tae_path)
    # Optional driver-agnostic torch.compile (set MAGIC_MIRROR_COMPILE=1 to fuse norms/RoPE/AdaLN via Triton)
    if device.type == "cuda" and os.environ.get("MAGIC_MIRROR_COMPILE", "0") == "1" and hasattr(dit, "enable_compile"):
        try:
            dit.enable_compile(mode=os.environ.get("MAGIC_MIRROR_COMPILE_MODE", "default"), dynamic=True)
        except Exception:
            log_warning("torch.compile unavailable; continuing in eager mode")

    arch_label = (
        "Wan 2.2 TI2V-5B (Native PyTorch GGUF)"
        if is_wan22_vid
        else ("Cosmos-Predict2 Video2World (Native PyTorch)" if is_cosmos_vid else "Cosmos Image DiT (Native PyTorch)")
    )
    sched_label = "Wan22FlowMatch" if is_wan22_vid else ("CosmosRFlowEuler" if is_cosmos_vid else "NativeFlowEuler")
    caps = {
        "model_id": str(path),
        "family": meta["family"],
        "arch": arch_label,
        "input_kind": "video" if is_vid else "text",
        "modality": "video" if is_vid else "image",
        "backend": "native_pytorch",
        "local_kind": "diffusion_model",
        "scheduler_class": sched_label,
        "latent_channels": 48 if is_wan22_vid else 16,
        "spatial_stride": 32 if is_wan22_vid else 16,
        "is_5d_latent": True,
        "supports_prompt": True,
        "supports_negative_prompt": True,
        "supports_image": True,
        "supports_mask": False,
        "supports_strength": True,
        "supports_guidance_scale": True,
        "supports_size": True,
        "default_size": meta.get("default_size", 768),
        "default_width": meta.get("default_width", meta.get("default_size", 768)),
        "default_height": meta.get("default_height", meta.get("default_size", 768)),
        "default_frames": meta.get("default_frames", 17),
        "default_fps": meta.get("default_fps", 16),
        "text_encoder_path": str(te_path) if te_path else None,
        "vae_path": str(v_path),
        "tae_path": tae_path,
        "class_count": 0,
        "class_examples": [],
        "call_params": ["prompt", "negative_prompt", "width", "height", "steps", "guidance_scale", "strength", "image"],
    }
    return facade, caps


def _vae_video_to_pils(dec: torch.Tensor) -> list[list[Image.Image]]:
    # dec: (B, 3, T, H, W) in [-1, 1] -> list[batch][frame]
    arr = ((dec.float().clamp(-1.0, 1.0) + 1.0) * 127.5).to(torch.uint8).permute(0, 2, 3, 4, 1).cpu().numpy()
    return [[Image.fromarray(arr[bi, fi], mode="RGB") for fi in range(arr.shape[1])] for bi in range(arr.shape[0])]


def _vae_tensor_to_uint8_gpu(dec: torch.Tensor) -> torch.Tensor:
    """Full-precision FP32 -> rounded uint8 HWC conversion on GPU (zero BF16 gradient banding)."""
    img = dec[:, :, 0] if dec.ndim == 5 else dec
    return img.float().clamp_(-1.0, 1.0).add_(1.0).mul_(127.5).round_().to(torch.uint8).permute(0, 2, 3, 1).contiguous()


def _vae_tensor_to_pils(dec: torch.Tensor) -> list[Image.Image]:
    arr = _vae_tensor_to_uint8_gpu(dec).cpu().numpy()
    return [Image.fromarray(arr[i], mode="RGB") for i in range(arr.shape[0])]


class _AsyncFramePresenter:
    """
    Zero-blocking background presenter thread: overlaps D2H uint8 copy + PIL wrap + Qt emit
    with the GPU launching the very next DiT step immediately!
    """

    def __init__(self, emit_fn: Callable[[dict[str, Any]], None]) -> None:
        self._emit_fn = emit_fn
        self._q: queue.Queue[Any] = queue.Queue()
        # 2-slot reusable pinned host buffer pool per shape avoids repeated hipHostMalloc/cudaHostAlloc stalls
        self._pool_lock = threading.Lock()
        self._pinned_pool: dict[tuple[int, ...], list[torch.Tensor]] = {}
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _acquire_pinned(self, shape: tuple[int, ...]) -> torch.Tensor:
        with self._pool_lock:
            bufs = self._pinned_pool.get(shape)
            if bufs:
                return bufs.pop()
        return torch.empty(shape, dtype=torch.uint8, pin_memory=True)

    def _release_pinned(self, buf: torch.Tensor) -> None:
        shape = tuple(buf.shape)
        with self._pool_lock:
            bufs = self._pinned_pool.setdefault(shape, [])
            if len(bufs) < 2:
                bufs.append(buf)
                # Keep pool bounded across changing progressive resolutions
                if len(self._pinned_pool) > 4:
                    oldest = next(iter(self._pinned_pool))
                    if oldest != shape:
                        self._pinned_pool.pop(oldest, None)

    def submit_gpu_uint8(self, u8_gpu: torch.Tensor, ev_meta: dict[str, Any]) -> None:
        if u8_gpu.device.type == "cuda":
            cpu_buf = self._acquire_pinned(tuple(u8_gpu.shape))
            cpu_buf.copy_(u8_gpu, non_blocking=True)
            ready = torch.cuda.Event()
            ready.record()
            self._q.put((cpu_buf, ready, ev_meta, True))
        else:
            self._q.put((u8_gpu, None, ev_meta, False))

    def submit_pils(self, pils: list[Image.Image], ev_meta: dict[str, Any]) -> None:
        self._q.put((pils, None, ev_meta, False))

    def flush(self) -> None:
        self._q.put(None)
        self._thread.join(timeout=10.0)
        with self._pool_lock:
            self._pinned_pool.clear()

    def _loop(self) -> None:
        while True:
            item = self._q.get()
            if item is None:
                return
            payload, ready, ev, is_pooled = item
            try:
                if ready is not None:
                    ready.synchronize()
                if isinstance(payload, torch.Tensor):
                    arr = payload.numpy()
                    # Image.fromarray copies pixel bytes into Pillow's own buffer, so payload can be recycled safely
                    pils = [Image.fromarray(arr[i], mode="RGB") for i in range(arr.shape[0])]
                    if is_pooled:
                        self._release_pinned(payload)
                        is_pooled = False
                else:
                    pils = payload
                ev["pil_images"] = pils
                self._emit_fn(ev)
            except Exception:
                if is_pooled and isinstance(payload, torch.Tensor):
                    self._release_pinned(payload)


class _AsyncVideoFramePresenter:
    """
    Zero-blocking background video preview presenter:
      - Copies 5D (B, T, H, W, 3) uint8 CUDA tensors into a byte-bounded pinned host buffer
        pool (max 2 buffers/shape, max 2 shapes, max 128 MiB total) with non_blocking=True +
        torch.cuda.Event sync
      - Coalesces queued previews to the latest item (synchronizing dropped events before
        recycling their pinned buffers so ROCm/CUDA D2H transfers never race buffer reuse)
      - Builds PIL frame lists and emits UI events off the denoising thread
    """

    _MAX_BUFFERS_PER_SHAPE = 2
    _MAX_POOL_SHAPES = 2
    _MAX_POOL_BYTES = 128 * 1024 * 1024

    def __init__(
        self,
        emit_fn: Callable[[dict[str, Any]], None],
        cancel_event: Any = None,
    ) -> None:
        self._emit_fn = emit_fn
        self._cancel_event = cancel_event
        self._cond = threading.Condition()
        self._pending: tuple[Any, Any, dict[str, Any], bool] | None = None
        self._stop = False
        self._closed = False
        self._pool_lock = threading.Lock()
        self._pinned_pool: dict[tuple[int, ...], list[torch.Tensor]] = {}
        self._pool_bytes = 0
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    @staticmethod
    def _buf_bytes(buf: torch.Tensor) -> int:
        return int(buf.numel() * buf.element_size())

    def _acquire_pinned(self, shape: tuple[int, ...]) -> torch.Tensor:
        with self._pool_lock:
            bufs = self._pinned_pool.get(shape)
            if bufs:
                buf = bufs.pop()
                self._pool_bytes = max(0, self._pool_bytes - self._buf_bytes(buf))
                return buf
        return torch.empty(shape, dtype=torch.uint8, pin_memory=True)

    def _release_pinned(self, buf: torch.Tensor) -> None:
        shape = tuple(buf.shape)
        nbytes = self._buf_bytes(buf)
        if nbytes > self._MAX_POOL_BYTES:
            return
        with self._pool_lock:
            if self._closed:
                return
            if shape not in self._pinned_pool:
                while len(self._pinned_pool) >= self._MAX_POOL_SHAPES:
                    oldest = next(iter(self._pinned_pool))
                    removed = self._pinned_pool.pop(oldest, [])
                    for r in removed:
                        self._pool_bytes = max(0, self._pool_bytes - self._buf_bytes(r))
                self._pinned_pool[shape] = []
            bufs = self._pinned_pool[shape]
            if len(bufs) >= self._MAX_BUFFERS_PER_SHAPE:
                return
            while self._pool_bytes + nbytes > self._MAX_POOL_BYTES and self._pinned_pool:
                oldest = next(iter(self._pinned_pool))
                obufs = self._pinned_pool[oldest]
                if obufs:
                    evicted = obufs.pop(0)
                    self._pool_bytes = max(0, self._pool_bytes - self._buf_bytes(evicted))
                if not obufs:
                    self._pinned_pool.pop(oldest, None)
            self._pinned_pool.setdefault(shape, []).append(buf)
            self._pool_bytes += nbytes

    def _enqueue(self, item: tuple[Any, Any, dict[str, Any], bool]) -> None:
        dropped: tuple[Any, Any, dict[str, Any], bool] | None = None
        with self._cond:
            if self._stop:
                dropped = item
            else:
                dropped = self._pending
                self._pending = item
                self._cond.notify()
        if dropped is not None:
            old_payload, old_ready, _old_ev, old_pooled = dropped
            if old_ready is not None:
                try:
                    old_ready.synchronize()
                except Exception:
                    pass
            if old_pooled and isinstance(old_payload, torch.Tensor):
                self._release_pinned(old_payload)

    def submit_gpu_uint8(self, u8_gpu: torch.Tensor, ev_meta: dict[str, Any]) -> None:
        if self._stop:
            return
        if u8_gpu.device.type == "cuda":
            cpu_buf = self._acquire_pinned(tuple(u8_gpu.shape))
            try:
                cpu_buf.copy_(u8_gpu, non_blocking=True)
                ready = torch.cuda.Event()
                ready.record()
            except Exception:
                self._release_pinned(cpu_buf)
                raise
            self._enqueue((cpu_buf, ready, ev_meta, True))
        else:
            self._enqueue((u8_gpu, None, ev_meta, False))

    def submit_pil_videos(self, pil_videos: list[list[Image.Image]], ev_meta: dict[str, Any]) -> None:
        if self._stop:
            return
        self._enqueue((pil_videos, None, ev_meta, False))

    def flush(self, *, drop_pending: bool = False) -> None:
        dropped: tuple[Any, Any, dict[str, Any], bool] | None = None
        with self._cond:
            if self._stop:
                return
            should_drop = drop_pending or (self._cancel_event is not None and self._cancel_event.is_set())
            if should_drop and self._pending is not None:
                dropped = self._pending
                self._pending = None
            self._stop = True
            self._cond.notify_all()
        if dropped is not None:
            old_payload, old_ready, _old_ev, old_pooled = dropped
            if old_ready is not None:
                try:
                    old_ready.synchronize()
                except Exception:
                    pass
            if old_pooled and isinstance(old_payload, torch.Tensor):
                self._release_pinned(old_payload)
        self._thread.join(timeout=10.0)
        if self._thread.is_alive():
            return
        if torch.cuda.is_available():
            try:
                torch.cuda.synchronize()
            except Exception:
                pass
        with self._pool_lock:
            self._closed = True
            self._pinned_pool.clear()
            self._pool_bytes = 0

    def _loop(self) -> None:
        while True:
            with self._cond:
                while self._pending is None and not self._stop:
                    self._cond.wait()
                if self._pending is None and self._stop:
                    return
                item = self._pending
                self._pending = None
            payload, ready, ev, is_pooled = item
            try:
                if self._cancel_event is not None and self._cancel_event.is_set():
                    if ready is not None:
                        ready.synchronize()
                    if is_pooled and isinstance(payload, torch.Tensor):
                        self._release_pinned(payload)
                        is_pooled = False
                    continue
                if ready is not None:
                    ready.synchronize()
                if isinstance(payload, torch.Tensor):
                    arr = payload.numpy()
                    # Image.fromarray copies pixel bytes into Pillow's own buffer, so payload can be recycled safely
                    vids = [
                        [Image.fromarray(arr[bi, fi], mode="RGB") for fi in range(arr.shape[1])]
                        for bi in range(arr.shape[0])
                    ]
                    if is_pooled:
                        self._release_pinned(payload)
                        is_pooled = False
                else:
                    vids = payload
                if self._cancel_event is not None and self._cancel_event.is_set():
                    continue
                ev["pil_videos"] = vids
                if self._cancel_event is not None and self._cancel_event.is_set():
                    continue
                self._emit_fn(ev)
            except Exception:
                if is_pooled and isinstance(payload, torch.Tensor):
                    self._release_pinned(payload)


@dataclass(frozen=True)
class StreamDispatchRequest:
    """Immutable bundle of the 12 shared stream dispatch arguments for native and external backends."""

    facade: Any
    caps: dict[str, Any]
    req: Any
    prompts: list[str]
    labels: list[str]
    seeds: list[int]
    width: int
    height: int
    input_pil: Image.Image | None
    mask_pil: Image.Image | None
    cancel_event: Any
    emit: Callable[[dict[str, Any]], None]


def _resolve_stream_dispatch_request(
    fn_name: str,
    facade: Any,
    caps: Any,
    req: Any,
    prompts: Any,
    labels: Any,
    seeds: Any,
    width: Any,
    height: Any,
    input_pil: Any,
    mask_pil: Any,
    cancel_event: Any,
    emit: Any,
    request: StreamDispatchRequest | None,
    *,
    include_mask: bool = True,
) -> StreamDispatchRequest:
    legacy_tail: dict[str, Any] = {
        "caps": caps,
        "req": req,
        "prompts": prompts,
        "labels": labels,
        "seeds": seeds,
        "width": width,
        "height": height,
        "input_pil": input_pil,
        "cancel_event": cancel_event,
        "emit": emit,
    }
    if include_mask:
        legacy_tail["mask_pil"] = mask_pil

    if isinstance(facade, StreamDispatchRequest):
        if request is not None:
            raise TypeError(
                f"{fn_name}() received StreamDispatchRequest both positionally and via 'request'"
            )
        provided = [k for k, v in legacy_tail.items() if v is not _UNSET]
        if provided:
            raise TypeError(
                f"Cannot specify both StreamDispatchRequest and legacy stream argument(s): {', '.join(provided)}"
            )
        return facade

    if request is not None:
        if not isinstance(request, StreamDispatchRequest):
            raise TypeError(f"request must be a StreamDispatchRequest instance, got {type(request).__name__}")
        all_legacy = {"facade": facade, **legacy_tail}
        provided = [k for k, v in all_legacy.items() if v is not _UNSET]
        if provided:
            raise TypeError(
                f"Cannot specify both 'request' and legacy stream argument(s): {', '.join(provided)}"
            )
        return request

    all_legacy = {"facade": facade, **legacy_tail}
    missing = [k for k, v in all_legacy.items() if v is _UNSET]
    if missing:
        raise TypeError(f"{fn_name}() missing required argument(s): {', '.join(missing)}")
    return StreamDispatchRequest(
        facade=facade,
        caps=caps,
        req=req,
        prompts=prompts,
        labels=labels,
        seeds=seeds,
        width=width,
        height=height,
        input_pil=input_pil,
        mask_pil=(mask_pil if include_mask else None),
        cancel_event=cancel_event,
        emit=emit,
    )


def run_native_stream(
    facade: NativeLocalPipelineFacade | StreamDispatchRequest = _UNSET,
    caps: dict[str, Any] = _UNSET,
    req: Any = _UNSET,
    prompts: list[str] = _UNSET,
    labels: list[str] = _UNSET,
    seeds: list[int] = _UNSET,
    width: int = _UNSET,
    height: int = _UNSET,
    input_pil: Image.Image | None = _UNSET,
    mask_pil: Image.Image | None = _UNSET,
    cancel_event: Any = _UNSET,
    emit: Callable[[dict[str, Any]], None] = _UNSET,
    *,
    request: StreamDispatchRequest | None = None,
) -> tuple[list[Any], int]:
    """Run pure-PyTorch Cosmos Image, Cosmos-Predict2 Video2World, or Wan 2.2 TI2V-5B with live streaming."""
    dispatch = _resolve_stream_dispatch_request(
        "run_native_stream",
        facade,
        caps,
        req,
        prompts,
        labels,
        seeds,
        width,
        height,
        input_pil,
        mask_pil,
        cancel_event,
        emit,
        request,
    )
    facade = dispatch.facade
    caps = dispatch.caps
    req = dispatch.req
    prompts = dispatch.prompts
    labels = dispatch.labels
    seeds = dispatch.seeds
    width = dispatch.width
    height = dispatch.height
    input_pil = dispatch.input_pil
    mask_pil = dispatch.mask_pil
    cancel_event = dispatch.cancel_event
    emit = dispatch.emit

    if facade.is_wan22_video:
        return _run_wan22_video_stream(dispatch)
    if facade.is_video_model:
        return _run_cosmos_video_stream(dispatch)
    width = max(256, (width // 16) * 16)
    height = max(256, (height // 16) * 16)
    steps = max(1, min(80, int(req.steps)))
    cfg = float(req.guidance_scale)
    batch_size = len(seeds)
    sampler_name = str(getattr(req, "scheduler", "euler") or "euler")
    if sampler_name == "default":
        sampler_name = "euler"

    # Quality-first policy: always native target resolution and full CFG on all steps;
    # LiteCa caching is strictly opt-in (OFF by default).
    use_half_step = bool(getattr(req, "half_step_cfg", True))
    use_teacache = bool(getattr(req, "teacache", False))
    liteca_mode = str(getattr(req, "liteca_mode", "balanced") or "balanced")
    if liteca_mode == "off":
        use_teacache = False
    use_crisp_stages = bool(getattr(req, "crisp_stages", True)) and batch_size <= 4

    t_start = time.perf_counter()
    last_emit_t = t_start

    # 1) Encode prompts (cached across runs!)
    if len(set(prompts)) == 1:
        pos_cpu = facade.encode_prompt_cached(prompts[0]).repeat(batch_size, 1, 1)
    else:
        pos_list = [facade.encode_prompt_cached(p) for p in prompts]
        pos_cpu = torch.cat(pos_list, dim=0)
    neg_cpu = facade.encode_prompt_cached(req.negative_prompt.strip()).repeat(batch_size, 1, 1)

    # 2) Optional img2img VAE encode
    base_latent_in: torch.Tensor | None = None
    denoise_strength = 1.0
    if input_pil is not None:
        facade._move_only("vae")
        arr = np.asarray(input_pil.resize((width, height), Image.Resampling.LANCZOS), dtype=np.float32) / 127.5 - 1.0
        img_t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).unsqueeze(2).to(device=facade.device, dtype=facade.dtype)
        with torch.inference_mode():
            enc = facade.vae.encode(img_t).float()
            base_latent_in = facade.latent_fmt.process_in(enc).repeat(batch_size, 1, 1, 1, 1).cpu()
        denoise_strength = max(0.05, min(1.0, float(req.strength)))

    # 3) Keep DiT (+ tiny 11 MB TAEW2.1 if present, or WanVAE fallback) resident on GPU
    if facade.device.type == "cuda" and facade._module_on_gpu(facade.text_encoder):
        facade.text_encoder.to("cpu")
        torch.cuda.empty_cache()
    facade._move_only("dit")
    has_tae = facade.tae is not None
    if use_crisp_stages and not has_tae:
        facade._move_only("vae")
    cond_pos = pos_cpu.to(device=facade.device, dtype=facade.dtype)
    cond_neg = neg_cpu.to(device=facade.device, dtype=facade.dtype)
    presenter = _AsyncFramePresenter(emit)

    def _emit_preview(lat_tensor: torch.Tensor, step_num: float, stage_label: str, cw: int, ch: int) -> None:
        nonlocal last_emit_t
        if cancel_event.is_set():
            return
        # When local taew2_1.safetensors is available and Live Crisp VAE is ON, decode EVERY real step
        # (including 256p & half-steps!) with real neural TAEW2.1 in 5.7-48 ms!
        if use_crisp_stages and has_tae and step_num > 0:
            with torch.inference_mode():
                u8_gpu = facade.tae.decode_to_uint8_gpu(lat_tensor.detach().to(device=facade.device, dtype=facade.dtype))
            now = time.perf_counter()
            step_ms = int((now - last_emit_t) * 1000)
            last_emit_t = now
            ev: dict[str, Any] = {
                "type": "step",
                "run_id": req.run_id,
                "step": step_num,
                "total_steps": steps,
                "stage": stage_label,
                "decoder": "taew21",
                "elapsed_ms": int((now - t_start) * 1000),
                "step_ms": step_ms,
                "is_video": False,
            }
            presenter.submit_gpu_uint8(u8_gpu, ev)
            return

        pils = latent_to_rgb_pils(lat_tensor, cw, ch, max_preview_side=256)
        now = time.perf_counter()
        step_ms = int((now - last_emit_t) * 1000)
        last_emit_t = now
        ev = {
            "type": "step",
            "run_id": req.run_id,
            "step": step_num,
            "total_steps": steps,
            "stage": stage_label,
            "decoder": "latent_rgb",
            "elapsed_ms": int((now - t_start) * 1000),
            "step_ms": step_ms,
            "is_video": False,
        }
        presenter.submit_pils(pils, ev)

    def _emit_crisp_stage(lat_tensor: torch.Tensor, step_num: float, stage_label: str, cw: int, ch: int) -> None:
        """Ultra-fast live neural decode: TAEW2.1 (6-48ms) when present, else 2D WanVAE (63-150ms)!"""
        nonlocal last_emit_t
        if cancel_event.is_set():
            return
        if has_tae:
            with torch.inference_mode():
                u8_gpu = facade.tae.decode_to_uint8_gpu(lat_tensor.detach().to(device=facade.device, dtype=facade.dtype))
            dec_name = "taew21"
        else:
            facade._move_only("vae")
            with torch.inference_mode():
                z_out = facade.latent_fmt.process_out(lat_tensor.detach()).to(device=facade.device, dtype=facade.dtype)
                dec = facade.vae.decode_2d(z_out.squeeze(2) if z_out.ndim == 5 else z_out)
                u8_gpu = _vae_tensor_to_uint8_gpu(dec)
            facade._move_only("dit")
            dec_name = "vae"
        now = time.perf_counter()
        step_ms = int((now - last_emit_t) * 1000)
        last_emit_t = now
        ev: dict[str, Any] = {
            "type": "step",
            "run_id": req.run_id,
            "step": step_num,
            "total_steps": steps,
            "stage": stage_label,
            "decoder": dec_name,
            "elapsed_ms": int((now - t_start) * 1000),
            "step_ms": step_ms,
            "is_video": False,
        }
        presenter.submit_gpu_uint8(u8_gpu, ev)

    try:
        final_lat_in = sample_flow_streaming(
            dit=facade.dit,
            cond_pos=cond_pos,
            cond_neg=cond_neg,
            seeds=seeds,
            device=facade.device,
            dtype=facade.dtype,
            cancel_event=cancel_event,
            emit_preview=_emit_preview,
            emit_crisp_stage=(_emit_crisp_stage if use_crisp_stages else None),
            base_latent_in=base_latent_in,
            config=FlowSamplingConfig(
                width=width,
                height=height,
                steps=steps,
                cfg=cfg,
                sampler_name=sampler_name,
                half_step_cfg=use_half_step,
                preview_stage=req.preview_stage,
                step_delay_ms=req.step_delay_ms,
                has_fast_tae=(use_crisp_stages and has_tae),
                use_teacache=use_teacache,
                denoise_strength=denoise_strength,
                shift=3.0,
                multiplier=1.0,
                liteca_mode=liteca_mode,
            ),
        )
    except CancelledError:
        presenter.flush()
        return [], 0

    if cancel_event.is_set():
        presenter.flush()
        return [], 0

    # 4) Final crisp 2D WanVAE decode (~150 ms @ 768x768!)
    final_lat_out = facade.latent_fmt.process_out(final_lat_in).detach()
    del cond_pos, cond_neg, final_lat_in
    facade._move_only("vae")
    with torch.inference_mode():
        dec = facade.vae.decode_2d(final_lat_out.squeeze(2).to(device=facade.device, dtype=facade.dtype))
    final_pils = _vae_tensor_to_pils(dec)
    presenter.flush()
    return final_pils, steps


def _run_cosmos_video_stream(
    facade: NativeLocalPipelineFacade | StreamDispatchRequest = _UNSET,
    caps: dict[str, Any] = _UNSET,
    req: Any = _UNSET,
    prompts: list[str] = _UNSET,
    labels: list[str] = _UNSET,
    seeds: list[int] = _UNSET,
    width: int = _UNSET,
    height: int = _UNSET,
    input_pil: Image.Image | None = _UNSET,
    cancel_event: Any = _UNSET,
    emit: Callable[[dict[str, Any]], None] = _UNSET,
    *,
    request: StreamDispatchRequest | None = None,
) -> tuple[list[list[Image.Image]], int]:
    """
    Standalone pure-PyTorch Cosmos-Predict2 2B Video2World streaming loop:
      - Runs OldT5-XXL on CPU RAM (0 GB VRAM overlap!)
      - Supports both Image-to-Video (locks frame 0 from input_pil) and Text-to-Video
      - Streams ALL frames live via TAEW2.1 multi-frame video decoder (~40-90 ms!)
      - Decodes final crisp 5D clip through 3D Causal WanVAE
    """
    dispatch = _resolve_stream_dispatch_request(
        "_run_cosmos_video_stream",
        facade,
        caps,
        req,
        prompts,
        labels,
        seeds,
        width,
        height,
        input_pil,
        None,
        cancel_event,
        emit,
        request,
        include_mask=False,
    )
    facade = dispatch.facade
    caps = dispatch.caps
    req = dispatch.req
    prompts = dispatch.prompts
    labels = dispatch.labels
    seeds = dispatch.seeds
    width = dispatch.width
    height = dispatch.height
    input_pil = dispatch.input_pil
    cancel_event = dispatch.cancel_event
    emit = dispatch.emit

    width = max(256, (width // 16) * 16)
    height = max(256, (height // 16) * 16)
    steps = max(1, min(80, int(req.steps)))
    num_frames = max(5, min(41, int(getattr(req, "num_frames", 17))))

    use_teacache_preflight = bool(getattr(req, "teacache", False)) and str(getattr(req, "liteca_mode", "balanced") or "balanced").lower() != "off"

    # Enforce hard GPU-hang preflight + VRAM ceiling even for direct CLI/script calls
    protect_host_from_oom()
    if facade.device.type == "cuda":
        apply_safe_vram_ceiling(0.75, reserve_gb=2.5)
        dec_guard = ResourceGuard().check_preflight(
            "video_gen",
            params=PreflightParams(
                model_loaded=True,
                width=width,
                height=height,
                num_frames=num_frames,
                is_video=True,
                use_liteca=use_teacache_preflight,
            ),
        )
        if not dec_guard.allowed:
            raise RuntimeError(f"{dec_guard.reason} {dec_guard.suggestion}".strip())
    cfg = float(req.guidance_scale)
    batch_size = len(seeds)
    use_half_step = bool(getattr(req, "half_step_cfg", True))
    use_teacache = bool(getattr(req, "teacache", False))
    liteca_mode = str(getattr(req, "liteca_mode", "balanced") or "balanced")
    if liteca_mode == "off":
        use_teacache = False

    t_start = time.perf_counter()
    last_emit_t = t_start

    # 1) Encode prompts via OldT5-XXL on CPU RAM (0 GB VRAM!)
    if len(set(prompts)) == 1:
        pos_cpu = facade.encode_prompt_cached(prompts[0]).repeat(batch_size, 1, 1)
    else:
        pos_cpu = torch.cat([facade.encode_prompt_cached(p) for p in prompts], dim=0)
    neg_cpu = facade.encode_prompt_cached(req.negative_prompt.strip()).repeat(batch_size, 1, 1)

    # 2) Optional I2V frame-0 encoding via WanVAE
    cond_frame0_lat_in: torch.Tensor | None = None
    if input_pil is not None:
        facade._move_only("vae")
        arr = np.asarray(input_pil.resize((width, height), Image.Resampling.LANCZOS), dtype=np.float32) / 127.5 - 1.0
        img_t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).unsqueeze(2).to(device=facade.device, dtype=facade.dtype)
        with torch.inference_mode():
            enc = facade.vae.encode(img_t).float()
            cond_frame0_lat_in = facade.latent_fmt.process_in(enc).repeat(batch_size, 1, 1, 1, 1).cpu()

    # 3) Move Cosmos Video2World DiT onto GPU (TAEW2.1 stays resident at 11 MB!)
    facade._move_only("dit")
    cond_pos = pos_cpu.to(device=facade.device, dtype=facade.dtype)
    cond_neg = neg_cpu.to(device=facade.device, dtype=facade.dtype)
    has_tae = facade.tae is not None
    presenter = _AsyncVideoFramePresenter(emit, cancel_event=cancel_event)

    def _emit_video_preview(lat_5d: torch.Tensor, step_num: float, stage_label: str, cw: int, ch: int) -> None:
        nonlocal last_emit_t
        if cancel_event.is_set():
            return
        if has_tae and step_num > 0:
            assert facade.tae is not None
            with torch.inference_mode():
                u8_gpu = facade.tae.decode_video_to_uint8_gpu(lat_5d.detach().to(device=facade.device, dtype=facade.dtype))
            now = time.perf_counter()
            step_ms = int((now - last_emit_t) * 1000)
            last_emit_t = now
            ev: dict[str, Any] = {
                "type": "step",
                "run_id": req.run_id,
                "step": step_num,
                "total_steps": steps,
                "stage": stage_label,
                "decoder": "taew21",
                "elapsed_ms": int((now - t_start) * 1000),
                "step_ms": step_ms,
                "is_video": True,
            }
            presenter.submit_gpu_uint8(u8_gpu, ev)
            return

        # Ultra-fast latent RGB per latent frame for Step 0 noise (or if TAE not present)
        t_l = lat_5d.shape[2]
        per_t = [latent_to_rgb_pils(lat_5d[:, :, ti : ti + 1], cw, ch, max_preview_side=256) for ti in range(t_l)]
        vids = [[per_t[ti][bi] for ti in range(t_l)] for bi in range(batch_size)]
        now = time.perf_counter()
        step_ms = int((now - last_emit_t) * 1000)
        last_emit_t = now
        ev = {
            "type": "step",
            "run_id": req.run_id,
            "step": step_num,
            "total_steps": steps,
            "stage": stage_label,
            "decoder": "latent_rgb",
            "elapsed_ms": int((now - t_start) * 1000),
            "step_ms": step_ms,
            "is_video": True,
            "pil_videos": vids,
        }
        presenter.submit_pil_videos(vids, ev)

    try:
        assert isinstance(facade.dit, CosmosPredict2VideoDiT)
        final_lat_in = sample_cosmos_video_streaming(
            dit=facade.dit,
            cond_pos=cond_pos,
            cond_neg=cond_neg,
            seeds=seeds,
            device=facade.device,
            dtype=facade.dtype,
            cancel_event=cancel_event,
            emit_video_preview=_emit_video_preview,
            cond_frame0_lat_in=cond_frame0_lat_in,
            config=VideoSamplingConfig(
                width=width,
                height=height,
                num_frames=num_frames,
                steps=steps,
                cfg=cfg,
                half_step_cfg=use_half_step,
                use_teacache=use_teacache,
                sampler_name=str(getattr(req, "scheduler", "res_multistep") or "res_multistep"),
                liteca_mode=liteca_mode,
            ),
        )
    except CancelledError:
        presenter.flush(drop_pending=True)
        return [], 0
    except Exception:
        presenter.flush(drop_pending=True)
        raise

    if cancel_event.is_set():
        presenter.flush(drop_pending=True)
        return [], 0

    # 4) Final crisp 3D Causal WanVAE decode (offload DiT first so 3D video decode has >10 GB free VRAM!)
    try:
        final_lat_out = facade.latent_fmt.process_out(final_lat_in).detach().cpu()
        del cond_pos, cond_neg, final_lat_in
        if facade.device.type == "cuda":
            facade.dit.to("cpu")
            torch.cuda.empty_cache()
        facade._move_only("vae")
        with torch.inference_mode():
            dec = facade.vae.decode(final_lat_out.to(device=facade.device, dtype=facade.dtype))
        final_videos = _vae_video_to_pils(dec)
        del dec, final_lat_out
        if facade.device.type == "cuda":
            if hasattr(facade.vae, "to"):
                facade.vae.to("cpu")
            torch.cuda.empty_cache()
    except Exception:
        presenter.flush(drop_pending=True)
        raise
    presenter.flush()
    return final_videos, steps


def _run_wan22_video_stream(
    facade: NativeLocalPipelineFacade | StreamDispatchRequest = _UNSET,
    caps: dict[str, Any] = _UNSET,
    req: Any = _UNSET,
    prompts: list[str] = _UNSET,
    labels: list[str] = _UNSET,
    seeds: list[int] = _UNSET,
    width: int = _UNSET,
    height: int = _UNSET,
    input_pil: Image.Image | None = _UNSET,
    cancel_event: Any = _UNSET,
    emit: Callable[[dict[str, Any]], None] = _UNSET,
    *,
    request: StreamDispatchRequest | None = None,
) -> tuple[list[list[Image.Image]], int]:
    """
    Standalone pure-PyTorch Wan 2.2 TI2V-5B streaming loop:
      - Runs UMT5-XXL on CPU RAM (0 GB VRAM overlap!)
      - Supports both Image-to-Video (locks clean frame 0 + t=0) and Text-to-Video
      - Streams ALL latent frames live via true-color 48-channel Wan 2.2 RGB projection
      - Offloads DiT before final 3D Causal 48-channel Wan 2.2 VAE decode
    """
    dispatch = _resolve_stream_dispatch_request(
        "_run_wan22_video_stream",
        facade,
        caps,
        req,
        prompts,
        labels,
        seeds,
        width,
        height,
        input_pil,
        None,
        cancel_event,
        emit,
        request,
        include_mask=False,
    )
    facade = dispatch.facade
    caps = dispatch.caps
    req = dispatch.req
    prompts = dispatch.prompts
    labels = dispatch.labels
    seeds = dispatch.seeds
    width = dispatch.width
    height = dispatch.height
    input_pil = dispatch.input_pil
    cancel_event = dispatch.cancel_event
    emit = dispatch.emit

    width = max(256, (int(width) // 32) * 32)
    height = max(256, (int(height) // 32) * 32)
    steps = max(1, min(80, int(req.steps)))
    num_frames = max(5, min(81, int(getattr(req, "num_frames", 25))))
    # Align num_frames to 4n + 1
    num_frames = ((num_frames - 1) // 4) * 4 + 1

    protect_host_from_oom()
    if facade.device.type == "cuda":
        apply_safe_vram_ceiling(0.78, reserve_gb=2.2)
        dec_guard = ResourceGuard().check_preflight(
            "video_gen",
            params=PreflightParams(
                model_loaded=True,
                width=width,
                height=height,
                num_frames=num_frames,
                is_video=True,
                spatial_stride=32,
            ),
        )
        if not dec_guard.allowed:
            raise RuntimeError(f"{dec_guard.reason} {dec_guard.suggestion}".strip())

    cfg = float(req.guidance_scale)
    batch_size = len(seeds)
    use_half_step = bool(getattr(req, "half_step_cfg", True))

    t_start = time.perf_counter()
    last_emit_t = t_start

    # 1) Encode prompts via UMT5-XXL on CPU RAM (0 GB VRAM!)
    if len(set(prompts)) == 1:
        pos_cpu = facade.encode_prompt_cached(prompts[0]).repeat(batch_size, 1, 1)
    else:
        pos_cpu = torch.cat([facade.encode_prompt_cached(p) for p in prompts], dim=0)
    neg_cpu = facade.encode_prompt_cached(req.negative_prompt.strip()).repeat(batch_size, 1, 1)

    # 2) Optional I2V frame-0 encoding via 48-ch Wan22VAE
    cond_frame0_lat_in: torch.Tensor | None = None
    if input_pil is not None:
        if facade.device.type == "cuda" and facade._module_on_gpu(facade.dit):
            facade.dit.to("cpu")
            torch.cuda.empty_cache()
        facade._move_only("vae")
        arr = np.asarray(input_pil.resize((width, height), Image.Resampling.LANCZOS), dtype=np.float32) / 127.5 - 1.0
        img_t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).unsqueeze(2).to(device=facade.device, dtype=facade.dtype)
        with torch.inference_mode():
            enc = facade.vae.encode(img_t).float()
            cond_frame0_lat_in = facade.latent_fmt.process_in(enc).repeat(batch_size, 1, 1, 1, 1).cpu()
        if facade.device.type == "cuda":
            if hasattr(facade.vae, "to"):
                facade.vae.to("cpu")
            torch.cuda.empty_cache()

    # 3) Move Wan 2.2 TI2V-5B DiT (~5.0 GB Q8_0) onto GPU
    facade._move_only("dit")
    cond_pos = pos_cpu.to(device=facade.device, dtype=facade.dtype)
    cond_neg = neg_cpu.to(device=facade.device, dtype=facade.dtype)
    presenter = _AsyncVideoFramePresenter(emit, cancel_event=cancel_event)

    def _emit_video_preview(lat_5d: torch.Tensor, step_num: float, stage_label: str, cw: int, ch: int) -> None:
        nonlocal last_emit_t
        if cancel_event.is_set():
            return
        with torch.inference_mode():
            u8_gpu = latent_video_to_rgb_48ch_u8_gpu(lat_5d, cw, ch, max_preview_side=320)
        now = time.perf_counter()
        step_ms = int((now - last_emit_t) * 1000)
        last_emit_t = now
        ev: dict[str, Any] = {
            "type": "step",
            "run_id": req.run_id,
            "step": step_num,
            "total_steps": steps,
            "stage": stage_label,
            "decoder": "latent_rgb",
            "elapsed_ms": int((now - t_start) * 1000),
            "step_ms": step_ms,
            "is_video": True,
        }
        presenter.submit_gpu_uint8(u8_gpu, ev)

    try:
        assert isinstance(facade.dit, Wan22TI2VDiT)
        final_lat_in = sample_wan22_video_streaming(
            dit=facade.dit,
            cond_pos=cond_pos,
            cond_neg=cond_neg,
            seeds=seeds,
            device=facade.device,
            dtype=facade.dtype,
            cancel_event=cancel_event,
            emit_video_preview=_emit_video_preview,
            cond_frame0_lat_in=cond_frame0_lat_in,
            config=VideoSamplingConfig(
                width=width,
                height=height,
                num_frames=num_frames,
                steps=steps,
                cfg=cfg,
                half_step_cfg=use_half_step,
                sampler_name=str(getattr(req, "scheduler", "euler") or "euler"),
                shift=5.0,
            ),
        )
    except CancelledError:
        presenter.flush(drop_pending=True)
        return [], 0
    except Exception:
        presenter.flush(drop_pending=True)
        raise

    if cancel_event.is_set():
        presenter.flush(drop_pending=True)
        return [], 0

    # 4) Final crisp 3D Causal 48-ch Wan22VAE decode (offload DiT first for maximum VRAM headroom!)
    try:
        final_lat_out = facade.latent_fmt.process_out(final_lat_in).detach().cpu()
        del cond_pos, cond_neg, final_lat_in
        if facade.device.type == "cuda":
            facade.dit.to("cpu")
            torch.cuda.empty_cache()
        facade._move_only("vae")
        with torch.inference_mode():
            dec = facade.vae.decode(final_lat_out.to(device=facade.device, dtype=facade.dtype))
        final_videos = _vae_video_to_pils(dec)
        del dec, final_lat_out
        if facade.device.type == "cuda":
            if hasattr(facade.vae, "to"):
                facade.vae.to("cpu")
            torch.cuda.empty_cache()
    except Exception:
        presenter.flush(drop_pending=True)
        raise
    presenter.flush()
    return final_videos, steps
