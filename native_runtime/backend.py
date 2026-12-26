"""
Self-contained native local backend for Magic Mirror.
Standalone pure-PyTorch runtime — loads local Cosmos Image and Wan 2.2 Video checkpoints,
Qwen3-0.6B / UMT5-XXL, and WanVAE directly with PyTorch + safetensors.
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
import queue
import stat
import tempfile
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

# Ensure AMD MIOpen never launches exhaustive 3D-conv autotuning that can wedge RDNA3 MES queues
os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")

from backend_contracts import (
    BackendCapabilities,
    build_backend_capabilities,
)
from device_config import resolve_device_name
from forensics_contract import (
    CrossAttnLayerInfo,
    ForensicsCapabilities,
    UnsupportedForensicsCapabilityError,
    align_tokens_to_seq_len,
    discover_cross_attn_layers_from_module,
    extract_raw_vocab_from_encoder,
    extract_tokens_batch_from_tokenizer,
    extract_tokens_from_tokenizer,
)
from logging_utils import log_warning
from model_schema import ModelSpec
from prompt_probe import get_family_presets
from resource_guard import (
    MemorySafetyError,
    PreflightParams,
    ResourceGuard,
    apply_safe_vram_ceiling,
    assert_memory_safe,
    compute_video_token_count,
    get_shared_guard,
    protect_host_from_oom,
)
from domain_types import ModelFamily, PreflightAction, PreviewDecoder, StreamEventType
from stream_contracts import (
    _UNSET,
    StreamDispatchRequest,
    _resolve_stream_dispatch_request,
)

from .asset_scan import find_matching_asset, scan_asset_files
from .cosmos_dit import CosmosImageDiT, load_cosmos_image_dit
from .qwen3 import Qwen3TextEncoder, load_qwen3_encoder
from .safetensors_io import (
    DEFAULT_MAX_HEADER_BYTES,
    has_wan22_ti2v_patch_embedding,
    read_safetensors_header,
)
from .sampler import (
    CancelledError,
    FlowSamplingConfig,
    VideoSamplingConfig,
    build_flow_sigmas,
    sample_flow_streaming,
)
from .taew21 import TAEW21Decoder, find_taew21_path, load_taew21
from .tiny_cpu_decode import (
    TieredTinyCPUDecoder,
    env_cpu_decode_enabled,
    should_use_tiny_cpu_decode,
)
from .torch_primitives import tensor_to_pils, tensor_to_uint8_gpu
from .umt5 import UMT5XXLEncoder, find_umt5_path, load_umt5_xxl
from .wan22_dit import (
    Wan22TI2VDiT,
    compute_wan22_weight_cache_budget_bytes,
    detect_wan22_ti2v_arch,
    load_wan22_ti2v_dit,
    sample_wan22_video_streaming,
)
from .wan22_vae import (
    Wan22LatentFormat,
    Wan22VAE,
    find_wan22_vae_path,
    latent_to_rgb_48ch_pils,
    latent_video_to_rgb_48ch_u8_gpu,
    load_wan22_vae,
)
from .wan_vae import Wan21LatentFormat, WanVAE, latent_to_rgb_uint8_gpu, load_wan_vae

# Model data folders (reads .safetensors weights directly; add extra roots via MAGIC_MIRROR_MODEL_ROOTS)
_APP_DIR = Path(__file__).resolve().parent.parent
_USER_MODELS_ROOT = Path.home() / "models"
_MODEL_ROOTS_PATH: Path | None = None


def _model_roots_config_path() -> Path:
    return _MODEL_ROOTS_PATH if _MODEL_ROOTS_PATH is not None else (_APP_DIR / "model_roots.json")


def _norm_root(path: Path | str) -> Path:
    return Path(path).expanduser().resolve(strict=False)


def _append_unique_path(target: list[Path], candidate: Path) -> bool:
    cand_norm = _norm_root(candidate)
    if any(_norm_root(existing) == cand_norm for existing in target):
        return False
    target.append(candidate)
    return True


def _dedup_paths(paths: list[Path]) -> list[Path]:
    out: list[Path] = []
    for p in paths:
        _append_unique_path(out, p)
    return out


def _extra_model_roots() -> list[Path]:
    roots: list[Path] = []
    env_val = os.environ.get("MAGIC_MIRROR_MODEL_ROOTS", "")
    for raw in env_val.split(":"):
        if raw.strip():
            roots.append(Path(raw.strip()).expanduser())
    cfg = _model_roots_config_path()
    if cfg.is_file():
        try:
            data = json.loads(cfg.read_text(encoding="utf-8"))
            if isinstance(data, list):
                roots.extend(Path(str(p)).expanduser() for p in data if str(p).strip())
        except Exception:
            pass
    return _dedup_paths(roots)


_BASE_ROOTS = _dedup_paths([_USER_MODELS_ROOT, _APP_DIR / "models", *_extra_model_roots()])

LOCAL_MODEL_DIRS = _dedup_paths([
    *_BASE_ROOTS,
    *[r / "diffusion_models" for r in _BASE_ROOTS],
    *[r / "checkpoints" for r in _BASE_ROOTS],
])
LOCAL_TEXT_ENCODER_DIRS = _dedup_paths([
    *[r / "text_encoders" for r in _BASE_ROOTS],
    *[r / "clip" for r in _BASE_ROOTS],
])
LOCAL_VAE_DIRS = _dedup_paths([
    *[r / "vae" for r in _BASE_ROOTS],
])


def register_model_root(root: Path | str, *, persist: bool = True) -> Path:
    """
    Register a custom model root folder at runtime.

    Updates ``_BASE_ROOTS``, ``LOCAL_MODEL_DIRS``, ``LOCAL_TEXT_ENCODER_DIRS``,
    and ``LOCAL_VAE_DIRS`` in place so newly downloaded models are immediately
    discoverable, and persists non-default roots to ``model_roots.json``
    (deduplicated) so they survive app restarts.
    """
    norm = _norm_root(root)
    _append_unique_path(_BASE_ROOTS, norm)
    for d in (norm, norm / "diffusion_models", norm / "checkpoints"):
        _append_unique_path(LOCAL_MODEL_DIRS, d)
    for d in (norm / "text_encoders", norm / "clip"):
        _append_unique_path(LOCAL_TEXT_ENCODER_DIRS, d)
    _append_unique_path(LOCAL_VAE_DIRS, norm / "vae")

    default_roots = {_norm_root(_USER_MODELS_ROOT), _norm_root(_APP_DIR / "models")}
    if persist and norm not in default_roots:
        cfg = _model_roots_config_path()
        existing: list[str] = []
        if cfg.is_file():
            try:
                raw_data = json.loads(cfg.read_text(encoding="utf-8"))
                if isinstance(raw_data, list):
                    existing = [str(p) for p in raw_data if str(p).strip()]
            except Exception:
                existing = []
        deduped: list[str] = []
        seen: set[Path] = set()
        for entry in [*existing, str(norm)]:
            entry_norm = _norm_root(entry)
            if entry_norm in default_roots or entry_norm in seen:
                continue
            seen.add(entry_norm)
            deduped.append(str(entry_norm))
        try:
            cfg.parent.mkdir(parents=True, exist_ok=True)
            cfg.write_text(json.dumps(deduped, indent=2) + "\n", encoding="utf-8")
        except Exception as exc:
            log_warning("model_roots", f"Could not persist custom model root {norm}: {exc}")
    return norm


_ASSET_FILE_EXTS: tuple[str, ...] = (".safetensors", ".pt", ".ckpt", ".bin", ".gguf")
_TEXT_ENCODER_EXTS: tuple[str, ...] = (".safetensors", ".pt", ".bin", ".gguf")
_VAE_EXTS: tuple[str, ...] = (".safetensors", ".pt", ".bin")

_COSMOS_X_EMB_SUFFIX = "x_embedder.proj.1.weight"
_COSMOS_LLM_ADAPTER_SUFFIX = "llm_adapter.blocks.0.cross_attn.q_proj.weight"
_COSMOS_X_EMB_BYTES = b'x_embedder.proj.1.weight"'
_WAN_PATCH_EMB_BYTES = b'patch_embedding.weight"'
_VALID_NATIVE_ARCHES = (None, ModelFamily.COSMOS_IMAGE, ModelFamily.WAN22_VIDEO)

_ARCH_CACHE_PATH: Path = _APP_DIR / ".cache" / "native_arch_cache.json"
_ARCH_CACHE_VERSION = 2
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
        tensors, _meta = read_safetensors_header(path, max_header_bytes=DEFAULT_MAX_HEADER_BYTES)
        return set(tensors.keys())
    except Exception:
        return set()


def _inspect_safetensors_arch(path: Path) -> str | None:
    """Inspect a safetensors header directly for native Cosmos Image and Wan 2.2 Video key signatures."""
    try:
        tensors, _meta = read_safetensors_header(
            path,
            max_header_bytes=DEFAULT_MAX_HEADER_BYTES,
            required_any_bytes=(_COSMOS_X_EMB_BYTES, _WAN_PATCH_EMB_BYTES),
        )
        if not tensors:
            return None
        if has_wan22_ti2v_patch_embedding(tensors):
            return ModelFamily.WAN22_VIDEO
        has_x_emb = False
        has_llm_adapter = False
        for k in tensors:
            if not has_x_emb and k.endswith(_COSMOS_X_EMB_SUFFIX):
                has_x_emb = True
            if not has_llm_adapter and k.endswith(_COSMOS_LLM_ADAPTER_SUFFIX):
                has_llm_adapter = True
            if has_x_emb and has_llm_adapter:
                return ModelFamily.COSMOS_IMAGE
        return None
    except Exception:
        return None


def _detect_native_arch(model_path: str, *, _defer_save: bool = False) -> str | None:
    """Return 'cosmos_image', 'wan22_video', or None if not natively supported."""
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
        arch: str | None = ModelFamily.WAN22_VIDEO if detect_wan22_ti2v_arch(p) else None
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
    return scan_asset_files(dirs, extensions)


def _find_matching_file(
    dirs: list[Path],
    preferred_substrings: list[str],
    scanned_files: list[Path] | None = None,
) -> str | None:
    return find_matching_asset(
        dirs,
        preferred_substrings=preferred_substrings,
        scanned_files=scanned_files,
        extensions=_ASSET_FILE_EXTS if scanned_files is None else None,
        fallback_first=True,
    )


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

    if native_arch == ModelFamily.WAN22_VIDEO:
        te_search_dirs = [*LOCAL_TEXT_ENCODER_DIRS, path.parent] if text_encoder_files is None else LOCAL_TEXT_ENCODER_DIRS
        vae_search_dirs = [*LOCAL_VAE_DIRS, path.parent] if vae_files is None else LOCAL_VAE_DIRS
        return ModelSpec(
            id=str(path),
            name=f"[Native Video] {stem}",
            family=ModelFamily.WAN22_VIDEO,
            modality="video",
            input_kind="video",
            default_steps=24,
            default_cfg=5.0,
            default_size=832,
            default_width=832,
            default_height=480,
            default_frames=25,
            default_fps=24,
            default_scheduler="euler",
            notes=(
                f"Standalone PyTorch Wan 2.2 TI2V-5B ({size_gb:.1f} GB) + UMT5-XXL (CPU RAM) + 48-ch Wan 2.2 VAE. "
                "Supports both Image-to-Video and Text-to-Video comfortably on 16 GB VRAM."
            ),
            extra={
                "native_supported": True,
                "local_kind": "diffusion_model",
                "clip_type": "WAN",
                "spatial_stride": 32,
                "default_text_encoder": find_umt5_path(te_search_dirs, scanned_files=text_encoder_files),
                "default_vae": find_wan22_vae_path(vae_search_dirs, scanned_files=vae_files),
                "default_teacache": False,
                "default_negative_prompt": get_family_presets(ModelFamily.WAN)["default_negative"],
                "size_gb": size_gb,
            },
        ).to_dict()

    if native_arch == ModelFamily.COSMOS_IMAGE:
        return ModelSpec(
            id=str(path),
            name=f"[Native Cosmos] {stem}",
            family=ModelFamily.COSMOS_IMAGE,
            modality="image",
            input_kind="text",
            default_steps=24,
            default_cfg=4.5,
            default_size=768,
            default_scheduler="euler",
            notes=f"Standalone PyTorch Cosmos Image DiT ({size_gb:.1f} GB) + Qwen3-0.6B + WanVAE.",
            extra={
                "native_supported": native_ok,
                "local_kind": "diffusion_model",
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
                "default_teacache": False,
                "default_negative_prompt": get_family_presets(ModelFamily.COSMOS_IMAGE)["default_negative"],
                "size_gb": size_gb,
            },
        ).to_dict()

    if "krea" in name_l:
        return ModelSpec(
            id=str(path),
            name=f"[Local Krea2] {stem}",
            family=ModelFamily.KREA2,
            modality="image",
            input_kind="text",
            default_steps=20,
            default_cfg=1.0,
            default_size=768,
            default_scheduler="euler",
            notes=f"Local Krea 2 int4/convrot ({size_gb:.1f} GB).",
            extra={
                "native_supported": False,
                "local_kind": "diffusion_model",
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
                "default_teacache": False,
                "default_negative_prompt": get_family_presets(ModelFamily.KREA2)["default_negative"],
                "size_gb": size_gb,
            },
        ).to_dict()

    if "wan" in name_l or any(
        tok in name_l
        for tok in ("video2world", "video", "ti2v", "i2v", "t2v", "16fps", "24fps", "hunyuan_video", "ltx", "mochi")
    ):
        is_cosmos_vid = "cosmos" in name_l
        label_prefix = "[Local Video]" if is_cosmos_vid else "[Local Wan]"
        return ModelSpec(
            id=str(path),
            name=f"{label_prefix} {stem}",
            family=ModelFamily.WAN,
            modality="video",
            input_kind="video",
            default_steps=24,
            default_cfg=5.5,
            default_size=640,
            default_width=640,
            default_height=384,
            default_frames=25,
            default_fps=16,
            default_scheduler="euler",
            notes=f"Local video diffusion model ({size_gb:.1f} GB).",
            extra={
                "native_supported": False,
                "local_kind": "diffusion_model",
                "clip_type": "WAN",
                "default_text_encoder": _find_matching_file(
                    LOCAL_TEXT_ENCODER_DIRS,
                    ["umt5", "oldt5", "t5", "qwen"],
                    scanned_files=text_encoder_files,
                ),
                "default_vae": _find_matching_file(
                    LOCAL_VAE_DIRS,
                    ["wan", "qwen_image_vae"],
                    scanned_files=vae_files,
                ),
                "default_teacache": False,
                "default_negative_prompt": get_family_presets(ModelFamily.WAN)["default_negative"],
                "size_gb": size_gb,
            },
        ).to_dict()

    if path.parent.name == "checkpoints" or any(tok in name_l for tok in ("pony", "illustrious", "nova", "sdxl", "catalyst")):
        return ModelSpec(
            id=str(path),
            name=f"[Local SDXL] {stem}",
            family=ModelFamily.SDXL,
            modality="image",
            input_kind="text",
            default_steps=24,
            default_cfg=5.5,
            default_size=1024,
            default_scheduler="euler",
            notes=f"Local SDXL checkpoint ({size_gb:.1f} GB).",
            extra={
                "native_supported": False,
                "local_kind": "checkpoint",
                "clip_type": "STABLE_DIFFUSION",
                "default_text_encoder": None,
                "default_vae": None,
                "default_teacache": False,
                "default_negative_prompt": get_family_presets(ModelFamily.SDXL)["default_negative"],
                "size_gb": size_gb,
            },
        ).to_dict()

    return ModelSpec(
        id=str(path),
        name=f"[Local] {stem}",
        family=ModelFamily.CUSTOM,
        modality="image",
        input_kind="text",
        default_steps=20,
        default_cfg=4.5,
        default_size=768,
        default_scheduler="euler",
        notes=f"Local diffusion model ({size_gb:.1f} GB).",
        extra={
            "native_supported": native_ok,
            "local_kind": "diffusion_model",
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
            "default_cfg_cutoff": 1.0,
            "default_teacache": False,
            "default_negative_prompt": get_family_presets(ModelFamily.CUSTOM)["default_negative"],
            "size_gb": size_gb,
        },
    ).to_dict()


def _is_flat_text_encoder(name_l: str) -> bool:
    return any(
        tok in name_l
        for tok in ("umt5", "t5_xxl", "t5xxl", "qwen_3_", "qwen3_", "qwen3.", "qwen3vl", "clip_l", "clip_g")
    )


def _is_flat_vae(name_l: str) -> bool:
    return ("vae" in name_l) or ("taew2" in name_l) or ("lighttae" in name_l)


def _is_flat_aux_asset(name_l: str) -> bool:
    return ("wav2vec" in name_l) or ("whisper" in name_l)


def _classify_local_diffusers_dir(path: Path) -> dict[str, Any]:
    """Classify a local Diffusers model directory (containing model_index.json)."""
    name = path.name.strip()
    name_l = name.lower()
    cls_name = ""
    try:
        idx_data = json.loads((path / "model_index.json").read_text(encoding="utf-8"))
        if isinstance(idx_data, dict):
            cls_name = str(idx_data.get("_class_name") or "")
    except Exception:
        cls_name = ""
    cls_l = cls_name.lower()

    is_video = ("wan" in cls_l) or ("video" in cls_l) or ("wan" in name_l and ("t2v" in name_l or "i2v" in name_l or "ti2v" in name_l))
    is_turbo = "turbo" in name_l or "schnell" in name_l
    if is_video:
        family: str = ModelFamily.WAN
        default_steps = 20
        default_cfg = 5.0
        default_size = 512
        default_width = 640
        default_height = 384
    elif "flux" in cls_l or "flux" in name_l:
        family = ModelFamily.FLUX
        default_steps = 4 if is_turbo else 20
        default_cfg = 0.0 if is_turbo else 3.5
        default_size = 512
        default_width = 512
        default_height = 512
    elif "xl" in cls_l or "sdxl" in name_l:
        family = ModelFamily.SDXL
        default_steps = 6 if is_turbo else 24
        default_cfg = 0.0 if is_turbo else 5.5
        default_size = 512 if is_turbo else 1024
        default_width = default_size
        default_height = default_size
    elif "pixart" in cls_l or "pixart" in name_l:
        family = ModelFamily.PIXART
        default_steps = 20
        default_cfg = 4.5
        default_size = 512
        default_width = 512
        default_height = 512
    elif "sana" in cls_l or "sana" in name_l:
        family = ModelFamily.SANA
        default_steps = 18
        default_cfg = 4.5
        default_size = 512
        default_width = 512
        default_height = 512
    elif "sd3" in cls_l or "stablediffusion3" in cls_l or "sd3" in name_l:
        family = ModelFamily.SD3
        default_steps = 24
        default_cfg = 4.5
        default_size = 512
        default_width = 512
        default_height = 512
    else:
        family = ModelFamily.SD15
        default_steps = 6 if is_turbo else 20
        default_cfg = 0.0 if is_turbo else 7.5
        default_size = 512
        default_width = 512
        default_height = 512

    return ModelSpec(
        id=str(path),
        name=f"[Local Diffusers] {name}",
        family=family,
        modality="video" if is_video else "image",
        input_kind="video" if is_video else "text",
        default_steps=default_steps,
        default_cfg=default_cfg,
        default_size=default_size,
        default_width=default_width,
        default_height=default_height,
        default_frames=17 if is_video else None,
        default_fps=16 if is_video else None,
        default_scheduler="default",
        notes=f"Local Diffusers folder ({cls_name or family}).",
        extra={
            "native_supported": False,
            "local_kind": "diffusers_dir",
            "default_text_encoder": None,
            "default_vae": None,
            "default_teacache": False,
        },
    ).to_dict()


def discover_local_models() -> dict[str, Any]:
    te_files = _scan_asset_files(LOCAL_TEXT_ENCODER_DIRS, _ASSET_FILE_EXTS)
    vae_files = _scan_asset_files(LOCAL_VAE_DIRS, _ASSET_FILE_EXTS)
    flat_roots = {_norm_root(r) for r in (_USER_MODELS_ROOT, _APP_DIR / "models", *_BASE_ROOTS)}
    seen_names: set[str] = set()
    candidate_models: list[Path] = []
    candidate_diffusers_dirs: list[Path] = []
    for d in LOCAL_MODEL_DIRS:
        if not d.is_dir():
            continue
        is_flat_root = _norm_root(d) in flat_roots
        for f in sorted(d.iterdir()):
            if f.is_dir() and not f.name.startswith(".") and (f / "model_index.json").is_file():
                dir_key = f"dir:{f.name}"
                if dir_key not in seen_names:
                    seen_names.add(dir_key)
                    candidate_diffusers_dirs.append(f)
                continue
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
    models.extend(_classify_local_diffusers_dir(d) for d in candidate_diffusers_dirs)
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
    Standalone pure-PyTorch pipeline facade for Cosmos Image and Wan 2.2 Video DiTs.
    Exposes `.transformer = dit` so xray.py, reverse_lens.py, and NegativeLoRASculptor work natively!
    """

    def __init__(
        self,
        dit: CosmosImageDiT | Wan22TI2VDiT,
        text_encoder: Qwen3TextEncoder | UMT5XXLEncoder | None,
        vae: WanVAE | Wan22VAE | None,
        meta: dict[str, Any],
        text_encoder_path: str | None,
        vae_path: str | None,
        device: torch.device,
        dtype: torch.dtype,
        tae: TAEW21Decoder | None = None,
        tae_path: str | None = None,
        cpu_decoder: TieredTinyCPUDecoder | None = None,
        cpu_decode_default: bool = False,
    ) -> None:
        self.dit = dit
        self.transformer = dit  # xray.py & reverse_lens.py inspect .transformer cross-attention modules
        self.unet = None
        if isinstance(text_encoder, Qwen3TextEncoder):
            self.tokenizer = text_encoder.t5_tokenizer
        elif isinstance(text_encoder, UMT5XXLEncoder):
            self.tokenizer = text_encoder.tokenizer
        else:
            self.tokenizer = None
        self.text_encoder = text_encoder
        self.vae = vae
        self.tae = tae
        self.tae_path = tae_path
        self.is_wan22_video = meta.get("family") == ModelFamily.WAN22_VIDEO
        self.latent_fmt: Wan21LatentFormat | Wan22LatentFormat = (
            Wan22LatentFormat() if self.is_wan22_video else Wan21LatentFormat()
        )
        self.meta = meta
        self.is_video_model = self.is_wan22_video
        self.text_encoder_path = text_encoder_path
        self.vae_path = vae_path
        self.device = device
        self.dtype = dtype
        self.cpu_decode_default = bool(cpu_decode_default)
        self.cpu_decoder: TieredTinyCPUDecoder = (
            cpu_decoder
            if cpu_decoder is not None
            else TieredTinyCPUDecoder(
                family=ModelFamily.WAN22 if self.is_wan22_video else ModelFamily.WAN21,
                tae_path=None if self.is_wan22_video else tae_path,
                lazy_tae=(device.type == "cuda"),
            )
        )
        self.is_ext_local = False
        self.is_native_local = True
        self.slow_text_encoder = True
        self.scheduler = None
        self._cond_cache: dict[str, torch.Tensor] = {}
        self._text_embed_cache: OrderedDict[str, torch.Tensor] = OrderedDict()

    def ensure_vae_loaded(
        self,
        emit: Callable[[dict[str, Any]], None] | None = None,
    ) -> WanVAE | Wan22VAE:
        """Lazy-load full WanVAE / Wan22VAE on demand (only needed for explicit Full VAE or img2img/I2V)."""
        if self.vae is not None:
            return self.vae
        if not self.vae_path or not Path(self.vae_path).is_file():
            if self.is_wan22_video:
                raise FileNotFoundError(
                    "Full Wan 2.2 48-channel VAE (wan2.2_vae.safetensors) is required for I2V encoding or Full VAE decode. "
                    "Use Tiny CPU decode for pure Text-to-Video without the 1.4 GB VAE."
                )
            raise FileNotFoundError(
                "Full Wan/Qwen VAE (qwen_image_vae.safetensors) is required for img2img encoding or Full VAE decode. "
                "Use Tiny CPU decode for Text-to-Image without loading the full VAE."
            )
        if emit:
            emit({"type": StreamEventType.STATUS, "message": f"[Native PyTorch] Lazy-loading full VAE {Path(self.vae_path).name}…"})
        if self.is_wan22_video:
            self.vae = load_wan22_vae(str(self.vae_path), dtype=self.dtype)
        else:
            self.vae = load_wan_vae(str(self.vae_path), dtype=self.dtype)
        return self.vae

    @property
    def denoiser(self) -> torch.nn.Module | None:
        return self.dit

    def capabilities(self) -> ForensicsCapabilities:
        is_wan22 = bool(getattr(self, "is_wan22_video", False) or getattr(self, "is_video_model", False))
        dit = getattr(self, "dit", None) or getattr(self, "transformer", None)
        te = getattr(self, "text_encoder", None)
        tok = getattr(self, "tokenizer", None)
        has_vocab = bool(
            tok is not None
            and te is not None
            and hasattr(te, "get_input_embeddings")
            and hasattr(tok, "get_vocab")
        )
        return ForensicsCapabilities(
            supports_weight_inspection=dit is not None,
            supports_text_encoding=te is not None,
            supports_vocab_embeddings=has_vocab,
            supports_native_snippets=dit is not None,
            supports_concept_batch=bool(te is not None),
            is_video=is_wan22,
            is_hosted=False,
            latent_channels=48 if is_wan22 else 16,
            latent_downsample=16 if is_wan22 else 8,
            backend_name="NativeLocalPipelineFacade",
        )

    def get_device(self) -> torch.device | None:
        dev = getattr(self, "device", None)
        return dev if isinstance(dev, torch.device) else None

    def get_denoiser(self) -> torch.nn.Module | None:
        return getattr(self, "dit", None) or getattr(self, "transformer", None)

    def discover_cross_attn_layers(
        self, text_dim: int | None = None
    ) -> list[CrossAttnLayerInfo]:
        return discover_cross_attn_layers_from_module(self.get_denoiser(), text_dim=text_dim)

    def extract_tokens(self, text: str) -> tuple[list[str], list[bool]]:
        return extract_tokens_from_tokenizer(getattr(self, "tokenizer", None), text)

    def extract_tokens_batch(
        self, texts: list[str]
    ) -> list[tuple[list[str], list[bool]]]:
        return extract_tokens_batch_from_tokenizer(getattr(self, "tokenizer", None), texts)

    _TEXT_EMBED_CACHE_MAX = 256

    def _get_text_embed_cache(self) -> OrderedDict[str, torch.Tensor]:
        cache = getattr(self, "_text_embed_cache", None)
        if cache is None:
            cache = OrderedDict()
            self._text_embed_cache = cache
        return cache

    @torch.inference_mode()
    def _encode_cosmos_text_embeds_cached(
        self,
        texts: list[str],
        max_batch_size: int = 16,
    ) -> list[torch.Tensor]:
        """Batch-encode unpadded Cosmos Image llm_adapter text embeddings with a dedicated bounded CPU cache."""
        if not texts:
            return []
        cache = self._get_text_embed_cache()
        resolved: dict[str, torch.Tensor] = {}
        missing: list[str] = []
        seen_missing: set[str] = set()
        for t in texts:
            if t in resolved or t in seen_missing:
                continue
            cached = cache.get(t)
            if cached is not None:
                cache.move_to_end(t)
                resolved[t] = cached
            else:
                seen_missing.add(t)
                missing.append(t)

        if missing:
            chunk_size = max(1, int(max_batch_size))
            self._move_only("te")
            hiddens, t5_ids_list = self.text_encoder.encode_cosmos_dual_batch(
                missing,
                device=self.device,
                dtype=self.dtype,
                max_batch_size=chunk_size,
            )
            self.dit.llm_adapter.to(self.device)
            adapter_buckets: dict[tuple[int, int], list[int]] = {}
            for idx, (h, t5_ids) in enumerate(zip(hiddens, t5_ids_list, strict=True)):
                adapter_buckets.setdefault((int(h.shape[0]), len(t5_ids)), []).append(idx)

            encoded_missing: list[torch.Tensor | None] = [None] * len(missing)
            for (_q_len, _t5_len), idxs in adapter_buckets.items():
                for start in range(0, len(idxs), chunk_size):
                    chunk_idxs = idxs[start : start + chunk_size]
                    h_batch = torch.stack([hiddens[i] for i in chunk_idxs], dim=0).to(
                        device=self.device, dtype=self.dtype
                    )
                    t5_batch = torch.tensor(
                        [t5_ids_list[i] for i in chunk_idxs],
                        dtype=torch.long,
                        device=self.device,
                    )
                    ctx_batch = self.dit.llm_adapter(h_batch, t5_batch).detach().cpu()
                    for local_i, orig_i in enumerate(chunk_idxs):
                        encoded_missing[orig_i] = ctx_batch[local_i : local_i + 1].contiguous()

            for t, ctx in zip(missing, encoded_missing, strict=True):
                assert ctx is not None
                cache[t] = ctx
                cache.move_to_end(t)
                while len(cache) > self._TEXT_EMBED_CACHE_MAX:
                    cache.popitem(last=False)
                resolved[t] = ctx

        return [resolved[t] for t in texts]

    @torch.inference_mode()
    def encode_text(
        self,
        text: str,
        device: torch.device | str | None = None,
    ) -> tuple[torch.Tensor, list[str], list[bool]]:
        return self.encode_text_batch([text], device=device, max_batch_size=1)[0]

    @torch.inference_mode()
    def encode_text_batch(
        self,
        texts: list[str],
        device: torch.device | str | None = None,
        max_batch_size: int = 16,
    ) -> list[tuple[torch.Tensor, list[str], list[bool]]]:
        if getattr(self, "text_encoder", None) is None:
            raise UnsupportedForensicsCapabilityError(
                "text_encoding",
                "NativeLocalPipelineFacade",
                "NativeLocalPipelineFacade has no text encoder loaded.",
            )
        if not texts:
            return []

        if self.is_video_model:
            ctx_list = self.encode_prompts_cached(texts, max_batch_size=max_batch_size)
        elif isinstance(self.text_encoder, Qwen3TextEncoder) or hasattr(
            self.text_encoder, "encode_cosmos_dual_batch"
        ):
            ctx_list = self._encode_cosmos_text_embeds_cached(texts, max_batch_size=max_batch_size)
        else:
            ctx_list = [self.encode_prompt(t, device=None)[0] for t in texts]

        tok_batch = self.extract_tokens_batch(texts)
        results: list[tuple[torch.Tensor, list[str], list[bool]]] = []
        for ctx, (tokens, valid_mask) in zip(ctx_list, tok_batch, strict=True):
            embeds = ctx.unsqueeze(0) if ctx.ndim == 2 else ctx
            if device is not None:
                embeds = embeds.to(device)
            tokens, valid_mask = align_tokens_to_seq_len(tokens, valid_mask, embeds.shape[1])
            results.append((embeds.detach(), tokens, valid_mask))
        return results

    @torch.inference_mode()
    def encode_concepts(
        self,
        words: list[str],
        *,
        device: torch.device | str | None = None,
        max_fallback_words: int | None = None,
        status_cb: Callable[[str], None] | None = None,
    ) -> tuple[list[str], torch.Tensor]:
        caps = self.capabilities()
        if caps.supports_concept_batch:
            if status_cb:
                status_cb(f"Encoding {len(words)} visual concepts through model text encoder…")
            mat, _ = self.encode_concept_batch(words)
            return list(words), mat.detach().float().cpu()

        selected = list(words)
        if max_fallback_words is not None and len(selected) > max_fallback_words:
            step = max(1, len(selected) // max_fallback_words)
            selected = selected[::step][:max_fallback_words]
        vecs: list[torch.Tensor] = []
        for idx, w in enumerate(selected):
            if status_cb and idx % 16 == 0:
                status_cb(f"Encoding concepts ({idx + 1}/{len(selected)})…")
            emb, _, mask = self.encode_text(w, device=device)
            valid = [i for i, ok in enumerate(mask) if ok]
            if not valid:
                valid = [min(1, emb.shape[1] - 1)]
            vecs.append(emb[0, valid, :].float().mean(dim=0).cpu())
        return selected, torch.stack(vecs, dim=0)

    @torch.inference_mode()
    def encode_probe_phrases(
        self,
        texts: list[str],
        *,
        device: torch.device | str | None = None,
    ) -> dict[str, torch.Tensor]:
        unique_texts = list(dict.fromkeys(texts))
        if not unique_texts:
            return {}

        caps = self.capabilities()
        te = getattr(self, "text_encoder", None)
        dtype = getattr(self, "dtype", torch.float32)

        if caps.is_video:
            if te is not None and hasattr(te, "encode_prompt_batch"):
                batch_ctx = te.encode_prompt_batch(
                    unique_texts,
                    max_len=64,
                    device=torch.device("cpu"),
                    dtype=dtype,
                    max_batch_size=32,
                )
                out: dict[str, torch.Tensor] = {}
                for text, ctx_raw in zip(unique_texts, batch_ctx, strict=False):
                    ctx = ctx_raw.float().detach().cpu()
                    if ctx.ndim == 3:
                        ctx = ctx[0]
                    norms = ctx.norm(dim=-1)
                    valid = norms > 1e-4
                    out[text] = ctx[valid] if valid.any() else ctx[:1]
                return out
            if te is not None and hasattr(te, "encode_prompt"):
                out = {}
                for text in unique_texts:
                    ctx = te.encode_prompt(
                        text, max_len=64, device=torch.device("cpu"), dtype=dtype
                    ).float()[0]
                    norms = ctx.norm(dim=-1)
                    valid = norms > 1e-4
                    out[text] = ctx[valid] if valid.any() else ctx[:1]
                return out
            return {text: torch.zeros((1, 4096), dtype=torch.float32) for text in unique_texts}

        # Cosmos Image native path: length-bucketed GPU batches with a single _move_only("te") call
        if len(unique_texts) == 1:
            (ctx_b,) = self.encode_prompt(unique_texts[0], device=torch.device("cpu"))
            ctx = ctx_b.float()[0]
            norms = ctx.norm(dim=-1)
            valid = norms > 1e-4
            return {unique_texts[0]: ctx[valid] if valid.any() else ctx[:1]}

        mat, _mat_seq = self.encode_concept_batch(unique_texts, device=torch.device("cpu"))
        mat = mat.float().detach().cpu()
        return {text: mat[i : i + 1] for i, text in enumerate(unique_texts)}

    def extract_raw_vocab_embeddings(
        self, target_dim: int
    ) -> tuple[list[str], torch.Tensor] | None:
        if not self.capabilities().supports_vocab_embeddings:
            return None
        return extract_raw_vocab_from_encoder(
            getattr(self, "text_encoder", None),
            getattr(self, "tokenizer", None),
            target_dim,
        )

    @torch.inference_mode()
    def render_snippets(
        self,
        items: list[dict[str, Any]],
        *,
        tier: str = "glimpse",
        cancel_event: Any = None,
        on_snippet: Callable[[str, str, Image.Image, int], None] | None = None,
        guard: Any = None,
    ) -> list[tuple[str, str, Image.Image]]:
        """
        Render concept image snippets using native micro-denoise, two-phase DiT/VAE residency,
        and architecture-specific latent geometry (16-ch / 8x for Cosmos Image, 48-ch / 16x for Wan 2.2 TI2V-5B).
        """
        if not items:
            return []

        caps = self.capabilities()
        if not caps.supports_native_snippets:
            raise UnsupportedForensicsCapabilityError(
                "native_snippets",
                caps.backend_name,
                "NativeLocalPipelineFacade has no loaded DiT for snippet rendering.",
            )

        device = getattr(self, "device", torch.device("cpu"))
        dtype = getattr(self, "dtype", torch.float32)
        is_video = caps.is_video
        latent_channels = caps.latent_channels
        latent_downsample = caps.latent_downsample
        tae = getattr(self, "tae", None)
        vae = getattr(self, "vae", None)
        latent_fmt = getattr(self, "latent_fmt", None)
        te = getattr(self, "text_encoder", None)

        # ROCm-safe micro-denoise parameters (low peak VRAM)
        if tier == "crisp":
            side = 256
            steps = 6
            cfg = 3.6
            batch_max = 1
        else:
            side = 256
            steps = 2
            cfg = 1.0 if is_video else 1.8
            batch_max = 2 if not is_video else 1

        sigmas = build_flow_sigmas(steps, shift=3.0, schedule="simple")
        neg_cpu = self.encode_prompt_cached("") if cfg > 1.05 else None

        # Pre-encode all conditioning tensors while TE is hot (minimizes GPU/CPU swaps)
        conds: list[tuple[dict[str, Any], torch.Tensor]] = []
        for it in items:
            if cancel_event is not None and cancel_event.is_set():
                return []
            blend = it.get("blend")
            if blend and len(blend) >= 2:
                acc: torch.Tensor | None = None
                w_sum = 0.0
                for b_word, b_w in blend:
                    c_i = self.encode_prompt_cached(str(b_word)).float()
                    acc = c_i * float(b_w) if acc is None else (acc + c_i * float(b_w))
                    w_sum += float(b_w)
                assert acc is not None
                c_pos = (acc / max(w_sum, 1e-5)).to(dtype=dtype)
            else:
                c_pos = self.encode_prompt_cached(str(it["prompt"]))
            conds.append((it, c_pos))

        # Keep DiT (+ tiny TAEW2.1) resident on GPU
        if device.type == "cuda" and te is not None and self._module_on_gpu(te):
            te.to("cpu")
            torch.cuda.empty_cache()
        self._move_only("dit")

        out_all: list[tuple[str, str, Image.Image]] = []
        lh, lw = side // latent_downsample, side // latent_downsample
        use_two_phase_vae = tae is None and tier == "crisp" and vae is not None
        staged: list[tuple[list[tuple[dict[str, Any], torch.Tensor]], torch.Tensor, float]] = []

        def _should_stop() -> bool:
            return (cancel_event is not None and cancel_event.is_set()) or (
                guard is not None and guard.is_emergency()
            )

        batched_cfg_disabled = False
        for start in range(0, len(conds), batch_max):
            if _should_stop():
                break
            chunk = conds[start : start + batch_max]
            t0 = time.perf_counter()
            b = len(chunk)

            # Match sequence length across batch if needed
            max_s = max(c.shape[1] for _, c in chunk)
            padded = []
            for _, c in chunk:
                if c.shape[1] < max_s:
                    pad = torch.zeros((1, max_s - c.shape[1], c.shape[2]), dtype=c.dtype)
                    c = torch.cat([c, pad], dim=1)
                padded.append(c)
            cond_pos = torch.cat(padded, dim=0).to(device=device, dtype=dtype)
            cond_neg = None
            cond_cat = None
            if neg_cpu is not None:
                cn = neg_cpu
                if cn.shape[1] < max_s:
                    cn = torch.cat(
                        [cn, torch.zeros((1, max_s - cn.shape[1], cn.shape[2]), dtype=cn.dtype)],
                        dim=1,
                    )
                elif cn.shape[1] > max_s:
                    cn = cn[:, :max_s, :]
                cond_neg = cn.repeat(b, 1, 1).to(device=device, dtype=dtype)
            if cond_neg is not None and cfg > 1.05 and not batched_cfg_disabled:
                cond_cat = torch.cat([cond_pos, cond_neg], dim=0)

            # Deterministic seed per concept word so revisiting produces consistent visuals
            noises = []
            for it, _ in chunk:
                seed = int(hashlib.sha1(str(it["key"]).encode("utf-8")).hexdigest()[:8], 16) % (2**31 - 1)
                g = torch.Generator(device="cpu").manual_seed(seed)
                noises.append(torch.randn((1, latent_channels, 1, lh, lw), dtype=torch.float32, generator=g))
            x = torch.cat(noises, dim=0).to(device=device, dtype=torch.float32)

            last_x0 = x
            aborted = False
            t_vec = x_in = v_pos = v_neg = v = None
            for si in range(steps):
                if _should_stop():
                    aborted = True
                    break
                sigma = float(sigmas[si])
                sigma_next = float(sigmas[si + 1])
                if is_video:
                    t_vec = torch.full((b, 1), sigma, device=device, dtype=torch.float32)
                else:
                    t_vec = torch.full((b,), sigma, device=device, dtype=torch.float32)

                x_in = x.to(dtype=dtype)
                did_batched = False
                if cond_cat is not None and cond_neg is not None and cfg > 1.05 and not batched_cfg_disabled:
                    x_cat: torch.Tensor | None = None
                    t_cat: torch.Tensor | None = None
                    v_both: torch.Tensor | None = None
                    try:
                        x_cat = torch.cat([x_in, x_in], dim=0)
                        t_cat = torch.cat([t_vec, t_vec], dim=0)
                        v_both = self.dit(x_cat, t_cat, cond_cat).float()
                        v_pos, v_neg = v_both.chunk(2, dim=0)
                        v = v_neg + cfg * (v_pos - v_neg)
                        did_batched = True
                    except (torch.cuda.OutOfMemoryError, MemorySafetyError):
                        del x_cat, t_cat, v_both
                        cond_cat = None
                        gc.collect()
                        if device.type == "cuda":
                            torch.cuda.empty_cache()
                        batched_cfg_disabled = True
                        if _should_stop():
                            aborted = True
                            break
                    else:
                        del x_cat, t_cat, v_both

                if not did_batched:
                    v_pos = self.dit(x_in, t_vec, cond_pos).float()
                    if cond_neg is not None and cfg > 1.05:
                        v_neg = self.dit(x_in, t_vec, cond_neg).float()
                        v = v_neg + cfg * (v_pos - v_neg)
                    else:
                        v = v_pos
                last_x0 = x - sigma * v
                x = x + (sigma_next - sigma) * v

            if aborted or _should_stop():
                del cond_pos, cond_neg, cond_cat, x, x_in, last_x0, t_vec, v_pos, v_neg, v
                break

            # Two-phase full-VAE crisp path: stage finished CPU latents while DiT stays resident
            if use_two_phase_vae:
                denoise_s = time.perf_counter() - t0
                staged.append((chunk, last_x0.detach().cpu(), denoise_s))
                del cond_pos, cond_neg, cond_cat, x, x_in, last_x0, t_vec, v_pos, v_neg, v
                continue

            # Decode with fast TAEW2.1 (6-20ms) or LatentRGB fallback (48-ch Wan 2.2 or 16-ch Cosmos)
            if tae is not None:
                u8 = tae.decode_to_uint8_gpu(last_x0.to(device=device, dtype=dtype)).cpu().numpy()
                pils = [Image.fromarray(u8[i]) for i in range(b)]
            elif latent_channels == 48:
                pils = latent_to_rgb_48ch_pils(last_x0, side, side, max_preview_side=256)
            else:
                u8 = latent_to_rgb_uint8_gpu(last_x0, side, side, max_preview_side=256).cpu().numpy()
                pils = [Image.fromarray(u8[i]) for i in range(b)]

            elapsed_ms = int((time.perf_counter() - t0) * 1000)
            for (it, _), im in zip(chunk, pils, strict=False):
                key = str(it["key"]).lower()
                out_all.append((key, tier, im))
                if on_snippet:
                    on_snippet(key, tier, im, elapsed_ms)

        # Phase 2: switch to VAE once and decode all staged crisp latents in input order
        if use_two_phase_vae and staged and not _should_stop():
            self._move_only("vae")
            for chunk, x0_cpu, denoise_s in staged:
                if _should_stop():
                    break
                t_dec0 = time.perf_counter()
                z_out = (
                    latent_fmt.process_out(x0_cpu).to(device=device, dtype=dtype)
                    if latent_fmt is not None
                    else x0_cpu.to(device=device, dtype=dtype)
                )
                if hasattr(vae, "decode_2d"):
                    dec = vae.decode_2d(z_out.squeeze(2))
                else:
                    dec = vae.decode(z_out)
                    if dec.ndim == 5:
                        dec = dec[:, :, 0]
                arr = (
                    ((dec.float().clamp(-1.0, 1.0) + 1.0) * 127.5)
                    .to(torch.uint8)
                    .permute(0, 2, 3, 1)
                    .cpu()
                    .numpy()
                )
                pils = [Image.fromarray(arr[i]) for i in range(len(chunk))]
                del z_out, dec
                elapsed_ms = int((denoise_s + (time.perf_counter() - t_dec0)) * 1000)
                for (it, _), im in zip(chunk, pils, strict=False):
                    key = str(it["key"]).lower()
                    out_all.append((key, tier, im))
                    if on_snippet:
                        on_snippet(key, tier, im, elapsed_ms)

        return out_all

    @torch.inference_mode()
    def encode_prompt(self, prompt: str, device: Any = None, **_kwargs: Any) -> tuple[torch.Tensor]:
        """Diffusers/xray/reverse_lens compatible encoder: returns (cond_tensor,)."""
        if self.is_video_model:
            if isinstance(self.text_encoder, UMT5XXLEncoder):
                ctx = self.text_encoder.encode_prompt(prompt, max_len=512, device=torch.device("cpu"), dtype=self.dtype)
            else:
                ctx = torch.zeros((1, 512, 4096), dtype=self.dtype)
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
        if active != "dit" and self.dit is not None:
            clear_cache = getattr(self.dit, "clear_weight_cache", None)
            if callable(clear_cache):
                clear_cache(disable=True)
                torch.cuda.empty_cache()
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
        """Encode prompt on CPU RAM (UMT5-XXL for Wan 2.2) or GPU (Qwen3 for Cosmos Image)."""
        if text in self._cond_cache:
            return self._cond_cache[text]
        if self.is_video_model:
            if isinstance(self.text_encoder, UMT5XXLEncoder):
                ctx = self.text_encoder.encode_prompt(text, max_len=512, device=torch.device("cpu"), dtype=self.dtype).detach().cpu()
            else:
                ctx = torch.zeros((1, 512, 4096), dtype=self.dtype)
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

    @torch.inference_mode()
    def encode_prompts_cached(self, texts: list[str], max_batch_size: int = 32) -> list[torch.Tensor]:
        """Batch-encode uncached prompts on CPU RAM (UMT5-XXL) and return cached tensors in request order."""
        if not texts:
            return []
        if not self.is_video_model:
            return [self.encode_prompt_cached(t) for t in texts]

        cond_cache = getattr(self, "_cond_cache", None)
        if cond_cache is None:
            cond_cache = {}
            self._cond_cache = cond_cache

        resolved: dict[str, torch.Tensor] = {}
        missing: list[str] = []
        seen_missing: set[str] = set()
        for t in texts:
            if t in resolved or t in seen_missing:
                continue
            cached = cond_cache.get(t)
            if cached is not None:
                resolved[t] = cached
            else:
                seen_missing.add(t)
                missing.append(t)

        if missing:
            if isinstance(self.text_encoder, UMT5XXLEncoder) or hasattr(
                self.text_encoder, "encode_prompt_batch"
            ):
                active_list = self.text_encoder.encode_prompt_batch(
                    missing,
                    max_len=512,
                    device=torch.device("cpu"),
                    dtype=self.dtype,
                    max_batch_size=max(1, int(max_batch_size)),
                )
                encoded_list: list[torch.Tensor] = []
                for active in active_list:
                    ctx = active.unsqueeze(0) if active.ndim == 2 else active
                    if ctx.shape[1] < 512:
                        ctx = torch.nn.functional.pad(ctx, (0, 0, 0, 512 - ctx.shape[1]))
                    encoded_list.append(ctx.detach().cpu())
            else:
                encoded_list = [torch.zeros((1, 512, 4096), dtype=self.dtype) for _ in missing]

            if len(cond_cache) + len(missing) > 64:
                cond_cache.clear()
            for t, ctx in zip(missing, encoded_list, strict=True):
                cond_cache[t] = ctx
                resolved[t] = ctx

        return [resolved[t] for t in texts]

    def tokenize_words(self, text: str) -> list[str]:
        toks = self.text_encoder.t5_tokenizer.tokenize(text)
        out = [t.replace("▁", "").strip() for t in toks]
        return [t for t in out if t]

    _CONCEPT_MAX_BATCH_SIZE = 64
    _WAN_CONCEPT_MAX_BATCH_SIZE = 32
    _WAN_CONCEPT_MAX_LEN = 64

    @torch.inference_mode()
    def encode_concept_batch(self, words: list[str], device: torch.device | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode short concept words for xray.py / reverse_lens.py (3D Brain & Negative LoRA)."""
        if self.is_video_model:
            te = self.text_encoder
            out_dim = int(getattr(getattr(te, "shared", None), "embedding_dim", 4096))
            if not words:
                mat = torch.empty((0, out_dim), dtype=torch.float32)
                return mat, mat.unsqueeze(1)

            def _pool_umt5_active(ctx_raw: torch.Tensor) -> torch.Tensor:
                ctx = ctx_raw.float().detach().cpu()
                if ctx.ndim == 3:
                    ctx = ctx[0]
                if ctx.shape[0] == 0:
                    return torch.zeros((out_dim,), dtype=torch.float32)
                norms = ctx.norm(dim=-1)
                valid = norms > 1e-4
                active = ctx[valid] if valid.any() else ctx[:1]
                return active.mean(dim=0)

            if te is not None and hasattr(te, "encode_prompt_batch"):
                batch_ctx = te.encode_prompt_batch(
                    words,
                    max_len=self._WAN_CONCEPT_MAX_LEN,
                    device=torch.device("cpu"),
                    dtype=self.dtype,
                    max_batch_size=self._WAN_CONCEPT_MAX_BATCH_SIZE,
                )
                mat = torch.stack([_pool_umt5_active(ctx_raw) for ctx_raw in batch_ctx], dim=0)
                return mat, mat.unsqueeze(1)

            if te is not None and hasattr(te, "encode_prompt"):
                pooled_vecs = [
                    _pool_umt5_active(
                        te.encode_prompt(
                            w,
                            max_len=self._WAN_CONCEPT_MAX_LEN,
                            device=torch.device("cpu"),
                            dtype=self.dtype,
                        )
                    )
                    for w in words
                ]
                mat = torch.stack(pooled_vecs, dim=0)
                return mat, mat.unsqueeze(1)

            mat = torch.zeros((len(words), out_dim), dtype=torch.float32)
            return mat, mat.unsqueeze(1)

        if not words:
            out_proj = getattr(getattr(self.dit, "llm_adapter", None), "out_proj", None)
            out_dim = out_proj.out_features if out_proj is not None and hasattr(out_proj, "out_features") else 1024
            mat = torch.empty((0, out_dim), dtype=torch.float32)
            return mat, mat.unsqueeze(1)

        max_batch_size = self._CONCEPT_MAX_BATCH_SIZE
        self._move_only("te")
        hiddens, t5_ids_list = self.text_encoder.encode_cosmos_dual_batch(
            words,
            device=self.device,
            dtype=self.dtype,
            max_batch_size=max_batch_size,
        )
        self.text_encoder.to("cpu")
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        self.dit.llm_adapter.to(self.device)
        adapter_buckets: dict[tuple[int, int], list[int]] = {}
        for idx, (h, t5_ids) in enumerate(zip(hiddens, t5_ids_list, strict=True)):
            adapter_buckets.setdefault((h.shape[0], len(t5_ids)), []).append(idx)

        out: torch.Tensor | None = None
        for (_q_len, _t5_len), idxs in adapter_buckets.items():
            for start in range(0, len(idxs), max_batch_size):
                chunk_idxs = idxs[start : start + max_batch_size]
                h_batch = torch.stack([hiddens[i] for i in chunk_idxs], dim=0).to(
                    device=self.device, dtype=self.dtype
                )
                t5_batch = torch.tensor(
                    [t5_ids_list[i] for i in chunk_idxs],
                    dtype=torch.long,
                    device=self.device,
                )
                ctx = self.dit.llm_adapter(h_batch, t5_batch).float()
                # Mean pool over the actual content tokens (exclude trailing EOS if >1)
                n_tok = ctx.shape[1]
                pooled = ctx[:, : max(1, n_tok - 1)].mean(dim=1) if n_tok > 1 else ctx[:, 0]
                if out is None:
                    out = torch.empty((len(words), pooled.shape[-1]), device=self.device, dtype=torch.float32)
                idx_t = torch.tensor(chunk_idxs, dtype=torch.long, device=self.device)
                out[idx_t] = pooled

        assert out is not None
        mat = out.detach().cpu()  # (N, 1024)
        # Return (mean_vecs, full_seq_vecs) compatible with xray.py/reverse_lens.py
        return mat, mat.unsqueeze(1)

    def unload(self) -> None:
        self.cleanup()

    def cleanup(self) -> None:
        self._cond_cache.clear()
        text_cache = getattr(self, "_text_embed_cache", None)
        if text_cache is not None:
            text_cache.clear()
        self.dit = None  # type: ignore[assignment]
        self.transformer = None  # type: ignore[assignment]
        self.unet = None
        self.text_encoder = None  # type: ignore[assignment]
        self.vae = None
        self.tae = None
        self.cpu_decoder = None  # type: ignore[assignment]
        gc.collect()
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()


def load_native_local_model(
    model_path: str,
    text_encoder_path: str | None = None,
    vae_path: str | None = None,
    emit: Callable[[dict[str, Any]], None] | None = None,
    device: str | torch.device | None = None,
) -> tuple[NativeLocalPipelineFacade, BackendCapabilities]:
    protect_host_from_oom()
    assert_memory_safe("load_native_local_model", min_ram_avail_gb=6.0, check_gpu=False)
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"Local model not found: {model_path}")

    meta = classify_local_model(path)
    is_wan22_vid = meta.get("family") == ModelFamily.WAN22_VIDEO
    is_vid = is_wan22_vid

    req_dev = device.type if isinstance(device, torch.device) else device
    resolved_dev_name = resolve_device_name(req_dev)
    dev = torch.device(resolved_dev_name)
    if dev.type == "cuda":
        dtype = torch.bfloat16
    elif dev.type == "mps":
        dtype = torch.float16
    else:
        dtype = torch.float32
    use_cpu_decode = should_use_tiny_cpu_decode(dev.type)

    v_path = vae_path or meta.get("default_vae")
    if is_wan22_vid and (not v_path or not Path(v_path).is_file()):
        v_path = find_wan22_vae_path([*LOCAL_VAE_DIRS, path.parent])
    has_vae_file = bool(v_path and Path(v_path).is_file())
    if not has_vae_file and not use_cpu_decode:
        if is_wan22_vid:
            raise FileNotFoundError(
                "Wan 2.2 48-channel VAE not found. Place wan2.2_vae.safetensors in ~/models/ or models/vae/."
            )
        raise FileNotFoundError("Wan/Qwen VAE not found. Place qwen_image_vae.safetensors in models/vae or select it in More Settings.")

    dit: CosmosImageDiT | Wan22TI2VDiT
    te: Qwen3TextEncoder | UMT5XXLEncoder | None = None
    vae: WanVAE | Wan22VAE | None = None
    tae: TAEW21Decoder | None = None
    tae_path: str | None = None
    cpu_decoder: TieredTinyCPUDecoder

    if is_wan22_vid:
        if emit:
            emit({"type": StreamEventType.STATUS, "message": f"[Native Wan 2.2] Loading {path.name}…"})
        dit = load_wan22_ti2v_dit(str(path), dtype=dtype)

        te_path = text_encoder_path or meta.get("default_text_encoder") or find_umt5_path([*LOCAL_TEXT_ENCODER_DIRS, path.parent])
        if te_path and Path(te_path).is_file() and (
            text_encoder_path is not None or "umt5" in Path(te_path).name.lower() or "t5" in Path(te_path).name.lower()
        ):
            if emit:
                emit({"type": StreamEventType.STATUS, "message": f"[Native Wan 2.2] Loading {Path(te_path).name} on CPU RAM…"})
            te = load_umt5_xxl(str(te_path), dtype=dtype)
        else:
            raise FileNotFoundError(
                "UMT5-XXL text encoder not found. Place umt5_xxl_fp8_e4m3fn_scaled.safetensors in ~/models/ or models/text_encoders/."
            )
        if use_cpu_decode:
            cpu_decoder = TieredTinyCPUDecoder(family=ModelFamily.WAN22, lazy_tae=False)
            if emit:
                emit({"type": StreamEventType.STATUS, "message": f"[Tiny CPU Decode] Skipping 1.4 GB Wan 2.2 VAE — ready ({cpu_decoder.summary})"})
        else:
            assert v_path is not None
            if emit:
                emit({"type": StreamEventType.STATUS, "message": f"[Native Wan 2.2] Loading 48-ch VAE {Path(v_path).name}…"})
            vae = load_wan22_vae(str(v_path), dtype=dtype)
            cpu_decoder = TieredTinyCPUDecoder(family=ModelFamily.WAN22, lazy_tae=True)
    else:
        te_path = text_encoder_path or meta.get("default_text_encoder")
        if not te_path or not Path(te_path).is_file():
            raise FileNotFoundError("Qwen3 text encoder not found. Place qwen_3_06b_base.safetensors in models/text_encoders or select it in More Settings.")
        if emit:
            emit({"type": StreamEventType.STATUS, "message": f"[Native PyTorch] Loading {path.name}…"})
        dit = load_cosmos_image_dit(str(path), dtype=dtype)
        if emit:
            emit({"type": StreamEventType.STATUS, "message": f"[Native PyTorch] Loading {Path(te_path).name}…"})
        te = load_qwen3_encoder(str(te_path), dtype=dtype)
        tae_path = find_taew21_path([*LOCAL_VAE_DIRS, path.parent])
        if use_cpu_decode:
            cpu_decoder = TieredTinyCPUDecoder(family=ModelFamily.WAN21, tae_path=tae_path, lazy_tae=False)
            if emit:
                emit({"type": StreamEventType.STATUS, "message": f"[Tiny CPU Decode] Skipping full WanVAE — ready ({cpu_decoder.summary})"})
        else:
            assert v_path is not None
            if emit:
                emit({"type": StreamEventType.STATUS, "message": f"[Native PyTorch] Loading {Path(v_path).name}…"})
            vae = load_wan_vae(str(v_path), dtype=dtype)
            if tae_path:
                try:
                    if emit:
                        emit({"type": StreamEventType.STATUS, "message": f"[Native PyTorch] Loading fast preview {Path(tae_path).name}…"})
                    tae = load_taew21(tae_path, dtype=dtype).to(dev)
                except Exception:
                    log_warning("preview decoder unavailable")
                    tae = None
                    tae_path = None
            cpu_decoder = TieredTinyCPUDecoder(family=ModelFamily.WAN21, tae_path=tae_path, lazy_tae=True)

    facade = NativeLocalPipelineFacade(
        dit,
        te,
        vae,
        meta,
        str(te_path) if te_path else None,
        str(v_path) if has_vae_file and v_path else None,
        dev,
        dtype,
        tae=tae,
        tae_path=tae_path,
        cpu_decoder=cpu_decoder,
        cpu_decode_default=use_cpu_decode,
    )
    # Optional driver-agnostic torch.compile (set MAGIC_MIRROR_COMPILE=1 to fuse norms/RoPE/AdaLN via Triton)
    if dev.type == "cuda" and os.environ.get("MAGIC_MIRROR_COMPILE", "0") == "1" and hasattr(dit, "enable_compile"):
        try:
            dit.enable_compile(mode=os.environ.get("MAGIC_MIRROR_COMPILE_MODE", "default"), dynamic=True)
        except Exception:
            log_warning("torch.compile unavailable; continuing in eager mode")

    arch_label = (
        "Wan 2.2 TI2V-5B (Native PyTorch GGUF)"
        if is_wan22_vid
        else "Cosmos Image DiT (Native PyTorch)"
    )
    sched_label = "Wan22FlowMatch" if is_wan22_vid else "NativeFlowEuler"
    caps: BackendCapabilities = build_backend_capabilities(
        pipeline_class=facade.__class__.__name__,
        is_dit=True,
        is_video=bool(is_vid),
        is_flow_match=True,
        model_id=str(path),
        family=meta["family"],
        arch=arch_label,
        input_kind="video" if is_vid else "text",
        modality="video" if is_vid else "image",
        backend="native_pytorch",
        local_kind="diffusion_model",
        scheduler_class=sched_label,
        latent_channels=48 if is_wan22_vid else 16,
        spatial_stride=32 if is_wan22_vid else 16,
        is_5d_latent=True,
        supports_prompt=True,
        supports_negative_prompt=True,
        supports_class_labels=False,
        supports_image=True,
        native_image=True,
        supports_mask=not is_wan22_vid,
        native_mask=not is_wan22_vid,
        supports_control_image=False,
        supports_strength=True,
        supports_guidance_scale=True,
        supports_size=True,
        supports_weight_inspection=True,
        supports_sculpt=True,
        default_size=meta.get("default_size", 768),
        default_width=meta.get("default_width", meta.get("default_size", 768)),
        default_height=meta.get("default_height", meta.get("default_size", 768)),
        default_frames=meta.get("default_frames", 17),
        default_fps=meta.get("default_fps", 16),
        text_encoder_path=str(te_path) if te_path else None,
        vae_path=str(v_path) if has_vae_file and v_path else None,
        tae_path=tae_path,
        vae_loaded=vae is not None,
        cpu_decode_default=use_cpu_decode,
        cpu_decode_tier=cpu_decoder.active_tier_name,
        cpu_decode_summary=cpu_decoder.summary,
        class_count=0,
        class_examples=[],
        call_params=(
            ["prompt", "negative_prompt", "width", "height", "steps", "guidance_scale", "strength", "image"]
            if is_wan22_vid
            else ["prompt", "negative_prompt", "width", "height", "steps", "guidance_scale", "strength", "image", "mask"]
        ),
    )
    return facade, caps


def _vae_video_to_pils(dec: torch.Tensor) -> list[list[Image.Image]]:
    # dec: (B, 3, T, H, W) in [-1, 1] -> list[batch][frame]
    return tensor_to_pils(dec, layout="ncthw", value_range="neg_one_one", round_values=False)  # type: ignore[return-value]


def _vae_tensor_to_uint8_gpu(dec: torch.Tensor) -> torch.Tensor:
    """Full-precision FP32 -> rounded uint8 HWC conversion on GPU (zero BF16 gradient banding)."""
    return tensor_to_uint8_gpu(dec, layout="nchw", value_range="neg_one_one", round_values=True)


def _vae_tensor_to_pils(dec: torch.Tensor) -> list[Image.Image]:
    return tensor_to_pils(dec, layout="nchw", value_range="neg_one_one", round_values=True)  # type: ignore[return-value]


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
                    arr = payload.cpu().numpy() if payload.device.type != "cpu" else payload.numpy()
                    # Image.fromarray copies pixel bytes into Pillow's own buffer, so payload can be recycled safely
                    pils = [Image.fromarray(arr[i]) for i in range(arr.shape[0])]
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
        if hasattr(torch.cuda, "is_initialized") and torch.cuda.is_initialized():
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
                        [Image.fromarray(arr[bi, fi]) for fi in range(arr.shape[1])]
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


def _resolve_native_cpu_decode(facade: Any, req: Any) -> bool:
    """Return True when native image/video streaming should use the tiered tiny CPU decoder."""
    req_decoder = str(getattr(req, "preview_decoder", "") or "").strip().lower()
    if req_decoder == PreviewDecoder.TINY_CPU:
        return True
    if req_decoder == PreviewDecoder.VAE:
        return False
    if env_cpu_decode_enabled():
        return True
    return bool(getattr(facade, "cpu_decode_default", False)) or getattr(facade, "vae", None) is None


def _resolve_native_preview_decoder(facade: Any, req: Any, use_tiny_cpu: bool) -> str:
    """Resolve the effective native preview decoder strictly from req.preview_decoder."""
    if use_tiny_cpu:
        return PreviewDecoder.TINY_CPU
    req_decoder = str(getattr(req, "preview_decoder", "") or "").strip().lower()
    if req_decoder in (
        PreviewDecoder.TINY_CPU,
        PreviewDecoder.LATENT_RGB,
        PreviewDecoder.TAESD,
        PreviewDecoder.VAE,
    ):
        return req_decoder
    return PreviewDecoder.TAESD if getattr(facade, "tae", None) is not None else PreviewDecoder.LATENT_RGB


def _get_facade_cpu_decoder(facade: Any, *, family: str) -> TieredTinyCPUDecoder:
    dec = getattr(facade, "cpu_decoder", None)
    if dec is not None:
        return dec
    dec = TieredTinyCPUDecoder(
        family=family,
        tae_path=None if family == ModelFamily.WAN22 else getattr(facade, "tae_path", None),
        lazy_tae=False,
    )
    try:
        facade.cpu_decoder = dec
    except Exception:
        pass
    return dec


def _ensure_facade_vae(facade: Any, emit: Callable[[dict[str, Any]], None] | None = None) -> Any:
    ensure_fn = getattr(facade, "ensure_vae_loaded", None)
    if callable(ensure_fn):
        return ensure_fn(emit=emit)
    return facade.vae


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
    guard: ResourceGuard | None = None,
) -> tuple[list[Any], int]:
    """Run pure-PyTorch Cosmos Image or Wan 2.2 TI2V-5B with live streaming."""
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
        guard=guard,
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
    guard = dispatch.guard

    if facade.is_wan22_video:
        return _run_wan22_video_stream(dispatch)
    width = max(16, (int(width) // 16) * 16)
    height = max(16, (int(height) // 16) * 16)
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
    use_tiny_cpu = _resolve_native_cpu_decode(facade, req)
    preview_mode = _resolve_native_preview_decoder(facade, req, use_tiny_cpu)
    cpu_dec = (
        _get_facade_cpu_decoder(facade, family=ModelFamily.WAN21)
        if (use_tiny_cpu or preview_mode == PreviewDecoder.TINY_CPU)
        else None
    )

    t_start = time.perf_counter()
    last_emit_t = t_start

    # 1) Encode prompts (cached across runs!)
    if len(set(prompts)) == 1:
        pos_cpu = facade.encode_prompt_cached(prompts[0]).repeat(batch_size, 1, 1)
    else:
        pos_list = [facade.encode_prompt_cached(p) for p in prompts]
        pos_cpu = torch.cat(pos_list, dim=0)
    neg_cpu = facade.encode_prompt_cached(req.negative_prompt.strip()).repeat(batch_size, 1, 1)

    # 2) Optional img2img VAE encode (+ optional inpaint latent mask)
    base_latent_in: torch.Tensor | None = None
    latent_mask: torch.Tensor | None = None
    denoise_strength = 1.0
    if input_pil is not None:
        vae_mod = _ensure_facade_vae(facade, emit=emit)
        facade._move_only("vae")
        arr = np.asarray(input_pil.resize((width, height), Image.Resampling.LANCZOS), dtype=np.float32) / 127.5 - 1.0
        img_t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).unsqueeze(2).to(device=facade.device, dtype=facade.dtype)
        with torch.inference_mode():
            enc = vae_mod.encode(img_t).float()
            base_latent_in = facade.latent_fmt.process_in(enc).repeat(batch_size, 1, 1, 1, 1).cpu()
        denoise_strength = max(0.05, min(1.0, float(req.strength)))
        if mask_pil is not None:
            lw, lh = width // 8, height // 8
            m_resized = mask_pil.convert("L").resize((lw, lh), Image.Resampling.BILINEAR)
            m_arr = np.clip(np.asarray(m_resized, dtype=np.float32).copy() / 255.0, 0.0, 1.0)
            latent_mask = torch.from_numpy(m_arr).view(1, 1, 1, lh, lw)

    # 3) Keep DiT (+ tiny 11 MB TAEW2.1 if present, or WanVAE fallback) resident on GPU
    if facade.device.type == "cuda" and facade._module_on_gpu(facade.text_encoder):
        facade.text_encoder.to("cpu")
        torch.cuda.empty_cache()
    facade._move_only("dit")
    has_tae = (preview_mode == PreviewDecoder.TAESD) and (facade.tae is not None)
    if preview_mode == PreviewDecoder.VAE and facade.vae is not None:
        facade._move_only("vae")
    cond_pos = pos_cpu.to(device=facade.device, dtype=facade.dtype)
    cond_neg = neg_cpu.to(device=facade.device, dtype=facade.dtype)
    presenter = _AsyncFramePresenter(emit)

    def _decode_and_emit(
        lat_tensor: torch.Tensor,
        step_num: float,
        stage_label: str,
        cw: int,
        ch: int,
        *,
        crisp: bool,
    ) -> None:
        nonlocal last_emit_t
        if cancel_event.is_set():
            return

        if preview_mode == PreviewDecoder.TINY_CPU and cpu_dec is not None:
            pils, dec_name = (
                cpu_dec.decode_crisp(lat_tensor, cw, ch)
                if crisp
                else cpu_dec.decode_preview(lat_tensor, cw, ch, max_preview_side=256)
            )
            now = time.perf_counter()
            step_ms = int((now - last_emit_t) * 1000)
            last_emit_t = now
            ev_cpu: dict[str, Any] = {
                "type": StreamEventType.STEP,
                "run_id": req.run_id,
                "step": step_num,
                "total_steps": steps,
                "stage": stage_label,
                "decoder": dec_name,
                "elapsed_ms": int((now - t_start) * 1000),
                "step_ms": step_ms,
                "is_video": False,
            }
            presenter.submit_pils(pils, ev_cpu)
            return

        if preview_mode == PreviewDecoder.TAESD and facade.tae is not None:
            with torch.inference_mode():
                u8_gpu = facade.tae.decode_to_uint8_gpu(
                    lat_tensor.detach().to(device=facade.device, dtype=facade.dtype)
                )
            now = time.perf_counter()
            step_ms = int((now - last_emit_t) * 1000)
            last_emit_t = now
            ev_tae: dict[str, Any] = {
                "type": StreamEventType.STEP,
                "run_id": req.run_id,
                "step": step_num,
                "total_steps": steps,
                "stage": stage_label,
                "decoder": PreviewDecoder.TAEW21,
                "elapsed_ms": int((now - t_start) * 1000),
                "step_ms": step_ms,
                "is_video": False,
            }
            presenter.submit_gpu_uint8(u8_gpu, ev_tae)
            return

        if preview_mode == PreviewDecoder.VAE:
            vae_mod = _ensure_facade_vae(facade, emit=emit)
            if vae_mod is not None:
                facade._move_only("vae")
                with torch.inference_mode():
                    z_out = facade.latent_fmt.process_out(lat_tensor.detach()).to(
                        device=facade.device, dtype=facade.dtype
                    )
                    dec = vae_mod.decode_2d(z_out.squeeze(2) if z_out.ndim == 5 else z_out)
                    u8_gpu = _vae_tensor_to_uint8_gpu(dec)
                facade._move_only("dit")
                now = time.perf_counter()
                step_ms = int((now - last_emit_t) * 1000)
                last_emit_t = now
                ev_vae: dict[str, Any] = {
                    "type": StreamEventType.STEP,
                    "run_id": req.run_id,
                    "step": step_num,
                    "total_steps": steps,
                    "stage": stage_label,
                    "decoder": PreviewDecoder.VAE,
                    "elapsed_ms": int((now - t_start) * 1000),
                    "step_ms": step_ms,
                    "is_video": False,
                }
                presenter.submit_gpu_uint8(u8_gpu, ev_vae)
                return

        # "latent_rgb" or fallback when "taesd" has no facade.tae
        u8_gpu = latent_to_rgb_uint8_gpu(lat_tensor, cw, ch, max_preview_side=256)
        now = time.perf_counter()
        step_ms = int((now - last_emit_t) * 1000)
        last_emit_t = now
        ev_rgb: dict[str, Any] = {
            "type": StreamEventType.STEP,
            "run_id": req.run_id,
            "step": step_num,
            "total_steps": steps,
            "stage": stage_label,
            "decoder": PreviewDecoder.LATENT_RGB,
            "elapsed_ms": int((now - t_start) * 1000),
            "step_ms": step_ms,
            "is_video": False,
        }
        presenter.submit_gpu_uint8(u8_gpu, ev_rgb)

    def _emit_preview(lat_tensor: torch.Tensor, step_num: float, stage_label: str, cw: int, ch: int) -> None:
        _decode_and_emit(lat_tensor, step_num, stage_label, cw, ch, crisp=False)

    def _emit_crisp_stage(lat_tensor: torch.Tensor, step_num: float, stage_label: str, cw: int, ch: int) -> None:
        """Live neural/RGB decode strictly honoring req.preview_decoder."""
        _decode_and_emit(lat_tensor, step_num, stage_label, cw, ch, crisp=True)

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
            latent_mask=latent_mask,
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
            guard=guard,
        )
    except CancelledError:
        presenter.flush()
        return [], 0

    if cancel_event.is_set():
        presenter.flush()
        return [], 0

    # 4) Final decode: tiered tiny CPU decoder on GPU-less/tiny_cpu mode, else full 2D WanVAE
    if use_tiny_cpu and cpu_dec is not None:
        final_pils, _ = cpu_dec.decode_final(final_lat_in.detach(), width=width, height=height, normalized=True)
        del cond_pos, cond_neg, final_lat_in
        presenter.flush()
        return final_pils, steps

    final_lat_out = facade.latent_fmt.process_out(final_lat_in).detach()
    del cond_pos, cond_neg, final_lat_in
    vae_mod = _ensure_facade_vae(facade, emit=emit)
    facade._move_only("vae")
    with torch.inference_mode():
        dec = vae_mod.decode_2d(final_lat_out.squeeze(2).to(device=facade.device, dtype=facade.dtype))
        final_pils = _vae_tensor_to_pils(dec)
    presenter.flush()
    return final_pils, steps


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
    guard: ResourceGuard | None = None,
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
        guard=guard,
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
    guard = dispatch.guard

    width = max(32, (int(width) // 32) * 32)
    height = max(32, (int(height) // 32) * 32)
    steps = max(1, min(80, int(req.steps)))
    num_frames = max(1, min(81, int(getattr(req, "num_frames", 25))))
    # Align num_frames to 4n + 1 (n >= 0)
    num_frames = ((num_frames - 1) // 4) * 4 + 1

    protect_host_from_oom()
    active_guard = guard if guard is not None else get_shared_guard()
    if facade.device.type == "cuda":
        if active_guard.policy.enabled:
            apply_safe_vram_ceiling(
                active_guard.policy.process_vram_fraction,
                reserve_gb=active_guard.policy.min_vram_free_gb,
            )
        dec_guard = active_guard.check_preflight(
            PreflightAction.VIDEO_GEN,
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
    use_half_step = bool(getattr(req, "half_step_cfg", False))
    req_decoder = str(getattr(req, "preview_decoder", "") or "").strip().lower()
    use_tiny_cpu = _resolve_native_cpu_decode(facade, req)
    use_full_vae_preview = (req_decoder == PreviewDecoder.VAE) and not use_tiny_cpu
    cpu_dec = _get_facade_cpu_decoder(facade, family=ModelFamily.WAN22) if use_tiny_cpu else None

    t_start = time.perf_counter()
    last_emit_t = t_start

    # 1) Encode prompts via UMT5-XXL on CPU RAM (0 GB VRAM!)
    neg_prompt = req.negative_prompt.strip()
    distinct_prompts = list(dict.fromkeys(prompts))
    encode_batch = getattr(facade, "encode_prompts_cached", None)
    if callable(encode_batch):
        to_encode = list(distinct_prompts)
        if neg_prompt not in distinct_prompts:
            to_encode.append(neg_prompt)
        encoded_map = dict(zip(to_encode, encode_batch(to_encode), strict=True))
        if len(distinct_prompts) == 1:
            pos_cpu = encoded_map[distinct_prompts[0]].repeat(batch_size, 1, 1)
        else:
            pos_cpu = torch.cat([encoded_map[p] for p in prompts], dim=0)
        neg_cpu = encoded_map[neg_prompt].repeat(batch_size, 1, 1)
    else:
        if len(distinct_prompts) == 1:
            pos_cpu = facade.encode_prompt_cached(distinct_prompts[0]).repeat(batch_size, 1, 1)
        else:
            pos_cpu = torch.cat([facade.encode_prompt_cached(p) for p in prompts], dim=0)
        neg_cpu = facade.encode_prompt_cached(neg_prompt).repeat(batch_size, 1, 1)

    # 2) Optional I2V frame-0 encoding via 48-ch Wan22VAE
    cond_frame0_lat_in: torch.Tensor | None = None
    if input_pil is not None:
        if facade.device.type == "cuda" and facade._module_on_gpu(facade.dit):
            facade.dit.to("cpu")
            torch.cuda.empty_cache()
        vae_mod = _ensure_facade_vae(facade, emit=emit)
        facade._move_only("vae")
        arr = np.asarray(input_pil.resize((width, height), Image.Resampling.LANCZOS), dtype=np.float32) / 127.5 - 1.0
        img_t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).unsqueeze(2).to(device=facade.device, dtype=facade.dtype)
        with torch.inference_mode():
            enc = vae_mod.encode(img_t).float()
            cond_frame0_lat_in = facade.latent_fmt.process_in(enc).repeat(batch_size, 1, 1, 1, 1).cpu()
        if facade.device.type == "cuda":
            if hasattr(vae_mod, "to"):
                vae_mod.to("cpu")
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
        if use_tiny_cpu and cpu_dec is not None:
            vids, dec_name = cpu_dec.decode_video_preview(lat_5d, cw, ch, max_preview_side=320)
            now = time.perf_counter()
            step_ms = int((now - last_emit_t) * 1000)
            last_emit_t = now
            ev_cpu: dict[str, Any] = {
                "type": StreamEventType.STEP,
                "run_id": req.run_id,
                "step": step_num,
                "total_steps": steps,
                "stage": stage_label,
                "decoder": dec_name,
                "elapsed_ms": int((now - t_start) * 1000),
                "step_ms": step_ms,
                "is_video": True,
            }
            presenter.submit_pil_videos(vids, ev_cpu)
            return
        if use_full_vae_preview:
            if cancel_event.is_set():
                return
            vae_mod = _ensure_facade_vae(facade, emit=emit)
            lat_out = facade.latent_fmt.process_out(lat_5d.detach())
            if facade.device.type == "cuda":
                lat_out = lat_out.cpu()
            try:
                clear_cache = getattr(facade.dit, "clear_weight_cache", None)
                if callable(clear_cache):
                    clear_cache(disable=True)
                    if facade.device.type == "cuda":
                        torch.cuda.empty_cache()
                facade._move_only("vae")
                with torch.inference_mode():
                    dec = vae_mod.decode(lat_out.to(device=facade.device, dtype=facade.dtype))
                vids = _vae_video_to_pils(dec)
                del dec, lat_out
            finally:
                facade._move_only("dit")
                if facade.device.type == "cuda":
                    torch.cuda.empty_cache()
            if cancel_event.is_set():
                return
            now = time.perf_counter()
            step_ms = int((now - last_emit_t) * 1000)
            last_emit_t = now
            ev_vae: dict[str, Any] = {
                "type": StreamEventType.STEP,
                "run_id": req.run_id,
                "step": step_num,
                "total_steps": steps,
                "stage": stage_label,
                "decoder": PreviewDecoder.VAE,
                "elapsed_ms": int((now - t_start) * 1000),
                "step_ms": step_ms,
                "is_video": True,
            }
            presenter.submit_pil_videos(vids, ev_vae)
            return
        with torch.inference_mode():
            u8_gpu = latent_video_to_rgb_48ch_u8_gpu(lat_5d, cw, ch, max_preview_side=320)
        now = time.perf_counter()
        step_ms = int((now - last_emit_t) * 1000)
        last_emit_t = now
        ev: dict[str, Any] = {
            "type": StreamEventType.STEP,
            "run_id": req.run_id,
            "step": step_num,
            "total_steps": steps,
            "stage": stage_label,
            "decoder": PreviewDecoder.LATENT_RGB,
            "elapsed_ms": int((now - t_start) * 1000),
            "step_ms": step_ms,
            "is_video": True,
        }
        presenter.submit_gpu_uint8(u8_gpu, ev)

    try:
        assert isinstance(facade.dit, Wan22TI2VDiT)
        n_tokens = compute_video_token_count(width, height, num_frames, spatial_stride=32) * max(1, batch_size)
        cache_budget_bytes = compute_wan22_weight_cache_budget_bytes(
            device=facade.device,
            active_guard=active_guard,
            n_tokens=n_tokens,
            use_full_vae_preview=use_full_vae_preview,
        )
        with facade.dit.weight_cache_scope(cache_budget_bytes, dtype=facade.dtype):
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
                guard=active_guard,
            )
    except CancelledError:
        presenter.flush(drop_pending=True)
        return [], 0
    except Exception:
        presenter.flush(drop_pending=True)
        raise
    finally:
        if facade.device.type == "cuda":
            torch.cuda.empty_cache()

    if cancel_event.is_set():
        presenter.flush(drop_pending=True)
        return [], 0

    # 4) Final decode: Tiny CPU video decoder (with temporal expansion, 0 VAE!) OR full 48-ch Wan22VAE
    try:
        if use_tiny_cpu and cpu_dec is not None:
            final_videos, _ = cpu_dec.decode_video_final(
                final_lat_in.detach(),
                width=width,
                height=height,
                target_frames=num_frames,
                normalized=True,
            )
            del cond_pos, cond_neg, final_lat_in
            presenter.flush()
            return final_videos, steps

        final_lat_out = facade.latent_fmt.process_out(final_lat_in).detach().cpu()
        del cond_pos, cond_neg, final_lat_in
        if facade.device.type == "cuda":
            facade.dit.to("cpu")
            torch.cuda.empty_cache()
        vae_mod = _ensure_facade_vae(facade, emit=emit)
        facade._move_only("vae")
        with torch.inference_mode():
            dec = vae_mod.decode(final_lat_out.to(device=facade.device, dtype=facade.dtype))
        final_videos = _vae_video_to_pils(dec)
        del dec, final_lat_out
        if facade.device.type == "cuda":
            if hasattr(vae_mod, "to"):
                vae_mod.to("cpu")
            torch.cuda.empty_cache()
    except Exception:
        presenter.flush(drop_pending=True)
        raise
    presenter.flush()
    return final_videos, steps
