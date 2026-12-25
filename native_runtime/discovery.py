"""Local checkpoint discovery, safetensors/GGUF architecture inspection, and persistent header caching."""
from __future__ import annotations

import json
import os
import stat
import struct
import tempfile
import threading
from pathlib import Path
from typing import Any

# Model data folders (reads .safetensors weights directly; add extra roots via MAGIC_MIRROR_MODEL_ROOTS)
_APP_DIR = Path(__file__).resolve().parent.parent
_USER_MODELS_ROOT = Path.home() / "models"


def _extra_model_roots() -> list[Path]:
    roots: list[Path] = []
    for raw in os.environ.get("MAGIC_MIRROR_MODEL_ROOTS", "").split(":"):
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
LOCAL_TEXT_ENCODER_DIRS = [*[r / "text_encoders" for r in _BASE_ROOTS], *[r / "clip" for r in _BASE_ROOTS]]
LOCAL_VAE_DIRS = [*[r / "vae" for r in _BASE_ROOTS]]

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


def _load_arch_cache_locked(cache_path: Path | None = None) -> dict[str, dict[str, Any]]:
    global _arch_cache
    if _arch_cache is not None:
        return _arch_cache
    entries: dict[str, dict[str, Any]] = {}
    resolved_cache_path = cache_path if cache_path is not None else _ARCH_CACHE_PATH
    if resolved_cache_path.is_file():
        try:
            raw = json.loads(resolved_cache_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and raw.get("version") == _ARCH_CACHE_VERSION and isinstance(raw.get("entries"), dict):
                for k, v in raw["entries"].items():
                    if (
                        isinstance(k, str)
                        and isinstance(v, dict)
                        and isinstance(v.get("mtime_ns"), int)
                        and isinstance(v.get("size"), int)
                        and v.get("arch") in _VALID_NATIVE_ARCHES
                    ):
                        entries[k] = {"mtime_ns": v["mtime_ns"], "size": v["size"], "arch": v["arch"]}
        except Exception:
            entries = {}
    _arch_cache = entries
    return _arch_cache


def _save_arch_cache_locked(cache_path: Path | None = None) -> None:
    global _arch_cache_dirty
    if not _arch_cache_dirty or _arch_cache is None:
        return
    resolved_cache_path = cache_path if cache_path is not None else _ARCH_CACHE_PATH
    tmp_path: str | None = None
    try:
        resolved_cache_path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps({"version": _ARCH_CACHE_VERSION, "entries": _arch_cache}, separators=(",", ":"))
        fd, tmp_path = tempfile.mkstemp(
            prefix=".native_arch_cache_", suffix=".tmp", dir=str(resolved_cache_path.parent)
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
        except Exception:
            try:
                os.close(fd)
            except OSError:
                pass
            raise
        os.replace(tmp_path, resolved_cache_path)
        tmp_path = None
        _arch_cache_dirty = False
    except Exception:
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def flush_arch_cache(*, cache_path: Path | None = None) -> None:
    """Persist any pending in-memory architecture cache updates to disk."""
    with _arch_cache_lock:
        _save_arch_cache_locked(cache_path=cache_path)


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
    """Inspect a safetensors header directly for the three native Cosmos/Wan2.2 key suffixes."""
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
        has_x_emb = has_llm_adapter = has_cosmos_vid = False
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
        return "cosmos_video" if has_cosmos_vid else None
    except Exception:
        return None


def _detect_native_arch(model_path: str, *, _defer_save: bool = False, cache_path: Path | None = None) -> str | None:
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
    mtime_ns, size = st.st_mtime_ns, st.st_size

    with _arch_cache_lock:
        cache = _load_arch_cache_locked(cache_path=cache_path)
        entry = cache.get(resolved)
        if entry is not None and entry["mtime_ns"] == mtime_ns and entry["size"] == size:
            return entry["arch"]

    if suf == ".gguf":
        from .wan22_dit import detect_wan22_ti2v_arch

        arch: str | None = "wan22_video" if detect_wan22_ti2v_arch(p) else None
    else:
        arch = _inspect_safetensors_arch(p)

    with _arch_cache_lock:
        cache = _load_arch_cache_locked(cache_path=cache_path)
        cache[resolved] = {"mtime_ns": mtime_ns, "size": size, "arch": arch}
        _arch_cache_dirty = True
        if not _defer_save:
            _save_arch_cache_locked(cache_path=cache_path)
    return arch


def is_native_supported(model_path: str, *, cache_path: Path | None = None) -> bool:
    """Return True if this local checkpoint is supported natively with pure PyTorch."""
    return _detect_native_arch(model_path, cache_path=cache_path) is not None


def _scan_asset_files(dirs: list[Path], extensions: tuple[str, ...] = _ASSET_FILE_EXTS) -> list[Path]:
    files: list[Path] = []
    for d in dirs:
        if d.is_dir():
            for f in sorted(d.iterdir()):
                if f.is_file() and f.suffix.lower() in extensions:
                    files.append(f)
    return files


def _find_matching_file(
    dirs: list[Path], preferred_substrings: list[str], scanned_files: list[Path] | None = None
) -> str | None:
    files = scanned_files if scanned_files is not None else _scan_asset_files(dirs, _ASSET_FILE_EXTS)
    for sub in preferred_substrings:
        sub_l = sub.lower()
        for f in files:
            if sub_l in f.name.lower():
                return str(f)
    return str(files[0]) if files else None


def list_local_text_encoders(
    scanned_files: list[Path] | None = None, *, te_dirs: list[Path] | None = None
) -> list[dict[str, str]]:
    dirs = te_dirs if te_dirs is not None else LOCAL_TEXT_ENCODER_DIRS
    files = scanned_files if scanned_files is not None else _scan_asset_files(dirs, _TEXT_ENCODER_EXTS)
    seen: set[str] = set()
    out: list[dict[str, str]] = []
    for f in files:
        if f.suffix.lower() in _TEXT_ENCODER_EXTS and f.name not in seen:
            seen.add(f.name)
            out.append({"name": f.name, "path": str(f)})
    return out


def list_local_vaes(
    scanned_files: list[Path] | None = None, *, vae_dirs: list[Path] | None = None
) -> list[dict[str, str]]:
    dirs = vae_dirs if vae_dirs is not None else LOCAL_VAE_DIRS
    files = scanned_files if scanned_files is not None else _scan_asset_files(dirs, _VAE_EXTS)
    seen: set[str] = set()
    out: list[dict[str, str]] = []
    for f in files:
        if f.suffix.lower() not in _VAE_EXTS:
            continue
        nl = f.name.lower()
        if "taew2" in nl or "lighttae" in nl:
            continue
        if f.name not in seen:
            seen.add(f.name)
            out.append({"name": f.name, "path": str(f)})
    return out


def _model_entry(path: Path, size_gb: float, **fields: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "id": str(path),
        "local_kind": "diffusion_model",
        "input_kind": "text",
        "modality": "image",
        "default_teacache": False,
        "default_scheduler": "euler",
        "size_gb": size_gb,
    }
    base.update(fields)
    return base


def classify_local_model(
    path: Path,
    text_encoder_files: list[Path] | None = None,
    vae_files: list[Path] | None = None,
    *,
    _defer_cache_save: bool = False,
    te_dirs: list[Path] | None = None,
    vae_dirs: list[Path] | None = None,
    cache_path: Path | None = None,
) -> dict[str, Any]:
    from prompt_probe import get_family_presets

    resolved_te_dirs = te_dirs if te_dirs is not None else LOCAL_TEXT_ENCODER_DIRS
    resolved_vae_dirs = vae_dirs if vae_dirs is not None else LOCAL_VAE_DIRS
    name_l = path.name.lower()
    stem = path.stem.strip()
    try:
        st = path.stat()
        size_gb = round(st.st_size / (1024**3), 2) if stat.S_ISREG(st.st_mode) else 0.0
    except OSError:
        size_gb = 0.0
    native_arch = _detect_native_arch(str(path), _defer_save=_defer_cache_save, cache_path=cache_path)
    native_ok = native_arch is not None

    if native_arch == "wan22_video":
        from .umt5 import find_umt5_path
        from .wan22_vae import find_wan22_vae_path

        te_search = [*resolved_te_dirs, path.parent] if text_encoder_files is None else resolved_te_dirs
        vae_search = [*resolved_vae_dirs, path.parent] if vae_files is None else resolved_vae_dirs
        return _model_entry(
            path, size_gb, name=f"[Native Video] {stem}", family="wan22_video", native_supported=True,
            input_kind="video", modality="video", clip_type="WAN", spatial_stride=32,
            default_text_encoder=find_umt5_path(te_search, scanned_files=text_encoder_files),
            default_vae=find_wan22_vae_path(vae_search, scanned_files=vae_files),
            default_steps=24, default_cfg=5.0, default_size=832, default_width=832, default_height=480,
            default_frames=25, default_fps=24, default_negative_prompt=get_family_presets("wan")["default_negative"],
            notes=(
                f"Standalone PyTorch Wan 2.2 TI2V-5B ({size_gb:.1f} GB) + UMT5-XXL (CPU RAM) + 48-ch Wan 2.2 VAE. "
                "Supports both Image-to-Video and Text-to-Video comfortably on 16 GB VRAM."
            ),
        )

    if native_arch == "cosmos_video" or "cosmos" in name_l:
        from .t5_old import find_oldt5_path

        is_720p = "720p" in name_l
        def_w, def_h, def_fr = (832, 480, 17) if is_720p else (640, 384, 25)
        return _model_entry(
            path, size_gb, name=f"[Native Video] {stem}", family="cosmos_video",
            native_supported=native_arch == "cosmos_video", input_kind="video", modality="video", clip_type="COSMOS",
            default_text_encoder=find_oldt5_path(resolved_te_dirs, scanned_files=text_encoder_files),
            default_vae=_find_matching_file(
                resolved_vae_dirs, ["wan_2.1_vae", "wan2.1_vae", "wan", "qwen_image_vae", "qwen_image_hdr_vae"],
                scanned_files=vae_files,
            ),
            default_steps=24, default_cfg=6.5, default_size=def_w, default_width=def_w, default_height=def_h,
            default_frames=def_fr, default_fps=16, default_scheduler="res_multistep",
            default_negative_prompt=get_family_presets("cosmos_video")["default_negative"],
            notes=(
                f"Standalone PyTorch Cosmos-Predict2 Video2World ({size_gb:.1f} GB) + OldT5-XXL + WanVAE/TAEW2.1."
                + (" Best at >=832×480 (13–17f) or 1024×576 (9f) on 16 GB." if is_720p else "")
            ),
        )

    if native_arch == "cosmos_image":
        return _model_entry(
            path, size_gb, name=f"[Native Cosmos] {stem}", family="cosmos_image", native_supported=native_ok,
            clip_type="COSMOS",
            default_text_encoder=_find_matching_file(
                resolved_te_dirs, ["qwen_3_06b", "qwen3_06b", "qwen3.5_0.8b", "qwen"], scanned_files=text_encoder_files
            ),
            default_vae=_find_matching_file(
                resolved_vae_dirs, ["qwen_image_vae", "qwen_image_hdr_vae", "wan"], scanned_files=vae_files
            ),
            default_steps=24, default_cfg=4.5, default_size=768,
            default_negative_prompt=get_family_presets("cosmos_image")["default_negative"],
            notes=f"Standalone PyTorch Cosmos Image DiT ({size_gb:.1f} GB) + Qwen3-0.6B + WanVAE.",
        )

    if "krea" in name_l:
        return _model_entry(
            path, size_gb, name=f"[Local Krea2] {stem}", family="krea2", native_supported=False,
            clip_type="QWEN_IMAGE",
            default_text_encoder=_find_matching_file(
                resolved_te_dirs, ["qwen3vl_4b", "qwen3.5-4b", "qwen3_4b", "qwen"], scanned_files=text_encoder_files
            ),
            default_vae=_find_matching_file(
                resolved_vae_dirs, ["qwen_image_vae", "qwen_image_hdr_vae", "flux2-vae"], scanned_files=vae_files
            ),
            default_steps=20, default_cfg=1.0, default_size=768,
            default_negative_prompt=get_family_presets("krea2")["default_negative"],
            notes=f"Local Krea 2 int4/convrot ({size_gb:.1f} GB).",
        )

    if "wan" in name_l:
        return _model_entry(
            path, size_gb, name=f"[Local Wan] {stem}", family="wan", native_supported=False,
            modality="video", clip_type="WAN",
            default_text_encoder=_find_matching_file(
                resolved_te_dirs, ["umt5", "t5", "qwen"], scanned_files=text_encoder_files
            ),
            default_vae=_find_matching_file(resolved_vae_dirs, ["wan", "qwen_image_vae"], scanned_files=vae_files),
            default_steps=24, default_cfg=5.5, default_size=640, default_width=640, default_height=384,
            default_frames=25, default_fps=16, default_negative_prompt=get_family_presets("wan")["default_negative"],
            notes=f"Local Wan video diffusion model ({size_gb:.1f} GB).",
        )

    if path.parent.name == "checkpoints" or any(
        tok in name_l for tok in ("pony", "illustrious", "nova", "sdxl", "catalyst")
    ):
        return _model_entry(
            path, size_gb, name=f"[Local SDXL] {stem}", family="sdxl", native_supported=False,
            local_kind="checkpoint", clip_type="STABLE_DIFFUSION", default_text_encoder=None, default_vae=None,
            default_steps=24, default_cfg=5.5, default_size=1024,
            default_negative_prompt=get_family_presets("sdxl")["default_negative"],
            notes=f"Local SDXL checkpoint ({size_gb:.1f} GB).",
        )

    return _model_entry(
        path, size_gb, name=f"[Local] {stem}", family="custom", native_supported=native_ok,
        clip_type="STABLE_DIFFUSION",
        default_text_encoder=_find_matching_file(
            resolved_te_dirs, ["qwen", "t5", "clip"], scanned_files=text_encoder_files
        ),
        default_vae=_find_matching_file(resolved_vae_dirs, ["qwen_image_vae", "flux2-vae"], scanned_files=vae_files),
        default_steps=20, default_cfg=4.5, default_size=768, default_cfg_cutoff=1.0,
        default_negative_prompt=get_family_presets("custom")["default_negative"],
        notes=f"Local diffusion model ({size_gb:.1f} GB).",
    )


def _is_flat_text_encoder(name_l: str) -> bool:
    return any(
        tok in name_l
        for tok in ("umt5", "oldt5", "t5_xxl", "t5xxl", "qwen_3_", "qwen3_", "qwen3.", "qwen3vl", "clip_l", "clip_g")
    )


def _is_flat_vae(name_l: str) -> bool:
    return ("vae" in name_l) or ("taew2" in name_l) or ("lighttae" in name_l)


def _is_flat_aux_asset(name_l: str) -> bool:
    return ("wav2vec" in name_l) or ("whisper" in name_l)


def discover_local_models(
    *,
    model_dirs: list[Path] | None = None,
    te_dirs: list[Path] | None = None,
    vae_dirs: list[Path] | None = None,
    cache_path: Path | None = None,
    user_models_root: Path | None = None,
) -> dict[str, Any]:
    resolved_model_dirs = model_dirs if model_dirs is not None else LOCAL_MODEL_DIRS
    resolved_te_dirs = te_dirs if te_dirs is not None else LOCAL_TEXT_ENCODER_DIRS
    resolved_vae_dirs = vae_dirs if vae_dirs is not None else LOCAL_VAE_DIRS
    resolved_user_root = user_models_root if user_models_root is not None else _USER_MODELS_ROOT

    te_files = _scan_asset_files(resolved_te_dirs, _ASSET_FILE_EXTS)
    vae_files = _scan_asset_files(resolved_vae_dirs, _ASSET_FILE_EXTS)
    flat_roots = {resolved_user_root, _APP_DIR / "models"}
    seen_names: set[str] = set()
    candidate_models: list[Path] = []
    for d in resolved_model_dirs:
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
            f, text_encoder_files=te_files, vae_files=vae_files, _defer_cache_save=True,
            te_dirs=resolved_te_dirs, vae_dirs=resolved_vae_dirs, cache_path=cache_path,
        )
        for f in candidate_models
    ]
    flush_arch_cache(cache_path=cache_path)
    models.sort(key=lambda m: (0 if m.get("native_supported") else 1, m["name"].lower()))
    return {
        "models": models,
        "text_encoders": list_local_text_encoders(scanned_files=te_files, te_dirs=resolved_te_dirs),
        "vaes": list_local_vaes(scanned_files=vae_files, vae_dirs=resolved_vae_dirs),
    }


__all__ = [
    "LOCAL_MODEL_DIRS", "LOCAL_TEXT_ENCODER_DIRS", "LOCAL_VAE_DIRS", "_APP_DIR", "_ARCH_CACHE_PATH",
    "_ARCH_CACHE_VERSION", "_ASSET_FILE_EXTS", "_BASE_ROOTS", "_TEXT_ENCODER_EXTS", "_USER_MODELS_ROOT",
    "_VAE_EXTS", "_detect_native_arch", "_extra_model_roots", "_find_matching_file",
    "_inspect_safetensors_arch", "_is_flat_aux_asset", "_is_flat_text_encoder", "_is_flat_vae",
    "_load_arch_cache_locked", "_read_safetensors_keys", "_reset_arch_cache_memory",
    "_save_arch_cache_locked", "_scan_asset_files", "classify_local_model", "discover_local_models",
    "flush_arch_cache", "is_native_supported", "list_local_text_encoders", "list_local_vaes",
]
