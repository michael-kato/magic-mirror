"""
Self-contained native local backend facade for Magic Mirror.
Standalone pure-PyTorch runtime — loads local Cosmos checkpoints, Qwen3-0.6B / OldT5-XXL / UMT5-XXL,
and WanVAE directly with PyTorch + safetensors, while delegating discovery, async presenters,
and streaming loops to focused submodules.
"""
from __future__ import annotations

import gc
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from PIL import Image

# Ensure AMD MIOpen never launches exhaustive 3D-conv autotuning that can wedge RDNA3 MES queues
os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")

from logging_utils import log_warning
from resource_guard import ResourceGuard, apply_safe_vram_ceiling, assert_memory_safe, protect_host_from_oom

from . import discovery as _discovery
from . import video_streams as _video_streams
from .cosmos_dit import CosmosImageDiT, load_cosmos_image_dit
from .cosmos_video import CosmosPredict2VideoDiT, load_cosmos_video_dit, sample_cosmos_video_streaming
from .discovery import (
    _APP_DIR,
    _ARCH_CACHE_VERSION,
    _ASSET_FILE_EXTS,
    _BASE_ROOTS,
    _TEXT_ENCODER_EXTS,
    _VAE_EXTS,
    _extra_model_roots,
    _find_matching_file,
    _inspect_safetensors_arch,
    _is_flat_aux_asset,
    _is_flat_text_encoder,
    _is_flat_vae,
    _read_safetensors_keys,
    _reset_arch_cache_memory,
    _scan_asset_files,
)
from .presenters import (
    _AsyncFramePresenter,
    _AsyncVideoFramePresenter,
    _vae_tensor_to_pils,
    _vae_tensor_to_uint8_gpu,
    _vae_video_to_pils,
)
from .qwen3 import Qwen3TextEncoder, load_qwen3_encoder
from .sampler import CancelledError, sample_flow_streaming
from .t5_old import OldT5XXLEncoder, find_oldt5_path, load_oldt5_xxl
from .taew21 import TAEW21Decoder, find_taew21_path, load_taew21
from .umt5 import UMT5XXLEncoder, find_umt5_path, load_umt5_xxl
from .wan22_dit import Wan22TI2VDiT, detect_wan22_ti2v_arch, load_wan22_ti2v_dit, sample_wan22_video_streaming
from .wan22_vae import Wan22LatentFormat, Wan22VAE, find_wan22_vae_path, latent_video_to_rgb_48ch_u8_gpu, load_wan22_vae
from .wan_vae import Wan21LatentFormat, WanVAE, latent_to_rgb_pils, load_wan_vae

# Mutable module globals mirrored from discovery so test/script monkeypatches on native_runtime.backend work seamlessly.
_USER_MODELS_ROOT: Path = _discovery._USER_MODELS_ROOT
LOCAL_MODEL_DIRS: list[Path] = _discovery.LOCAL_MODEL_DIRS
LOCAL_TEXT_ENCODER_DIRS: list[Path] = _discovery.LOCAL_TEXT_ENCODER_DIRS
LOCAL_VAE_DIRS: list[Path] = _discovery.LOCAL_VAE_DIRS
_ARCH_CACHE_PATH: Path = _discovery._ARCH_CACHE_PATH


def flush_arch_cache() -> None:
    """Persist any pending in-memory architecture cache updates to disk."""
    _discovery.flush_arch_cache(cache_path=_ARCH_CACHE_PATH)


def _detect_native_arch(model_path: str, *, _defer_save: bool = False) -> str | None:
    """Return 'cosmos_image', 'cosmos_video', 'wan22_video', or None if not natively supported."""
    return _discovery._detect_native_arch(model_path, _defer_save=_defer_save, cache_path=_ARCH_CACHE_PATH)


def is_native_supported(model_path: str) -> bool:
    """Return True if this local checkpoint is supported natively with pure PyTorch."""
    return _discovery.is_native_supported(model_path, cache_path=_ARCH_CACHE_PATH)


def list_local_text_encoders(scanned_files: list[Path] | None = None) -> list[dict[str, str]]:
    return _discovery.list_local_text_encoders(scanned_files=scanned_files, te_dirs=LOCAL_TEXT_ENCODER_DIRS)


def list_local_vaes(scanned_files: list[Path] | None = None) -> list[dict[str, str]]:
    return _discovery.list_local_vaes(scanned_files=scanned_files, vae_dirs=LOCAL_VAE_DIRS)


def classify_local_model(
    path: Path,
    text_encoder_files: list[Path] | None = None,
    vae_files: list[Path] | None = None,
    *,
    _defer_cache_save: bool = False,
) -> dict[str, Any]:
    return _discovery.classify_local_model(
        path,
        text_encoder_files=text_encoder_files,
        vae_files=vae_files,
        _defer_cache_save=_defer_cache_save,
        te_dirs=LOCAL_TEXT_ENCODER_DIRS,
        vae_dirs=LOCAL_VAE_DIRS,
        cache_path=_ARCH_CACHE_PATH,
    )


def discover_local_models() -> dict[str, Any]:
    return _discovery.discover_local_models(
        model_dirs=LOCAL_MODEL_DIRS,
        te_dirs=LOCAL_TEXT_ENCODER_DIRS,
        vae_dirs=LOCAL_VAE_DIRS,
        cache_path=_ARCH_CACHE_PATH,
        user_models_root=_USER_MODELS_ROOT,
    )


class NativeLocalPipelineFacade:
    """
    Standalone pure-PyTorch pipeline facade for Cosmos Image/Video DiTs.
    Exposes `.transformer = dit` so xray.py, reverse_lens.py, and NegativeLoRASculptor work natively!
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
            n_tok = ctx.shape[1]
            v = ctx[0, : max(1, n_tok - 1)].mean(dim=0) if n_tok > 1 else ctx[0, 0]
            vecs.append(v.detach().cpu())

        mat = torch.stack(vecs, dim=0)  # (N, 1024)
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


def run_native_stream(
    facade: NativeLocalPipelineFacade,
    caps: dict[str, Any],
    req: Any,
    prompts: list[str],
    labels: list[str],
    seeds: list[int],
    width: int,
    height: int,
    input_pil: Image.Image | None,
    mask_pil: Image.Image | None,
    cancel_event: Any,
    emit: Callable[[dict[str, Any]], None],
) -> tuple[list[Any], int]:
    """Run pure-PyTorch Cosmos Image, Cosmos-Predict2 Video2World, or Wan 2.2 TI2V-5B with live streaming."""
    return _video_streams.run_native_stream(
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
        protect_host_from_oom_fn=protect_host_from_oom,
        apply_safe_vram_ceiling_fn=apply_safe_vram_ceiling,
        resource_guard_cls=ResourceGuard,
        sample_flow_streaming_fn=sample_flow_streaming,
        sample_cosmos_video_streaming_fn=sample_cosmos_video_streaming,
        sample_wan22_video_streaming_fn=sample_wan22_video_streaming,
    )


def _run_cosmos_video_stream(
    facade: NativeLocalPipelineFacade,
    caps: dict[str, Any],
    req: Any,
    prompts: list[str],
    labels: list[str],
    seeds: list[int],
    width: int,
    height: int,
    input_pil: Image.Image | None,
    cancel_event: Any,
    emit: Callable[[dict[str, Any]], None],
) -> tuple[list[list[Image.Image]], int]:
    return _video_streams._run_cosmos_video_stream(
        facade,
        caps,
        req,
        prompts,
        labels,
        seeds,
        width,
        height,
        input_pil,
        cancel_event,
        emit,
        protect_host_from_oom_fn=protect_host_from_oom,
        apply_safe_vram_ceiling_fn=apply_safe_vram_ceiling,
        resource_guard_cls=ResourceGuard,
        sample_cosmos_video_streaming_fn=sample_cosmos_video_streaming,
    )


def _run_wan22_video_stream(
    facade: NativeLocalPipelineFacade,
    caps: dict[str, Any],
    req: Any,
    prompts: list[str],
    labels: list[str],
    seeds: list[int],
    width: int,
    height: int,
    input_pil: Image.Image | None,
    cancel_event: Any,
    emit: Callable[[dict[str, Any]], None],
) -> tuple[list[list[Image.Image]], int]:
    return _video_streams._run_wan22_video_stream(
        facade,
        caps,
        req,
        prompts,
        labels,
        seeds,
        width,
        height,
        input_pil,
        cancel_event,
        emit,
        protect_host_from_oom_fn=protect_host_from_oom,
        apply_safe_vram_ceiling_fn=apply_safe_vram_ceiling,
        resource_guard_cls=ResourceGuard,
        sample_wan22_video_streaming_fn=sample_wan22_video_streaming,
    )
