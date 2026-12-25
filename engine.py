"""Thin DiffusionEngine facade re-exporting presets, preview decoders, and streaming orchestration."""
from __future__ import annotations

import os

from gpu_accel import configure_gpu_env, configure_torch_backends

configure_gpu_env()

from logging_utils import configure_logging, configure_logging_env, log_warning

configure_logging_env()
configure_logging()

import copy
import gc
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

configure_torch_backends(torch)
from PIL import Image

_DIFFUSERS_IMPORT_ERROR: Exception | None = None
try:
    from diffusers import (
        AutoPipelineForImage2Image,
        AutoPipelineForInpainting,
        AutoPipelineForText2Image,
        AutoencoderTiny,
        DDIMScheduler,
        DPMSolverMultistepScheduler,
        DiffusionPipeline,
        EulerAncestralDiscreteScheduler,
        EulerDiscreteScheduler,
    )
except Exception as _exc:
    _DIFFUSERS_IMPORT_ERROR = _exc
    AutoPipelineForImage2Image = AutoPipelineForInpainting = AutoPipelineForText2Image = None  # type: ignore[assignment,misc]
    AutoencoderTiny = DDIMScheduler = DPMSolverMultistepScheduler = None  # type: ignore[assignment,misc]
    DiffusionPipeline = EulerAncestralDiscreteScheduler = EulerDiscreteScheduler = None  # type: ignore[assignment,misc]

try:
    from diffusers import WanImageToVideoPipeline
except Exception:
    WanImageToVideoPipeline = None  # type: ignore[assignment,misc]

from engine_presets import (
    GenerateRequest,
    LATENT_RGB_FLUX,
    LATENT_RGB_SD15,
    LATENT_RGB_SD3,
    LATENT_RGB_SDXL,
    MODEL_PRESETS,
    STYLE_LENSES,
    _get_call_params,
    infer_family as _infer_family_impl,
    inspect_capabilities as _inspect_capabilities_impl,
)
from engine_preview import (
    _decode_preview as _decode_preview_impl,
    _decode_video_preview as _decode_video_preview_impl,
    _frame_to_pil,
    _get_latent_rgb_matrix as _get_latent_rgb_matrix_impl,
    _normalize_video_frames,
    _resolve_class_labels as _resolve_class_labels_impl,
    _tensor_to_pils,
    _unpack_latents_if_needed as _unpack_latents_if_needed_impl,
    export_video_frames as _export_video_frames,
    search_class_labels as _search_class_labels_impl,
)
from engine_stream import _GenerationCancelled, run_diffusers_stream, run_native_or_external_stream
from native_runtime import (
    NativeLocalPipelineFacade,
    discover_local_models,
    is_native_supported,
    load_native_local_model,
    run_native_stream,
)
from xray import NegativeLoRASculptor, SpatialAttentionCapture

# Re-apply quiet logging after importing diffusers/transformers so their loggers & progress bars stay silent
configure_logging()


def _detect_device() -> tuple[str, torch.dtype, bool, str]:
    if torch.cuda.is_available():
        return "cuda", torch.float16, bool(torch.cuda.is_bf16_supported()), torch.cuda.get_device_name(0)
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps", torch.float16, False, "Apple Silicon MPS"
    return "cpu", torch.float32, False, "CPU"


def _estimate_pipe_vram_gb(pipe: Any) -> float:
    total_bytes = 0
    seen: set[int] = set()
    components = getattr(pipe, "components", None)
    modules = list(components.values()) if isinstance(components, dict) else []
    for comp in modules:
        if isinstance(comp, torch.nn.Module):
            for p in comp.parameters():
                pid = id(p)
                if pid not in seen:
                    seen.add(pid)
                    total_bytes += p.numel() * p.element_size()
    return total_bytes / (1024**3)


def _should_enable_attention_slicing(device: str, is_rocm: bool) -> bool:
    """Return True only when Diffusers attention slicing should replace fused SDPA (AttnProcessor2_0)."""
    override = os.environ.get("MAGIC_MIRROR_ATTENTION_SLICING", "").strip().lower()
    if override in ("1", "true", "yes", "on"):
        return True
    if override in ("0", "false", "no", "off"):
        return False
    if device == "cuda" and is_rocm:
        return os.environ.get("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "").strip() == "0"
    return False


class DiffusionEngine:
    def __init__(self) -> None:
        self.device, self.default_fp16, self.bf16_ok, self.device_name = _detect_device()
        self.dtype: torch.dtype = self.default_fp16
        self.pipe: Any = None
        self._img2img_pipe: Any = None
        self._inpaint_pipe: Any = None
        self._i2v_pipe: Any = None
        self.taesd: AutoencoderTiny | None = None
        self.taesd_id: str | None = None
        self.model_id: str | None = None
        self.family: str = "sd15"
        self.offload_mode: str = "auto"
        self.active_offload: str = "gpu"
        self.text_encoder_path: str | None = None
        self.vae_path: str | None = None
        self.capabilities: dict[str, Any] = {}
        self.default_scheduler_config: dict[str, Any] | None = None
        self.default_scheduler_cls: type | None = None
        self.loading: bool = False
        self.generating: bool = False
        self.status_message: str = "Idle — select a model and enter a prompt"

        self.sculptor = NegativeLoRASculptor()
        self._lock = threading.Lock()
        self._cancel_event = threading.Event()
        self._last_run_videos: dict[str, list[list[Image.Image]]] = {}
        self._fallback_rgb_cache: dict[int, torch.Tensor] = {}

    def get_status(self) -> dict[str, Any]:
        vram_used_gb = vram_total_gb = None
        if self.device == "cuda":
            try:
                free_b, total_b = torch.cuda.mem_get_info(0)
                vram_total_gb = round(total_b / (1024**3), 2)
                vram_used_gb = round((total_b - free_b) / (1024**3), 2)
            except Exception:
                pass
        return {
            "device": self.device,
            "device_name": self.device_name,
            "rocm": bool(getattr(torch.version, "hip", None)),
            "bf16_supported": self.bf16_ok,
            "torch_version": torch.__version__,
            "model_id": self.model_id,
            "family": self.family,
            "active_offload": self.active_offload,
            "taesd_loaded": self.taesd is not None,
            "loading": self.loading,
            "generating": self.generating,
            "status_message": self.status_message,
            "vram_used_gb": vram_used_gb,
            "vram_total_gb": vram_total_gb,
            "capabilities": self.capabilities,
        }

    def list_local_assets(self) -> dict[str, Any]:
        assets = discover_local_models()
        assets["native_runtime"] = True
        return assets

    def get_saved_video(self, run_id: str, tile_index: int) -> list[Image.Image] | None:
        videos = self._last_run_videos.get(run_id)
        if not videos or tile_index < 0 or tile_index >= len(videos):
            return None
        return videos[tile_index]

    def export_video(self, run_id: str, tile_index: int, out_path: str, fps: int = 16) -> str:
        frames = self.get_saved_video(run_id, tile_index)
        if not frames:
            raise ValueError(f"Video not found in cache for run '{run_id}', tile {tile_index}")
        return _export_video_frames(frames, out_path, fps=fps)

    def search_class_labels(self, query: str, limit: int = 24) -> list[dict[str, Any]]:
        return _search_class_labels_impl(self.pipe, query, limit=limit)

    def cancel(self) -> None:
        self._cancel_event.set()
        pipe = self.pipe
        if pipe is not None:
            try:
                pipe._interrupt = True
            except Exception:
                pass

    def _infer_family(self, pipe: Any, model_id: str) -> tuple[str, str | None, bool]:
        return _infer_family_impl(pipe, model_id)

    def _inspect_capabilities(self, pipe: Any, family: str, is_dit: bool) -> dict[str, Any]:
        return _inspect_capabilities_impl(
            pipe,
            family,
            is_dit,
            wan_i2v_cls=WanImageToVideoPipeline,
            auto_img2img_cls=AutoPipelineForImage2Image,
            auto_inpaint_cls=AutoPipelineForInpainting,
        )

    def _choose_dtype(self, model_id: str) -> torch.dtype:
        if self.device != "cuda":
            return self.default_fp16
        mid = model_id.lower()
        dit_hints = ("wan", "flux", "sd3", "stable-diffusion-3", "pixart", "sana", "auraflow", "lumina", "cogview", "qwen", "dit")
        return torch.bfloat16 if (self.bf16_ok and any(h in mid for h in dit_hints)) else torch.float16

    def _is_loaded(self, model_id: str, offload_mode: str, text_encoder_path: str | None, vae_path: str | None) -> bool:
        return (
            self.model_id == model_id
            and self.pipe is not None
            and self.offload_mode == offload_mode
            and self.text_encoder_path == text_encoder_path
            and self.vae_path == vae_path
        )

    def load_model(
        self,
        model_id: str,
        emit: Callable[[dict[str, Any]], None] | None = None,
        offload_mode: str = "auto",
        text_encoder_path: str | None = None,
        vae_path: str | None = None,
        allow_online: bool = False,
    ) -> dict[str, Any]:
        model_id = model_id.strip()
        if not model_id:
            raise ValueError("Model ID cannot be empty")
        if self._is_loaded(model_id, offload_mode, text_encoder_path, vae_path):
            return self.get_status()

        self.cancel()
        with self._lock:
            if self._is_loaded(model_id, offload_mode, text_encoder_path, vae_path):
                return self.get_status()

            self.loading = True
            self.status_message = f"Loading {model_id}..."
            if emit:
                emit({"type": "status", "message": self.status_message, "status": self.get_status()})

            try:
                self.sculptor.clear_hooks()
                if self.pipe is not None and hasattr(self.pipe, "unload"):
                    self.pipe.unload()
                for attr in ("pipe", "_img2img_pipe", "_inpaint_pipe", "_i2v_pipe", "taesd"):
                    if getattr(self, attr, None) is not None:
                        setattr(self, attr, None)
                self.taesd_id = None
                gc.collect()
                if self.device == "cuda":
                    torch.cuda.empty_cache()

                model_path = Path(model_id)
                if model_path.is_file() and model_path.suffix.lower() in (".safetensors", ".ckpt"):
                    if is_native_supported(model_id):
                        facade, caps = load_native_local_model(
                            model_id, text_encoder_path=text_encoder_path, vae_path=vae_path, emit=emit
                        )
                        offload_tag = "native_auto"
                    else:
                        from ext_backend import load_external_local_model

                        facade, caps = load_external_local_model(
                            model_id, text_encoder_path=text_encoder_path, vae_path=vae_path, emit=emit
                        )
                        offload_tag = "ext_fallback"
                    self.pipe, self.model_id, self.family = facade, model_id, caps["family"]
                    self.offload_mode, self.active_offload = offload_mode, offload_tag
                    self.text_encoder_path, self.vae_path, self.capabilities = text_encoder_path, vae_path, caps
                    self.default_scheduler_cls = self.default_scheduler_config = None
                    self.sculptor.clear_hooks()
                    self.sculptor.lora_weights.clear()
                    self.sculptor.reset_head_scales()
                    self.sculptor.attach(facade)
                    self.loading = False
                    self.status_message = f"Ready — {model_path.name} ({caps['arch']})"
                    return self.get_status()

                if not allow_online and not model_path.exists():
                    raise ValueError(
                        f"External/remote model loading is disabled. Select a local .safetensors/.ckpt file "
                        f"or local directory on disk (got: {model_id})."
                    )
                if DiffusionPipeline is None:
                    raise RuntimeError(
                        f"diffusers is unavailable in this environment ({_DIFFUSERS_IMPORT_ERROR}); "
                        "select a local .safetensors/.ckpt model."
                    )

                target_dtype = self._choose_dtype(model_id)
                self.dtype = target_dtype
                local_only = not bool(allow_online)
                prev_env = {k: os.environ.get(k) for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")}
                try:
                    if allow_online:
                        os.environ["HF_HUB_OFFLINE"] = "0"
                        os.environ["TRANSFORMERS_OFFLINE"] = "0"
                    try:
                        pipe = DiffusionPipeline.from_pretrained(
                            model_id, dtype=target_dtype, use_safetensors=True, local_files_only=local_only
                        )
                    except Exception:
                        pipe = DiffusionPipeline.from_pretrained(
                            model_id, dtype=target_dtype, local_files_only=local_only
                        )
                finally:
                    if allow_online:
                        for k, v in prev_env.items():
                            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)

                if hasattr(pipe, "safety_checker"):
                    pipe.safety_checker = None
                if hasattr(pipe, "config") and "requires_safety_checker" in pipe.config:
                    pipe.register_to_config(requires_safety_checker=False)

                family, taesd_id, is_dit = self._infer_family(pipe, model_id)
                if is_dit and self.device == "cuda" and self.bf16_ok and target_dtype != torch.bfloat16:
                    target_dtype = torch.bfloat16
                    self.dtype = target_dtype
                    pipe.to(dtype=target_dtype)

                chosen_offload = offload_mode
                if self.device == "cuda":
                    est_gb = _estimate_pipe_vram_gb(pipe)
                    free_gb = 12.0
                    try:
                        free_b, _ = torch.cuda.mem_get_info(0)
                        free_gb = free_b / (1024**3)
                    except Exception:
                        pass
                    if chosen_offload == "auto":
                        if est_gb > free_gb * 0.75:
                            chosen_offload = "sequential_cpu" if est_gb > free_gb * 1.35 else "model_cpu"
                        else:
                            chosen_offload = "gpu"
                    if chosen_offload == "sequential_cpu" and hasattr(pipe, "enable_sequential_cpu_offload"):
                        pipe.enable_sequential_cpu_offload()
                    elif chosen_offload == "model_cpu" and hasattr(pipe, "enable_model_cpu_offload"):
                        pipe.enable_model_cpu_offload()
                    else:
                        chosen_offload = "gpu"
                        pipe = pipe.to(self.device)
                else:
                    chosen_offload = self.device
                    pipe = pipe.to(self.device)

                if family == "sdxl" and hasattr(pipe, "vae") and pipe.vae is not None and target_dtype == torch.float16:
                    pipe.vae.to(dtype=torch.float32)

                is_rocm = bool(getattr(torch.version, "hip", None))
                if hasattr(pipe, "enable_attention_slicing") and _should_enable_attention_slicing(self.device, is_rocm):
                    try:
                        pipe.enable_attention_slicing("auto")
                    except Exception:
                        pass
                if hasattr(pipe, "enable_vae_slicing"):
                    try:
                        pipe.enable_vae_slicing()
                    except Exception:
                        pass
                if is_dit and hasattr(pipe, "enable_vae_tiling"):
                    try:
                        pipe.enable_vae_tiling()
                    except Exception:
                        pass
                if hasattr(pipe, "set_progress_bar_config"):
                    pipe.set_progress_bar_config(disable=True)

                self.pipe, self.model_id, self.family = pipe, model_id, family
                self.offload_mode, self.active_offload = offload_mode, chosen_offload
                self.text_encoder_path, self.vae_path = text_encoder_path, vae_path
                self.capabilities = self._inspect_capabilities(pipe, family, is_dit)

                self.sculptor.clear_hooks()
                self.sculptor.lora_weights.clear()
                self.sculptor.reset_head_scales()
                self.sculptor.attach(self.pipe)
                if getattr(pipe, "scheduler", None) is not None:
                    self.default_scheduler_cls = pipe.scheduler.__class__
                    self.default_scheduler_config = copy.deepcopy(dict(pipe.scheduler.config))
                else:
                    self.default_scheduler_cls = self.default_scheduler_config = None

                if taesd_id:
                    self.status_message = f"Loading live preview decoder ({taesd_id})..."
                    if emit:
                        emit({"type": "status", "message": self.status_message, "status": self.get_status()})
                    try:
                        taesd = AutoencoderTiny.from_pretrained(taesd_id, dtype=target_dtype, local_files_only=True)
                        self.taesd = taesd.to(self.device)
                        self.taesd.eval()
                        self.taesd_id = taesd_id
                    except Exception:
                        log_warning("preview decoder load failed")
                        self.taesd = self.taesd_id = None

                self.loading = False
                offload_note = f" [{chosen_offload}]" if chosen_offload != "gpu" else ""
                self.status_message = f"Ready — {model_id} ({self.capabilities['arch']}{offload_note})"
                return self.get_status()
            except Exception as exc:
                self.status_message = f"Failed to load {model_id}: {exc}"
                raise
            finally:
                self.loading = False
                if emit:
                    emit({"type": "status", "message": self.status_message, "status": self.get_status()})

    def _get_active_pipeline(self, has_image: bool, has_mask: bool) -> Any:
        """Select native pipeline or zero-copy Img2Img / Inpainting view sharing weights."""
        pipe = self.pipe
        assert pipe is not None
        params = _get_call_params(pipe)

        if has_image and has_mask:
            if "mask_image" in params:
                return pipe
            if self._inpaint_pipe is None:
                try:
                    self._inpaint_pipe = AutoPipelineForInpainting.from_pipe(pipe)
                    if hasattr(self._inpaint_pipe, "set_progress_bar_config"):
                        self._inpaint_pipe.set_progress_bar_config(disable=True)
                except Exception as exc:
                    raise ValueError(f"{pipe.__class__.__name__} does not support inpainting: {exc}") from exc
            return self._inpaint_pipe

        if has_image:
            if "image" in params or "input_images" in params:
                return pipe
            if self.family == "wan" and WanImageToVideoPipeline is not None:
                if self._i2v_pipe is None:
                    try:
                        self._i2v_pipe = WanImageToVideoPipeline.from_pipe(pipe)
                        if hasattr(self._i2v_pipe, "set_progress_bar_config"):
                            self._i2v_pipe.set_progress_bar_config(disable=True)
                    except Exception as exc:
                        raise ValueError(f"{pipe.__class__.__name__} does not support image-to-video: {exc}") from exc
                return self._i2v_pipe
            if self._img2img_pipe is None:
                try:
                    self._img2img_pipe = AutoPipelineForImage2Image.from_pipe(pipe)
                    if hasattr(self._img2img_pipe, "set_progress_bar_config"):
                        self._img2img_pipe.set_progress_bar_config(disable=True)
                except Exception as exc:
                    raise ValueError(f"{pipe.__class__.__name__} does not support image input: {exc}") from exc
            return self._img2img_pipe

        return pipe

    def _apply_scheduler(self, active_pipe: Any, scheduler_name: str) -> None:
        if self.default_scheduler_config is None or self.default_scheduler_cls is None:
            return
        is_flow = self.capabilities.get("is_flow_match", False)
        if is_flow or self.family in ("wan", "sd3", "flux", "sana", "auraflow", "lumina") or scheduler_name == "default":
            active_pipe.scheduler = self.default_scheduler_cls.from_config(self.default_scheduler_config)
            return

        cfg = copy.deepcopy(self.default_scheduler_config)
        if scheduler_name == "euler_a":
            active_pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(cfg)
        elif scheduler_name == "euler":
            active_pipe.scheduler = EulerDiscreteScheduler.from_config(cfg)
        elif scheduler_name == "dpmpp_2m":
            active_pipe.scheduler = DPMSolverMultistepScheduler.from_config(cfg, use_karras_sigmas=True)
        elif scheduler_name == "ddim":
            active_pipe.scheduler = DDIMScheduler.from_config(cfg)
        else:
            active_pipe.scheduler = self.default_scheduler_cls.from_config(cfg)

    def _resolve_class_labels(self, pipe: Any, raw_text: str, batch_size: int, variation_mode: str) -> tuple[list[int], list[str]]:
        return _resolve_class_labels_impl(pipe, raw_text, batch_size, variation_mode)

    def _unpack_latents_if_needed(self, pipe: Any, latents: torch.Tensor, width: int, height: int) -> torch.Tensor:
        return _unpack_latents_if_needed_impl(
            pipe, latents, width, height, latent_channels=self.capabilities.get("latent_channels", 16)
        )

    def _get_latent_rgb_matrix(self, channels: int, device: torch.device) -> torch.Tensor:
        return _get_latent_rgb_matrix_impl(channels, device, family=self.family, fallback_rgb_cache=self._fallback_rgb_cache)

    def _decode_video_preview(
        self, active_pipe: Any, latents: torch.Tensor, decoder_mode: str, width: int, height: int
    ) -> list[list[Image.Image]]:
        return _decode_video_preview_impl(
            active_pipe, latents, decoder_mode, width, height,
            device=self.device, dtype=self.dtype, family=self.family, fallback_rgb_cache=self._fallback_rgb_cache,
        )

    def _decode_preview(
        self, active_pipe: Any, latents: torch.Tensor, decoder_mode: str, width: int, height: int
    ) -> list[Image.Image]:
        return _decode_preview_impl(
            active_pipe, latents, decoder_mode, width, height,
            taesd=self.taesd, device=self.device, dtype=self.dtype, family=self.family,
            capabilities=self.capabilities, fallback_rgb_cache=self._fallback_rgb_cache,
        )

    def generate_stream(self, req: GenerateRequest, emit: Callable[[dict[str, Any]], None]) -> None:
        if req.model_id and (
            req.model_id != self.model_id
            or (
                Path(req.model_id).is_file()
                and (req.text_encoder_path != self.text_encoder_path or req.vae_path != self.vae_path)
            )
            or req.offload_mode != self.offload_mode
        ):
            self.load_model(
                req.model_id,
                emit=emit,
                offload_mode=req.offload_mode,
                text_encoder_path=req.text_encoder_path,
                vae_path=req.vae_path,
            )
        elif self.pipe is None:
            raise ValueError("No model loaded yet. Select a local .safetensors/.ckpt model and click Load Model.")

        with self._lock:
            self._cancel_event.clear()
            self.generating = True
            is_native = isinstance(self.pipe, NativeLocalPipelineFacade)
            if is_native or type(self.pipe).__name__ == "ExternalPipelineFacade":
                run_native_or_external_stream(self, req, emit, is_native=is_native, run_native_stream_fn=run_native_stream)
                return
            run_diffusers_stream(self, req, emit)


__all__ = [
    "DiffusionEngine", "GenerateRequest", "LATENT_RGB_FLUX", "LATENT_RGB_SD15", "LATENT_RGB_SD3",
    "LATENT_RGB_SDXL", "MODEL_PRESETS", "STYLE_LENSES", "_GenerationCancelled", "_detect_device",
    "_estimate_pipe_vram_gb", "_frame_to_pil", "_get_call_params", "_normalize_video_frames",
    "_should_enable_attention_slicing", "_tensor_to_pils",
]
