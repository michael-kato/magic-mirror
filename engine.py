"""Core diffusion orchestration engine (`DiffusionEngine`, `GenerateRequest`, and `CATALOG_MODEL_PRESETS`) supporting universal live step streaming across Hugging Face `diffusers` pipelines and the offline pure-PyTorch `native_runtime` backend."""

from __future__ import annotations

from gpu_accel import configure_gpu_env, configure_torch_backends

configure_gpu_env()

from logging_utils import configure_logging_env

configure_logging_env()

import threading
from collections.abc import Callable
from typing import Any

import torch

configure_torch_backends(torch)
from PIL import Image

_DIFFUSERS_IMPORT_ERROR: Exception | None = None
try:
    from diffusers import (
        AutoencoderTiny,
        AutoPipelineForImage2Image,
        AutoPipelineForInpainting,
        AutoPipelineForText2Image,
        DDIMScheduler,
        DiffusionPipeline,
        DPMSolverMultistepScheduler,
        EulerAncestralDiscreteScheduler,
        EulerDiscreteScheduler,
    )
except Exception as _exc:
    _DIFFUSERS_IMPORT_ERROR = _exc
    AutoPipelineForImage2Image = None  # type: ignore[assignment,misc]
    AutoPipelineForInpainting = None  # type: ignore[assignment,misc]
    AutoPipelineForText2Image = None  # type: ignore[assignment,misc]
    AutoencoderTiny = None  # type: ignore[assignment,misc]
    DDIMScheduler = None  # type: ignore[assignment,misc]
    DPMSolverMultistepScheduler = None  # type: ignore[assignment,misc]
    DiffusionPipeline = None  # type: ignore[assignment,misc]
    EulerAncestralDiscreteScheduler = None  # type: ignore[assignment,misc]
    EulerDiscreteScheduler = None  # type: ignore[assignment,misc]

try:
    from diffusers import WanImageToVideoPipeline
except Exception:
    WanImageToVideoPipeline = None  # type: ignore[assignment,misc]

from backend_contracts import BackendCapabilities, LocalPipelineFacade, build_backend_capabilities
from device_config import resolve_compute_device
from domain_types import ModelFamily, PreviewDecoder, StreamEventType
from engine_core.catalog import (
    CATALOG_MODEL_PRESETS, LATENT_RGB_FLUX, LATENT_RGB_SD3, LATENT_RGB_SD15,
    LATENT_RGB_SDXL, MODEL_PRESETS, STYLE_LENSES, GenerateRequest,
)
from engine_core.labels import resolve_class_labels as _resolve_class_labels_impl
from engine_core.labels import search_class_labels as _search_class_labels_impl
from engine_core.loader import (
    LoaderDeps, apply_scheduler as _apply_scheduler_impl, choose_dtype as _choose_dtype_impl,
    estimate_pipe_vram_gb as _estimate_pipe_vram_gb, get_active_pipeline as _get_active_pipeline_impl,
    get_call_params as _get_call_params, infer_family as _infer_family_impl,
    inspect_capabilities as _inspect_capabilities_impl, load_model_into_engine as _load_model_into_engine,
    set_engine_device as _set_engine_device, should_enable_attention_slicing as _should_enable_attention_slicing,
    unload_model_from_engine as _unload_model_from_engine,
)
from engine_core.preview import (
    _frame_to_pil, _normalize_video_frames, _tensor_to_pils,
    decode_preview as _decode_preview_impl, decode_video_preview as _decode_video_preview_impl,
    export_video_frames as _export_video_frames, get_latent_rgb_matrix as _get_latent_rgb_matrix_impl,
    unpack_latents_if_needed as _unpack_latents_if_needed_impl,
)
from engine_core.streaming import (
    StreamDeps, StreamRunMetadata, StreamRunResult, StreamStepEvent, _GenerationCancelled,
    build_step_payload as _build_step_payload_impl, emit_run_start as _emit_run_start_impl,
    finalize_stream_run as _finalize_stream_run_impl, generate_comic_for_engine as _generate_comic_for_engine,
    generate_stream_for_engine as _generate_stream_for_engine,
)
from hosted_backend import (
    HOSTED_MODEL_PRESETS, HostedPipelineFacade, is_hosted_model_id, load_hosted_model, run_hosted_stream,
)
from model_schema import ModelSpec
from native_runtime import (
    NanoFlowPipelineFacade, NativeLocalPipelineFacade, StreamDispatchRequest, discover_local_models,
    is_builtin_model_id, is_native_supported, load_builtin_model, load_native_local_model,
    run_builtin_stream, run_native_stream,
)
from xray import NegativeLoRASculptor, SpatialAttentionCapture


def _detect_device(requested_device: str | None = None) -> tuple[str, torch.dtype, bool, str]:
    return resolve_compute_device(requested_device)


def _build_loader_deps() -> LoaderDeps:
    return LoaderDeps(
        diffusion_pipeline_cls=DiffusionPipeline,
        diffusers_import_error=_DIFFUSERS_IMPORT_ERROR,
        auto_img2img_cls=AutoPipelineForImage2Image,
        auto_inpaint_cls=AutoPipelineForInpainting,
        autoencoder_tiny_cls=AutoencoderTiny,
        wan_i2v_cls=WanImageToVideoPipeline,
        ddim_scheduler_cls=DDIMScheduler,
        dpmpp_scheduler_cls=DPMSolverMultistepScheduler,
        euler_a_scheduler_cls=EulerAncestralDiscreteScheduler,
        euler_scheduler_cls=EulerDiscreteScheduler,
        is_builtin_model_id=is_builtin_model_id,
        load_builtin_model=load_builtin_model,
        is_hosted_model_id=is_hosted_model_id,
        load_hosted_model=load_hosted_model,
        is_native_supported=is_native_supported,
        load_native_local_model=load_native_local_model,
        should_enable_attention_slicing=_should_enable_attention_slicing,
    )


def _build_stream_deps() -> StreamDeps:
    return StreamDeps(
        is_hosted_model_id=is_hosted_model_id,
        builtin_facade_cls=NanoFlowPipelineFacade,
        run_builtin_stream=run_builtin_stream,
        hosted_facade_cls=HostedPipelineFacade,
        run_hosted_stream=run_hosted_stream,
        native_facade_cls=NativeLocalPipelineFacade,
        local_facade_cls=LocalPipelineFacade,
        run_native_stream=run_native_stream,
        stream_dispatch_request_cls=StreamDispatchRequest,
        spatial_attention_capture_cls=SpatialAttentionCapture,
    )


class DiffusionEngine:
    _MAX_CACHED_RUN_VIDEOS: int = 4

    def __init__(self, device: str | None = None) -> None:
        self.device, self.default_fp16, self.bf16_ok, self.device_name = (
            _detect_device() if device is None else _detect_device(device)
        )
        self.dtype: torch.dtype = self.default_fp16
        self.pipe: Any = None
        self._img2img_pipe: Any = None
        self._inpaint_pipe: Any = None
        self._i2v_pipe: Any = None
        self.taesd: AutoencoderTiny | None = None
        self.taesd_id: str | None = None
        self.model_id: str | None = None
        self.family: str | None = ModelFamily.SD15
        self.offload_mode: str = "auto"
        self.active_offload: str = "cpu" if self.device == "cpu" else "gpu"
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
        self._cached_vram_gb: tuple[float | None, float | None] = (None, None)

    def get_status(self, query_cuda: bool = False) -> dict[str, Any]:
        vram_used_gb, vram_total_gb = self._cached_vram_gb
        if query_cuda and self.device == "cuda":
            try:
                free_b, total_b = torch.cuda.mem_get_info(0)
                vram_total_gb = round(total_b / (1024**3), 2)
                vram_used_gb = round((total_b - free_b) / (1024**3), 2)
                self._cached_vram_gb = (vram_used_gb, vram_total_gb)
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
            "cpu_decode_default": bool(self.capabilities.get("cpu_decode_default", self.device != "cuda")),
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
        return _export_video_frames(self.get_saved_video(run_id, tile_index), run_id, tile_index, out_path, fps=fps)

    def search_class_labels(self, query: str, limit: int = 24) -> list[dict[str, Any]]:
        return _search_class_labels_impl(self.pipe, query, limit=limit)

    def cancel(self) -> None:
        self._cancel_event.set()
        if self.pipe is not None:
            try:
                self.pipe._interrupt = True
            except Exception:
                pass

    def resolve_spatial_stride(self, model_id: str | None = None, *, is_video: bool = False) -> int:
        """Return the latent spatial stride (16 or 32) for preflight token/memory checks."""
        caps = getattr(self, "capabilities", None) or {}
        stride = int(caps.get("spatial_stride", 16))
        if is_video and stride == 16:
            mid = str(model_id or self.model_id or "").lower()
            if "wan2.2" in mid or "ti2v" in mid:
                return 32
        return stride

    def generate_comic(
        self, kw: dict[str, Any], *, emit: Callable[[dict[str, Any]], None] | None = None
    ) -> list[Image.Image]:
        return _generate_comic_for_engine(self, kw, emit=emit)

    def _infer_family(self, pipe: Any, model_id: str) -> tuple[str, str | None, bool]:
        return _infer_family_impl(pipe, model_id)

    def _inspect_capabilities(self, pipe: Any, family: str, is_dit: bool) -> BackendCapabilities:
        return _inspect_capabilities_impl(
            pipe,
            family,
            is_dit,
            wan_i2v_cls=WanImageToVideoPipeline,
            auto_img2img_cls=AutoPipelineForImage2Image,
            auto_inpaint_cls=AutoPipelineForInpainting,
        )

    def _choose_dtype(self, model_id: str) -> torch.dtype:
        return _choose_dtype_impl(self.device, self.default_fp16, self.bf16_ok, model_id)

    def unload_model(self, emit: Callable[[dict[str, Any]], None] | None = None) -> dict[str, Any]:
        return _unload_model_from_engine(self, emit=emit)

    def set_device(self, device: str | None) -> dict[str, Any]:
        return _set_engine_device(
            self, device, detect_device=_detect_device, hosted_facade_cls=HostedPipelineFacade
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
        return _load_model_into_engine(
            self,
            model_id,
            emit=emit,
            offload_mode=offload_mode,
            text_encoder_path=text_encoder_path,
            vae_path=vae_path,
            allow_online=allow_online,
            deps=_build_loader_deps(),
        )

    def _get_active_pipeline(self, has_image: bool, has_mask: bool) -> Any:
        return _get_active_pipeline_impl(self, has_image, has_mask, _build_loader_deps())

    def _apply_scheduler(self, active_pipe: Any, scheduler_name: str) -> None:
        _apply_scheduler_impl(self, active_pipe, scheduler_name, _build_loader_deps())

    def _resolve_class_labels(
        self, pipe: Any, raw_text: str, batch_size: int, variation_mode: str
    ) -> tuple[list[int], list[str]]:
        return _resolve_class_labels_impl(pipe, raw_text, batch_size, variation_mode)

    def _unpack_latents_if_needed(
        self, pipe: Any, latents: torch.Tensor, width: int, height: int
    ) -> torch.Tensor:
        return _unpack_latents_if_needed_impl(pipe, latents, width, height, capabilities=self.capabilities)

    def _get_latent_rgb_matrix(self, channels: int, device: torch.device) -> torch.Tensor:
        return _get_latent_rgb_matrix_impl(self.family, channels, device, self._fallback_rgb_cache)

    def _decode_video_preview(
        self, active_pipe: Any, latents: torch.Tensor, decoder_mode: str, width: int, height: int
    ) -> list[list[Image.Image]]:
        return _decode_video_preview_impl(
            active_pipe, latents, decoder_mode, width, height,
            device=self.device, dtype=self.dtype, family=self.family, fallback_cache=self._fallback_rgb_cache,
        )

    def _decode_preview(
        self, active_pipe: Any, latents: torch.Tensor, decoder_mode: str, width: int, height: int
    ) -> list[Image.Image]:
        return _decode_preview_impl(
            active_pipe, latents, decoder_mode, width, height,
            taesd=self.taesd, device=self.device, dtype=self.dtype, family=self.family,
            capabilities=self.capabilities, fallback_cache=self._fallback_rgb_cache,
        )

    def _emit_run_start(
        self, emit: Callable[[dict[str, Any]], None], req: GenerateRequest,
        metadata: StreamRunMetadata | None = None, **kwargs: Any,
    ) -> None:
        _emit_run_start_impl(self, emit, req, metadata, **kwargs)

    @staticmethod
    def _build_step_payload(event: StreamStepEvent | None = None, **kwargs: Any) -> dict[str, Any]:
        return _build_step_payload_impl(event, **kwargs)

    def _finalize_stream_run(
        self, emit: Callable[[dict[str, Any]], None], req: GenerateRequest,
        result: StreamRunResult | None = None, **kwargs: Any,
    ) -> None:
        _finalize_stream_run_impl(self, emit, req, result, **kwargs)

    def generate_stream(self, req: GenerateRequest, emit: Callable[[dict[str, Any]], None]) -> None:
        _generate_stream_for_engine(self, req, emit, _build_stream_deps())
