from __future__ import annotations

import os

from gpu_accel import configure_gpu_env, configure_torch_backends

configure_gpu_env()

from logging_utils import configure_logging, configure_logging_env, log_warning

configure_logging_env()
configure_logging()

import base64
import copy
import gc
import inspect
import io
import math
import random
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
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


class _GenerationCancelled(Exception):
    """Internal exception raised inside scheduler.step to stop any pipeline immediately."""


MODEL_PRESETS: list[dict[str, Any]] = [
    {
        "id": "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
        "name": "Wan 2.2 TI2V 5B (Video + I2V DiT)",
        "family": "wan",
        "arch": "Video DiT",
        "input_kind": "video",
        "default_steps": 24,
        "default_cfg": 5.0,
        "default_size": 512,
        "default_width": 704,
        "default_height": 480,
        "default_frames": 17,
        "default_fps": 16,
        "default_scheduler": "default",
        "taesd_id": None,
        "description": "Wan 2.2 5B Text/Image-to-Video Diffusion Transformer — live temporal video streaming",
    },
    {
        "id": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
        "name": "Wan 2.1 T2V 1.3B (Fast Video DiT)",
        "family": "wan",
        "arch": "Video DiT",
        "input_kind": "video",
        "default_steps": 20,
        "default_cfg": 5.0,
        "default_size": 512,
        "default_width": 640,
        "default_height": 384,
        "default_frames": 17,
        "default_fps": 16,
        "default_scheduler": "default",
        "taesd_id": None,
        "description": "Fast 1.3B Text-to-Video Diffusion Transformer — rapid temporal preview streaming",
    },
    {
        "id": "stable-diffusion-v1-5/stable-diffusion-v1-5",
        "name": "Stable Diffusion 1.5 (UNet)",
        "family": "sd15",
        "arch": "UNet",
        "input_kind": "text",
        "default_steps": 20,
        "default_cfg": 7.5,
        "default_size": 512,
        "default_scheduler": "euler_a",
        "taesd_id": "madebyollin/taesd",
        "description": "Classic 20-step UNet — fast 3×3 parallel streaming & img2img/inpaint",
    },
    {
        "id": "facebook/DiT-XL-2-256",
        "name": "DiT-XL-2 256 (Class-Conditional DiT)",
        "family": "dit",
        "arch": "DiT",
        "input_kind": "class_labels",
        "default_steps": 25,
        "default_cfg": 4.0,
        "default_size": 256,
        "default_scheduler": "default",
        "taesd_id": "madebyollin/taesd",
        "description": "Original Peebles & Xie Diffusion Transformer — 1000 ImageNet classes",
    },
    {
        "id": "facebook/DiT-XL-2-512",
        "name": "DiT-XL-2 512 (Class-Conditional DiT)",
        "family": "dit",
        "arch": "DiT",
        "input_kind": "class_labels",
        "default_steps": 25,
        "default_cfg": 4.0,
        "default_size": 512,
        "default_scheduler": "default",
        "taesd_id": "madebyollin/taesd",
        "description": "High-res 512px Class-Conditional Diffusion Transformer",
    },
    {
        "id": "PixArt-alpha/PixArt-Sigma-XL-2-512-MS",
        "name": "PixArt-Σ 512 (Text DiT)",
        "family": "pixart",
        "arch": "DiT",
        "input_kind": "text",
        "default_steps": 20,
        "default_cfg": 4.5,
        "default_size": 512,
        "default_scheduler": "default",
        "taesd_id": "madebyollin/taesdxl",
        "description": "Lightweight 0.6B Text-to-Image Diffusion Transformer",
    },
    {
        "id": "Efficient-Large-Model/Sana_600M_512px_diffusers",
        "name": "Sana 0.6B 512 (Linear DiT, 32-ch)",
        "family": "sana",
        "arch": "DiT",
        "input_kind": "text",
        "default_steps": 18,
        "default_cfg": 4.5,
        "default_size": 512,
        "default_scheduler": "default",
        "taesd_id": None,
        "description": "Ultra-fast Linear Diffusion Transformer with 32-channel DC-AE",
    },
    {
        "id": "stabilityai/sdxl-turbo",
        "name": "SDXL-Turbo (UNet)",
        "family": "sdxl",
        "arch": "UNet",
        "input_kind": "text",
        "default_steps": 6,
        "default_cfg": 0.0,
        "default_size": 512,
        "default_scheduler": "default",
        "taesd_id": "madebyollin/taesdxl",
        "description": "Fast distilled SDXL — rapid 3×3 parallel visualizations",
    },
    {
        "id": "stabilityai/sd-turbo",
        "name": "SD-Turbo (UNet)",
        "family": "sd15",
        "arch": "UNet",
        "input_kind": "text",
        "default_steps": 6,
        "default_cfg": 0.0,
        "default_size": 512,
        "default_scheduler": "default",
        "taesd_id": "madebyollin/taesd",
        "description": "Lightest turbo model for instant 3×3 exploration",
    },
    {
        "id": "stabilityai/stable-diffusion-3.5-medium",
        "name": "SD 3.5 Medium (MMDiT, 16-ch Flow)",
        "family": "sd3",
        "arch": "MMDiT",
        "input_kind": "text",
        "default_steps": 24,
        "default_cfg": 4.5,
        "default_size": 512,
        "default_scheduler": "default",
        "taesd_id": "madebyollin/taesd3",
        "description": "Multimodal Diffusion Transformer with 16-ch VAE & Flow Matching (gated HF repo)",
    },
    {
        "id": "black-forest-labs/FLUX.1-schnell",
        "name": "FLUX.1-schnell (12B Packed DiT)",
        "family": "flux",
        "arch": "DiT",
        "input_kind": "text",
        "default_steps": 4,
        "default_cfg": 0.0,
        "default_size": 512,
        "default_scheduler": "default",
        "taesd_id": "madebyollin/taef1",
        "description": "12B Rectified-Flow DiT (uses auto CPU offload on 16 GB VRAM)",
    },
]

# 9 creative interpretations used when "Style Lenses" mode is enabled for text prompts
STYLE_LENSES: list[tuple[str, str]] = [
    ("Pure", "{prompt}"),
    ("Photo", "{prompt}, candid 35mm photography, natural light, sharp detail"),
    ("Oil", "{prompt}, classical oil painting, rich brushwork, museum lighting"),
    ("Macro", "{prompt}, extreme macro photography, shallow depth of field, intricate texture"),
    ("Ink", "{prompt}, sumi-e ink wash illustration on textured paper, dramatic contrast"),
    ("Cinema", "{prompt}, cinematic wide film still, volumetric atmosphere, anamorphic"),
    ("Sculpture", "{prompt}, carved marble and bronze sculpture, gallery studio lighting"),
    ("Surreal", "{prompt}, surrealist dreamscape, impossible geometry, luminous color"),
    ("Watercolor", "{prompt}, delicate watercolor and gouache illustration, airy light"),
]

# Linear latent -> RGB projection matrices for instant previewing across latent families
LATENT_RGB_SD15 = (
    (0.298, 0.207, 0.208),
    (0.187, 0.286, 0.173),
    (-0.158, 0.189, 0.264),
    (-0.184, -0.271, -0.473),
)

LATENT_RGB_SDXL = (
    (0.3448, 0.4168, 0.4395),
    (-0.1953, -0.0290, 0.0250),
    (0.1074, 0.0886, -0.0163),
    (-0.3730, -0.2499, -0.2088),
)

LATENT_RGB_SD3 = (
    (-0.0645, 0.0177, 0.1052),
    (0.0028, 0.0312, 0.0650),
    (0.1848, 0.0762, 0.0329),
    (0.1167, 0.1260, 0.0844),
    (-0.0044, -0.0410, -0.0163),
    (-0.0108, 0.0266, -0.0080),
    (0.0993, 0.0961, 0.1002),
    (0.0320, 0.0513, 0.0611),
    (0.1180, 0.1418, 0.1938),
    (-0.0042, -0.0014, -0.0056),
    (-0.0634, -0.0964, -0.0964),
    (-0.0565, -0.0163, -0.0253),
    (0.0891, 0.0529, -0.0367),
    (0.0147, 0.0130, 0.0194),
    (0.0525, -0.0826, -0.0107),
    (-0.1103, -0.0864, -0.0774),
)

LATENT_RGB_FLUX = (
    (-0.0404, 0.0159, 0.0609),
    (0.0043, 0.0298, 0.0850),
    (0.0328, -0.0749, -0.0503),
    (-0.0245, 0.0085, 0.0549),
    (0.0966, 0.0894, 0.0530),
    (0.0035, 0.0399, 0.0123),
    (0.0583, 0.1184, 0.1262),
    (-0.0191, -0.0206, -0.0306),
    (-0.0324, 0.0055, 0.1001),
    (0.0955, 0.0659, -0.0545),
    (-0.0504, 0.0231, -0.0013),
    (0.0500, -0.0008, -0.0088),
    (0.0982, 0.0941, 0.0976),
    (-0.0923, -0.0642, -0.0526),
    (-0.0029, -0.0110, -0.0149),
    (-0.0906, -0.0554, -0.0024),
)


@dataclass
class GenerateRequest:
    run_id: str
    prompt: str = ""
    negative_prompt: str = ""
    class_labels: str = ""  # Class name(s) or ID(s) for class-conditional DiTs (e.g. "volcano" or "281, 980")
    input_image_b64: str | None = None  # Reference / img2img / edit input image (data URL or base64)
    mask_image_b64: str | None = None  # Mask image for inpainting DiTs (white = inpaint)
    control_image_b64: str | None = None  # Control / depth / canny conditioning image
    input_image_pil: Any = None  # Direct PIL image for desktop GUI (alternative to input_image_b64)
    mask_image_pil: Any = None  # Direct PIL mask image for desktop GUI
    control_image_pil: Any = None  # Direct PIL control image for desktop GUI
    strength: float = 0.75
    controlnet_conditioning_scale: float = 0.8
    grid: int = 1  # 1 (1x1), 2 (2x2), or 3 (3x3)
    steps: int = 20
    guidance_scale: float = 7.5
    width: int = 512
    height: int = 512
    num_frames: int = 17
    fps: int = 16
    seed: int = -1
    preview_decoder: str = "taesd"  # "taesd" | "latent_rgb" | "vae"
    preview_stage: str = "x0"  # "x0" (predicted clean) | "xt" (noisy latent)
    scheduler: str = "default"
    variation_mode: str = "seeds"  # "seeds" | "lenses"
    model_id: str | None = None
    text_encoder_path: str | None = None
    vae_path: str | None = None
    offload_mode: str = "auto"  # "auto" | "gpu" | "model_cpu" | "sequential_cpu"
    step_delay_ms: int = 0
    emit_pil: bool = False  # Emit PIL images/videos directly instead of base64 JPEG encoding
    capture_spatial_attn: bool = False  # Capture DAAM-style spatial token attention maps
    bypass_sculptor: bool = False  # Temporarily disable NegativeLoRASculptor for A/B comparison
    extra_kwargs: dict[str, Any] = field(default_factory=dict)
    progressive: bool = False
    cfg_cutoff: float = 1.0
    half_step_cfg: bool = True
    teacache: bool = True
    crisp_stages: bool = True


def _detect_device() -> tuple[str, torch.dtype, bool, str]:
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        bf16_ok = bool(torch.cuda.is_bf16_supported())
        return "cuda", torch.float16, bf16_ok, name
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps", torch.float16, False, "Apple Silicon MPS"
    return "cpu", torch.float32, False, "CPU"


def _encode_pil_to_data_url(img: Image.Image, fmt: str = "JPEG", quality: int = 84) -> str:
    buf = io.BytesIO()
    if fmt == "PNG":
        img.save(buf, format="PNG", compress_level=3)
        mime = "image/png"
    else:
        img.convert("RGB").save(buf, format="JPEG", quality=quality)
        mime = "image/jpeg"
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _decode_data_url_to_pil(data: str, mode: str = "RGB") -> Image.Image:
    raw = data.split(",", 1)[1] if "," in data else data
    img = Image.open(io.BytesIO(base64.b64decode(raw)))
    return img.convert(mode)


def _tensor_to_pils(tensor: torch.Tensor) -> list[Image.Image]:
    arr = (
        tensor.detach()
        .float()
        .clamp(0.0, 1.0)
        .mul(255.0)
        .round()
        .to(torch.uint8)
        .permute(0, 2, 3, 1)
        .cpu()
        .numpy()
    )
    return [Image.fromarray(frame) for frame in arr]


def _frame_to_pil(frame: Any) -> Image.Image:
    if isinstance(frame, Image.Image):
        return frame.convert("RGB")
    if isinstance(frame, torch.Tensor):
        arr = frame.detach().float().cpu().numpy()
    else:
        arr = np.asarray(frame)
    if arr.ndim == 3 and arr.shape[0] in (1, 3, 4) and arr.shape[-1] not in (1, 3, 4):
        arr = np.transpose(arr, (1, 2, 0))
    if arr.dtype != np.uint8:
        if arr.size > 0 and float(arr.min()) < 0.0:
            arr = arr * 0.5 + 0.5
        if arr.size > 0 and float(arr.max()) <= 1.0 + 1e-3:
            arr = arr * 255.0
        arr = np.clip(np.round(arr), 0, 255).astype(np.uint8)
    if arr.ndim == 2:
        return Image.fromarray(arr, mode="L").convert("RGB")
    if arr.shape[-1] == 1:
        return Image.fromarray(arr[:, :, 0], mode="L").convert("RGB")
    return Image.fromarray(arr[:, :, :3], mode="RGB")


def _normalize_video_frames(frames: Any) -> list[list[Image.Image]]:
    if isinstance(frames, torch.Tensor):
        t = frames.detach().cpu()
        if t.ndim == 5:
            if t.shape[1] in (1, 3, 4) and t.shape[-1] not in (1, 3, 4):
                t = t.permute(0, 2, 3, 4, 1)
            return [[_frame_to_pil(f) for f in vid] for vid in t]
        if t.ndim == 4:
            return [[_frame_to_pil(f) for f in t]]
    if isinstance(frames, np.ndarray):
        if frames.ndim == 5:
            return [[_frame_to_pil(f) for f in vid] for vid in frames]
        if frames.ndim == 4:
            return [[_frame_to_pil(f) for f in frames]]
    if isinstance(frames, (list, tuple)):
        if not frames:
            return []
        first = frames[0]
        if isinstance(first, Image.Image):
            return [[_frame_to_pil(f) for f in frames]]
        if isinstance(first, np.ndarray) and first.ndim == 3:
            return [[_frame_to_pil(f) for f in frames]]
        videos: list[list[Image.Image]] = []
        for vid in frames:
            if isinstance(vid, (list, tuple)):
                videos.append([_frame_to_pil(f) for f in vid])
            elif isinstance(vid, np.ndarray):
                if vid.ndim == 4:
                    videos.append([_frame_to_pil(f) for f in vid])
                elif vid.ndim == 3:
                    videos.append([_frame_to_pil(vid)])
            elif isinstance(vid, torch.Tensor) and vid.ndim == 4:
                videos.append([_frame_to_pil(f) for f in vid])
        return videos
    return []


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


def _get_call_params(pipe: Any) -> set[str]:
    try:
        return set(inspect.signature(pipe.__call__).parameters.keys()) - {"self", "args", "kwargs"}
    except Exception:
        return set()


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
        self._last_run_images: dict[str, list[bytes]] = {}
        self._last_run_pil_images: dict[str, list[Image.Image]] = {}
        self._last_run_videos: dict[str, list[list[Image.Image]]] = {}
        self._fallback_rgb_cache: dict[int, torch.Tensor] = {}

    def get_status(self) -> dict[str, Any]:
        vram_used_gb = None
        vram_total_gb = None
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

    def get_saved_png(self, run_id: str, tile_index: int) -> bytes | None:
        imgs = self._last_run_images.get(run_id)
        if imgs and 0 <= tile_index < len(imgs):
            return imgs[tile_index]
        pil_im = self.get_saved_pil(run_id, tile_index)
        if pil_im is None:
            return None
        buf = io.BytesIO()
        pil_im.save(buf, format="PNG")
        return buf.getvalue()

    def get_saved_pil(self, run_id: str, tile_index: int) -> Image.Image | None:
        pils = self._last_run_pil_images.get(run_id)
        if pils and 0 <= tile_index < len(pils):
            return pils[tile_index]
        vid = self.get_saved_video(run_id, tile_index)
        if vid:
            return vid[len(vid) // 2]
        return None

    def get_saved_video(self, run_id: str, tile_index: int) -> list[Image.Image] | None:
        videos = self._last_run_videos.get(run_id)
        if not videos or tile_index < 0 or tile_index >= len(videos):
            return None
        return videos[tile_index]

    def export_video(self, run_id: str, tile_index: int, out_path: str, fps: int = 16) -> str:
        frames = self.get_saved_video(run_id, tile_index)
        if not frames:
            raise ValueError(f"Video not found in cache for run '{run_id}', tile {tile_index}")
        import imageio

        out_str = str(out_path)
        ext = os.path.splitext(out_str)[1].lower()
        fps_val = max(1, int(fps))
        arrs = [np.asarray(im.convert("RGB")) for im in frames]

        if ext == ".gif":
            imageio.mimsave(out_str, arrs, fps=fps_val, loop=0)
            return out_str

        last_exc: Exception | None = None
        for writer_kwargs in (
            {"fps": fps_val, "codec": "libx264", "pixelformat": "yuv420p", "macro_block_size": 1},
            {"fps": fps_val, "codec": "libx264"},
            {"fps": fps_val, "codec": "mpeg4"},
        ):
            try:
                with imageio.get_writer(out_str, **writer_kwargs) as writer:
                    for frame in arrs:
                        writer.append_data(frame)
                return out_str
            except Exception as exc:
                last_exc = exc
        raise RuntimeError(f"Failed to export video to {out_str}: {last_exc}") from last_exc

    def search_class_labels(self, query: str, limit: int = 24) -> list[dict[str, Any]]:
        pipe = self.pipe
        labels_map = getattr(pipe, "labels", None)
        if not isinstance(labels_map, dict):
            return []
        q = query.strip().lower()
        results: list[tuple[int, str, int]] = []
        for name, idx in labels_map.items():
            nl = name.lower()
            if not q:
                results.append((0, name, int(idx)))
            elif nl == q or str(idx) == q:
                results.append((0, name, int(idx)))
            elif nl.startswith(q):
                results.append((1, name, int(idx)))
            elif q in nl:
                results.append((2, name, int(idx)))
        results.sort(key=lambda t: (t[0], len(t[1]), t[2]))
        return [{"name": n, "id": i} for _, n, i in results[:limit]]

    def cancel(self) -> None:
        self._cancel_event.set()
        pipe = self.pipe
        if pipe is not None:
            try:
                pipe._interrupt = True
            except Exception:
                pass

    def _infer_family(self, pipe: Any, model_id: str) -> tuple[str, str | None, bool]:
        cls_name = pipe.__class__.__name__.lower()
        mid = model_id.lower()
        has_transformer = getattr(pipe, "transformer", None) is not None
        vae_cfg = getattr(getattr(pipe, "vae", None), "config", None)
        latent_ch = getattr(vae_cfg, "latent_channels", 4) if vae_cfg is not None else 3

        if "wan" in cls_name or "wan" in mid:
            return "wan", None, True
        if "flux" in cls_name or "flux" in mid:
            return "flux", "madebyollin/taef1", True
        if "stablediffusion3" in cls_name or "sd3" in mid or "stable-diffusion-3" in mid:
            return "sd3", "madebyollin/taesd3", True
        if "dit" in cls_name and "hunyuan" not in cls_name:
            return "dit", "madebyollin/taesd", True
        if "pixart" in cls_name or "pixart" in mid:
            return "pixart", "madebyollin/taesdxl", True
        if "sana" in cls_name or "sana" in mid:
            return "sana", None, True
        if "auraflow" in cls_name or "auraflow" in mid:
            return "auraflow", "madebyollin/taesdxl", True
        if "hunyuan" in cls_name or "hunyuan" in mid:
            return "hunyuan", "madebyollin/taesdxl", True
        if "lumina" in cls_name or "lumina" in mid:
            tae = "madebyollin/taef1" if latent_ch == 16 else "madebyollin/taesdxl"
            return "lumina", tae, True
        if "cogview" in cls_name or "qwen" in cls_name or has_transformer:
            if latent_ch == 16:
                return "dit16", "madebyollin/taef1", True
            if latent_ch == 4:
                return "dit4", "madebyollin/taesdxl", True
            return "dit_other", None, True
        if "xl" in cls_name or "sdxl" in mid:
            return "sdxl", "madebyollin/taesdxl", False
        if latent_ch == 4:
            return "sd15", "madebyollin/taesd", False
        return "other", None, has_transformer

    def _inspect_capabilities(self, pipe: Any, family: str, is_dit: bool) -> dict[str, Any]:
        params = _get_call_params(pipe)
        vae = getattr(pipe, "vae", None)
        vae_cfg = getattr(vae, "config", None)
        latent_ch = getattr(vae_cfg, "latent_channels", None)
        if latent_ch is None:
            denoiser = getattr(pipe, "transformer", None) or getattr(pipe, "unet", None)
            latent_ch = getattr(getattr(denoiser, "config", None), "in_channels", 4)

        sched_name = pipe.scheduler.__class__.__name__ if getattr(pipe, "scheduler", None) else ""
        is_flow_match = "flowmatch" in sched_name.lower() or "rectified" in sched_name.lower()
        is_video = bool("num_frames" in params or "wan" in family)

        native_img2img = "image" in params or "input_images" in params
        native_inpaint = "mask_image" in params
        native_control = "control_image" in params

        can_auto_img2img = native_img2img
        can_auto_inpaint = native_inpaint
        if not native_img2img and family == "wan":
            can_auto_img2img = WanImageToVideoPipeline is not None and hasattr(WanImageToVideoPipeline, "from_pipe")
        elif not native_img2img and "prompt" in params:
            can_auto_img2img = hasattr(AutoPipelineForImage2Image, "from_pipe")
        if not native_inpaint and "prompt" in params and family != "wan":
            can_auto_inpaint = hasattr(AutoPipelineForInpainting, "from_pipe")

        labels_map = getattr(pipe, "labels", None)
        class_examples: list[str] = []
        class_count = 0
        if isinstance(labels_map, dict):
            class_count = len(labels_map)
            preferred = [
                "volcano",
                "coral reef",
                "jellyfish",
                "monarch",
                "golden retriever",
                "flamingo",
                "espresso",
                "beacon",
            ]
            for p in preferred:
                for k in labels_map:
                    if p in k.lower():
                        class_examples.append(k)
                        break
            if not class_examples:
                class_examples = list(labels_map.keys())[:8]

        default_size = 512
        denoiser = getattr(pipe, "transformer", None) or getattr(pipe, "unet", None)
        sample_size = getattr(getattr(denoiser, "config", None), "sample_size", None)
        vae_sf = getattr(pipe, "vae_scale_factor", 8)
        if isinstance(sample_size, int) and sample_size > 0 and isinstance(vae_sf, int):
            inferred = sample_size * vae_sf
            if 128 <= inferred <= 1024:
                default_size = inferred

        return {
            "pipeline_class": pipe.__class__.__name__,
            "is_dit": is_dit,
            "is_video": is_video,
            "arch": "Video DiT" if is_video else ("DiT" if is_dit else "UNet"),
            "family": family,
            "latent_channels": int(latent_ch) if isinstance(latent_ch, int) else 4,
            "scheduler_class": sched_name,
            "is_flow_match": is_flow_match,
            "supports_prompt": "prompt" in params,
            "supports_negative_prompt": "negative_prompt" in params,
            "supports_class_labels": "class_labels" in params,
            "supports_image": native_img2img or can_auto_img2img,
            "native_image": native_img2img,
            "supports_mask": native_inpaint or can_auto_inpaint,
            "native_mask": native_inpaint,
            "supports_control_image": native_control,
            "supports_strength": "strength" in params or can_auto_img2img,
            "supports_guidance_scale": "guidance_scale" in params,
            "supports_size": "width" in params and "height" in params,
            "default_size": default_size,
            "default_frames": 17,
            "default_fps": 16,
            "class_count": class_count,
            "class_examples": class_examples,
            "call_params": sorted(params),
        }

    def _choose_dtype(self, model_id: str) -> torch.dtype:
        if self.device != "cuda":
            return self.default_fp16
        mid = model_id.lower()
        dit_hints = ("wan", "flux", "sd3", "stable-diffusion-3", "pixart", "sana", "auraflow", "lumina", "cogview", "qwen", "dit")
        if self.bf16_ok and any(h in mid for h in dit_hints):
            return torch.bfloat16
        return torch.float16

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

        if (
            self.model_id == model_id
            and self.pipe is not None
            and self.offload_mode == offload_mode
            and self.text_encoder_path == text_encoder_path
            and self.vae_path == vae_path
        ):
            return self.get_status()

        self.cancel()
        with self._lock:
            if (
                self.model_id == model_id
                and self.pipe is not None
                and self.offload_mode == offload_mode
                and self.text_encoder_path == text_encoder_path
                and self.vae_path == vae_path
            ):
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
                    obj = getattr(self, attr, None)
                    if obj is not None:
                        del obj
                        setattr(self, attr, None)
                self.taesd_id = None
                gc.collect()
                if self.device == "cuda":
                    torch.cuda.empty_cache()

                model_path = Path(model_id)
                if model_path.is_file() and model_path.suffix.lower() in (".safetensors", ".ckpt"):
                    if is_native_supported(model_id):
                        facade, caps = load_native_local_model(
                            model_id,
                            text_encoder_path=text_encoder_path,
                            vae_path=vae_path,
                            emit=emit,
                        )
                        offload_tag = "native_auto"
                    else:
                        # Optional fallback for non-native quantized checkpoints (e.g. Krea2 convrot_w4a4, Wan FP8, SDXL)
                        from ext_backend import load_external_local_model
                        facade, caps = load_external_local_model(
                            model_id,
                            text_encoder_path=text_encoder_path,
                            vae_path=vae_path,
                            emit=emit,
                        )
                        offload_tag = "ext_fallback"
                    self.pipe = facade
                    self.model_id = model_id
                    self.family = caps["family"]
                    self.offload_mode = offload_mode
                    self.active_offload = offload_tag
                    self.text_encoder_path = text_encoder_path
                    self.vae_path = vae_path
                    self.capabilities = caps
                    self.default_scheduler_cls = None
                    self.default_scheduler_config = None

                    self.sculptor.clear_hooks()
                    self.sculptor.lora_weights.clear()
                    self.sculptor.reset_head_scales()
                    self.sculptor.attach(facade)

                    self.loading = False
                    self.status_message = f"Ready — {model_path.name} ({caps['arch']})"
                    return self.get_status()

                if not model_path.exists():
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

                pipe = None
                local_only = not bool(allow_online)
                prev_hf_offline = os.environ.get("HF_HUB_OFFLINE")
                prev_tf_offline = os.environ.get("TRANSFORMERS_OFFLINE")
                try:
                    if allow_online:
                        os.environ["HF_HUB_OFFLINE"] = "0"
                        os.environ["TRANSFORMERS_OFFLINE"] = "0"
                    try:
                        pipe = DiffusionPipeline.from_pretrained(
                            model_id,
                            dtype=target_dtype,
                            use_safetensors=True,
                            local_files_only=local_only,
                        )
                    except Exception:
                        pipe = DiffusionPipeline.from_pretrained(
                            model_id,
                            dtype=target_dtype,
                            local_files_only=local_only,
                        )
                finally:
                    if allow_online:
                        if prev_hf_offline is None:
                            os.environ.pop("HF_HUB_OFFLINE", None)
                        else:
                            os.environ["HF_HUB_OFFLINE"] = prev_hf_offline
                        if prev_tf_offline is None:
                            os.environ.pop("TRANSFORMERS_OFFLINE", None)
                        else:
                            os.environ["TRANSFORMERS_OFFLINE"] = prev_tf_offline

                # Disable safety checker so abstract visualizations never blank out
                if hasattr(pipe, "safety_checker"):
                    pipe.safety_checker = None
                if hasattr(pipe, "config") and "requires_safety_checker" in pipe.config:
                    pipe.register_to_config(requires_safety_checker=False)

                family, taesd_id, is_dit = self._infer_family(pipe, model_id)

                # Re-cast to bf16 if we detected a DiT whose repo ID didn't contain a DiT hint
                if is_dit and self.device == "cuda" and self.bf16_ok and target_dtype != torch.bfloat16:
                    target_dtype = torch.bfloat16
                    self.dtype = target_dtype
                    pipe.to(dtype=target_dtype)

                # Decide GPU placement vs CPU offload based on model footprint and available VRAM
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

                # SDXL VAE overflows in fp16; upcast VAE to fp32
                if family == "sdxl" and hasattr(pipe, "vae") and pipe.vae is not None and target_dtype == torch.float16:
                    pipe.vae.to(dtype=torch.float32)

                # Stable memory-saving slicing (works on standard ROCm kernels without experimental AOTriton)
                if hasattr(pipe, "enable_attention_slicing"):
                    try:
                        pipe.enable_attention_slicing(1)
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

                self.pipe = pipe
                self.model_id = model_id
                self.family = family
                self.offload_mode = offload_mode
                self.active_offload = chosen_offload
                self.text_encoder_path = text_encoder_path
                self.vae_path = vae_path
                self.capabilities = self._inspect_capabilities(pipe, family, is_dit)

                self.sculptor.clear_hooks()
                self.sculptor.lora_weights.clear()
                self.sculptor.reset_head_scales()
                self.sculptor.attach(self.pipe)
                if getattr(pipe, "scheduler", None) is not None:
                    self.default_scheduler_cls = pipe.scheduler.__class__
                    self.default_scheduler_config = copy.deepcopy(dict(pipe.scheduler.config))
                else:
                    self.default_scheduler_cls = None
                    self.default_scheduler_config = None

                # Load matching Tiny AutoEncoder if available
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
                        self.taesd = None
                        self.taesd_id = None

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
        # Flow-matching and specialized DiT schedulers should preserve native scheduler when "default"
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

    def _resolve_class_labels(
        self,
        pipe: Any,
        raw_text: str,
        batch_size: int,
        variation_mode: str,
    ) -> tuple[list[int], list[str]]:
        labels_map = getattr(pipe, "labels", None)
        id_to_name: dict[int, str] = {}
        if isinstance(labels_map, dict):
            id_to_name = {int(v): k for k, v in labels_map.items()}

        def resolve_one(token: str) -> tuple[int, str]:
            t = token.strip()
            if not t:
                return 980, id_to_name.get(980, "Class 980")
            if t.isdigit():
                cid = int(t)
                return cid, id_to_name.get(cid, f"Class {cid}")
            if isinstance(labels_map, dict):
                tl = t.lower()
                # Exact match
                for name, idx in labels_map.items():
                    if name.lower() == tl:
                        return int(idx), name
                # Prefix or substring match
                matches = [(len(name), int(idx), name) for name, idx in labels_map.items() if tl in name.lower()]
                if matches:
                    matches.sort()
                    _, idx, name = matches[0]
                    return idx, name
                # Word overlap match
                words = [w for w in tl.split() if len(w) > 2]
                if words:
                    scored = []
                    for name, idx in labels_map.items():
                        nl = name.lower()
                        score = sum(1 for w in words if w in nl)
                        if score > 0:
                            scored.append((-score, len(name), int(idx), name))
                    if scored:
                        scored.sort()
                        _, _, idx, name = scored[0]
                        return idx, name
            raise ValueError(f"Class label '{t}' not found in model labels. Try an integer ID (0–999) or an ImageNet class name like 'volcano', 'coral reef', or 'jellyfish'.")

        tokens = [p.strip() for p in raw_text.split(",") if p.strip()]
        if not tokens:
            tokens = ["volcano"]

        # Multiple comma-separated classes: map across grid tiles
        if len(tokens) > 1:
            resolved = [resolve_one(tok) for tok in tokens]
            cids = [resolved[i % len(resolved)][0] for i in range(batch_size)]
            names = [f"{resolved[i % len(resolved)][1]} (#{cids[i]})" for i in range(batch_size)]
            return cids, names

        # Single query + "lenses" mode in 2x2 / 3x3: find up to batch_size related classes!
        if batch_size > 1 and variation_mode == "lenses" and isinstance(labels_map, dict):
            q = tokens[0].lower()
            related = [(len(n), int(i), n) for n, i in labels_map.items() if q in n.lower()]
            related.sort()
            if len(related) >= 2:
                picked = related[:batch_size]
                cids = [picked[i % len(picked)][1] for i in range(batch_size)]
                names = [f"{picked[i % len(picked)][2]} (#{cids[i]})" for i in range(batch_size)]
                return cids, names

        cid, cname = resolve_one(tokens[0])
        return [cid] * batch_size, [f"{cname} (#{cid})" for _ in range(batch_size)]

    def _unpack_latents_if_needed(
        self,
        pipe: Any,
        latents: torch.Tensor,
        width: int,
        height: int,
    ) -> torch.Tensor:
        if latents.ndim == 4:
            return latents
        if latents.ndim == 3:
            # FLUX and similar packed-patch DiTs: [B, num_patches, C * p * p]
            if hasattr(pipe, "_unpack_latents"):
                try:
                    vae_sf = getattr(pipe, "vae_scale_factor", 8)
                    return pipe._unpack_latents(latents, height, width, vae_sf)
                except Exception:
                    pass
            # Generic 3D DiT patch unpacker
            b, seq_len, dim = latents.shape
            latent_ch = self.capabilities.get("latent_channels", 16)
            p2 = max(1, dim // max(1, latent_ch))
            p = int(round(math.sqrt(p2)))
            if p * p * latent_ch == dim:
                aspect = width / max(1, height)
                w_p = max(1, int(round(math.sqrt(seq_len * aspect))))
                while w_p > 1 and seq_len % w_p != 0:
                    w_p -= 1
                h_p = seq_len // w_p
                if h_p * w_p == seq_len:
                    x = latents.view(b, h_p, w_p, latent_ch, p, p)
                    x = x.permute(0, 3, 1, 4, 2, 5).reshape(b, latent_ch, h_p * p, w_p * p)
                    return x
        return latents

    def _get_latent_rgb_matrix(self, channels: int, device: torch.device) -> torch.Tensor:
        if channels == 4:
            vals = LATENT_RGB_SDXL if self.family in ("sdxl", "pixart", "auraflow", "hunyuan") else LATENT_RGB_SD15
            return torch.tensor(vals, device=device, dtype=torch.float32)
        if channels == 16:
            vals = LATENT_RGB_FLUX if self.family == "flux" else LATENT_RGB_SD3
            return torch.tensor(vals, device=device, dtype=torch.float32)
        # Deterministic orthogonal projection for arbitrary channel DiTs (e.g. 32-ch Sana DC-AE)
        cached = self._fallback_rgb_cache.get(channels)
        if cached is None or cached.device != device:
            gen = torch.Generator(device="cpu").manual_seed(1337 + channels)
            mat = torch.randn(channels, 3, generator=gen)
            mat = mat / (mat.norm(dim=0, keepdim=True) + 1e-6) * 0.45
            cached = mat.to(device=device, dtype=torch.float32)
            self._fallback_rgb_cache[channels] = cached
        return cached

    @torch.inference_mode()
    def _decode_video_preview(
        self,
        active_pipe: Any,
        latents: torch.Tensor,
        decoder_mode: str,
        width: int,
        height: int,
    ) -> list[list[Image.Image]]:
        """Decode 5D video latents [B, C, T, H, W] into list[list[PIL.Image]] (batch x frames)."""
        b, c, t, h, w = latents.shape
        max_w, max_h = min(width, 384), min(height, 384)
        scale = min(max_w / max(1, width), max_h / max(1, height))
        prev_w = max(32, int(round(width * scale)))
        prev_h = max(32, int(round(height * scale)))

        mode = decoder_mode
        if mode == "taesd":
            mode = "latent_rgb"

        vae = getattr(active_pipe, "vae", None)
        if mode == "vae" and vae is not None:
            vae_cfg = getattr(vae, "config", None)
            vae_dev = getattr(vae, "device", torch.device(self.device))
            if getattr(vae_dev, "type", "") == "meta":
                vae_dev = torch.device(self.device)
            vae_dtype = getattr(vae, "dtype", self.dtype)
            z = latents.to(device=vae_dev, dtype=vae_dtype)
            latents_mean = getattr(vae_cfg, "latents_mean", None)
            latents_std = getattr(vae_cfg, "latents_std", None)
            if latents_mean is not None and latents_std is not None:
                mean = torch.tensor(latents_mean, device=z.device, dtype=z.dtype).view(1, c, 1, 1, 1)
                std = torch.tensor(latents_std, device=z.device, dtype=z.dtype).view(1, c, 1, 1, 1)
                z = z * std + mean
            else:
                sf = getattr(vae_cfg, "scaling_factor", 1.0) or 1.0
                sh = getattr(vae_cfg, "shift_factor", 0.0) or 0.0
                z = (z / sf) + sh
            vid = vae.decode(z, return_dict=False)[0]  # [B, 3, F, H, W] in [-1, 1]
            vid = (vid.float() / 2.0 + 0.5).clamp(0.0, 1.0)
            vb, _, vf, vh, vw = vid.shape
            flat = vid.permute(0, 2, 1, 3, 4).reshape(vb * vf, 3, vh, vw)
            pils = _tensor_to_pils(flat)
            return [pils[i * vf : (i + 1) * vf] for i in range(vb)]

        # Fast per-frame latent -> RGB projection for Wan 2.x temporal latents
        mat = self._get_latent_rgb_matrix(c, latents.device)
        flat = latents.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w).float()
        rgb = torch.einsum("nchw,cd->ndhw", flat, mat)
        rgb = (rgb * 0.5 + 0.5).clamp(0.0, 1.0)
        rgb = torch.nn.functional.interpolate(
            rgb, size=(prev_h, prev_w), mode="bilinear", align_corners=False
        )
        pils = _tensor_to_pils(rgb)
        return [pils[i * t : (i + 1) * t] for i in range(b)]

    @torch.inference_mode()
    def _decode_preview(
        self,
        active_pipe: Any,
        latents: torch.Tensor,
        decoder_mode: str,
        width: int,
        height: int,
    ) -> list[Image.Image]:
        if latents.ndim == 5:
            videos = self._decode_video_preview(active_pipe, latents, decoder_mode, width, height)
            return [v[len(v) // 2] for v in videos]

        latents = self._unpack_latents_if_needed(active_pipe, latents, width, height)

        if latents.ndim != 4:
            batch = latents.shape[0]
            return [Image.new("RGB", (width, height), (20, 20, 26)) for _ in range(batch)]

        # Pixel-space diffusion transformers (no VAE, 3-channel RGB latents directly)
        vae = getattr(active_pipe, "vae", None)
        if vae is None and latents.shape[1] == 3:
            rgb = (latents.float() / 2.0 + 0.5).clamp(0.0, 1.0)
            return _tensor_to_pils(rgb)

        mode = decoder_mode
        if mode == "taesd" and self.taesd is None:
            mode = "latent_rgb"

        if mode == "latent_rgb":
            mat = self._get_latent_rgb_matrix(latents.shape[1], latents.device)
            rgb = torch.einsum("bchw,cd->bdhw", latents.float(), mat)
            rgb = (rgb * 0.5 + 0.5).clamp(0.0, 1.0)
            rgb = torch.nn.functional.interpolate(
                rgb, size=(height, width), mode="bilinear", align_corners=False
            )
            return _tensor_to_pils(rgb)

        if mode == "taesd" and self.taesd is not None:
            tae_ch = getattr(self.taesd.config, "latent_channels", latents.shape[1])
            if latents.shape[1] == tae_ch:
                sf = getattr(self.taesd.config, "scaling_factor", 1.0) or 1.0
                sh = getattr(self.taesd.config, "shift_factor", 0.0) or 0.0
                z = (latents.to(device=self.taesd.device, dtype=self.taesd.dtype) / sf) + sh
                decoded = self.taesd.decode(z, return_dict=False)[0]
                decoded = (decoded / 2.0 + 0.5).clamp(0.0, 1.0)
                return _tensor_to_pils(decoded)

        # Full VAE decode (handles scaling_factor, shift_factor, latents_mean/std)
        if vae is not None:
            vae_cfg = getattr(vae, "config", None)
            scaling_factor = getattr(vae_cfg, "scaling_factor", 0.18215) or 1.0
            shift_factor = getattr(vae_cfg, "shift_factor", 0.0) or 0.0
            z = latents.to(device=vae.device, dtype=vae.dtype)
            latents_mean = getattr(vae_cfg, "latents_mean", None)
            latents_std = getattr(vae_cfg, "latents_std", None)
            if latents_mean is not None and latents_std is not None:
                mean = torch.tensor(latents_mean, device=z.device, dtype=z.dtype).view(1, -1, 1, 1)
                std = torch.tensor(latents_std, device=z.device, dtype=z.dtype).view(1, -1, 1, 1)
                z = z * std / scaling_factor + mean
            else:
                z = (z / scaling_factor) + shift_factor
            decoded = vae.decode(z, return_dict=False)[0]
            decoded = (decoded / 2.0 + 0.5).clamp(0.0, 1.0)
            return _tensor_to_pils(decoded)

        # Last-resort projection
        mat = self._get_latent_rgb_matrix(latents.shape[1], latents.device)
        rgb = torch.einsum("bchw,cd->bdhw", latents.float(), mat)
        rgb = (rgb * 0.5 + 0.5).clamp(0.0, 1.0)
        return _tensor_to_pils(rgb)

    def generate_stream(
        self,
        req: GenerateRequest,
        emit: Callable[[dict[str, Any]], None],
    ) -> None:
        if req.model_id and (
            req.model_id != self.model_id
            or (
                Path(req.model_id).is_file()
                and (
                    req.text_encoder_path != self.text_encoder_path
                    or req.vae_path != self.vae_path
                )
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
            self.load_model(
                MODEL_PRESETS[0]["id"],
                emit=emit,
                offload_mode=req.offload_mode,
                text_encoder_path=req.text_encoder_path,
                vae_path=req.vae_path,
            )

        with self._lock:
            self._cancel_event.clear()
            self.generating = True

            if isinstance(self.pipe, NativeLocalPipelineFacade) or type(self.pipe).__name__ == "ExternalPipelineFacade":
                grid = max(1, min(8, int(req.grid)))
                batch_size = grid * grid
                steps = max(1, min(80, int(req.steps)))
                default_sz = int(self.capabilities.get("default_size", 768))
                width = max(256, min(2048, (int(req.width or default_sz) // 16) * 16))
                height = max(256, min(2048, (int(req.height or default_sz) // 16) * 16))
                rng_seed = random.SystemRandom()
                if req.seed >= 0:
                    seeds = [int(req.seed) + i for i in range(batch_size)]
                else:
                    seeds = [rng_seed.randint(0, 2**31 - 1) for _ in range(batch_size)]

                has_image = bool(req.input_image_b64) or req.input_image_pil is not None
                base_prompt = req.prompt.strip()
                display_prompt = base_prompt or "(image input)"

                try:
                    if not base_prompt and not has_image:
                        raise ValueError("Enter a word, prompt, or input image to visualize.")

                    if batch_size > 1 and req.variation_mode == "lenses" and base_prompt:
                        lenses = STYLE_LENSES[:batch_size]
                        prompts = [tpl.format(prompt=base_prompt) for _, tpl in lenses]
                        labels = [name for name, _ in lenses]
                    else:
                        prompts = [base_prompt] * batch_size
                        labels = [f"Seed {s}" for s in seeds]

                    input_pil: Image.Image | None = None
                    if req.input_image_pil is not None:
                        input_pil = req.input_image_pil.convert("RGB")
                    elif req.input_image_b64:
                        input_pil = _decode_data_url_to_pil(req.input_image_b64, "RGB")

                    mask_pil: Image.Image | None = None
                    if req.mask_image_pil is not None:
                        mask_pil = req.mask_image_pil.convert("L")
                    elif req.mask_image_b64:
                        mask_pil = _decode_data_url_to_pil(req.mask_image_b64, "L")
                except Exception as exc:
                    self.generating = False
                    emit({"type": "error", "run_id": req.run_id, "message": str(exc)})
                    emit({"type": "status", "message": self.status_message, "status": self.get_status()})
                    return

                if self.sculptor._attached_pipe is not self.pipe:
                    self.sculptor.attach(self.pipe)

                self.status_message = f"Visualizing “{display_prompt[:48]}”..."
                t_start = time.perf_counter()

                is_native_video = bool(getattr(self.pipe, "is_video_model", False))
                emit(
                    {
                        "type": "run_start",
                        "run_id": req.run_id,
                        "prompt": display_prompt,
                        "grid": grid,
                        "batch_size": batch_size,
                        "total_steps": steps,
                        "width": width,
                        "height": height,
                        "is_video": is_native_video,
                        "num_frames": int(req.num_frames),
                        "fps": int(req.fps),
                        "seeds": seeds,
                        "labels": labels,
                        "model_id": self.model_id,
                        "decoder": req.preview_decoder,
                        "stage": req.preview_stage,
                    }
                )

                prev_lora_enabled = self.sculptor.lora_enabled
                prev_dampen_enabled = self.sculptor.dampen_enabled
                if req.bypass_sculptor:
                    self.sculptor.lora_enabled = False
                    self.sculptor.dampen_enabled = False

                try:
                    token_maps: list[dict[str, Any]] | None = None
                    if isinstance(self.pipe, NativeLocalPipelineFacade):
                        stream_fn = run_native_stream
                    else:
                        from ext_backend import run_external_stream
                        stream_fn = run_external_stream

                    if req.capture_spatial_attn and base_prompt:
                        with SpatialAttentionCapture(
                            self.pipe, base_prompt, batch_size=batch_size
                        ) as spatial_cap:
                            final_pils, total_actual = stream_fn(
                                self.pipe,
                                self.capabilities,
                                req,
                                prompts,
                                labels,
                                seeds,
                                width,
                                height,
                                input_pil,
                                mask_pil,
                                self._cancel_event,
                                emit,
                                _encode_pil_to_data_url,
                            )
                            token_maps = spatial_cap.build_token_maps()
                    else:
                        final_pils, total_actual = stream_fn(
                            self.pipe,
                            self.capabilities,
                            req,
                            prompts,
                            labels,
                            seeds,
                            width,
                            height,
                            input_pil,
                            mask_pil,
                            self._cancel_event,
                            emit,
                            _encode_pil_to_data_url,
                        )

                    if self._cancel_event.is_set():
                        emit(
                            {
                                "type": "cancelled",
                                "run_id": req.run_id,
                                "elapsed_ms": int((time.perf_counter() - t_start) * 1000),
                            }
                        )
                        return

                    now = time.perf_counter()
                    elapsed_ms = int((now - t_start) * 1000)

                    if is_native_video:
                        # final_pils is list[list[Image.Image]] (list of video frame sequences per tile)
                        self._last_run_videos[req.run_id] = final_pils
                        if len(self._last_run_videos) > 4:
                            del self._last_run_videos[next(iter(self._last_run_videos))]
                        mid_frames = [v[len(v) // 2] for v in final_pils if v]
                        if mid_frames:
                            self._last_run_pil_images[req.run_id] = mid_frames
                        final_step_payload: dict[str, Any] = {
                            "type": "step",
                            "run_id": req.run_id,
                            "step": total_actual,
                            "total_steps": total_actual,
                            "stage": "final",
                            "decoder": "vae",
                            "elapsed_ms": elapsed_ms,
                            "step_ms": 0,
                            "is_video": True,
                        }
                        if req.emit_pil:
                            final_step_payload["pil_videos"] = final_pils
                        else:
                            final_step_payload["videos"] = [
                                [_encode_pil_to_data_url(im, "JPEG", 90) for im in v] for v in final_pils
                            ]
                        emit(final_step_payload)
                    else:
                        self._last_run_pil_images[req.run_id] = final_pils
                        if len(self._last_run_pil_images) > 4:
                            oldest_pil_key = next(iter(self._last_run_pil_images))
                            del self._last_run_pil_images[oldest_pil_key]

                        final_step_payload = {
                            "type": "step",
                            "run_id": req.run_id,
                            "step": total_actual,
                            "total_steps": total_actual,
                            "stage": "final",
                            "decoder": "vae",
                            "elapsed_ms": elapsed_ms,
                            "step_ms": 0,
                            "is_video": False,
                        }
                        if req.emit_pil:
                            final_step_payload["pil_images"] = final_pils
                        else:
                            png_list: list[bytes] = []
                            final_data_urls: list[str] = []
                            for im in final_pils:
                                buf = io.BytesIO()
                                im.save(buf, format="PNG")
                                png_list.append(buf.getvalue())
                                final_data_urls.append(_encode_pil_to_data_url(im, "JPEG", 95))
                            self._last_run_images[req.run_id] = png_list
                            if len(self._last_run_images) > 4:
                                oldest_key = next(iter(self._last_run_images))
                                del self._last_run_images[oldest_key]
                            final_step_payload["images"] = final_data_urls
                        emit(final_step_payload)

                    complete_payload: dict[str, Any] = {
                        "type": "run_complete",
                        "run_id": req.run_id,
                        "total_steps": total_actual,
                        "elapsed_ms": elapsed_ms,
                        "seeds": seeds,
                        "labels": labels,
                        "stage": req.preview_stage,
                        "is_video": is_native_video,
                        "fps": int(req.fps),
                    }
                    if token_maps is not None:
                        complete_payload["token_maps"] = token_maps
                    emit(complete_payload)
                except Exception as exc:
                    if (
                        isinstance(exc, _GenerationCancelled)
                        or exc.__class__.__name__ == "InterruptProcessingException"
                        or self._cancel_event.is_set()
                    ):
                        emit(
                            {
                                "type": "cancelled",
                                "run_id": req.run_id,
                                "elapsed_ms": int((time.perf_counter() - t_start) * 1000),
                            }
                        )
                    else:
                        emit(
                            {
                                "type": "error",
                                "run_id": req.run_id,
                                "message": str(exc),
                            }
                        )
                finally:
                    if req.bypass_sculptor:
                        self.sculptor.lora_enabled = prev_lora_enabled
                        self.sculptor.dampen_enabled = prev_dampen_enabled
                    self.generating = False
                    model_label = Path(self.model_id).name if self.model_id else "Local"
                    self.status_message = f"Ready — {model_label} ({self.capabilities.get('arch', 'Local')})"
                    emit({"type": "status", "message": self.status_message, "status": self.get_status()})
                return

            has_image = bool(req.input_image_b64) or req.input_image_pil is not None
            has_mask = bool(req.mask_image_b64) or req.mask_image_pil is not None
            has_control = bool(req.control_image_b64) or req.control_image_pil is not None

            try:
                active_pipe = self._get_active_pipeline(has_image=has_image, has_mask=has_mask)
            except Exception as exc:
                self.generating = False
                emit({"type": "error", "run_id": req.run_id, "message": str(exc)})
                emit({"type": "status", "message": self.status_message, "status": self.get_status()})
                return

            params = _get_call_params(active_pipe)
            try:
                active_pipe._interrupt = False
            except Exception:
                pass

            is_video = bool("num_frames" in params or self.capabilities.get("is_video", False))
            grid = max(1, min(8, int(req.grid)))
            batch_size = grid * grid
            steps = max(1, min(80, int(req.steps)))
            default_sz = self.capabilities.get("default_size", 512)
            align = 32 if is_video else 64
            max_dim = 1280 if is_video else 1024
            width = max(128, min(max_dim, (int(req.width or default_sz) // align) * align))
            height = max(128, min(max_dim, (int(req.height or default_sz) // align) * align))
            rng_seed = random.SystemRandom()
            if req.seed >= 0:
                seeds = [int(req.seed) + i for i in range(batch_size)]
            else:
                seeds = [rng_seed.randint(0, 2**31 - 1) for _ in range(batch_size)]

            # Build conditioning inputs based on what this DiT / UNet pipeline accepts
            call_kwargs: dict[str, Any] = {}
            display_prompt = req.prompt.strip() or req.class_labels.strip() or "(image input)"

            try:
                if "class_labels" in params and "prompt" not in params:
                    raw_cls = req.class_labels.strip() or req.prompt.strip()
                    class_ids, labels = self._resolve_class_labels(
                        active_pipe, raw_cls, batch_size, req.variation_mode
                    )
                    call_kwargs["class_labels"] = class_ids
                    display_prompt = raw_cls or labels[0]
                    # DiT-XL-2 has fixed native resolution (256 or 512)
                    width = height = self.capabilities.get("default_size", 256)
                elif "prompt" in params:
                    if not req.prompt.strip() and not has_image and not has_control:
                        raise ValueError("Enter a word, prompt, or input image to visualize.")
                    base_prompt = req.prompt.strip()
                    per_prompt_key = (
                        "num_videos_per_prompt"
                        if "num_videos_per_prompt" in params
                        else ("num_images_per_prompt" if "num_images_per_prompt" in params else None)
                    )
                    use_single_prompt_batch = (
                        batch_size > 1
                        and req.variation_mode != "lenses"
                        and per_prompt_key is not None
                    )
                    if batch_size > 1 and req.variation_mode == "lenses" and base_prompt:
                        lenses = STYLE_LENSES[:batch_size]
                        prompts = [tpl.format(prompt=base_prompt) for _, tpl in lenses]
                        labels = [name for name, _ in lenses]
                        call_kwargs["prompt"] = prompts
                        if (
                            "negative_prompt" in params
                            and req.negative_prompt.strip()
                            and float(req.guidance_scale) > 1.0
                        ):
                            call_kwargs["negative_prompt"] = [req.negative_prompt] * batch_size
                    elif use_single_prompt_batch and per_prompt_key is not None:
                        labels = [f"Seed {s}" for s in seeds]
                        call_kwargs["prompt"] = base_prompt
                        call_kwargs[per_prompt_key] = batch_size
                        if (
                            "negative_prompt" in params
                            and req.negative_prompt.strip()
                            and float(req.guidance_scale) > 1.0
                        ):
                            call_kwargs["negative_prompt"] = req.negative_prompt
                    else:
                        prompts = [base_prompt] * batch_size
                        labels = [f"Seed {s}" for s in seeds]
                        call_kwargs["prompt"] = prompts if batch_size > 1 else base_prompt
                        if (
                            "negative_prompt" in params
                            and req.negative_prompt.strip()
                            and float(req.guidance_scale) > 1.0
                        ):
                            call_kwargs["negative_prompt"] = (
                                [req.negative_prompt] * batch_size if batch_size > 1 else req.negative_prompt
                            )
                else:
                    labels = [f"Seed {s}" for s in seeds]

                replicate_cond = batch_size > 1 and not (
                    "prompt" in params
                    and (
                        call_kwargs.get("num_images_per_prompt") == batch_size
                        or call_kwargs.get("num_videos_per_prompt") == batch_size
                    )
                )

                # Image / Edit / Img2Img / I2V input
                if has_image:
                    raw_img = (
                        req.input_image_pil.convert("RGB")
                        if req.input_image_pil is not None
                        else _decode_data_url_to_pil(req.input_image_b64 or "", "RGB")
                    )
                    pil_img = raw_img.resize((width, height), Image.Resampling.LANCZOS)
                    if "image" in params:
                        call_kwargs["image"] = [pil_img] * batch_size if replicate_cond else pil_img
                    elif "input_images" in params:
                        call_kwargs["input_images"] = [pil_img]
                    if "strength" in params:
                        call_kwargs["strength"] = max(0.05, min(1.0, float(req.strength)))

                # Inpainting mask input
                if has_mask and "mask_image" in params:
                    raw_mask = (
                        req.mask_image_pil.convert("L")
                        if req.mask_image_pil is not None
                        else _decode_data_url_to_pil(req.mask_image_b64 or "", "L")
                    )
                    pil_mask = raw_mask.resize((width, height), Image.Resampling.NEAREST)
                    call_kwargs["mask_image"] = [pil_mask] * batch_size if replicate_cond else pil_mask

                # Control image input (ControlNet / Depth / Canny DiTs)
                if has_control:
                    raw_ctrl = (
                        req.control_image_pil.convert("RGB")
                        if req.control_image_pil is not None
                        else _decode_data_url_to_pil(req.control_image_b64 or "", "RGB")
                    )
                    pil_ctrl = raw_ctrl.resize((width, height), Image.Resampling.LANCZOS)
                    if "control_image" in params:
                        call_kwargs["control_image"] = [pil_ctrl] * batch_size if replicate_cond else pil_ctrl
                    elif "image" in params and not has_image:
                        call_kwargs["image"] = [pil_ctrl] * batch_size if replicate_cond else pil_ctrl
                    if "controlnet_conditioning_scale" in params:
                        call_kwargs["controlnet_conditioning_scale"] = float(req.controlnet_conditioning_scale)

                if "num_frames" in params:
                    num_frames = max(5, ((int(req.num_frames) - 1) // 4) * 4 + 1)
                    call_kwargs["num_frames"] = num_frames
                if "num_inference_steps" in params:
                    call_kwargs["num_inference_steps"] = steps
                if "guidance_scale" in params:
                    call_kwargs["guidance_scale"] = float(req.guidance_scale)
                if "width" in params and "height" in params:
                    call_kwargs["width"] = width
                    call_kwargs["height"] = height
                if "generator" in params:
                    generators = [torch.Generator(device="cpu").manual_seed(s) for s in seeds]
                    call_kwargs["generator"] = generators if batch_size > 1 else generators[0]

                # Pass through any valid custom DiT extra kwargs (e.g. max_sequence_length, true_cfg_scale, prompt_2)
                if isinstance(req.extra_kwargs, dict):
                    for k, v in req.extra_kwargs.items():
                        if k in params and k not in call_kwargs:
                            call_kwargs[k] = v
            except Exception as exc:
                self.generating = False
                emit({"type": "error", "run_id": req.run_id, "message": str(exc)})
                emit({"type": "status", "message": self.status_message, "status": self.get_status()})
                return

            self.status_message = f"Visualizing “{display_prompt[:48]}”..."
            self._apply_scheduler(active_pipe, req.scheduler)

            # Ensure NegativeLoRASculptor hooks are attached to the active denoiser
            denoiser = getattr(active_pipe, "transformer", None) or getattr(active_pipe, "unet", None)
            attached_pipe = self.sculptor._attached_pipe
            attached_denoiser = (
                (getattr(attached_pipe, "transformer", None) or getattr(attached_pipe, "unet", None))
                if attached_pipe is not None
                else None
            )
            if attached_pipe is None or (denoiser is not None and denoiser is not attached_denoiser):
                self.sculptor.attach(active_pipe)

            t_start = time.perf_counter()
            last_step_t = t_start
            step_state = {"count": 0, "stage": req.preview_stage, "step0_done": False}

            emit(
                {
                    "type": "run_start",
                    "run_id": req.run_id,
                    "prompt": display_prompt,
                    "grid": grid,
                    "batch_size": batch_size,
                    "total_steps": steps,
                    "width": width,
                    "height": height,
                    "is_video": is_video,
                    "num_frames": call_kwargs.get("num_frames", int(req.num_frames)),
                    "fps": int(req.fps),
                    "seeds": seeds,
                    "labels": labels,
                    "model_id": self.model_id,
                    "decoder": req.preview_decoder,
                    "stage": req.preview_stage,
                }
            )

            # One-shot forward pre-hook (with kwargs!) on transformer or unet to capture Step 0 initial noise
            hook_handle = None

            def capture_step0(_module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
                if step_state["step0_done"]:
                    return
                step_state["step0_done"] = True
                try:
                    sample = None
                    if args and isinstance(args[0], torch.Tensor):
                        sample = args[0]
                    else:
                        for key in ("hidden_states", "sample", "x"):
                            val = kwargs.get(key)
                            if isinstance(val, torch.Tensor):
                                sample = val
                                break
                    if sample is not None and sample.ndim in (3, 4, 5):
                        init_latents = sample[:batch_size].detach()
                        actual_total = (
                            len(active_pipe.scheduler.timesteps)
                            if getattr(active_pipe.scheduler, "timesteps", None) is not None
                            and len(active_pipe.scheduler.timesteps) > 0
                            else steps
                        )
                        step0_payload: dict[str, Any] = {
                            "type": "step",
                            "run_id": req.run_id,
                            "step": 0,
                            "total_steps": actual_total,
                            "stage": "noise",
                            "decoder": req.preview_decoder,
                            "elapsed_ms": int((time.perf_counter() - t_start) * 1000),
                            "step_ms": 0,
                        }
                        if init_latents.ndim == 5:
                            videos = self._decode_video_preview(
                                active_pipe, init_latents, req.preview_decoder, width, height
                            )
                            step0_payload["is_video"] = True
                            if req.emit_pil:
                                step0_payload["pil_videos"] = videos
                            else:
                                step0_payload["images"] = [
                                    _encode_pil_to_data_url(v[len(v) // 2], "JPEG", 78) for v in videos
                                ]
                        else:
                            pils = self._decode_preview(
                                active_pipe, init_latents, req.preview_decoder, width, height
                            )
                            step0_payload["is_video"] = False
                            if req.emit_pil:
                                step0_payload["pil_images"] = pils
                            else:
                                step0_payload["images"] = [_encode_pil_to_data_url(im, "JPEG", 78) for im in pils]
                        emit(step0_payload)
                except Exception:
                    log_warning("preview failed")

            if denoiser is not None:
                hook_handle = denoiser.register_forward_pre_hook(capture_step0, with_kwargs=True)

            # Universal scheduler.step wrapper: streams EVERY pipeline (including DiTPipeline, PixArt,
            # and Wan 2.x Video DiTs) and computes exact x0 for Flow-Matching DiTs too!
            scheduler = active_pipe.scheduler
            orig_scheduler_step = scheduler.step

            def wrapped_scheduler_step(*s_args: Any, **s_kwargs: Any) -> Any:
                nonlocal last_step_t
                if self._cancel_event.is_set():
                    raise _GenerationCancelled()

                # Extract model_output, timestep, sample for Flow-Matching x0 calculation
                model_output = s_args[0] if len(s_args) > 0 else s_kwargs.get("model_output")
                timestep = s_args[1] if len(s_args) > 1 else s_kwargs.get("timestep")
                sample = s_args[2] if len(s_args) > 2 else s_kwargs.get("sample")

                # Compute exact Flow-Matching x0 = x_t - sigma_t * v before step_index increments
                flow_x0: torch.Tensor | None = None
                pred_type = str(getattr(getattr(scheduler, "config", None), "prediction_type", "")).lower()
                is_flow_sched = "flowmatch" in scheduler.__class__.__name__.lower() or "flow" in pred_type
                if (
                    req.preview_stage == "x0"
                    and is_flow_sched
                    and isinstance(model_output, torch.Tensor)
                    and isinstance(sample, torch.Tensor)
                    and hasattr(scheduler, "sigmas")
                ):
                    try:
                        if getattr(scheduler, "step_index", None) is None and hasattr(scheduler, "_init_step_index"):
                            scheduler._init_step_index(timestep)
                        sig_idx = getattr(scheduler, "step_index", None)
                        if sig_idx is not None and sig_idx < len(scheduler.sigmas):
                            sigma = scheduler.sigmas[sig_idx]
                            flow_x0 = (sample.float() - sigma * model_output.float()).detach()
                    except Exception:
                        flow_x0 = None

                want_tuple = s_kwargs.get("return_dict", True) is False
                call_s_kwargs = dict(s_kwargs)
                call_s_kwargs["return_dict"] = True
                try:
                    out = orig_scheduler_step(*s_args, **call_s_kwargs)
                    prev_sample = out.prev_sample
                    pred_x0 = getattr(out, "pred_original_sample", None)
                    ret_val = (prev_sample,) if want_tuple else out
                except TypeError:
                    out = orig_scheduler_step(*s_args, **s_kwargs)
                    prev_sample = out[0] if isinstance(out, tuple) else out.prev_sample
                    pred_x0 = None if isinstance(out, tuple) else getattr(out, "pred_original_sample", None)
                    ret_val = out

                if self._cancel_event.is_set():
                    raise _GenerationCancelled()

                step_state["count"] += 1
                step_num = step_state["count"]
                ts = getattr(scheduler, "timesteps", None)
                total_actual = len(ts) if ts is not None and len(ts) > 0 else steps

                # Stream intermediate preview for steps 1 .. total_actual - 1
                if step_num < total_actual and isinstance(prev_sample, torch.Tensor):
                    chosen_x0 = pred_x0 if pred_x0 is not None else flow_x0
                    use_x0 = req.preview_stage == "x0" and isinstance(chosen_x0, torch.Tensor)
                    target = (chosen_x0 if use_x0 else prev_sample)[:batch_size].detach()
                    actual_stage = "x0" if use_x0 else "xt"
                    step_state["stage"] = actual_stage

                    try:
                        if target.ndim == 5:
                            videos = self._decode_video_preview(
                                active_pipe, target, req.preview_decoder, width, height
                            )
                            now = time.perf_counter()
                            step_ms = int((now - last_step_t) * 1000)
                            last_step_t = now
                            step_payload: dict[str, Any] = {
                                "type": "step",
                                "run_id": req.run_id,
                                "step": step_num,
                                "total_steps": total_actual,
                                "stage": actual_stage,
                                "decoder": req.preview_decoder,
                                "elapsed_ms": int((now - t_start) * 1000),
                                "step_ms": step_ms,
                                "is_video": True,
                            }
                            if req.emit_pil:
                                step_payload["pil_videos"] = videos
                            else:
                                step_payload["images"] = [
                                    _encode_pil_to_data_url(v[len(v) // 2], "JPEG", 84) for v in videos
                                ]
                            emit(step_payload)
                        else:
                            pils = self._decode_preview(active_pipe, target, req.preview_decoder, width, height)
                            now = time.perf_counter()
                            step_ms = int((now - last_step_t) * 1000)
                            last_step_t = now
                            step_payload = {
                                "type": "step",
                                "run_id": req.run_id,
                                "step": step_num,
                                "total_steps": total_actual,
                                "stage": actual_stage,
                                "decoder": req.preview_decoder,
                                "elapsed_ms": int((now - t_start) * 1000),
                                "step_ms": step_ms,
                                "is_video": False,
                            }
                            if req.emit_pil:
                                step_payload["pil_images"] = pils
                            else:
                                step_payload["images"] = [_encode_pil_to_data_url(im, "JPEG", 84) for im in pils]
                            emit(step_payload)
                    except Exception:
                        log_warning("preview decode failed")

                    if req.step_delay_ms > 0:
                        time.sleep(min(2.0, req.step_delay_ms / 1000.0))

                return ret_val

            scheduler.step = wrapped_scheduler_step

            prev_lora_enabled = self.sculptor.lora_enabled
            prev_dampen_enabled = self.sculptor.dampen_enabled
            if req.bypass_sculptor:
                self.sculptor.lora_enabled = False
                self.sculptor.dampen_enabled = False

            try:
                token_maps: list[dict[str, Any]] | None = None
                if req.capture_spatial_attn and req.prompt.strip():
                    with SpatialAttentionCapture(
                        active_pipe, req.prompt.strip(), batch_size=batch_size
                    ) as spatial_cap:
                        result = active_pipe(**call_kwargs)
                        token_maps = spatial_cap.build_token_maps()
                else:
                    result = active_pipe(**call_kwargs)

                if self._cancel_event.is_set():
                    emit(
                        {
                            "type": "cancelled",
                            "run_id": req.run_id,
                            "elapsed_ms": int((time.perf_counter() - t_start) * 1000),
                        }
                    )
                    return

                now = time.perf_counter()
                step_ms = int((now - last_step_t) * 1000)
                ts = getattr(scheduler, "timesteps", None)
                total_actual = len(ts) if ts is not None and len(ts) > 0 else steps

                has_video_frames = hasattr(result, "frames") and result.frames is not None
                if has_video_frames:
                    final_videos = _normalize_video_frames(result.frames)
                    self._last_run_videos[req.run_id] = final_videos
                    if len(self._last_run_videos) > 3:
                        oldest_vid_key = next(iter(self._last_run_videos))
                        del self._last_run_videos[oldest_vid_key]

                    mid_pils = [v[len(v) // 2] for v in final_videos if v]
                    self._last_run_pil_images[req.run_id] = mid_pils
                    if len(self._last_run_pil_images) > 4:
                        oldest_pil_key = next(iter(self._last_run_pil_images))
                        del self._last_run_pil_images[oldest_pil_key]

                    final_step_payload: dict[str, Any] = {
                        "type": "step",
                        "run_id": req.run_id,
                        "step": total_actual,
                        "total_steps": total_actual,
                        "stage": "final",
                        "decoder": "vae",
                        "elapsed_ms": int((now - t_start) * 1000),
                        "step_ms": step_ms,
                        "is_video": True,
                        "fps": int(req.fps),
                    }
                    if req.emit_pil:
                        final_step_payload["pil_videos"] = final_videos
                    else:
                        png_list: list[bytes] = []
                        final_data_urls: list[str] = []
                        for im in mid_pils:
                            buf = io.BytesIO()
                            im.save(buf, format="PNG")
                            png_list.append(buf.getvalue())
                            final_data_urls.append(_encode_pil_to_data_url(im, "JPEG", 95))
                        self._last_run_images[req.run_id] = png_list
                        if len(self._last_run_images) > 4:
                            oldest_key = next(iter(self._last_run_images))
                            del self._last_run_images[oldest_key]
                        final_step_payload["images"] = final_data_urls
                    emit(final_step_payload)
                else:
                    final_pils: list[Image.Image] = list(result.images)
                    self._last_run_pil_images[req.run_id] = final_pils
                    if len(self._last_run_pil_images) > 4:
                        oldest_pil_key = next(iter(self._last_run_pil_images))
                        del self._last_run_pil_images[oldest_pil_key]

                    final_step_payload = {
                        "type": "step",
                        "run_id": req.run_id,
                        "step": total_actual,
                        "total_steps": total_actual,
                        "stage": "final",
                        "decoder": "vae",
                        "elapsed_ms": int((now - t_start) * 1000),
                        "step_ms": step_ms,
                        "is_video": False,
                    }
                    if req.emit_pil:
                        final_step_payload["pil_images"] = final_pils
                    else:
                        png_list = []
                        final_data_urls = []
                        for im in final_pils:
                            buf = io.BytesIO()
                            im.save(buf, format="PNG")
                            png_list.append(buf.getvalue())
                            final_data_urls.append(_encode_pil_to_data_url(im, "JPEG", 95))
                        self._last_run_images[req.run_id] = png_list
                        if len(self._last_run_images) > 4:
                            oldest_key = next(iter(self._last_run_images))
                            del self._last_run_images[oldest_key]
                        final_step_payload["images"] = final_data_urls
                    emit(final_step_payload)

                complete_payload: dict[str, Any] = {
                    "type": "run_complete",
                    "run_id": req.run_id,
                    "total_steps": total_actual,
                    "elapsed_ms": int((now - t_start) * 1000),
                    "seeds": seeds,
                    "labels": labels,
                    "stage": step_state["stage"],
                    "is_video": has_video_frames,
                    "fps": int(req.fps),
                }
                if token_maps is not None:
                    complete_payload["token_maps"] = token_maps
                emit(complete_payload)
            except _GenerationCancelled:
                emit(
                    {
                        "type": "cancelled",
                        "run_id": req.run_id,
                        "elapsed_ms": int((time.perf_counter() - t_start) * 1000),
                    }
                )
            except Exception as exc:
                emit(
                    {
                        "type": "error",
                        "run_id": req.run_id,
                        "message": str(exc),
                    }
                )
            finally:
                if req.bypass_sculptor:
                    self.sculptor.lora_enabled = prev_lora_enabled
                    self.sculptor.dampen_enabled = prev_dampen_enabled
                if hook_handle is not None:
                    hook_handle.remove()
                scheduler.step = orig_scheduler_step
                self.generating = False
                offload_note = f" [{self.active_offload}]" if self.active_offload != "gpu" else ""
                self.status_message = f"Ready — {self.model_id} ({self.capabilities.get('arch', 'UNet')}{offload_note})"
                emit({"type": "status", "message": self.status_message, "status": self.get_status()})
