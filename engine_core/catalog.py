"""Static model catalog presets, style lenses, latent RGB projections, and generation request schema."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

CATALOG_MODEL_PRESETS: list[dict[str, Any]] = [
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

# Backward-compatible alias for external callers; prefer CATALOG_MODEL_PRESETS.
MODEL_PRESETS = CATALOG_MODEL_PRESETS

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
    input_image_pil: Any = None  # Direct PIL image for desktop GUI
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
    preview_decoder: str = "taesd"  # "taesd" | "latent_rgb" | "vae" | "tiny_cpu"
    preview_stage: str = "x0"  # "x0" (predicted clean) | "xt" (noisy latent)
    scheduler: str = "default"
    variation_mode: str = "seeds"  # "seeds" | "lenses"
    model_id: str | None = None
    text_encoder_path: str | None = None
    vae_path: str | None = None
    offload_mode: str = "auto"  # "auto" | "gpu" | "model_cpu" | "sequential_cpu"
    step_delay_ms: int = 0
    capture_spatial_attn: bool = False  # Capture DAAM-style spatial token attention maps
    bypass_sculptor: bool = False  # Temporarily disable NegativeLoRASculptor for A/B comparison
    extra_kwargs: dict[str, Any] = field(default_factory=dict)
    half_step_cfg: bool = True
    teacache: bool = False
    liteca_mode: str = "balanced"  # "off" | "balanced" | "fast" (only active when teacache=True)
    crisp_stages: bool = True
    allow_online: bool = False
