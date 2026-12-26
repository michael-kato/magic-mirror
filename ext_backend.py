"""
Optional external-runtime fallback backend for non-native quantized checkpoints
(e.g. Krea 2 int4/convrot, Wan 2.2 FP8, SDXL checkpoints).

Points to an external backend directory only when configured via `MAGIC_MIRROR_EXT_BACKEND`.
"""
from __future__ import annotations

import gc
import importlib
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from backend_contracts import BackendCapabilities, build_backend_capabilities
from device_config import resolve_device_name
from domain_types import ModelFamily, PreviewDecoder, StreamEventType
from forensics_contract import (
    CrossAttnLayerInfo,
    ForensicsCapabilities,
    UnsupportedForensicsCapabilityError,
)
from forensics_diffusers_adapter import (
    align_tokens_to_seq_len,
    discover_cross_attn_layers_from_module,
    extract_raw_vocab_from_encoder,
    extract_tokens_batch_from_tokenizer,
    extract_tokens_from_tokenizer,
)
from logging_utils import log_warning, silence_third_party_loggers, suppress_stdio
from native_runtime.backend import (
    _AsyncFramePresenter,
    classify_local_model,
)
from native_runtime.latent_tables import LATENT_RGB_SDXL as LATENT_RGB_4CH
from native_runtime.torch_primitives import tensor_to_pils, tensor_to_uint8_gpu
from stream_contracts import (
    UNSET,
    StreamDispatchRequest,
    resolve_stream_dispatch_request,
)
from native_runtime.wan_vae import (
    WAN21_LATENT_RGB_16CH,
    WAN21_LATENT_RGB_BIAS,
    latent_to_rgb_uint8_gpu,
)

EXT_BACKEND_ROOT = Path(os.environ.get("MAGIC_MIRROR_EXT_BACKEND", "")).expanduser() if os.environ.get("MAGIC_MIRROR_EXT_BACKEND") else None


def _resolve_ext_pkg() -> tuple[Path | None, str]:
    root = EXT_BACKEND_ROOT
    if root is None or not root.is_dir():
        return None, ""
    for child in sorted(root.iterdir()):
        if child.is_dir() and (child / "sd.py").is_file() and (child / "sample.py").is_file():
            return root, child.name
    return None, ""


def external_backend_available() -> bool:
    root, pkg = _resolve_ext_pkg()
    return root is not None and bool(pkg)


def _ensure_external_imported() -> tuple[Any, Any, Any, Any, Any, Path]:
    root, pkg = _resolve_ext_pkg()
    if root is None or not pkg:
        raise RuntimeError(
            "This checkpoint requires the optional external fallback backend. "
            "Set MAGIC_MIRROR_EXT_BACKEND to your external runtime path, or load a native Cosmos checkpoint."
        )
    root_str = str(root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    with suppress_stdio():
        mm = importlib.import_module(f"{pkg}.model_management")
        sample = importlib.import_module(f"{pkg}.sample")
        samplers = importlib.import_module(f"{pkg}.samplers")
        sd = importlib.import_module(f"{pkg}.sd")
        utils = importlib.import_module(f"{pkg}.utils")
    silence_third_party_loggers()

    headroom_gb = float(os.environ.get("MAGIC_MIRROR_VRAM_HEADROOM_GB", "2.0"))
    if hasattr(mm, "EXTRA_RESERVED_VRAM"):
        mm.EXTRA_RESERVED_VRAM = max(mm.EXTRA_RESERVED_VRAM, int(headroom_gb * 1024**3))

    return sd, sample, samplers, mm, utils, root


def _ext_image_to_uint8_gpu(tensor: torch.Tensor) -> torch.Tensor:
    return tensor_to_uint8_gpu(tensor, layout="nhwc", value_range="zero_one", round_values=True)


def _ext_image_to_pils(tensor: torch.Tensor) -> list[Image.Image]:
    return tensor_to_pils(tensor, layout="nhwc", value_range="zero_one", round_values=True)  # type: ignore[return-value]


_RGB_MAT_CACHE: dict[tuple[str, str, int], tuple[torch.Tensor, torch.Tensor | None]] = {}


def _get_rgb_proj(
    ch: int,
    device: torch.device,
    latent_fmt: Any = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    fmt_name = latent_fmt.__class__.__name__ if latent_fmt is not None else "none"
    key = (str(device), fmt_name, ch)
    cached = _RGB_MAT_CACHE.get(key)
    if cached is not None:
        return cached

    factors = getattr(latent_fmt, "latent_rgb_factors", None) if latent_fmt is not None else None
    bias = getattr(latent_fmt, "latent_rgb_factors_bias", None) if latent_fmt is not None else None

    if factors is not None and len(factors) == ch:
        mat = torch.tensor(factors, device=device, dtype=torch.float32)
        b_vec = (
            torch.tensor(bias, device=device, dtype=torch.float32).view(1, 3, 1, 1)
            if bias is not None and len(bias) == 3
            else None
        )
    elif ch == 16:
        mat = torch.tensor(WAN21_LATENT_RGB_16CH, device=device, dtype=torch.float32)
        b_vec = torch.tensor(WAN21_LATENT_RGB_BIAS, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    elif ch == 4:
        mat = torch.tensor(LATENT_RGB_4CH, device=device, dtype=torch.float32)
        b_vec = None
    else:
        gen = torch.Generator(device="cpu").manual_seed(1337 + ch)
        raw = torch.randn(ch, 3, generator=gen)
        mat = (raw / (raw.norm(dim=0, keepdim=True) + 1e-6) * 0.35).to(device)
        b_vec = None

    _RGB_MAT_CACHE[key] = (mat, b_vec)
    return mat, b_vec


def _latent_rgb_preview_uint8_gpu(
    latents: torch.Tensor,
    width: int,
    height: int,
    latent_fmt: Any = None,
    max_preview_side: int = 256,
) -> torch.Tensor:
    with torch.inference_mode():
        x = latents.detach()
        if x.ndim == 5:
            x = x[:, :, 0]
        if x.ndim != 4:
            count = max(1, x.shape[0]) if x.ndim > 0 else 1
            out = torch.empty((count, max_preview_side, max_preview_side, 3), dtype=torch.uint8)
            out[..., 0] = 20
            out[..., 1] = 20
            out[..., 2] = 28
            return out

        factors = getattr(latent_fmt, "latent_rgb_factors", None) if latent_fmt is not None else None
        has_custom_factors = factors is not None and len(factors) == x.shape[1]
        if x.shape[1] == 16 and not has_custom_factors:
            return latent_to_rgb_uint8_gpu(x, width, height, max_preview_side=max_preview_side)

        x_f = x.float()
        mat, b_vec = _get_rgb_proj(x_f.shape[1], x_f.device, latent_fmt=latent_fmt)
        rgb = torch.einsum("bchw,cd->bdhw", x_f, mat)
        if b_vec is not None:
            rgb = rgb + b_vec
        rgb = ((rgb + 1.0) * 0.5).clamp_(0.0, 1.0)

        scale = min(1.0, float(max_preview_side) / max(1.0, float(max(width, height))))
        pw = max(64, int(round(width * scale)))
        ph = max(64, int(round(height * scale)))
        if rgb.shape[-2] != ph or rgb.shape[-1] != pw:
            rgb = torch.nn.functional.interpolate(rgb, size=(ph, pw), mode="bilinear", align_corners=False)
        return rgb.mul_(255.0).to(torch.uint8).permute(0, 2, 3, 1).contiguous()


def _latent_rgb_preview(
    latents: torch.Tensor,
    width: int,
    height: int,
    latent_fmt: Any = None,
    max_preview_side: int = 256,
) -> list[Image.Image]:
    arr = _latent_rgb_preview_uint8_gpu(
        latents, width, height, latent_fmt=latent_fmt, max_preview_side=max_preview_side
    ).cpu().numpy()
    return [Image.fromarray(f) for f in arr]


class ExternalPipelineFacade:
    """
    Diffusers-compatible facade around a loaded external model_patcher + clip + vae.
    Allows xray.py (Brain X-Ray, Spatial Attention, Negative LoRA, Head Dampening) to inspect
    and sculpt local Cosmos, Krea 2, Wan, and SDXL checkpoints seamlessly.
    """

    def __init__(
        self,
        model_patcher: Any,
        clip: Any,
        vae: Any,
        meta: dict[str, Any],
        text_encoder_path: str | None,
        vae_path: str | None,
        device: str | torch.device | None = None,
    ) -> None:
        self.model_patcher = model_patcher
        self.clip = clip
        self.vae = vae
        self.meta = meta
        self.text_encoder_path = text_encoder_path
        self.vae_path = vae_path
        self.device: torch.device | None = (
            device if isinstance(device, torch.device) else (torch.device(device) if device else None)
        )

        dm = getattr(getattr(model_patcher, "model", None), "diffusion_model", None)
        self.transformer = dm if meta["family"] != ModelFamily.SDXL else None
        self.unet = dm if meta["family"] == ModelFamily.SDXL else None
        self.tokenizer = None
        self.is_video_model: bool = bool(meta.get("modality") == "video" or meta["family"] == "wan")
        self.is_ext_local: bool = True
        self.is_native_local: bool = False

    @property
    def denoiser(self) -> torch.nn.Module | None:
        return self.transformer if self.transformer is not None else self.unet

    def capabilities(self) -> ForensicsCapabilities:
        family = str(self.meta.get("family") or "")
        is_video = bool(self.meta.get("modality") == "video" or family == "wan22_video")
        if family == "wan22_video":
            latent_channels = 48
            latent_downsample = 16
        elif family == "sdxl":
            latent_channels = 4
            latent_downsample = 8
        else:
            latent_channels = 16
            latent_downsample = 8
        has_vocab = bool(
            self.tokenizer is not None
            and hasattr(self.tokenizer, "get_vocab")
            and self.clip is not None
        )
        return ForensicsCapabilities(
            supports_weight_inspection=self.denoiser is not None,
            supports_text_encoding=self.clip is not None,
            supports_vocab_embeddings=has_vocab,
            supports_native_snippets=False,
            supports_concept_batch=False,
            is_video=is_video,
            is_hosted=False,
            latent_channels=latent_channels,
            latent_downsample=latent_downsample,
            backend_name="ExternalPipelineFacade",
        )

    def get_device(self) -> torch.device | None:
        dm = self.denoiser
        if dm is not None:
            p = next(dm.parameters(), None)
            if p is not None:
                return p.device
        return None

    def get_denoiser(self) -> torch.nn.Module | None:
        return self.denoiser

    def discover_cross_attn_layers(
        self, text_dim: int | None = None
    ) -> list[CrossAttnLayerInfo]:
        return discover_cross_attn_layers_from_module(self.denoiser, text_dim=text_dim)

    def extract_tokens(self, text: str) -> tuple[list[str], list[bool]]:
        return extract_tokens_from_tokenizer(self.tokenizer, text)

    def extract_tokens_batch(
        self, texts: list[str]
    ) -> list[tuple[list[str], list[bool]]]:
        return extract_tokens_batch_from_tokenizer(self.tokenizer, texts)

    @torch.inference_mode()
    def encode_text(
        self,
        text: str,
        device: torch.device | str | None = None,
    ) -> tuple[torch.Tensor, list[str], list[bool]]:
        if self.clip is None:
            raise UnsupportedForensicsCapabilityError(
                "text_encoding",
                "ExternalPipelineFacade",
                "ExternalPipelineFacade has no CLIP text encoder loaded.",
            )
        (embeds,) = self.encode_prompt(text, device=device)
        if embeds.ndim == 2:
            embeds = embeds.unsqueeze(0)
        tokens, valid_mask = self.extract_tokens(text)
        tokens, valid_mask = align_tokens_to_seq_len(tokens, valid_mask, embeds.shape[1])
        return embeds.detach(), tokens, valid_mask

    @torch.inference_mode()
    def encode_text_batch(
        self,
        texts: list[str],
        device: torch.device | str | None = None,
        max_batch_size: int = 16,
    ) -> list[tuple[torch.Tensor, list[str], list[bool]]]:
        return [self.encode_text(t, device=device) for t in texts]

    @torch.inference_mode()
    def encode_concepts(
        self,
        words: list[str],
        *,
        device: torch.device | str | None = None,
        max_fallback_words: int | None = None,
        status_cb: Callable[[str], None] | None = None,
    ) -> tuple[list[str], torch.Tensor]:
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
        out: dict[str, torch.Tensor] = {}
        for text in unique_texts:
            emb, _toks, valid_mask = self.encode_text(text, device=device)
            ctx = emb.float().detach().cpu()[0]
            if valid_mask and len(valid_mask) == ctx.shape[0] and any(valid_mask):
                idx = [i for i, ok in enumerate(valid_mask) if ok]
                ctx = ctx[idx]
            out[text] = ctx
        return out

    def extract_raw_vocab_embeddings(
        self, target_dim: int
    ) -> tuple[list[str], torch.Tensor] | None:
        if not self.capabilities().supports_vocab_embeddings:
            return None
        te: Any = None
        csm = getattr(self.clip, "cond_stage_model", None)
        if csm is not None:
            for sub in csm.modules():
                if hasattr(sub, "get_input_embeddings"):
                    te = sub
                    break
        return extract_raw_vocab_from_encoder(te, self.tokenizer, target_dim)

    def render_snippets(
        self,
        items: list[dict[str, Any]],
        *,
        tier: str = "glimpse",
        cancel_event: Any = None,
        on_snippet: Callable[[str, str, Image.Image, int], None] | None = None,
        guard: Any = None,
    ) -> list[tuple[str, str, Image.Image]]:
        raise UnsupportedForensicsCapabilityError(
            "native_snippets",
            "ExternalPipelineFacade",
            "ExternalPipelineFacade does not support native micro-denoise snippet rendering.",
        )

    @torch.inference_mode()
    def encode_prompt(self, prompt: str, device: Any = None, **_kwargs: Any) -> tuple[torch.Tensor]:
        tokens = self.clip.tokenize(prompt)
        cond_list = self.clip.encode_from_tokens_scheduled(tokens)
        cond_tensor = cond_list[0][0]
        if cond_tensor.ndim == 2:
            cond_tensor = cond_tensor.unsqueeze(0)
        dm = self.denoiser
        if self.meta.get("family") == ModelFamily.COSMOS_IMAGE and dm is not None and hasattr(dm, "llm_adapter"):
            adapter = dm.llm_adapter
            try:
                p_dev = next(adapter.parameters()).device
                p_dtype = next(adapter.parameters()).dtype
                c_in = cond_tensor.to(device=p_dev, dtype=p_dtype)
                if hasattr(dm, "preprocess_text_embeds"):
                    cond_tensor = dm.preprocess_text_embeds(c_in)
            except Exception:
                pass
        if device is not None:
            cond_tensor = cond_tensor.to(device)
        return (cond_tensor,)

    def unload(self) -> None:
        try:
            _, _, _, mm, _, _ = _ensure_external_imported()
            mm.unload_all_models()
            mm.soft_empty_cache()
        except Exception:
            pass
        self.model_patcher = None
        self.clip = None
        self.vae = None
        self.transformer = None
        self.unet = None
        gc.collect()
        if getattr(self, "device", None) != torch.device("cpu"):
            cuda_mod = getattr(torch, "cuda", None)
            if cuda_mod is not None:
                is_init = getattr(cuda_mod, "is_initialized", None)
                if (not callable(is_init) or is_init()) and cuda_mod.is_available():
                    cuda_mod.empty_cache()


def _configure_external_runtime_device(mm: Any, target_device: str) -> None:
    """Apply CPU or GPU execution mode to the optional external model_management module."""
    cpu_state_enum = getattr(mm, "CPUState", None)
    vram_state_enum = getattr(mm, "VRAMState", None)
    if target_device == "cpu":
        if cpu_state_enum is not None and hasattr(cpu_state_enum, "CPU"):
            mm.cpu_state = cpu_state_enum.CPU
        if vram_state_enum is not None and hasattr(vram_state_enum, "DISABLED"):
            mm.vram_state = vram_state_enum.DISABLED
        if hasattr(mm, "directml_enabled"):
            mm.directml_enabled = False
    else:
        if (
            cpu_state_enum is not None
            and hasattr(cpu_state_enum, "CPU")
            and hasattr(cpu_state_enum, "GPU")
            and getattr(mm, "cpu_state", None) == cpu_state_enum.CPU
        ):
            mm.cpu_state = cpu_state_enum.GPU


def load_external_local_model(
    model_path: str,
    text_encoder_path: str | None = None,
    vae_path: str | None = None,
    emit: Callable[[dict[str, Any]], None] | None = None,
    device: str | None = None,
) -> tuple[ExternalPipelineFacade, BackendCapabilities]:
    """Load a local .safetensors / .ckpt checkpoint through the optional external backend."""
    target_device = resolve_device_name(device)
    sd, _sample, _cs, mm, utils, root = _ensure_external_imported()
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"Local model not found: {model_path}")

    meta = classify_local_model(path)
    _configure_external_runtime_device(mm, target_device)
    mm.unload_all_models()
    mm.soft_empty_cache()

    try:
        if meta["local_kind"] == "checkpoint":
            if emit:
                emit({"type": StreamEventType.STATUS, "message": f"Loading local checkpoint {path.name}..."})
            with suppress_stdio():
                out = sd.load_checkpoint_guess_config(
                    str(path),
                    output_vae=True,
                    output_clip=True,
                    embedding_directory=str(root / "models" / "embeddings"),
                )
            model_patcher, clip, vae = out[0], out[1], out[2]
            # Match Illustrious / Pony checkpoint training (CLIPSetLastLayer = -2)
            if clip is not None and meta.get("family") == ModelFamily.SDXL and any(
                tok in path.name.lower() for tok in ("illustrious", "pony", "noobai", "wai")
            ):
                if hasattr(clip, "clone") and hasattr(clip, "clip_layer"):
                    clip = clip.clone()
                    clip.clip_layer(-2)
            te_used = "(built-in checkpoint CLIP)"
            vae_used = "(built-in checkpoint VAE)"
        else:
            te_path = text_encoder_path or meta.get("default_text_encoder")
            v_path = vae_path or meta.get("default_vae")
            if not te_path or not Path(te_path).is_file():
                raise FileNotFoundError(f"Text encoder required for {path.name} not found.")
            if not v_path or not Path(v_path).is_file():
                raise FileNotFoundError(f"VAE required for {path.name} not found.")

            if emit:
                emit({"type": StreamEventType.STATUS, "message": f"Loading diffusion model {path.name}..."})
            with suppress_stdio():
                model_patcher = sd.load_diffusion_model(str(path))

            if emit:
                emit({"type": StreamEventType.STATUS, "message": f"Loading text encoder {Path(te_path).name}..."})
            clip_type_name = meta.get("clip_type", "STABLE_DIFFUSION")
            clip_type_enum = getattr(sd.CLIPType, clip_type_name, sd.CLIPType.STABLE_DIFFUSION)
            with suppress_stdio():
                clip = sd.load_clip(
                    ckpt_paths=[str(te_path)],
                    embedding_directory=str(root / "models" / "embeddings"),
                    clip_type=clip_type_enum,
                )

            if emit:
                emit({"type": StreamEventType.STATUS, "message": f"Loading VAE {Path(v_path).name}..."})
            with suppress_stdio():
                vae_sd = utils.load_torch_file(str(v_path))
                vae = sd.VAE(sd=vae_sd)
            te_used = str(te_path)
            vae_used = str(v_path)
    except (RuntimeError, AssertionError, NotImplementedError) as exc:
        if target_device == "cpu":
            msg_low = str(exc).lower()
            if any(tok in msg_low for tok in ("cuda", "gpu", "rocm", "hip", "fp8", "int4", "triton", "bnb")):
                raise RuntimeError(
                    f"Checkpoint '{path.name}' requires a GPU and cannot be loaded in CPU mode. "
                    f"Switch to GPU mode or choose a CPU-compatible checkpoint. ({exc})"
                ) from exc
        raise

    facade = ExternalPipelineFacade(model_patcher, clip, vae, meta, te_used, vae_used, device=target_device)

    latent_fmt = getattr(model_patcher.model, "latent_format", None)
    latent_ch = int(getattr(latent_fmt, "latent_channels", 16 if meta["family"] in (ModelFamily.COSMOS_IMAGE, ModelFamily.KREA2, ModelFamily.WAN) else 4))
    is_5d_latent = meta["family"] in (ModelFamily.COSMOS_IMAGE, ModelFamily.WAN) and hasattr(latent_fmt, "latent_dimensions") and getattr(latent_fmt, "latent_dimensions", 2) == 3

    caps: BackendCapabilities = build_backend_capabilities(
        pipeline_class=f"ExternalLocal({meta.get('arch', meta['family'])})",
        is_dit=meta["family"] != ModelFamily.SDXL,
        is_video=bool(meta.get("modality") == "video" or meta["family"] == ModelFamily.WAN),
        is_local=True,
        cpu_decode_default=target_device == "cpu",
        is_5d_latent=is_5d_latent,
        arch=meta.get("arch", meta["family"]),
        family=meta["family"],
        latent_channels=latent_ch,
        scheduler_class="ExternalSampler",
        is_flow_match=meta["family"] in (ModelFamily.COSMOS_IMAGE, ModelFamily.KREA2, ModelFamily.WAN),
        supports_prompt=True,
        supports_negative_prompt=True,
        supports_class_labels=False,
        supports_image=True,
        native_image=True,
        supports_mask=True,
        native_mask=True,
        supports_control_image=False,
        supports_strength=True,
        supports_guidance_scale=True,
        supports_size=True,
        supports_weight_inspection=True,
        supports_sculpt=True,
        default_size=meta.get("default_size", 768),
        default_frames=meta.get("default_frames", 17),
        default_fps=meta.get("default_fps", 16),
        text_encoder_path=te_used,
        vae_path=vae_used,
        class_count=0,
        class_examples=[],
        call_params=["prompt", "negative_prompt", "width", "height", "steps", "guidance_scale", "strength", "image", "mask_image"],
    )
    return facade, caps


def _map_external_sampler(scheduler_name: str, family: str) -> tuple[str, str]:
    if scheduler_name == "euler_a":
        return "euler_ancestral", "simple" if family in (ModelFamily.COSMOS_IMAGE, ModelFamily.KREA2, ModelFamily.WAN) else "karras"
    if scheduler_name == "er_sde":
        return "er_sde", "simple"
    if scheduler_name == "dpmpp_2m":
        return "dpmpp_2m", "karras"
    if scheduler_name == "ddim":
        return "ddim", "ddim_uniform"
    return "euler", "simple"


def run_external_stream(
    facade: ExternalPipelineFacade | StreamDispatchRequest = UNSET,
    caps: dict[str, Any] = UNSET,
    req: Any = UNSET,
    prompts: list[str] = UNSET,
    labels: list[str] = UNSET,
    seeds: list[int] = UNSET,
    width: int = UNSET,
    height: int = UNSET,
    input_pil: Image.Image | None = UNSET,
    mask_pil: Image.Image | None = UNSET,
    cancel_event: Any = UNSET,
    emit: Callable[[dict[str, Any]], None] = UNSET,
    *,
    request: StreamDispatchRequest | None = None,
    guard: Any = None,
) -> tuple[list[Image.Image], int]:
    """Execute external-backend sampling at native target resolution with full CFG and live step previews."""
    dispatch = resolve_stream_dispatch_request(
        "run_external_stream",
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

    _sd, sample, cs, mm, _utils, _root = _ensure_external_imported()

    model_patcher = facade.model_patcher
    clip = facade.clip
    vae = facade.vae
    family = facade.meta["family"]
    batch_size = len(seeds)
    steps = max(1, min(80, int(req.steps)))
    cfg = float(req.guidance_scale)
    latent_ch = int(caps.get("latent_channels", 16))
    latent_fmt = getattr(model_patcher.model, "latent_format", None)
    raw_downscale = getattr(vae, "downscale_ratio", 8) or 8
    if callable(raw_downscale):
        raw_downscale = raw_downscale()
    downscale = int(raw_downscale[-1]) if isinstance(raw_downscale, (tuple, list)) else int(raw_downscale)

    width = max(16, (int(width) // 16) * 16)
    height = max(16, (int(height) // 16) * 16)

    use_half_step = bool(getattr(req, "half_step_cfg", True))
    capture_spatial_attn = bool(getattr(req, "capture_spatial_attn", False))

    t_start = time.perf_counter()
    last_emit_t = t_start
    state: dict[str, Any] = {
        "global_step": 0,
        "call_idx": 0,
        "stage_tag": "",
        "cur_x": None,
        "cur_sigma": None,
        "cur_w": width,
        "cur_h": height,
    }

    def _encode_cond(text: str) -> list[Any]:
        toks = clip.tokenize(text)
        return clip.encode_from_tokens_scheduled(toks)

    if len(set(prompts)) == 1:
        positive = _encode_cond(prompts[0])
    else:
        cond_tensors = []
        extra_dict: dict[str, Any] = {}
        max_len = 0
        raw_conds = [_encode_cond(p) for p in prompts]
        for rc in raw_conds:
            max_len = max(max_len, rc[0][0].shape[1])
        for rc in raw_conds:
            t = rc[0][0]
            if t.shape[1] < max_len:
                pad = torch.zeros((t.shape[0], max_len - t.shape[1], t.shape[2]), dtype=t.dtype, device=t.device)
                t = torch.cat([t, pad], dim=1)
            cond_tensors.append(t)
            if not extra_dict and len(rc[0]) > 1:
                extra_dict = dict(rc[0][1])
        positive = [[torch.cat(cond_tensors, dim=0), extra_dict]]

    negative = _encode_cond(req.negative_prompt.strip())

    presenter: _AsyncFramePresenter | None = None

    def _emit_preview_tensor(
        x_tensor: torch.Tensor,
        step_num: float,
        stage_label: str,
        dec_override: str | None = None,
    ) -> None:
        nonlocal last_emit_t
        if cancel_event.is_set() or presenter is None:
            return
        try:
            cw, ch = state["cur_w"], state["cur_h"]
            if dec_override == PreviewDecoder.VAE or (dec_override is None and req.preview_decoder == PreviewDecoder.VAE and stage_label in ("x0", "xt")):
                with torch.inference_mode():
                    z = x_tensor.detach()
                    if latent_fmt is not None and hasattr(latent_fmt, "process_out"):
                        z = latent_fmt.process_out(z)
                    dec = vae.decode(z)
                    u8_gpu, dec_used = _ext_image_to_uint8_gpu(dec), PreviewDecoder.VAE
            else:
                u8_gpu = _latent_rgb_preview_uint8_gpu(x_tensor, cw, ch, latent_fmt=latent_fmt, max_preview_side=256)
                dec_used = PreviewDecoder.LATENT_RGB
            now = time.perf_counter()
            step_ms = int((now - last_emit_t) * 1000)
            last_emit_t = now
            ev: dict[str, Any] = {
                "type": StreamEventType.STEP,
                "run_id": req.run_id,
                "step": step_num,
                "total_steps": steps,
                "stage": stage_label,
                "decoder": dec_used,
                "elapsed_ms": int((now - t_start) * 1000),
                "step_ms": step_ms,
                "is_video": False,
            }
            presenter.submit_gpu_uint8(u8_gpu, ev)
        except Exception:
            log_warning("preview decode failed")

    work_patcher = model_patcher.clone()

    def _custom_calc_cond_batch(args: dict[str, Any]) -> list[torch.Tensor | None]:
        if cancel_event.is_set():
            raise mm.InterruptProcessingException()

        model = args["model"]
        conds = args["conds"]
        x_in = args["input"]
        sigma = args["sigma"]
        m_opts = args["model_options"]

        cond_pos = conds[0]
        cond_neg = conds[1] if len(conds) > 1 else None

        state["call_idx"] += 1
        state["cur_x"] = x_in.detach()
        state["cur_sigma"] = sigma

        allow_cfg = cfg > 1.01 and cond_neg is not None

        if not allow_cfg:
            out = cs.calc_cond_batch(model, [cond_pos], x_in, sigma, m_opts)
            return [out[0], out[0]]

        if not use_half_step:
            if capture_spatial_attn:
                # SpatialAttentionCapture slices the trailing batch_size items from CFG-doubled batches
                out = cs.calc_cond_batch(model, [cond_neg, cond_pos], x_in, sigma, m_opts)
                return [out[1], out[0]]
            out = cs.calc_cond_batch(model, [cond_pos, cond_neg], x_in, sigma, m_opts)
            return [out[0], out[1]]

        out_pos = cs.calc_cond_batch(model, [cond_pos], x_in, sigma, m_opts)[0]

        if isinstance(out_pos, torch.Tensor) and state["global_step"] < steps:
            _emit_preview_tensor(out_pos, state["global_step"] + 0.5, "cfg½", dec_override=PreviewDecoder.LATENT_RGB)

        if cancel_event.is_set():
            raise mm.InterruptProcessingException()

        out_neg = cs.calc_cond_batch(model, [cond_neg], x_in, sigma, m_opts)[0]
        return [out_pos, out_neg]

    def _custom_cfg(args: dict[str, Any]) -> torch.Tensor:
        cond_pred = args["cond"]
        uncond_pred = args["uncond"]
        scale = args["cond_scale"]
        if uncond_pred is None or uncond_pred is cond_pred:
            return cond_pred
        return uncond_pred + (cond_pred - uncond_pred) * scale

    work_patcher.model_options = work_patcher.model_options.copy()
    work_patcher.model_options["sampler_calc_cond_batch_function"] = _custom_calc_cond_batch
    work_patcher.model_options["sampler_cfg_function"] = _custom_cfg

    sampler_name, ext_sched = _map_external_sampler(req.scheduler, family)
    is_5d = bool(caps.get("is_5d_latent", False)) or (
        getattr(vae, "latent_dim", 2) == 3 and family in (ModelFamily.COSMOS_IMAGE, ModelFamily.WAN)
    )

    def _make_noise(shape: tuple[int, ...], dtype: torch.dtype, offset: int = 0) -> torch.Tensor:
        slices = []
        for s in seeds:
            gen = torch.Generator(device="cpu").manual_seed(int(s) + offset)
            slices.append(torch.randn((1, *shape[1:]), dtype=dtype, generator=gen))
        return torch.cat(slices, dim=0)

    def _make_empty_latent(sw: int, sh: int) -> torch.Tensor:
        if is_5d:
            return torch.zeros([batch_size, latent_ch, 1, sh // downscale, sw // downscale])
        return torch.zeros([batch_size, latent_ch, sh // downscale, sw // downscale])

    noise_mask = None

    if input_pil is not None:
        arr = np.asarray(input_pil.resize((width, height), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
        img_t = torch.from_numpy(arr)[None, ...]
        enc = vae.encode(img_t)
        base_latent = enc.repeat(batch_size, *([1] * (enc.ndim - 1)))
        denoise = max(0.05, min(1.0, float(req.strength)))
        if mask_pil is not None:
            m_arr = np.asarray(mask_pil.resize((width, height), Image.Resampling.NEAREST), dtype=np.float32) / 255.0
            noise_mask = torch.from_numpy(m_arr)[None, ...].repeat(batch_size, 1, 1)
    else:
        base_latent = None
        denoise = 1.0

    state["cur_w"], state["cur_h"] = width, height
    latent_in = base_latent if base_latent is not None else _make_empty_latent(width, height)
    init_noise = _make_noise(latent_in.shape, torch.float32, offset=0)

    def _cb(step: int, x0_denoised: torch.Tensor, x_t: torch.Tensor, _tot: int) -> None:
        if cancel_event.is_set():
            raise mm.InterruptProcessingException()
        g_step = step + 1
        state["global_step"] = g_step
        if g_step >= steps:
            return
        use_x0 = req.preview_stage == "x0" and isinstance(x0_denoised, torch.Tensor)
        target = x0_denoised if use_x0 else x_t
        _emit_preview_tensor(target, g_step, "x0" if use_x0 else "xt")
        if req.step_delay_ms > 0:
            time.sleep(min(2.0, req.step_delay_ms / 1000.0))

    presenter = _AsyncFramePresenter(emit)
    try:
        _emit_preview_tensor(init_noise, 0, "noise", dec_override=PreviewDecoder.LATENT_RGB)
        with suppress_stdio():
            samples = sample.sample(
                work_patcher,
                init_noise.to(dtype=latent_in.dtype),
                steps,
                cfg,
                sampler_name,
                ext_sched,
                positive,
                negative,
                latent_in,
                denoise=denoise,
                disable_noise=False,
                force_full_denoise=True,
                noise_mask=noise_mask,
                callback=_cb,
                disable_pbar=True,
                seed=int(seeds[0]),
            )
    finally:
        presenter.flush()

    if cancel_event.is_set():
        raise mm.InterruptProcessingException()

    assert samples is not None
    with torch.inference_mode():
        final_dec = vae.decode(samples)
    final_pils = _ext_image_to_pils(final_dec)
    return final_pils, steps
