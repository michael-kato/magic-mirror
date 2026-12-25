"""
Optional external-runtime fallback backend for non-native quantized checkpoints
(e.g. Krea 2 int4/convrot, Wan 2.2 FP8, SDXL checkpoints).

Points to an external backend directory only when configured via `MAGIC_MIRROR_EXT_BACKEND`.
"""
from __future__ import annotations

import gc
import importlib
import math
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from logging_utils import configure_logging, log_warning, suppress_stdio
from native_runtime.backend import (
    LOCAL_MODEL_DIRS,
    LOCAL_TEXT_ENCODER_DIRS,
    LOCAL_VAE_DIRS,
    classify_local_model,
)

EXT_BACKEND_ROOT = Path(os.environ.get("MAGIC_MIRROR_EXT_BACKEND", "")).expanduser() if os.environ.get("MAGIC_MIRROR_EXT_BACKEND") else None

WAN21_LATENT_RGB_16CH = (
    (-0.1299, -0.1692, 0.2932),
    (0.0671, 0.0406, 0.0442),
    (0.3568, 0.2548, 0.1747),
    (0.0372, 0.2344, 0.1420),
    (0.0313, 0.0189, -0.0328),
    (0.0296, -0.0956, -0.0665),
    (-0.3477, -0.4059, -0.2925),
    (0.0166, 0.1902, 0.1975),
    (-0.0412, 0.0267, -0.1364),
    (-0.1293, 0.0740, 0.1636),
    (0.0680, 0.3019, 0.1128),
    (0.0032, 0.0581, 0.0639),
    (-0.1251, 0.0927, 0.1699),
    (0.0060, -0.0633, 0.0005),
    (0.3477, 0.2275, 0.2950),
    (0.1984, 0.0913, 0.1861),
)
WAN21_LATENT_RGB_BIAS = (-0.1835, -0.0868, -0.3360)

LATENT_RGB_4CH = (
    (0.3448, 0.4168, 0.4395),
    (-0.1953, -0.0290, 0.0250),
    (0.1074, 0.0886, -0.0163),
    (-0.3730, -0.2499, -0.2088),
)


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
    configure_logging()

    headroom_gb = float(os.environ.get("MAGIC_MIRROR_VRAM_HEADROOM_GB", "2.0"))
    if hasattr(mm, "EXTRA_RESERVED_VRAM"):
        mm.EXTRA_RESERVED_VRAM = max(mm.EXTRA_RESERVED_VRAM, int(headroom_gb * 1024**3))

    return sd, sample, samplers, mm, utils, root


def _ext_image_to_pils(tensor: torch.Tensor) -> list[Image.Image]:
    t = tensor.detach().float().clamp(0.0, 1.0)
    if t.ndim == 5:
        t = t[:, 0]
    arr = t.mul(255.0).round().to(torch.uint8).cpu().numpy()
    if arr.ndim == 3:
        arr = arr[None, ...]
    return [Image.fromarray(frame[..., :3]) for frame in arr]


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


def _latent_rgb_preview(
    latents: torch.Tensor,
    width: int,
    height: int,
    latent_fmt: Any = None,
    max_preview_side: int = 256,
) -> list[Image.Image]:
    x = latents.detach()
    if x.ndim == 5:
        x = x[:, :, 0]
    if x.ndim != 4:
        return [Image.new("RGB", (max_preview_side, max_preview_side), (20, 20, 28)) for _ in range(max(1, x.shape[0]))]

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
    arr = rgb.mul_(255.0).to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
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
    ) -> None:
        self.model_patcher = model_patcher
        self.clip = clip
        self.vae = vae
        self.meta = meta
        self.text_encoder_path = text_encoder_path
        self.vae_path = vae_path

        dm = getattr(getattr(model_patcher, "model", None), "diffusion_model", None)
        self.transformer = dm if meta["family"] != "sdxl" else None
        self.unet = dm if meta["family"] == "sdxl" else None
        self.tokenizer = None

    @property
    def denoiser(self) -> torch.nn.Module | None:
        return self.transformer if self.transformer is not None else self.unet

    @torch.inference_mode()
    def encode_prompt(self, prompt: str, device: Any = None, **_kwargs: Any) -> tuple[torch.Tensor]:
        tokens = self.clip.tokenize(prompt)
        cond_list = self.clip.encode_from_tokens_scheduled(tokens)
        cond_tensor = cond_list[0][0]
        if cond_tensor.ndim == 2:
            cond_tensor = cond_tensor.unsqueeze(0)
        dm = self.denoiser
        if self.meta.get("family") == "cosmos_image" and dm is not None and hasattr(dm, "llm_adapter"):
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
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def load_external_local_model(
    model_path: str,
    text_encoder_path: str | None = None,
    vae_path: str | None = None,
    emit: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[ExternalPipelineFacade, dict[str, Any]]:
    """Load a local .safetensors / .ckpt checkpoint through the optional external backend."""
    sd, _sample, _cs, mm, utils, root = _ensure_external_imported()
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"Local model not found: {model_path}")

    meta = classify_local_model(path)
    mm.unload_all_models()
    mm.soft_empty_cache()

    if meta["local_kind"] == "checkpoint":
        if emit:
            emit({"type": "status", "message": f"Loading local checkpoint {path.name}..."})
        with suppress_stdio():
            out = sd.load_checkpoint_guess_config(
                str(path),
                output_vae=True,
                output_clip=True,
                embedding_directory=str(root / "models" / "embeddings"),
            )
        model_patcher, clip, vae = out[0], out[1], out[2]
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
            emit({"type": "status", "message": f"Loading diffusion model {path.name}..."})
        with suppress_stdio():
            model_patcher = sd.load_diffusion_model(str(path))

        if emit:
            emit({"type": "status", "message": f"Loading text encoder {Path(te_path).name}..."})
        clip_type_name = meta.get("clip_type", "STABLE_DIFFUSION")
        clip_type_enum = getattr(sd.CLIPType, clip_type_name, sd.CLIPType.STABLE_DIFFUSION)
        with suppress_stdio():
            clip = sd.load_clip(
                ckpt_paths=[str(te_path)],
                embedding_directory=str(root / "models" / "embeddings"),
                clip_type=clip_type_enum,
            )

        if emit:
            emit({"type": "status", "message": f"Loading VAE {Path(v_path).name}..."})
        with suppress_stdio():
            vae_sd = utils.load_torch_file(str(v_path))
            vae = sd.VAE(sd=vae_sd)
        te_used = str(te_path)
        vae_used = str(v_path)

    facade = ExternalPipelineFacade(model_patcher, clip, vae, meta, te_used, vae_used)

    latent_fmt = getattr(model_patcher.model, "latent_format", None)
    latent_ch = int(getattr(latent_fmt, "latent_channels", 16 if meta["family"] in ("cosmos_image", "krea2", "wan") else 4))
    is_5d_latent = meta["family"] in ("cosmos_image", "wan") and hasattr(latent_fmt, "latent_dimensions") and getattr(latent_fmt, "latent_dimensions", 2) == 3

    caps = {
        "pipeline_class": f"ExternalLocal({meta.get('arch', meta['family'])})",
        "is_dit": meta["family"] != "sdxl",
        "is_video": meta["family"] == "wan",
        "is_local": True,
        "is_5d_latent": is_5d_latent,
        "arch": meta.get("arch", meta["family"]),
        "family": meta["family"],
        "latent_channels": latent_ch,
        "scheduler_class": "ExternalSampler",
        "is_flow_match": meta["family"] in ("cosmos_image", "krea2", "wan"),
        "supports_prompt": True,
        "supports_negative_prompt": True,
        "supports_class_labels": False,
        "supports_image": True,
        "native_image": True,
        "supports_mask": True,
        "native_mask": True,
        "supports_control_image": False,
        "supports_strength": True,
        "supports_guidance_scale": True,
        "supports_size": True,
        "default_size": meta.get("default_size", 768),
        "default_frames": meta.get("default_frames", 17),
        "default_fps": meta.get("default_fps", 16),
        "text_encoder_path": te_used,
        "vae_path": vae_used,
        "class_count": 0,
        "class_examples": [],
        "call_params": ["prompt", "negative_prompt", "width", "height", "steps", "guidance_scale", "strength", "image", "mask_image"],
    }
    return facade, caps


def _map_external_sampler(scheduler_name: str, family: str) -> tuple[str, str]:
    if scheduler_name == "euler_a":
        return "euler_ancestral", "simple" if family in ("cosmos_image", "krea2", "wan") else "karras"
    if scheduler_name == "er_sde":
        return "er_sde", "simple"
    if scheduler_name == "dpmpp_2m":
        return "dpmpp_2m", "karras"
    if scheduler_name == "ddim":
        return "ddim", "ddim_uniform"
    return "euler", "simple"


def _build_progressive_stages(width: int, height: int, total_steps: int) -> list[tuple[int, int, int, int]]:
    max_side = max(width, height)
    if total_steps < 6 or max_side < 512:
        return [(width, height, 0, total_steps)]

    def _snap(val: float) -> int:
        return max(256, (int(round(val)) // 32) * 32)

    aspect = height / max(1.0, float(width))
    if max_side <= 576:
        raw_sizes = [(_snap(width * 0.5), _snap(width * 0.5 * aspect)), (width, height)]
        fracs = [0.42, 0.58]
    elif max_side <= 832:
        raw_sizes = [
            (_snap(256 if width >= height else 256 / aspect), _snap(256 * aspect if width >= height else 256)),
            (_snap(width * 0.67), _snap(height * 0.67)),
            (width, height),
        ]
        fracs = [0.30, 0.35, 0.35]
    else:
        raw_sizes = [
            (_snap(320 if width >= height else 320 / aspect), _snap(320 * aspect if width >= height else 320)),
            (_snap(width * 0.62), _snap(height * 0.62)),
            (width, height),
        ]
        fracs = [0.25, 0.35, 0.40]

    unique_sizes: list[tuple[int, int]] = []
    unique_fracs: list[float] = []
    for sz, fr in zip(raw_sizes, fracs):
        if unique_sizes and unique_sizes[-1] == sz:
            unique_fracs[-1] += fr
        else:
            unique_sizes.append(sz)
            unique_fracs.append(fr)

    if len(unique_sizes) == 1:
        return [(width, height, 0, total_steps)]

    total_f = sum(unique_fracs)
    stages: list[tuple[int, int, int, int]] = []
    cur = 0
    for i, (sz, fr) in enumerate(zip(unique_sizes, unique_fracs)):
        if i == len(unique_sizes) - 1:
            end = total_steps
        else:
            n_st = max(2, int(round(total_steps * (fr / total_f))))
            end = min(total_steps - (len(unique_sizes) - 1 - i) * 2, cur + n_st)
        if end > cur:
            stages.append((sz[0], sz[1], cur, end))
            cur = end
    return stages if stages else [(width, height, 0, total_steps)]


def run_external_stream(
    facade: ExternalPipelineFacade,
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
    encode_data_url_fn: Callable[[Image.Image, str, int], str],
) -> tuple[list[Image.Image], int]:
    """Execute external-backend sampling with progressive coarse-to-fine and live step previews."""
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
    model_sampling = getattr(model_patcher.model, "model_sampling", None)
    raw_downscale = getattr(vae, "downscale_ratio", 8) or 8
    if callable(raw_downscale):
        raw_downscale = raw_downscale()
    downscale = int(raw_downscale[-1]) if isinstance(raw_downscale, (tuple, list)) else int(raw_downscale)

    width = max(256, (width // 16) * 16)
    height = max(256, (height // 16) * 16)

    use_progressive = bool(getattr(req, "progressive", False)) and input_pil is None and mask_pil is None
    cfg_cutoff = max(0.0, min(1.0, float(getattr(req, "cfg_cutoff", 1.0))))
    use_half_step = bool(getattr(req, "half_step_cfg", True))

    t_start = time.perf_counter()
    last_emit_t = t_start
    state: dict[str, Any] = {
        "global_step": 0,
        "call_idx": 0,
        "stage_tag": "",
        "in_cond_pass": False,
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

    def _emit_preview_tensor(
        x_tensor: torch.Tensor,
        step_num: float,
        stage_label: str,
        dec_override: str | None = None,
    ) -> None:
        nonlocal last_emit_t
        if cancel_event.is_set():
            return
        try:
            cw, ch = state["cur_w"], state["cur_h"]
            if dec_override == "vae" or (dec_override is None and req.preview_decoder == "vae" and stage_label in ("x0", "xt")):
                with torch.inference_mode():
                    z = x_tensor.detach()
                    if latent_fmt is not None and hasattr(latent_fmt, "process_out"):
                        z = latent_fmt.process_out(z)
                    dec = vae.decode(z)
                    pils, dec_used = _ext_image_to_pils(dec), "vae"
            else:
                pils = _latent_rgb_preview(x_tensor, cw, ch, latent_fmt=latent_fmt, max_preview_side=256)
                dec_used = "latent_rgb"
            now = time.perf_counter()
            step_ms = int((now - last_emit_t) * 1000)
            last_emit_t = now
            ev: dict[str, Any] = {
                "type": "step",
                "run_id": req.run_id,
                "step": step_num,
                "total_steps": steps,
                "stage": stage_label,
                "decoder": dec_used,
                "elapsed_ms": int((now - t_start) * 1000),
                "step_ms": step_ms,
                "is_video": False,
            }
            if req.emit_pil:
                ev["pil_images"] = pils
            else:
                ev["images"] = [encode_data_url_fn(im, "JPEG", 84) for im in pils]
            emit(ev)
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

        cutoff_step = int(math.ceil(steps * cfg_cutoff))
        allow_cfg = cfg > 1.01 and cond_neg is not None and state["global_step"] < cutoff_step

        if not allow_cfg:
            state["in_cond_pass"] = True
            try:
                out = cs.calc_cond_batch(model, [cond_pos], x_in, sigma, m_opts)
            finally:
                state["in_cond_pass"] = False
            return [out[0], out[0]]

        state["in_cond_pass"] = True
        try:
            out_pos = cs.calc_cond_batch(model, [cond_pos], x_in, sigma, m_opts)[0]
        finally:
            state["in_cond_pass"] = False

        if use_half_step and isinstance(out_pos, torch.Tensor) and state["global_step"] < steps:
            tag = f"{state['stage_tag']}·½" if state["stage_tag"] else "cfg½"
            _emit_preview_tensor(out_pos, state["global_step"] + 0.5, tag, dec_override="latent_rgb")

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
        getattr(vae, "latent_dim", 2) == 3 and family in ("cosmos_image", "wan")
    )

    stages = _build_progressive_stages(width, height, steps) if use_progressive else [(width, height, 0, steps)]

    full_sigmas = None
    if len(stages) > 1 and model_sampling is not None:
        try:
            full_sigmas = cs.calculate_sigmas(model_sampling, ext_sched, steps)
        except Exception:
            full_sigmas = None
            stages = [(width, height, 0, steps)]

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

    samples: torch.Tensor | None = None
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

    st0_w, st0_h, _, _ = stages[0]
    state["cur_w"], state["cur_h"] = st0_w, st0_h
    init_noise = _make_noise((base_latent if base_latent is not None else _make_empty_latent(st0_w, st0_h)).shape, torch.float32, offset=0)
    _emit_preview_tensor(init_noise, 0, "noise", dec_override="latent_rgb")

    for si, (sw, sh, s0, s1) in enumerate(stages):
        if cancel_event.is_set():
            raise mm.InterruptProcessingException()

        is_last = si == len(stages) - 1
        state["cur_w"], state["cur_h"] = sw, sh
        state["stage_tag"] = f"{sw}p" if len(stages) > 1 else ""

        if si == 0:
            latent_stage = base_latent if base_latent is not None else _make_empty_latent(sw, sh)
            noise_stage = init_noise.to(dtype=latent_stage.dtype)
        else:
            if isinstance(state.get("last_x0"), torch.Tensor):
                prev_lat = state["last_x0"]
                if latent_fmt is not None and hasattr(latent_fmt, "process_out"):
                    prev_lat = latent_fmt.process_out(prev_lat)
            else:
                prev_lat = samples
            assert prev_lat is not None
            tgt_h, tgt_w = sh // downscale, sw // downscale
            if prev_lat.ndim == 5:
                s_2d = prev_lat[:, :, 0]
                up_2d = torch.nn.functional.interpolate(s_2d.float(), size=(tgt_h, tgt_w), mode="bilinear", align_corners=False)
                latent_stage = up_2d.unsqueeze(2).to(dtype=prev_lat.dtype)
            else:
                latent_stage = torch.nn.functional.interpolate(
                    prev_lat.float(), size=(tgt_h, tgt_w), mode="bilinear", align_corners=False
                ).to(dtype=prev_lat.dtype)
            noise_stage = _make_noise(latent_stage.shape, latent_stage.dtype, offset=1000 * (si + 1))

        stage_steps = max(1, s1 - s0)
        stage_sigmas = full_sigmas[s0 : s1 + 1] if (full_sigmas is not None and len(stages) > 1) else None

        def _make_cb(step_offset: int, st_tag: str):
            def _cb(step: int, x0_denoised: torch.Tensor, x_t: torch.Tensor, _tot: int) -> None:
                if cancel_event.is_set():
                    raise mm.InterruptProcessingException()
                if isinstance(x0_denoised, torch.Tensor):
                    state["last_x0"] = x0_denoised.detach()
                g_step = step_offset + step + 1
                state["global_step"] = g_step
                if is_last and g_step >= steps:
                    return
                use_x0 = req.preview_stage == "x0" and isinstance(x0_denoised, torch.Tensor)
                target = x0_denoised if use_x0 else x_t
                lbl = f"{st_tag}" if st_tag else ("x0" if use_x0 else "xt")
                _emit_preview_tensor(target, g_step, lbl)
                if req.step_delay_ms > 0:
                    time.sleep(min(2.0, req.step_delay_ms / 1000.0))
            return _cb

        with suppress_stdio():
            samples = sample.sample(
                work_patcher,
                noise_stage,
                stage_steps if stage_sigmas is None else steps,
                cfg,
                sampler_name,
                ext_sched,
                positive,
                negative,
                latent_stage,
                denoise=denoise if si == 0 else 1.0,
                disable_noise=False,
                force_full_denoise=is_last,
                noise_mask=noise_mask if si == 0 else None,
                sigmas=stage_sigmas,
                callback=_make_cb(s0, state["stage_tag"]),
                disable_pbar=True,
                seed=int(seeds[0]) + si * 1000,
            )

    if cancel_event.is_set():
        raise mm.InterruptProcessingException()

    assert samples is not None
    with torch.inference_mode():
        final_dec = vae.decode(samples)
    final_pils = _ext_image_to_pils(final_dec)
    return final_pils, steps
