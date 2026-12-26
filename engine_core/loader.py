"""Model family inference, capability inspection, dtype/VRAM heuristics, pipeline views, schedulers, and loading."""

from __future__ import annotations

import copy
import gc
import inspect
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from backend_contracts import BackendCapabilities, build_backend_capabilities
from domain_types import ModelFamily
from hosted_backend import HostedPipelineFacade
from logging_utils import log_warning

_PREFERRED_CLASS_EXAMPLES = (
    "volcano",
    "coral reef",
    "jellyfish",
    "monarch",
    "golden retriever",
    "flamingo",
    "espresso",
    "beacon",
)

_DIT_DTYPE_HINTS = (
    "wan",
    "flux",
    "sd3",
    "stable-diffusion-3",
    "pixart",
    "sana",
    "auraflow",
    "lumina",
    "cogview",
    "qwen",
    "dit",
)

_FAMILY_SUBSTRING_RULES: tuple[tuple[tuple[str, ...], tuple[str, ...], str, str | None], ...] = (
    (("wan",), ("wan",), "wan", None),
    (("flux",), ("flux",), "flux", "madebyollin/taef1"),
    (("stablediffusion3",), ("sd3", "stable-diffusion-3"), "sd3", "madebyollin/taesd3"),
    (("pixart",), ("pixart",), "pixart", "madebyollin/taesdxl"),
    (("sana",), ("sana",), "sana", None),
    (("auraflow",), ("auraflow",), "auraflow", "madebyollin/taesdxl"),
    (("hunyuan",), ("hunyuan",), "hunyuan", "madebyollin/taesdxl"),
)

_FLOW_OR_NATIVE_SCHEDULER_FAMILIES = ("wan", "sd3", "flux", "sana", "auraflow", "lumina")


@dataclass(frozen=True)
class LoaderDeps:
    diffusion_pipeline_cls: Any
    diffusers_import_error: Exception | None
    auto_img2img_cls: Any
    auto_inpaint_cls: Any
    autoencoder_tiny_cls: Any
    wan_i2v_cls: Any
    ddim_scheduler_cls: Any
    dpmpp_scheduler_cls: Any
    euler_a_scheduler_cls: Any
    euler_scheduler_cls: Any
    is_hosted_model_id: Callable[[str], bool]
    load_hosted_model: Callable[..., Any]
    is_native_supported: Callable[[str], bool]
    load_native_local_model: Callable[..., Any]
    should_enable_attention_slicing: Callable[[str, bool], bool]
    is_builtin_model_id: Callable[[str], bool] | None = None
    load_builtin_model: Callable[..., Any] | None = None


def estimate_pipe_vram_gb(pipe: Any) -> float:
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


def get_call_params(pipe: Any) -> set[str]:
    try:
        return set(inspect.signature(pipe.__call__).parameters.keys()) - {"self", "args", "kwargs"}
    except Exception:
        return set()


def should_enable_attention_slicing(device: str, is_rocm: bool) -> bool:
    """Return True only when Diffusers attention slicing should replace fused SDPA (AttnProcessor2_0)."""
    override = os.environ.get("MAGIC_MIRROR_ATTENTION_SLICING", "").strip().lower()
    if override in ("1", "true", "yes", "on"):
        return True
    if override in ("0", "false", "no", "off"):
        return False
    if device == "cuda" and is_rocm:
        return os.environ.get("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "").strip() == "0"
    return False


def choose_dtype(
    device: str,
    default_fp16: torch.dtype,
    bf16_ok: bool,
    model_id: str,
) -> torch.dtype:
    if device != "cuda":
        return default_fp16
    mid = model_id.lower()
    if bf16_ok and any(h in mid for h in _DIT_DTYPE_HINTS):
        return torch.bfloat16
    return torch.float16


def _infer_transformer_family(latent_ch: int) -> tuple[str, str | None, bool]:
    if latent_ch == 16:
        return "dit16", "madebyollin/taef1", True
    if latent_ch == 4:
        return "dit4", "madebyollin/taesdxl", True
    return "dit_other", None, True


def infer_family(pipe: Any, model_id: str) -> tuple[str, str | None, bool]:
    cls_name = pipe.__class__.__name__.lower()
    mid = model_id.lower()
    has_transformer = getattr(pipe, "transformer", None) is not None
    vae_cfg = getattr(getattr(pipe, "vae", None), "config", None)
    latent_ch = getattr(vae_cfg, "latent_channels", 4) if vae_cfg is not None else 3

    for cls_tokens, id_tokens, fam, tae in _FAMILY_SUBSTRING_RULES[:3]:
        if any(tok in cls_name for tok in cls_tokens) or any(tok in mid for tok in id_tokens):
            return fam, tae, True
    if "dit" in cls_name and "hunyuan" not in cls_name:
        return "dit", "madebyollin/taesd", True
    for cls_tokens, id_tokens, fam, tae in _FAMILY_SUBSTRING_RULES[3:]:
        if any(tok in cls_name for tok in cls_tokens) or any(tok in mid for tok in id_tokens):
            return fam, tae, True
    if "lumina" in cls_name or "lumina" in mid:
        return "lumina", ("madebyollin/taef1" if latent_ch == 16 else "madebyollin/taesdxl"), True
    if "cogview" in cls_name or "qwen" in cls_name or has_transformer:
        return _infer_transformer_family(latent_ch)
    if "xl" in cls_name or "sdxl" in mid:
        return "sdxl", "madebyollin/taesdxl", False
    if latent_ch == 4:
        return "sd15", "madebyollin/taesd", False
    return "other", None, has_transformer


def _infer_latent_channels(pipe: Any) -> int:
    vae = getattr(pipe, "vae", None)
    vae_cfg = getattr(vae, "config", None)
    latent_ch = getattr(vae_cfg, "latent_channels", None)
    if latent_ch is None:
        denoiser = getattr(pipe, "transformer", None) or getattr(pipe, "unet", None)
        latent_ch = getattr(getattr(denoiser, "config", None), "in_channels", 4)
    return int(latent_ch) if isinstance(latent_ch, int) else 4


def _inspect_auto_variants(
    params: set[str],
    family: str,
    *,
    native_img2img: bool,
    native_inpaint: bool,
    wan_i2v_cls: Any,
    auto_img2img_cls: Any,
    auto_inpaint_cls: Any,
) -> tuple[bool, bool]:
    can_auto_img2img = native_img2img
    can_auto_inpaint = native_inpaint
    if not native_img2img and family == "wan":
        can_auto_img2img = wan_i2v_cls is not None and hasattr(wan_i2v_cls, "from_pipe")
    elif not native_img2img and "prompt" in params:
        can_auto_img2img = hasattr(auto_img2img_cls, "from_pipe")
    if not native_inpaint and "prompt" in params and family != "wan":
        can_auto_inpaint = hasattr(auto_inpaint_cls, "from_pipe")
    return can_auto_img2img, can_auto_inpaint


def _extract_class_examples(labels_map: Any) -> tuple[int, list[str]]:
    if not isinstance(labels_map, dict):
        return 0, []
    class_examples: list[str] = []
    for preferred in _PREFERRED_CLASS_EXAMPLES:
        match = next((k for k in labels_map if preferred in k.lower()), None)
        if match is not None:
            class_examples.append(match)
    if not class_examples:
        class_examples = list(labels_map.keys())[:8]
    return len(labels_map), class_examples


def _infer_default_size(pipe: Any) -> int:
    denoiser = getattr(pipe, "transformer", None) or getattr(pipe, "unet", None)
    sample_size = getattr(getattr(denoiser, "config", None), "sample_size", None)
    vae_sf = getattr(pipe, "vae_scale_factor", 8)
    if isinstance(sample_size, int) and sample_size > 0 and isinstance(vae_sf, int):
        inferred = sample_size * vae_sf
        if 128 <= inferred <= 1024:
            return inferred
    return 512


def inspect_capabilities(
    pipe: Any,
    family: str,
    is_dit: bool,
    *,
    wan_i2v_cls: Any = None,
    auto_img2img_cls: Any = None,
    auto_inpaint_cls: Any = None,
) -> BackendCapabilities:
    params = get_call_params(pipe)
    latent_ch = _infer_latent_channels(pipe)
    sched_name = pipe.scheduler.__class__.__name__ if getattr(pipe, "scheduler", None) else ""
    is_flow_match = "flowmatch" in sched_name.lower() or "rectified" in sched_name.lower()
    is_video = bool("num_frames" in params or ModelFamily.WAN in family)

    native_img2img = "image" in params or "input_images" in params
    native_inpaint = "mask_image" in params
    native_control = "control_image" in params
    can_auto_img2img, can_auto_inpaint = _inspect_auto_variants(
        params,
        family,
        native_img2img=native_img2img,
        native_inpaint=native_inpaint,
        wan_i2v_cls=wan_i2v_cls,
        auto_img2img_cls=auto_img2img_cls,
        auto_inpaint_cls=auto_inpaint_cls,
    )
    class_count, class_examples = _extract_class_examples(getattr(pipe, "labels", None))

    return build_backend_capabilities(
        pipeline_class=pipe.__class__.__name__,
        is_dit=is_dit,
        is_video=is_video,
        arch="Video DiT" if is_video else ("DiT" if is_dit else "UNet"),
        family=family,
        latent_channels=latent_ch,
        scheduler_class=sched_name,
        is_flow_match=is_flow_match,
        supports_prompt="prompt" in params,
        supports_negative_prompt="negative_prompt" in params,
        supports_class_labels="class_labels" in params,
        supports_image=native_img2img or can_auto_img2img,
        native_image=native_img2img,
        supports_mask=native_inpaint or can_auto_inpaint,
        native_mask=native_inpaint,
        supports_control_image=native_control,
        supports_strength="strength" in params or can_auto_img2img,
        supports_guidance_scale="guidance_scale" in params,
        supports_size="width" in params and "height" in params,
        supports_weight_inspection=True,
        supports_sculpt=True,
        default_size=_infer_default_size(pipe),
        default_frames=17,
        default_fps=16,
        class_count=class_count,
        class_examples=class_examples,
        call_params=sorted(params),
    )


def _get_or_create_pipe_view(
    engine: Any,
    attr_name: str,
    pipe: Any,
    factory_cls: Any,
    unsupported_label: str,
) -> Any:
    cached = getattr(engine, attr_name, None)
    if cached is not None:
        return cached
    try:
        view = factory_cls.from_pipe(pipe)
        if hasattr(view, "set_progress_bar_config"):
            view.set_progress_bar_config(disable=True)
    except Exception as exc:
        raise ValueError(f"{pipe.__class__.__name__} does not support {unsupported_label}: {exc}") from exc
    setattr(engine, attr_name, view)
    return view


def get_active_pipeline(
    engine: Any,
    has_image: bool,
    has_mask: bool,
    deps: LoaderDeps,
) -> Any:
    """Select native pipeline or zero-copy Img2Img / Inpainting view sharing weights."""
    pipe = engine.pipe
    assert pipe is not None
    params = get_call_params(pipe)

    if has_image and has_mask:
        if "mask_image" in params:
            return pipe
        return _get_or_create_pipe_view(engine, "_inpaint_pipe", pipe, deps.auto_inpaint_cls, "inpainting")

    if has_image:
        if "image" in params or "input_images" in params:
            return pipe
        if engine.family == "wan" and deps.wan_i2v_cls is not None:
            return _get_or_create_pipe_view(engine, "_i2v_pipe", pipe, deps.wan_i2v_cls, "image-to-video")
        return _get_or_create_pipe_view(engine, "_img2img_pipe", pipe, deps.auto_img2img_cls, "image input")

    return pipe


def apply_scheduler(
    engine: Any,
    active_pipe: Any,
    scheduler_name: str,
    deps: LoaderDeps,
) -> None:
    if engine.default_scheduler_config is None or engine.default_scheduler_cls is None:
        return
    # Flow-matching and specialized DiT schedulers should preserve native scheduler when "default"
    is_flow = engine.capabilities.get("is_flow_match", False)
    if is_flow or engine.family in _FLOW_OR_NATIVE_SCHEDULER_FAMILIES or scheduler_name == "default":
        active_pipe.scheduler = engine.default_scheduler_cls.from_config(engine.default_scheduler_config)
        return

    cfg = copy.deepcopy(engine.default_scheduler_config)
    scheduler_builders: dict[str, Callable[[dict[str, Any]], Any]] = {
        "euler_a": lambda c: deps.euler_a_scheduler_cls.from_config(c),
        "euler": lambda c: deps.euler_scheduler_cls.from_config(c),
        "dpmpp_2m": lambda c: deps.dpmpp_scheduler_cls.from_config(c, use_karras_sigmas=True),
        "ddim": lambda c: deps.ddim_scheduler_cls.from_config(c),
    }
    builder = scheduler_builders.get(scheduler_name)
    active_pipe.scheduler = builder(cfg) if builder is not None else engine.default_scheduler_cls.from_config(cfg)


def _is_already_loaded(
    engine: Any,
    model_id: str,
    offload_mode: str,
    text_encoder_path: str | None,
    vae_path: str | None,
) -> bool:
    return (
        engine.model_id == model_id
        and engine.pipe is not None
        and engine.offload_mode == offload_mode
        and engine.text_encoder_path == text_encoder_path
        and engine.vae_path == vae_path
    )


def _clear_engine_model_state_locked(engine: Any) -> None:
    """Clear active pipelines, metadata, and caches while ``engine._lock`` is held."""
    engine.sculptor.clear_hooks()
    if engine.pipe is not None and hasattr(engine.pipe, "unload"):
        try:
            engine.pipe.unload()
        except Exception:
            log_warning("pipe.unload() failed during model unload")
    for attr in ("pipe", "_img2img_pipe", "_inpaint_pipe", "_i2v_pipe", "taesd"):
        obj = getattr(engine, attr, None)
        if obj is not None:
            del obj
            setattr(engine, attr, None)
    cache = getattr(engine, "_fallback_rgb_cache", None)
    if cache is not None:
        cache.clear()
    engine.taesd_id = None
    engine.model_id = None
    engine.family = None
    engine.text_encoder_path = None
    engine.vae_path = None
    engine.capabilities = {}
    engine.default_scheduler_cls = None
    engine.default_scheduler_config = None
    gc.collect()
    if engine.device == "cuda" and torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
        except Exception:
            pass


def _reset_engine_before_load(engine: Any) -> None:
    _clear_engine_model_state_locked(engine)
    engine.active_offload = "cpu" if engine.device == "cpu" else "gpu"


def _load_builtin_into_engine(
    engine: Any,
    model_id: str,
    emit: Callable[[dict[str, Any]], None] | None,
    offload_mode: str,
    deps: LoaderDeps,
) -> dict[str, Any]:
    assert deps.load_builtin_model is not None
    facade, caps = deps.load_builtin_model(model_id, emit=emit)
    engine.pipe = facade
    engine.model_id = model_id
    engine.family = "nanoflow"
    engine.offload_mode = offload_mode
    engine.active_offload = "cpu"
    engine.text_encoder_path = None
    engine.vae_path = None
    engine.capabilities = caps
    engine.default_scheduler_cls = None
    engine.default_scheduler_config = None
    engine.loading = False
    engine.status_message = f"Ready — {facade.short_name} (Offline CPU)"
    return engine.get_status(query_cuda=False)


def _load_hosted_into_engine(
    engine: Any,
    model_id: str,
    emit: Callable[[dict[str, Any]], None] | None,
    offload_mode: str,
    allow_online: bool,
    deps: LoaderDeps,
) -> dict[str, Any]:
    if not allow_online:
        raise ValueError(
            f"External/remote model loading is disabled. Select a local model or explicitly "
            f"allow online hosted models (got: {model_id})."
        )
    facade, caps = deps.load_hosted_model(model_id, emit=emit)
    engine.pipe = facade
    engine.model_id = model_id
    engine.family = ModelFamily.HOSTED
    engine.offload_mode = offload_mode
    engine.active_offload = "hosted"
    engine.text_encoder_path = None
    engine.vae_path = None
    engine.capabilities = caps
    engine.default_scheduler_cls = None
    engine.default_scheduler_config = None
    engine.loading = False
    engine.status_message = f"Ready — {facade.short_name} (Free Hosted · No Sign-Up)"
    return engine.get_status(query_cuda=False)


def _load_local_checkpoint_into_engine(
    engine: Any,
    model_id: str,
    model_path: Path,
    emit: Callable[[dict[str, Any]], None] | None,
    offload_mode: str,
    text_encoder_path: str | None,
    vae_path: str | None,
    allow_online: bool,
    deps: LoaderDeps,
) -> dict[str, Any]:
    if deps.is_native_supported(model_id):
        facade, caps = deps.load_native_local_model(
            model_id,
            text_encoder_path=text_encoder_path,
            vae_path=vae_path,
            emit=emit,
            device=engine.device,
        )
        offload_tag = "cpu" if engine.device == "cpu" else "native_auto"
    else:
        from engine_core.single_file_loader import (
            detect_single_file_arch,
            load_single_file_diffusers_pipeline,
        )

        sf_arch = detect_single_file_arch(model_path)
        if sf_arch is not None and deps.diffusion_pipeline_cls is not None:
            if emit:
                emit(
                    {
                        "type": "status",
                        "message": f"Loading {sf_arch.upper()} checkpoint {model_path.name}…",
                        "status": engine.get_status(),
                    }
                )
            target_dtype = engine._choose_dtype(model_id)
            engine.dtype = target_dtype
            pipe = load_single_file_diffusers_pipeline(
                model_path,
                sf_arch,
                target_dtype=target_dtype,
                allow_online=allow_online,
            )
            if hasattr(pipe, "safety_checker"):
                pipe.safety_checker = None
            if hasattr(pipe, "config") and "requires_safety_checker" in pipe.config:
                pipe.register_to_config(requires_safety_checker=False)
            family, taesd_id, is_dit = engine._infer_family(pipe, model_id)
            if sf_arch == "sdxl":
                family = "sdxl"
            pipe, chosen_offload = _place_diffusers_pipeline(engine, pipe, offload_mode)
            _configure_diffusers_optimizations(engine, pipe, family, is_dit, target_dtype, deps)

            engine.pipe = pipe
            engine.model_id = model_id
            engine.family = family
            engine.offload_mode = offload_mode
            engine.active_offload = chosen_offload
            engine.text_encoder_path = text_encoder_path
            engine.vae_path = vae_path
            engine.capabilities = engine._inspect_capabilities(pipe, family, is_dit)

            engine.sculptor.clear_hooks()
            engine.sculptor.clear_lora_weights()
            engine.sculptor.reset_head_scales()
            engine.sculptor.attach(engine.pipe)
            if getattr(pipe, "scheduler", None) is not None:
                engine.default_scheduler_cls = pipe.scheduler.__class__
                engine.default_scheduler_config = copy.deepcopy(dict(pipe.scheduler.config))
            else:
                engine.default_scheduler_cls = None
                engine.default_scheduler_config = None

            _load_optional_taesd(engine, taesd_id, target_dtype, emit, deps)
            engine.loading = False
            offload_note = f" [{chosen_offload}]" if chosen_offload != "gpu" else ""
            engine.status_message = f"Ready — {model_path.name} ({engine.capabilities['arch']}{offload_note})"
            return engine.get_status(query_cuda=(engine.device == "cuda"))

        # Optional fallback for non-native quantized checkpoints (e.g. Krea2 convrot_w4a4, Wan FP8)
        from ext_backend import load_external_local_model

        facade, caps = load_external_local_model(
            model_id,
            text_encoder_path=text_encoder_path,
            vae_path=vae_path,
            emit=emit,
            device=engine.device,
        )
        offload_tag = "cpu" if engine.device == "cpu" else "ext_fallback"

    engine.pipe = facade
    engine.model_id = model_id
    engine.family = caps["family"]
    engine.offload_mode = offload_mode
    engine.active_offload = offload_tag
    engine.text_encoder_path = text_encoder_path
    engine.vae_path = vae_path
    engine.capabilities = caps
    engine.default_scheduler_cls = None
    engine.default_scheduler_config = None

    engine.sculptor.clear_hooks()
    engine.sculptor.clear_lora_weights()
    engine.sculptor.reset_head_scales()
    engine.sculptor.attach(facade)

    engine.loading = False
    engine.status_message = f"Ready — {model_path.name} ({caps['arch']})"
    return engine.get_status(query_cuda=(engine.device == "cuda"))


def _load_diffusers_from_pretrained(
    model_id: str,
    target_dtype: torch.dtype,
    allow_online: bool,
    deps: LoaderDeps,
) -> Any:
    local_only = not bool(allow_online)
    prev_hf_offline = os.environ.get("HF_HUB_OFFLINE")
    try:
        if allow_online:
            os.environ["HF_HUB_OFFLINE"] = "0"
        try:
            return deps.diffusion_pipeline_cls.from_pretrained(
                model_id,
                dtype=target_dtype,
                use_safetensors=True,
                local_files_only=local_only,
            )
        except Exception:
            return deps.diffusion_pipeline_cls.from_pretrained(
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


def _place_diffusers_pipeline(
    engine: Any,
    pipe: Any,
    offload_mode: str,
) -> tuple[Any, str]:
    if engine.device != "cuda":
        return pipe.to(engine.device), engine.device

    chosen_offload = offload_mode
    est_gb = estimate_pipe_vram_gb(pipe)
    free_gb = 12.0
    try:
        free_b, total_b = torch.cuda.mem_get_info(0)
        free_gb = free_b / (1024**3)
        engine._cached_vram_gb = (
            round((total_b - free_b) / (1024**3), 2),
            round(total_b / (1024**3), 2),
        )
    except Exception:
        pass

    if chosen_offload == "auto":
        if est_gb > free_gb * 0.75:
            chosen_offload = "sequential_cpu" if est_gb > free_gb * 1.35 else "model_cpu"
        else:
            chosen_offload = "gpu"

    if chosen_offload == "sequential_cpu" and hasattr(pipe, "enable_sequential_cpu_offload"):
        pipe.enable_sequential_cpu_offload()
        return pipe, chosen_offload
    if chosen_offload == "model_cpu" and hasattr(pipe, "enable_model_cpu_offload"):
        pipe.enable_model_cpu_offload()
        return pipe, chosen_offload
    return pipe.to(engine.device), "gpu"


def _safe_call_method(obj: Any, method_name: str, *args: Any) -> None:
    if obj is not None and hasattr(obj, method_name):
        try:
            getattr(obj, method_name)(*args)
        except Exception:
            pass


def _configure_diffusers_optimizations(
    engine: Any,
    pipe: Any,
    family: str,
    is_dit: bool,
    target_dtype: torch.dtype,
    deps: LoaderDeps,
) -> None:
    # SDXL VAE overflows in fp16; upcast VAE to fp32
    if family == "sdxl" and getattr(pipe, "vae", None) is not None and target_dtype == torch.float16:
        pipe.vae.to(dtype=torch.float32)

    # Keep Diffusers default AttnProcessor2_0 fused SDPA active when CUDA SDPA or ROCm AOTriton is enabled;
    # only fall back to attention slicing when explicitly requested or when ROCm AOTriton is disabled.
    is_rocm = bool(getattr(torch.version, "hip", None))
    if deps.should_enable_attention_slicing(engine.device, is_rocm):
        _safe_call_method(pipe, "enable_attention_slicing", "auto")

    vae = getattr(pipe, "vae", None)
    _safe_call_method(vae, "enable_slicing")
    if is_dit:
        _safe_call_method(vae, "enable_tiling")
    if hasattr(pipe, "set_progress_bar_config"):
        pipe.set_progress_bar_config(disable=True)


def _load_optional_taesd(
    engine: Any,
    taesd_id: str | None,
    target_dtype: torch.dtype,
    emit: Callable[[dict[str, Any]], None] | None,
    deps: LoaderDeps,
) -> None:
    if not taesd_id:
        return
    engine.status_message = f"Loading live preview decoder ({taesd_id})..."
    if emit:
        emit({"type": "status", "message": engine.status_message, "status": engine.get_status()})
    try:
        taesd = deps.autoencoder_tiny_cls.from_pretrained(taesd_id, dtype=target_dtype, local_files_only=True)
        engine.taesd = taesd.to(engine.device)
        engine.taesd.eval()
        engine.taesd_id = taesd_id
    except Exception:
        log_warning("preview decoder load failed")
        engine.taesd = None
        engine.taesd_id = None


def _load_diffusers_into_engine(
    engine: Any,
    model_id: str,
    model_path: Path,
    emit: Callable[[dict[str, Any]], None] | None,
    offload_mode: str,
    text_encoder_path: str | None,
    vae_path: str | None,
    allow_online: bool,
    deps: LoaderDeps,
) -> dict[str, Any]:
    if not allow_online and not model_path.exists():
        raise ValueError(
            f"External/remote model loading is disabled. Select a local .safetensors/.ckpt file "
            f"or local directory on disk (got: {model_id})."
        )
    if deps.diffusion_pipeline_cls is None:
        raise RuntimeError(
            f"diffusers is unavailable in this environment ({deps.diffusers_import_error}); "
            "select a local .safetensors/.ckpt model."
        )

    target_dtype = engine._choose_dtype(model_id)
    engine.dtype = target_dtype
    pipe = _load_diffusers_from_pretrained(model_id, target_dtype, allow_online, deps)

    # Disable safety checker so abstract visualizations never blank out
    if hasattr(pipe, "safety_checker"):
        pipe.safety_checker = None
    if hasattr(pipe, "config") and "requires_safety_checker" in pipe.config:
        pipe.register_to_config(requires_safety_checker=False)

    family, taesd_id, is_dit = engine._infer_family(pipe, model_id)
    # Re-cast to bf16 if we detected a DiT whose repo ID didn't contain a DiT hint
    if is_dit and engine.device == "cuda" and engine.bf16_ok and target_dtype != torch.bfloat16:
        target_dtype = torch.bfloat16
        engine.dtype = target_dtype
        pipe.to(dtype=target_dtype)

    pipe, chosen_offload = _place_diffusers_pipeline(engine, pipe, offload_mode)
    _configure_diffusers_optimizations(engine, pipe, family, is_dit, target_dtype, deps)

    engine.pipe = pipe
    engine.model_id = model_id
    engine.family = family
    engine.offload_mode = offload_mode
    engine.active_offload = chosen_offload
    engine.text_encoder_path = text_encoder_path
    engine.vae_path = vae_path
    engine.capabilities = engine._inspect_capabilities(pipe, family, is_dit)

    engine.sculptor.clear_hooks()
    engine.sculptor.clear_lora_weights()
    engine.sculptor.reset_head_scales()
    engine.sculptor.attach(engine.pipe)
    if getattr(pipe, "scheduler", None) is not None:
        engine.default_scheduler_cls = pipe.scheduler.__class__
        engine.default_scheduler_config = copy.deepcopy(dict(pipe.scheduler.config))
    else:
        engine.default_scheduler_cls = None
        engine.default_scheduler_config = None

    _load_optional_taesd(engine, taesd_id, target_dtype, emit, deps)

    engine.loading = False
    offload_note = f" [{chosen_offload}]" if chosen_offload != "gpu" else ""
    engine.status_message = f"Ready — {model_id} ({engine.capabilities['arch']}{offload_note})"
    return engine.get_status(query_cuda=True)


def unload_model_from_engine(
    engine: Any,
    emit: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Unload any active model/pipelines and release PyTorch CUDA/ROCm VRAM cache."""
    engine.cancel()
    with engine._lock:
        _clear_engine_model_state_locked(engine)
        engine.active_offload = "cpu" if engine.device == "cpu" else "gpu"
        engine.status_message = (
            "Model unloaded · RAM freed" if engine.device == "cpu" else "Model unloaded · VRAM freed"
        )
        st = engine.get_status()
        if emit:
            emit({"type": "status", "message": engine.status_message, "status": st})
        return st


def set_engine_device(
    engine: Any,
    device: str | None,
    *,
    detect_device: Callable[..., tuple[str, torch.dtype, bool, str]],
) -> dict[str, Any]:
    """Switch compute device cleanly while idle, unloading any active local model first."""
    if engine.loading or engine.generating:
        raise RuntimeError("Cannot switch compute device while a model load or generation is active.")
    with engine._lock:
        if engine.loading or engine.generating:
            raise RuntimeError("Cannot switch compute device while a model load or generation is active.")
        new_device, new_fp16, new_bf16_ok, new_device_name = (
            detect_device() if device is None else detect_device(device)
        )
        if new_device == engine.device:
            return engine.get_status(query_cuda=(engine.device == "cuda"))
        keep_hosted = isinstance(engine.pipe, HostedPipelineFacade)
        if not keep_hosted and (engine.pipe is not None or engine.model_id is not None):
            engine.cancel()
            _clear_engine_model_state_locked(engine)
        engine.device = new_device
        engine.default_fp16 = new_fp16
        engine.bf16_ok = new_bf16_ok
        engine.device_name = new_device_name
        engine.dtype = engine.default_fp16
        engine._cached_vram_gb = (None, None)
        if keep_hosted and isinstance(engine.pipe, HostedPipelineFacade):
            engine.active_offload = "hosted"
            engine.status_message = f"Ready — {engine.pipe.short_name} (Free Hosted · No Sign-Up)"
        else:
            engine.active_offload = "cpu" if engine.device == "cpu" else "gpu"
            engine.status_message = (
                "CPU Mode · Idle — select a model and enter a prompt"
                if engine.device == "cpu"
                else f"{engine.device_name} · Idle — select a model and enter a prompt"
            )
        return engine.get_status(query_cuda=(engine.device == "cuda"))


def load_model_into_engine(
    engine: Any,
    model_id: str,
    *,
    emit: Callable[[dict[str, Any]], None] | None,
    offload_mode: str,
    text_encoder_path: str | None,
    vae_path: str | None,
    allow_online: bool,
    deps: LoaderDeps,
) -> dict[str, Any]:
    model_id = model_id.strip()
    if not model_id:
        raise ValueError("Model ID cannot be empty")

    if _is_already_loaded(engine, model_id, offload_mode, text_encoder_path, vae_path):
        return engine.get_status(query_cuda=True)

    engine.cancel()
    with engine._lock:
        if _is_already_loaded(engine, model_id, offload_mode, text_encoder_path, vae_path):
            return engine.get_status(query_cuda=True)

        engine.loading = True
        engine.status_message = f"Loading {model_id}..."
        if emit:
            emit({"type": "status", "message": engine.status_message, "status": engine.get_status()})

        try:
            _reset_engine_before_load(engine)
            if deps.is_builtin_model_id is not None and deps.is_builtin_model_id(model_id):
                return _load_builtin_into_engine(engine, model_id, emit, offload_mode, deps)
            if deps.is_hosted_model_id(model_id):
                return _load_hosted_into_engine(engine, model_id, emit, offload_mode, allow_online, deps)

            model_path = Path(model_id)
            if model_path.is_file() and model_path.suffix.lower() in (".safetensors", ".ckpt", ".gguf"):
                return _load_local_checkpoint_into_engine(
                    engine,
                    model_id,
                    model_path,
                    emit,
                    offload_mode,
                    text_encoder_path,
                    vae_path,
                    allow_online,
                    deps,
                )

            return _load_diffusers_into_engine(
                engine,
                model_id,
                model_path,
                emit,
                offload_mode,
                text_encoder_path,
                vae_path,
                allow_online,
                deps,
            )
        except Exception as exc:
            engine.status_message = f"Failed to load {model_id}: {exc}"
            raise
        finally:
            engine.loading = False
            if emit:
                emit({"type": "status", "message": engine.status_message, "status": engine.get_status()})
