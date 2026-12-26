"""End-to-end NanoFlowPipeline, built-in offline CPU preset, and generation helpers."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
import math
from pathlib import Path
import sys
import time
from typing import Any

from PIL import Image, ImageEnhance, ImageFilter

try:
    from domain_types import ModelFamily
except ImportError:  # pragma: no cover - direct script execution fallback
    _repo_root = str(Path(__file__).resolve().parent.parent.parent)
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)
    from domain_types import ModelFamily

from backend_contracts import BackendCapabilities, build_backend_capabilities
from stream_contracts import _UNSET

from ..tiny_cpu_decode import TieredTinyCPUDecoder
from .model import NanoFlowModel, build_flow_sigmas_pure
from .noise import _synthesize_prior_latent
from .prompt import NanoPromptConditioning, NanoPromptEncoder
from .tensor import (
    NanoTensor,
    _eval_image_math,
    _f_planes_to_tensor_data,
    _tensor_to_f_planes,
)


@dataclass
class NanoGenerationResult:
    """Output bundle from `NanoFlowPipeline.generate()`."""

    image: Image.Image
    latent: NanoTensor
    decoder_tag: str
    prompt: str
    negative_prompt: str
    seed: int
    steps: int
    cfg: float
    sampler: str
    timings_ms: dict[str, float] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)


def _compute_image_fidelity_metrics(image: Image.Image) -> dict[str, Any]:
    """Compute lightweight RGB statistics and edge energy using only Pillow + stdlib."""
    raw = image.tobytes()
    total_pixels = max(1, image.width * image.height)
    step = max(1, total_pixels // 4096)

    sum_r = 0.0
    sum_g = 0.0
    sum_b = 0.0
    sum_sq = 0.0
    min_luma = 255.0
    max_luma = 0.0
    samples = 0

    for pix_idx in range(0, total_pixels, step):
        off = pix_idx * 3
        r_v = raw[off]
        g_v = raw[off + 1]
        b_v = raw[off + 2]
        luma = 0.299 * r_v + 0.587 * g_v + 0.114 * b_v
        sum_r += r_v
        sum_g += g_v
        sum_b += b_v
        sum_sq += luma * luma
        if luma < min_luma:
            min_luma = luma
        if luma > max_luma:
            max_luma = luma
        samples += 1

    mean_luma = (0.299 * sum_r + 0.587 * sum_g + 0.114 * sum_b) / samples
    variance = max(0.0, (sum_sq / samples) - (mean_luma * mean_luma))
    luma_std = math.sqrt(variance)

    # Edge energy via Pillow FIND_EDGES filter on a small thumbnail (C speed)
    thumb = image.resize((64, 64), Image.Resampling.BILINEAR).convert("L")
    edges = thumb.filter(ImageFilter.FIND_EDGES).tobytes()
    edge_energy = sum(edges) / max(1, len(edges))

    return {
        "width": image.width,
        "height": image.height,
        "rgb_mean": [
            round(sum_r / samples, 2),
            round(sum_g / samples, 2),
            round(sum_b / samples, 2),
        ],
        "luma_std": round(luma_std, 2),
        "dynamic_range": round(max_luma - min_luma, 2),
        "edge_energy": round(edge_energy, 2),
        "non_degenerate": bool(luma_std > 5.0 and (max_luma - min_luma) > 30.0),
    }


def _refine_pil_fidelity(
    image: Image.Image,
    cond: NanoPromptConditioning,
) -> Image.Image:
    """Apply C-speed Pillow local contrast and color fidelity refinement."""
    refined = image
    if abs(cond.contrast - 1.0) > 0.01:
        refined = ImageEnhance.Contrast(refined).enhance(cond.contrast)
    if abs(cond.saturation - 1.0) > 0.01:
        refined = ImageEnhance.Color(refined).enhance(cond.saturation)
    if cond.detail_strength > 0.05:
        refined = refined.filter(
            ImageFilter.UnsharpMask(radius=1.4, percent=int(75 * cond.detail_strength), threshold=2)
        )
    return refined


@dataclass(frozen=True)
class NanoGenerationConfig:
    """Immutable generation configuration for `NanoFlowPipeline.generate` and `generate_nano_image`."""

    prompt: str
    negative_prompt: str = ""
    width: int = 512
    height: int = 512
    steps: int = 8
    cfg: float = 4.0
    seed: int = 42
    sampler: str = "heun"
    shift: float = 3.0
    strict_latent_decode: bool = False


def _resolve_nano_generation_config(
    fn_name: str,
    prompt: str | NanoGenerationConfig,
    *,
    config: NanoGenerationConfig | None,
    request: NanoGenerationConfig | None,
    negative_prompt: Any,
    width: Any,
    height: Any,
    steps: Any,
    cfg: Any,
    seed: Any,
    sampler: Any,
    shift: Any,
    strict_latent_decode: Any,
) -> NanoGenerationConfig:
    legacy_tail: dict[str, Any] = {
        "negative_prompt": negative_prompt,
        "width": width,
        "height": height,
        "steps": steps,
        "cfg": cfg,
        "seed": seed,
        "sampler": sampler,
        "shift": shift,
        "strict_latent_decode": strict_latent_decode,
    }
    if config is not None and request is not None:
        raise TypeError(f"{fn_name}() received NanoGenerationConfig via both 'config' and 'request'")

    kw_name = "request" if request is not None else ("config" if config is not None else None)
    kw_obj = request if request is not None else config

    if isinstance(prompt, NanoGenerationConfig):
        if kw_obj is not None:
            raise TypeError(
                f"{fn_name}() received NanoGenerationConfig both positionally and via '{kw_name}'"
            )
        provided = [k for k, v in legacy_tail.items() if v is not _UNSET]
        if provided:
            raise TypeError(
                f"Cannot specify both NanoGenerationConfig and legacy generation argument(s): {', '.join(provided)}"
            )
        return prompt

    if kw_obj is not None:
        if not isinstance(kw_obj, NanoGenerationConfig):
            raise TypeError(
                f"{kw_name} must be a NanoGenerationConfig instance, got {type(kw_obj).__name__}"
            )
        all_legacy = {"prompt": prompt, **legacy_tail}
        provided = [k for k, v in all_legacy.items() if v is not _UNSET]
        if provided:
            raise TypeError(
                f"Cannot specify both '{kw_name}' and legacy generation argument(s): {', '.join(provided)}"
            )
        return kw_obj

    if prompt is _UNSET:
        raise TypeError(f"{fn_name}() missing required argument: 'prompt'")

    return NanoGenerationConfig(
        prompt=prompt,
        negative_prompt=("" if negative_prompt is _UNSET else negative_prompt),
        width=(512 if width is _UNSET else width),
        height=(512 if height is _UNSET else height),
        steps=(8 if steps is _UNSET else steps),
        cfg=(4.0 if cfg is _UNSET else cfg),
        seed=(42 if seed is _UNSET else seed),
        sampler=("heun" if sampler is _UNSET else sampler),
        shift=(3.0 if shift is _UNSET else shift),
        strict_latent_decode=(False if strict_latent_decode is _UNSET else strict_latent_decode),
    )


class NanoFlowPipeline:
    """
    Complete pure-Python + Pillow end-to-end flow-matching image generation pipeline.
    Requires ZERO GPU, ZERO PyTorch, and ZERO NumPy.
    """

    def __init__(self, *, enhance_decode: bool = True) -> None:
        self.encoder = NanoPromptEncoder()
        self.model = NanoFlowModel(latent_channels=16, embed_dim=64)
        self.decoder = TieredTinyCPUDecoder(family=ModelFamily.WAN21, tier="micro", enhance=enhance_decode)

    @property
    def resident_bytes(self) -> int:
        return self.model.resident_bytes + self.decoder.resident_bytes

    def generate(
        self,
        prompt: str | NanoGenerationConfig = _UNSET,
        *,
        config: NanoGenerationConfig | None = None,
        request: NanoGenerationConfig | None = None,
        negative_prompt: str = _UNSET,
        width: int = _UNSET,
        height: int = _UNSET,
        steps: int = _UNSET,
        cfg: float = _UNSET,
        seed: int = _UNSET,
        sampler: str = _UNSET,
        shift: float = _UNSET,
        strict_latent_decode: bool = _UNSET,
        on_step: Callable[[int, int, float, NanoTensor, Image.Image | None], None] | None = None,
        cancel_event: Any = None,
    ) -> NanoGenerationResult:
        """
        Run end-to-end flow-matching image generation on CPU using Python 3.12 + Pillow.

        Args:
            prompt: Positive text prompt describing the scene, or a `NanoGenerationConfig` instance.
            config: Optional `NanoGenerationConfig` instance (keyword alias).
            request: Optional `NanoGenerationConfig` instance (keyword alias).
            negative_prompt: Negative prompt for Classifier-Free Guidance.
            width: Output image width in pixels (snapped to multiple of 8).
            height: Output image height in pixels (snapped to multiple of 8).
            steps: Number of flow-matching denoising steps (default 8).
            cfg: Classifier-Free Guidance scale (default 4.0; 1.0 disables CFG).
            seed: Deterministic random seed.
            sampler: 'heun' (2nd-order, highest fidelity), 'euler', or 'dpmpp_2m'.
            shift: Flow-matching sigma shift (3.0 matches Cosmos DiT).
            strict_latent_decode: If True, skip post-decode Pillow contrast/color polish.
            on_step: Optional streaming callback invoked after each denoising step.
        """
        resolved = _resolve_nano_generation_config(
            "NanoFlowPipeline.generate",
            prompt,
            config=config,
            request=request,
            negative_prompt=negative_prompt,
            width=width,
            height=height,
            steps=steps,
            cfg=cfg,
            seed=seed,
            sampler=sampler,
            shift=shift,
            strict_latent_decode=strict_latent_decode,
        )
        prompt_str = resolved.prompt
        negative_prompt = resolved.negative_prompt
        width = resolved.width
        height = resolved.height
        steps = resolved.steps
        cfg = resolved.cfg
        seed = resolved.seed
        sampler = resolved.sampler
        shift = resolved.shift
        strict_latent_decode = resolved.strict_latent_decode

        t_total_start = time.perf_counter()

        out_w = max(64, (int(width) // 8) * 8)
        out_h = max(64, (int(height) // 8) * 8)
        lat_w = out_w // 8
        lat_h = out_h // 8
        num_steps = max(1, int(steps))
        cfg_scale = max(1.0, float(cfg))
        sampler_key = str(sampler or "heun").strip().lower()

        # Effective guidance blend capped for numerical stability on pure-Python solver
        eff_cfg = 1.0 + min(2.5, (cfg_scale - 1.0) * 0.25)
        use_cfg = eff_cfg > 1.001

        # 1) Prompt encoding + latent prior conditioning
        t_enc_start = time.perf_counter()
        _pkg = sys.modules.get("native_runtime.nano_flow")
        _synth_prior = (
            getattr(_pkg, "_synthesize_prior_latent", _synthesize_prior_latent)
            if _pkg is not None
            else _synthesize_prior_latent
        )
        cond_pos = self.encoder.encode(prompt_str, is_negative=False)
        prior_pos = _synth_prior(cond_pos, lat_h, lat_w, seed=seed)
        cond_neg: NanoPromptConditioning | None = None
        prior_neg: NanoTensor | None = None
        if use_cfg:
            cond_neg = self.encoder.encode(negative_prompt, is_negative=True)
            prior_neg = _synth_prior(cond_neg, lat_h, lat_w, seed=seed + 1337)
        encode_ms = (time.perf_counter() - t_enc_start) * 1000.0

        # 2) Flow-matching denoising loop (fused CFG + Heun on Pillow 'F' planes)
        t_samp_start = time.perf_counter()
        schedule = "karras" if sampler_key == "dpmpp_2m" else "simple"
        sigmas = build_flow_sigmas_pure(num_steps, shift=shift, schedule=schedule)
        x_lat = NanoTensor.randn((1, 16, lat_h, lat_w), seed=seed)

        x_planes = _tensor_to_f_planes(x_lat)
        prior_pos_planes = _tensor_to_f_planes(prior_pos)
        prior_neg_planes = (
            _tensor_to_f_planes(prior_neg) if (use_cfg and prior_neg is not None) else None
        )
        cond_neg_arg = cond_neg if (use_cfg and cond_neg is not None) else None
        channels = len(x_planes)
        padded_scratch = Image.new("F", (lat_w + 2, lat_h + 2))

        # Anchor initial latent at sigma[0] noise level
        sigma0 = sigmas[0]
        if sigma0 < 0.999:
            x_planes = [
                _eval_image_math(
                    lambda a: a["x"] * a["s"],
                    "x * s",
                    x=plane,
                    s=sigma0,
                )
                for plane in x_planes
            ]

        for step_idx in range(num_steps):
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("NanoFlow generation cancelled.")
            sig = sigmas[step_idx]
            sig_next = sigmas[step_idx + 1]
            dt = sig_next - sig

            v_cfg = self.model.predict_velocity_planes(
                x_planes,
                sig,
                prior_pos_planes,
                cond_pos,
                prior_neg_planes=prior_neg_planes,
                cond_neg=cond_neg_arg,
                eff_cfg=eff_cfg,
                padded_scratch=padded_scratch,
            )
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("NanoFlow generation cancelled.")

            if sampler_key == "heun" and sig_next > 1e-4:
                if cancel_event is not None and cancel_event.is_set():
                    raise InterruptedError("NanoFlow generation cancelled.")
                # 2nd-order Heun predictor-corrector step
                x_pred = [
                    _eval_image_math(
                        lambda a: a["x"] + a["dt"] * a["v"],
                        "x + dt * v",
                        x=x_planes[ch],
                        v=v_cfg[ch],
                        dt=dt,
                    )
                    for ch in range(channels)
                ]
                v_next = self.model.predict_velocity_planes(
                    x_pred,
                    sig_next,
                    prior_pos_planes,
                    cond_pos,
                    prior_neg_planes=prior_neg_planes,
                    cond_neg=cond_neg_arg,
                    eff_cfg=eff_cfg,
                    padded_scratch=padded_scratch,
                )
                half_dt = 0.5 * dt
                x_planes = [
                    _eval_image_math(
                        lambda a: a["x"] + a["hdt"] * (a["v1"] + a["v2"]),
                        "x + hdt * (v1 + v2)",
                        x=x_planes[ch],
                        v1=v_cfg[ch],
                        v2=v_next[ch],
                        hdt=half_dt,
                    )
                    for ch in range(channels)
                ]
            else:
                x_planes = [
                    _eval_image_math(
                        lambda a: a["x"] + a["dt"] * a["v"],
                        "x + dt * v",
                        x=x_planes[ch],
                        v=v_cfg[ch],
                        dt=dt,
                    )
                    for ch in range(channels)
                ]

            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("NanoFlow generation cancelled.")
            if on_step is not None:
                x_lat.data = _f_planes_to_tensor_data(x_planes)
                prev_pils, _ = self.decoder.decode_preview(x_lat, width=out_w, height=out_h)
                on_step(step_idx + 1, num_steps, sig_next, x_lat, prev_pils[0] if prev_pils else None)
                if cancel_event is not None and cancel_event.is_set():
                    raise InterruptedError("NanoFlow generation cancelled.")

        if on_step is None:
            x_lat.data = _f_planes_to_tensor_data(x_planes)

        sample_ms = (time.perf_counter() - t_samp_start) * 1000.0

        # 3) Final latent decode via TieredTinyCPUDecoder(tier="micro").decode_final()
        t_dec_start = time.perf_counter()
        pils, decoder_tag = self.decoder.decode_final(x_lat, width=out_w, height=out_h, normalized=True)
        final_img = pils[0]
        if not strict_latent_decode:
            final_img = _refine_pil_fidelity(final_img, cond_pos)
        decode_ms = (time.perf_counter() - t_dec_start) * 1000.0
        total_ms = (time.perf_counter() - t_total_start) * 1000.0

        metrics = _compute_image_fidelity_metrics(final_img)
        metrics["resident_bytes"] = self.resident_bytes

        return NanoGenerationResult(
            image=final_img,
            latent=x_lat,
            decoder_tag=decoder_tag,
            prompt=prompt_str,
            negative_prompt=negative_prompt,
            seed=seed,
            steps=num_steps,
            cfg=cfg_scale,
            sampler=sampler_key,
            timings_ms={
                "encode_ms": round(encode_ms, 2),
                "sample_ms": round(sample_ms, 2),
                "decode_ms": round(decode_ms, 2),
                "total_ms": round(total_ms, 2),
            },
            metrics=metrics,
        )


BUILTIN_MODEL_PREFIX = "builtin:"
NANOFLOW_MODEL_ID = "builtin:nanoflow"

BUILTIN_MODEL_PRESETS: list[dict[str, Any]] = [
    {
        "id": NANOFLOW_MODEL_ID,
        "name": "⚡ Built-in · NanoFlow CPU (64–128px, Offline)",
        "short_name": "NanoFlow CPU",
        "family": "nanoflow",
        "arch": "Built-in · NanoFlow CPU",
        "input_kind": "text",
        "modality": "image",
        "is_builtin": True,
        "cpu_decode_default": True,
        "default_steps": 6,
        "default_cfg": 3.5,
        "default_size": 128,
        "default_width": 128,
        "default_height": 128,
        "default_scheduler": "heun",
        "description": (
            "Zero-dependency built-in pure-Python flow-matching image generator for CPU-only devices. "
            "Runs 100% offline at 64–256px with live step previews and no downloads or GPU required."
        ),
    }
]

_BUILTIN_PRESET_MAP: dict[str, dict[str, Any]] = {p["id"]: p for p in BUILTIN_MODEL_PRESETS}


def is_builtin_model_id(model_id: str | None) -> bool:
    return bool(model_id and str(model_id).strip().startswith(BUILTIN_MODEL_PREFIX))


def get_builtin_preset(model_id: str | None) -> dict[str, Any] | None:
    return _BUILTIN_PRESET_MAP.get(str(model_id or "").strip())


class NanoFlowPipelineFacade:
    """Lightweight pipeline facade wrapping NanoFlowPipeline for instant offline CPU generation."""

    def __init__(self, preset: dict[str, Any], pipeline: NanoFlowPipeline | None = None) -> None:
        self.preset = dict(preset)
        self.model_id: str = str(preset["id"])
        self.short_name: str = str(preset.get("short_name") or preset["name"])
        self.pipeline: NanoFlowPipeline = pipeline if pipeline is not None else NanoFlowPipeline()
        self.is_builtin: bool = True
        self.is_hosted: bool = False
        self.is_video_model: bool = False
        self.transformer = None
        self.unet = None
        self.vae = None
        self.tokenizer = None
        self._interrupt: bool = False

    def unload(self) -> None:
        """No GPU resources to release for built-in CPU NanoFlow."""
        self._interrupt = True
        return None


def load_builtin_model(
    model_id: str,
    emit: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[NanoFlowPipelineFacade, BackendCapabilities]:
    """Instantiate a built-in NanoFlowPipelineFacade on CPU with zero filesystem or network I/O."""
    preset = get_builtin_preset(model_id)
    if preset is None:
        known = ", ".join(p["id"] for p in BUILTIN_MODEL_PRESETS)
        raise ValueError(f"Unknown built-in model '{model_id}'. Available: {known}")

    facade = NanoFlowPipelineFacade(preset)
    caps: BackendCapabilities = build_backend_capabilities(
        pipeline_class="NanoFlowPipelineFacade",
        is_dit=False,
        is_video=False,
        is_hosted=False,
        is_builtin=True,
        short_name=facade.short_name,
        arch=preset.get("arch", "Built-in · NanoFlow CPU"),
        family="nanoflow",
        latent_channels=16,
        scheduler_class="FlowMatchHeun",
        is_flow_match=True,
        supports_prompt=True,
        supports_negative_prompt=True,
        supports_class_labels=False,
        supports_image=False,
        native_image=False,
        supports_mask=False,
        native_mask=False,
        supports_control_image=False,
        supports_strength=False,
        supports_guidance_scale=True,
        supports_size=True,
        supports_weight_inspection=False,
        supports_sculpt=False,
        default_size=int(preset.get("default_size", 128)),
        default_frames=1,
        default_fps=16,
        class_count=0,
        class_examples=[],
        call_params=["prompt", "negative_prompt", "width", "height", "steps", "guidance_scale"],
        cpu_decode_default=True,
        spatial_stride=8,
    )
    if emit:
        emit({"type": "status", "message": f"Ready — {facade.short_name} (Offline CPU)"})
    return facade, caps


def run_builtin_stream(
    facade: NanoFlowPipelineFacade,
    _capabilities: dict[str, Any],
    req: Any,
    prompts: list[str],
    _labels: list[str],
    seeds: list[int],
    width: int,
    height: int,
    steps: int,
    cancel_event: Any,
    emit: Callable[[dict[str, Any]], None],
) -> tuple[list[Image.Image], int]:
    """Generate 1..N images locally on CPU with NanoFlowPipeline and stream per-step PIL previews."""
    batch_size = len(prompts)
    num_steps = max(1, int(steps))
    total_steps = num_steps * batch_size
    out_w = max(64, min(256, (int(width) // 8) * 8))
    out_h = max(64, min(256, (int(height) // 8) * 8))
    cfg = float(getattr(req, "guidance_scale", 3.5) or 3.5)
    neg_prompt = str(getattr(req, "negative_prompt", "") or "")
    sched_raw = str(getattr(req, "scheduler", "") or "").strip().lower()
    if "euler" in sched_raw:
        sampler = "euler"
    elif "dpm" in sched_raw:
        sampler = "dpmpp_2m"
    else:
        sampler = "heun"

    placeholder = Image.new("RGB", (out_w, out_h), (14, 18, 30))
    images: list[Image.Image] = [placeholder.copy() for _ in range(batch_size)]
    t_start = time.perf_counter()

    for tile_idx in range(batch_size):
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("NanoFlow generation cancelled.")

        tile_prompt = prompts[tile_idx]
        tile_seed = int(seeds[tile_idx])
        last_step_t = time.perf_counter()

        def _on_step(
            step_i: int,
            _tile_steps: int,
            _sigma: float,
            _latent: NanoTensor,
            preview_img: Image.Image | None,
            *,
            _tile_idx: int = tile_idx,
        ) -> None:
            nonlocal last_step_t
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("NanoFlow generation cancelled.")
            now = time.perf_counter()
            step_ms = int((now - last_step_t) * 1000)
            last_step_t = now
            if preview_img is not None:
                images[_tile_idx] = preview_img
            global_step = _tile_idx * num_steps + step_i
            emit(
                {
                    "type": "step",
                    "run_id": req.run_id,
                    "step": global_step,
                    "total_steps": total_steps,
                    "stage": "preview",
                    "decoder": "tiny_cpu",
                    "elapsed_ms": int((now - t_start) * 1000),
                    "step_ms": step_ms,
                    "is_video": False,
                    "pil_images": list(images),
                }
            )

        res = facade.pipeline.generate(
            tile_prompt,
            negative_prompt=neg_prompt,
            width=out_w,
            height=out_h,
            steps=num_steps,
            cfg=cfg,
            seed=tile_seed,
            sampler=sampler,
            on_step=_on_step,
            cancel_event=cancel_event,
        )
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("NanoFlow generation cancelled.")
        images[tile_idx] = res.image

    return images, total_steps


def generate_nano_image(
    prompt: str | NanoGenerationConfig = _UNSET,
    *,
    config: NanoGenerationConfig | None = None,
    request: NanoGenerationConfig | None = None,
    negative_prompt: str = _UNSET,
    width: int = _UNSET,
    height: int = _UNSET,
    steps: int = _UNSET,
    cfg: float = _UNSET,
    seed: int = _UNSET,
    sampler: str = _UNSET,
    shift: float = _UNSET,
    strict_latent_decode: bool = _UNSET,
) -> NanoGenerationResult:
    """Convenience one-shot entry point for pure-Python + Pillow image generation."""
    resolved = _resolve_nano_generation_config(
        "generate_nano_image",
        prompt,
        config=config,
        request=request,
        negative_prompt=negative_prompt,
        width=width,
        height=height,
        steps=steps,
        cfg=cfg,
        seed=seed,
        sampler=sampler,
        shift=shift,
        strict_latent_decode=strict_latent_decode,
    )
    pipe = NanoFlowPipeline()
    return pipe.generate(resolved)


