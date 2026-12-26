"""End-to-end pure-Python + Pillow flow-matching pipeline and fidelity post-processing."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
import math
import sys
import time
from typing import Any

from PIL import Image, ImageEnhance, ImageFilter

from ..tiny_cpu_decode.tiered_decoder import TieredTinyCPUDecoder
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


class NanoFlowPipeline:
    """
    Complete pure-Python + Pillow end-to-end flow-matching image generation pipeline.
    Requires ZERO GPU, ZERO PyTorch, and ZERO NumPy.
    """

    def __init__(self, *, enhance_decode: bool = True) -> None:
        self.encoder = NanoPromptEncoder()
        self.model = NanoFlowModel(latent_channels=16, embed_dim=64)
        self.decoder = TieredTinyCPUDecoder(family="wan21", tier="micro", enhance=enhance_decode)

    @property
    def resident_bytes(self) -> int:
        return self.model.resident_bytes + self.decoder.resident_bytes

    def generate(
        self,
        prompt: str,
        *,
        negative_prompt: str = "",
        width: int = 512,
        height: int = 512,
        steps: int = 8,
        cfg: float = 4.0,
        seed: int = 42,
        sampler: str = "heun",
        shift: float = 3.0,
        strict_latent_decode: bool = False,
        on_step: Callable[[int, int, float, NanoTensor, Image.Image | None], None] | None = None,
    ) -> NanoGenerationResult:
        """
        Run end-to-end flow-matching image generation on CPU using Python 3.12 + Pillow.

        Args:
            prompt: Positive text prompt describing the scene.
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

        pkg = sys.modules.get("native_runtime.nano_flow")
        synth_prior = (
            getattr(pkg, "_synthesize_prior_latent", _synthesize_prior_latent)
            if pkg is not None
            else _synthesize_prior_latent
        )

        # 1) Prompt encoding + latent prior conditioning
        t_enc_start = time.perf_counter()
        cond_pos = self.encoder.encode(prompt, is_negative=False)
        prior_pos = synth_prior(cond_pos, lat_h, lat_w, seed=seed)
        cond_neg: NanoPromptConditioning | None = None
        prior_neg: NanoTensor | None = None
        if use_cfg:
            cond_neg = self.encoder.encode(negative_prompt, is_negative=True)
            prior_neg = synth_prior(cond_neg, lat_h, lat_w, seed=seed + 1337)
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

            if sampler_key == "heun" and sig_next > 1e-4:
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

            if on_step is not None:
                x_lat.data = _f_planes_to_tensor_data(x_planes)
                prev_pils, _ = self.decoder.decode_preview(x_lat, width=out_w, height=out_h)
                on_step(step_idx + 1, num_steps, sig_next, x_lat, prev_pils[0] if prev_pils else None)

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
            prompt=prompt,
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


def generate_nano_image(
    prompt: str,
    *,
    negative_prompt: str = "",
    width: int = 512,
    height: int = 512,
    steps: int = 8,
    cfg: float = 4.0,
    seed: int = 42,
    sampler: str = "heun",
    strict_latent_decode: bool = False,
) -> NanoGenerationResult:
    """Convenience one-shot entry point for pure-Python + Pillow image generation."""
    pipe = NanoFlowPipeline()
    return pipe.generate(
        prompt,
        negative_prompt=negative_prompt,
        width=width,
        height=height,
        steps=steps,
        cfg=cfg,
        seed=seed,
        sampler=sampler,
        strict_latent_decode=strict_latent_decode,
    )
