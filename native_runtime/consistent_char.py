"""
Native Consistent-Character & Comic Panel Sampler for CosmosImageDiT (Zero Training).

Uses position-free Shared Self-Attention KV Injection (ConsiStory / StoryDiffusion-inspired):
  - Early denoising steps & early DiT blocks stay completely unshared so every panel obeys
    its own pose, camera angle, framing, and background layout (zero layout cloning!).
  - Mid-to-late blocks inject position-free semantic (K_ref, V_ref) from either Panel 0
    (self-anchored comic page / character sheet) or a pinned external Reference Character Image
    (cross-page continuity across separate runs!).
"""
from __future__ import annotations

import math
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw

from domain_types import ModelFamily, PreviewDecoder, StreamEventType
from .backend import (
    _AsyncFramePresenter,
    _ensure_facade_vae,
    _get_facade_cpu_decoder,
    _resolve_native_cpu_decode,
)
from .cosmos_dit import CosmosImageDiT
from .sampler import CancelledError, _UNSET, _make_seeded_noise, build_flow_sigmas
from .wan_vae import latent_to_rgb_uint8_gpu


@dataclass(frozen=True)
class ConsistentPanelConfig:
    """Immutable configuration for `run_consistent_cosmos_panels`."""

    panel_prompts: Sequence[str]
    character_prompt: str
    negative_prompt: str
    seeds: Sequence[int]
    width: int = 512
    height: int = 512
    steps: int = 18
    cfg: float = 4.5
    consistency: float = 0.65
    layout_steps: int = 2
    style: str = "concat_rope"
    position_free: bool | None = None
    chunk_size: int = 2
    run_id: str = "comic"


@contextmanager
def _shared_kv_context(
    dit: CosmosImageDiT,
    mode: str,
    bank: dict[int, tuple[torch.Tensor, torch.Tensor]],
    start_block: int,
    end_block: int,
    *,
    style: str = "hybrid",
    position_free: bool = True,
    alpha: float = 0.35,
    ref_bias: float = -0.35,
    inject_count: int | None = None,
) -> Iterator[None]:
    """Temporarily attach shared KV config to selected DiT self-attention blocks."""
    n_b = len(dit.blocks)
    b0 = max(0, min(n_b, int(start_block)))
    b1 = max(b0, min(n_b, int(end_block)))
    try:
        for bi in range(b0, b1):
            dit.blocks[bi].self_attn._shared_kv = {
                "mode": mode,
                "block_idx": bi,
                "bank": bank,
                "style": style,
                "position_free": position_free,
                "alpha": alpha,
                "ref_bias": ref_bias,
                "inject_count": inject_count,
            }
        yield
    finally:
        for blk in dit.blocks:
            blk.self_attn._shared_kv = None


def _consistency_to_params(consistency: float, num_blocks: int, style: str = "concat_rope") -> tuple[int, int, float, float]:
    """
    Empirically calibrated mapping from consistency slider [0.0 .. 1.0] to:
      (start_block, end_block, ref_bias, blend_alpha)
    Tested on Cosmos Image DiT across 4-panel comics & cross-page references:
      - concat_rope @ c=0.65 -> blocks [8..26], ref_bias=-1.05 (razor-sharp bg + strong identity, zero pose lock)
      - blend       @ c=0.65 -> blocks [6..26], alpha=0.19     (position-free, ideal for extreme angles / cross-page ref)
    """
    c = max(0.0, min(1.0, float(consistency)))
    if style == "blend":
        start_frac = 0.30 - 0.14 * c    # blocks ~5..9 out of 28
        start_block = max(2, min(num_blocks - 4, int(round(num_blocks * start_frac))))
        end_block = max(start_block + 2, num_blocks - 2)
        alpha = 0.06 + 0.20 * c         # 0.06..0.26 (0.19 @ c=0.65)
        ref_bias = 0.0
        return start_block, end_block, ref_bias, alpha

    # Default: concat_rope (unified RoPE SDPA with calibrated ref logit bias)
    start_frac = 0.38 - 0.14 * c        # blocks ~7..11 out of 28 (~8 @ c=0.65)
    start_block = max(4, min(num_blocks - 4, int(round(num_blocks * start_frac))))
    end_block = max(start_block + 2, num_blocks - 2)
    ref_bias = -1.75 + 1.05 * c         # -1.75 @ c=0 -> -1.07 @ c=0.65 -> -0.70 @ c=1.0
    alpha = 0.0
    return start_block, end_block, ref_bias, alpha


def compose_comic_page(
    panels: list[Image.Image],
    *,
    cols: int = 2,
    gutter: int = 16,
    outer_pad: int = 20,
    border: int = 3,
    bg_color: tuple[int, int, int] = (14, 16, 24),
    border_color: tuple[int, int, int] = (232, 236, 246),
    labels: list[str] | None = None,
) -> Image.Image:
    """Arrange generated panels into a crisp comic book page / character sheet PNG."""
    if not panels:
        return Image.new("RGB", (512, 512), bg_color)
    n = len(panels)
    cols = max(1, min(cols, n))
    rows = math.ceil(n / cols)
    pw, ph = panels[0].size
    total_w = outer_pad * 2 + cols * pw + (cols - 1) * gutter
    total_h = outer_pad * 2 + rows * ph + (rows - 1) * gutter
    page = Image.new("RGB", (total_w, total_h), bg_color)
    draw = ImageDraw.Draw(page)
    for i, im in enumerate(panels):
        r, c = divmod(i, cols)
        x0 = outer_pad + c * (pw + gutter)
        y0 = outer_pad + r * (ph + gutter)
        if im.size != (pw, ph):
            im = im.resize((pw, ph), Image.Resampling.LANCZOS)
        if border > 0:
            draw.rectangle(
                [x0 - border, y0 - border, x0 + pw + border - 1, y0 + ph + border - 1],
                fill=border_color,
            )
        page.paste(im, (x0, y0))
        if labels and i < len(labels) and labels[i]:
            lbl = labels[i][:44]
            bw = min(pw - 12, max(64, len(lbl) * 7 + 16))
            draw.rectangle([x0 + 6, y0 + 6, x0 + 6 + bw, y0 + 26], fill=(10, 12, 20))
            draw.text((x0 + 12, y0 + 10), lbl, fill=(240, 244, 255))
    return page


def run_consistent_cosmos_panels(
    facade: Any,
    *,
    config: ConsistentPanelConfig | None = None,
    panel_prompts: Sequence[str] = _UNSET,
    character_prompt: str = _UNSET,
    negative_prompt: str = _UNSET,
    seeds: Sequence[int] = _UNSET,
    width: int = _UNSET,
    height: int = _UNSET,
    steps: int = _UNSET,
    cfg: float = _UNSET,
    consistency: float = _UNSET,
    layout_steps: int = _UNSET,
    style: str = _UNSET,
    position_free: bool | None = _UNSET,
    reference_pil: Image.Image | None = None,
    chunk_size: int = _UNSET,
    preview_decoder: str | None = None,
    result_meta: dict[str, Any] | None = None,
    cancel_event: Any = None,
    emit: Callable[[dict[str, Any]], None] | None = None,
    run_id: str = _UNSET,
) -> list[Image.Image]:
    """
    Generate N consistent comic panels / character sheet views on a loaded CosmosImageDiT facade.
    Streams live step previews via `emit` if provided and returns final PIL images using either
    Tiny CPU Decode or full 2D WanVAE depending on device and `preview_decoder`.
    """
    legacy_config_args = {
        "panel_prompts": panel_prompts,
        "character_prompt": character_prompt,
        "negative_prompt": negative_prompt,
        "seeds": seeds,
        "width": width,
        "height": height,
        "steps": steps,
        "cfg": cfg,
        "consistency": consistency,
        "layout_steps": layout_steps,
        "style": style,
        "position_free": position_free,
        "chunk_size": chunk_size,
        "run_id": run_id,
    }
    if config is not None:
        if not isinstance(config, ConsistentPanelConfig):
            raise TypeError(f"config must be a ConsistentPanelConfig instance, got {type(config).__name__}")
        provided = [k for k, v in legacy_config_args.items() if v is not _UNSET]
        if provided:
            raise TypeError(
                f"Cannot specify both 'config' and legacy panel argument(s): {', '.join(provided)}"
            )
        resolved = config
    else:
        required = ("panel_prompts", "character_prompt", "negative_prompt", "seeds")
        missing = [k for k in required if legacy_config_args[k] is _UNSET]
        if missing:
            raise TypeError(
                f"run_consistent_cosmos_panels() missing required keyword-only argument(s): {', '.join(missing)}"
            )
        optional_kwargs = {
            k: v
            for k, v in legacy_config_args.items()
            if k not in required and v is not _UNSET
        }
        resolved = ConsistentPanelConfig(
            panel_prompts=panel_prompts,
            character_prompt=character_prompt,
            negative_prompt=negative_prompt,
            seeds=seeds,
            **optional_kwargs,
        )

    panel_prompts = resolved.panel_prompts
    character_prompt = resolved.character_prompt
    negative_prompt = resolved.negative_prompt
    seeds = resolved.seeds
    width = resolved.width
    height = resolved.height
    steps = resolved.steps
    cfg = resolved.cfg
    consistency = resolved.consistency
    layout_steps = resolved.layout_steps
    style = resolved.style
    position_free = resolved.position_free
    chunk_size = resolved.chunk_size
    run_id = resolved.run_id
    if not isinstance(facade.dit, CosmosImageDiT):
        raise ValueError("Consistent Character workflow requires a native Cosmos Image DiT checkpoint.")

    n_panels = len(panel_prompts)
    if n_panels == 0:
        return []
    width = max(16, (int(width) // 16) * 16)
    height = max(16, (int(height) // 16) * 16)
    steps = max(4, min(60, int(steps)))
    cfg = float(cfg)
    consistency = max(0.0, min(1.0, float(consistency)))
    layout_steps = max(0, min(steps - 1, int(layout_steps)))
    lh, lw = height // 8, width // 8

    device = facade.device
    dtype = facade.dtype
    use_tiny_cpu = _resolve_native_cpu_decode(facade, SimpleNamespace(preview_decoder=preview_decoder))
    cpu_decoder = _get_facade_cpu_decoder(facade, family=ModelFamily.WAN21) if use_tiny_cpu else None
    sigmas = build_flow_sigmas(steps, shift=3.0, schedule="simple")
    t_start = time.perf_counter()
    last_emit_t = t_start

    # 1) Encode per-panel positive prompts + anchor prompt + shared negative prompt
    pos_list = [facade.encode_prompt_cached(p) for p in panel_prompts]
    neg_one = facade.encode_prompt_cached(negative_prompt.strip())

    ref_lat_in: torch.Tensor | None = None
    ref_pos_cpu: torch.Tensor | None = None
    if reference_pil is not None:
        vae_mod = _ensure_facade_vae(facade, emit=emit)
        if vae_mod is None:
            raise FileNotFoundError(
                "Full Wan/Qwen VAE (qwen_image_vae.safetensors) is required to encode a reference image."
            )
        facade._move_only("vae")
        arr = np.asarray(reference_pil.convert("RGB").resize((width, height), Image.Resampling.LANCZOS), dtype=np.float32) / 127.5 - 1.0
        img_t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).unsqueeze(2).to(device=device, dtype=dtype)
        with torch.inference_mode():
            enc = vae_mod.encode(img_t).float()
            ref_lat_in = facade.latent_fmt.process_in(enc).cpu()
        ref_pos_cpu = facade.encode_prompt_cached(character_prompt.strip() or panel_prompts[0])

    # Move text encoder off GPU & keep DiT resident
    if device.type == "cuda" and facade._module_on_gpu(facade.text_encoder):
        facade.text_encoder.to("cpu")
        torch.cuda.empty_cache()
    facade._move_only("dit")

    pos_gpu = [p.to(device=device, dtype=dtype) for p in pos_list]
    neg_gpu = neg_one.to(device=device, dtype=dtype)
    ref_pos_gpu = ref_pos_cpu.to(device=device, dtype=dtype) if ref_pos_cpu is not None else None
    ref_lat_gpu = ref_lat_in.to(device=device, dtype=torch.float32) if ref_lat_in is not None else None
    ref_noise = (
        _make_seeded_noise((1, 16, 1, lh, lw), [int(seeds[0]) + 9991], offset=0).to(device=device, dtype=torch.float32)
        if ref_lat_gpu is not None
        else None
    )

    # Initialize per-panel noise latents on GPU
    xs = [
        _make_seeded_noise((1, 16, 1, lh, lw), [int(seeds[i])], offset=0).to(device=device, dtype=torch.float32)
        for i in range(n_panels)
    ]

    num_blocks = len(facade.dit.blocks)
    if position_free is None:
        position_free = (style == "blend")
    start_blk, end_blk, ref_bias, blend_alpha = _consistency_to_params(consistency, num_blocks, style=style)
    polish_cutoff = steps - 2 if (style == "blend" and steps >= 10) else steps
    has_tae = (not use_tiny_cpu) and (facade.tae is not None)
    presenter: _AsyncFramePresenter | None = _AsyncFramePresenter(emit) if emit is not None else None

    def _emit_step(lat_list: list[torch.Tensor], step_num: float, stage: str) -> None:
        nonlocal last_emit_t
        if presenter is None or (cancel_event is not None and cancel_event.is_set()):
            return
        cat_lat = torch.cat(lat_list, dim=0)
        u8_gpu: torch.Tensor | None = None
        pils: list[Image.Image] | None = None
        if use_tiny_cpu and cpu_decoder is not None:
            pils, dec_name = cpu_decoder.decode_preview(cat_lat, width, height, max_preview_side=256)
        elif has_tae and step_num > 0:
            dec_name = PreviewDecoder.TAEW21
            if hasattr(facade.tae, "decode_to_uint8_gpu"):
                with torch.inference_mode():
                    u8_gpu = facade.tae.decode_to_uint8_gpu(
                        cat_lat.detach().to(device=device, dtype=dtype)
                    )
            else:
                pils = facade.tae.decode_to_pils(cat_lat.detach().to(device=device, dtype=dtype))
        else:
            u8_gpu = latent_to_rgb_uint8_gpu(cat_lat, width, height, max_preview_side=256)
            dec_name = PreviewDecoder.LATENT_RGB
        now = time.perf_counter()
        step_ms = int((now - last_emit_t) * 1000)
        last_emit_t = now
        ev: dict[str, Any] = {
            "type": StreamEventType.STEP,
            "run_id": run_id,
            "step": step_num,
            "total_steps": steps,
            "stage": stage,
            "decoder": dec_name,
            "elapsed_ms": int((now - t_start) * 1000),
            "step_ms": step_ms,
            "is_video": False,
        }
        if u8_gpu is not None:
            presenter.submit_gpu_uint8(u8_gpu, ev)
        elif pils is not None:
            presenter.submit_pils(pils, ev)

    try:
        _emit_step(xs, 0, "noise")

        with torch.inference_mode():
            for g_step in range(steps):
                if cancel_event is not None and cancel_event.is_set():
                    raise CancelledError("Cancelled")

                sigma = float(sigmas[g_step])
                sigma_next = float(sigmas[g_step + 1])
                t_one = torch.full((1,), sigma, device=device, dtype=torch.float32)

                use_share = (consistency > 0.01) and (g_step >= layout_steps) and (g_step < polish_cutoff)
                kv_bank: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
                denoised_step: list[torch.Tensor] = [xs[i] for i in range(n_panels)]

                # Step A: Record anchor KV bank (either external ref image or Panel 0)
                start_panel_idx = 0
                if use_share and ref_lat_gpu is not None and ref_noise is not None and ref_pos_gpu is not None:
                    # Forward noised clean reference image at exact current flow sigma
                    x_ref = sigma * ref_noise + (1.0 - sigma) * ref_lat_gpu
                    with _shared_kv_context(
                        facade.dit, "record", kv_bank, start_blk, end_blk,
                        style=style, position_free=position_free, alpha=blend_alpha, ref_bias=ref_bias,
                    ):
                        _ = facade.dit(x_ref.to(dtype=dtype), t_one, ref_pos_gpu)
                    start_panel_idx = 0
                elif use_share:
                    # Self-anchored: Panel 0 runs pure & records its K,V for Panels 1..N-1
                    x0_dt = xs[0].to(dtype=dtype)
                    if cfg > 1.01:
                        t_two = torch.full((2,), sigma, device=device, dtype=torch.float32)
                        try:
                            with _shared_kv_context(
                                facade.dit, "record", kv_bank, start_blk, end_blk,
                                style=style, position_free=position_free, alpha=blend_alpha, ref_bias=ref_bias,
                            ):
                                v_both0 = facade.dit(
                                    torch.cat([x0_dt, x0_dt], dim=0),
                                    t_two,
                                    torch.cat([pos_gpu[0], neg_gpu], dim=0),
                                ).float()
                            v_pos0, v_neg0 = v_both0.chunk(2, dim=0)
                        except torch.cuda.OutOfMemoryError:
                            kv_bank.clear()
                            torch.cuda.empty_cache()
                            with _shared_kv_context(
                                facade.dit, "record", kv_bank, start_blk, end_blk,
                                style=style, position_free=position_free, alpha=blend_alpha, ref_bias=ref_bias,
                            ):
                                v_pos0 = facade.dit(x0_dt, t_one, pos_gpu[0]).float()
                            v_neg0 = facade.dit(x0_dt, t_one, neg_gpu).float()
                        x0_pos0 = xs[0] - sigma * v_pos0
                        x0_neg0 = xs[0] - sigma * v_neg0
                        d0 = x0_neg0 + cfg * (x0_pos0 - x0_neg0)
                    else:
                        with _shared_kv_context(
                            facade.dit, "record", kv_bank, start_blk, end_blk,
                            style=style, position_free=position_free, alpha=blend_alpha, ref_bias=ref_bias,
                        ):
                            v_pos0 = facade.dit(x0_dt, t_one, pos_gpu[0]).float()
                        d0 = xs[0] - sigma * v_pos0
                    denoised_step[0] = d0
                    start_panel_idx = 1

                # Step B: Denoise remaining panels in VRAM-safe chunks (with KV injection on positive pass!)
                rem = list(range(start_panel_idx, n_panels))
                cs = max(1, int(chunk_size))
                for ci in range(0, len(rem), cs):
                    if cancel_event is not None and cancel_event.is_set():
                        raise CancelledError("Cancelled")
                    idxs = rem[ci : ci + cs]
                    bs = len(idxs)
                    x_b = torch.cat([xs[k] for k in idxs], dim=0)
                    x_b_dt = x_b.to(dtype=dtype)
                    pos_b = torch.cat([pos_gpu[k] for k in idxs], dim=0)
                    t_b = torch.full((bs,), sigma, device=device, dtype=torch.float32)
                    inject_active = bool(use_share and kv_bank)

                    if cfg > 1.01:
                        neg_b = neg_gpu.expand(bs, -1, -1)
                        try:
                            x_both = torch.cat([x_b_dt, x_b_dt], dim=0)
                            t_both = torch.cat([t_b, t_b], dim=0)
                            cond_both = torch.cat([pos_b, neg_b], dim=0)
                            if inject_active:
                                with _shared_kv_context(
                                    facade.dit, "inject", kv_bank, start_blk, end_blk,
                                    style=style, position_free=position_free, alpha=blend_alpha, ref_bias=ref_bias,
                                    inject_count=bs,
                                ):
                                    v_both = facade.dit(x_both, t_both, cond_both).float()
                            else:
                                v_both = facade.dit(x_both, t_both, cond_both).float()
                            v_pos, v_neg = v_both.chunk(2, dim=0)
                        except torch.cuda.OutOfMemoryError:
                            torch.cuda.empty_cache()
                            if inject_active:
                                with _shared_kv_context(
                                    facade.dit, "inject", kv_bank, start_blk, end_blk,
                                    style=style, position_free=position_free, alpha=blend_alpha, ref_bias=ref_bias,
                                ):
                                    v_pos = facade.dit(x_b_dt, t_b, pos_b).float()
                            else:
                                v_pos = facade.dit(x_b_dt, t_b, pos_b).float()
                            v_neg = facade.dit(x_b_dt, t_b, neg_b).float()

                        x0_pos = x_b - sigma * v_pos
                        x0_neg = x_b - sigma * v_neg
                        d_b = x0_neg + cfg * (x0_pos - x0_neg)
                    else:
                        if inject_active:
                            with _shared_kv_context(
                                facade.dit, "inject", kv_bank, start_blk, end_blk,
                                style=style, position_free=position_free, alpha=blend_alpha, ref_bias=ref_bias,
                            ):
                                v_pos = facade.dit(x_b_dt, t_b, pos_b).float()
                        else:
                            v_pos = facade.dit(x_b_dt, t_b, pos_b).float()
                        d_b = x_b - sigma * v_pos

                    for loc_i, pan_i in enumerate(idxs):
                        denoised_step[pan_i] = d_b[loc_i : loc_i + 1]

                # Free per-step KV bank immediately
                kv_bank.clear()

                # Step C: Deterministic Euler update
                for i in range(n_panels):
                    if sigma_next <= 1e-6:
                        xs[i] = denoised_step[i]
                    else:
                        d = (xs[i] - denoised_step[i]) / max(sigma, 1e-6)
                        xs[i] = xs[i] + d * (sigma_next - sigma)

                step_done = g_step + 1
                if step_done < steps:
                    _emit_step(denoised_step, step_done, "consistent" if use_share else "layout")

        # 4) Final panel decode: Tiny CPU Decoder on GPU-less/tiny_cpu mode, else full 2D WanVAE (1 panel at a time!)
        final_pils: list[Image.Image] = []
        if use_tiny_cpu and cpu_decoder is not None:
            final_lats_in = [x_i.detach().cpu() for x_i in xs]
            del pos_gpu, neg_gpu, ref_pos_gpu, ref_lat_gpu, ref_noise, xs
            final_decoder = cpu_decoder.active_tier_name
            for z_in in final_lats_in:
                panel_pils, final_decoder = cpu_decoder.decode_final(z_in, width=width, height=height, normalized=True)
                final_pils.extend(panel_pils)
        else:
            final_lats_out = [facade.latent_fmt.process_out(x_i).detach().cpu() for x_i in xs]
            del pos_gpu, neg_gpu, ref_pos_gpu, ref_lat_gpu, ref_noise, xs
            vae_mod = _ensure_facade_vae(facade, emit=emit)
            if vae_mod is None:
                raise FileNotFoundError(
                    "Full Wan/Qwen VAE (qwen_image_vae.safetensors) is required for Full VAE decode."
                )
            facade._move_only("vae")
            final_decoder = PreviewDecoder.VAE
            with torch.inference_mode():
                for z_out in final_lats_out:
                    dec = vae_mod.decode_2d(z_out.squeeze(2).to(device=device, dtype=dtype))
                    arr = ((dec[0].float().clamp(-1.0, 1.0) + 1.0) * 127.5).to(torch.uint8).permute(1, 2, 0).cpu().numpy()
                    final_pils.append(Image.fromarray(arr))
        if result_meta is not None:
            result_meta["decoder"] = final_decoder
        return final_pils
    finally:
        if presenter is not None:
            presenter.flush()
