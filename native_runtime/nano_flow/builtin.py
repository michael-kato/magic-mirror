"""Built-in offline CPU NanoFlow presets, pipeline facade, and live-streaming runner."""
from __future__ import annotations

from collections.abc import Callable
import time
from typing import Any

from PIL import Image

from .pipeline import NanoFlowPipeline
from .tensor import NanoTensor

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
) -> tuple[NanoFlowPipelineFacade, dict[str, Any]]:
    """Instantiate a built-in NanoFlowPipelineFacade on CPU with zero filesystem or network I/O."""
    preset = get_builtin_preset(model_id)
    if preset is None:
        known = ", ".join(p["id"] for p in BUILTIN_MODEL_PRESETS)
        raise ValueError(f"Unknown built-in model '{model_id}'. Available: {known}")

    facade = NanoFlowPipelineFacade(preset)
    caps: dict[str, Any] = {
        "pipeline_class": "NanoFlowPipelineFacade",
        "is_dit": False,
        "is_video": False,
        "is_hosted": False,
        "is_builtin": True,
        "short_name": facade.short_name,
        "arch": preset.get("arch", "Built-in · NanoFlow CPU"),
        "family": "nanoflow",
        "latent_channels": 16,
        "scheduler_class": "FlowMatchHeun",
        "is_flow_match": True,
        "supports_prompt": True,
        "supports_negative_prompt": True,
        "supports_class_labels": False,
        "supports_image": False,
        "native_image": False,
        "supports_mask": False,
        "native_mask": False,
        "supports_control_image": False,
        "supports_strength": False,
        "supports_guidance_scale": True,
        "supports_size": True,
        "default_size": int(preset.get("default_size", 128)),
        "default_frames": 1,
        "default_fps": 16,
        "class_count": 0,
        "class_examples": [],
        "cpu_decode_default": True,
        "spatial_stride": 8,
    }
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
