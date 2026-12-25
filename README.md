# Magic Mirror

Live streaming diffusion & **Diffusion Transformer (DiT)** studio, **Cosmos / Wan** video & comic workbench, and **3D Model Viewer** that displays images and video frames **as the model visualizes and refines them step-by-step**, in **1×1**, **2×2**, or **3×3 parallel grid** mode.

## Modular 5-Tab Desktop Studio (`magic_mirror.py`)

`magic_mirror.py` launches the native PySide6 desktop studio (extensible via `tabs/`):

1. **Image Generation** (`tabs/image_tab.py`) — Full-canvas live streaming image studio (1×1..N×N grid, img2img, inpaint mask, Model Insights drawer, A/B compare).
2. **Video Generation** (`tabs/video_tab.py`) — Dedicated temporal diffusion studio for Cosmos-Predict2 and Wan 2.x (Frames, FPS, T2V & I2V start frame, Model Insights, MP4/GIF export).
3. **Comic & Sheet** (`tabs/comic_tab.py`) — Consistent multi-panel character sheets and storyboards using zero-training Shared Self-Attention KV Injection & Reference Lock.
4. **Model Viewer 3D** (`tabs/model_viewer_tab.py`, `brain3d.py`) — Interactive 3D Embedding Atlas word-search heatmap, 2D Brain X-Ray, and Reverse Model Dictionary.
5. **Negative Sculpt** (`tabs/sculpt_tab.py`, `xray.py`) — Closed-form Negative Concept LoRA (`.safetensors`) builder and interactive attention-head dampening.

## Universal DiT, Native Runtime & Multimodal Input Support

- **Any Hugging Face `diffusers` model or DiT architecture**:
  - **Text-to-Image DiTs & UNets**: FLUX.1, SD 3 / 3.5 (MMDiT), PixArt-Σ, Sana (32-ch linear DiT), AuraFlow, Hunyuan-DiT, Lumina, SD 1.5, SDXL, SDXL-Turbo, SD-Turbo.
  - **Class-Conditional DiTs**: `facebook/DiT-XL-2-256` & `facebook/DiT-XL-2-512` (live ImageNet class autocomplete, numeric class IDs, or comma-separated multi-class 3×3 grids).
  - **Image-to-Image & Edit DiTs**: Upload, drop, or feed back any generated tile as an input image (auto-switches T2I models via zero-copy `AutoPipelineForImage2Image.from_pipe`, or uses native edit pipelines like `FLUX.1-Kontext`).
  - **Inpainting DiTs**: Paint a mask directly over the input image (auto-switches via `AutoPipelineForInpainting.from_pipe` or native fill/inpaint DiTs like `FLUX.1-Fill`).
  - **Control / Conditioning DiTs**: Dedicated Control Image slot + conditioning scale for ControlNet / FLUX-Depth / FLUX-Canny pipelines.
  - **Arbitrary Custom Pipeline Kwargs**: Automatic `inspect.signature(pipe.__call__)` introspection + Custom DiT Kwargs JSON editor.
- **Offline Pure-PyTorch Local Runtime (`native_runtime/`)**:
  - Direct `.safetensors` and GGUF (`Q8_0` / `Q4_0` / `F16` / `BF16`) execution for NVIDIA Cosmos-Predict2 (Image & Video2World), Wan 2.1 / Wan 2.2 TI2V-5B, Qwen3-0.6B, Old T5-XXL, UMT5-XXL, TAEW2.1, and LiteCa feature caching.
- **Universal Live Step Streaming**:
  - Hooks `scheduler.step` + `transformer`/`unet` pre-hook (`with_kwargs=True`), so **every** diffusers pipeline streams live — even ones without `callback_on_step_end` (like `DiTPipeline` and `PixArtSigmaPipeline`).
  - Computes exact **`x₀` Mental Image** for **Flow-Matching DiTs** ($x_0 = x_t - \sigma_t \cdot v$) as well as classic noise-prediction schedulers.
  - Automatically unpacks 3D packed DiT latents (e.g. FLUX `[B, L, 64]`), supports 4-ch / 16-ch / 32-ch / arbitrary-channel Latent RGB, pixel-space DiTs, and auto-matches `taesd` / `taesdxl` / `taesd3` / `taef1`.
  - Auto-selects `bfloat16` for DiTs and auto-enables CPU offload when a large DiT (e.g. 12B FLUX) exceeds free GPU VRAM.

## Quick Start

### 1. Install Dependencies (`uv`)

`pyproject.toml` targets Python 3.12 (`>=3.12,<3.13`) and configures `uv` with the PyTorch ROCm 6.4 index for Linux `x86_64`:

```bash
uv sync
```

### 2. Launch the Desktop Studio

Run from the repository root using either launcher script (both resolve the repository directory automatically and launch `magic_mirror.py` via `.venv/bin/python` or `uv run python`):

```bash
./magic-mirror.sh
```

`./app.sh` is a convenience wrapper that delegates directly to `./magic-mirror.sh`:

```bash
./app.sh
```

> **Note:** The legacy `--classic` flag (`viewer.py`) is deprecated and has been unified into `magic_mirror.py`. Passing `--classic` to `./magic-mirror.sh` prints a deprecation warning and launches `magic_mirror.py`.

### 3. Run Tests (`pytest`)

Run the automated unit, regression, and headless PySide6 test suite in `tests/`:

```bash
QT_QPA_PLATFORM=offscreen uv run python -m pytest
```

Or with an activated virtual environment:

```bash
QT_QPA_PLATFORM=offscreen python -m pytest -v
```

## Repository Layout

- `magic_mirror.py` — Active 5-tab PySide6 desktop studio entry point (`viewer.py` is deprecated).
- `engine.py` & `ext_backend.py` — Diffusion orchestration, `CATALOG_MODEL_PRESETS`, live streaming hooks, and optional external backend.
- `tabs/` — Modular workspace tabs (`image_tab.py`, `video_tab.py`, `comic_tab.py`, `model_viewer_tab.py`, `sculpt_tab.py`) and shared widgets.
- `native_runtime/` — Offline pure-PyTorch Cosmos, Wan 2.1/2.2, GGUF, LiteCa, and text/VAE runtimes.
- `xray.py`, `reverse_lens.py`, `model_atlas.py`, `model_forensics.py`, `prompt_probe.py`, `brain3d.py` — Interpretability, weight forensics, prompt probing (`PROMPT_FAMILY_PRESETS`), and 3D visualization.
- `tests/` — Automated unit and headless Qt test suite.
- `scripts/` — Local discovery benchmarks (`benchmark_discovery.py`).

For a complete subsystem and module reference, see [`ARCHITECTURE.md`](ARCHITECTURE.md) and [`AGENTS.md`](AGENTS.md).

