# Magic Mirror

Live streaming diffusion & **Diffusion Transformer (DiT)** studio, **Wan 2.x** video & **Cosmos** comic workbench, and **3D Model Viewer** that displays images and video frames **as the model visualizes and refines them step-by-step**, in **1×1**, **2×2**, or **3×3 parallel grid** mode.

## Modular 7-Tab Desktop Studio (`magic_mirror.py`)

`magic_mirror.py` launches the native PySide6 desktop studio (extensible via `tabs/`):

1. **Image Generation** (`tabs/image_tab.py`) — Full-canvas live streaming image studio (1×1..N×N grid, img2img, inpaint mask, Model Insights drawer, A/B compare, free zero-signup hosted models & Model Hub downloader).
2. **Video Generation** (`tabs/video_tab.py`) — Dedicated temporal diffusion studio for Wan 2.x (Frames, FPS, T2V & I2V start frame, Model Insights, MP4/GIF export).
3. **Video Redraw** (`tabs/video_redraw_tab.py`, `engine_core/video_redraw.py`) — Redraw every N-th frame of an input video with an image diffusion model and re-mux original audio.
4. **Comic & Sheet** (`tabs/comic_tab.py`) — Consistent multi-panel character sheets and storyboards using zero-training Shared Self-Attention KV Injection & Reference Lock.
5. **Model Viewer 3D** (`tabs/model_viewer_tab.py`, `brain3d.py`) — Interactive 3D Embedding Atlas word-search heatmap, 2D Brain X-Ray, and Reverse Model Dictionary.
6. **Negative Sculpt** (`tabs/sculpt_tab.py`, `xray.py`) — Closed-form Negative Concept LoRA (`.safetensors`) builder and interactive attention-head dampening.
7. **Prompt Generator** (`tabs/prompt_generator_tab.py`, `prompt_generator.py`) — Weight-driven 10-category prompt generator and orthogonal style presets computed from loaded model cross-attention weights.

## Universal DiT, Native Runtime & Multimodal Input Support

- **Any Hugging Face `diffusers` model or DiT architecture**:
  - **Text-to-Image & Image-to-Video**: SDXL, NVIDIA Cosmos, Wan 2.2, FLUX.1, SD 3 / 3.5 (MMDiT), PixArt-Σ, Sana, and other Hugging Face `diffusers` pipelines.
  - **Image-to-Image, Inpainting & Control**: Upload, drop, or feed back any generated tile as an input image, paint an inpainting mask, or pass custom pipeline kwargs.
- **Free Zero-Signup Hosted Models & Model Hub (`hosted_backend.py`, `model_hub.py`)**:
  - Instant keyless image generation via Pollinations.ai and AI Horde when no local weights are installed, plus an in-app Model Hub (`tabs/model_hub_dialog.py`) for anonymous downloads.
- **Offline Pure-PyTorch Local Runtime (`native_runtime/`)**:
  - Direct `.safetensors` and GGUF (`Q8_0` / `Q4_0` / `F16` / `BF16`) execution for NVIDIA Cosmos-Predict2 Image, Wan 2.1 / Wan 2.2 TI2V-5B, Qwen3-0.6B, UMT5-XXL, TAEW2.1, CPU latent decoding (`native_runtime/cpu_decode/`), and LiteCa feature caching.
- **Universal Live Step Streaming**:
  - Hooks `scheduler.step` + `transformer`/`unet` pre-hook (`with_kwargs=True`), so **every** diffusers pipeline streams live — even ones without `callback_on_step_end`.
  - Computes exact **`x₀` Mental Image** for **Flow-Matching DiTs** ($x_0 = x_t - \sigma_t \cdot v$) as well as classic noise-prediction schedulers, with auto-matched TAESD previews and VRAM-aware CPU offload.

## Requirements & Dependencies

### System Requirements
- **Python**: `3.12` (`>=3.12, <3.13`) — required by AMD ROCm Windows PyTorch wheels and pinned in `pyproject.toml`
- **GPU (Recommended)**:
  - **Windows (AMD)**: Radeon GPU with AMD Adrenalin `26.2.2`+ driver and ROCm `7.2.1` Python wheels
  - **Linux (AMD)**: ROCm `6.4`+ (`x86_64`)
  - **NVIDIA**: CUDA-capable GPU (install a CUDA PyTorch build in `.venv`)
- **Package Manager**: [`uv`](https://docs.astral.sh/uv/) (on Windows, `setup-windows-rocm.ps1` downloads a local copy automatically)

### Core Python Dependencies
Defined in `pyproject.toml`:
- **Compute**: `torch>=2.8.0,<3.0.0`
- **Diffusion & Models**: `diffusers>=0.36.0,<1.0.0`, `transformers>=4.46.0,<6.0.0`, `accelerate>=1.0.0,<2.0.0`, `safetensors>=0.4.5,<1.0.0`, `huggingface-hub>=0.26.0,<3.0.0`
- **Desktop UI**: `PySide6>=6.7.0,<7.0.0`
- **Networking**: `requests>=2.31.0,<3.0.0`
- **Tokenizers**: `ftfy>=6.2.0,<7.0.0`, `sentencepiece>=0.2.0,<1.0.0`, `protobuf>=5.0.0,<8.0.0`
- **Image & Video I/O**: `pillow>=10.0.0,<14.0.0`, `numpy>=1.26.0,<3.0.0`, `imageio>=2.35.0,<3.0.0`, `imageio-ffmpeg>=0.5.1,<1.0.0`

## Quick Start

### Windows (AMD ROCm)
1. Install the latest AMD Adrenalin driver (`26.2.2` or newer).
2. Open PowerShell in the repository folder and run the setup script:
   ```powershell
   powershell -NoProfile -ExecutionPolicy Bypass -File .\setup-windows-rocm.ps1
   ```
   This script installs a local copy of `uv`, provisions Python 3.12 into `.python\`, creates `.venv\`, installs the AMD ROCm 7.2.1 SDK and PyTorch 2.9.1 wheels, and installs all application dependencies.
3. Launch the app:
   ```powershell
   .\app.bat
   ```
   (Or run `.\magic-mirror.ps1` directly from PowerShell.)

### Linux (AMD ROCm)
1. Install [`uv`](https://docs.astral.sh/uv/getting-started/installation/) if you do not already have it.
2. Sync the Python 3.12 environment from the repository root (`pyproject.toml` configures `uv` with the `rocm` PyTorch ROCm 6.4 extra for Linux `x86_64`, or use `--extra cpu` for CPU-only/CI environments):
   ```bash
   uv sync --extra rocm
   ```
3. Launch the desktop studio using `./magic-mirror.sh` or its wrapper `./app.sh`:
   ```bash
   ./app.sh
   ```

> **Note:** The legacy `--classic` viewer (`viewer.py`) has been retired and replaced by `magic_mirror.py`. Passing `--classic` to `./magic-mirror.sh` prints a retirement notice and launches `magic_mirror.py`.

### Local Models & Offline Mode

- Magic Mirror scans `~/models` (`C:\Users\<your-user>\models` on Windows) for local checkpoints, VAEs, and LoRAs.
- Launch scripts set `HF_HUB_OFFLINE=1` by default to prevent background network traffic. To download models from Hugging Face, use the in-app **Model Hub** or launch with `HF_HUB_OFFLINE=0`.

### Lint (`ruff`) & App UI Testing (MCP)

Run the standalone Ruff linter locally (uses `[tool.ruff]` in `pyproject.toml`, no ROCm/PyTorch environment required):

```bash
uvx ruff check .
```

All end-to-end testing runs directly against the real PySide6 App UI through the built-in **`magic-mirror-ui` MCP server** (`ui_mcp/server.py`, configured in `mcp_config.json`), which simulates synthetic Qt mouse clicks, keyboard typing, tab switching, and PNG screenshots offscreen without touching your OS mouse cursor:

```bash
uv run --no-sync python ui_mcp/server.py           # Start MCP server (stdio JSON-RPC 2.0)
uv run --no-sync python -m ui_mcp.cli steps.json   # Run a scripted UI click-through test
```

## Repository Layout

- `magic_mirror.py` — Active 7-tab PySide6 desktop studio entry point.
- `engine.py`, `engine_core/`, `ext_backend.py`, `hosted_backend.py`, `model_hub.py` — Diffusion orchestration (`CATALOG_MODEL_PRESETS`), internal loader/streaming/preview/video-redraw modules (`engine_core/`), live streaming hooks, optional external backend, free zero-signup hosted models (`HOSTED_MODEL_PRESETS`), and anonymous model downloader.
- `resource_guard/` — Cross-platform VRAM/RAM telemetry, preflight admission policy, OOM watchdog, and safe GPU process eviction.
- `tabs/` — Modular workspace tabs (`image_tab.py`, `video_tab.py`, `video_redraw_tab.py`, `comic_tab.py`, `model_viewer_tab.py`, `sculpt_tab.py`, `prompt_generator_tab.py`), Model Hub dialog, and shared widgets.
- `native_runtime/` — Offline pure-PyTorch Cosmos Image, Wan 2.1/2.2, GGUF, LiteCa, CPU latent decoding (`native_runtime/cpu_decode/`), and text/VAE runtimes.
- `xray.py`, `lora_sculptor.py`, `reverse_lens.py`, `model_atlas.py`, `model_forensics.py`, `prompt_probe.py`, `prompt_generator.py`, `brain3d.py` — Interpretability, negative concept LoRA sculpting, weight forensics, prompt probing (`PROMPT_FAMILY_PRESETS`), weight-driven prompt generation, and 3D visualization.
- `ui_mcp/` — Qt-native App UI automation MCP server & CLI (synthetic mouse clicks, typing, screenshots without OS mouse control).
- `examples/` — Standalone proof-of-concept CLI demos (`poc_prompt_generator.py`).
- `scripts/` — Local discovery and atlas benchmarks (`benchmark_discovery.py`, `benchmark_atlas_weight_energies.py`) and doc-inventory verification (`check_doc_inventory.py`).

For a complete subsystem and module reference, see [`ARCHITECTURE.md`](ARCHITECTURE.md) and [`AGENTS.md`](AGENTS.md).
