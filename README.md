# Magic Mirror

Live streaming image diffusion & **Diffusion Transformer (DiT)** viewer that displays images **as the model visualizes and refines them step-by-step**, in **1×1**, **2×2**, or **3×3 parallel grid** mode.

## Universal DiT & Multimodal Input Support

- **Any Hugging Face `diffusers` model or DiT architecture**:
  - **Text-to-Image DiTs & UNets**: FLUX.1, SD 3 / 3.5 (MMDiT), PixArt-Σ, Sana (32-ch linear DiT), AuraFlow, Hunyuan-DiT, Lumina, SD 1.5, SDXL, SDXL-Turbo, SD-Turbo.
  - **Class-Conditional DiTs**: `facebook/DiT-XL-2-256` & `facebook/DiT-XL-2-512` (live ImageNet class autocomplete, numeric class IDs, or comma-separated multi-class 3×3 grids).
  - **Image-to-Image & Edit DiTs**: Upload, drop, or feed back any generated tile as an input image (auto-switches T2I models via zero-copy `AutoPipelineForImage2Image.from_pipe`, or uses native edit pipelines like `FLUX.1-Kontext`).
  - **Inpainting DiTs**: Paint a mask directly over the input image (auto-switches via `AutoPipelineForInpainting.from_pipe` or native fill/inpaint DiTs like `FLUX.1-Fill`).
  - **Control / Conditioning DiTs**: Dedicated Control Image slot + conditioning scale for ControlNet / FLUX-Depth / FLUX-Canny pipelines.
  - **Arbitrary Custom Pipeline Kwargs**: Automatic `inspect.signature(pipe.__call__)` introspection + Custom DiT Kwargs JSON editor.
- **Universal Live Step Streaming**:
  - Hooks `scheduler.step` + `transformer`/`unet` pre-hook (`with_kwargs=True`), so **every** diffusers pipeline streams live — even ones without `callback_on_step_end` (like `DiTPipeline` and `PixArtSigmaPipeline`).
  - Computes exact **`x₀` Mental Image** for **Flow-Matching DiTs** ($x_0 = x_t - \sigma_t \cdot v$) as well as classic noise-prediction schedulers.
  - Automatically unpacks 3D packed DiT latents (e.g. FLUX `[B, L, 64]`), supports 4-ch / 16-ch / 32-ch / arbitrary-channel Latent RGB, pixel-space DiTs, and auto-matches `taesd` / `taesdxl` / `taesd3` / `taef1`.
  - Auto-selects `bfloat16` for DiTs and auto-enables CPU offload when a large DiT (e.g. 12B FLUX) exceeds free GPU VRAM.

## Quick Start

### Standalone Native Python Desktop App (PySide6)
Includes Wan 2.x Video streaming, Brain X-Ray visual concept search, Spatial Cross-Attention overlays, Closed-Form Negative Concept LoRA builder (`.safetensors`), and Interactive Strictly-Negative Head/Region Dampening:

```bash
cd /opt/git/magic-mirror
./app.sh
```
