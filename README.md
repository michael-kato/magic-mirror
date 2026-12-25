# Magic Mirror

Local-only, offline live streaming image & video diffusion studio, 3D Model Viewer, and consistent multi-panel comic workbench built with PySide6 and PyTorch.

## Key Capabilities

- **100% Local & Offline**: Runs with `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` enabled by default using your own local `.safetensors` / `.ckpt` weights.
- **Image, Video & Comic Workspaces**:
  - **Image Generation**: Live step-by-step streaming (`1×1`..`N×N` grid), cross-attention word glow, step replay, and A/B compare.
  - **Video Generation**: Native Cosmos-Predict2 Video2World & local video diffusion with I2V start-frame handoff and MP4/GIF export.
  - **Comic & Sheet**: Consistent multi-panel character sheets and comic pages with cross-page reference locking.
  - **Model Viewer 3D & Negative Sculpt**: 3D concept/attention explorer, Brain X-Ray, and closed-form Negative Concept LoRA builder.
  - **Labs & Future**: Zero-VRAM `.safetensors` forensics, live cross-attention prompt prober, and Safety Guard VRAM/RAM telemetry.

## Local Model Folder Setup

Magic Mirror automatically scans `~/models` and `./models` (inside the repository directory), plus any custom folders you add in-app or via `MAGIC_MIRROR_MODEL_ROOTS`.

Recommended subfolder layout inside any model root:
- `diffusion_models/` or `checkpoints/` — image/video diffusion checkpoints (`.safetensors`, `.ckpt`)
- `text_encoders/` or `clip/` — companion text encoders (e.g. Qwen3, T5)
- `vae/` — companion VAE weights

If no local weights are found on first launch, the **Model Setup** card appears inline so you can click **Add Model Folder…** (saved automatically to `model_roots.json`) or **Browse Single File…** without restarting.

## Quick Start

### Standalone Native Python Desktop App (PySide6)

```bash
cd magic-mirror
./app.sh
```
