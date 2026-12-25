# Magic Mirror

Live streaming image diffusion and **Diffusion Transformer (DiT)** viewer that displays images **as the model visualizes and refines them step-by-step**.

## Supported Architectures

- Any Hugging Face `diffusers` model or DiT architecture
- Text-to-Image and Image-to-Video: SDXL, NVIDIA Cosmos, Wan 2.2, and compatible local checkpoints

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
- **Compute**: `torch>=2.8.0`, `torchvision>=0.23.0`
- **Diffusion & Models**: `diffusers>=0.32.0`, `transformers>=4.46.0`, `accelerate>=1.0.0`, `safetensors>=0.4.5`, `huggingface-hub>=0.26.0`
- **Desktop UI**: `PySide6>=6.7.0`
- **Tokenizers**: `ftfy>=6.2.0`, `sentencepiece>=0.2.0`, `protobuf>=5.0.0`
- **Image & Video I/O**: `pillow>=10.0.0`, `numpy>=1.26.0`, `imageio>=2.35.0`, `imageio-ffmpeg>=0.5.1`

## First-Time Setup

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
2. Sync the Python 3.12 environment from the repository root:
   ```bash
   uv sync
   ```
3. Launch the app:
   ```bash
   ./app.sh
   ```

## Local Models & Offline Mode

- Magic Mirror scans `~/models` (`C:\Users\<your-user>\models` on Windows) for local checkpoints, VAEs, and LoRAs.
- Launch scripts set `HF_HUB_OFFLINE=1` by default to prevent background network traffic. To download models from Hugging Face, use the in-app **Model Hub** or launch with `HF_HUB_OFFLINE=0`.
