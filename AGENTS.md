# AGENTS.md — Magic Mirror Navigation Guide

Concise map for coding agents working in `magic-mirror`. See `ARCHITECTURE.md` for full subsystem details.

## Entry Points & Deprecation

- **Primary entry point**: `magic_mirror.py` (5-tab PySide6 desktop studio: Image Generation, Video Generation, Comic & Sheet, Model Viewer 3D, Negative Sculpt), launched via `./magic-mirror.sh` / `./app.sh` (Linux) or `.\app.bat` / `.\magic-mirror.ps1` (Windows; initial setup via `.\setup-windows-rocm.ps1`).
- **Deprecated**: `viewer.py` (classic monolithic desktop viewer, formerly `--classic`). `./magic-mirror.sh --classic` warns and launches `magic_mirror.py`. Do not add new features to `viewer.py`; keep existing imports/fallbacks working.

## Commands (`uv` & `pytest`)

```bash
# Install / sync environment (Python 3.12, ROCm PyTorch index configured in pyproject.toml)
uv sync

# Launch the desktop studio
./magic-mirror.sh          # or ./app.sh, or: uv run python magic_mirror.py

# Run the full test suite headlessly (PySide6 offscreen)
QT_QPA_PLATFORM=offscreen uv run python -m pytest
# Or with an active virtualenv:
QT_QPA_PLATFORM=offscreen python -m pytest -q
```

## Preset Naming Conventions (Avoid Symbol Collisions)

Two modules historically exported `MODEL_PRESETS` with incompatible schemas. Always import the explicit canonical name in new or edited code:

- `engine.CATALOG_MODEL_PRESETS` (`list[dict[str, Any]]`): Hugging Face model catalog metadata (`id`, `name`, `family`, `arch`, `input_kind`, `default_steps`, `default_cfg`, etc.).
- `prompt_probe.PROMPT_FAMILY_PRESETS` (`dict[str, dict[str, Any]]`): Family-keyed prompt style, negative prompt presets, and video/motion defaults (`wan`, `cosmos_image`, `sdxl`, `krea2`, `custom`), typically accessed via `prompt_probe.get_family_presets(family)`.
- `hosted_backend.HOSTED_MODEL_PRESETS` (`list[dict[str, Any]]`): Zero-signup hosted image model catalog entries (`hosted:pollinations:*`, `hosted:aihorde:*`).
- Both `engine` and `prompt_probe` retain `MODEL_PRESETS` as backward-compatible aliases (`engine.MODEL_PRESETS is engine.CATALOG_MODEL_PRESETS`, `prompt_probe.MODEL_PRESETS is prompt_probe.PROMPT_FAMILY_PRESETS`). Do not break those aliases.

## Subsystem Map

### Root Modules (17)

| Domain | Modules | Responsibility |
| --- | --- | --- |
| **UI Entry Points** | `magic_mirror.py`, `viewer.py` *(deprecated)* | Active 5-tab PySide6 main window & worker orchestration; legacy single-window viewer. |
| **Diffusion Backends & Hub** | `engine.py`, `ext_backend.py`, `hosted_backend.py`, `model_hub.py` | `DiffusionEngine`, `GenerateRequest`, `CATALOG_MODEL_PRESETS`, universal live step streaming (`diffusers` + `native_runtime`); optional external backend via `MAGIC_MIRROR_EXT_BACKEND`; free zero-signup hosted models (`HOSTED_MODEL_PRESETS`); anonymous model hub catalog & streaming downloader. |
| **Interpretability & Prompting** | `xray.py`, `reverse_lens.py`, `model_atlas.py`, `model_forensics.py`, `prompt_probe.py` | Cross-attention X-Ray & `NegativeLoRASculptor`; weight-space SVD `decode_model_dictionary`; 3D `EmbeddingAtlas`; `.safetensors`/live checkpoint forensics; text-activation probing & `PROMPT_FAMILY_PRESETS`. |
| **3D Visualization** | `brain3d.py` | `Embedding3DCanvas` interactive PySide6 3D viewport for atlas heatmaps, concept galaxies, and Brain X-Ray. |
| **Help Dialog** | `help_guide.py` | In-app Help, tuning cheat sheet, prompt blueprints, shortcuts, and About dialog. |
| **Runtime Infrastructure** | `gpu_accel.py`, `logging_utils.py`, `resource_guard.py`, `error_recovery.py` | ROCm/CUDA env & PyTorch backend setup (call `configure_gpu_env()` before importing `torch`); quiet logging & diagnostics; sysfs VRAM/RAM watchdog & eviction guards; plain-language error recovery mapping. |

### Packages & Directories

- **`tabs/`** (modular PySide6 workspace tabs & shared UI): `__init__.py`, `common.py`, `widgets.py`, `image_tab.py`, `video_tab.py`, `comic_tab.py`, `model_viewer_tab.py`, `sculpt_tab.py`, `model_insights.py`, `guard_dialog.py`, `model_hub_dialog.py`.
- **`native_runtime/`** (offline pure-PyTorch & zero-dependency local inference/loaders): `__init__.py`, `backend.py`, `consistent_char.py`, `cosmos_dit.py`, `gguf_loader.py`, `liteca.py`, `nano_flow.py`, `qwen3.py`, `sampler.py`, `taew21.py`, `tiny_cpu_decode.py`, `umt5.py`, `wan22_dit.py`, `wan22_vae.py`, `wan_vae.py`.
- **`tests/`** (unit, regression, and headless Qt tests): `test_async_video_presenter.py`, `test_brain3d_timer_and_perf.py`, `test_concept_batch_encoding.py`, `test_engine_attention.py`, `test_engine_lifecycle.py`, `test_error_recovery.py`, `test_ext_backend_batch_cfg_async_preview.py`, `test_hosted_and_model_hub.py`, `test_legacy_fallbacks.py`, `test_local_discovery.py`, `test_nano_flow_sandbox.py`, `test_offline_env.py`, `test_reverse_lens.py`, `test_sculptor_hooks.py`, `test_shortcuts.py`, `test_spatial_attention_capture.py`, `test_status_decoupling.py`, `test_tiny_cpu_decode.py`, `test_ui_layout_and_menus.py`, `test_ui_performance.py`, `test_vram_eviction.py`, `test_wan22_native.py`.
- **`scripts/`** (developer utilities & benchmarks): `benchmark_discovery.py`.

## Working Rules

- Call `gpu_accel.configure_gpu_env()` before importing `torch` in entry points.
- Preserve public module paths, function signatures, and `MODEL_PRESETS` backward-compatible aliases.
- Run headless Qt tests with `QT_QPA_PLATFORM=offscreen` when modifying UI, engine, or runtime code.
