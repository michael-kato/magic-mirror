# AGENTS.md — Magic Mirror Navigation Guide

Concise map for coding agents working in `magic-mirror`. See `ARCHITECTURE.md` for full subsystem details.

## Entry Points & Retirement

- **Primary entry point**: `magic_mirror.py` (5-tab PySide6 desktop studio: Image Generation, Video Generation, Comic & Sheet, Model Viewer 3D, Negative Sculpt), launched via `./magic-mirror.sh` / `./app.sh` (Linux) or `.\magic-mirror.ps1` / `.\app.bat` (Windows).
- **Retired**: `viewer.py` (classic monolithic desktop viewer, formerly `--classic`) has been deleted. `./magic-mirror.sh --classic` prints a retirement notice and launches `magic_mirror.py`.

## Commands (`uv`, `ruff` & `pytest`)

```bash
# Install / sync environment (Python 3.12 + dev tools: pytest, ruff)
# Linux AMD ROCm desktop:
uv sync --extra rocm
# CPU-only / CI environments:
uv sync --extra cpu

# Launch the desktop studio
./magic-mirror.sh          # or ./app.sh, or: uv run --no-sync python magic_mirror.py

# Run Ruff lint checks (standalone, no ROCm/PyTorch environment required)
uv run --no-sync ruff check .   # or: uvx ruff check .

# Run the full test suite headlessly (tests/conftest.py sets QT_QPA_PLATFORM=offscreen)
uv run --no-sync python -m pytest
# Or with an active virtualenv:
python -m pytest -q
```

## Preset Naming Conventions (Avoid Symbol Collisions)

Two modules historically exported `MODEL_PRESETS` with incompatible schemas. Always import the explicit canonical name in new or edited code:

- `engine.CATALOG_MODEL_PRESETS` (`list[dict[str, Any]]`): Hugging Face model catalog metadata (`id`, `name`, `family`, `arch`, `input_kind`, `default_steps`, `default_cfg`, etc.).
- `prompt_probe.PROMPT_FAMILY_PRESETS` (`dict[str, dict[str, Any]]`): Family-keyed prompt style, negative prompt presets, and video/motion defaults (`wan`, `cosmos_image`, `sdxl`, `krea2`, `custom`), typically accessed via `prompt_probe.get_family_presets(family)`.
- `hosted_backend.HOSTED_MODEL_PRESETS` (`list[dict[str, Any]]`): Zero-signup hosted image model catalog entries (`hosted:pollinations:*`, `hosted:aihorde:*`).
- Both `engine` and `prompt_probe` retain `MODEL_PRESETS` as backward-compatible aliases (`engine.MODEL_PRESETS is engine.CATALOG_MODEL_PRESETS`, `prompt_probe.MODEL_PRESETS is prompt_probe.PROMPT_FAMILY_PRESETS`). Do not break those aliases.

## Subsystem Map

### Root Modules

| Domain | Modules | Responsibility |
| --- | --- | --- |
| **Domain Types** | `domain_types.py` | Zero-dependency stdlib `StrEnum` definitions (`PreflightAction`, `ModelFamily`, `PreviewDecoder`, `StreamEventType`) and central model-family normalizers shared across UI, engine, and `native_runtime`. |
| **UI Entry Point** | `magic_mirror.py` | Active 5-tab PySide6 main window, device selector, and worker orchestration. |
| **Diffusion Backends & Hub** | `engine.py`, `ext_backend.py`, `hosted_backend.py`, `model_hub.py` | `DiffusionEngine`, `GenerateRequest`, `CATALOG_MODEL_PRESETS`, universal live step streaming (`diffusers` + `native_runtime`); optional external backend via `MAGIC_MIRROR_EXT_BACKEND`; free zero-signup hosted models (`HOSTED_MODEL_PRESETS`); anonymous model hub catalog & streaming downloader. |
| **Interpretability & Prompting** | `xray.py`, `lora_sculptor.py`, `reverse_lens.py`, `model_atlas.py`, `model_forensics.py`, `prompt_probe.py` | Cross-attention X-Ray (`discover_cross_attn_layers`, `encode_text_embeddings`, `SpatialAttentionCapture`, compatibility re-export of `NegativeLoRASculptor`); closed-form `NegativeLoRASculptor` weight editing, head dampening & `.safetensors` I/O (`lora_sculptor.py`); weight-space SVD `decode_model_dictionary`; 3D `EmbeddingAtlas`; `.safetensors`/live checkpoint forensics; text-activation probing & `PROMPT_FAMILY_PRESETS`. |
| **3D Visualization** | `brain3d.py` | `Embedding3DCanvas` interactive PySide6 3D viewport for atlas heatmaps, concept galaxies, and Brain X-Ray. |
| **Help Dialog** | `help_guide.py` | In-app Help, tuning cheat sheet, prompt blueprints, shortcuts, and About dialog (backed by `assets/help/`). |
| **Runtime Infrastructure** | `device_config.py`, `gpu_accel.py`, `logging_utils.py`, `vram_eviction.py`, `error_recovery.py` | Explicit CPU/CUDA/MPS execution mode resolution (`MAGIC_MIRROR_DEVICE`, `--cpu`, `--device`); ROCm/CUDA env & PyTorch backend setup (call `configure_gpu_env()` before importing `torch`); quiet logging & diagnostics; compatibility re-export facade for GPU VRAM eviction (`vram_eviction.py` → `resource_guard.eviction`); plain-language error recovery mapping. |

### Packages & Directories

- **`resource_guard/`** (cross-platform VRAM/RAM telemetry, preflight policy, watchdog & GPU process eviction): `__init__.py` (public facade), `models.py`, `telemetry.py`, `policy.py`, `watchdog.py`, `eviction.py`.

- **`assets/`** (static UI stylesheets & help HTML): `__init__.py`, `magic_mirror.qss` (tokenized dark-studio theme template), `help/help.css`, `help/model_cheat_sheet.html`, `help/prompt_blueprints.html`, `help/inspection_tools.html`, `help/about.html`.
- **`tabs/`** (modular PySide6 workspace tabs & shared UI): `__init__.py`, `common.py` (compatibility facade, image helpers, `BaseWorkspaceTab`), `theme.py` (`THEME_TOKENS`, `build_magic_mirror_style`, `MAGIC_MIRROR_STYLE`), `task_runner.py` (`UiTaskRunner`, `get_shared_ui_task_runner`), `tile_widgets.py` (`PictureTile`, `RecoveryBanner`, `_SharedMorphClock`, `TILE_ACTIONS`), `export_service.py`, `widgets.py`, `image_tab.py`, `video_tab.py`, `comic_tab.py`, `model_viewer_tab.py`, `sculpt_tab.py`, `model_insights.py`, `guard_dialog.py`, `model_hub_dialog.py`.
- **`native_runtime/`** (offline pure-PyTorch inference & quantized loaders): `__init__.py`, `backend.py`, `consistent_char.py`, `cosmos_dit.py`, `gguf_loader.py`, `liteca.py`, `nano_flow/` (`__init__.py`, `__main__.py`, `tensor.py`, `prompt.py`, `noise.py`, `model.py`, `pipeline.py`, `cli.py`), `qwen3.py`, `sampler.py`, `taew21.py`, `tiny_cpu_decode/` (`__init__.py`, `__main__.py`, `specs.py`, `buffers.py`, `micro_decoder.py`, `tae_decoder.py`, `tiered_decoder.py`, `cli.py`), `umt5.py`, `wan22_dit.py`, `wan22_vae.py`, `wan_vae.py`.
- **`tests/`** (unit, regression, and headless Qt tests — 41 modules): `test_async_video_presenter.py`, `test_brain3d_timer_and_perf.py`, `test_comic_cpu_decoder_and_controls.py`, `test_concept_batch_encoding.py`, `test_consistent_char_batch_cfg.py`, `test_control_signals_busy_guards_lora_sync.py`, `test_cpu_mode.py`, `test_crisp_two_phase_residency.py`, `test_domain_types.py`, `test_engine_attention.py`, `test_engine_lifecycle.py`, `test_entrypoint_contracts.py`, `test_error_recovery.py`, `test_export_service.py`, `test_ext_backend_batch_cfg_async_preview.py`, `test_hosted_and_model_hub.py`, `test_image_controls_and_native_preview.py`, `test_legacy_fallbacks.py`, `test_liteca_ttc.py`, `test_local_discovery.py`, `test_model_forensics.py`, `test_model_viewer_empty_states.py`, `test_nano_flow_sandbox.py`, `test_native_inpainting.py`, `test_offline_env.py`, `test_prompt_probe_batch_encoding.py`, `test_reverse_lens.py`, `test_sculptor_hooks.py`, `test_shared_resource_guard.py`, `test_shortcuts.py`, `test_spatial_attention_capture.py`, `test_status_decoupling.py`, `test_theme_accessibility.py`, `test_tiny_cpu_decode.py`, `test_tiny_cpu_floors_and_presets.py`, `test_ui_assets.py`, `test_ui_async_io.py`, `test_ui_layout_and_menus.py`, `test_ui_performance.py`, `test_vram_eviction.py`, `test_wan22_native.py`.
- **`scripts/`** (developer utilities & benchmarks): `benchmark_discovery.py`.

## Working Rules

- Call `gpu_accel.configure_gpu_env()` before importing `torch` in entry points.
- Preserve public module paths, function signatures, and `MODEL_PRESETS` backward-compatible aliases.
- Run headless Qt tests with `QT_QPA_PLATFORM=offscreen` when modifying UI, engine, or runtime code.
