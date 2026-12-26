# AGENTS.md — Magic Mirror Navigation Guide

Concise map for coding agents working in `magic-mirror`. See `ARCHITECTURE.md` for full subsystem details.

## Entry Points & Retirement

- **Primary entry point**: `magic_mirror.py` (7-tab PySide6 desktop studio: Image Generation, Video Generation, Video Redraw, Comic & Sheet, Model Viewer 3D, Negative Sculpt, Prompt Generator), launched via `./magic-mirror.sh` / `./app.sh` (Linux) or `.\magic-mirror.ps1` / `.\app.bat` (Windows).
- **Retired**: `viewer.py` (classic monolithic desktop viewer, formerly `--classic`) has been deleted. `./magic-mirror.sh --classic` prints a retirement notice and launches `magic_mirror.py`.

## Commands (`uv`, `ruff` & App UI MCP Testing)

```bash
# Install / sync environment (Python 3.12 + ruff)
# Linux AMD ROCm desktop:
uv sync --extra rocm
# CPU-only / CI environments:
uv sync --extra cpu

# Launch the desktop studio
./magic-mirror.sh          # or ./app.sh, or: uv run --no-sync python magic_mirror.py

# Run Ruff lint checks (standalone, no ROCm/PyTorch environment required)
uv run --no-sync ruff check .   # or: uvx ruff check .

# Verify navigation docs stay synchronized with active Python modules (stdlib-only)
uv run --no-sync python scripts/check_doc_inventory.py

# Run App UI automation via the built-in Qt-native MCP server (offscreen, zero OS mouse hijack)
uv run --no-sync python ui_mcp/server.py
# Or drive a scripted click-through session over stdio MCP:
uv run --no-sync python -m ui_mcp.cli steps.json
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
| **Domain Types & Contracts** | `domain_types.py`, `model_schema.py`, `backend_contracts.py`, `stream_contracts.py`, `forensics_contract.py` | Zero-dependency stdlib `StrEnum` vocabularies (`domain_types.py`), pure-Python `ModelSpec` metadata schema (`model_schema.py`), typed `BackendCapabilities` and pipeline facade protocols (`backend_contracts.py`), lightweight `StreamDispatchRequest` contract (`stream_contracts.py`), and the typed forensics capability descriptor and backend adapter boundary (`forensics_contract.py`). |
| **UI Entry Point & Worker** | `magic_mirror.py`, `app_worker.py` | Active 7-tab PySide6 main window, device selector, and workspace shell (`magic_mirror.py`); background Qt worker (`MirrorWorker`) and startup asset discovery thread (`app_worker.py`). |
| **Diffusion Backends & Hub** | `engine.py`, `ext_backend.py`, `hosted_backend.py`, `model_hub.py` | `DiffusionEngine`, `GenerateRequest`, `CATALOG_MODEL_PRESETS`, universal live step streaming (`diffusers` + `native_runtime`, backed by `engine_core/`); optional external backend via `MAGIC_MIRROR_EXT_BACKEND`; free zero-signup hosted models (`HOSTED_MODEL_PRESETS`); anonymous model hub catalog & streaming downloader. |
| **Interpretability & Prompting** | `xray.py`, `lora_sculptor.py`, `reverse_lens.py`, `model_atlas.py`, `model_forensics.py`, `prompt_probe.py`, `prompt_generator.py` | Cross-attention X-Ray (`discover_cross_attn_layers`, `encode_text_embeddings`, `SpatialAttentionCapture`, compatibility re-export of `NegativeLoRASculptor`); closed-form `NegativeLoRASculptor` weight editing, head dampening & `.safetensors` I/O (`lora_sculptor.py`); weight-space SVD `decode_model_dictionary`; 3D `EmbeddingAtlas`; `.safetensors`/live checkpoint forensics; text-activation probing & `PROMPT_FAMILY_PRESETS`; weight-driven 10-category prompt generator & orthogonal style presets (`prompt_generator.py`). |
| **3D Visualization** | `brain3d.py` | `Embedding3DCanvas` interactive PySide6 3D viewport for atlas heatmaps, concept galaxies, and Brain X-Ray. |
| **Help Dialog** | `help_guide.py` | In-app Help, tuning cheat sheet, prompt blueprints, shortcuts, and About dialog (backed by `assets/help/`). |
| **Runtime Infrastructure** | `device_config.py`, `gpu_accel.py`, `logging_utils.py`, `vram_eviction.py`, `error_recovery.py` | Explicit CPU/CUDA/MPS execution mode resolution (`MAGIC_MIRROR_DEVICE`, `--cpu`, `--device`); ROCm/CUDA env & PyTorch backend setup (call `configure_gpu_env()` before importing `torch`); quiet logging & diagnostics; compatibility re-export facade for GPU VRAM eviction (`vram_eviction.py` → `resource_guard.eviction`); plain-language error recovery mapping. |

### Packages & Directories

- **`engine_core/`** (internal domain modules backing the `engine.py` facade): `__init__.py`, `catalog.py` (`GenerateRequest`, `StreamRunMetadata`, `StreamStepEvent`, `StreamRunResult`), `labels.py` (class-label search & resolution), `loader.py` (family inference, capability inspection, dtype/VRAM heuristics & pipeline loading), `preview.py` (frame normalization, video export & latent previews), `single_file_loader.py` (offline single-file SDXL/SD 1.5 loader), `sparse_cpu.py` (in-memory Sparse CPU denoiser compression), `streaming.py` (multi-backend live step streaming orchestration), `video_redraw.py` (every-N-frame image diffusion redraw pipeline & original audio muxing).
- **`resource_guard/`** (cross-platform VRAM/RAM telemetry, preflight policy, watchdog & GPU process eviction): `__init__.py` (public facade), `models.py`, `telemetry.py`, `policy.py`, `watchdog.py`, `eviction.py`.
- **`assets/`** (static UI stylesheets & help HTML): `__init__.py`, `magic_mirror.qss` (tokenized dark-studio theme template), `help/help.css`, `help/model_cheat_sheet.html`, `help/prompt_blueprints.html`, `help/inspection_tools.html`, `help/about.html`.
- **`tabs/`** (modular PySide6 workspace tabs & shared UI): `__init__.py`, `common.py` (compatibility facade, image helpers, `BaseWorkspaceTab`), `theme.py` (`THEME_TOKENS`, `build_magic_mirror_style`, `MAGIC_MIRROR_STYLE`), `task_runner.py` (`UiTaskRunner`, `get_shared_ui_task_runner`), `tile_widgets.py` (`PictureTile`, `RecoveryBanner`, `_SharedMorphClock`, `TILE_ACTIONS`), `export_service.py`, `widgets.py`, `image_input_guard.py` (`ImageInputGuardController`), `settings_store.py` (`AppSettingsStore`, atomic JSON persistence & legacy migration), `image_tab.py`, `video_tab.py`, `video_redraw_tab.py`, `comic_tab.py`, `model_viewer_tab.py`, `sculpt_tab.py`, `prompt_generator_tab.py`, `model_insights.py`, `guard_dialog.py`, `model_hub_dialog.py`.
- **`native_runtime/`** (offline pure-PyTorch inference & quantized loaders): `__init__.py`, `asset_scan.py` (stdlib local asset scanner), `backend.py`, `consistent_char.py`, `cosmos_dit.py`, `cpu_decode/` (`__init__.py`, `__main__.py`, `specs.py`, `buffers.py`, `color_decoder.py`, `tae_decoder.py`, `tiered_decoder.py`, `cli.py`), `gguf_loader.py`, `latent_tables.py` (stdlib latent RGB projection & normalization tables), `liteca.py`, `qwen3.py`, `safetensors_io.py` (stdlib safetensors header reader & Wan 2.2 shape probe), `sampler.py`, `taew21.py`, `torch_primitives.py` (shared Wan latent normalization, RMSNorm & tensor-to-PIL helpers), `umt5.py`, `wan22_dit.py`, `wan22_vae.py`, `wan_vae.py`.
- **`ui_mcp/`** (App UI automation MCP server & CLI — synthetic Qt mouse/keyboard/screenshot testing without hijacking the OS mouse): `__init__.py`, `driver.py` (`MagicMirrorUIDriver`), `server.py` (Stdio JSON-RPC 2.0 MCP server; configured in `mcp_config.json`), `cli.py` (scriptable MCP stdio runner).
- **`examples/`** (standalone proof-of-concept CLI demos): `poc_prompt_generator.py`.
- **`scripts/`** (developer utilities, benchmarks & CI checks): `benchmark_discovery.py`, `benchmark_atlas_weight_energies.py`, `check_doc_inventory.py`.

## Working Rules

- Call `gpu_accel.configure_gpu_env()` before importing `torch` in entry points.
- Preserve public module paths, function signatures, and `MODEL_PRESETS` backward-compatible aliases.
- Test all UI, engine, and runtime changes through the real App UI using the `ui_mcp` MCP server (button clicks, mouse simulation, and rendered screenshots — never mock-only unit tests).
