# Magic Mirror Architecture

This document maps all 25 root Python modules and the eight active packages/directories (`assets/`, `engine_core/`, `examples/`, `native_runtime/`, `resource_guard/`, `scripts/`, `tabs/`, and `ui_mcp/`) in `magic-mirror`.

## High-Level Data Flow

```text
magic-mirror.sh / app.sh / magic-mirror.ps1 / app.bat
  └── magic_mirror.py  (PySide6 QMainWindow, device toggle, top-bar guard)
        ├── app_worker.py (MirrorWorker & startup asset discovery thread)
        ├── assets/    (tokenized QSS theme template & help HTML/CSS)
        ├── tabs/      (7 workspace tabs + shared widgets, settings store, export service, drawers & Model Hub dialog)
        ├── help_guide.py
        ├── model_hub.py (free no-sign-up model catalog & streaming downloader)
        ├── domain_types.py / model_schema.py / backend_contracts.py / stream_contracts.py / forensics_contract.py
        ├── device_config.py / resource_guard/ / vram_eviction.py / error_recovery.py / logging_utils.py / gpu_accel.py
        ├── brain3d.py (3D interactive canvas embedded in Model Viewer tab)
        ├── xray.py / lora_sculptor.py / reverse_lens.py / model_atlas.py / model_forensics.py / prompt_probe.py / prompt_generator.py
        ├── ui_mcp/    (Qt-native App UI automation MCP server & CLI testing layer)
        └── engine.py  (DiffusionEngine, GenerateRequest, CATALOG_MODEL_PRESETS)
              ├── engine_core/    (catalog, labels, loader, single-file loader, preview, sparse CPU, streaming, video redraw)
              ├── diffusers pipelines (HF models, live scheduler/transformer hooks)
              ├── native_runtime/ (pure-PyTorch Cosmos Image, Wan 2.1/2.2, GGUF, LiteCa, CPU decode)
              ├── hosted_backend.py (free zero-signup Pollinations & AI Horde image endpoints)
              └── ext_backend.py  (optional external runtime via MAGIC_MIRROR_EXT_BACKEND)
```

---

## Root Modules by Domain (25 Modules)

### 1. UI Entry Point & Worker

| Module | Status | Responsibility |
| --- | --- | --- |
| `magic_mirror.py` | **Active** | Primary PySide6 desktop studio. Hosts the 7-tab workspace (`Image Generation`, `Video Generation`, `Video Redraw`, `Comic & Sheet`, `Model Viewer 3D`, `Negative Sculpt`, `Prompt Generator`), keyboard shortcuts, execution device selector, and global resource guard bar. *(Legacy `viewer.py` has been retired.)* |
| `app_worker.py` | **Active** | Background Qt worker (`MirrorWorker`) executing model loading, streaming generation, and forensics off the UI thread, plus startup asset discovery (`_AssetDiscoveryThread`). |

### 2. Shared Domain Types & Contracts

| Module | Responsibility |
| --- | --- |
| `domain_types.py` | Zero-dependency stdlib `StrEnum` vocabularies (`PreflightAction`, `ModelFamily`, `PreviewDecoder`, `StreamEventType`) and central model-family normalizers (`normalize_native_latent_family`, `normalize_model_family`) shared across UI, engine, and `native_runtime/`. |
| `model_schema.py` | Pure-Python typed `ModelSpec` metadata schema shared across presets and local checkpoint discovery without importing `torch`, `diffusers`, or PySide6. |
| `backend_contracts.py` | Stdlib-only typed backend contracts (`BackendCapabilities`, `PipelineFacade`, `LocalPipelineFacade`) and capability resolvers (`build_backend_capabilities`, `resolve_weight_inspection_capability`, `resolve_sculpt_capability`). |
| `stream_contracts.py` | Lightweight, PyTorch-free `StreamDispatchRequest` contract shared across native, external, and hosted streaming backends. |
| `forensics_contract.py` | Typed forensics capability descriptor (`ForensicsCapabilities`), `ForensicsBackendAdapter` protocol, `CrossAttnLayerInfo`, `UnsupportedForensicsCapabilityError`, and Diffusers introspection helpers. |

### 3. Diffusion Backends, Orchestration & Model Hub

| Module | Responsibility |
| --- | --- |
| `engine.py` | Core `DiffusionEngine` facade, `GenerateRequest`, and `CATALOG_MODEL_PRESETS` (`list[dict[str, Any]]`, aliased as `MODEL_PRESETS`). Delegates catalog, loading, preview decoding, sparse CPU compression, and live streaming to `engine_core/` while dispatching across `native_runtime/`, `hosted_backend`, `ext_backend`, and `diffusers`. |
| `ext_backend.py` | Optional external-runtime fallback backend for non-native quantized checkpoints (e.g., Krea 2 int4/convrot, Wan 2.2 FP8, SDXL checkpoints), enabled only when `MAGIC_MIRROR_EXT_BACKEND` is configured. |
| `hosted_backend.py` | Free, zero-signup hosted image generation backends (Pollinations.ai & AI Horde) exporting `HOSTED_MODEL_PRESETS` (`hosted:*` model IDs) for instant out-of-the-box image generation without local weights. |
| `model_hub.py` | Free, no-sign-up model hub catalog, external hosting site directory, and atomic streaming downloader (`.part` rename + scoped `HF_HUB_OFFLINE` toggling) supporting Hugging Face, ModelScope, Civitai, and direct HTTPS URLs. |

### 4. Interpretability, Forensics & Prompt Analysis

| Module | Responsibility |
| --- | --- |
| `xray.py` | Cross-attention interpretability: `discover_cross_attn_layers`, `encode_text_embeddings`, `scan_concept_xray` (Brain X-Ray), `SpatialAttentionCapture` (live token attention heatmaps), low-rank SVD math, and compatibility re-export of `NegativeLoRASculptor`. |
| `lora_sculptor.py` | Closed-form negative concept LoRA sculpting and head dampening: `NegativeLoRASculptor` (Woodbury UCE orthogonal subspace projection, forward hooks, and `.safetensors` export/load). |
| `reverse_lens.py` | Weight-space Reverse Model Dictionary: `VISUAL_CONCEPT_ATLAS`, `decode_model_dictionary` (SVD decoding of cross-attention `W_K`/`W_V` axes into visual concepts), `categorize_concept_word`, and `compute_3d_galaxy_layout`. |
| `model_atlas.py` | 3D `EmbeddingAtlas` builder and disk cache: encodes semantic concept banks in the loaded model's text-encoder space, scores denoiser weight response energy, and computes real-time word-search heatmaps and progressive image snippet previews. |
| `model_forensics.py` | Zero-VRAM `.safetensors` header/metadata inspector and streaming per-block cross-attention energy/effective-rank profiler (CLI and in-app) for Anima, Krea 2, SDXL/Illustrious/Pony, Cosmos, Wan, and FLUX checkpoints. |
| `prompt_probe.py` | Text-activation prober measuring `W_K`/`W_V` cross-attention response across prompt styles, boosters, motion cues, and negative anchors. Defines `PROMPT_FAMILY_PRESETS` (`dict[str, dict[str, Any]]`, aliased as `MODEL_PRESETS`) and `get_family_presets(family)`. |
| `prompt_generator.py` | Weight-driven prompt generator extracting real cross-attention (`W_K` routing + `W_V` steering) activation scores from loaded local diffusion models across 10 structured prompt categories and orthogonal style presets. |

### 5. 3D Visualization

| Module | Responsibility |
| --- | --- |
| `brain3d.py` | `Embedding3DCanvas` PySide6 widget rendering interactive 3D point clouds, Inferno word-search heatmaps, concept galaxy orbits, and Brain X-Ray activations with throttled paint/timer lifecycles. |

### 6. Help Dialog

| Module | Responsibility |
| --- | --- |
| `help_guide.py` | In-app Help dialog containing the Model Tuning Cheat Sheet, Prompt Blueprints, keyboard shortcuts reference, and About panel. |

### 7. Runtime Infrastructure

| Module | Responsibility |
| --- | --- |
| `device_config.py` | Centralized execution device mode resolution (`auto`, `cpu`, `cuda`, `mps`) across CLI flags (`--cpu`, `--device`), `MAGIC_MIRROR_DEVICE`, and UI toggles. |
| `gpu_accel.py` | Cross-vendor GPU auto-configuration for AMD ROCm (AOTriton SDPA, hipBLASLt, FAST MIOpen) and NVIDIA CUDA (TF32, cuDNN autotuning, Flash/cuDNN SDPA). `configure_gpu_env()` must run before importing `torch`; `configure_torch_backends(torch)` runs after. |
| `logging_utils.py` | Central logging configuration and in-memory diagnostic ring buffer that keeps `diffusers`, `transformers`, `huggingface_hub`, `torch`, and Qt output concise without writing automatic disk logs. |
| `vram_eviction.py` | Compatibility re-export facade forwarding `VramProcess`, `EvictResult`, `list_vram_processes`, `evict_vram_processes`, and `evict_vram_process` from `resource_guard/eviction.py`. |
| `error_recovery.py` | Shared plain-language error recovery mapping, action guards, and diagnostic sanitization surfaced in the UI recovery banner. |

---

## Subpackages & Directories (8 Active Packages/Directories)

### `assets/` — Static UI Stylesheets & Help Markup (1 Module)

| File | Responsibility |
| --- | --- |
| `assets/__init__.py` | Cached UTF-8 text asset loader (`load_text_asset`). |
| `assets/magic_mirror.qss` | Tokenized dark-studio Qt Style Sheet template rendered with `THEME_TOKENS` by `tabs/theme.py` (re-exported via `tabs/common.py`). |
| `assets/help/*` | Extracted help CSS (`help.css`) and HTML content (`model_cheat_sheet.html`, `prompt_blueprints.html`, `inspection_tools.html`, `about.html`). |

### `engine_core/` — Internal Engine Domain Modules (9 Modules)

| Module | Responsibility |
| --- | --- |
| `engine_core/__init__.py` | Package marker for internal domain modules backing the `engine.py` facade. |
| `engine_core/catalog.py` | Static model catalog presets, style lenses, latent RGB projections, and generation/streaming dataclasses (`GenerateRequest`, `StreamRunMetadata`, `StreamStepEvent`, `StreamRunResult`). |
| `engine_core/labels.py` | Class-label search and resolution helpers (`search_class_labels`, `resolve_class_labels`) for class-conditional DiT pipelines. |
| `engine_core/loader.py` | Model family inference, capability inspection, dtype/VRAM heuristics, pipeline views, schedulers, and loading (`LoaderDeps`, `infer_family`, `inspect_capabilities`, `choose_dtype`). |
| `engine_core/preview.py` | Frame normalization, video export, and latent preview decoding helpers (`export_video_frames`, `unpack_latents_if_needed`, `decode_video_preview`, `decode_preview`). |
| `engine_core/single_file_loader.py` | Offline-capable single-file Diffusers loader for local SDXL and SD 1.5 `.safetensors`/`.ckpt` checkpoints (`detect_single_file_arch`, `ensure_local_diffusers_config`, `load_single_file_diffusers_pipeline`). |
| `engine_core/sparse_cpu.py` | In-memory Sparse CPU denoiser compression (`SparseCompressionReport`, `compress_loaded_model_for_cpu`) that accelerates CPU inference without modifying checkpoint files on disk. |
| `engine_core/streaming.py` | Multi-backend live step streaming orchestration (`StreamDeps`, `prepare_grid_and_seeds`, `sculptor_context`, `spatial_attention_context`, `build_step_payload`, `finalize_stream_run`) for hosted, native/external, and Diffusers pipelines. |
| `engine_core/video_redraw.py` | Video-to-video every-N-th frame redraw pipeline using an image diffusion model (`VideoMetadata`, frame extraction, redraw orchestration, and original audio muxing). |

### `resource_guard/` — Cross-Platform Telemetry, Admission Policy & GPU Eviction (6 Modules)

| Module | Responsibility |
| --- | --- |
| `resource_guard/__init__.py` | Public facade re-exporting data models, telemetry probes, admission policy, watchdog singleton helpers, and GPU process eviction APIs. |
| `resource_guard/models.py` | Shared data models, policy configuration, and exceptions (`MemorySafetyError`, `GuardPolicy`, `ResourceSnapshot`, `PreflightParams`, `PreflightDecision`, `VramProcess`, `EvictResult`). |
| `resource_guard/telemetry.py` | Low-overhead cross-platform hardware telemetry probes (Linux DRM sysfs/`/proc/meminfo` & Windows telemetry) and health classification (`collect_resource_snapshot`, `classify_snapshot_health`). |
| `resource_guard/policy.py` | `ResourceGuard` admission policy, pre-flight memory/token estimators (`compute_video_token_count`, `get_safe_video_token_limit`), CPU-mode bypass, and VRAM ceiling controls (`apply_safe_vram_ceiling`). |
| `resource_guard/watchdog.py` | Shared guard singleton (`get_shared_guard`, `set_shared_guard`), host OOM protection (`protect_host_from_oom`, `emergency_release_memory`, `assert_memory_safe`, `assert_ram_for_file`), and `MemoryWatchdogContext`. |
| `resource_guard/eviction.py` | Per-process GPU VRAM discovery and safe eviction (`list_vram_processes`, `evict_vram_processes`, `evict_vram_process`) combining AMD ROCm KFD sysfs, Linux DRM fdinfo, and optional `nvidia-smi` with compositor/ancestor protection. |

### `tabs/` — Modular PySide6 Workspace Tabs (19 Modules)

| Module | Responsibility |
| --- | --- |
| `tabs/__init__.py` | Package exports and tab registry for `magic_mirror.py`. |
| `tabs/common.py` | Compatibility facade re-exporting `tabs/theme.py`, `tabs/task_runner.py`, and `tabs/tile_widgets.py`, plus `BaseWorkspaceTab`, `pil_to_qpixmap`, `blend_attention`, `is_video_model_meta`, `safe_open_image`, and `safe_save_image`. |
| `tabs/theme.py` | Centralized dark-studio `THEME_TOKENS`, `BUTTON_ID_SELECTORS`, `build_magic_mirror_style()`, and `MAGIC_MIRROR_STYLE`. |
| `tabs/task_runner.py` | Shared Qt thread-pool async UI I/O runner (`UiTaskRunner` and `get_shared_ui_task_runner()`) with generation tokens and widget lifetime guards. |
| `tabs/tile_widgets.py` | Streaming `PictureTile` widget (cached scaling, coalesced updates, context actions), `_SharedMorphClock` / `get_shared_morph_clock()`, `TILE_ACTIONS`, and inline `RecoveryBanner`. |
| `tabs/export_service.py` | Shared export service handling PNG metadata embedding (`build_png_info`), batch image/video/report export paths, and output folder persistence. |
| `tabs/widgets.py` | Shared interactive visual widgets: `MaskCanvasWidget`, `EmptyStateOverlay`, `InfernoLegendBar`, and `XRayHeatmapWidget`. |
| `tabs/image_input_guard.py` | Shared capability, busy-state, and async-decode guard controller (`ImageInputGuardController`) for tab image pickers. |
| `tabs/settings_store.py` | Versioned, typed user settings store (`AppSettingsStore`, `AppSettingsData`, `GuardPolicySettings`) with atomic JSON persistence and legacy settings migration. |
| `tabs/image_tab.py` | **Tab 1 — Image Generation**: Full-canvas live streaming image diffusion studio (1×1..N×N grid, img2img, inpaint mask, A/B compare, `CATALOG_MODEL_PRESETS`, `HOSTED_MODEL_PRESETS`, and local models). |
| `tabs/video_tab.py` | **Tab 2 — Video Generation**: Dedicated temporal diffusion studio (Wan 2.x, T2V/I2V start frame, FPS/frames, MP4/GIF export). |
| `tabs/video_redraw_tab.py` | **Tab 3 — Video Redraw**: Every-N-th frame image diffusion video-to-video redraw workspace with live preview and original audio re-muxing. |
| `tabs/comic_tab.py` | **Tab 4 — Comic & Sheet**: Multi-panel consistent-character Cosmos workflow using Shared Self-Attention KV Injection and Reference Lock. |
| `tabs/model_viewer_tab.py` | **Tab 5 — Model Viewer 3D**: Full-viewport 3D Embedding Atlas word-search heatmap, 2D Brain X-Ray, and Reverse Model Dictionary explorer. |
| `tabs/sculpt_tab.py` | **Tab 6 — Negative Sculpt**: Dedicated Negative Concept LoRA builder and interactive attention-head dampening workspace. |
| `tabs/prompt_generator_tab.py` | **Tab 7 — Prompt Generator**: Weight-driven 10-category prompt builder and orthogonal style preset studio backed by `prompt_generator.py`. |
| `tabs/model_insights.py` | Reusable collapsible side drawer for inline forensics, prompt probing, and activation insights inside Image and Video tabs. |
| `tabs/guard_dialog.py` | System Guard & Diagnostics dialog opened from the global top-bar Guard pill. |
| `tabs/model_hub_dialog.py` | Model Hub & Downloader dialog providing curated free no-sign-up downloads, hosting site links, and background download progress. |

### `native_runtime/` — Standalone Pure-PyTorch Local Runtime (17 Top-Level Modules, 1 Subpackage — 25 Modules Total)

| Module | Responsibility |
| --- | --- |
| `native_runtime/__init__.py` | Lazy public runtime exports (`NativeLocalPipelineFacade`, `StreamDispatchRequest`, `discover_local_models`, `is_native_supported`, `load_native_local_model`, `run_native_stream`). |
| `native_runtime/asset_scan.py` | Canonical stdlib-only local asset file scanner and matcher (`scan_asset_files`, `find_matching_asset`) with zero `torch`/`numpy` imports. |
| `native_runtime/backend.py` | Local checkpoint discovery/classification, `NativeLocalPipelineFacade`, model loading, and streaming execution for Cosmos Image and Wan models. |
| `native_runtime/consistent_char.py` | Zero-training consistent-character and comic panel sampler for `CosmosImageDiT` via position-free Shared Self-Attention KV Injection. |
| `native_runtime/cosmos_dit.py` | Standalone pure-PyTorch Cosmos Image DiT (`MiniTrainDIT` + `LLMAdapter`) auto-detecting 2B and 2.9B `.safetensors` checkpoints. |
| `native_runtime/cpu_decode/` | Self-contained two-tier CPU latent decoder subpackage for GPU-less devices: `__init__.py` (thin facade with lazy Tier 2/CLI exports), `__main__.py`, `specs.py` (calibrated Wan 2.1/2.2 projection tables & `_FAMILY_SPECS`), `buffers.py` (device policy & pure-Python/NumPy tensor helpers), `color_decoder.py` (Tier 1 `CPUColorDecoder`), `tae_decoder.py` (Tier 2 lazy-torch INT8 `CPUTAEDecoder` & `load_cpu_tae`), `tiered_decoder.py` (`TieredCPUDecoder` orchestration), `cli.py` (latent file I/O, GIF export & `main`). |
| `native_runtime/gguf_loader.py` | Pure-PyTorch GGUF v3 reader and compact quantized Linear layers (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`) with in-place on-the-fly dequantization. |
| `native_runtime/latent_tables.py` | Canonical stdlib-only latent RGB projection and normalization tables shared across preview and CPU decode paths. |
| `native_runtime/liteca.py` | LiteCa low-rank AdaLN gate feature caching + online Test-Time Correction (TTC) for Cosmos DiT. |
| `native_runtime/qwen3.py` | Offline pure-PyTorch Qwen3-0.6B text encoder and bundled Qwen2.5/T5 tokenizers for Cosmos DiT. |
| `native_runtime/safetensors_io.py` | Canonical stdlib-only `.safetensors` header reader and Wan 2.2 shape probe (`read_safetensors_header`, `has_wan22_ti2v_patch_embedding`). |
| `native_runtime/sampler.py` | Pure-PyTorch Flow-Matching (`CONST`) sampler (`euler`, `euler_a`, `dpmpp_2m`, `er_sde`, `ddim`) with lossless CFG half-step live previews. |
| `native_runtime/taew21.py` | Pure-PyTorch Tiny AutoEncoder for Wan 2.1 (`taew2_1.safetensors` / TAEHV) with `T=1` single-image fast path and GPU uint8 video decoding. |
| `native_runtime/torch_primitives.py` | Shared PyTorch runtime primitives (`BaseWanLatentFormat`, `BaseRMSNorm`, `tensor_to_uint8_gpu`, `tensor_to_pils`) reused across Wan and Cosmos runtimes. |
| `native_runtime/umt5.py` | Offline pure-PyTorch UMT5-XXL text encoder for Wan 2.x with embedded SentencePiece extraction and compact CPU FP8 weights. |
| `native_runtime/wan22_dit.py` | Pure-PyTorch Wan 2.2 TI2V-5B Diffusion Transformer + flow-matching T2V/I2V video sampler (GGUF and `.safetensors`). |
| `native_runtime/wan22_vae.py` | Pure-PyTorch Wan 2.2 48-channel 3D Causal VAE (`wan2.2_vae.safetensors`) with 2×2 spatial patchify/unpatchify. |
| `native_runtime/wan_vae.py` | Pure-PyTorch Wan 2.1 / Qwen-Image 16-channel 3D Causal VAE and latent helper utilities. |

### `ui_mcp/` — Active App UI Testing & Automation Layer (4 Modules)

All end-to-end UI, engine, and runtime verification runs against the real PySide6 `MagicMirrorWindow` through `ui_mcp/` using synthetic Qt mouse/keyboard events and rendered PNG screenshots offscreen (without hijacking the OS mouse cursor). The legacy mock-only `tests/` directory has been retired.

| Module | Responsibility |
| --- | --- |
| `ui_mcp/__init__.py` | Package entry metadata for the Qt-native Magic Mirror UI automation MCP server. |
| `ui_mcp/driver.py` | `MagicMirrorUIDriver` driving the live PySide6 `MagicMirrorWindow` via `PySide6.QtTest` synthetic clicks, typing, tab switches, widget inspection, and PNG screenshots. |
| `ui_mcp/server.py` | Zero-dependency Stdio JSON-RPC 2.0 MCP server (`StdioMCPServer`, configured in `mcp_config.json`) exposing `MagicMirrorUIDriver` tools to coding agents. |
| `ui_mcp/cli.py` | Scriptable and interactive stdio MCP client (`MCPStdioClient`, `main`) for running automated UI click-through test scripts (e.g. `uv run --no-sync python -m ui_mcp.cli steps.json`). |

### `examples/` — Proof-of-Concept CLI Demos (1 Module)

| Module | Responsibility |
| --- | --- |
| `examples/poc_prompt_generator.py` | Standalone CLI proof-of-concept probing a local diffusion model's cross-attention weights (`W_K`/`W_V`), printing weight-ranked options across all 10 categories, building orthogonal style presets, and optionally rendering sample outputs. |

### `scripts/` — Benchmarks, Utilities & CI Checks (3 Modules)

| Module | Responsibility |
| --- | --- |
| `scripts/benchmark_discovery.py` | Repeatable synthetic benchmark measuring cold and warm local model discovery performance across checkpoints, text encoders, and VAEs. |
| `scripts/benchmark_atlas_weight_energies.py` | Repeatable before-and-after benchmark for `model_atlas._compute_weight_energies` and unseen `query_embedding_atlas` calls. |
| `scripts/check_doc_inventory.py` | Stdlib-only CI check verifying that 100% of active Python modules are indexed in `AGENTS.md` and `ARCHITECTURE.md` and that `AGENTS.md`, `ARCHITECTURE.md`, and `README.md` contain zero unexempted stale `.py` paths. |

---

## Preset Constant Convention

To prevent confusion between Hugging Face model catalog entries and prompt-tuning family defaults:

- **`engine.CATALOG_MODEL_PRESETS`** (`list[dict[str, Any]]`): Built-in Hugging Face model catalog metadata (keys: `id`, `name`, `family`, `arch`, `input_kind`, `default_steps`, `default_cfg`, `default_size`, `taesd_id`, etc.). Legacy alias: `engine.MODEL_PRESETS`.
- **`prompt_probe.PROMPT_FAMILY_PRESETS`** (`dict[str, dict[str, Any]]`): Family-keyed prompt style, negative prompt presets, and recommended video/motion defaults (`wan`, `cosmos_image`, `sdxl`, `krea2`, `custom`). Legacy alias: `prompt_probe.MODEL_PRESETS`.
- **`hosted_backend.HOSTED_MODEL_PRESETS`** (`list[dict[str, Any]]`): Zero-signup hosted image model catalog entries (`hosted:pollinations:*`, `hosted:aihorde:*`).
