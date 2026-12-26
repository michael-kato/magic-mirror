# Magic Mirror Architecture

This document maps all 19 root Python modules and the five supporting directories (`assets/`, `tabs/`, `native_runtime/`, `tests/`, and `scripts/`) in `magic-mirror`.

## High-Level Data Flow

```text
magic-mirror.sh / app.sh / magic-mirror.ps1 / app.bat
  └── magic_mirror.py  (PySide6 QMainWindow, worker threads, device toggle, top-bar guard)
        ├── assets/    (tokenized QSS theme template & help HTML/CSS)
        ├── tabs/      (5 workspace tabs + shared widgets, export service, drawers & Model Hub dialog)
        ├── help_guide.py
        ├── model_hub.py (free no-sign-up model catalog & streaming downloader)
        ├── device_config.py / resource_guard.py / vram_eviction.py / error_recovery.py / logging_utils.py / gpu_accel.py
        ├── brain3d.py (3D interactive canvas embedded in Model Viewer tab)
        ├── xray.py / lora_sculptor.py / reverse_lens.py / model_atlas.py / model_forensics.py / prompt_probe.py
        └── engine.py  (DiffusionEngine, GenerateRequest, CATALOG_MODEL_PRESETS)
              ├── diffusers pipelines (HF models, live scheduler/transformer hooks)
              ├── native_runtime/ (pure-PyTorch Cosmos Image, Wan 2.1/2.2, GGUF, LiteCa, tiny CPU decode)
              ├── hosted_backend.py (free zero-signup Pollinations & AI Horde image endpoints)
              └── ext_backend.py  (optional external runtime via MAGIC_MIRROR_EXT_BACKEND)
```

---

## Root Modules by Domain (19 Modules)

### 1. UI Entry Point

| Module | Status | Responsibility |
| --- | --- | --- |
| `magic_mirror.py` | **Active** | Primary PySide6 desktop studio. Hosts the 5-tab workspace (`Image Generation`, `Video Generation`, `Comic & Sheet`, `Model Viewer 3D`, `Negative Sculpt`), background worker threads, keyboard shortcuts, execution device selector, and global resource guard bar. *(Legacy `viewer.py` has been retired.)* |

### 2. Diffusion Backends, Orchestration & Model Hub

| Module | Responsibility |
| --- | --- |
| `engine.py` | Core `DiffusionEngine`, `GenerateRequest`, and `CATALOG_MODEL_PRESETS` (`list[dict[str, Any]]`, aliased as `MODEL_PRESETS`). Manages model loading, local/HF/hosted resolution, universal live step streaming (hooking `scheduler.step` and `transformer`/`unet`), flow-matching `x₀` decoding, TAESD previews, and dispatch to `native_runtime/`, `hosted_backend`, or `diffusers`. |
| `ext_backend.py` | Optional external-runtime fallback backend for non-native quantized checkpoints (e.g., Krea 2 int4/convrot, Wan 2.2 FP8, SDXL checkpoints), enabled only when `MAGIC_MIRROR_EXT_BACKEND` is configured. |
| `hosted_backend.py` | Free, zero-signup hosted image generation backends (Pollinations.ai & AI Horde) exporting `HOSTED_MODEL_PRESETS` (`hosted:*` model IDs) for instant out-of-the-box image generation without local weights. |
| `model_hub.py` | Free, no-sign-up model hub catalog, external hosting site directory, and atomic streaming downloader (`.part` rename + scoped `HF_HUB_OFFLINE` toggling) supporting Hugging Face, ModelScope, Civitai, and direct HTTPS URLs. |

### 3. Interpretability, Forensics & Prompt Analysis

| Module | Responsibility |
| --- | --- |
| `xray.py` | Cross-attention interpretability: `discover_cross_attn_layers`, `encode_text_embeddings`, `scan_concept_xray` (Brain X-Ray), `SpatialAttentionCapture` (live token attention heatmaps), low-rank SVD math, and compatibility re-export of `NegativeLoRASculptor`. |
| `lora_sculptor.py` | Closed-form negative concept LoRA sculpting and head dampening: `NegativeLoRASculptor` (Woodbury UCE orthogonal subspace projection, forward hooks, and `.safetensors` export/load). |
| `reverse_lens.py` | Weight-space Reverse Model Dictionary: `VISUAL_CONCEPT_ATLAS`, `decode_model_dictionary` (SVD decoding of cross-attention `W_K`/`W_V` axes into visual concepts), `categorize_concept_word`, and `compute_3d_galaxy_layout`. |
| `model_atlas.py` | 3D `EmbeddingAtlas` builder and disk cache: encodes semantic concept banks in the loaded model's text-encoder space, scores denoiser weight response energy, and computes real-time word-search heatmaps and progressive image snippet previews. |
| `model_forensics.py` | Zero-VRAM `.safetensors` header/metadata inspector and streaming per-block cross-attention energy/effective-rank profiler (CLI and in-app) for Anima, Krea 2, SDXL/Illustrious/Pony, Cosmos, Wan, and FLUX checkpoints. |
| `prompt_probe.py` | Text-activation prober measuring `W_K`/`W_V` cross-attention response across prompt styles, boosters, motion cues, and negative anchors. Defines `PROMPT_FAMILY_PRESETS` (`dict[str, dict[str, Any]]`, aliased as `MODEL_PRESETS`) and `get_family_presets(family)`. |

### 4. 3D Visualization

| Module | Responsibility |
| --- | --- |
| `brain3d.py` | `Embedding3DCanvas` PySide6 widget rendering interactive 3D point clouds, Inferno word-search heatmaps, concept galaxy orbits, and Brain X-Ray activations with throttled paint/timer lifecycles. |

### 5. Help Dialog

| Module | Responsibility |
| --- | --- |
| `help_guide.py` | In-app Help dialog containing the Model Tuning Cheat Sheet, Prompt Blueprints, keyboard shortcuts reference, and About panel. |

### 6. Runtime Infrastructure

| Module | Responsibility |
| --- | --- |
| `device_config.py` | Centralized execution device mode resolution (`auto`, `cpu`, `cuda`, `mps`) across CLI flags (`--cpu`, `--device`), `MAGIC_MIRROR_DEVICE`, and UI toggles. |
| `gpu_accel.py` | Cross-vendor GPU auto-configuration for AMD ROCm (AOTriton SDPA, hipBLASLt, FAST MIOpen) and NVIDIA CUDA (TF32, cuDNN autotuning, Flash/cuDNN SDPA). `configure_gpu_env()` must run before importing `torch`; `configure_torch_backends(torch)` runs after. |
| `logging_utils.py` | Central logging configuration and in-memory diagnostic ring buffer that keeps `diffusers`, `transformers`, `huggingface_hub`, `torch`, and Qt output concise without writing automatic disk logs. |
| `resource_guard.py` | Low-overhead cross-platform (Linux sysfs/`/proc/meminfo` & Windows telemetry) watchdog monitoring system-wide GPU VRAM, GTT spillover, temperature, and host RAM with CPU-mode bypass, shared guard singleton, and compatibility re-exports for `vram_eviction.py`. |
| `vram_eviction.py` | Per-process GPU VRAM scanner and safe eviction engine (`VramProcess`, `EvictResult`, `list_vram_processes`, `evict_vram_processes`, `evict_vram_process`) combining AMD ROCm KFD sysfs, Linux DRM fdinfo, and optional `nvidia-smi` with compositor/ancestor protection. |
| `error_recovery.py` | Shared plain-language error recovery mapping, action guards, and diagnostic sanitization surfaced in the UI recovery banner. |

---

## Subpackages & Directories

### `assets/` — Static UI Stylesheets & Help Markup

| File | Responsibility |
| --- | --- |
| `assets/__init__.py` | Cached UTF-8 text asset loader (`load_text_asset`). |
| `assets/magic_mirror.qss` | Tokenized dark-studio Qt Style Sheet template rendered with `THEME_TOKENS` by `tabs/theme.py` (re-exported via `tabs/common.py`). |
| `assets/help/*` | Extracted help CSS (`help.css`) and HTML content (`model_cheat_sheet.html`, `prompt_blueprints.html`, `inspection_tools.html`, `about.html`). |

### `tabs/` — Modular PySide6 Workspace Tabs (15 Modules)

| Module | Responsibility |
| --- | --- |
| `tabs/__init__.py` | Package exports and tab registry for `magic_mirror.py`. |
| `tabs/common.py` | Compatibility facade re-exporting `tabs/theme.py`, `tabs/task_runner.py`, and `tabs/tile_widgets.py`, plus `BaseWorkspaceTab`, `pil_to_qpixmap`, `blend_attention`, `is_video_model_meta`, `safe_open_image`, and `safe_save_image`. |
| `tabs/theme.py` | Centralized dark-studio `THEME_TOKENS`, `BUTTON_ID_SELECTORS`, `build_magic_mirror_style()`, and `MAGIC_MIRROR_STYLE`. |
| `tabs/task_runner.py` | Shared Qt thread-pool async UI I/O runner (`UiTaskRunner` and `get_shared_ui_task_runner()`) with generation tokens and widget lifetime guards. |
| `tabs/tile_widgets.py` | Streaming `PictureTile` widget (cached scaling, coalesced updates, context actions), `_SharedMorphClock` / `get_shared_morph_clock()`, `TILE_ACTIONS`, and inline `RecoveryBanner`. |
| `tabs/export_service.py` | Shared export service handling PNG metadata embedding (`build_png_info`), batch image/video/report export paths, and output folder persistence. |
| `tabs/widgets.py` | Shared interactive visual widgets: `MaskCanvasWidget`, `EmptyStateOverlay`, `InfernoLegendBar`, and `XRayHeatmapWidget`. |
| `tabs/image_tab.py` | **Tab 1 — Image Generation**: Full-canvas live streaming image diffusion studio (1×1..N×N grid, img2img, inpaint mask, A/B compare, `CATALOG_MODEL_PRESETS`, `HOSTED_MODEL_PRESETS`, and local models). |
| `tabs/video_tab.py` | **Tab 2 — Video Generation**: Dedicated temporal diffusion studio (Wan 2.x, T2V/I2V start frame, FPS/frames, MP4/GIF export). |
| `tabs/comic_tab.py` | **Tab 3 — Comic & Sheet**: Multi-panel consistent-character Cosmos workflow using Shared Self-Attention KV Injection and Reference Lock. |
| `tabs/model_viewer_tab.py` | **Tab 4 — Model Viewer 3D**: Full-viewport 3D Embedding Atlas word-search heatmap, 2D Brain X-Ray, and Reverse Model Dictionary explorer. |
| `tabs/sculpt_tab.py` | **Tab 5 — Negative Sculpt**: Dedicated Negative Concept LoRA builder and interactive attention-head dampening workspace. |
| `tabs/model_insights.py` | Reusable collapsible side drawer for inline forensics, prompt probing, and activation insights inside Image and Video tabs. |
| `tabs/guard_dialog.py` | System Guard & Diagnostics dialog opened from the global top-bar Guard pill. |
| `tabs/model_hub_dialog.py` | Model Hub & Downloader dialog providing curated free no-sign-up downloads, hosting site links, and background download progress. |

### `native_runtime/` — Standalone Pure-PyTorch Local Runtime (15 Modules, 2 Subpackages)

| Module | Responsibility |
| --- | --- |
| `native_runtime/__init__.py` | Lazy public runtime exports (`NativeLocalPipelineFacade`, `StreamDispatchRequest`, `NanoFlowPipeline`, `discover_local_models`, `is_native_supported`, `load_native_local_model`, `run_native_stream`). |
| `native_runtime/backend.py` | Local checkpoint discovery/classification, `NativeLocalPipelineFacade`, model loading, and streaming execution for Cosmos Image and Wan models. |
| `native_runtime/consistent_char.py` | Zero-training consistent-character and comic panel sampler for `CosmosImageDiT` via position-free Shared Self-Attention KV Injection. |
| `native_runtime/cosmos_dit.py` | Standalone pure-PyTorch Cosmos Image DiT (`MiniTrainDIT` + `LLMAdapter`) auto-detecting 2B and 2.9B `.safetensors` checkpoints. |
| `native_runtime/gguf_loader.py` | Pure-PyTorch GGUF v3 reader and compact quantized Linear layers (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`) with in-place on-the-fly dequantization. |
| `native_runtime/liteca.py` | LiteCa low-rank AdaLN gate feature caching + online Test-Time Correction (TTC) for Cosmos DiT. |
| `native_runtime/nano_flow/` | Zero-dependency pure-Python + Pillow flow-matching image generator subpackage: `__init__.py` (thin facade with lazy CLI exports), `__main__.py`, `tensor.py` (`NanoTensor` & Wan 2.1 pseudoinverse), `prompt.py` (`NanoPromptConditioning`, `NanoPromptEncoder`), `noise.py` (2D value noise, fBm & prior synthesis), `model.py` (`build_flow_sigmas_pure`, `NanoFlowModel`), `pipeline.py` (`NanoGenerationResult`, `NanoFlowPipeline`, `generate_nano_image`), `cli.py` (`run_sandbox_benchmark`, `main`). |
| `native_runtime/qwen3.py` | Offline pure-PyTorch Qwen3-0.6B text encoder and bundled Qwen2.5/T5 tokenizers for Cosmos DiT. |
| `native_runtime/sampler.py` | Pure-PyTorch Flow-Matching (`CONST`) sampler (`euler`, `euler_a`, `dpmpp_2m`, `er_sde`, `ddim`) with lossless CFG half-step live previews. |
| `native_runtime/taew21.py` | Pure-PyTorch Tiny AutoEncoder for Wan 2.1 (`taew2_1.safetensors` / TAEHV) with `T=1` single-image fast path and GPU uint8 video decoding. |
| `native_runtime/tiny_cpu_decode/` | Self-contained two-tier CPU latent decoder subpackage for GPU-less devices: `__init__.py` (thin facade with lazy Tier 2/CLI exports), `__main__.py`, `specs.py` (calibrated Wan 2.1/2.2 projection tables & `_FAMILY_SPECS`), `buffers.py` (device policy & pure-Python/NumPy tensor helpers), `micro_decoder.py` (Tier 1 `MicroCPUColorDecoder`), `tae_decoder.py` (Tier 2 lazy-torch INT8 `TinyCPUTAEDecoder` & `load_tiny_cpu_tae`), `tiered_decoder.py` (`TieredTinyCPUDecoder` orchestration), `cli.py` (latent file I/O, GIF export & `main`). |
| `native_runtime/umt5.py` | Offline pure-PyTorch UMT5-XXL text encoder for Wan 2.x with embedded SentencePiece extraction and compact CPU FP8 weights. |
| `native_runtime/wan22_dit.py` | Pure-PyTorch Wan 2.2 TI2V-5B Diffusion Transformer layers & modulation helpers, plus backward-compatible re-exports from `wan22_loader` and `wan22_sampler`. |
| `native_runtime/wan22_loader.py` | Wan 2.2 TI2V-5B checkpoint detection (`detect_wan22_ti2v_arch`) and unified GGUF/safetensors DiT loader (`load_wan22_ti2v_dit`). |
| `native_runtime/wan22_sampler.py` | Pure-PyTorch Wan 2.2 TI2V-5B flow-matching T2V/I2V streaming video sampler (`sample_wan22_video_streaming`) and shifted sigma schedule (`build_wan22_sigmas`). |
| `native_runtime/wan22_vae.py` | Pure-PyTorch Wan 2.2 48-channel 3D Causal VAE (`wan2.2_vae.safetensors`) with 2×2 spatial patchify/unpatchify. |
| `native_runtime/wan_vae.py` | Pure-PyTorch Wan 2.1 / Qwen-Image 16-channel 3D Causal VAE and latent helper utilities. |

### `tests/` — Automated Test Suite (40 Modules)

| Module | Coverage |
| --- | --- |
| `tests/test_async_video_presenter.py` | `TAEW21Decoder.decode_video_to_uint8_gpu`, `_AsyncVideoFramePresenter`, and async video preview streaming. |
| `tests/test_brain3d_timer_and_perf.py` | Headless Qt tests for `Embedding3DCanvas` timer gating, tab deactivation lifecycle, and rendering optimizations. |
| `tests/test_comic_cpu_decoder_and_controls.py` | Comic tab CPU decoder fallback, lazy VAE loading, and panel/reset control wiring. |
| `tests/test_concept_batch_encoding.py` | Batched concept encoding by exact token length and Qwen3 RoPE table caching. |
| `tests/test_consistent_char_batch_cfg.py` | Batched CFG across all comic panel steps with positive-half KV injection. |
| `tests/test_control_signals_busy_guards_lora_sync.py` | Control signal wiring, busy-state action guards, and LoRA metadata synchronization. |
| `tests/test_cpu_mode.py` | Explicit CPU execution mode (`device_config.py`), launcher flags, and CPU-aware `ResourceGuard` bypass. |
| `tests/test_crisp_two_phase_residency.py` | Two-phase crisp denoising and VAE decoding residency separation in `model_atlas.py`. |
| `tests/test_engine_attention.py` | Engine cross-attention capture, attention overlay integration, and `pipe.vae` slicing/tiling migration. |
| `tests/test_engine_lifecycle.py` | `DiffusionEngine` private lifecycle helpers, loading, unloading, and hook cleanup. |
| `tests/test_entrypoint_contracts.py` | Frozen parameter dataclass contracts (`FlowSamplingConfig`, `VideoSamplingConfig`, `ConsistentPanelConfig`, `StreamDispatchRequest`, `PreflightParams`). |
| `tests/test_error_recovery.py` | Inline recovery banner, action guards, and in-memory diagnostic sanitization. |
| `tests/test_export_service.py` | Shared export service, PNG metadata embedding, batch save, and report export helpers. |
| `tests/test_ext_backend_batch_cfg_async_preview.py` | Batched CFG and asynchronous preview offloading in `ext_backend.py`. |
| `tests/test_hosted_and_model_hub.py` | Zero-signup hosted backends (`hosted_backend.py`), Model Hub catalog/downloader (`model_hub.py`), and `tabs/model_hub_dialog.py`. |
| `tests/test_image_controls_and_native_preview.py` | `ImageGenTab` control synchronization and native preview decoder/stage routing. |
| `tests/test_legacy_fallbacks.py` | Compatibility and fallback paths for legacy models and `magic_mirror` discovery thread fallbacks. |
| `tests/test_liteca_ttc.py` | Fused single-sync LiteCa Test-Time Correction (TTC) passes. |
| `tests/test_local_discovery.py` | Local checkpoint discovery, header caching, and headless Qt model list population. |
| `tests/test_model_forensics.py` | Live pipeline weight profiling gating on `profile_weights`. |
| `tests/test_model_viewer_empty_states.py` | Model Viewer empty-state overlays, on-canvas Demo Preview pill, and auto-load behavior. |
| `tests/test_nano_flow_sandbox.py` | Zero-dependency Python/Pillow `NanoFlowPipeline` and NumPy-free `tiny_cpu_decode` sandbox verification. |
| `tests/test_native_inpainting.py` | Native latent-space inpainting compositing and model capability gating. |
| `tests/test_offline_env.py` | Offline environment handling and removal of deprecated `TRANSFORMERS_OFFLINE` variable. |
| `tests/test_prompt_probe_batch_encoding.py` | Batched phrase encoding across Wan 2.2, Cosmos Image, and Diffusers. |
| `tests/test_reverse_lens.py` | Weight-space SVD decoding, concept categorization, and 3D galaxy layout tests. |
| `tests/test_sculptor_hooks.py` | `NegativeLoRASculptor` hook application, factored low-rank SVD, suppression rules, and LoRA save/load. |
| `tests/test_shared_resource_guard.py` | Shared `ResourceGuard` threading through native runtime and `allow_online` retry preservation. |
| `tests/test_shortcuts.py` | Studio keyboard shortcuts and focus-aware dispatch. |
| `tests/test_spatial_attention_capture.py` | `SpatialAttentionCapture` token map aggregation and heatmaps. |
| `tests/test_status_decoupling.py` | Decoupling UI status reads from synchronous CUDA queries via `ResourceGuard`. |
| `tests/test_theme_accessibility.py` | WCAG 2.1 AA contrast, QSS disabled/focus states, and Qt keyboard accessibility across all 5 tabs. |
| `tests/test_tiny_cpu_decode.py` | Tier 1 (`MicroCPUColorDecoder`) and Tier 2 (`TinyCPUTAEDecoder` cached INT8 weights) CPU latent decoder tests. |
| `tests/test_tiny_cpu_floors_and_presets.py` | Lowered spatial/frame floors and CPU-tiny presets across engine, runtime, and UI tabs. |
| `tests/test_ui_assets.py` | Static QSS/CSS/HTML asset loading and caching from `assets/`. |
| `tests/test_ui_async_io.py` | Shared `UiTaskRunner` Qt thread-pool async UI I/O dispatch, generation tokens, and widget lifetime safety. |
| `tests/test_ui_layout_and_menus.py` | Headless Qt regression tests for scroll containers, toast wrapping, video tile actions, and unified `QMenu` styling. |
| `tests/test_ui_performance.py` | `PictureTile` scaling cache, coalesced updates, shared morph clock, `MaskCanvasWidget` cache, `ImageGenTab` & `VideoGenTab` LRU caches. |
| `tests/test_vram_eviction.py` | VRAM/RAM pressure monitoring and eviction guard behavior in `resource_guard.py`. |
| `tests/test_wan22_native.py` | Pure-PyTorch Wan 2.2 TI2V-5B GGUF loader, UMT5-XXL, Full VAE preview, and 48-ch Wan 2.2 VAE unit tests. |

### `scripts/` — Benchmarks & Utilities (1 Module)

| Module | Responsibility |
| --- | --- |
| `scripts/benchmark_discovery.py` | Repeatable synthetic benchmark measuring cold and warm local model discovery performance across checkpoints, text encoders, and VAEs. |

---

## Preset Constant Convention

To prevent confusion between Hugging Face model catalog entries and prompt-tuning family defaults:

- **`engine.CATALOG_MODEL_PRESETS`** (`list[dict[str, Any]]`): Built-in Hugging Face model catalog metadata (keys: `id`, `name`, `family`, `arch`, `input_kind`, `default_steps`, `default_cfg`, `default_size`, `taesd_id`, etc.). Legacy alias: `engine.MODEL_PRESETS`.
- **`prompt_probe.PROMPT_FAMILY_PRESETS`** (`dict[str, dict[str, Any]]`): Family-keyed prompt style, negative prompt presets, and recommended video/motion defaults (`wan`, `cosmos_image`, `sdxl`, `krea2`, `custom`). Legacy alias: `prompt_probe.MODEL_PRESETS`.
- **`hosted_backend.HOSTED_MODEL_PRESETS`** (`list[dict[str, Any]]`): Zero-signup hosted image model catalog entries (`hosted:pollinations:*`, `hosted:aihorde:*`).
