# Magic Mirror — Differentiation, Technical Highlights & Launch Reference

A grounded technical reference of what makes **Magic Mirror** distinctive in the open-source diffusion ecosystem, what is solid systems engineering vs. novel workflow design, and what to prepare before sharing publicly.

---

## 1. Core Positioning

**Avoid claiming:** *"State of the art"* in the academic ML sense (no newly trained foundational architecture or published FID/CLIP benchmark paper).

**Accurate, defensible positioning:**
> **Mechanistic Interpretability Meets a Live Diffusion Studio** — a local, weight-aware desktop workbench where you can inspect cross-attention weights in 3D/2D, generate structured prompts directly from those weights, and surgically sculpt closed-form negative LoRAs without training or fine-tuning.

---

## 2. What Is Genuinely Unique / Rare in the Diffusion Space

### 2.1 Closed-Loop Interpretability → Surgical Steering in One Desktop App
- **Files:** `xray.py`, `reverse_lens.py`, `model_atlas.py`, `lora_sculptor.py`, `brain3d.py`, `tabs/model_viewer_tab.py`, `tabs/sculpt_tab.py`
- **Why it stands out:** Most diffusion UIs (ComfyUI, A1111, Forge, InvokeAI) treat models as black boxes, while mechanistic interpretability tools typically stay trapped in one-off notebooks.
- **What Magic Mirror does:** Connects the full loop in a single live PySide6 studio:
  1. **Reverse Model Dictionary (`reverse_lens.py`):** SVD-decodes cross-attention `W_K` / `W_V` axes against a visual concept atlas in the model's exact text-encoder space.
  2. **3D Embedding Atlas & Progressive Snippets (`model_atlas.py`, `brain3d.py`):** Interactive 3D concept galaxy with `<5 ms` word-search heatmaps and progressive 2-step ("glimpse") / 6-step ("crisp") visual snippet resolution—including interpolated points between concepts.
  3. **2D Brain X-Ray (`xray.py`):** Per-layer and per-head activation localization.
  4. **Closed-Form Negative Concept Sculpting (`lora_sculptor.py`):** Non-destructive Woodbury UCE Negative Concept LoRA (`ΔW = B @ A`, exportable as `.safetensors`) plus strictly-negative per-head dampening—zero gradient descent, zero fine-tuning, immediate A/B comparison.

### 2.2 Weight-Probed Prompt Engineering & Generator
- **Files:** `prompt_probe.py`, `prompt_generator.py`, `tabs/prompt_generator_tab.py`, `examples/poc_prompt_generator.py`
- **Why it stands out:** Nearly all prompt builders rely on static templates or an LLM guessing what a checkpoint responds to.
- **What Magic Mirror does:**
  - Encodes structured candidates across 10 categories (Rendering Style, Character Preset, Look & Features, Age, Pose & Action, Clothes & Wardrobe, Environment, Camera Angle, Camera & Lens Quality, Lighting) through the loaded model's own text encoder.
  - Ranks every option using real cross-attention `W_K` routing alignment, `W_V` steering energy, and layer breadth, plus `.safetensors` metadata tags when present.
  - Auto-detects `tags` vs. `prose` preference directly from the weights.
  - Builds 5 orthogonal style presets (`Auto Best Synergy`, `Anime`, `Realistic`, `Painterly`, `Cinematic / 3D`) using `W_V` cosine orthogonality so categories reinforce rather than collide, with lockable categories and direct positive + negative handoff to Image and Video tabs.

### 2.3 Early Native LiteCa + Online Test-Time Correction (TTC)
- **File:** `native_runtime/liteca.py`
- **Why it stands out:** Most mainstream local UIs still rely on TeaCache or basic step skipping.
- **What Magic Mirror does:** Implements low-rank AdaLN gate feature caching (`K=2` SVD temporal basis) with closed-form 1D least-squares online Test-Time Correction (zero backprop) and zero-drift conditioned frame 0 for I2V video directly in the local pure-PyTorch DiT runtime.

### 2.4 Windows AMD ROCm First-Class Pure-PyTorch Offline Stack
- **Files:** `native_runtime/`, `setup-windows-rocm.ps1`, `gpu_accel.py`, `resource_guard/`
- **Why it stands out:** Most diffusion tooling is CUDA-first with AMD Windows treated as an afterthought.
- **What Magic Mirror does:** Runs GGUF-quantized (`Q8_0`/`Q4_0`/`F16`/`BF16`) Wan 2.1/2.2 TI2V-5B, NVIDIA Cosmos-Predict2, Qwen3-0.6B, UMT5-XXL, TAEW2.1, and local Diffusers checkpoints (including 1-step SDXS-512-0.9) offline with automated Windows AMD ROCm provisioning and VRAM-aware resource guarding.

### 2.5 Offscreen Qt-Native UI MCP Server
- **Files:** `ui_mcp/`, `mcp_config.json`
- **Why it stands out:** Enables automated end-to-end testing and agent-driven UI inspection against the real PySide6 desktop app via synthetic Qt mouse/keyboard events and offscreen screenshots without hijacking the OS cursor.

---

## 3. Strong Engineering (Not New ML Theory, Still High Value)

- **Universal Live `x₀` Step Streaming (`engine.py`):** Hooks `scheduler.step` and `unet`/`transformer` pre-hooks so every pipeline—including flow-matching DiTs without `callback_on_step_end`—streams clean $x_0 = x_t - \sigma_t v$ mental-image previews in 1×1, 2×2, or 3×3 grids.
- **Zero-Training Consistent Character Sheets (`native_runtime/consistent_char.py`, `tabs/comic_tab.py`):** Shared self-attention KV injection and reference locking (ConsiStory / StoryDiffusion-style) integrated cleanly into a multi-panel comic/storyboard tab.
- **Two-Tier CPU Latent Decoding (`native_runtime/cpu_decode/`):** Practical low-VRAM / CPU preview pipeline alongside TAESD/TAEW2.1.

---

## 4. Checklist Before Sharing Publicly (GitHub / Reddit / HN / Portfolio)

1. **Capture real A/B visual proofs (no synthetic or mocked outputs):**
   - `NegativeLoRASculptor`: side-by-side image grids showing clean concept erasure + exported `.safetensors` size/build time.
   - `PromptGenerator`: run `examples/poc_prompt_generator.py --render` across 2–3 contrasting checkpoints (e.g., `sdxs-512-0.9`, an anime checkpoint, and a photorealistic checkpoint) to demonstrate that weight-derived rankings genuinely diverge per model.
   - `LiteCa`: wall-clock speedup and visual quality comparison on Wan 2.2 / Cosmos (`off` vs. `balanced` vs. `fast`).
2. **Record a 60-second workflow demo video / GIF:**
   - Show the full **3D Embedding Atlas → 2D Brain X-Ray → Negative Sculpt → live `x₀` A/B compare** loop, plus a quick **Scan Model Weights → Style Preset → Send to Image/Video** clip.
3. **Update `README.md`:**
   - Refresh the top-level overview from 5 tabs to 6 tabs to include **✨ Prompt Generator** (`prompt_generator.py`, `tabs/prompt_generator_tab.py`).
4. **Keep the framing grounded:**
   - Lead with the *inspect → prompt from weights → sculpt without training* story rather than "SOTA" buzzwords; technical readers respond strongly to concrete math (`W_K`/`W_V` alignment, Woodbury UCE closed-form LoRA, rank-2 AdaLN gate caching) paired with real before/after visuals.
