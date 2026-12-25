"""Centralized plain-language labels, hover tooltips, path helpers, and diagnostics formatting."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any


# Every tooltip is kept to two short sentences or fewer so popups stay readable on 1280x800 displays.
TOOLTIPS: dict[str, dict[str, str]] = {
    "image": {
        "combo_model": "Choose which local image model to use for generation. Selecting a model also loads its saved defaults.",
        "btn_load": "Load the selected image model into GPU memory. Required before generating with a newly chosen checkpoint.",
        "btn_browse": "Browse your computer for a local .safetensors or .ckpt image model file.",
        "btn_more": "Show or hide advanced controls like exact resolution, sampler, negative prompt, and input image.",
        "spin_grid": "Set the grid size to generate multiple image variations at once (for example, 2 makes a 2x2 grid of 4 images).",
        "btn_gen": "Start generating images from your prompt, or click Stop to cancel an active run. Shortcut: Ctrl+Enter.",
        "btn_live_mode": "Automatically regenerate images shortly after you pause typing in the prompt box.",
        "btn_lock_seed": "Keep the current random seed fixed so you can tweak your prompt or sliders while preserving composition.",
        "btn_next_seeds": "Unlock the seed and immediately generate a fresh set of random variations. Shortcut: Ctrl+R.",
        "btn_compare": "Generate Original and Sculpted images side by side using the exact same seed. Shortcut: Ctrl+D.",
        "slider_steps": "Number of refinement passes for each image. More steps add finer detail but take longer to render.",
        "slider_cfg": "Controls how closely the image follows your prompt. Higher values follow text more strictly, while lower values look more natural.",
        "slider_size": "Quickly set the square output resolution. Larger sizes produce sharper detail but use more GPU memory.",
        "combo_fast_dec": "Choose how live preview frames are rendered during generation. Fast Color Preview is quickest; Exact Full Preview is sharper but slower.",
        "chk_progressive": "Start with a fast 256px composition pass before refining at full resolution. Helps preview layout early and speeds up larger renders.",
        "combo_cfg_cutoff": "Stop applying full prompt guidance after the chosen fraction of steps to speed up rendering. Set to Always for maximum style fidelity.",
        "chk_half_step": "Alternate prompt guidance on every other step for faster generation. Turn off if fine details or prompt adherence drop.",
        "chk_teacache": "Reuses similar intermediate steps to render up to 35% faster. Turn off if fine textures or faces soften.",
        "chk_crisp_stages": "Decode key intermediate milestones with full clarity so live previews look sharp. Turn off for slightly faster streaming.",
        "chk_morph": "Smoothly blend between live preview frames as the image develops. Visual only; does not change the final saved image.",
        "btn_save_model_cfg": "Save the current steps, CFG, resolution, and speed toggles as the default preset for this model.",
        "btn_load_model_cfg": "Restore the settings you previously saved for the currently selected model.",
        "btn_presets": "Apply a quick workflow preset (Draft, Survey, Balanced, or Detail). Shortcuts: Alt+1 through Alt+4.",
        "btn_to_vid": "Send the selected image to the Video Generation tab as the starting frame for Image-to-Video.",
        "btn_save_img": "Save the currently selected image to disk as a PNG file. Shortcut: Ctrl+S.",
        "btn_replay": "Play or pause a step-by-step replay of how the current image developed from noise.",
        "slider_step": "Scrub backward or forward through every saved denoising step of the latest generation.",
        "spin_steps": "Exact number of denoising steps (1 to 80). Stays synced with the Steps slider above.",
        "spin_cfg": "Exact prompt guidance strength (0.0 to 16.0). Stays synced with the CFG slider above.",
        "spin_seed": "Exact random seed for repeatable results. Set to -1 (Random) for a new seed on each run.",
        "combo_res": "Pick an exact width and height for the generated image, including landscape and portrait ratios.",
        "combo_stage": "Choose whether live previews show the predicted finished image or the raw denoising progress.",
        "combo_decoder": "Choose the preview decoder used during generation. Fast Color is fastest, Balanced is sharper, and Exact Full is highest quality.",
        "combo_sampler": "Choose the sampling algorithm used to refine the image across steps. Euler is a reliable default.",
        "combo_te": "Optionally override the text encoder paired with this model. Leave on Auto unless your checkpoint needs a specific encoder.",
        "combo_vae": "Optionally override the image decoder (VAE) paired with this model. Leave on Auto for standard checkpoints.",
        "combo_neg_preset": "Fill the Avoid (negative prompt) field with a recommended starter list for this model family.",
        "btn_pick_img": "Choose an existing image from disk to guide generation (image-to-image mode).",
        "word_glow_off": "Hide the prompt word attention overlay and show the clean generated image.",
        "word_glow_token": "Highlight the areas of the image most strongly influenced by this prompt word.",
    },
    "video": {
        "combo_model": "Choose which local video model to use for clip generation. Video-capable models are listed first.",
        "btn_load": "Load the selected video model into GPU memory before generating clips.",
        "btn_browse": "Browse your computer for a local .safetensors or .ckpt video model file.",
        "btn_motion_presets": "Apply a ready-made camera and subject motion prompt along with recommended video defaults.",
        "btn_more": "Show or hide extra video settings including seed, negative prompt, text encoder, and VAE.",
        "btn_gen": "Start generating a video clip, or click Stop to cancel the current run. Shortcut: Ctrl+Enter.",
        "btn_lock_seed": "Lock the current random seed so you can adjust motion prompts while keeping the same starting noise.",
        "btn_next": "Unlock the seed and immediately generate a new random video variation.",
        "spin_frames": "Total number of frames in the generated clip. More frames create longer clips but require more time and GPU memory.",
        "spin_fps": "Playback speed in frames per second for previewing and exporting the clip.",
        "combo_res": "Output width and height for each video frame. Smaller resolutions render faster and use less VRAM.",
        "spin_steps": "Number of refinement steps for the video clip. More steps improve sharpness and temporal stability.",
        "spin_cfg": "Controls how strongly the video follows your motion prompt. Keep near model defaults to avoid flicker.",
        "combo_cfg_cutoff": "Choose how long full prompt guidance stays active during video steps. Keep Always for best motion fidelity.",
        "chk_half_step": "Alternate prompt guidance on every other step to speed up video rendering.",
        "chk_teacache": "Skip repeated intermediate work on alternating steps for faster video renders. Leave off if motion or identity drifts.",
        "btn_pick_i2v": "Choose a local image file to animate as the first frame (Image-to-Video mode).",
        "btn_grab_img": "Import the currently selected image from the Image Generation tab as your video starting frame.",
        "btn_clear_i2v": "Remove the starting frame and return to pure Text-to-Video generation.",
        "btn_vid_play": "Play or pause looping playback of the generated video frames.",
        "slider_vid": "Scrub through individual frames of the generated video clip.",
        "btn_mp4": "Export the current video clip as an MP4 file at the selected FPS.",
        "btn_gif": "Export the current video clip as an animated GIF file.",
        "btn_replay": "Play or pause a replay of the denoising steps for this video run.",
        "slider_step": "Scrub through saved denoising steps to inspect how the video clip formed.",
        "spin_seed": "Exact random seed for repeatable video generation. Leave at -1 (Random) for a fresh seed each run.",
        "combo_neg_preset": "Fill the Avoid (negative prompt) box with a recommended anti-artifact preset for this video model.",
        "combo_te": "Optionally override the text encoder used with this video model. Leave on Auto for standard setups.",
        "combo_vae": "Optionally override the video VAE decoder. Leave on Auto unless your model requires a specific file.",
    },
    "comic": {
        "combo_model": "Choose a local model for consistent multi-panel comic pages and character sheets.",
        "btn_load": "Load the selected model into GPU memory for multi-panel generation.",
        "btn_presets": "Load a ready-made character turnaround or multi-panel story template to get started quickly.",
        "btn_gen": "Generate all comic panels together with shared character consistency, or click Stop to cancel.",
        "combo_style": "Crisp Comic keeps tight face and style matching across panels. Free Pose relaxes layout bias for extreme angles or locked references.",
        "slider_cons": "Adjust how strongly panels share the same character look and outfit. Lower values allow more pose variety.",
        "combo_count": "Choose how many panels to generate on the page (2, 4, or 6 panels).",
        "combo_res": "Set the width and height of each individual comic panel.",
        "spin_steps": "Number of refinement steps per panel. More steps produce cleaner ink lines and shading.",
        "spin_cfg": "Controls how closely each panel follows the character and scene descriptions.",
        "spin_seed": "Base random seed for the page. Set to -1 (Random) for a new layout each time.",
        "btn_pick_ref": "Choose a character reference image from disk to carry the same look across pages.",
        "btn_lock_sel": "Lock the currently selected generated panel as the character reference for future pages.",
        "btn_clear_ref": "Clear the locked reference image and let Panel 1 anchor the character automatically.",
        "chk_labels": "Print Panel 1, Panel 2, etc. labels onto the exported comic page image.",
        "btn_save_page": "Combine all generated panels into a single comic page layout and save as a PNG.",
        "btn_to_vid": "Send the selected comic panel to Video Generation as a starting frame for animation.",
    },
    "model_viewer": {
        "btn_mode_embed": "View the model's full 3D map of concepts grouped by visual and semantic similarity.",
        "btn_mode_nbr": "Zoom into a focused 3D neighborhood of words closest to your searched or selected concept.",
        "btn_mode_layers": "Inspect individual model layers and attention heads arranged in 3D space.",
        "btn_search": "Highlight concepts and layers that respond most strongly to your search term.",
        "combo_heat_mode": "Choose whether the 3D heatmap scores text similarity, model weight strength, or both combined.",
        "btn_scan": "Scan the loaded model to map its 3D concept space and attention layers.",
        "btn_probe": "Enable Probe Mode to click empty space between words and preview a blend of nearby concepts.",
        "chk_auto_resolve": "Automatically generate quick preview cards for visible nodes after you stop orbiting, when GPU memory allows.",
        "btn_resolve_visible": "Generate quick preview images for the 4 strongest visible nodes right now.",
        "chk_billboards": "Show or hide floating 3D preview image cards on top of resolved concept nodes.",
        "chk_autorot": "Slowly orbit the 3D view automatically so you can inspect depth and clusters hands-free.",
        "slider_card_sz": "Adjust the display size of floating 3D preview image cards.",
        "btn_reset_cam": "Reset the 3D camera angle and zoom back to the default overview.",
        "btn_resolve_one": "Generate a fast low-step preview image for the currently selected concept or probe.",
        "btn_refine_crisp": "Re-render the selected concept preview at higher clarity and detail.",
        "btn_send_img": "Copy the selected concept prompt to the Image Generation tab.",
        "btn_send_vid": "Copy the selected concept prompt to the Video Generation tab.",
        "btn_erase": "Add the selected concept or attention focus to Negative Sculpt so it is suppressed in future renders.",
        "btn_fade_head": "Reduce this attention head's influence to 20% to soften its visual effect.",
        "btn_restore_head": "Restore this attention head back to 100% full strength.",
        "btn_clear_snips": "Delete cached 3D preview cards for the currently loaded model to free disk space.",
    },
    "sculpt": {
        "spin_strength": "How strongly to remove the unwanted concept (0.1 is gentle, 1.0 is full removal, above 1.0 is aggressive).",
        "spin_rank": "Controls how broadly the removal filter acts (2 is very narrow, 8 is balanced, higher values cover more variations).",
        "btn_add": "Add this concept removal rule and immediately apply it to the loaded model.",
        "btn_remove_rule": "Remove the currently highlighted concept rule and update the model.",
        "btn_clear_rules": "Delete all active concept removal rules and restore the model's original behavior.",
        "btn_reset_heads": "Restore all dampened attention heads from Model Viewer 3D back to 100% strength.",
        "slider_scale": "Master multiplier for all active concept removal rules combined (0% pauses them, 100% is normal strength).",
        "btn_rebuild": "Recompute and re-apply all active concept removal rules on the currently loaded model.",
        "btn_save": "Export your active concept removal rules as a reusable .safetensors file.",
        "btn_load": "Load a previously exported concept eraser .safetensors file.",
        "btn_compare": "Open the Image Generation tab and run a side-by-side Original vs. Sculpted A/B comparison.",
    },
    "labs": {
        "chk_guard_enabled": "Monitor GPU and system memory continuously to block unsafe runs and prevent out-of-memory freezes.",
        "spin_min_vram": "Minimum free GPU memory required before starting a new generation.",
        "spin_min_ram": "Minimum free system RAM required before starting a new generation.",
        "spin_emerg_vram": "Free GPU memory threshold that triggers an automatic emergency stop during generation.",
        "spin_max_other_gpu": "Pause or block new runs when another application is already using at least this much GPU capacity.",
        "btn_refresh": "Refresh live memory telemetry, cache usage counts, and active model diagnostics.",
        "btn_clear_snips": "Delete all cached 3D preview snippet images from disk to reclaim space.",
        "btn_probe": "Test how strongly the loaded model responds to different prompt styles and recommend negative anchors.",
        "btn_inspect_file": "Inspect any local .safetensors file on CPU (zero VRAM) to view metadata, trained tags, and recommended settings.",
        "btn_apply_neg": "Send the inspector's recommended negative prompt straight to the active Image or Video tab.",
        "btn_apply_combo": "Append the inspector's top-scoring prompt boosters to the active Image or Video tab.",
        "btn_copy_diag_json": "Copy the full raw engine diagnostics payload as JSON to your clipboard for troubleshooting.",
    },
}


def tooltip(tab_key: str, control_key: str) -> str:
    """Return the centralized plain-language tooltip for a tab control."""
    return TOOLTIPS[tab_key][control_key]


def resolve_default_model_dir(*, prefer_comfy: bool = False) -> str:
    """Return an existing starting directory for model file dialogs using env vars or Path.home()."""
    home = Path.home()
    candidates: list[Path] = []

    env_models = os.environ.get("MAGIC_MIRROR_MODELS_DIR")
    env_comfy = os.environ.get("COMFYUI_ROOT")

    if prefer_comfy:
        if env_comfy:
            candidates.append(Path(env_comfy).expanduser() / "models")
        if env_models:
            candidates.append(Path(env_models).expanduser())
        candidates.extend(
            [
                home / ".comfy" / "ComfyUI" / "models",
                home / "ComfyUI" / "models",
                home / "models",
            ]
        )
    else:
        if env_models:
            candidates.append(Path(env_models).expanduser())
        if env_comfy:
            candidates.append(Path(env_comfy).expanduser() / "models")
        candidates.extend(
            [
                home / "models",
                home / ".comfy" / "ComfyUI" / "models",
                home / "ComfyUI" / "models",
            ]
        )

    for cand in candidates:
        try:
            if cand.is_dir():
                return str(cand)
        except OSError:
            continue
    return str(home)


def format_engine_diagnostics(status: dict[str, Any] | None) -> str:
    """Format engine status dict into a clean, human-readable key-value summary."""
    if not isinstance(status, dict) or not status:
        return "Status: No model loaded yet."

    key_labels = {
        "loaded": "Model Loaded",
        "model_loaded": "Model Loaded",
        "model_id": "Active Model",
        "model_name": "Model Name",
        "backend": "Engine Backend",
        "family": "Model Family",
        "arch": "Architecture",
        "modality": "Mode",
        "device": "Compute Device",
        "dtype": "Precision",
        "offload_mode": "Memory Mode",
        "vram_gb": "VRAM Allocated",
        "busy": "Engine Busy",
        "sculpt_rules": "Active Eraser Rules",
        "head_scales": "Faded Attention Heads",
        "text_encoder": "Text Encoder",
        "vae": "VAE Decoder",
    }

    lines: list[str] = []
    seen: set[str] = set()

    def _fmt_val(val: Any) -> str:
        if val is None or val == "":
            return "None"
        if isinstance(val, bool):
            return "Yes" if val else "No"
        if isinstance(val, (list, tuple)):
            return f"{len(val)} item(s)" if len(val) > 4 else (", ".join(str(v) for v in val) or "None")
        if isinstance(val, dict):
            return f"{len(val)} entries" if val else "None"
        return str(val)

    for k, label in key_labels.items():
        if k in status:
            lines.append(f"{label}: {_fmt_val(status[k])}")
            seen.add(k)

    for k, v in status.items():
        if k in seen:
            continue
        pretty = k.replace("_", " ").strip().title()
        lines.append(f"{pretty}: {_fmt_val(v)}")

    return "\n".join(lines)
