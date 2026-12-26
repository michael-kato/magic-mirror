"""Shared plain-language error recovery mapping and diagnostic sanitization for Magic Mirror."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from logging_utils import format_diagnostics_summary, sanitize_message


class RecoveryOperation(StrEnum):
    """
    Error-recovery operation keys for ``map_exception_to_recovery``.

    Intentionally separate from ``domain_types.PreflightAction``: while several
    names overlap (e.g. ``load_model``, ``scan_3d``), recovery operations also
    cover UI/file/LoRA actions (``generate``, ``generate_comic``, ``save_lora``,
    ``open_image``, etc.) that are not preflight guard actions.
    """

    LOAD_MODEL = "load_model"
    GENERATE = "generate"
    COMPARE_AB = "compare_ab"
    SCAN_3D = "scan_3d"
    SEARCH_HEATMAP = "search_heatmap"
    RESOLVE_SNIPPETS = "resolve_snippets"
    REBUILD_LORA = "rebuild_lora"
    SAVE_LORA = "save_lora"
    LOAD_LORA = "load_lora"
    EXPORT_VIDEO = "export_video"
    REDRAW_VIDEO = "redraw_video"
    GENERATE_COMIC = "generate_comic"
    SCAN_XRAY_2D = "scan_xray_2d"
    DECODE_DICTIONARY = "decode_dictionary"
    PROBE_ACTIVATIONS = "probe_activations"
    OPEN_IMAGE = "open_image"
    SAVE_IMAGE = "save_image"
    PREFLIGHT = "preflight"
    UI_ACTION = "ui_action"


# HelpAboutDialog tab indices (kept decoupled from PySide6 imports)
HELP_TAB_CHEAT_SHEET = 0
HELP_TAB_PROMPTS = 1
HELP_TAB_TOOLS = 2
HELP_TAB_SHORTCUTS = 3


@dataclass(frozen=True)
class RecoveryInfo:
    """Plain-language recovery guidance for display in the inline recovery banner."""

    title: str
    guidance: str
    category: str = "generic"
    retry_label: str = "Retry"
    help_tab: int = HELP_TAB_CHEAT_SHEET
    details: str = ""
    operation: str = ""

    def formatted_details(self, extra_redactions: Sequence[str] = ()) -> str:
        """Return a clipboard-safe diagnostic summary with home paths and prompts stripped."""
        parts = [f"Error: {self.title}"]
        if self.operation:
            parts.append(f"Operation: {self.operation}")
        parts.append(f"Category: {self.category}")
        if self.guidance:
            parts.append(f"Next step: {self.guidance}")
        if self.details:
            sanitized = sanitize_message(self.details, extra_redactions=extra_redactions)
            if sanitized:
                parts.append(f"Summary: {sanitized}")
        recent = format_diagnostics_summary(limit=6)
        if recent:
            recent_lines = [
                sanitize_message(line, extra_redactions=extra_redactions)
                for line in recent.splitlines()
                if line.strip()
            ]
            if recent_lines:
                parts.append("Recent diagnostics (in-memory):")
                parts.extend(recent_lines)
        return "\n".join(parts)


_OP_TITLES: dict[str, str] = {
    RecoveryOperation.LOAD_MODEL: "Couldn't load model",
    RecoveryOperation.GENERATE: "Generation paused",
    RecoveryOperation.COMPARE_AB: "Compare run paused",
    RecoveryOperation.SCAN_3D: "3D model scan failed",
    RecoveryOperation.SEARCH_HEATMAP: "3D heatmap search failed",
    RecoveryOperation.RESOLVE_SNIPPETS: "3D snippet preview paused",
    RecoveryOperation.REBUILD_LORA: "Couldn't update Negative LoRA",
    RecoveryOperation.SAVE_LORA: "Couldn't save Negative LoRA",
    RecoveryOperation.LOAD_LORA: "Couldn't load Negative LoRA",
    RecoveryOperation.EXPORT_VIDEO: "Video export failed",
    RecoveryOperation.REDRAW_VIDEO: "Video redraw paused",
    RecoveryOperation.GENERATE_COMIC: "Comic panel run paused",
    RecoveryOperation.SCAN_XRAY_2D: "2D Brain X-Ray failed",
    RecoveryOperation.DECODE_DICTIONARY: "Model Dictionary decode failed",
    RecoveryOperation.PROBE_ACTIVATIONS: "Prompt activation probe failed",
    RecoveryOperation.OPEN_IMAGE: "Couldn't open image file",
    RecoveryOperation.SAVE_IMAGE: "Couldn't save image file",
    RecoveryOperation.PREFLIGHT: "Safety Guard paused run",
    RecoveryOperation.UI_ACTION: "Unexpected workspace error",
}


def map_exception_to_recovery(
    exc_or_msg: BaseException | str,
    *,
    operation: str = "",
    context: dict[str, Any] | None = None,
    extra_redactions: Sequence[str] = (),
) -> RecoveryInfo:
    """Map raw worker, GPU, model-loading, or file exceptions to plain-language recovery guidance."""
    if isinstance(exc_or_msg, BaseException):
        exc_name = type(exc_or_msg).__name__
        raw_msg = str(exc_or_msg)
        raw_full = f"{exc_name}: {raw_msg}" if raw_msg else exc_name
    else:
        exc_name = ""
        raw_msg = str(exc_or_msg or "")
        raw_full = raw_msg

    lower = raw_full.lower()
    sanitized_details = sanitize_message(raw_full, extra_redactions=extra_redactions)
    op = str(operation or "").strip()
    ctx = context or {}

    # 1) GPU / VRAM Out of Memory
    if (
        "outofmemoryerror" in lower
        or "out of memory" in lower
        or "cuda oom" in lower
        or "hip error: out of memory" in lower
        or ("vram" in lower and ("insufficient" in lower or "limit" in lower or "oom" in lower or "exceed" in lower))
        or ("allocat" in lower and ("cuda" in lower or "hip" in lower or "gpu" in lower or "mps" in lower))
    ):
        title = "Generation paused: GPU memory limit reached"
        if op == RecoveryOperation.LOAD_MODEL:
            title = "Model load paused: GPU memory limit reached"
            guidance = "Enable CPU offload or choose a smaller checkpoint, then retry."
        elif op == RecoveryOperation.GENERATE_COMIC:
            title = "Comic run paused: GPU memory limit reached"
            guidance = "Lower panel resolution or panel count, then retry."
        else:
            guidance = "Lower resolution to 768×768 or reduce batch grid, then retry."
        return RecoveryInfo(
            title=title,
            guidance=guidance,
            category="vram",
            retry_label="Retry",
            help_tab=HELP_TAB_CHEAT_SHEET,
            details=sanitized_details,
            operation=op,
        )

    # 1.5) Unsupported / external-runtime-only checkpoint format
    if (
        "optional external fallback backend" in lower
        or "magic_mirror_ext_backend" in lower
        or "unsupported checkpoint" in lower
    ):
        return RecoveryInfo(
            title="Checkpoint format not natively supported",
            guidance=(
                "This checkpoint uses a custom quantized/external format. Choose a native Cosmos/Anima, "
                "SDXL/SD 1.5, or Wan 2.2 Video model — or set MAGIC_MIRROR_EXT_BACKEND."
            ),
            category="unsupported_checkpoint",
            retry_label="Open Image Tab",
            help_tab=HELP_TAB_CHEAT_SHEET,
            details=sanitized_details,
            operation=op,
        )

    # 2) No model loaded
    if (
        op != RecoveryOperation.LOAD_MODEL
        and (
            "load a model first" in lower
            or "load an image or video model first" in lower
            or "load a native cosmos" in lower
            or "no model loaded" in lower
            or "pipe is none" in lower
        )
    ):
        return RecoveryInfo(
            title="No model loaded yet",
            guidance="Load a local model, pick a Free Hosted model (no sign-up), or open Get Models from the Image or Video tab.",
            category="model_missing",
            retry_label="Open Image Tab",
            help_tab=HELP_TAB_CHEAT_SHEET,
            details=sanitized_details,
            operation=op,
        )

    # 2.5) Local-only feature invoked with a remote hosted model
    if (
        "cannot run on a remote hosted model" in lower
        or "cannot run on a free hosted" in lower
        or "requires a local video model" in lower
        or "inspects local model weights" in lower
    ):
        return RecoveryInfo(
            title="Local model required",
            guidance=raw_msg or "This feature requires a local model. Download a free local model via '⬇ Get Models'.",
            category="hosted_unsupported",
            retry_label="Open Image Tab",
            help_tab=HELP_TAB_CHEAT_SHEET,
            details=sanitized_details,
            operation=op,
        )

    # 3) Permission denied / read-only folder
    if (
        isinstance(exc_or_msg, PermissionError)
        or "permission denied" in lower
        or "read-only file system" in lower
        or "read-only" in lower
        or "errno 13" in lower
        or "errno 30" in lower
        or "access is denied" in lower
    ):
        if op in ("save_image", "save_lora", "export_video"):
            title = "Couldn't save file: folder is not writable"
            guidance = "Choose a writable folder and try saving again."
        else:
            title = "Couldn't access file: permission denied"
            guidance = "Check folder permissions or choose another path."
        return RecoveryInfo(
            title=title,
            guidance=guidance,
            category="permission",
            retry_label="Choose Another Path",
            help_tab=HELP_TAB_SHORTCUTS,
            details=sanitized_details,
            operation=op,
        )

    # 4) Disk full
    if "no space left on device" in lower or "errno 28" in lower or "disk full" in lower:
        return RecoveryInfo(
            title="Not enough disk space",
            guidance="Free up disk space or choose another folder on a drive with space.",
            category="disk_full",
            retry_label="Choose Another Path",
            help_tab=HELP_TAB_SHORTCUTS,
            details=sanitized_details,
            operation=op,
        )

    # 5) Corrupt or unsupported image
    if (
        "unidentifiedimageerror" in lower
        or "cannot identify image file" in lower
        or "decompressionbomberror" in lower
        or "image file is truncated" in lower
        or (op == "open_image" and ("corrupt" in lower or "decoder" in lower or "oserror" in lower or "valueerror" in lower))
    ):
        return RecoveryInfo(
            title="Couldn't open image file",
            guidance="The file may be damaged or unsupported. Choose another PNG, JPG, or WebP image.",
            category="file_read",
            retry_label="Choose Another Path",
            help_tab=HELP_TAB_SHORTCUTS,
            details=sanitized_details,
            operation=op,
        )

    # 6) File or model not found
    if isinstance(exc_or_msg, FileNotFoundError) or "no such file or directory" in lower or "filenotfounderror" in lower:
        if op in ("open_image", "save_image"):
            return RecoveryInfo(
                title="File or folder not found",
                guidance="Verify the path exists and choose another file or folder.",
                category="file_not_found",
                retry_label="Choose Another Path",
                help_tab=HELP_TAB_SHORTCUTS,
                details=sanitized_details,
                operation=op,
            )
        return RecoveryInfo(
            title="Model or asset file not found",
            guidance="Check that the local checkpoint path still exists, then retry.",
            category="model_load",
            retry_label="Retry",
            help_tab=HELP_TAB_CHEAT_SHEET,
            details=sanitized_details,
            operation=op,
        )

    # 6.5) Free hosted provider temporary error / rate limit
    if (
        "pollinations" in lower
        or "ai horde" in lower
        or "aihorde" in lower
        or "rate-limited" in lower
        or "rate limit" in lower
    ):
        return RecoveryInfo(
            title="Free hosted model temporarily unavailable",
            guidance="Retry shortly, switch between Pollinations and AI Horde, or download a local model via Get Models.",
            category="hosted_unavailable",
            retry_label="Retry",
            help_tab=HELP_TAB_CHEAT_SHEET,
            details=sanitized_details,
            operation=op,
        )

    # 7) Offline / network / HuggingFace hub
    if (
        "local_files_only" in lower
        or "offline" in lower
        or "huggingface" in lower
        or "connectionerror" in lower
        or "max retries exceeded" in lower
    ):
        return RecoveryInfo(
            title="Model files not available offline",
            guidance=(
                "Select a local checkpoint, or connect online "
                "to use Model Hub (Get Models) and Hosted Cloud models."
            ),
            category="network_offline",
            retry_label="Retry",
            help_tab=HELP_TAB_CHEAT_SHEET,
            details=sanitized_details,
            operation=op,
        )

    # 8) Safetensors / checkpoint / LoRA compatibility
    if (
        "safetensor" in lower
        or "state_dict" in lower
        or "size mismatch" in lower
        or "invalid header" in lower
        or op in (RecoveryOperation.REBUILD_LORA, RecoveryOperation.LOAD_LORA, RecoveryOperation.SAVE_LORA)
    ):
        title = _OP_TITLES.get(op, "Model or LoRA error")
        if op == RecoveryOperation.SAVE_LORA:
            guidance = "Choose a writable path and make sure at least one LoRA rule is built."
            retry_label = "Choose Another Path"
        elif op == RecoveryOperation.LOAD_LORA:
            guidance = "Verify the .safetensors LoRA matches the currently loaded model architecture."
            retry_label = "Retry"
        else:
            guidance = "Verify the checkpoint file is complete and compatible with the loaded model."
            retry_label = "Retry"
        return RecoveryInfo(
            title=title,
            guidance=guidance,
            category="lora" if "lora" in op else "model_load",
            retry_label=retry_label,
            help_tab=HELP_TAB_TOOLS,
            details=sanitized_details,
            operation=op,
        )

    # 9) Video export / ffmpeg
    if op == "export_video" or "ffmpeg" in lower or "imageio" in lower:
        return RecoveryInfo(
            title="Video export failed",
            guidance="Check folder permissions and disk space, or choose another output path.",
            category="video_export",
            retry_label="Retry",
            help_tab=HELP_TAB_CHEAT_SHEET,
            details=sanitized_details,
            operation=op,
        )

    # 10) Save image generic OSError / ValueError
    if op == "save_image":
        return RecoveryInfo(
            title="Couldn't save image file",
            guidance="Check the filename extension and folder permissions, then choose another path.",
            category="file_write",
            retry_label="Choose Another Path",
            help_tab=HELP_TAB_SHORTCUTS,
            details=sanitized_details,
            operation=op,
        )

    if op == "open_image":
        return RecoveryInfo(
            title="Couldn't open image file",
            guidance="Choose a valid PNG, JPG, or WebP image file.",
            category="file_read",
            retry_label="Choose Another Path",
            help_tab=HELP_TAB_SHORTCUTS,
            details=sanitized_details,
            operation=op,
        )

    # 11) Preflight safety guard
    if op == "preflight":
        suggestion = str(ctx.get("suggestion") or "").strip()
        guidance = suggestion or "Lower resolution, batch size, or free GPU memory, then retry."
        return RecoveryInfo(
            title="Safety Guard paused run: low VRAM or RAM",
            guidance=guidance,
            category="vram",
            retry_label="Retry",
            help_tab=HELP_TAB_CHEAT_SHEET,
            details=sanitized_details,
            operation=op,
        )

    # 12) Generic fallback
    title = _OP_TITLES.get(op, "Action couldn't be completed")
    if op == "ui_action":
        guidance = "Workspace stayed active. Copy Details for diagnostics or retry your last step."
    else:
        guidance = "Check your current settings or model selection, then retry."
    return RecoveryInfo(
        title=title,
        guidance=guidance,
        category="ui_error" if op == "ui_action" else "generic",
        retry_label="Retry",
        help_tab=HELP_TAB_CHEAT_SHEET,
        details=sanitized_details,
        operation=op,
    )
