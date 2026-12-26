"""
Free, no-sign-up model hub catalog, external hosting links, and streaming downloader
for Magic Mirror.

Supports anonymous downloads (zero account / zero API token required) from:
  - Hugging Face (un-gated Diffusers repos and direct .safetensors files)
  - ModelScope (open-weight repos and direct file downloads)
  - Civitai (public direct download URLs)
  - OpenModelDB & GitHub Releases / any direct HTTPS model URL

All downloads write to a temporary ``.part`` file and atomically rename on completion,
while temporarily toggling ``HF_HUB_OFFLINE`` only inside a ``try/finally`` block so
Magic Mirror's offline-by-default environment is always restored.
"""
from __future__ import annotations

import os
import re
import shutil
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

import requests

# ---------------------------------------------------------------------------
# Curated Free Model Hosting Sites (No Sign-Up Required)
# ---------------------------------------------------------------------------

MODEL_HOSTING_SITES: list[dict[str, str]] = [
    {
        "name": "Hugging Face (Image Models)",
        "url": "https://huggingface.co/models?pipeline_tag=text-to-image&sort=downloads",
        "tag": "Diffusers & .safetensors · No Sign-Up",
        "description": (
            "Largest open-weight model hub. All un-gated Diffusers repos and .safetensors "
            "checkpoints download free with no account — paste any repo ID or file URL here."
        ),
    },
    {
        "name": "Hugging Face (Video & DiT Models)",
        "url": "https://huggingface.co/models?pipeline_tag=text-to-video&sort=downloads",
        "tag": "Wan 2.x · Cosmos · Video DiTs",
        "description": (
            "Browse open text-to-video and image-to-video models (Wan 2.1, Wan 2.2, Cosmos) "
            "plus Comfy-Org repackaged single-file weights without logging in."
        ),
    },
    {
        "name": "ModelScope",
        "url": "https://modelscope.ai/models?tasks=text-to-image-synthesis",
        "tag": "Open Hub & Mirror · No Sign-Up",
        "description": (
            "Massive open-source model repository hosting Wan, Qwen, Flux, SDXL, and community "
            "checkpoints with free anonymous direct downloads."
        ),
    },
    {
        "name": "Civitai",
        "url": "https://civitai.com/models",
        "tag": "Community Checkpoints & LoRAs",
        "description": (
            "Community hub focused on fine-tuned .safetensors checkpoints, SDXL/Flux styles, "
            "VAEs, and LoRAs. Copy a public download link or save into ~/models."
        ),
    },
    {
        "name": "OpenModelDB",
        "url": "https://openmodeldb.info/",
        "tag": "100% Open · Zero Login",
        "description": (
            "Community-curated open database of vision, upscaling, and restoration weights "
            "with direct downloads and zero sign-up walls."
        ),
    },
    {
        "name": "Tensor.Art",
        "url": "https://tensor.art/models",
        "tag": "Community Diffusion Models",
        "description": (
            "Community showcase and hub for custom stylized, realistic, and anime diffusion "
            "checkpoints."
        ),
    },
    {
        "name": "Pollinations.ai & AI Horde (Free Hosted)",
        "url": "https://pollinations.ai/",
        "tag": "Built-in Cloud · No Sign-Up",
        "description": (
            "Zero-setup free hosted image generation already built into Magic Mirror's Image "
            "Model dropdown — ideal when you don't have local models downloaded yet."
        ),
    },
]

# ---------------------------------------------------------------------------
# Curated Ready-to-Download Free Un-Gated Models (No Sign-Up)
# ---------------------------------------------------------------------------

CURATED_FREE_MODELS: list[dict[str, Any]] = [
    {
        "id": "IDKiro/sdxs-512-0.9",
        "name": "SDXS-512-0.9 (1-Step CPU UNet)",
        "modality": "image",
        "kind": "hf_repo",
        "host": "Hugging Face",
        "size_label": "~1.4 GB",
        "dest_subdir": "",
        "folder_name": "sdxs-512-0.9",
        "page_url": "https://huggingface.co/IDKiro/sdxs-512-0.9",
        "description": (
            "True 1-step distilled Stable Diffusion UNet with built-in AutoencoderTiny VAE (CFG 0.0, 1 step). "
            "Fastest genuine local diffusion model for CPU-only machines."
        ),
    },
    {
        "id": "stabilityai/sd-turbo",
        "name": "SD-Turbo (Fast Image UNet)",
        "modality": "image",
        "kind": "hf_repo",
        "host": "Hugging Face",
        "size_label": "~2.5 GB",
        "dest_subdir": "",
        "folder_name": "sd-turbo",
        "page_url": "https://huggingface.co/stabilityai/sd-turbo",
        "description": (
            "Lightweight distilled Stable Diffusion (1–6 steps). Great starter local model — "
            "runs natively via Diffusers right after download with no sign-up."
        ),
    },
    {
        "id": "PixArt-alpha/PixArt-Sigma-XL-2-512-MS",
        "name": "PixArt-Σ 512 (Lightweight Text DiT)",
        "modality": "image",
        "kind": "hf_repo",
        "host": "Hugging Face",
        "size_label": "~2.4 GB",
        "dest_subdir": "",
        "folder_name": "PixArt-Sigma-XL-2-512-MS",
        "page_url": "https://huggingface.co/PixArt-alpha/PixArt-Sigma-XL-2-512-MS",
        "description": (
            "0.6B Diffusion Transformer (DiT) — fast, compact, and great for exploring Magic "
            "Mirror's live streaming and 3D Model Viewer."
        ),
    },
    {
        "id": "Efficient-Large-Model/Sana_600M_512px_diffusers",
        "name": "Sana 0.6B 512 (Linear DiT)",
        "modality": "image",
        "kind": "hf_repo",
        "host": "Hugging Face",
        "size_label": "~2.4 GB",
        "dest_subdir": "",
        "folder_name": "Sana_600M_512px_diffusers",
        "page_url": "https://huggingface.co/Efficient-Large-Model/Sana_600M_512px_diffusers",
        "description": (
            "Ultra-fast linear Diffusion Transformer with 32-channel DC-AE. Completely open and "
            "un-gated."
        ),
    },
    {
        "id": "stable-diffusion-v1-5/stable-diffusion-v1-5",
        "name": "Stable Diffusion 1.5 (Classic UNet)",
        "modality": "image",
        "kind": "hf_repo",
        "host": "Hugging Face",
        "size_label": "~4.3 GB",
        "dest_subdir": "",
        "folder_name": "stable-diffusion-v1-5",
        "page_url": "https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5",
        "description": (
            "Classic open UNet supporting fast 3×3 grids, img2img, inpainting, and 3D X-Ray."
        ),
    },
    {
        "id": "stabilityai/sdxl-turbo",
        "name": "SDXL-Turbo (Distilled SDXL)",
        "modality": "image",
        "kind": "hf_repo",
        "host": "Hugging Face",
        "size_label": "~6.9 GB",
        "dest_subdir": "",
        "folder_name": "sdxl-turbo",
        "page_url": "https://huggingface.co/stabilityai/sdxl-turbo",
        "description": (
            "High-quality fast distilled SDXL (4–6 steps). Open download with zero sign-up."
        ),
    },
    {
        "id": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
        "name": "Wan 2.1 T2V 1.3B (Fast Video DiT)",
        "modality": "video",
        "kind": "hf_repo",
        "host": "Hugging Face",
        "size_label": "~5.5 GB",
        "dest_subdir": "",
        "folder_name": "Wan2.1-T2V-1.3B-Diffusers",
        "page_url": "https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
        "description": (
            "Compact 1.3B open Text-to-Video Diffusion Transformer for the Video Generation tab."
        ),
    },
    {
        "id": "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
        "name": "Wan 2.2 TI2V 5B (Text & Image-to-Video)",
        "modality": "video",
        "kind": "hf_repo",
        "host": "Hugging Face",
        "size_label": "~10 GB",
        "dest_subdir": "",
        "folder_name": "Wan2.2-TI2V-5B-Diffusers",
        "page_url": "https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers",
        "description": (
            "5B Text-to-Video and Image-to-Video DiT with live temporal preview streaming."
        ),
    },
    {
        "id": "direct:sdxl-turbo-safetensors",
        "name": "SDXL-Turbo 1.0 FP16 (Single .safetensors)",
        "modality": "image",
        "kind": "file_url",
        "host": "Hugging Face",
        "size_label": "~6.9 GB",
        "dest_subdir": "checkpoints",
        "url": "https://huggingface.co/stabilityai/sdxl-turbo/resolve/main/sd_xl_turbo_1.0_fp16.safetensors",
        "filename": "sd_xl_turbo_1.0_fp16.safetensors",
        "page_url": "https://huggingface.co/stabilityai/sdxl-turbo",
        "description": (
            "Single-file .safetensors checkpoint for checkpoints/ folder (ComfyUI / external backend compatible)."
        ),
    },
    {
        "id": "direct:sd15-safetensors",
        "name": "Stable Diffusion 1.5 Pruned (Single .safetensors)",
        "modality": "image",
        "kind": "file_url",
        "host": "Hugging Face",
        "size_label": "~4.3 GB",
        "dest_subdir": "checkpoints",
        "url": "https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/resolve/main/v1-5-pruned-emaonly.safetensors",
        "filename": "v1-5-pruned-emaonly.safetensors",
        "page_url": "https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5",
        "description": (
            "Classic single-file SD 1.5 .safetensors checkpoint downloaded anonymously."
        ),
    },
]


class DownloadCancelledError(Exception):
    """Raised when the user cancels an active model download."""


class InsufficientDiskSpaceError(RuntimeError):
    """Raised when the destination volume lacks enough free space for a download."""


DISK_SPACE_SAFETY_BUFFER_BYTES: int = 512 * 1024 * 1024  # 512 MiB safety buffer
_SIZE_LABEL_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(TB|GB|MB|KB|B)\b", flags=re.IGNORECASE)
_SIZE_UNIT_MULT: dict[str, int] = {
    "B": 1,
    "KB": 1024,
    "MB": 1024**2,
    "GB": 1024**3,
    "TB": 1024**4,
}


def format_bytes(num_bytes: int) -> str:
    """Format a byte count into a human-readable string (e.g. '2.5 GB', '512 MB')."""
    val = max(0, int(num_bytes))
    if val >= 1024**3:
        return f"{val / (1024**3):.2f} GB"
    if val >= 1024**2:
        return f"{val / (1024**2):.0f} MB"
    if val >= 1024:
        return f"{val / 1024:.0f} KB"
    return f"{val} B"


def parse_size_label_bytes(size_label: str) -> int:
    """Parse an approximate size label such as '~2.5 GB' into bytes (0 if unknown)."""
    m = _SIZE_LABEL_RE.search(str(size_label or ""))
    if not m:
        return 0
    amount = float(m.group(1))
    unit = m.group(2).upper()
    return int(round(amount * _SIZE_UNIT_MULT.get(unit, 1)))


def _existing_ancestor(path: Path) -> Path:
    cur = Path(path).expanduser()
    while not cur.exists() and cur.parent != cur:
        cur = cur.parent
    return cur


def check_disk_space(
    dest_dir: Path,
    required_bytes: int,
    *,
    safety_buffer_bytes: int = DISK_SPACE_SAFETY_BUFFER_BYTES,
) -> tuple[bool, int, int]:
    """
    Check whether ``dest_dir``'s volume has at least ``required_bytes + safety_buffer_bytes`` free.

    Returns ``(has_enough, free_bytes, needed_bytes)``.
    """
    probe_dir = _existing_ancestor(dest_dir)
    usage = shutil.disk_usage(probe_dir)
    free_bytes = int(usage.free)
    needed_bytes = max(0, int(required_bytes)) + max(0, int(safety_buffer_bytes))
    return (free_bytes >= needed_bytes, free_bytes, needed_bytes)


def assert_disk_space(
    dest_dir: Path,
    required_bytes: int,
    *,
    safety_buffer_bytes: int = DISK_SPACE_SAFETY_BUFFER_BYTES,
) -> None:
    """Raise ``InsufficientDiskSpaceError`` if free disk space is below ``required_bytes + buffer``."""
    ok, free_bytes, needed_bytes = check_disk_space(
        dest_dir,
        required_bytes,
        safety_buffer_bytes=safety_buffer_bytes,
    )
    if not ok:
        raise InsufficientDiskSpaceError(
            f"Not enough free disk space in {dest_dir}: need at least {format_bytes(needed_bytes)} "
            f"(including safety buffer), only {format_bytes(free_bytes)} available."
        )


def resolve_curated_entry_path(entry: dict[str, Any], dest_root: Path) -> Path:
    """Return the expected local folder or file path for a curated catalog entry under ``dest_root``."""
    root = Path(dest_root).expanduser()
    subdir = str(entry.get("dest_subdir") or "").strip()
    dest_dir = root / subdir if subdir else root
    if entry.get("kind") == "hf_repo":
        folder_name = sanitize_filename(
            str(entry.get("folder_name") or str(entry.get("id") or "").split("/")[-1]),
            fallback="hf_model",
        )
        return dest_dir / folder_name
    filename = sanitize_filename(str(entry.get("filename") or "model.safetensors"))
    return dest_dir / filename


@dataclass(frozen=True)
class DownloadTarget:
    """Normalized download target resolved from user input (URL or repo ID)."""

    kind: str  # "file_url" | "hf_repo"
    source: str  # Direct HTTPS URL (for file_url) or "owner/repo" (for hf_repo)
    suggested_name: str  # Filename (for file_url) or local folder name (for hf_repo)
    host: str  # Display label (e.g. "Hugging Face", "ModelScope", "Civitai", "Direct URL")


_REPO_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def default_models_dir() -> Path:
    """Return the default user-writable models directory scanned by Magic Mirror."""
    return Path.home() / "models"


def sanitize_filename(name: str, fallback: str = "model.safetensors") -> str:
    """Return a single-segment safe filename without path traversal components."""
    raw = unquote(str(name or "")).strip().replace("\\", "/")
    base = raw.rsplit("/", 1)[-1].strip()
    base = base.strip(".")
    if not base:
        return fallback
    cleaned = _SAFE_NAME_RE.sub("_", base)
    return cleaned or fallback


def _detect_host_label(hostname: str) -> str:
    h = (hostname or "").lower()
    if "huggingface.co" in h or "hf-mirror.com" in h:
        return "Hugging Face"
    if "modelscope." in h:
        return "ModelScope"
    if "civitai.com" in h:
        return "Civitai"
    if "openmodeldb.info" in h:
        return "OpenModelDB"
    if "tensor.art" in h:
        return "Tensor.Art"
    if "github.com" in h or "githubusercontent.com" in h:
        return "GitHub"
    return hostname or "Direct URL"


def normalize_download_target(raw_input: str, filename: str = "") -> DownloadTarget:
    """
    Normalize a user-pasted URL or repo ID into a DownloadTarget.

    Supported inputs:
      - Hugging Face repo ID: ``stabilityai/sd-turbo`` (plus optional filename)
      - Hugging Face repo URL: ``https://huggingface.co/owner/repo``
      - Hugging Face blob/resolve file URL: ``https://huggingface.co/owner/repo/blob/main/file.safetensors``
      - ModelScope repo/file URL: ``https://modelscope.ai/models/owner/repo`` (with optional filename)
      - Any direct HTTPS URL (Civitai, OpenModelDB, GitHub Releases, etc.)
    """
    text = str(raw_input or "").strip()
    fname = str(filename or "").strip().lstrip("/")
    if not text:
        raise ValueError("Enter a model URL or Hugging Face repo ID (e.g. stabilityai/sd-turbo).")

    # 1) Bare Hugging Face repo ID: owner/repo
    if "://" not in text and _REPO_ID_RE.match(text):
        if fname:
            url = f"https://huggingface.co/{text}/resolve/main/{fname}"
            return DownloadTarget(
                kind="file_url",
                source=url,
                suggested_name=sanitize_filename(fname),
                host="Hugging Face",
            )
        folder = sanitize_filename(text.split("/", 1)[1], fallback="hf_model")
        return DownloadTarget(kind="hf_repo", source=text, suggested_name=folder, host="Hugging Face")

    # 2) URL parsing
    if "://" not in text and (
        text.startswith("huggingface.co/")
        or text.startswith("modelscope.cn/")
        or text.startswith("modelscope.ai/")
        or text.startswith("civitai.com/")
    ):
        text = "https://" + text

    parsed = urlparse(text)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(
            "Enter a valid http(s) URL or a Hugging Face repo ID in 'owner/repo' format."
        )

    host_l = parsed.netloc.lower()
    host_label = _detect_host_label(host_l)
    parts = [p for p in parsed.path.split("/") if p]

    # Hugging Face URLs
    if "huggingface.co" in host_l or "hf-mirror.com" in host_l:
        # Handle /owner/repo/blob/<rev>/<path...> -> /resolve/<rev>/<path...>
        if len(parts) >= 5 and parts[2] in ("blob", "raw", "resolve"):
            owner, repo, _mode, rev = parts[0], parts[1], parts[2], parts[3]
            rel_path = "/".join(parts[4:])
            resolve_url = f"https://{parsed.netloc}/{owner}/{repo}/resolve/{rev}/{rel_path}"
            return DownloadTarget(
                kind="file_url",
                source=resolve_url,
                suggested_name=sanitize_filename(parts[-1]),
                host="Hugging Face",
            )
        # Handle /owner/repo or /owner/repo/tree/main
        if len(parts) >= 2 and parts[0] not in ("models", "datasets", "spaces"):
            owner, repo = parts[0], parts[1]
            repo_id = f"{owner}/{repo}"
            if fname:
                resolve_url = f"https://{parsed.netloc}/{repo_id}/resolve/main/{fname}"
                return DownloadTarget(
                    kind="file_url",
                    source=resolve_url,
                    suggested_name=sanitize_filename(fname),
                    host="Hugging Face",
                )
            return DownloadTarget(
                kind="hf_repo",
                source=repo_id,
                suggested_name=sanitize_filename(repo, fallback="hf_model"),
                host="Hugging Face",
            )
        raise ValueError(
            "Enter a Hugging Face model repo URL (e.g. https://huggingface.co/owner/repo) "
            "or a direct /blob/ or /resolve/ file link."
        )

    # ModelScope URLs
    if "modelscope." in host_l:
        # /models/<owner>/<repo>/resolve/<rev>/<path...>
        if len(parts) >= 6 and parts[0] == "models" and parts[3] == "resolve":
            return DownloadTarget(
                kind="file_url",
                source=text,
                suggested_name=sanitize_filename(parts[-1]),
                host="ModelScope",
            )
        # /models/<owner>/<repo> + optional filename
        if len(parts) >= 3 and parts[0] == "models" and fname:
            owner, repo = parts[1], parts[2]
            resolve_url = f"https://modelscope.cn/models/{owner}/{repo}/resolve/master/{fname}"
            return DownloadTarget(
                kind="file_url",
                source=resolve_url,
                suggested_name=sanitize_filename(fname),
                host="ModelScope",
            )
        raise ValueError(
            "ModelScope repository URLs require a file path in the Optional File Path field "
            "(e.g. model.safetensors) or a direct /resolve/ file URL."
        )

    # Generic direct HTTP(S) file download (Civitai, OpenModelDB, GitHub Releases, etc.)
    _validate_generic_file_url(parsed, host_l, parts, fname)
    inferred = fname or (parts[-1] if parts else "downloaded_model.safetensors")
    if "." not in inferred:
        inferred = f"{inferred}.safetensors"
    return DownloadTarget(
        kind="file_url",
        source=text,
        suggested_name=sanitize_filename(inferred),
        host=host_label,
    )


_WEBPAGE_EXTS: tuple[str, ...] = (".html", ".htm", ".xhtml", ".php", ".asp", ".aspx", ".jsp")


def _validate_generic_file_url(parsed: Any, host_l: str, parts: list[str], fname: str) -> None:
    """Reject generic URLs whose path clearly points to an HTML web page rather than a model file."""
    if not parts:
        raise ValueError(
            "This URL points to a website home page, not a model file. "
            "Paste a direct file download URL or a Hugging Face repo ID."
        )
    last_l = parts[-1].lower()
    if any(last_l.endswith(ext) for ext in _WEBPAGE_EXTS):
        raise ValueError(
            "This URL points to an HTML web page rather than a direct model file. "
            "Paste a direct download link (.safetensors, .ckpt, .gguf, etc.)."
        )
    if parsed.path.endswith("/") and not fname:
        raise ValueError(
            "This URL points to a web page or folder rather than a direct model file. "
            "Paste a direct download link (.safetensors, .ckpt, .gguf, etc.)."
        )
    if "civitai.com" in host_l and parts[0].lower() == "models":
        raise ValueError(
            "This is a Civitai model web page, not a direct download link. "
            "Copy the direct download URL (e.g. https://civitai.com/api/download/models/...)."
        )
    if "tensor.art" in host_l and parts[0].lower() == "models":
        raise ValueError(
            "This is a Tensor.Art model web page, not a direct download link. "
            "Paste a direct model file download URL."
        )
    if host_l in ("github.com", "www.github.com"):
        is_direct_release = len(parts) >= 6 and parts[2] == "releases" and parts[3] == "download"
        is_raw_file = len(parts) >= 5 and parts[2] == "raw"
        if not (is_direct_release or is_raw_file):
            raise ValueError(
                "This GitHub URL points to a web page rather than a direct file download. "
                "Use a /releases/download/... or /raw/... file link."
            )


def _filename_from_content_disposition(header_val: str | None) -> str | None:
    if not header_val:
        return None
    m = re.search(r"filename\*=UTF-8''([^;]+)", header_val, flags=re.IGNORECASE)
    if m:
        return sanitize_filename(unquote(m.group(1)))
    m2 = re.search(r'filename="?([^";]+)"?', header_val, flags=re.IGNORECASE)
    if m2:
        return sanitize_filename(m2.group(1))
    return None


def download_file_url(
    url: str,
    dest_dir: Path,
    *,
    filename: str = "",
    overwrite: bool = False,
    cancel_event: threading.Event | None = None,
    progress_cb: Callable[[int, int, str], None] | None = None,
    timeout_s: float = 30.0,
    chunk_size: int = 1024 * 256,
) -> Path:
    """
    Stream-download a public model file with zero authentication into ``dest_dir``.
    Writes atomically via a ``.part`` temporary file and removes it if cancelled or failed.
    """
    dest_dir = Path(dest_dir).expanduser()
    if filename:
        pre_path = dest_dir / sanitize_filename(filename)
        if pre_path.exists() and not overwrite:
            raise FileExistsError(
                f"Destination file already exists: {pre_path}. Pass overwrite=True to replace it."
            )
    dest_dir.mkdir(parents=True, exist_ok=True)

    headers = {
        "User-Agent": "MagicMirror/0.1 (+https://github.com/magic-mirror)",
    }

    part_path: Path | None = None
    try:
        with requests.get(url, headers=headers, stream=True, allow_redirects=True, timeout=timeout_s) as resp:
            if resp.status_code in (401, 403):
                raise RuntimeError(
                    f"Server returned HTTP {resp.status_code}. This file may be gated or require an account. "
                    "Choose a public un-gated model or open the link in your browser."
                )
            if resp.status_code == 404:
                raise RuntimeError(f"File not found (HTTP 404): {url}")
            resp.raise_for_status()

            content_type = (resp.headers.get("Content-Type") or "").lower()
            if "text/html" in content_type:
                raise RuntimeError(
                    "The URL returned a webpage (HTML) instead of a model file. "
                    "Use a direct download link (e.g. a Hugging Face /resolve/main/... link or owner/repo ID)."
                )

            cd_name = _filename_from_content_disposition(resp.headers.get("Content-Disposition"))
            chosen_name = sanitize_filename(filename or cd_name or urlparse(resp.url).path.rsplit("/", 1)[-1])
            final_path = dest_dir / chosen_name
            if final_path.exists() and not overwrite:
                raise FileExistsError(
                    f"Destination file already exists: {final_path}. Pass overwrite=True to replace it."
                )
            part_path = dest_dir / f".{chosen_name}.part"

            total_bytes = 0
            try:
                total_bytes = int(resp.headers.get("Content-Length") or 0)
            except ValueError:
                total_bytes = 0

            assert_disk_space(dest_dir, total_bytes)

            downloaded = 0
            t0 = time.monotonic()
            last_report = 0.0
            if progress_cb:
                progress_cb(0, total_bytes, f"Downloading {chosen_name}…")

            with open(part_path, "wb") as fh:
                for chunk in resp.iter_content(chunk_size=chunk_size):
                    if cancel_event is not None and cancel_event.is_set():
                        raise DownloadCancelledError("Download cancelled by user.")
                    if not chunk:
                        continue
                    fh.write(chunk)
                    downloaded += len(chunk)
                    now = time.monotonic()
                    if progress_cb and (now - last_report >= 0.15 or (total_bytes and downloaded >= total_bytes)):
                        elapsed = max(0.001, now - t0)
                        speed_mb = (downloaded / (1024 * 1024)) / elapsed
                        if total_bytes > 0:
                            pct = min(100.0, downloaded * 100.0 / total_bytes)
                            msg = (
                                f"Downloading {chosen_name}: {downloaded / (1024**2):.1f} / "
                                f"{total_bytes / (1024**2):.1f} MB ({pct:.0f}% · {speed_mb:.1f} MB/s)"
                            )
                        else:
                            msg = f"Downloading {chosen_name}: {downloaded / (1024**2):.1f} MB ({speed_mb:.1f} MB/s)"
                        progress_cb(downloaded, total_bytes, msg)
                        last_report = now

        if cancel_event is not None and cancel_event.is_set():
            raise DownloadCancelledError("Download cancelled by user.")

        if final_path.exists() and not overwrite:
            raise FileExistsError(
                f"Destination file already exists: {final_path}. Pass overwrite=True to replace it."
            )
        os.replace(part_path, final_path)
        part_path = None
        if progress_cb:
            progress_cb(downloaded, total_bytes or downloaded, f"Saved {final_path.name}")
        return final_path
    except Exception:
        if part_path is not None and part_path.exists():
            try:
                part_path.unlink()
            except OSError:
                pass
        raise


def download_hf_repo(
    repo_id: str,
    dest_dir: Path,
    *,
    folder_name: str = "",
    allow_patterns: list[str] | None = None,
    overwrite: bool = False,
    cancel_event: threading.Event | None = None,
    progress_cb: Callable[[int, int, str], None] | None = None,
) -> Path:
    """
    Download an un-gated Hugging Face Diffusers repository anonymously (``token=False``)
    into ``dest_dir / folder_name`` so Magic Mirror can run it 100% offline afterward.
    """
    from huggingface_hub import HfApi, hf_hub_url

    dest_dir = Path(dest_dir).expanduser()
    clean_folder = sanitize_filename(folder_name or repo_id.split("/", 1)[-1], fallback="hf_model")
    target_dir = dest_dir / clean_folder
    if target_dir.exists() and not overwrite:
        raise FileExistsError(
            f"Destination folder already exists: {target_dir}. Pass overwrite=True to replace it."
        )
    tmp_dir = dest_dir / f".{clean_folder}.downloading"

    prev_hf_offline = os.environ.get("HF_HUB_OFFLINE")
    try:
        os.environ["HF_HUB_OFFLINE"] = "0"
        if progress_cb:
            progress_cb(0, 0, f"Fetching file list for {repo_id} (no sign-up)…")

        api = HfApi(token=False)
        try:
            info = api.model_info(repo_id, files_metadata=True, token=False)
        except Exception as exc:
            msg = str(exc)
            if "401" in msg or "403" in msg or "gated" in msg.lower():
                raise RuntimeError(
                    f"Repository '{repo_id}' is gated and requires a Hugging Face login. "
                    "Choose an un-gated model (such as SD-Turbo, SDXL-Turbo, PixArt-Σ, Sana, or Wan 2.x)."
                ) from exc
            raise RuntimeError(f"Could not read Hugging Face repo '{repo_id}': {exc}") from exc

        siblings = list(getattr(info, "siblings", None) or [])
        if not siblings:
            raise RuntimeError(f"Repository '{repo_id}' returned no downloadable files.")

        selected: list[tuple[str, int]] = []
        # Skip massive duplicate weight formats (.ckpt, .bin when safetensors exist,
        # fp32 duplicates when fp16 variant exists in same folder, flax/onnx/openvino)
        all_names = {str(getattr(s, "rfilename", "")) for s in siblings}
        has_safetensors = any(n.endswith(".safetensors") for n in all_names)
        for s in siblings:
            rf = str(getattr(s, "rfilename", "") or "")
            if not rf or rf.startswith("."):
                continue
            low = rf.lower()
            if any(low.endswith(ext) for ext in (".msgpack", ".h5", ".onnx", ".xml", ".ckpt", ".md")):
                continue
            if has_safetensors and low.endswith(".bin"):
                continue
            # Prefer non-variant safetensors or fp16? Diffusers from_pretrained() without variant="fp16"
            # loads the standard filename (e.g. model.safetensors), so skip .fp16.safetensors when standard exists.
            if low.endswith(".fp16.safetensors"):
                std_name = rf[: -len(".fp16.safetensors")] + ".safetensors"
                if std_name in all_names:
                    continue
            if low.endswith(".non_ema.safetensors"):
                std_name = rf[: -len(".non_ema.safetensors")] + ".safetensors"
                if std_name in all_names:
                    continue
            if allow_patterns:
                from fnmatch import fnmatch

                if not any(fnmatch(rf, pat) for pat in allow_patterns):
                    continue
            sz = int(getattr(s, "size", 0) or 0)
            selected.append((rf, sz))

        if not selected:
            # Fallback if allow_patterns didn't match fp16 variants: include all non-duplicate files
            for s in siblings:
                rf = str(getattr(s, "rfilename", "") or "")
                if not rf or rf.startswith(".") or rf.lower().endswith((".msgpack", ".h5", ".onnx", ".ckpt")):
                    continue
                if has_safetensors and rf.lower().endswith(".bin"):
                    continue
                selected.append((rf, int(getattr(s, "size", 0) or 0)))

        total_bytes = sum(sz for _, sz in selected)
        assert_disk_space(dest_dir, total_bytes)
        downloaded_total = 0

        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
        tmp_dir.mkdir(parents=True, exist_ok=True)

        for idx, (rel_file, _sz) in enumerate(selected, start=1):
            if cancel_event is not None and cancel_event.is_set():
                raise DownloadCancelledError("Download cancelled by user.")

            # Guard against path traversal in repo filenames
            rel_path = Path(rel_file)
            if rel_path.is_absolute() or ".." in rel_path.parts:
                continue

            out_file = tmp_dir / rel_path
            out_file.parent.mkdir(parents=True, exist_ok=True)
            file_url = hf_hub_url(repo_id=repo_id, filename=rel_file)

            base_done = downloaded_total

            def _on_file_progress(
                file_done: int,
                _file_tot: int,
                _msg: str,
                *,
                _base_done: int = base_done,
                _idx: int = idx,
                _rel_path: Path = rel_path,
            ) -> None:
                if progress_cb:
                    cur = _base_done + file_done
                    pct = f" ({min(100.0, cur * 100.0 / total_bytes):.0f}%)" if total_bytes > 0 else ""
                    progress_cb(
                        cur,
                        total_bytes,
                        f"[{_idx}/{len(selected)}] {_rel_path.name}{pct} · {cur / (1024**2):.1f} MB",
                    )

            saved = download_file_url(
                file_url,
                out_file.parent,
                filename=out_file.name,
                overwrite=True,
                cancel_event=cancel_event,
                progress_cb=_on_file_progress,
            )
            downloaded_total += saved.stat().st_size if saved.is_file() else 0

        if target_dir.exists():
            if not overwrite:
                raise FileExistsError(
                    f"Destination folder already exists: {target_dir}. Pass overwrite=True to replace it."
                )
            shutil.rmtree(target_dir, ignore_errors=True)
        os.replace(tmp_dir, target_dir)
        if progress_cb:
            progress_cb(
                downloaded_total,
                total_bytes or downloaded_total,
                f"Downloaded {repo_id} → {target_dir.name}",
            )
        return target_dir
    except Exception:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
        raise
    finally:
        if prev_hf_offline is None:
            os.environ.pop("HF_HUB_OFFLINE", None)
        else:
            os.environ["HF_HUB_OFFLINE"] = prev_hf_offline


def execute_download(
    target: DownloadTarget,
    dest_dir: Path,
    *,
    allow_patterns: list[str] | None = None,
    overwrite: bool = False,
    cancel_event: threading.Event | None = None,
    progress_cb: Callable[[int, int, str], None] | None = None,
) -> Path:
    """Execute a normalized DownloadTarget into ``dest_dir``."""
    if target.kind == "hf_repo":
        return download_hf_repo(
            target.source,
            dest_dir,
            folder_name=target.suggested_name,
            allow_patterns=allow_patterns,
            overwrite=overwrite,
            cancel_event=cancel_event,
            progress_cb=progress_cb,
        )
    if target.kind == "file_url":
        return download_file_url(
            target.source,
            dest_dir,
            filename=target.suggested_name,
            overwrite=overwrite,
            cancel_event=cancel_event,
            progress_cb=progress_cb,
        )
    raise ValueError(f"Unsupported download target kind: {target.kind}")
