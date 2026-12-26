"""Video-to-video frame redraw pipeline using an image diffusion model plus original audio muxing."""

from __future__ import annotations

import random
import re
import shutil
import subprocess
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from domain_types import PreviewDecoder, StreamEventType
from engine_core.catalog import GenerateRequest

_AUDIO_STREAM_RE = re.compile(r"Stream\s+#\d+:\d+.*:\s+Audio:", re.IGNORECASE)
_DURATION_RE = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")
_FPS_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:fps|tbr)\b", re.IGNORECASE)
_RESOLUTION_RE = re.compile(r"Stream\s+#\d+:\d+.*Video:.*?,\s*(\d{2,5})x(\d{2,5})\b", re.IGNORECASE)


@dataclass(frozen=True)
class VideoMetadata:
    """Basic metadata probed from an input video file."""

    path: str
    width: int
    height: int
    fps: float
    frame_count: int
    duration_sec: float
    has_audio: bool


@dataclass
class VideoRedrawRequest:
    """Parameters for redrawing every N-th frame of a video and re-muxing original audio."""

    run_id: str
    input_video_path: str
    output_video_path: str | None = None
    frame_stride: int = 4
    max_frames: int = 0
    keep_audio: bool = True
    lock_seed: bool = True
    prompt: str = ""
    negative_prompt: str = ""
    strength: float = 0.55
    steps: int = 16
    guidance_scale: float = 7.5
    width: int = 0
    height: int = 0
    seed: int = -1
    scheduler: str = "default"
    preview_decoder: str = PreviewDecoder.TAESD
    preview_stage: str = "x0"
    model_id: str | None = None
    text_encoder_path: str | None = None
    vae_path: str | None = None
    offload_mode: str = "auto"
    allow_online: bool = False
    half_step_cfg: bool = False
    teacache: bool = False
    liteca_mode: str = "balanced"


def get_ffmpeg_executable() -> str:
    """Locate the bundled imageio-ffmpeg binary or fall back to ffmpeg on PATH."""
    try:
        import imageio_ffmpeg

        exe_path = imageio_ffmpeg.get_ffmpeg_exe()
        if exe_path and Path(exe_path).is_file():
            return exe_path
    except Exception:
        pass

    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg

    raise RuntimeError(
        "FFmpeg executable not found. Install 'imageio-ffmpeg' or add 'ffmpeg' to PATH."
    )


def _probe_ffmpeg_stderr(video_path: Path) -> str:
    """Run ``ffmpeg -hide_banner -i <video>`` and return its stderr stream description."""
    ffmpeg_exe = get_ffmpeg_executable()
    cmd = [ffmpeg_exe, "-hide_banner", "-i", str(video_path)]
    creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=20,
        creationflags=creation_flags,
    )
    return proc.stderr or ""


def _parse_duration_seconds(ffmpeg_stderr: str) -> float:
    match = _DURATION_RE.search(ffmpeg_stderr)
    if not match:
        return 0.0
    hours = float(match.group(1))
    minutes = float(match.group(2))
    seconds = float(match.group(3))
    return hours * 3600.0 + minutes * 60.0 + seconds


def probe_video_metadata(video_path: str | Path) -> VideoMetadata:
    """Inspect an input video file for dimensions, frame rate, duration, frame count, and audio."""
    resolved_path = Path(video_path)
    if not resolved_path.is_file():
        raise FileNotFoundError(f"Input video not found: {resolved_path}")

    width = 0
    height = 0
    fps = 0.0
    duration_sec = 0.0
    frame_count = 0

    try:
        import imageio_ffmpeg

        reader = imageio_ffmpeg.read_frames(str(resolved_path))
        try:
            meta = next(reader)
        finally:
            reader.close()

        size = meta.get("size") or (0, 0)
        if isinstance(size, (tuple, list)) and len(size) == 2:
            width = int(size[0] or 0)
            height = int(size[1] or 0)
        fps = float(meta.get("fps") or 0.0)
        duration_sec = float(meta.get("duration") or 0.0)
        nframes = meta.get("nframes")
        if nframes is not None and isinstance(nframes, (int, float)) and nframes > 0 and nframes != float("inf"):
            frame_count = int(round(nframes))
    except Exception:
        pass

    ffmpeg_stderr = ""
    try:
        ffmpeg_stderr = _probe_ffmpeg_stderr(resolved_path)
    except Exception:
        ffmpeg_stderr = ""

    has_audio = bool(_AUDIO_STREAM_RE.search(ffmpeg_stderr))

    if width <= 0 or height <= 0:
        res_match = _RESOLUTION_RE.search(ffmpeg_stderr)
        if res_match:
            width = int(res_match.group(1))
            height = int(res_match.group(2))

    if fps <= 0.0:
        fps_match = _FPS_RE.search(ffmpeg_stderr)
        if fps_match:
            fps = float(fps_match.group(1))

    if duration_sec <= 0.0:
        duration_sec = _parse_duration_seconds(ffmpeg_stderr)

    if fps <= 0.0:
        fps = 24.0

    if frame_count <= 0 and duration_sec > 0.0:
        frame_count = max(1, int(round(duration_sec * fps)))

    if duration_sec <= 0.0 and frame_count > 0:
        duration_sec = frame_count / fps

    return VideoMetadata(
        path=str(resolved_path),
        width=width,
        height=height,
        fps=fps,
        frame_count=frame_count,
        duration_sec=duration_sec,
        has_audio=has_audio,
    )


def compute_sampled_frame_indices(
    total_frames: int,
    frame_stride: int,
    max_frames: int = 0,
) -> list[int]:
    """Return 0-based frame indices sampled every *frame_stride* frames."""
    safe_total = max(0, int(total_frames))
    safe_stride = max(1, int(frame_stride))
    indices = list(range(0, safe_total, safe_stride))
    safe_max = max(0, int(max_frames))
    if safe_max > 0:
        indices = indices[:safe_max]
    return indices


def compute_target_dimensions(
    source_width: int,
    source_height: int,
    requested_width: int = 0,
    requested_height: int = 0,
    *,
    max_side: int = 768,
    align: int = 64,
    min_dim: int = 64,
) -> tuple[int, int]:
    """Compute aligned diffusion width and height, preserving aspect ratio when auto-fitted."""
    safe_align = max(2, int(align))
    safe_min = max(safe_align, int(min_dim))

    if requested_width > 0 and requested_height > 0:
        aligned_w = max(safe_min, (int(requested_width) // safe_align) * safe_align)
        aligned_h = max(safe_min, (int(requested_height) // safe_align) * safe_align)
        return aligned_w, aligned_h

    src_w = max(safe_min, int(source_width or 512))
    src_h = max(safe_min, int(source_height or 512))
    longest = max(src_w, src_h)
    scale = min(1.0, float(max_side) / float(longest))

    scaled_w = max(safe_min, int(round(src_w * scale)))
    scaled_h = max(safe_min, int(round(src_h * scale)))

    aligned_w = max(safe_min, int(round(scaled_w / safe_align)) * safe_align)
    aligned_h = max(safe_min, int(round(scaled_h / safe_align)) * safe_align)
    return aligned_w, aligned_h


def extract_sampled_frames(
    video_path: str | Path,
    frame_stride: int = 4,
    *,
    max_frames: int = 0,
    cancel_check: Callable[[], bool] | None = None,
) -> tuple[VideoMetadata, list[tuple[int, Image.Image]]]:
    """Read an input video sequentially and return every *frame_stride*-th frame as PIL RGB images."""
    metadata = probe_video_metadata(video_path)
    safe_stride = max(1, int(frame_stride))
    safe_max = max(0, int(max_frames))

    import imageio.v2 as imageio

    sampled: list[tuple[int, Image.Image]] = []
    total_seen = 0
    reader = imageio.get_reader(str(video_path), "ffmpeg")
    try:
        for frame_index, frame_array in enumerate(reader):
            total_seen = frame_index + 1
            if cancel_check is not None and cancel_check():
                break
            if frame_index % safe_stride != 0:
                continue
            pil_frame = Image.fromarray(frame_array).convert("RGB")
            sampled.append((frame_index, pil_frame))
            if safe_max > 0 and len(sampled) >= safe_max:
                break
    finally:
        reader.close()

    if total_seen > metadata.frame_count:
        updated_duration = total_seen / metadata.fps if metadata.fps > 0 else metadata.duration_sec
        metadata = VideoMetadata(
            path=metadata.path,
            width=metadata.width,
            height=metadata.height,
            fps=metadata.fps,
            frame_count=total_seen,
            duration_sec=updated_duration,
            has_audio=metadata.has_audio,
        )

    return metadata, sampled


def _ensure_even_size(image: Image.Image) -> Image.Image:
    """Pad or crop by at most 1 pixel so width and height are even for H.264 yuv420p."""
    rgb = image.convert("RGB")
    even_w = max(2, rgb.width - (rgb.width % 2))
    even_h = max(2, rgb.height - (rgb.height % 2))
    if even_w == rgb.width and even_h == rgb.height:
        return rgb
    return rgb.resize((even_w, even_h), Image.Resampling.LANCZOS)


def assemble_video_with_audio(
    frames: list[Image.Image],
    output_path: str | Path,
    *,
    source_video_path: str | Path | None = None,
    source_fps: float = 24.0,
    frame_stride: int = 1,
    keep_audio: bool = True,
) -> str:
    """Encode redrawn frames into a video and optionally mux the original video's audio track."""
    if not frames:
        raise ValueError("No redrawn frames available to export.")

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ext = out_path.suffix.lower()

    safe_source_fps = max(1.0, float(source_fps or 24.0))
    safe_stride = max(1, int(frame_stride))
    effective_fps = max(0.1, safe_source_fps / float(safe_stride))

    if ext == ".gif":
        import imageio.v2 as imageio
        import numpy as np

        frame_arrays = [np.asarray(im.convert("RGB")) for im in frames]
        gif_fps = max(1, int(round(effective_fps)))
        imageio.mimsave(str(out_path), frame_arrays, fps=gif_fps, loop=0)
        return str(out_path)

    ffmpeg_exe = get_ffmpeg_executable()
    first_frame = _ensure_even_size(frames[0])
    target_size = first_frame.size

    source_has_audio = False
    source_path_obj: Path | None = None
    if keep_audio and source_video_path:
        candidate = Path(source_video_path)
        if candidate.is_file():
            source_path_obj = candidate
            try:
                source_has_audio = probe_video_metadata(candidate).has_audio
            except Exception:
                source_has_audio = True

    creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    with tempfile.TemporaryDirectory(prefix="magic_mirror_redraw_") as temp_dir:
        temp_root = Path(temp_dir)
        for idx, frame in enumerate(frames):
            rgb = frame.convert("RGB")
            if rgb.size != target_size:
                rgb = rgb.resize(target_size, Image.Resampling.LANCZOS)
            frame_file = temp_root / f"frame_{idx:06d}.png"
            rgb.save(frame_file, format="PNG")

        pattern = str(temp_root / "frame_%06d.png")
        cmd: list[str] = [
            ffmpeg_exe,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-framerate",
            f"{effective_fps:.6f}",
            "-i",
            pattern,
        ]

        if source_has_audio and source_path_obj is not None:
            cmd.extend(["-i", str(source_path_obj)])
            cmd.extend(["-map", "0:v:0", "-map", "1:a:0?"])
        else:
            cmd.extend(["-map", "0:v:0"])

        cmd.extend(
            [
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-r",
                f"{safe_source_fps:.6f}",
                "-movflags",
                "+faststart",
            ]
        )

        if source_has_audio and source_path_obj is not None:
            cmd.extend(["-c:a", "aac", "-b:a", "192k", "-shortest"])

        cmd.append(str(out_path))

        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=creation_flags,
        )
        if proc.returncode != 0:
            err_msg = (proc.stderr or proc.stdout or "Unknown FFmpeg error").strip()
            raise RuntimeError(f"FFmpeg failed to assemble video: {err_msg}")

    return str(out_path)


def _validate_image_model_loaded(engine: Any, req: VideoRedrawRequest, emit: Callable[[dict[str, Any]], None]) -> None:
    """Ensure an image diffusion model is loaded and ready for img2img redraw."""
    requested_model = str(req.model_id or "").strip()
    current_model = str(getattr(engine, "model_id", "") or "").strip()
    pipe = getattr(engine, "pipe", None)

    if requested_model and (pipe is None or current_model != requested_model):
        emit({"type": "status", "message": f"Loading image model {Path(requested_model).name}…"})
        engine.load_model(
            requested_model,
            emit=emit,
            offload_mode=req.offload_mode,
            text_encoder_path=req.text_encoder_path,
            vae_path=req.vae_path,
            allow_online=req.allow_online,
        )

    if getattr(engine, "pipe", None) is None:
        raise RuntimeError("Load an image diffusion model first before running Video Redraw.")

    caps = getattr(engine, "capabilities", {}) or {}
    if bool(caps.get("is_video")):
        raise RuntimeError(
            "Video Redraw requires an image diffusion model (e.g. SD 1.5, SDXL, Cosmos Image, or PixArt), "
            "not a temporal video model. Select an image model and try again."
        )


def redraw_video_for_engine(
    engine: Any,
    req: VideoRedrawRequest,
    emit: Callable[[dict[str, Any]], None],
) -> dict[str, Any]:
    """Extract every N-th frame from an input video, redraw each via img2img, and optionally export with audio."""
    t_run_start = time.perf_counter()
    engine._cancel_event.clear()

    _validate_image_model_loaded(engine, req, emit)

    emit({"type": "status", "message": f"Reading video frames (every {max(1, int(req.frame_stride))} frames)…"})
    metadata, sampled_frames = extract_sampled_frames(
        req.input_video_path,
        frame_stride=req.frame_stride,
        max_frames=req.max_frames,
        cancel_check=engine._cancel_event.is_set,
    )

    if engine._cancel_event.is_set():
        emit({"type": "redraw_done", "run_id": req.run_id, "cancelled": True, "frame_count": 0, "output_path": None})
        return {"run_id": req.run_id, "cancelled": True, "frame_count": 0, "output_path": None}

    if not sampled_frames:
        raise RuntimeError(f"Could not extract any frames from '{req.input_video_path}'.")

    caps = getattr(engine, "capabilities", {}) or {}
    default_align = 64
    if caps.get("native_runtime"):
        default_align = 16

    target_w, target_h = compute_target_dimensions(
        metadata.width,
        metadata.height,
        requested_width=req.width,
        requested_height=req.height,
        max_side=768,
        align=default_align,
        min_dim=default_align,
    )

    base_seed = int(req.seed)
    if base_seed < 0:
        base_seed = random.SystemRandom().randint(0, 2**31 - 1)

    safe_stride = max(1, int(req.frame_stride))
    effective_fps = max(0.1, metadata.fps / float(safe_stride))
    total_sampled = len(sampled_frames)

    emit(
        {
            "type": "redraw_start",
            "run_id": req.run_id,
            "metadata": metadata,
            "total_frames": total_sampled,
            "frame_stride": safe_stride,
            "effective_fps": effective_fps,
            "output_fps": metadata.fps,
            "width": target_w,
            "height": target_h,
            "base_seed": base_seed,
            "has_audio": metadata.has_audio,
            "keep_audio": bool(req.keep_audio),
        }
    )

    redrawn_frames: list[Image.Image] = []
    source_indices: list[int] = []
    cancelled = False

    for idx, (source_frame_idx, source_pil) in enumerate(sampled_frames):
        if engine._cancel_event.is_set():
            cancelled = True
            break

        frame_seed = base_seed if req.lock_seed else (base_seed + idx)
        frame_run_id = f"{req.run_id}_f{idx:05d}"

        emit(
            {
                "type": "redraw_frame_start",
                "run_id": req.run_id,
                "frame_index": idx,
                "source_frame_index": source_frame_idx,
                "total_frames": total_sampled,
                "seed": frame_seed,
                "source_image": source_pil,
            }
        )

        final_pil: Image.Image | None = None
        frame_error: str | None = None
        frame_cancelled = False
        t_frame_start = time.perf_counter()

        def _on_frame_stream(
            ev: dict[str, Any],
            frame_idx: int = idx,
            src_idx: int = source_frame_idx,
        ) -> None:
            nonlocal final_pil, frame_error, frame_cancelled
            ev_type = ev.get("type")
            if ev_type == StreamEventType.STEP:
                images = ev.get("images") or []
                preview_img = images[0] if images else None
                if preview_img is not None:
                    emit(
                        {
                            "type": "redraw_step",
                            "run_id": req.run_id,
                            "frame_index": frame_idx,
                            "source_frame_index": src_idx,
                            "total_frames": total_sampled,
                            "step": ev.get("step", 0),
                            "total_steps": ev.get("total_steps", req.steps),
                            "image": preview_img,
                        }
                    )
            elif ev_type == StreamEventType.FINAL:
                images = ev.get("images") or []
                if images:
                    final_pil = images[0]
            elif ev_type == StreamEventType.CANCELLED:
                frame_cancelled = True
            elif ev_type == StreamEventType.ERROR:
                frame_error = str(ev.get("message") or "Frame generation failed.")

        frame_req = GenerateRequest(
            run_id=frame_run_id,
            prompt=req.prompt,
            negative_prompt=req.negative_prompt,
            input_image_pil=source_pil,
            strength=float(req.strength),
            grid=1,
            steps=int(req.steps),
            guidance_scale=float(req.guidance_scale),
            width=target_w,
            height=target_h,
            is_video=False,
            seed=frame_seed,
            preview_decoder=req.preview_decoder,
            preview_stage=req.preview_stage,
            scheduler=req.scheduler,
            model_id=None,
            offload_mode=req.offload_mode,
            half_step_cfg=bool(req.half_step_cfg),
            teacache=bool(req.teacache),
            liteca_mode=req.liteca_mode,
            allow_online=bool(req.allow_online),
        )

        engine.generate_stream(frame_req, emit=_on_frame_stream)

        if frame_cancelled or engine._cancel_event.is_set():
            cancelled = True
            break

        if frame_error is not None:
            raise RuntimeError(f"Frame {idx + 1}/{total_sampled} failed: {frame_error}")

        if final_pil is None:
            raise RuntimeError(f"Frame {idx + 1}/{total_sampled} produced no output image.")

        frame_elapsed_ms = int((time.perf_counter() - t_frame_start) * 1000)
        redrawn_frames.append(final_pil)
        source_indices.append(source_frame_idx)

        emit(
            {
                "type": "redraw_frame_done",
                "run_id": req.run_id,
                "frame_index": idx,
                "source_frame_index": source_frame_idx,
                "total_frames": total_sampled,
                "source_image": source_pil,
                "redrawn_image": final_pil,
                "elapsed_ms": frame_elapsed_ms,
            }
        )

    if redrawn_frames:
        engine._last_run_videos[req.run_id] = [redrawn_frames]
        while len(engine._last_run_videos) > engine._MAX_CACHED_RUN_VIDEOS:
            oldest_key = next(iter(engine._last_run_videos))
            engine._last_run_videos.pop(oldest_key, None)
            engine._last_run_redraw_meta.pop(oldest_key, None)

        engine._last_run_redraw_meta[req.run_id] = {
            "source_video_path": metadata.path,
            "source_fps": metadata.fps,
            "frame_stride": safe_stride,
            "effective_fps": effective_fps,
            "keep_audio": bool(req.keep_audio),
            "has_audio": metadata.has_audio,
            "source_indices": source_indices,
        }

    exported_path: str | None = None
    if req.output_video_path and redrawn_frames and not cancelled:
        emit({"type": "status", "message": "Assembling video and muxing original audio…"})
        exported_path = assemble_video_with_audio(
            redrawn_frames,
            req.output_video_path,
            source_video_path=metadata.path,
            source_fps=metadata.fps,
            frame_stride=safe_stride,
            keep_audio=bool(req.keep_audio),
        )
        emit({"type": "redraw_export_done", "run_id": req.run_id, "output_path": exported_path})

    total_elapsed_ms = int((time.perf_counter() - t_run_start) * 1000)
    summary = {
        "type": "redraw_done",
        "run_id": req.run_id,
        "cancelled": cancelled,
        "frame_count": len(redrawn_frames),
        "total_frames": total_sampled,
        "output_path": exported_path,
        "effective_fps": effective_fps,
        "output_fps": metadata.fps,
        "has_audio": metadata.has_audio,
        "keep_audio": bool(req.keep_audio),
        "elapsed_ms": total_elapsed_ms,
    }
    emit(summary)
    return summary
