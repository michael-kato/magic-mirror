"""Standalone latent file I/O, GIF export, and CLI entry point for tiny_cpu_decode."""
from __future__ import annotations

import argparse
import array
import ast
import struct
import time
from pathlib import Path
from typing import Any

try:
    import numpy as np
except ImportError:  # pragma: no cover - numpy-free sandbox fallback
    np = None  # type: ignore[assignment]

from PIL import Image

from domain_types import ModelFamily, PreviewDecoder

from .buffers import _PureLatentBuffer, _make_seeded_pure_latent, _to_numpy_f32
from .tiered_decoder import TieredTinyCPUDecoder


def _load_npy_pure(path: Path) -> _PureLatentBuffer:
    """Load a standard float32 C-order .npy file using only Python stdlib."""
    with open(path, "rb") as fh:
        magic = fh.read(6)
        if magic != b"\x93NUMPY":
            raise ValueError(f"Invalid .npy header in {path}")
        major, _minor = struct.unpack("BB", fh.read(2))
        header_len = struct.unpack("<H", fh.read(2))[0] if major == 1 else struct.unpack("<I", fh.read(4))[0]
        header_dict = ast.literal_eval(fh.read(header_len).decode("latin1"))
        descr = str(header_dict.get("descr", ""))
        shape = tuple(int(d) for d in header_dict.get("shape", ()))
        raw = fh.read()
    if descr in ("<f4", "=f4", "f4"):
        data = array.array("f")
        data.frombytes(raw)
        return _PureLatentBuffer(shape, data)
    raise ValueError(f"Pure-Python .npy loader only supports float32 ('<f4'), got {descr!r}")


def _load_latent_file(path: Path, key: str | None = None) -> Any:
    """Load a latent array from .npy, .npz, .safetensors, or .pt/.pth."""
    suf = path.suffix.lower()
    if suf == ".npy":
        if np is None:
            return _load_npy_pure(path)
        return np.ascontiguousarray(np.load(str(path)), dtype=np.float32)
    if suf == ".npz":
        if np is None:
            raise ImportError("Loading .npz files requires numpy.")
        data = np.load(str(path))
        chosen = key if key else data.files[0]
        return np.ascontiguousarray(data[chosen], dtype=np.float32)
    if suf == ".safetensors":
        from safetensors.numpy import load_file as st_load_np

        tensors = st_load_np(str(path))
        if not tensors:
            raise ValueError(f"No tensors found in {path}")
        chosen = key if key else next(iter(tensors.keys()))
        return np.ascontiguousarray(tensors[chosen], dtype=np.float32)
    if suf in (".pt", ".pth", ".bin"):
        import torch

        obj = torch.load(str(path), map_location="cpu", weights_only=True)
        if isinstance(obj, dict):
            chosen = key if key else next(iter(obj.keys()))
            obj = obj[chosen]
        return _to_numpy_f32(obj)
    raise ValueError(f"Unsupported latent file format: {path.suffix!r} (expected .npy, .npz, .safetensors, or .pt)")


def _save_video_gif(frames: list[Image.Image], out_path: Path, fps: int = 16) -> None:
    if not frames:
        return
    dur_ms = max(20, int(round(1000.0 / max(1, fps))))
    frames[0].save(
        str(out_path),
        save_all=True,
        append_images=frames[1:],
        duration=dur_ms,
        loop=0,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="tiny_cpu_decode",
        description="Ultra-small tiered CPU latent decoder for Cosmos (16-ch) and Wan 2.2 (48-ch).",
    )
    parser.add_argument("input", nargs="?", help="Path to latent file (.npy, .npz, .safetensors, .pt)")
    parser.add_argument("-o", "--output", help="Output path (.png for image, .gif or dir for video)")
    parser.add_argument("--key", default=None, help="Tensor key inside .npz / .safetensors / .pt dict")
    parser.add_argument("--family", default="auto", choices=("auto", ModelFamily.WAN21, "cosmos", ModelFamily.WAN22))
    parser.add_argument("--tier", default="auto", choices=("auto", "micro", PreviewDecoder.TAE))
    parser.add_argument("--tae-path", default=None, help="Path to local taew2_1.safetensors for Tier 2 neural decode")
    parser.add_argument("--width", type=int, default=None, help="Override output width in pixels")
    parser.add_argument("--height", type=int, default=None, help="Override output height in pixels")
    parser.add_argument("--frames", type=int, default=None, help="Override output frame count for video latents")
    parser.add_argument("--fps", type=int, default=16, help="Output FPS when saving animated GIF")
    parser.add_argument("--unnormalized", action="store_true", help="Input latent is in process_out (raw VAE) space")
    parser.add_argument("--no-enhance", action="store_true", help="Disable Tier 1 soft-knee & sharpen enhancement")
    parser.add_argument("--tile-latent", type=int, default=32, help="Latent tile size for Tier 2 bounded-RAM decode")
    parser.add_argument("--info", action="store_true", help="Print decoder tier and memory footprint info")
    parser.add_argument("--benchmark", action="store_true", help="Run a built-in CPU decode latency benchmark")
    args = parser.parse_args(argv)

    decoder = TieredTinyCPUDecoder(
        family=args.family,
        tae_path=args.tae_path,
        tier=args.tier,
        tile_latent=args.tile_latent,
        enhance=not args.no_enhance,
    )

    if args.info:
        print(f"Active tier: {decoder.active_tier_name}")
        print(f"Summary:     {decoder.summary}")
        print(f"Resident:    {decoder.resident_bytes:,} bytes ({decoder.resident_bytes / 1024:.2f} KB)")
        if not args.input and not args.benchmark:
            return 0

    if args.benchmark:
        if np is not None:
            rng = np.random.default_rng(0)
            z16: Any = rng.standard_normal((1, 16, 64, 64), dtype=np.float32)
            z48: Any = rng.standard_normal((1, 48, 7, 30, 52), dtype=np.float32)
        else:
            z16 = _make_seeded_pure_latent((1, 16, 64, 64), seed=0)
            z48 = _make_seeded_pure_latent((1, 48, 7, 30, 52), seed=1)
        t0 = time.perf_counter()
        _, tag16 = decoder.decode_final(z16, width=512, height=512)
        dt16 = (time.perf_counter() - t0) * 1000.0
        backend_label = "numpy" if np is not None else "pure-python"
        print(f"Cosmos 16-ch 512x512  [{tag16}/{backend_label}]: {dt16:.2f} ms (resident {decoder.resident_bytes / 1024:.1f} KB)")

        t0 = time.perf_counter()
        vids, tag48 = decoder.decode_video_final(z48, width=832, height=480, target_frames=25)
        dt48 = (time.perf_counter() - t0) * 1000.0
        print(f"Wan 2.2 48-ch 25f 832x480 [{tag48}/{backend_label}]: {dt48:.2f} ms ({len(vids[0])} frames)")
        if not args.input:
            return 0

    if not args.input:
        parser.error("Provide an input latent file, or pass --info / --benchmark.")

    in_path = Path(args.input)
    arr = _load_latent_file(in_path, key=args.key)
    is_video = arr.ndim == 5 and arr.shape[2] > 1
    t0 = time.perf_counter()
    if is_video:
        vids, tag = decoder.decode_video_final(
            arr,
            width=args.width,
            height=args.height,
            target_frames=args.frames,
            normalized=not args.unnormalized,
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        out_path = Path(args.output) if args.output else in_path.with_suffix(".gif")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if out_path.suffix.lower() == ".gif":
            _save_video_gif(vids[0], out_path, fps=args.fps)
        else:
            out_path.mkdir(parents=True, exist_ok=True)
            for fi, im in enumerate(vids[0]):
                im.save(str(out_path / f"frame_{fi:04d}.png"))
        print(f"Decoded {len(vids[0])} video frames via {tag} in {dt_ms:.1f} ms -> {out_path}")
    else:
        pils, tag = decoder.decode_final(
            arr,
            width=args.width,
            height=args.height,
            normalized=not args.unnormalized,
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        out_path = Path(args.output) if args.output else in_path.with_suffix(".png")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if len(pils) == 1:
            pils[0].save(str(out_path))
        else:
            for bi, im in enumerate(pils):
                im.save(str(out_path.with_stem(f"{out_path.stem}_{bi}")))
        print(f"Decoded {len(pils)} image(s) ({pils[0].width}x{pils[0].height}) via {tag} in {dt_ms:.1f} ms -> {out_path}")
    return 0
