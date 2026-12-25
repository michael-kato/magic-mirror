#!/usr/bin/env python3
"""
Repeatable before-and-after benchmark for local model discovery and startup.

Creates a synthetic fixture with 100 .safetensors checkpoints, 20 text encoders,
and 20 VAEs, then records:
  - Baseline (pre-fix O(M * (T + V)) scanning + uncached full JSON header parsing)
  - Post-fix cold run (single-pass directory scan + fast-path header inspection)
  - Post-fix warm run (single-pass directory scan + persistent JSON header cache)
  - Main-thread MagicMirrorWindow.__init__ wall-clock latency
"""
from __future__ import annotations

import builtins
import json
import os
import struct
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from native_runtime import backend
from native_runtime.t5_old import find_oldt5_path


def _write_synthetic_safetensors(path: Path, keys: list[str], num_dummy_keys: int = 250) -> None:
    header: dict[str, Any] = {}
    offset = 0
    for k in keys:
        header[k] = {"dtype": "BF16", "shape": [1024, 1024], "data_offsets": [offset, offset + 2]}
        offset += 2
    for j in range(num_dummy_keys):
        header[f"model.layers.{j}.self_attn.q_proj.weight"] = {
            "dtype": "BF16",
            "shape": [1024, 1024],
            "data_offsets": [offset, offset + 2],
        }
        offset += 2
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(hdr_bytes)))
        fh.write(hdr_bytes)
        fh.write(b"\x00" * 32)


def _build_fixture(root: Path, n_models: int = 100, n_te: int = 20, n_vae: int = 20) -> tuple[list[Path], list[Path], list[Path]]:
    diff_dir = root / "diffusion_models"
    te_dir1 = root / "text_encoders"
    te_dir2 = root / "clip"
    vae_dir = root / "vae"
    for d in (diff_dir, te_dir1, te_dir2, vae_dir):
        d.mkdir(parents=True, exist_ok=True)

    for i in range(n_models):
        mod = i % 5
        if mod == 0:
            _write_synthetic_safetensors(
                diff_dir / f"anima_img_{i:03d}.safetensors",
                ["net.x_embedder.proj.1.weight", "net.llm_adapter.blocks.0.cross_attn.q_proj.weight"],
            )
        elif mod == 1:
            _write_synthetic_safetensors(
                diff_dir / f"cosmos_vid_{i:03d}.safetensors",
                ["net.x_embedder.proj.1.weight", "net.blocks.0.mlp.layer1.weight"],
            )
        elif mod == 2:
            _write_synthetic_safetensors(diff_dir / f"krea2_{i:03d}.safetensors", ["krea.blocks.0.weight"])
        elif mod == 3:
            _write_synthetic_safetensors(diff_dir / f"wan_{i:03d}.safetensors", ["wan.blocks.0.weight"])
        else:
            _write_synthetic_safetensors(diff_dir / f"custom_dit_{i:03d}.safetensors", ["dit.blocks.0.weight"])

    for i in range(n_te):
        target_dir = te_dir1 if i < n_te // 2 else te_dir2
        name = "oldt5_xxl_fp8.safetensors" if i == 0 else ("qwen_3_06b.safetensors" if i == 1 else f"te_{i:02d}.safetensors")
        (target_dir / name).write_bytes(b"te")

    for i in range(n_vae):
        name = "wan_2.1_vae.safetensors" if i == 0 else ("qwen_image_vae.safetensors" if i == 1 else f"vae_{i:02d}.safetensors")
        (vae_dir / name).write_bytes(b"vae")

    return [diff_dir], [te_dir1, te_dir2], [vae_dir]


def _baseline_discover(model_dirs: list[Path], te_dirs: list[Path], vae_dirs: list[Path]) -> dict[str, Any]:
    """Reproduces pre-fix O(M*(T+V)) directory scans and uncached json.loads per checkpoint."""
    def _orig_find(dirs: list[Path], subs: list[str]) -> str | None:
        files: list[Path] = []
        for d in dirs:
            if d.is_dir():
                for f in sorted(d.iterdir()):
                    if f.is_file() and f.suffix.lower() in (".safetensors", ".pt", ".ckpt", ".bin", ".gguf"):
                        files.append(f)
        for sub in subs:
            sl = sub.lower()
            for f in files:
                if sl in f.name.lower():
                    return str(f)
        return str(files[0]) if files else None

    def _orig_read_safetensors_keys(path: Path) -> set[str]:
        if path.suffix.lower() != ".safetensors" or not path.is_file():
            return set()
        try:
            with open(path, "rb") as f:
                hdr_len = struct.unpack("<Q", f.read(8))[0]
                if hdr_len > 64 * 1024 * 1024:
                    return set()
                hdr = json.loads(f.read(hdr_len))
            if not isinstance(hdr, dict):
                return set()
            hdr.pop("__metadata__", None)
            return set(hdr.keys())
        except Exception:
            return set()

    def _orig_detect(p: Path) -> str | None:
        keys = _orig_read_safetensors_keys(p)
        if not keys:
            return None
        if not any(k.endswith("x_embedder.proj.1.weight") for k in keys):
            return None
        if any(k.endswith("llm_adapter.blocks.0.cross_attn.q_proj.weight") for k in keys):
            return "cosmos_image"
        if any(k.endswith("blocks.0.mlp.layer1.weight") for k in keys):
            return "cosmos_video"
        return None

    seen: set[str] = set()
    models: list[dict[str, Any]] = []
    for d in model_dirs:
        if not d.is_dir():
            continue
        for f in sorted(d.iterdir()):
            if not f.is_file() or f.suffix.lower() not in (".safetensors", ".ckpt", ".pt", ".gguf"):
                continue
            if f.name in seen:
                continue
            seen.add(f.name)
            nl = f.name.lower()
            arch = _orig_detect(f)
            if arch == "cosmos_video" or "cosmos" in nl:
                find_oldt5_path(te_dirs)
                _orig_find(vae_dirs, ["wan_2.1_vae", "wan2.1_vae", "wan", "qwen_image_vae", "qwen_image_hdr_vae"])
            elif arch == "cosmos_image":
                _orig_find(te_dirs, ["qwen_3_06b", "qwen3_06b", "qwen3.5_0.8b", "qwen"])
                _orig_find(vae_dirs, ["qwen_image_vae", "qwen_image_hdr_vae", "wan"])
            elif "krea" in nl:
                _orig_find(te_dirs, ["qwen3vl_4b", "qwen3.5-4b", "qwen3_4b", "qwen"])
                _orig_find(vae_dirs, ["qwen_image_vae", "qwen_image_hdr_vae", "flux2-vae"])
            elif "wan" in nl:
                _orig_find(te_dirs, ["umt5", "t5", "qwen"])
                _orig_find(vae_dirs, ["wan", "qwen_image_vae"])
            else:
                _orig_find(te_dirs, ["qwen", "t5", "clip"])
                _orig_find(vae_dirs, ["qwen_image_vae", "flux2-vae"])
            models.append({"id": str(f), "name": f.stem, "native_supported": arch is not None})

    # Pre-fix also called list_local_text_encoders() and list_local_vaes() at the end
    backend.list_local_text_encoders()
    backend.list_local_vaes()
    return {"models": models}


def _measure(fn: Any) -> dict[str, Any]:
    iterdir_calls = 0
    safetensors_opens = 0
    orig_iterdir = Path.iterdir
    orig_open = builtins.open

    def counted_iterdir(self: Path):
        nonlocal iterdir_calls
        iterdir_calls += 1
        return orig_iterdir(self)

    def counted_open(file: Any, *args: Any, **kwargs: Any):
        nonlocal safetensors_opens
        if str(file).endswith(".safetensors"):
            safetensors_opens += 1
        return orig_open(file, *args, **kwargs)

    Path.iterdir = counted_iterdir  # type: ignore[method-assign]
    builtins.open = counted_open  # type: ignore[assignment]
    try:
        t0 = time.perf_counter()
        fn()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
    finally:
        Path.iterdir = orig_iterdir  # type: ignore[method-assign]
        builtins.open = orig_open  # type: ignore[assignment]

    return {
        "wall_ms": round(elapsed_ms, 2),
        "iterdir_calls": iterdir_calls,
        "safetensors_opens": safetensors_opens,
    }


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="mm_bench_") as tmp:
        root = Path(tmp)
        model_dirs, te_dirs, vae_dirs = _build_fixture(root, n_models=100, n_te=20, n_vae=20)

        backend.LOCAL_MODEL_DIRS = model_dirs
        backend.LOCAL_TEXT_ENCODER_DIRS = te_dirs
        backend.LOCAL_VAE_DIRS = vae_dirs
        backend._ARCH_CACHE_PATH = root / "cache" / "native_arch_cache.json"

        # 1) Baseline (pre-fix)
        baseline = _measure(lambda: _baseline_discover(model_dirs, te_dirs, vae_dirs))

        # 2) Post-fix cold run
        backend._reset_arch_cache_memory()
        if backend._ARCH_CACHE_PATH.exists():
            backend._ARCH_CACHE_PATH.unlink()
        cold = _measure(backend.discover_local_models)

        # 3) Post-fix warm run (fresh memory, persistent disk cache)
        backend._reset_arch_cache_memory()
        warm = _measure(backend.discover_local_models)

        results: dict[str, Any] = {
            "fixture": {"models": 100, "text_encoders": 20, "vaes": 20, "configured_dirs": 4},
            "baseline": baseline,
            "post_fix_cold": cold,
            "post_fix_warm": warm,
        }

        # 4) Optional main-thread MagicMirrorWindow.__init__ timing if DISPLAY or QT_QPA_PLATFORM is set
        if os.environ.get("DISPLAY") or os.environ.get("QT_QPA_PLATFORM"):
            from PySide6.QtWidgets import QApplication
            import magic_mirror

            app = QApplication.instance() or QApplication([])
            # Prime Qt widget subsystem once, then measure __init__
            prime = magic_mirror.MagicMirrorWindow()
            while not prime._assets_ready:
                app.processEvents()
                time.sleep(0.005)
            prime.close()
            app.processEvents()

            t0 = time.perf_counter()
            win = magic_mirror.MagicMirrorWindow()
            init_ms = (time.perf_counter() - t0) * 1000.0
            while not win._assets_ready:
                app.processEvents()
                time.sleep(0.005)
            win.close()
            app.processEvents()
            results["window_init_ms"] = round(init_ms, 2)

        print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
