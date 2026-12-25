"""Unit, cache, regression, and headless Qt tests for local model discovery."""
from __future__ import annotations

import builtins
import json
import os
import struct
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine import DiffusionEngine
from native_runtime import backend
from native_runtime.umt5 import find_umt5_path
from native_runtime.wan22_vae import find_wan22_vae_path


def _write_safetensors(
    path: Path,
    keys: list[str],
    *,
    metadata: dict[str, str] | None = None,
    payload_bytes: int = 16,
    shapes: dict[str, list[int]] | None = None,
) -> None:
    header: dict[str, Any] = {}
    if metadata is not None:
        header["__metadata__"] = metadata
    offset = 0
    for k in keys:
        shp = (shapes or {}).get(k, [1])
        header[k] = {"dtype": "F16", "shape": shp, "data_offsets": [offset, offset + 2]}
        offset += 2
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(hdr_bytes)))
        fh.write(hdr_bytes)
        fh.write(b"\x00" * max(payload_bytes, offset))


def _orig_detect_native_arch(model_path: str) -> str | None:
    """Reference implementation matching the pre-optimization _detect_native_arch."""
    p = Path(model_path)
    if p.suffix.lower() != ".safetensors" or not p.is_file():
        return None
    with open(p, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len))
    hdr.pop("__metadata__", None)
    for k in ("patch_embedding.weight", "model.diffusion_model.patch_embedding.weight"):
        entry = hdr.get(k)
        if isinstance(entry, dict) and isinstance(entry.get("shape"), list) and len(entry["shape"]) == 5 and entry["shape"][1] == 48:
            return "wan22_video"
    keys = set(hdr.keys())
    if not any(k.endswith("x_embedder.proj.1.weight") for k in keys):
        return None
    if any(k.endswith("llm_adapter.blocks.0.cross_attn.q_proj.weight") for k in keys):
        return "cosmos_image"
    return None


def _orig_find_matching_file(dirs: list[Path], preferred_substrings: list[str]) -> str | None:
    files: list[Path] = []
    for d in dirs:
        if d.is_dir():
            for f in sorted(d.iterdir()):
                if f.is_file() and f.suffix.lower() in (".safetensors", ".pt", ".ckpt", ".bin", ".gguf"):
                    files.append(f)
    for sub in preferred_substrings:
        sub_l = sub.lower()
        for f in files:
            if sub_l in f.name.lower():
                return str(f)
    return str(files[0]) if files else None


def _orig_discover_local_models(
    model_dirs: list[Path], te_dirs: list[Path], vae_dirs: list[Path]
) -> dict[str, Any]:
    """Reference implementation matching pre-optimization discover_local_models."""
    seen_names: set[str] = set()
    models: list[dict[str, Any]] = []
    for d in model_dirs:
        if not d.is_dir():
            continue
        for f in sorted(d.iterdir()):
            if not f.is_file() or f.suffix.lower() not in (".safetensors", ".ckpt", ".pt", ".gguf"):
                continue
            if f.name in seen_names:
                continue
            seen_names.add(f.name)
            name_l = f.name.lower()
            stem = f.stem.strip()
            size_gb = round(f.stat().st_size / (1024**3), 2) if f.is_file() else 0.0
            native_arch = _orig_detect_native_arch(str(f))
            native_ok = native_arch is not None
            if native_arch == "wan22_video":
                models.append({
                    "id": str(f),
                    "name": f"[Native Video] {stem}",
                    "family": "wan22_video",
                    "native_supported": True,
                    "default_text_encoder": find_umt5_path(te_dirs),
                    "default_vae": find_wan22_vae_path(vae_dirs),
                    "size_gb": size_gb,
                })
            elif native_arch == "cosmos_image":
                models.append({
                    "id": str(f),
                    "name": f"[Native Cosmos] {stem}",
                    "family": "cosmos_image",
                    "native_supported": native_ok,
                    "default_text_encoder": _orig_find_matching_file(te_dirs, ["qwen_3_06b", "qwen3_06b", "qwen3.5_0.8b", "qwen"]),
                    "default_vae": _orig_find_matching_file(vae_dirs, ["qwen_image_vae", "qwen_image_hdr_vae", "wan"]),
                    "size_gb": size_gb,
                })
            elif "krea" in name_l:
                models.append({
                    "id": str(f),
                    "name": f"[Local Krea2] {stem}",
                    "family": "krea2",
                    "native_supported": False,
                    "default_text_encoder": _orig_find_matching_file(te_dirs, ["qwen3vl_4b", "qwen3.5-4b", "qwen3_4b", "qwen"]),
                    "default_vae": _orig_find_matching_file(vae_dirs, ["qwen_image_vae", "qwen_image_hdr_vae", "flux2-vae"]),
                    "size_gb": size_gb,
                })
            elif "wan" in name_l:
                models.append({
                    "id": str(f),
                    "name": f"[Local Wan] {stem}",
                    "family": "wan",
                    "native_supported": False,
                    "default_text_encoder": _orig_find_matching_file(te_dirs, ["umt5", "t5", "qwen"]),
                    "default_vae": _orig_find_matching_file(vae_dirs, ["wan", "qwen_image_vae"]),
                    "size_gb": size_gb,
                })
            elif f.parent.name == "checkpoints" or any(tok in name_l for tok in ("pony", "illustrious", "nova", "sdxl", "catalyst")):
                models.append({
                    "id": str(f),
                    "name": f"[Local SDXL] {stem}",
                    "family": "sdxl",
                    "native_supported": False,
                    "default_text_encoder": None,
                    "default_vae": None,
                    "size_gb": size_gb,
                })
            else:
                models.append({
                    "id": str(f),
                    "name": f"[Local] {stem}",
                    "family": "custom",
                    "native_supported": native_ok,
                    "default_text_encoder": _orig_find_matching_file(te_dirs, ["qwen", "t5", "clip"]),
                    "default_vae": _orig_find_matching_file(vae_dirs, ["qwen_image_vae", "flux2-vae"]),
                    "size_gb": size_gb,
                })
    models.sort(key=lambda m: (0 if m.get("native_supported") else 1, m["name"].lower()))
    return models


@pytest.fixture
def isolated_model_tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    diff_dir = tmp_path / "diffusion_models"
    ckpt_dir = tmp_path / "checkpoints"
    te_dir1 = tmp_path / "text_encoders"
    te_dir2 = tmp_path / "clip"
    vae_dir = tmp_path / "vae"
    for d in (diff_dir, ckpt_dir, te_dir1, te_dir2, vae_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Create representative checkpoints across all families
    _write_safetensors(
        diff_dir / "wan22_ti2v_5b.safetensors",
        ["model.diffusion_model.patch_embedding.weight"],
        shapes={"model.diffusion_model.patch_embedding.weight": [3072, 48, 1, 2, 2]},
    )
    _write_safetensors(
        diff_dir / "z_img_dit.safetensors",
        [
            "model.x_embedder.proj.1.weight",
            "model.llm_adapter.blocks.0.cross_attn.q_proj.weight",
            "model.blocks.0.mlp.layer1.weight",
        ],
    )
    _write_safetensors(
        diff_dir / "krea2_int4.safetensors",
        ["transformer.blocks.0.attn.weight"],
    )
    _write_safetensors(
        diff_dir / "wan2.1_t2v.safetensors",
        ["model.diffusion_model.blocks.0.weight"],
    )
    _write_safetensors(
        ckpt_dir / "my_sdxl_model.safetensors",
        ["model.diffusion_model.input_blocks.0.weight"],
    )
    _write_safetensors(
        diff_dir / "pony_v6.safetensors",
        ["conditioner.embedders.0.weight"],
    )
    _write_safetensors(
        diff_dir / "alpha_custom_dit.safetensors",
        ["dit.patch_embed.weight"],
        metadata={"note": "x_embedder.proj.1.weight"},  # decoy in __metadata__ only!
    )

    # Create text encoders & VAEs (including preview TAE that should be excluded from list_local_vaes)
    (te_dir1 / "qwen_3_06b_base.safetensors").write_bytes(b"te")
    (te_dir1 / "umt5_xxl.safetensors").write_bytes(b"te")
    (te_dir2 / "qwen3vl_4b.safetensors").write_bytes(b"te")
    (te_dir2 / "clip_l.safetensors").write_bytes(b"te")

    (vae_dir / "wan_2.1_vae.safetensors").write_bytes(b"vae")
    (vae_dir / "wan2.2_vae.safetensors").write_bytes(b"vae")
    (vae_dir / "qwen_image_vae.safetensors").write_bytes(b"vae")
    (vae_dir / "taew2_1.safetensors").write_bytes(b"tae")
    (vae_dir / "lighttae_preview.safetensors").write_bytes(b"tae")

    cache_file = tmp_path / "cache" / "native_arch_cache.json"
    monkeypatch.setattr(backend, "LOCAL_MODEL_DIRS", [diff_dir, ckpt_dir])
    monkeypatch.setattr(backend, "LOCAL_TEXT_ENCODER_DIRS", [te_dir1, te_dir2])
    monkeypatch.setattr(backend, "LOCAL_VAE_DIRS", [vae_dir])
    monkeypatch.setattr(backend, "_ARCH_CACHE_PATH", cache_file)
    backend._reset_arch_cache_memory()

    return {
        "root": tmp_path,
        "model_dirs": [diff_dir, ckpt_dir],
        "te_dirs": [te_dir1, te_dir2],
        "vae_dirs": [vae_dir],
        "cache_file": cache_file,
    }


def test_classification_equivalence_and_sorting(isolated_model_tree: dict[str, Any]) -> None:
    expected = _orig_discover_local_models(
        isolated_model_tree["model_dirs"],
        isolated_model_tree["te_dirs"],
        isolated_model_tree["vae_dirs"],
    )
    actual = backend.discover_local_models()

    assert set(actual.keys()) == {"models", "text_encoders", "vaes"}
    assert len(actual["models"]) == len(expected)

    for act, exp in zip(actual["models"], expected):
        for key in ("id", "name", "family", "native_supported", "default_text_encoder", "default_vae", "size_gb"):
            assert act[key] == exp[key], f"Mismatch on {act['id']} field {key}: {act[key]!r} != {exp[key]!r}"

    # Decoy key inside __metadata__ must NOT classify custom checkpoint as Cosmos
    custom = [m for m in actual["models"] if m["family"] == "custom"]
    assert len(custom) == 1
    assert custom[0]["native_supported"] is False

    # Native supported models sorted first, then case-insensitive name
    native_flags = [m["native_supported"] for m in actual["models"]]
    assert native_flags[:2] == [True, True]
    assert not any(native_flags[2:])

    # TAE preview decoders excluded from list_local_vaes
    vae_names = [v["name"] for v in actual["vaes"]]
    assert "wan_2.1_vae.safetensors" in vae_names
    assert "qwen_image_vae.safetensors" in vae_names
    assert all("taew2" not in n and "lighttae" not in n for n in vae_names)

    # DiffusionEngine.list_local_assets preserves exact schema & ordering
    eng = DiffusionEngine()
    eng_assets = eng.list_local_assets()
    assert set(eng_assets.keys()) == {"models", "text_encoders", "vaes", "native_runtime"}
    assert eng_assets["native_runtime"] is True
    assert eng_assets["models"] == actual["models"]
    assert eng_assets["text_encoders"] == actual["text_encoders"]
    assert eng_assets["vaes"] == actual["vaes"]


def test_single_pass_iterdir_regression(isolated_model_tree: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail if classify_local_model re-walks LOCAL_TEXT_ENCODER_DIRS or LOCAL_VAE_DIRS during discover_local_models."""
    counts: dict[Path, int] = {}
    orig_iterdir = Path.iterdir

    def tracked_iterdir(self: Path):
        counts[self] = counts.get(self, 0) + 1
        return orig_iterdir(self)

    monkeypatch.setattr(Path, "iterdir", tracked_iterdir)
    backend.discover_local_models()

    configured = (
        isolated_model_tree["model_dirs"]
        + isolated_model_tree["te_dirs"]
        + isolated_model_tree["vae_dirs"]
    )
    for d in configured:
        assert counts.get(d, 0) == 1, f"Expected exactly 1 iterdir on {d}, got {counts.get(d, 0)}"


def test_warm_cache_skips_safetensors_opens(isolated_model_tree: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    # Cold discovery populates persistent JSON cache
    cold = backend.discover_local_models()
    assert isolated_model_tree["cache_file"].is_file()

    # Simulate process restart: clear in-memory cache only, keep disk JSON cache
    backend._reset_arch_cache_memory()

    opened_safetensors: list[str] = []
    real_open = builtins.open

    def spy_open(file: Any, *args: Any, **kwargs: Any):
        if str(file).endswith(".safetensors"):
            opened_safetensors.append(str(file))
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", spy_open)
    warm = backend.discover_local_models()

    assert opened_safetensors == [], f"Expected zero safetensors opens on warm run, got {opened_safetensors}"
    assert warm == cold


def test_cache_invalidation_on_mtime_and_size(isolated_model_tree: dict[str, Any]) -> None:
    target = isolated_model_tree["model_dirs"][0] / "mutable_model.safetensors"
    _write_safetensors(target, ["net.patch_embed.weight"], payload_bytes=16)

    assert backend._detect_native_arch(str(target)) is None

    # 1) Change content + size -> must invalidate cache and detect cosmos_image
    _write_safetensors(
        target,
        ["net.x_embedder.proj.1.weight", "net.llm_adapter.blocks.0.cross_attn.q_proj.weight"],
        payload_bytes=128,
    )
    assert backend._detect_native_arch(str(target)) == "cosmos_image"

    # 2) Keep exact same size, change content to wan22_video and bump st_mtime_ns -> must invalidate
    orig_size = target.stat().st_size
    _write_safetensors(
        target,
        ["patch_embedding.weight"],
        shapes={"patch_embedding.weight": [3072, 48, 1, 2, 2]},
        payload_bytes=16,
    )
    cur_size = target.stat().st_size
    if cur_size < orig_size:
        with open(target, "ab") as fh:
            fh.write(b"\x00" * (orig_size - cur_size))
    st = target.stat()
    os.utime(target, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
    assert target.stat().st_size == orig_size
    assert backend._detect_native_arch(str(target)) == "wan22_video"


def test_corrupt_cache_recovery(isolated_model_tree: dict[str, Any]) -> None:
    cache_file: Path = isolated_model_tree["cache_file"]
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text("{not valid json!!!", encoding="utf-8")
    backend._reset_arch_cache_memory()

    # Should cleanly ignore corrupt JSON and fall back to live header inspection
    res = backend.discover_local_models()
    families = {m["family"] for m in res["models"]}
    assert "wan22_video" in families
    assert "cosmos_image" in families

    # Cache file should now be overwritten with valid JSON
    reloaded = json.loads(cache_file.read_text(encoding="utf-8"))
    assert reloaded["version"] == backend._ARCH_CACHE_VERSION
    assert isinstance(reloaded["entries"], dict)


def _create_100_model_fixture(base: Path) -> tuple[list[Path], list[Path], list[Path]]:
    diff_dir = base / "diffusion_models"
    te_dir = base / "text_encoders"
    vae_dir = base / "vae"
    for d in (diff_dir, te_dir, vae_dir):
        d.mkdir(parents=True, exist_ok=True)

    for i in range(100):
        if i % 5 == 0:
            _write_safetensors(
                diff_dir / f"anima_img_{i:03d}.safetensors",
                ["net.x_embedder.proj.1.weight", "net.llm_adapter.blocks.0.cross_attn.q_proj.weight"],
            )
        elif i % 5 == 1:
            _write_safetensors(
                diff_dir / f"wan22_vid_{i:03d}.safetensors",
                ["model.diffusion_model.patch_embedding.weight"],
                shapes={"model.diffusion_model.patch_embedding.weight": [3072, 48, 1, 2, 2]},
            )
        elif i % 5 == 2:
            _write_safetensors(diff_dir / f"krea2_{i:03d}.safetensors", ["blocks.0.weight"])
        elif i % 5 == 3:
            _write_safetensors(diff_dir / f"wan_{i:03d}.safetensors", ["blocks.0.weight"])
        else:
            _write_safetensors(diff_dir / f"sdxl_{i:03d}.safetensors", ["unet.weight"])

    for i in range(20):
        prefix = "umt5_xxl" if i == 0 else ("qwen_3_06b" if i == 1 else f"encoder_{i:02d}")
        (te_dir / f"{prefix}.safetensors").write_bytes(b"te")
    for i in range(20):
        prefix = "wan_2.1_vae" if i == 0 else ("qwen_image_vae" if i == 1 else f"vae_{i:02d}")
        (vae_dir / f"{prefix}.safetensors").write_bytes(b"vae")

    return [diff_dir], [te_dir], [vae_dir]


def test_magic_mirror_window_async_startup_and_manual_browse_preservation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PySide6.QtWidgets import QApplication, QFileDialog
    import magic_mirror

    app = QApplication.instance() or QApplication([])

    model_dirs, te_dirs, vae_dirs = _create_100_model_fixture(tmp_path / "lib")
    manual_ckpt = tmp_path / "manual_pick_model.safetensors"
    _write_safetensors(
        manual_ckpt,
        ["net.x_embedder.proj.1.weight", "net.llm_adapter.blocks.0.cross_attn.q_proj.weight"],
    )

    monkeypatch.setattr(backend, "LOCAL_MODEL_DIRS", model_dirs)
    monkeypatch.setattr(backend, "LOCAL_TEXT_ENCODER_DIRS", te_dirs)
    monkeypatch.setattr(backend, "LOCAL_VAE_DIRS", vae_dirs)
    monkeypatch.setattr(backend, "_ARCH_CACHE_PATH", tmp_path / "arch_cache.json")
    backend._reset_arch_cache_memory()

    # Gate background discovery so we can test manual browse BEFORE discovery finishes
    gate = threading.Event()
    orig_discover = backend.discover_local_models

    def gated_discover() -> dict[str, Any]:
        gate.wait(timeout=5.0)
        return orig_discover()

    monkeypatch.setattr("engine.discover_local_models", gated_discover)

    t0 = time.perf_counter()
    win = magic_mirror.MagicMirrorWindow()
    init_ms = (time.perf_counter() - t0) * 1000.0
    try:
        # Must stay non-blocking during __init__ even while discovery is gated
        assert win._assets_ready is False
        assert win.image_tab.combo_model.count() == 0
        assert win.video_tab.combo_model.count() == 0
        assert win.comic_tab.combo_model.count() == 0

        # Simulate user manually browsing a custom checkpoint BEFORE discovery completes
        monkeypatch.setattr(
            QFileDialog,
            "getOpenFileName",
            staticmethod(lambda *a, **kw: (str(manual_ckpt), "Models (*.safetensors *.ckpt)")),
        )
        win.image_tab._on_browse_model()
        assert win.image_tab.selected_model_id() == str(manual_ckpt)

        # Release background discovery and pump Qt events until assets_ready fires
        gate.set()
        deadline = time.perf_counter() + 10.0
        while not win._assets_ready and time.perf_counter() < deadline:
            app.processEvents()
            time.sleep(0.01)

        assert win._assets_ready is True
        # All three tabs populated
        assert win.image_tab.combo_model.count() >= 100
        assert win.image_tab.combo_te.count() == 21  # Auto + 20 encoders
        assert win.image_tab.combo_vae.count() == 21  # Auto + 20 VAEs
        assert win.video_tab.combo_model.count() == 100
        assert win.video_tab.combo_te.count() == 21
        assert win.video_tab.combo_vae.count() == 21
        assert win.comic_tab.combo_model.count() > 0

        # Manual browse selection made during startup MUST be preserved!
        assert win.image_tab.selected_model_id() == str(manual_ckpt)
    finally:
        gate.set()
        win.close()
        app.processEvents()

    # Verify __init__ does not block even when discovery is delayed by 500 ms
    slow_gate = threading.Event()

    def slow_discover() -> dict[str, Any]:
        slow_gate.wait(timeout=0.5)
        return orig_discover()

    monkeypatch.setattr("engine.discover_local_models", slow_discover)
    t1 = time.perf_counter()
    win2 = magic_mirror.MagicMirrorWindow()
    init2_ms = (time.perf_counter() - t1) * 1000.0
    try:
        # __init__ must return far faster than the 500 ms simulated discovery delay
        assert init2_ms < 250.0, f"MagicMirrorWindow.__init__ blocked on discovery ({init2_ms:.1f} ms)"
        assert win2._assets_ready is False
        slow_gate.set()
        deadline = time.perf_counter() + 10.0
        while not win2._assets_ready and time.perf_counter() < deadline:
            app.processEvents()
            time.sleep(0.01)
        assert win2._assets_ready is True
    finally:
        slow_gate.set()
        win2.close()
        app.processEvents()


def test_viewer_main_window_async_startup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from PySide6.QtWidgets import QApplication
    import viewer

    app = QApplication.instance() or QApplication([])
    model_dirs, te_dirs, vae_dirs = _create_100_model_fixture(tmp_path / "viewer_lib")

    monkeypatch.setattr(backend, "LOCAL_MODEL_DIRS", model_dirs)
    monkeypatch.setattr(backend, "LOCAL_TEXT_ENCODER_DIRS", te_dirs)
    monkeypatch.setattr(backend, "LOCAL_VAE_DIRS", vae_dirs)
    monkeypatch.setattr(backend, "_ARCH_CACHE_PATH", tmp_path / "viewer_arch_cache.json")
    backend._reset_arch_cache_memory()

    gate = threading.Event()
    orig_discover = backend.discover_local_models

    def gated_discover() -> dict[str, Any]:
        gate.wait(timeout=5.0)
        return orig_discover()

    monkeypatch.setattr("engine.discover_local_models", gated_discover)

    win = viewer.MainWindow()
    try:
        assert win._assets_loaded is False
        assert win.combo_text_encoder.count() == 1  # Auto only before discovery
        assert win.combo_vae.count() == 1

        gate.set()
        deadline = time.perf_counter() + 10.0
        while not win._assets_loaded and time.perf_counter() < deadline:
            app.processEvents()
            time.sleep(0.01)

        assert win._assets_loaded is True
        assert win.combo_text_encoder.count() == 21
        assert win.combo_vae.count() == 21
        assert len(win._local_assets.get("models") or []) == 100
    finally:
        gate.set()
        win.close()
        app.processEvents()
