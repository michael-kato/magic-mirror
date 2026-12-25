"""Unit, schema-invariant, catalog-consistency, and headless Qt routing tests for ModelSpec."""
from __future__ import annotations

import dataclasses
import json
import os
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import engine
import hosted_backend
import model_hub
import prompt_probe
from model_schema import ModelSpec, VALID_INPUT_KINDS, VALID_MODALITIES
from native_runtime import backend as native_backend
from tabs.common import is_video_model_meta


ALL_LOCAL_DIFFUSERS_IMAGE_FAMILIES: list[tuple[str, str, str]] = [
    ("flux-schnell-local", "FluxPipeline", "flux"),
    ("sdxl-turbo-local", "StableDiffusionXLPipeline", "sdxl"),
    ("pixart-sigma-local", "PixArtSigmaPipeline", "pixart"),
    ("sana-600m-local", "SanaPipeline", "sana"),
    ("sd35-medium-local", "StableDiffusion3Pipeline", "sd3"),
    ("sd-turbo-local", "StableDiffusionPipeline", "sd15"),
]


def _write_minimal_safetensors(path: Path, keys: list[str], shapes: dict[str, list[int]] | None = None) -> None:
    header: dict[str, Any] = {}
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
        fh.write(b"\x00" * max(16, offset))


def _make_diffusers_dir(root: Path, folder_name: str, class_name: str) -> Path:
    d = root / folder_name
    d.mkdir(parents=True, exist_ok=True)
    (d / "model_index.json").write_text(json.dumps({"_class_name": class_name}), encoding="utf-8")
    return d


def _validate_dict_as_model_spec(entry: dict[str, Any]) -> ModelSpec:
    core_keys = {
        "id",
        "name",
        "family",
        "modality",
        "input_kind",
        "default_steps",
        "default_cfg",
        "default_size",
        "default_scheduler",
        "default_width",
        "default_height",
        "default_frames",
        "default_fps",
        "arch",
        "description",
        "notes",
    }
    kwargs = {k: v for k, v in entry.items() if k in core_keys}
    extra = {k: v for k, v in entry.items() if k not in core_keys}
    return ModelSpec(**kwargs, extra=extra)


# ---------------------------------------------------------------------------
# 1. ModelSpec frozen dataclass, invariants, and lightweight import isolation
# ---------------------------------------------------------------------------


def test_model_schema_has_no_heavy_imports() -> None:
    """model_schema.py must stay pure Python (no torch, diffusers, or PySide6/PyQt)."""
    code = (
        "import sys, model_schema; "
        "heavy = {'torch', 'diffusers', 'PySide6', 'PyQt5', 'PyQt6'}; "
        "loaded = heavy & set(sys.modules); "
        "assert not loaded, f'Heavy modules imported: {loaded}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_model_spec_frozen_and_to_dict_omits_none_default_frames() -> None:
    img_spec = ModelSpec(
        id="test/image",
        name="Test Image",
        family="sd15",
        modality="image",
        input_kind="text",
        default_steps=20,
        default_cfg=7.5,
        default_size=512,
        extra={"taesd_id": None},
    )
    assert dataclasses.is_dataclass(img_spec)
    with pytest.raises(dataclasses.FrozenInstanceError):
        img_spec.modality = "video"  # type: ignore[misc]

    img_dict = img_spec.to_dict()
    assert img_dict["modality"] == "image"
    assert img_dict["input_kind"] == "text"
    assert "default_frames" not in img_dict
    assert img_dict["taesd_id"] is None

    vid_spec = ModelSpec(
        id="test/video",
        name="Test Video",
        family="wan",
        modality="video",
        input_kind="video",
        default_steps=20,
        default_cfg=5.0,
        default_size=512,
        default_frames=17,
        default_fps=16,
    )
    vid_dict = vid_spec.to_dict()
    assert vid_dict["modality"] == "video"
    assert vid_dict["default_frames"] == 17
    assert vid_dict["default_fps"] == 16


@pytest.mark.parametrize(
    "overrides",
    [
        {"modality": "audio"},
        {"input_kind": "audio"},
        {"modality": "image", "input_kind": "video"},
        {"modality": "image", "default_frames": 2},
        {"modality": "image", "default_frames": 0},
        {"modality": "image", "default_frames": True},
        {"modality": "video", "input_kind": "video", "default_frames": None},
        {"modality": "video", "input_kind": "video", "default_frames": 1},
        {"modality": "video", "input_kind": "video", "default_frames": True},
        {"extra": {"default_frames": 17}},
        {"id": ""},
    ],
)
def test_model_spec_rejects_invalid_invariants(overrides: dict[str, Any]) -> None:
    base: dict[str, Any] = {
        "id": "test/model",
        "name": "Test Model",
        "family": "sd15",
        "modality": "image",
        "input_kind": "text",
        "default_steps": 20,
        "default_cfg": 7.0,
        "default_size": 512,
    }
    base.update(overrides)
    with pytest.raises(ValueError):
        ModelSpec(**base)


# ---------------------------------------------------------------------------
# 2. Preset catalogs, aliases, local classifiers, and cross-module consistency
# ---------------------------------------------------------------------------


def test_preset_aliases_preserved() -> None:
    assert engine.MODEL_PRESETS is engine.CATALOG_MODEL_PRESETS
    assert prompt_probe.MODEL_PRESETS is prompt_probe.PROMPT_FAMILY_PRESETS


def test_catalog_and_hosted_presets_have_valid_modality_and_pass_model_spec() -> None:
    assert len(engine.CATALOG_MODEL_PRESETS) == 11
    for preset in engine.CATALOG_MODEL_PRESETS:
        assert isinstance(preset, dict)
        assert preset["modality"] in VALID_MODALITIES
        assert preset["input_kind"] in VALID_INPUT_KINDS
        spec = _validate_dict_as_model_spec(preset)
        assert is_video_model_meta(preset) is (spec.modality == "video")

    assert len(hosted_backend.HOSTED_MODEL_PRESETS) == 3
    for preset in hosted_backend.HOSTED_MODEL_PRESETS:
        assert isinstance(preset, dict)
        assert preset["modality"] == "image"
        assert preset["is_hosted"] is True
        _validate_dict_as_model_spec(preset)
        assert is_video_model_meta(preset) is False


def test_catalog_and_model_hub_shared_hf_repo_ids_agree_on_modality() -> None:
    catalog_by_id = {p["id"]: p for p in engine.CATALOG_MODEL_PRESETS}
    hub_by_id = {m["id"]: m for m in model_hub.CURATED_FREE_MODELS}
    shared_ids = sorted(set(catalog_by_id).intersection(hub_by_id))

    assert len(shared_ids) >= 7
    for repo_id in shared_ids:
        assert catalog_by_id[repo_id]["modality"] == hub_by_id[repo_id]["modality"], (
            f"Modality mismatch for {repo_id}: "
            f"engine={catalog_by_id[repo_id]['modality']!r} vs model_hub={hub_by_id[repo_id]['modality']!r}"
        )


def test_classify_local_model_all_branches_pass_model_spec_and_wan_input_kind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    diff_dir = tmp_path / "diffusion_models"
    ckpt_dir = tmp_path / "checkpoints"
    diff_dir.mkdir()
    ckpt_dir.mkdir()

    wan22_path = diff_dir / "wan22_ti2v_5b.safetensors"
    _write_minimal_safetensors(
        wan22_path,
        ["model.diffusion_model.patch_embedding.weight"],
        shapes={"model.diffusion_model.patch_embedding.weight": [3072, 48, 1, 2, 2]},
    )
    cosmos_path = diff_dir / "cosmos_predict2.safetensors"
    _write_minimal_safetensors(
        cosmos_path,
        [
            "model.x_embedder.proj.1.weight",
            "model.llm_adapter.blocks.0.cross_attn.q_proj.weight",
        ],
    )
    krea_path = diff_dir / "krea2_int4.safetensors"
    _write_minimal_safetensors(krea_path, ["transformer.blocks.0.attn.weight"])
    wan_generic_path = diff_dir / "wan2.1_t2v.safetensors"
    _write_minimal_safetensors(wan_generic_path, ["model.diffusion_model.blocks.0.weight"])
    sdxl_path = ckpt_dir / "my_sdxl.safetensors"
    _write_minimal_safetensors(sdxl_path, ["model.diffusion_model.input_blocks.0.weight"])
    custom_path = diff_dir / "custom_dit.safetensors"
    _write_minimal_safetensors(custom_path, ["dit.patch_embed.weight"])

    monkeypatch.setattr(native_backend, "LOCAL_TEXT_ENCODER_DIRS", [])
    monkeypatch.setattr(native_backend, "LOCAL_VAE_DIRS", [])
    monkeypatch.setattr(native_backend, "_ARCH_CACHE_PATH", tmp_path / "arch_cache.json")
    native_backend._reset_arch_cache_memory()

    entries = {
        "wan22_video": native_backend.classify_local_model(wan22_path),
        "cosmos_image": native_backend.classify_local_model(cosmos_path),
        "krea2": native_backend.classify_local_model(krea_path),
        "wan": native_backend.classify_local_model(wan_generic_path),
        "sdxl": native_backend.classify_local_model(sdxl_path),
        "custom": native_backend.classify_local_model(custom_path),
    }

    for family, meta in entries.items():
        assert meta["family"] == family
        assert meta["modality"] in VALID_MODALITIES
        _validate_dict_as_model_spec(meta)

    # Both Wan branches must consistently emit input_kind == "video" and modality == "video"
    assert entries["wan22_video"]["modality"] == "video"
    assert entries["wan22_video"]["input_kind"] == "video"
    assert entries["wan"]["modality"] == "video"
    assert entries["wan"]["input_kind"] == "video"
    assert is_video_model_meta(entries["wan22_video"]) is True
    assert is_video_model_meta(entries["wan"]) is True

    for img_fam in ("cosmos_image", "krea2", "sdxl", "custom"):
        assert entries[img_fam]["modality"] == "image"
        assert is_video_model_meta(entries[img_fam]) is False


# ---------------------------------------------------------------------------
# 3. is_video_model_meta and local Diffusers directory classification
# ---------------------------------------------------------------------------


def test_is_video_model_meta_prioritizes_explicit_modality() -> None:
    # Explicit modality wins over legacy default_frames=1 or misleading name tokens
    assert is_video_model_meta({"modality": "image", "default_frames": 1}) is False
    assert is_video_model_meta({"modality": "image", "name": "Wan-inspired image"}) is False
    assert is_video_model_meta({"modality": "video", "input_kind": "text"}) is True

    # Fallback rules when modality is missing
    assert is_video_model_meta({"input_kind": "video"}) is True
    assert is_video_model_meta({"default_frames": 17}) is True
    assert is_video_model_meta({"default_frames": 1}) is False
    assert is_video_model_meta({"default_frames": None}) is False
    assert is_video_model_meta({"default_frames": True}) is False
    assert is_video_model_meta({"name": "Wan 2.1 T2V"}) is True
    assert is_video_model_meta({"id": "sd-turbo", "name": "SD-Turbo", "family": "sd15"}) is False


def test_classify_local_diffusers_dir_all_six_image_families_and_video(tmp_path: Path) -> None:
    for folder_name, cls_name, expected_family in ALL_LOCAL_DIFFUSERS_IMAGE_FAMILIES:
        model_dir = _make_diffusers_dir(tmp_path, folder_name, cls_name)
        meta = native_backend._classify_local_diffusers_dir(model_dir)
        assert meta["family"] == expected_family
        assert meta["modality"] == "image"
        assert meta["input_kind"] == "text"
        assert meta.get("default_frames") is None
        _validate_dict_as_model_spec(meta)
        assert is_video_model_meta(meta) is False

    wan_dir = _make_diffusers_dir(tmp_path, "Wan2.1-T2V-1.3B-Diffusers", "WanPipeline")
    wan_meta = native_backend._classify_local_diffusers_dir(wan_dir)
    assert wan_meta["family"] == "wan"
    assert wan_meta["modality"] == "video"
    assert wan_meta["input_kind"] == "video"
    assert wan_meta["default_frames"] == 17
    _validate_dict_as_model_spec(wan_meta)
    assert is_video_model_meta(wan_meta) is True


# ---------------------------------------------------------------------------
# 4. Headless Qt tab routing regression tests (ComicTab, ImageGenTab, VideoGenTab)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_tab_dropdown_routing_for_all_six_local_diffusers_image_families(
    tmp_path: Path, qapp: Any
) -> None:
    from tabs.comic_tab import ComicTab
    from tabs.image_tab import ImageGenTab
    from tabs.video_tab import VideoGenTab

    img_metas = [
        native_backend._classify_local_diffusers_dir(_make_diffusers_dir(tmp_path, folder, cls_name))
        for folder, cls_name, _fam in ALL_LOCAL_DIFFUSERS_IMAGE_FAMILIES
    ]
    vid_meta = native_backend._classify_local_diffusers_dir(
        _make_diffusers_dir(tmp_path, "Wan2.1-T2V-1.3B-Diffusers", "WanPipeline")
    )
    local_assets = {
        "models": [vid_meta, *img_metas],
        "text_encoders": [],
        "vaes": [],
    }
    eng = MagicMock()
    eng.list_local_assets.return_value = local_assets

    img_ids = [m["id"] for m in img_metas]
    vid_id = vid_meta["id"]

    # 1) ComicTab: includes all 6 local Diffusers image dirs, excludes video model
    comic_tab = ComicTab(eng, local_assets, {}, lambda: None)
    try:
        comic_ids = [comic_tab.combo_model.itemData(i) for i in range(comic_tab.combo_model.count())]
        for img_id in img_ids:
            assert img_id in comic_ids
        assert vid_id not in comic_ids
    finally:
        comic_tab.close()

    # 2) ImageGenTab: all 6 local Diffusers image dirs are in img_models (ordered before vid_models)
    image_tab = ImageGenTab(eng, local_assets, {}, lambda: None)
    try:
        image_ids = [image_tab.combo_model.itemData(i) for i in range(image_tab.combo_model.count())]
        vid_idx = image_ids.index(vid_id)
        for img_id in img_ids:
            assert img_id in image_ids
            assert image_ids.index(img_id) < vid_idx
    finally:
        image_tab.close()

    # 3) VideoGenTab: video model appears first without prefix; all 6 image dirs get "[Other] " prefix
    video_tab = VideoGenTab(eng, local_assets, {}, lambda: None)
    try:
        video_items = [
            (video_tab.combo_model.itemText(i), video_tab.combo_model.itemData(i))
            for i in range(video_tab.combo_model.count())
        ]
        assert video_items[0][1] == vid_id
        assert not video_items[0][0].startswith("[Other] ")

        items_by_id = {mid: label for label, mid in video_items}
        for m in img_metas:
            assert items_by_id[m["id"]] == f"[Other] {m['name']}"
            # Selecting an [Other] image model with omitted default_frames must not crash
            assert video_tab.select_model_by_id(m["id"]) is True
            qapp.processEvents()
    finally:
        video_tab.close()
