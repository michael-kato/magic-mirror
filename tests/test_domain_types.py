"""Unit tests for centralized domain_types StrEnums, normalizers, and contracts."""

from __future__ import annotations

import ast
import json
import logging
import sys
from pathlib import Path

import pytest

from domain_types import (
    COSMOS_ANIMA_FAMILIES,
    MODEL_FAMILY_ALIASES,
    NATIVE_LATENT_FAMILY_ALIASES,
    PREVIEW_DECODER_REQUEST_MODES,
    PREVIEW_DECODER_REQUEST_TO_EMITTED,
    WAN_FAMILIES,
    ModelFamily,
    PreflightAction,
    PreviewDecoder,
    StreamEventType,
    normalize_model_family,
    normalize_native_latent_family,
)
from error_recovery import RecoveryOperation
from resource_guard import GuardPolicy, ResourceGuard
from tabs.common import WorkspaceTabId

_REPO_ROOT = Path(__file__).resolve().parent.parent


def test_domain_types_has_zero_non_stdlib_imports() -> None:
    src = (_REPO_ROOT / "domain_types.py").read_text(encoding="utf-8")
    tree = ast.parse(src, filename="domain_types.py")
    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_roots.add(node.module.split(".")[0])
    non_stdlib = imported_roots - set(sys.stdlib_module_names)
    assert non_stdlib == set(), f"domain_types.py must only import stdlib modules, found: {non_stdlib}"


@pytest.mark.parametrize(
    ("enum_cls", "expected_values"),
    [
        (
            PreflightAction,
            {"load_model", "image_gen", "video_gen", "scan_3d", "resolve_snippets", "rebuild_lora"},
        ),
        (
            ModelFamily,
            {
                "wan",
                "wan21",
                "wan22",
                "wan22_video",
                "cosmos_image",
                "anima",
                "sdxl",
                "flux",
                "dit",
                "krea2",
                "pixart",
                "sana",
                "sd3",
                "hosted",
                "auraflow",
                "hunyuan",
                "lumina",
                "sd15",
                "custom",
            },
        ),
        (
            PreviewDecoder,
            {"taesd", "latent_rgb", "vae", "tiny_cpu", "tae", "taew21"},
        ),
        (
            StreamEventType,
            {"run_start", "run_complete", "step", "status", "cancelled", "error"},
        ),
    ],
)
def test_strenum_wire_compatibility_and_members(enum_cls: type, expected_values: set[str]) -> None:
    actual = {m.value for m in enum_cls}
    assert actual == expected_values

    for member in enum_cls:
        raw = str(member)
        assert isinstance(member, str)
        assert member == raw
        assert json.loads(json.dumps({"k": member})) == {"k": raw}
        lookup = {member: 1}
        assert lookup[raw] == 1


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, "auto"),
        ("", "auto"),
        ("auto", "auto"),
        ("  AUTO  ", "auto"),
        ("wan21", ModelFamily.WAN21),
        ("wan2.1", ModelFamily.WAN21),
        ("cosmos", ModelFamily.WAN21),
        ("cosmos_image", ModelFamily.WAN21),
        ("qwen", ModelFamily.WAN21),
        ("16", ModelFamily.WAN21),
        ("16ch", ModelFamily.WAN21),
        ("wan22", ModelFamily.WAN22),
        ("wan2.2", ModelFamily.WAN22),
        ("wan22_video", ModelFamily.WAN22),
        ("ti2v", ModelFamily.WAN22),
        ("48", ModelFamily.WAN22),
        ("48ch", ModelFamily.WAN22),
    ],
)
def test_normalize_native_latent_family(raw: str | None, expected: ModelFamily | str) -> None:
    result = normalize_native_latent_family(raw)
    assert result == expected
    if expected != "auto":
        assert isinstance(result, ModelFamily)


def test_normalize_native_latent_family_rejects_unknown() -> None:
    with pytest.raises(ValueError, match="Unsupported native latent family"):
        normalize_native_latent_family("sdxl")


def test_tiny_cpu_decode_delegates_to_central_normalizer() -> None:
    from native_runtime.tiny_cpu_decode import _normalize_family_name

    assert len(NATIVE_LATENT_FAMILY_ALIASES) == 13
    for alias, expected in NATIVE_LATENT_FAMILY_ALIASES.items():
        assert _normalize_family_name(alias) == expected
    assert _normalize_family_name("auto") == "auto"
    assert _normalize_family_name(None) == "auto"
    with pytest.raises(ValueError, match="Unsupported native latent family"):
        _normalize_family_name("unknown_arch")


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, ModelFamily.CUSTOM),
        ("", ModelFamily.CUSTOM),
        ("wan", ModelFamily.WAN),
        ("wan22_video", ModelFamily.WAN22_VIDEO),
        ("wan2.2", ModelFamily.WAN22),
        ("wan2.1", ModelFamily.WAN21),
        ("cosmos", ModelFamily.COSMOS_IMAGE),
        ("cosmos_image", ModelFamily.COSMOS_IMAGE),
        ("anima", ModelFamily.ANIMA),
        ("Anima-Preview2", ModelFamily.ANIMA),
        ("krea", ModelFamily.KREA2),
        ("krea2", ModelFamily.KREA2),
        ("sdxl", ModelFamily.SDXL),
        ("pony_sdxl", ModelFamily.SDXL),
        ("flux", ModelFamily.FLUX),
        ("sd3", ModelFamily.SD3),
        ("sd15", ModelFamily.SD15),
        ("hosted", ModelFamily.HOSTED),
        ("totally_unknown_model", ModelFamily.CUSTOM),
    ],
)
def test_normalize_model_family(raw: str | None, expected: ModelFamily) -> None:
    assert normalize_model_family(raw) == expected


def test_family_groupings_and_preview_decoder_mappings() -> None:
    assert ModelFamily.WAN in WAN_FAMILIES
    assert ModelFamily.WAN21 in WAN_FAMILIES
    assert ModelFamily.WAN22 in WAN_FAMILIES
    assert ModelFamily.WAN22_VIDEO in WAN_FAMILIES

    assert ModelFamily.COSMOS_IMAGE in COSMOS_ANIMA_FAMILIES
    assert ModelFamily.ANIMA in COSMOS_ANIMA_FAMILIES

    assert set(PREVIEW_DECODER_REQUEST_MODES) == {
        PreviewDecoder.TAESD,
        PreviewDecoder.LATENT_RGB,
        PreviewDecoder.VAE,
        PreviewDecoder.TINY_CPU,
    }
    assert PreviewDecoder.TAE in PREVIEW_DECODER_REQUEST_TO_EMITTED[PreviewDecoder.TAESD]
    assert PreviewDecoder.TAEW21 in PREVIEW_DECODER_REQUEST_TO_EMITTED[PreviewDecoder.TAESD]
    assert MODEL_FAMILY_ALIASES["cosmos"] is ModelFamily.COSMOS_IMAGE


def test_ui_tab_ids_and_recovery_operations_are_separate_from_preflight_action() -> None:
    assert WorkspaceTabId is not PreflightAction
    assert RecoveryOperation is not PreflightAction
    assert not issubclass(WorkspaceTabId, PreflightAction)
    assert not issubclass(RecoveryOperation, PreflightAction)

    # Wire strings remain identical for serialization/routing compatibility
    assert WorkspaceTabId.IMAGE_GEN == "image_gen"
    assert WorkspaceTabId.VIDEO_GEN == "video_gen"
    assert WorkspaceTabId.COMIC_SHEET == "comic_sheet"
    assert WorkspaceTabId.MODEL_VIEWER == "model_viewer"
    assert WorkspaceTabId.SCULPT == "sculpt"

    assert RecoveryOperation.LOAD_MODEL == "load_model"
    assert RecoveryOperation.GENERATE == "generate"
    assert RecoveryOperation.GENERATE_COMIC == "generate_comic"
    assert RecoveryOperation.SCAN_3D == "scan_3d"
    assert RecoveryOperation.RESOLVE_SNIPPETS == "resolve_snippets"
    assert RecoveryOperation.REBUILD_LORA == "rebuild_lora"
    assert RecoveryOperation.UI_ACTION == "ui_action"


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_check_preflight_logs_warning_on_unknown_action(
    device: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    guard = ResourceGuard(
        policy=GuardPolicy(enabled=True, min_ram_avail_gb=0.5, emergency_ram_avail_gb=0.2),
        execution_device=device,
    )
    with caplog.at_level(logging.WARNING, logger="resource_guard"):
        decision = guard.check_preflight("nonexistent_action")

    assert decision.allowed is True
    assert decision.severity == "ok"
    assert any(
        record.levelno == logging.WARNING and "nonexistent_action" in record.getMessage()
        for record in caplog.records
    )


def test_model_presets_backward_compatible_aliases_preserved() -> None:
    import engine
    import prompt_probe

    assert engine.MODEL_PRESETS is engine.CATALOG_MODEL_PRESETS
    assert prompt_probe.MODEL_PRESETS is prompt_probe.PROMPT_FAMILY_PRESETS
