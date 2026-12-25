"""Automated AST tooltip coverage audit and plain-language/path regression tests."""
from __future__ import annotations

import ast
import importlib.util
import os
import re
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
TABS_DIR = REPO_ROOT / "tabs"

INTERACTIVE_WIDGET_CLASSES = frozenset(
    {
        "QPushButton",
        "QCheckBox",
        "QComboBox",
        "QSlider",
        "QSpinBox",
        "QDoubleSpinBox",
    }
)

FORBIDDEN_COMFY_NODES = (
    "CLIPSetLastLayer",
    "SkipLayerGuidanceDiT",
    "ComfyUI-Krea2-NAG",
    "ConditioningZeroOut",
    "PerturbedAttentionGuidance",
)

FORBIDDEN_AUTHOR_CHECKPOINTS = (
    "CyberAnima",
    "CakePop",
    "Anima-Gem",
    "Krea2_RealismYogi",
    "prefect_illustrious_v8.fp16",
)


def _load_guidance_module() -> Any:
    """Load tabs/guidance.py directly so tests run even without PySide6 installed."""
    path = TABS_DIR / "guidance.py"
    spec = importlib.util.spec_from_file_location("magic_mirror_tabs_guidance", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _audit_tab_file(path: Path) -> tuple[list[tuple[int, str, str]], dict[str, list[ast.Call]]]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    widgets: list[tuple[int, str, str]] = []
    tooltip_calls: dict[str, list[ast.Call]] = {}

    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            fn = node.value.func
            cls = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else None)
            if cls in INTERACTIVE_WIDGET_CLASSES:
                for target in node.targets:
                    widgets.append((node.lineno, ast.unparse(target), cls))
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "setToolTip"
            and node.args
        ):
            owner = ast.unparse(node.func.value)
            tooltip_calls.setdefault(owner, []).append(node)

    return widgets, tooltip_calls


def test_100_percent_tooltip_coverage_across_all_tabs() -> None:
    guidance = _load_guidance_module()
    tab_files = sorted(TABS_DIR.glob("*_tab.py"))
    assert len(tab_files) == 6, f"Expected 6 tab modules, found {[p.name for p in tab_files]}"

    total_widgets = 0
    missing: list[str] = []
    invalid_tooltip_refs: list[str] = []

    for tab_path in tab_files:
        widgets, tooltip_calls = _audit_tab_file(tab_path)
        total_widgets += len(widgets)
        for lineno, name, cls in widgets:
            calls = tooltip_calls.get(name)
            if not calls:
                missing.append(f"{tab_path.name}:{lineno} {name} ({cls})")
                continue

            # Verify tooltip argument resolves to a non-empty string
            has_non_empty = False
            for call in calls:
                arg = call.args[0]
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and arg.value.strip():
                    has_non_empty = True
                elif (
                    isinstance(arg, ast.Call)
                    and isinstance(arg.func, ast.Name)
                    and arg.func.id == "tooltip"
                    and len(arg.args) == 2
                    and all(isinstance(a, ast.Constant) and isinstance(a.value, str) for a in arg.args)
                ):
                    tab_k = arg.args[0].value
                    ctrl_k = arg.args[1].value
                    try:
                        val = guidance.tooltip(tab_k, ctrl_k)
                    except KeyError:
                        invalid_tooltip_refs.append(f"{tab_path.name}:{lineno} tooltip({tab_k!r}, {ctrl_k!r})")
                        continue
                    if isinstance(val, str) and val.strip():
                        has_non_empty = True
            if not has_non_empty:
                missing.append(f"{tab_path.name}:{lineno} {name} ({cls}) [empty/unresolved tooltip]")

    assert total_widgets >= 129, f"Expected at least 129 interactive widgets, found {total_widgets}"
    assert not invalid_tooltip_refs, "Invalid guidance.tooltip() keys:\n" + "\n".join(invalid_tooltip_refs)
    assert not missing, f"{len(missing)}/{total_widgets} interactive widgets missing tooltips:\n" + "\n".join(missing)


def test_all_guidance_tooltips_are_concise_and_non_empty() -> None:
    guidance = _load_guidance_module()
    assert isinstance(guidance.TOOLTIPS, dict) and len(guidance.TOOLTIPS) == 6
    for tab_key, controls in guidance.TOOLTIPS.items():
        assert controls, f"No tooltips defined for tab {tab_key}"
        for ctrl_key, text in controls.items():
            assert isinstance(text, str) and text.strip(), f"Empty tooltip for {tab_key}.{ctrl_key}"
            # Split into sentences on terminal punctuation followed by whitespace or end-of-string
            sentences = [s for s in re.split(r"[.!?]+(?:\s+|$)", text.strip()) if s.strip()]
            assert len(sentences) <= 2, (
                f"Tooltip {tab_key}.{ctrl_key} has {len(sentences)} sentences (max 2): {text!r}"
            )


def test_no_hardcoded_rawmeat_paths_in_ui_or_docs() -> None:
    targets = [
        *sorted(TABS_DIR.glob("*.py")),
        REPO_ROOT / "help_guide.py",
        REPO_ROOT / "model_forensics.py",
    ]
    offenders: list[str] = []
    for path in targets:
        text = path.read_text(encoding="utf-8")
        if "/home/rawmeat/" in text or "rawmeat" in text:
            offenders.append(str(path.relative_to(REPO_ROOT)))
    assert not offenders, f"Found hardcoded /home/rawmeat/ references in: {offenders}"


def test_no_comfyui_only_nodes_or_author_checkpoints() -> None:
    targets = [
        *sorted(TABS_DIR.glob("*.py")),
        REPO_ROOT / "help_guide.py",
        REPO_ROOT / "model_forensics.py",
    ]
    offenders: list[str] = []
    for path in targets:
        text = path.read_text(encoding="utf-8")
        for token in FORBIDDEN_COMFY_NODES:
            if token in text:
                offenders.append(f"{path.relative_to(REPO_ROOT)} contains {token!r}")
    help_text = (REPO_ROOT / "help_guide.py").read_text(encoding="utf-8")
    for ckpt in FORBIDDEN_AUTHOR_CHECKPOINTS:
        if ckpt in help_text:
            offenders.append(f"help_guide.py contains author checkpoint {ckpt!r}")
    assert not offenders, "Forbidden references found:\n" + "\n".join(offenders)


def test_sculpt_tab_plain_language_copy() -> None:
    text = (TABS_DIR / "sculpt_tab.py").read_text(encoding="utf-8")
    assert "Concept Eraser" in text
    assert 'QLabel("Precision")' in text
    assert "Closed-Form Negative Concept LoRA" not in text
    assert "carved SVD axis" not in text
    assert "(str {r.strength:.1f}, r={r.rank})" not in text


def test_labs_tab_cleanup_and_structured_diagnostics() -> None:
    text = (TABS_DIR / "labs_tab.py").read_text(encoding="utf-8")
    assert "Reading system memory" in text
    assert "Copy Raw JSON" in text
    assert "format_engine_diagnostics" in text
    assert "Polling kernel sysfs" not in text
    assert "Modular Tab Architecture" not in text
    assert "W_k/W_v" not in text


def test_resolve_default_model_dir_returns_existing_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    guidance = _load_guidance_module()
    custom = tmp_path / "my_models"
    custom.mkdir()
    monkeypatch.setenv("MAGIC_MIRROR_MODELS_DIR", str(custom))
    assert guidance.resolve_default_model_dir() == str(custom)

    monkeypatch.delenv("MAGIC_MIRROR_MODELS_DIR", raising=False)
    monkeypatch.delenv("COMFYUI_ROOT", raising=False)
    resolved = Path(guidance.resolve_default_model_dir())
    assert resolved.is_dir()


def test_format_engine_diagnostics_produces_readable_summary() -> None:
    guidance = _load_guidance_module()
    summary = guidance.format_engine_diagnostics(
        {
            "loaded": True,
            "model_id": "anima_v2.safetensors",
            "family": "anima",
            "device": "cuda:0",
            "dtype": "bfloat16",
            "sculpt_rules": ["watermark"],
        }
    )
    assert "Active Model" in summary
    assert "anima_v2.safetensors" in summary
    assert "Model Loaded" in summary and "Yes" in summary
    assert not summary.lstrip().startswith("{")
