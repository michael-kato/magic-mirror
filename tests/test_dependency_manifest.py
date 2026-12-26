"""Unit tests verifying pyproject.toml, uv.lock, Windows setup, and runtime import alignment."""
from __future__ import annotations

import ast
import re
import subprocess
import sys
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PYPROJECT_PATH = REPO_ROOT / "pyproject.toml"
UV_LOCK_PATH = REPO_ROOT / "uv.lock"
WIN_SETUP_PATH = REPO_ROOT / "setup-windows-rocm.ps1"
README_PATH = REPO_ROOT / "README.md"

# Mapping from top-level Python import name to normalized PyPI distribution name.
IMPORT_TO_DISTRIBUTION: dict[str, str] = {
    "PIL": "pillow",
    "PySide6": "pyside6",
    "shiboken6": "pyside6",
    "huggingface_hub": "huggingface-hub",
}


def _normalize_pkg_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).strip().lower()


def _parse_dep_name(spec: str) -> str:
    raw = re.split(r"[\s\[<>=!~;@]", spec, maxsplit=1)[0]
    return _normalize_pkg_name(raw)


def _load_pyproject() -> dict:
    with PYPROJECT_PATH.open("rb") as fh:
        return tomllib.load(fh)


def _collect_top_level_third_party_imports() -> dict[str, set[str]]:
    stdlib = sys.stdlib_module_names
    local_modules = {p.stem for p in REPO_ROOT.glob("*.py")} | {
        p.name for p in REPO_ROOT.iterdir() if p.is_dir() and (p / "__init__.py").exists()
    }
    ignored_dirs = {".git", ".venv", "__pycache__", "tests", "scripts"}

    found: dict[str, set[str]] = {}
    for py_file in sorted(REPO_ROOT.rglob("*.py")):
        rel = py_file.relative_to(REPO_ROOT)
        if any(part in ignored_dirs for part in rel.parts):
            continue
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(rel))
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top not in stdlib and top not in local_modules:
                        found.setdefault(top, set()).add(str(rel))
            elif isinstance(node, ast.ImportFrom):
                if node.level == 0 and node.module:
                    top = node.module.split(".")[0]
                    if top not in stdlib and top not in local_modules:
                        found.setdefault(top, set()).add(str(rel))
    return found


def test_pyproject_declares_requests_omits_torchvision_and_bounds_all_deps() -> None:
    data = _load_pyproject()
    deps: list[str] = data["project"]["dependencies"]
    dep_map = {_parse_dep_name(spec): spec for spec in deps}

    assert "requests" in dep_map, "pyproject.toml must declare requests as a direct dependency"
    assert "torchvision" not in dep_map, "unused torchvision must be omitted from pyproject.toml"

    # Every declared dependency must have both lower and upper bounds.
    for pkg, spec in dep_map.items():
        assert ">=" in spec, f"{pkg} ({spec}) must declare a lower bound"
        assert "<" in spec, f"{pkg} ({spec}) must declare an upper bound"

    # torch source binding must not reference torchvision, and pytorch-rocm index must be explicit.
    uv_sources = data.get("tool", {}).get("uv", {}).get("sources", {})
    assert "torchvision" not in uv_sources

    uv_indexes = data.get("tool", {}).get("uv", {}).get("index", [])
    rocm_indexes = [idx for idx in uv_indexes if idx.get("name") == "pytorch-rocm"]
    assert len(rocm_indexes) == 1
    assert rocm_indexes[0].get("explicit") is True


def test_pyproject_covers_all_top_level_runtime_imports() -> None:
    data = _load_pyproject()
    declared = {_parse_dep_name(spec) for spec in data["project"]["dependencies"]}
    for extra_specs in data["project"].get("optional-dependencies", {}).values():
        declared.update(_parse_dep_name(spec) for spec in extra_specs)

    top_imports = _collect_top_level_third_party_imports()
    assert "requests" in top_imports, "expected hosted_backend.py / model_hub.py to import requests"
    assert "torchvision" not in top_imports, "torchvision should not be imported at runtime"

    missing: dict[str, set[str]] = {}
    for mod, files in top_imports.items():
        dist = _normalize_pkg_name(IMPORT_TO_DISTRIBUTION.get(mod, mod))
        if dist not in declared:
            missing[mod] = files

    assert not missing, f"Top-level runtime imports missing from pyproject.toml: {missing}"


def test_uv_lock_records_requests_from_pypi_and_omits_torchvision() -> None:
    with UV_LOCK_PATH.open("rb") as fh:
        lock = tomllib.load(fh)

    packages = lock.get("package", [])
    by_name: dict[str, list[dict]] = {}
    for pkg in packages:
        by_name.setdefault(_normalize_pkg_name(pkg["name"]), []).append(pkg)

    assert "torchvision" not in by_name, "unused torchvision must not appear in uv.lock"

    root_pkgs = by_name.get("magic-mirror", [])
    assert len(root_pkgs) == 1
    root_dep_names = {_normalize_pkg_name(d["name"]) for d in root_pkgs[0].get("dependencies", [])}
    assert "requests" in root_dep_names
    assert "torchvision" not in root_dep_names

    req_pkgs = by_name.get("requests", [])
    assert req_pkgs, "requests must be present in uv.lock"
    for req_pkg in req_pkgs:
        assert req_pkg.get("source", {}).get("registry") == "https://pypi.org/simple"


def test_windows_rocm_script_derives_non_torch_deps_from_pyproject() -> None:
    script = WIN_SETUP_PATH.read_text(encoding="utf-8")

    assert "torchvision" not in script, "setup-windows-rocm.ps1 must not install torchvision"
    assert "tomllib" in script, "setup-windows-rocm.ps1 must parse pyproject.toml with tomllib"
    assert "pyproject.toml" in script

    # Ensure non-torch application packages are not hardcoded in the PowerShell script.
    for hardcoded in ("diffusers>=", "transformers>=", "accelerate>=", "PySide6>=", "huggingface-hub>="):
        assert hardcoded not in script, f"Found duplicated hardcoded dependency {hardcoded!r} in setup-windows-rocm.ps1"

    # Extract and execute the embedded Python snippet from the PowerShell here-string.
    match = re.search(r"@'\r?\n(.*?)\r?\n'@", script, flags=re.DOTALL)
    assert match is not None, "Expected embedded Python extraction script in setup-windows-rocm.ps1"
    py_snippet = match.group(1)

    proc = subprocess.run(
        [sys.executable, "-c", py_snippet, str(PYPROJECT_PATH)],
        capture_output=True,
        text=True,
        check=True,
    )
    extracted = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    expected = [
        dep
        for dep in _load_pyproject()["project"]["dependencies"]
        if _parse_dep_name(dep) not in {"torch", "pytorch-triton-rocm"}
        and "sys_platform == 'linux'" not in dep
        and 'sys_platform == "linux"' not in dep
    ]
    assert extracted == expected
    assert any(_parse_dep_name(dep) == "requests" for dep in extracted)
    assert all(_parse_dep_name(dep) not in {"torch", "pytorch-triton-rocm"} for dep in extracted)


def test_readme_documents_requests_and_omits_torchvision() -> None:
    readme = README_PATH.read_text(encoding="utf-8")
    assert "torchvision" not in readme
    assert "requests>=" in readme
