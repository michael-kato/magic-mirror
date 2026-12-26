"""Verify that repository navigation docs stay synchronized with Python files on disk.

Checks that:
1. Every active ``.py`` file in the repository is indexed in both ``AGENTS.md``
   and ``ARCHITECTURE.md``.
2. No unexempted deleted/nonexistent ``.py`` path is referenced in
   ``AGENTS.md``, ``ARCHITECTURE.md``, or ``README.md``.

Uses only the Python 3.12 standard library so it runs fast in any environment.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# Docs that must index 100% of active Python modules on disk.
INVENTORY_DOCS: tuple[str, ...] = ("AGENTS.md", "ARCHITECTURE.md")

# Docs checked for stale references to deleted Python paths.
STALE_CHECK_DOCS: tuple[str, ...] = ("AGENTS.md", "ARCHITECTURE.md", "README.md")

# Explicit allowlist for intentionally retired paths mentioned in retirement notices.
RETIRED_ALLOWLIST: frozenset[str] = frozenset({"viewer.py"})

# Directories ignored if falling back to filesystem walk when git is unavailable.
_FALLBACK_IGNORE_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        ".python",
        "__pycache__",
        ".mypy_cache",
        ".ruff_cache",
        ".pytest_cache",
        "build",
        "dist",
    }
)

_URL_RE = re.compile(r"https?://\S+")
_PY_PATH_RE = re.compile(r"(?<![A-Za-z0-9_./-])([A-Za-z0-9_./-]+\.py)\b")
_LINE_SCOPE_RE = re.compile(
    r"^\s*(?:[-*]\s+(?:\*\*)?`([A-Za-z0-9_./-]+)/`(?:\*\*)?|\|\s*`([A-Za-z0-9_./-]+)/`\s*\|)"
)
_SUBPKG_SPAN_RE = re.compile(r"`([A-Za-z0-9_.-]+)/`\s*\(([^)]*)\)")


def discover_active_python_files(repo_root: Path) -> set[str]:
    """Return active relative POSIX paths to ``.py`` files in ``repo_root``."""
    try:
        proc = subprocess.run(
            [
                "git",
                "ls-files",
                "--cached",
                "--others",
                "--exclude-standard",
                "--",
                "*.py",
            ],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=True,
        )
        candidates = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
        return {
            rel
            for rel in candidates
            if (repo_root / rel).is_file()
        }
    except (FileNotFoundError, subprocess.CalledProcessError):
        active: set[str] = set()
        for path in repo_root.rglob("*.py"):
            rel_parts = path.relative_to(repo_root).parts
            if any(part in _FALLBACK_IGNORE_DIRS for part in rel_parts[:-1]):
                continue
            if path.is_file():
                active.add(path.relative_to(repo_root).as_posix())
        return active


def _extract_line_scope(line: str) -> str | None:
    """Return a package directory prefix if the line scopes a package or subpackage."""
    match = _LINE_SCOPE_RE.match(line)
    if not match:
        return None
    scope = match.group(1) or match.group(2)
    return scope.strip("/") if scope else None


def _subpackage_spans(line: str, line_scope: str | None) -> list[tuple[int, int, str]]:
    """Return ``(start, end, prefix)`` spans for parenthesized subpackage file lists."""
    spans: list[tuple[int, int, str]] = []
    for match in _SUBPKG_SPAN_RE.finditer(line):
        subpkg = match.group(1).strip("/")
        prefix = f"{line_scope}/{subpkg}" if line_scope else subpkg
        spans.append((match.start(2), match.end(2), prefix))
    return spans


def _resolve_scope_for_pos(
    pos: int,
    line_scope: str | None,
    sub_spans: list[tuple[int, int, str]],
) -> str | None:
    """Return the innermost package prefix covering character offset ``pos``."""
    for start, end, prefix in sub_spans:
        if start <= pos < end:
            return prefix
    return line_scope


def scan_doc_references(
    doc_path: Path,
    active_files: set[str],
    retired_allowlist: frozenset[str] = RETIRED_ALLOWLIST,
) -> tuple[set[str], list[tuple[int, str]]]:
    """Scan a markdown document for active module references and stale ``.py`` paths.

    Returns ``(referenced_active_files, stale_references)`` where each stale
    reference is ``(1-based line_number, path_string)``.
    """
    referenced: set[str] = set()
    stale: list[tuple[int, str]] = []

    text = doc_path.read_text(encoding="utf-8")
    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        line = _URL_RE.sub("", raw_line)
        line_scope = _extract_line_scope(line)
        sub_spans = _subpackage_spans(line, line_scope)

        for match in _PY_PATH_RE.finditer(line):
            token = match.group(1).lstrip("./")
            if "/" in token:
                if token in active_files:
                    referenced.add(token)
                elif token not in retired_allowlist:
                    stale.append((lineno, token))
                continue

            scope = _resolve_scope_for_pos(match.start(1), line_scope, sub_spans)
            if scope:
                scoped_path = f"{scope}/{token}"
                if scoped_path in active_files:
                    referenced.add(scoped_path)
                    continue
                if token in active_files:
                    referenced.add(token)
                    continue
                if token in retired_allowlist or scoped_path in retired_allowlist:
                    continue
                stale.append((lineno, scoped_path))
            else:
                if token in active_files:
                    referenced.add(token)
                elif token not in retired_allowlist:
                    stale.append((lineno, token))

    return referenced, stale


def check_repository_docs(
    repo_root: Path,
    retired_allowlist: frozenset[str] = RETIRED_ALLOWLIST,
) -> tuple[int, list[str]]:
    """Validate repository navigation docs and return ``(active_count, errors)``."""
    active_files = discover_active_python_files(repo_root)
    errors: list[str] = []

    for doc_name in STALE_CHECK_DOCS:
        doc_path = repo_root / doc_name
        if not doc_path.is_file():
            errors.append(f"Missing required documentation file: {doc_name}")
            continue

        referenced, stale = scan_doc_references(
            doc_path,
            active_files,
            retired_allowlist=retired_allowlist,
        )

        if doc_name in INVENTORY_DOCS:
            missing = sorted(active_files - referenced)
            if missing:
                errors.append(
                    f"{doc_name} is missing {len(missing)} active Python file(s): "
                    + ", ".join(missing)
                )

        for lineno, stale_path in stale:
            errors.append(
                f"{doc_name}:{lineno}: stale or nonexistent Python path '{stale_path}'"
            )

    return len(active_files), errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify AGENTS.md, ARCHITECTURE.md, and README.md against active Python files."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=REPO_ROOT,
        help="Repository root directory (defaults to parent of scripts/).",
    )
    args = parser.parse_args(argv)

    active_count, errors = check_repository_docs(args.root.resolve())
    if errors:
        print(
            f"Doc inventory check FAILED ({len(errors)} issue(s) across {active_count} active .py files):",
            file=sys.stderr,
        )
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print(
        f"Doc inventory check PASSED: {active_count} active .py files indexed in "
        f"{', '.join(INVENTORY_DOCS)}; zero stale references in {', '.join(STALE_CHECK_DOCS)}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
