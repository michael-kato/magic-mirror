"""AST regression tests for module docstrings, public API docstrings, and __all__ exports."""
from __future__ import annotations

import ast
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
EXCLUDED_DIRS = {"tests", "scripts", ".git", ".venv", "__pycache__", "build", "dist"}


def _iter_source_modules() -> list[Path]:
    """Return all non-test, non-script Python source files in the repository."""
    modules: list[Path] = []
    for path in sorted(REPO_ROOT.rglob("*.py")):
        rel = path.relative_to(REPO_ROOT)
        if any(part in EXCLUDED_DIRS or part.startswith(".") for part in rel.parts[:-1]):
            continue
        modules.append(path)
    return modules


def _module_name_from_path(path: Path) -> str:
    """Convert a source file path into its dotted Python module name."""
    rel = path.relative_to(REPO_ROOT).with_suffix("")
    parts = list(rel.parts)
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _extract_all_node(tree: ast.Module) -> ast.expr | None:
    """Return the value expression assigned to top-level ``__all__``, if present."""
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "__all__":
                    return node.value
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name) and node.target.id == "__all__":
                return node.value
    return None


def _extract_all_names(tree: ast.Module) -> list[str] | None:
    """Extract string literal names from a module's top-level ``__all__`` declaration."""
    value = _extract_all_node(tree)
    if value is None or not isinstance(value, (ast.List, ast.Tuple)):
        return None
    names: list[str] = []
    for elt in value.elts:
        if not isinstance(elt, ast.Constant) or not isinstance(elt.value, str) or not elt.value.strip():
            return None
        names.append(elt.value)
    return names


def _top_level_bound_names(tree: ast.Module) -> set[str]:
    """Collect all names bound at module top level via defs, classes, assignments, or imports."""
    bound: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    bound.add(target.id)
                elif isinstance(target, (ast.Tuple, ast.List)):
                    for sub in target.elts:
                        if isinstance(sub, ast.Name):
                            bound.add(sub.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            bound.add(node.target.id)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                bound.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name != "*":
                    bound.add(alias.asname or alias.name)
    return bound


def _top_level_public_defs(tree: ast.Module) -> dict[str, ast.AST]:
    """Map top-level public class and function names to their AST definition nodes."""
    defs: dict[str, ast.AST] = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and not node.name.startswith("_"):
            defs[node.name] = node
    return defs


def _resolve_import_from(importer_path: Path, node: ast.ImportFrom) -> str | None:
    """Resolve an ``ImportFrom`` node to a dotted module name relative to the repo root."""
    if node.level == 0:
        return node.module
    rel = importer_path.relative_to(REPO_ROOT).with_suffix("")
    parts = list(rel.parts)
    if parts and parts[-1] == "__init__":
        pkg_parts = parts[:-1]
    else:
        pkg_parts = parts[:-1]
    up = node.level - 1
    if up > len(pkg_parts):
        return None
    base = pkg_parts[: len(pkg_parts) - up] if up > 0 else pkg_parts
    if node.module:
        base = base + node.module.split(".")
    return ".".join(base) if base else None


class TestModuleDocsAndExports(unittest.TestCase):
    """Verify module docstrings, public API docstrings, and __all__ contracts across source modules."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.source_paths = _iter_source_modules()
        cls.parsed_sources: dict[str, tuple[Path, ast.Module]] = {}
        for path in cls.source_paths:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            cls.parsed_sources[_module_name_from_path(path)] = (path, tree)

    def test_source_modules_discovered(self) -> None:
        self.assertGreaterEqual(len(self.source_paths), 40)

    def test_all_source_modules_have_module_docstrings(self) -> None:
        missing = [
            str(path.relative_to(REPO_ROOT))
            for path, tree in self.parsed_sources.values()
            if not (ast.get_docstring(tree) or "").strip()
        ]
        self.assertEqual(missing, [], f"Source modules missing module docstrings: {missing}")

    def test_all_source_modules_define_valid_all(self) -> None:
        missing_all: list[str] = []
        duplicate_all: list[str] = []
        unresolved_exports: list[str] = []

        for path, tree in self.parsed_sources.values():
            rel = str(path.relative_to(REPO_ROOT))
            names = _extract_all_names(tree)
            if names is None:
                missing_all.append(rel)
                continue
            if len(names) != len(set(names)):
                duplicate_all.append(rel)
            bound = _top_level_bound_names(tree)
            for name in names:
                if name not in bound:
                    unresolved_exports.append(f"{rel}: {name}")

        self.assertEqual(missing_all, [], f"Source modules missing valid __all__: {missing_all}")
        self.assertEqual(duplicate_all, [], f"Source modules with duplicate __all__ entries: {duplicate_all}")
        self.assertEqual(unresolved_exports, [], f"Unresolved __all__ symbols: {unresolved_exports}")

    def test_all_public_classes_and_callables_have_docstrings(self) -> None:
        missing: list[str] = []
        for path, tree in self.parsed_sources.values():
            rel = str(path.relative_to(REPO_ROOT))
            for node in ast.walk(tree):
                if isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
                    if not (ast.get_docstring(node) or "").strip():
                        missing.append(f"{rel}:{node.lineno} class {node.name}")
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not node.name.startswith("_"):
                    if not (ast.get_docstring(node) or "").strip():
                        missing.append(f"{rel}:{node.lineno} def {node.name}")
        self.assertEqual(missing, [], f"Public classes/callables missing docstrings: {missing}")

    def test_cross_module_and_test_imports_are_exported_and_documented(self) -> None:
        all_exports = {
            mod_name: set(_extract_all_names(tree) or [])
            for mod_name, (_path, tree) in self.parsed_sources.items()
        }
        top_defs = {
            mod_name: _top_level_public_defs(tree)
            for mod_name, (_path, tree) in self.parsed_sources.items()
        }

        files_to_scan = list(self.source_paths) + sorted((REPO_ROOT / "tests").rglob("*.py"))
        unexported: list[str] = []
        undocumented: list[str] = []

        for file_path in files_to_scan:
            tree = ast.parse(file_path.read_text(encoding="utf-8"), filename=str(file_path))
            rel = str(file_path.relative_to(REPO_ROOT))
            for node in ast.walk(tree):
                if not isinstance(node, ast.ImportFrom):
                    continue
                target_mod = _resolve_import_from(file_path, node)
                if not target_mod or target_mod not in self.parsed_sources:
                    continue
                target_path, _ = self.parsed_sources[target_mod]
                is_package = target_path.name == "__init__.py"
                for alias in node.names:
                    sym = alias.name
                    if sym == "*" or sym.startswith("_"):
                        continue
                    # Allow importing a direct child submodule from a package
                    if is_package and f"{target_mod}.{sym}" in self.parsed_sources:
                        continue
                    if sym not in all_exports[target_mod]:
                        unexported.append(f"{rel}:{node.lineno} imports {target_mod}.{sym}")
                    def_node = top_defs[target_mod].get(sym)
                    if def_node is not None and not (ast.get_docstring(def_node) or "").strip():
                        undocumented.append(f"{target_mod}.{sym}")

        self.assertEqual(unexported, [], f"Cross-module/test imports missing from __all__: {unexported}")
        self.assertEqual(undocumented, [], f"Imported public definitions missing docstrings: {undocumented}")


if __name__ == "__main__":
    unittest.main()
