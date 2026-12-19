"""T3159.2.1: Public function/method return-type annotation ratchet across src/python/."""

from __future__ import annotations

import ast
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_PYTHON = REPO_ROOT / "src" / "python"

CORE_ENGINE_MODULES: tuple[str, ...] = (
    "src/python/engine/model.py",
    "src/python/engine/generation.py",
    "src/python/engine/kv_cache.py",
)

# Exact post-T3159.2.1 missing public return-type annotation count across src/python/**/*.py.
# Ratchet only downward as additional modules are annotated.
MAX_MISSING_PUBLIC_RETURN_TYPES = 497


def _is_overload(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for decorator in node.decorator_list:
        if isinstance(decorator, ast.Name) and decorator.id == "overload":
            return True
        if isinstance(decorator, ast.Attribute) and decorator.attr == "overload":
            return True
    return False


def _collect_missing_in_scope(
    container: ast.Module | ast.ClassDef,
    rel_path: Path,
    prefix: str = "",
) -> list[str]:
    missing: list[str] = []
    for node in container.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if not node.name.startswith("_") and not _is_overload(node) and node.returns is None:
                missing.append(f"{rel_path}:{node.lineno} {prefix}{node.name}")
        elif isinstance(node, ast.ClassDef):
            missing.extend(_collect_missing_in_scope(node, rel_path, prefix=f"{prefix}{node.name}."))
    return missing


def _collect_missing_for_file(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    return _collect_missing_in_scope(tree, path.relative_to(REPO_ROOT))


def test_core_engine_modules_have_zero_missing_public_return_types() -> None:
    """model.py, generation.py, and kv_cache.py must have 0 public functions/methods missing return annotations."""
    violations: list[str] = []
    for rel in CORE_ENGINE_MODULES:
        path = REPO_ROOT / rel
        assert path.is_file(), f"Expected core engine module at {path}"
        violations.extend(_collect_missing_for_file(path))

    assert violations == [], f"Missing public return type annotations in core engine modules: {violations}"


def test_src_python_missing_public_return_types_ratchet() -> None:
    """Total public functions/methods missing return type annotations across src/python/ must not exceed ratchet."""
    py_files = sorted(SRC_PYTHON.rglob("*.py"))
    assert py_files, f"Expected Python files under {SRC_PYTHON}"

    missing: list[str] = []
    for path in py_files:
        missing.extend(_collect_missing_for_file(path))

    assert len(missing) <= MAX_MISSING_PUBLIC_RETURN_TYPES, (
        f"Public functions/methods missing return type annotations regressed: "
        f"{len(missing)} > {MAX_MISSING_PUBLIC_RETURN_TYPES} (first 20: {missing[:20]})"
    )
