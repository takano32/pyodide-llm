"""Unit tests for T2986: Python 3.14+ / PEP 649 / PEP 765 compatibility audit
across all Python modules under src/python/ and scripts/."""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
AUDIT_DIRS = (ROOT / "src" / "python", ROOT / "scripts")

# Stdlib modules removed in Python 3.12-3.14 (PEP 594 + distutils/imp/pkg_resources).
REMOVED_OR_DEPRECATED_STDLIB: frozenset[str] = frozenset(
    {
        "aifc",
        "audioop",
        "cgi",
        "cgitb",
        "chunk",
        "crypt",
        "distutils",
        "imghdr",
        "imp",
        "mailcap",
        "msilib",
        "nis",
        "nntplib",
        "ossaudiodev",
        "pipes",
        "pkg_resources",
        "sndhdr",
        "spwd",
        "sunau",
        "telnetlib",
        "uu",
        "xdrlib",
    }
)

_ANNOTATION_MUTATOR_METHODS: frozenset[str] = frozenset(
    {"clear", "pop", "popitem", "setdefault", "update"}
)


def _iter_repo_python_files() -> list[Path]:
    files: list[Path] = []
    for base in AUDIT_DIRS:
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            files.append(path)
    return files


def _find_finally_control_flow_jumps(
    stmts: list[ast.stmt],
    *,
    in_loop: bool = False,
) -> list[tuple[int, str]]:
    """Detect return/break/continue exiting a finally block (PEP 765 SyntaxWarning in 3.14+)."""
    hits: list[tuple[int, str]] = []
    for stmt in stmts:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(stmt, ast.Return):
            hits.append((stmt.lineno, "return"))
            continue
        if isinstance(stmt, (ast.Break, ast.Continue)):
            if not in_loop:
                hits.append((stmt.lineno, type(stmt).__name__.lower()))
            continue
        if isinstance(stmt, (ast.For, ast.AsyncFor, ast.While)):
            hits.extend(_find_finally_control_flow_jumps(stmt.body, in_loop=True))
            hits.extend(_find_finally_control_flow_jumps(stmt.orelse, in_loop=in_loop))
            continue
        for child in ast.iter_child_nodes(stmt):
            if isinstance(child, ast.stmt):
                hits.extend(_find_finally_control_flow_jumps([child], in_loop=in_loop))
    return hits


def test_all_python_modules_parse_and_compile_cleanly() -> None:
    py_files = _iter_repo_python_files()
    assert len(py_files) >= 150, f"Expected >= 150 Python files under src/python and scripts, found {len(py_files)}"

    failures: list[str] = []
    for path in py_files:
        rel = path.relative_to(ROOT).as_posix()
        source = path.read_text(encoding="utf-8")
        try:
            tree = ast.parse(source, filename=rel)
            compile(tree, rel, "exec")
        except (SyntaxError, ValueError) as exc:
            failures.append(f"{rel}: {exc}")

    assert failures == [], f"Python AST/compile failures: {failures}"


def test_zero_removed_or_deprecated_stdlib_imports() -> None:
    violations: list[str] = []
    for path in _iter_repo_python_files():
        rel = path.relative_to(ROOT).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top in REMOVED_OR_DEPRECATED_STDLIB:
                        violations.append(f"{rel}:{node.lineno}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                if top in REMOVED_OR_DEPRECATED_STDLIB:
                    violations.append(f"{rel}:{node.lineno}: from {node.module} import ...")

    assert violations == [], f"Removed/deprecated stdlib imports found: {violations}"


def test_zero_pep765_finally_jumps_and_zero_bare_excepts() -> None:
    finally_violations: list[str] = []
    bare_except_violations: list[str] = []

    try_node_types: tuple[type[ast.AST], ...] = (
        (ast.Try, ast.TryStar) if hasattr(ast, "TryStar") else (ast.Try,)
    )

    for path in _iter_repo_python_files():
        rel = path.relative_to(ROOT).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler) and node.type is None:
                bare_except_violations.append(f"{rel}:{node.lineno}: bare except:")
            elif isinstance(node, try_node_types):
                finalbody = getattr(node, "finalbody", [])
                for lineno, kind in _find_finally_control_flow_jumps(finalbody):
                    finally_violations.append(f"{rel}:{lineno}: {kind} inside finally")

    assert finally_violations == [], f"PEP 765 finally control-flow hazards found: {finally_violations}"
    assert bare_except_violations == [], f"Bare except clauses found: {bare_except_violations}"


def test_zero_direct_annotations_dict_mutations_for_pep649() -> None:
    mutations: list[str] = []
    direct_reads: list[str] = []

    for path in _iter_repo_python_files():
        rel = path.relative_to(ROOT).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == "__annotations__":
                if isinstance(node.ctx, (ast.Store, ast.Del)):
                    mutations.append(f"{rel}:{node.lineno}: direct __annotations__ {type(node.ctx).__name__}")
                else:
                    direct_reads.append(f"{rel}:{node.lineno}: direct __annotations__ read")
            elif isinstance(node, ast.Subscript):
                if (
                    isinstance(node.value, ast.Attribute)
                    and node.value.attr == "__annotations__"
                    and isinstance(node.ctx, (ast.Store, ast.Del))
                ):
                    mutations.append(f"{rel}:{node.lineno}: __annotations__[...] {type(node.ctx).__name__}")
            elif isinstance(node, ast.Call):
                if (
                    isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Attribute)
                    and node.func.value.attr == "__annotations__"
                    and node.func.attr in _ANNOTATION_MUTATOR_METHODS
                ):
                    mutations.append(f"{rel}:{node.lineno}: __annotations__.{node.func.attr}()")

    assert mutations == [], f"Direct __annotations__ dict mutations incompatible with PEP 649: {mutations}"
    assert direct_reads == [], (
        f"Direct __annotations__ reads should use typing.get_type_hints() / annotationlib: {direct_reads}"
    )


def test_future_annotations_adoption_and_valid_syntax() -> None:
    py_files = _iter_repo_python_files()
    future_ann_files = 0
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=path.name)
        for node in tree.body:
            if (
                isinstance(node, ast.ImportFrom)
                and node.module == "__future__"
                and any(alias.name == "annotations" for alias in node.names)
            ):
                future_ann_files += 1
                break

    # Majority of repository modules already use PEP 563 postponed annotations cleanly.
    assert future_ann_files >= 140, (
        f"Expected >= 140 modules with `from __future__ import annotations`, found {future_ann_files}/{len(py_files)}"
    )
