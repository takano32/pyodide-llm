"""T3159.2.2: AST import-graph acyclicity (Tarjan SCC) & fresh-order runtime import smoke tests for `src/python/`."""
from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PYTHON_SRC = ROOT / "src" / "python"

INVOLVED_MODULES: tuple[str, ...] = (
    "convert.superblocks",
    "engine.dtypes",
    "engine.audio_projectors",
    "engine.tts",
    "engine.grammar",
    "engine.grammar_mask",
    "engine.layout_defs",
    "engine.layouts",
)


def _module_name(path: Path) -> str:
    rel = path.relative_to(PYTHON_SRC).with_suffix("")
    parts = list(rel.parts)
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _is_type_checking_if(node: ast.If) -> bool:
    test = node.test
    if isinstance(test, ast.Name) and test.id == "TYPE_CHECKING":
        return True
    return isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"


def _resolve_import(
    cur_mod: str,
    is_pkg: bool,
    module: str | None,
    level: int,
    all_mods: set[str],
) -> list[str]:
    if level > 0:
        parts = cur_mod.split(".") if cur_mod else []
        base = parts if is_pkg else parts[:-1]
        up = level - 1
        if up > len(base):
            return []
        prefix = base[: len(base) - up]
        cand = ".".join([*prefix, *module.split(".")]) if module else ".".join(prefix)
        return [cand] if cand in all_mods else []
    if not module:
        return []
    if module in all_mods:
        return [module]
    if module.startswith("src.python."):
        stripped = module[len("src.python.") :]
        if stripped in all_mods:
            return [stripped]
    return []


def _collect_import_graph(
    *,
    include_type_checking: bool = False,
    include_local: bool = False,
) -> dict[str, set[str]]:
    py_files = sorted(PYTHON_SRC.rglob("*.py"))
    mod_to_path = {_module_name(p): p for p in py_files}
    all_mods = set(mod_to_path)
    graph: dict[str, set[str]] = {m: set() for m in all_mods}

    for cur_mod, path in mod_to_path.items():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        is_pkg = path.name == "__init__.py"
        deps = graph[cur_mod]

        def visit_stmts(stmts: list[ast.stmt], *, _mod: str = cur_mod, _pkg: bool = is_pkg, _deps: set[str] = deps) -> None:
            for stmt in stmts:
                if isinstance(stmt, ast.Import):
                    for alias in stmt.names:
                        for tgt in _resolve_import(_mod, _pkg, alias.name, 0, all_mods):
                            if tgt != _mod:
                                _deps.add(tgt)
                elif isinstance(stmt, ast.ImportFrom):
                    for tgt in _resolve_import(_mod, _pkg, stmt.module, stmt.level, all_mods):
                        if tgt != _mod:
                            _deps.add(tgt)
                    for alias in stmt.names:
                        if alias.name != "*":
                            sub = f"{stmt.module}.{alias.name}" if stmt.module else alias.name
                            for tgt in _resolve_import(_mod, _pkg, sub, stmt.level, all_mods):
                                if tgt != _mod:
                                    _deps.add(tgt)
                elif isinstance(stmt, ast.If):
                    if include_type_checking or not _is_type_checking_if(stmt):
                        visit_stmts(stmt.body, _mod=_mod, _pkg=_pkg, _deps=_deps)
                    visit_stmts(stmt.orelse, _mod=_mod, _pkg=_pkg, _deps=_deps)
                elif isinstance(stmt, (ast.Try, ast.TryStar)):
                    visit_stmts(stmt.body, _mod=_mod, _pkg=_pkg, _deps=_deps)
                    for handler in stmt.handlers:
                        visit_stmts(handler.body, _mod=_mod, _pkg=_pkg, _deps=_deps)
                    visit_stmts(stmt.orelse, _mod=_mod, _pkg=_pkg, _deps=_deps)
                    visit_stmts(stmt.finalbody, _mod=_mod, _pkg=_pkg, _deps=_deps)
                elif isinstance(stmt, (ast.With, ast.AsyncWith, ast.For, ast.AsyncFor, ast.While)):
                    visit_stmts(stmt.body, _mod=_mod, _pkg=_pkg, _deps=_deps)
                    if hasattr(stmt, "orelse"):
                        visit_stmts(stmt.orelse, _mod=_mod, _pkg=_pkg, _deps=_deps)
                elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    if include_local:
                        visit_stmts(stmt.body, _mod=_mod, _pkg=_pkg, _deps=_deps)

        visit_stmts(tree.body)
    return graph


def _tarjan_sccs(graph: dict[str, set[str]]) -> list[list[str]]:
    """Return all strongly connected components of size >= 2 using Tarjan's algorithm."""
    index = 0
    stack: list[str] = []
    on_stack: set[str] = set()
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    sccs: list[list[str]] = []

    def strongconnect(v: str) -> None:
        nonlocal index
        indices[v] = lowlink[v] = index
        index += 1
        stack.append(v)
        on_stack.add(v)

        for w in sorted(graph.get(v, ())):
            if w not in indices:
                strongconnect(w)
                lowlink[v] = min(lowlink[v], lowlink[w])
            elif w in on_stack:
                lowlink[v] = min(lowlink[v], indices[w])

        if lowlink[v] == indices[v]:
            scc: list[str] = []
            while True:
                w = stack.pop()
                on_stack.remove(w)
                scc.append(w)
                if w == v:
                    break
            if len(scc) >= 2:
                sccs.append(sorted(scc))

    for node in sorted(graph):
        if node not in indices:
            strongconnect(node)
    return sccs


def test_no_top_level_circular_imports_in_src_python() -> None:
    """AST Tarjan SCC guard: 0 strongly connected components of size >= 2 (excluding TYPE_CHECKING)."""
    graph = _collect_import_graph(include_type_checking=False, include_local=False)
    assert len(graph) >= 100
    sccs = _tarjan_sccs(graph)
    assert sccs == [], f"Top-level circular imports detected in src/python/: {sccs}"


def test_no_runtime_or_type_checking_circular_imports_in_src_python() -> None:
    """AST Tarjan SCC guard across all runtime (including function-local) and TYPE_CHECKING imports."""
    runtime_sccs = _tarjan_sccs(_collect_import_graph(include_type_checking=False, include_local=True))
    assert runtime_sccs == [], f"Runtime (incl. local) circular imports detected in src/python/: {runtime_sccs}"

    tc_sccs = _tarjan_sccs(_collect_import_graph(include_type_checking=True, include_local=False))
    assert tc_sccs == [], f"Top-level (incl. TYPE_CHECKING) circular imports detected in src/python/: {tc_sccs}"


def test_involved_modules_fresh_order_runtime_import_smoke() -> None:
    """Every one of the 8 modules must import cleanly first in a fresh Python interpreter."""
    env = {**os.environ, "PYTHONPATH": str(PYTHON_SRC)}
    all_imports = "; ".join(f"import {mod}" for mod in INVOLVED_MODULES)
    for first in INVOLVED_MODULES:
        script = f"import {first}; {all_imports}"
        proc = subprocess.run(
            [sys.executable, "-c", script],
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"Fresh import starting with {first!r} failed:\n{proc.stderr}"
