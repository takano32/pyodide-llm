"""T1201: Static AST import-graph acyclicity & order-independent import regression tests for `src/python/engine/`."""
from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ENGINE_DIR = ROOT / "src" / "python" / "engine"


def _top_level_engine_edges() -> dict[str, list[str]]:
    edges: dict[str, list[str]] = {}
    for py in sorted(ENGINE_DIR.glob("*.py")):
        mod = py.stem
        tree = ast.parse(py.read_text("utf-8"), filename=str(py))
        deps: set[str] = set()
        for node in tree.body:
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("engine."):
                deps.add(node.module.split(".")[1])
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("engine."):
                        deps.add(alias.name.split(".")[1])
        edges[mod] = sorted(deps)
    return edges


def test_engine_top_level_import_graph_is_acyclic() -> None:
    """Every module in `src/python/engine/` must form a strict DAG at top-level import time."""
    edges = _top_level_engine_edges()
    assert len(edges) >= 90

    cycles: list[list[str]] = []
    visited: set[str] = set()
    stack: list[str] = []
    in_stack: set[str] = set()

    def dfs(u: str) -> None:
        visited.add(u)
        stack.append(u)
        in_stack.add(u)
        for v in edges.get(u, []):
            if v not in visited:
                dfs(v)
            elif v in in_stack:
                idx = stack.index(v)
                cycles.append([*stack[idx:], v])
        stack.pop()
        in_stack.remove(u)

    for mod in edges:
        if mod not in visited:
            dfs(mod)

    assert cycles == [], f"Circular top-level imports detected in src/python/engine/: {cycles}"


def test_layout_layers_model_import_order_independence() -> None:
    """Importing layout_defs, layouts, layout_core, layout, layers, or model first must never raise ImportError."""
    for entry in (
        "engine.layout_defs",
        "engine.layouts",
        "engine.layout_core",
        "engine.layout",
        "engine.layers",
        "engine.model",
    ):
        proc = subprocess.run(
            [sys.executable, "-c", f"import {entry}; import engine.model"],
            cwd=str(ROOT),
            env={"PYTHONPATH": str(ROOT / "src" / "python")},
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"Importing {entry} first failed:\n{proc.stderr}"
