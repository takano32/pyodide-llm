"""T2988: Whole-codebase Python module AST validity & zero-circular-import gate."""
from __future__ import annotations

import ast
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PY_ROOT = ROOT / "src" / "python"


def test_all_python_modules_parse_cleanly_and_have_zero_top_level_cycles() -> None:
    py_files = sorted(p for p in PY_ROOT.rglob("*.py") if "__pycache__" not in p.parts)
    assert len(py_files) >= 140

    mods: dict[str, Path] = {}
    for p in py_files:
        rel = p.relative_to(PY_ROOT).with_suffix("")
        parts = list(rel.parts)
        if parts[-1] == "__init__":
            parts = parts[:-1]
        mods[".".join(parts)] = p

    graph: dict[str, set[str]] = defaultdict(set)
    for name, p in mods.items():
        tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name in mods:
                        graph[name].add(alias.name)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                if node.module in mods:
                    graph[name].add(node.module)

    state: dict[str, int] = {}
    cycles: list[list[str]] = []

    def dfs(u: str, stack: list[str]) -> None:
        state[u] = 1
        stack.append(u)
        for v in sorted(graph.get(u, ())):
            if state.get(v, 0) == 1:
                idx = stack.index(v)
                cycles.append([*stack[idx:], v])
            elif state.get(v, 0) == 0:
                dfs(v, stack)
        stack.pop()
        state[u] = 2

    for m in sorted(mods):
        if state.get(m, 0) == 0:
            dfs(m, [])

    assert cycles == [], f"Circular imports detected: {cycles}"
