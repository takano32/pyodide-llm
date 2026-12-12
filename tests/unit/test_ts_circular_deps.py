"""TypeScript module circular-dependency gate for src/page/ and src/runtime/ (T1428)."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

VALUE_IMPORT_RE = re.compile(
    r"""(?:^|\n)\s*(?:import|export)\s+(?!type\b)(?:[^'"]*?\s+from\s+)?['"](\.[^'"]+)['"]"""
)
ALL_IMPORT_RE = re.compile(
    r"""(?:^|\n)\s*(?:import|export)\s+(?:type\s+)?(?:[^'"]*?\s+from\s+)?['"](\.[^'"]+)['"]"""
)


def _resolve_import(src: Path, spec: str) -> Path | None:
    base = (src.parent / spec).resolve()
    if base.is_file():
        return base
    for ext in (".ts", ".tsx", ".js"):
        cand = Path(f"{base}{ext}")
        if cand.is_file():
            return cand
    return None


def find_ts_cycles(roots: list[Path], *, include_type_only: bool = False, base_root: Path = ROOT) -> list[list[str]]:
    """Return sorted strongly-connected components representing circular TS imports."""
    pattern = ALL_IMPORT_RE if include_type_only else VALUE_IMPORT_RE
    files = sorted(
        p.resolve()
        for r in roots
        if r.exists()
        for p in r.rglob("*")
        if p.is_file() and p.suffix in (".ts", ".tsx") and "built" not in p.parts
    )
    file_set = set(files)
    graph: dict[Path, list[Path]] = {f: [] for f in files}
    for f in files:
        text = f.read_text(encoding="utf-8", errors="replace")
        for spec in pattern.findall(text):
            target = _resolve_import(f, spec)
            if target is not None and target in file_set:
                graph[f].append(target)

    index = 0
    indices: dict[Path, int] = {}
    lowlink: dict[Path, int] = {}
    stack: list[Path] = []
    on_stack: set[Path] = set()
    cycles: list[list[str]] = []
    resolved_base = base_root.resolve()

    def strongconnect(node: Path) -> None:
        nonlocal index
        indices[node] = lowlink[node] = index
        index += 1
        stack.append(node)
        on_stack.add(node)
        for nxt in graph[node]:
            if nxt not in indices:
                strongconnect(nxt)
                lowlink[node] = min(lowlink[node], lowlink[nxt])
            elif nxt in on_stack:
                lowlink[node] = min(lowlink[node], indices[nxt])
        if lowlink[node] == indices[node]:
            comp: list[Path] = []
            while True:
                w = stack.pop()
                on_stack.remove(w)
                comp.append(w)
                if w == node:
                    break
            if len(comp) > 1 or (len(comp) == 1 and comp[0] in graph[comp[0]]):
                cycles.append(sorted(p.relative_to(resolved_base).as_posix() for p in comp))

    for f in files:
        if f not in indices:
            strongconnect(f)
    return sorted(cycles)


def test_no_runtime_circular_dependencies_in_page_and_runtime() -> None:
    cycles = find_ts_cycles(
        [ROOT / "src" / "page", ROOT / "src" / "runtime", ROOT / "src" / "models"],
        include_type_only=False,
    )
    assert cycles == [], f"Runtime circular TypeScript imports detected: {cycles}"


def test_no_type_or_value_cycles_in_src_page() -> None:
    cycles = find_ts_cycles([ROOT / "src" / "page"], include_type_only=True)
    assert cycles == [], f"Circular imports (including type-only) detected in src/page/: {cycles}"


def test_cycle_detector_catches_value_cycles_and_ignores_type_only(tmp_path: Path) -> None:
    (tmp_path / "a.ts").write_text('import { b } from "./b.ts";\nexport const a = b;\n', encoding="utf-8")
    (tmp_path / "b.ts").write_text('import { a } from "./a.ts";\nexport const b = a;\n', encoding="utf-8")
    assert find_ts_cycles([tmp_path], include_type_only=False, base_root=tmp_path) == [["a.ts", "b.ts"]]

    (tmp_path / "b.ts").write_text('import type { A } from "./a.ts";\nexport const b = 1;\n', encoding="utf-8")
    assert find_ts_cycles([tmp_path], include_type_only=False, base_root=tmp_path) == []
    assert find_ts_cycles([tmp_path], include_type_only=True, base_root=tmp_path) == [["a.ts", "b.ts"]]
