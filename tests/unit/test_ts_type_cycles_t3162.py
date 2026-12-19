"""TypeScript type-only and value-level circular import cycle ratchet (T3162.2.1).

Pure in-process lexer / Tarjan-SCC ratchet (zero subprocess calls) over
`src/**/*.{ts,tsx}` (excluding `src/runtime/built/**` and
`src/runtime/shaders/wgsl-bundle.ts`):
- Value-level import graph must have 0 Tarjan SCC cycles.
- Full import graph (including `import type` and `export type`) must stay at or
  below the ratcheted ceiling of 0 Tarjan SCC cycles and 0 mutual 2-cycle pairs.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TS_SRC = ROOT / "src"

_TS_EXCLUDED_PREFIXES = ("src/runtime/built/",)
_TS_EXCLUDED_FILES = frozenset({"src/runtime/shaders/wgsl-bundle.ts"})

# Exact measured baselines after T3162.2.1 cycle-breaking (down from 6 SCCs / 27 pairs).
TS_MAX_TYPE_CYCLE_SCCS = 0
TS_MAX_TYPE_CYCLE_PAIRS = 0

_COMMENT_OR_STR_RE = re.compile(
    r"""(?:"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|`(?:\\.|[^`\\])*`)|//[^\n]*|/\*[\s\S]*?\*/"""
)
_IMPORT_FROM_RE = re.compile(
    r"""(?:^|[;\n])[ \t]*(import|export)[ \t]+(type\b)?([^;'"=()]*(?:\{[^}]*\}[^;'"=()]*)?)\bfrom[ \t]*['"](\.[^'"]+)['"]""",
    re.MULTILINE,
)
_SIDE_EFFECT_IMPORT_RE = re.compile(
    r"""(?:^|[;\n])[ \t]*import[ \t]+['"](\.[^'"]+)['"]""",
    re.MULTILINE,
)


def _iter_ts_files() -> list[Path]:
    files: list[Path] = []
    for path in sorted(TS_SRC.rglob("*")):
        if not path.is_file() or path.suffix not in (".ts", ".tsx"):
            continue
        rel = path.relative_to(ROOT).as_posix()
        if rel in _TS_EXCLUDED_FILES or any(rel.startswith(prefix) for prefix in _TS_EXCLUDED_PREFIXES):
            continue
        files.append(path)
    return files


def _strip_ts_comments(code: str) -> str:
    def _repl(match: re.Match[str]) -> str:
        text = match.group(0)
        if text.startswith(("//", "/*")):
            return "\n" * text.count("\n")
        return text

    return _COMMENT_OR_STR_RE.sub(_repl, code)


def _is_type_only_clause(clause: str) -> bool:
    stripped = clause.strip()
    if not stripped:
        return False
    if stripped.startswith("{") and stripped.endswith("}"):
        inner = stripped[1:-1].strip()
        if not inner:
            return True
        specifiers = [part.strip() for part in inner.split(",") if part.strip()]
        return all(re.match(r"^type\s+", spec) is not None for spec in specifiers)
    return False


def _resolve_ts_import(src: Path, spec: str) -> Path | None:
    base = (src.parent / spec).resolve()
    if base.is_file():
        return base
    if spec.endswith(".js"):
        stem = (src.parent / spec[:-3]).resolve()
        for ext in (".ts", ".tsx"):
            cand = Path(f"{stem}{ext}")
            if cand.is_file():
                return cand
    for ext in (".ts", ".tsx", ".js"):
        cand = Path(f"{base}{ext}")
        if cand.is_file():
            return cand
    for idx in ("index.ts", "index.tsx", "index.js"):
        cand = base / idx
        if cand.is_file():
            return cand
    return None


def _build_ts_import_graphs(files: list[Path]) -> tuple[dict[Path, set[Path]], dict[Path, set[Path]]]:
    resolved_files = [f.resolve() for f in files]
    file_set = set(resolved_files)
    all_graph: dict[Path, set[Path]] = {f: set() for f in resolved_files}
    val_graph: dict[Path, set[Path]] = {f: set() for f in resolved_files}

    for f in resolved_files:
        clean = _strip_ts_comments(f.read_text(encoding="utf-8", errors="replace"))
        for match in _IMPORT_FROM_RE.finditer(clean):
            type_kw, clause, spec = match.group(2), match.group(3), match.group(4)
            is_type = type_kw is not None or _is_type_only_clause(clause)
            target = _resolve_ts_import(f, spec)
            if target is not None and target in file_set:
                all_graph[f].add(target)
                if not is_type:
                    val_graph[f].add(target)
        for match in _SIDE_EFFECT_IMPORT_RE.finditer(clean):
            target = _resolve_ts_import(f, match.group(1))
            if target is not None and target in file_set:
                all_graph[f].add(target)
                val_graph[f].add(target)

    return all_graph, val_graph


def _tarjan_sccs(graph: dict[Path, set[Path]]) -> list[list[str]]:
    index = 0
    indices: dict[Path, int] = {}
    lowlink: dict[Path, int] = {}
    stack: list[Path] = []
    on_stack: set[Path] = set()
    sccs: list[list[str]] = []

    def strongconnect(node: Path) -> None:
        nonlocal index
        indices[node] = lowlink[node] = index
        index += 1
        stack.append(node)
        on_stack.add(node)
        for nxt in sorted(graph[node]):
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
            if len(comp) >= 2:
                sccs.append(sorted(p.relative_to(ROOT).as_posix() for p in comp))

    for node in sorted(graph):
        if node not in indices:
            strongconnect(node)

    return sorted(sccs)


def _mutual_pairs(graph: dict[Path, set[Path]]) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for a in sorted(graph):
        pairs.extend(
            (a.relative_to(ROOT).as_posix(), b.relative_to(ROOT).as_posix())
            for b in sorted(graph[a])
            if a < b and a in graph[b]
        )
    return pairs


def test_ts_value_import_cycles_remain_zero() -> None:
    """Value-level TS import graph across src/**/*.{ts,tsx} must have 0 Tarjan SCC cycles."""
    _, val_graph = _build_ts_import_graphs(_iter_ts_files())
    sccs = _tarjan_sccs(val_graph)
    assert sccs == [], f"Value-level TypeScript import cycles detected ({len(sccs)}): {sccs}"


def test_ts_type_only_import_cycles_ratchet() -> None:
    """Full TS import graph (including type-only imports) must not exceed the T3162.2.1 ceiling."""
    all_graph, _ = _build_ts_import_graphs(_iter_ts_files())
    sccs = _tarjan_sccs(all_graph)
    pairs = _mutual_pairs(all_graph)

    assert len(sccs) <= TS_MAX_TYPE_CYCLE_SCCS, (
        f"TypeScript import SCC cycles (incl. type-only) grew above {TS_MAX_TYPE_CYCLE_SCCS} "
        f"to {len(sccs)}: {sccs}"
    )
    assert len(pairs) <= TS_MAX_TYPE_CYCLE_PAIRS, (
        f"TypeScript mutual 2-cycle import pairs (incl. type-only) grew above {TS_MAX_TYPE_CYCLE_PAIRS} "
        f"to {len(pairs)}: {pairs}"
    )
