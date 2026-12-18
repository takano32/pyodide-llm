"""tests/unit/test_python_ts_boundary_audit_t2697.py (T2697): Audit test_python_ts_boundary.py file-count tracking, exclusion rules, and non-staleness."""

from __future__ import annotations

import re
from pathlib import Path

import tests.unit.test_python_ts_boundary as boundary

ROOT = boundary.ROOT
BOUNDARY_DOC = boundary.BOUNDARY_DOC

GUARDED_ROOTS: tuple[Path, ...] = (
    ROOT / "src" / "runtime",
    ROOT / "src" / "models",
    ROOT / "src" / "page",
    ROOT / "scripts",
)


def _scan_guarded_ts() -> tuple[list[str], list[str]]:
    included: list[str] = []
    excluded_built: list[str] = []
    for base in GUARDED_ROOTS:
        for path in sorted(base.rglob("*")):
            if not path.is_file() or path.suffix not in (".ts", ".tsx"):
                continue
            rel = path.relative_to(ROOT).as_posix()
            if "built" in path.parts:
                excluded_built.append(rel)
            else:
                included.append(rel)
    return included, excluded_built


def test_guarded_roots_exist_and_are_non_empty() -> None:
    for base in GUARDED_ROOTS:
        assert base.is_dir(), f"Guarded root missing: {base}"
        ts_files = [
            p
            for p in base.rglob("*")
            if p.is_file() and p.suffix in (".ts", ".tsx") and "built" not in p.parts
        ]
        if base.name == "scripts":
            assert len(ts_files) == 0, f"scripts/ must have zero TS files after T3136.1.1: {ts_files}"
        else:
            assert len(ts_files) > 0, f"Guarded root has no tracked TS/TSX files: {base}"


def test_built_exclusion_is_strictly_scoped_to_generated_runtime_built() -> None:
    _, excluded_built = _scan_guarded_ts()
    assert len(excluded_built) > 0, "Expected generated TS files under src/runtime/built/"
    for rel in excluded_built:
        assert rel.startswith("src/runtime/built/"), (
            f"'built' exclusion unexpectedly matched non-generated path: {rel}"
        )

    documented = boundary._documented_ts_paths()
    overlap = sorted(set(excluded_built) & documented)
    assert overlap == [], f"Generated src/runtime/built/ files should not be listed in boundary doc: {overlap}"


def test_documented_boundary_table_has_no_duplicates_or_stale_paths() -> None:
    text = BOUNDARY_DOC.read_text(encoding="utf-8")
    all_rows = re.findall(r"^\|\s*`([^`]+\.tsx?)`\s*\|", text, re.MULTILINE)
    assert len(all_rows) > 0

    seen: set[str] = set()
    duplicates: list[str] = []
    for rel in all_rows:
        if rel in seen:
            duplicates.append(rel)
        seen.add(rel)
    assert duplicates == [], f"Duplicate TS/TSX entries in python-ts-boundary.md: {duplicates}"

    stale = sorted(rel for rel in seen if not (ROOT / rel).is_file())
    assert stale == [], f"Stale/phantom TS/TSX entries in python-ts-boundary.md: {stale}"

    summary_match = re.search(r"^\|\s*\*\*合計\*\*\s*\|\s*\*\*(\d+)\*\*\s*\|", text, re.MULTILINE)
    assert summary_match is not None
    assert int(summary_match.group(1)) == len(seen) == len(all_rows)


def test_python_and_ts_boundary_counts_are_non_empty_and_synchronized() -> None:
    included_ts, _ = _scan_guarded_ts()
    documented = boundary._documented_ts_paths()

    assert len(included_ts) > 100
    assert set(included_ts).issubset(documented)

    py_engine_files = sorted((ROOT / "src" / "python").rglob("*.py"))
    py_script_files = sorted((ROOT / "scripts").rglob("*.py"))
    assert len(py_engine_files) >= 100, f"Unexpectedly few Python engine modules: {len(py_engine_files)}"
    assert len(py_script_files) >= 20, f"Unexpectedly few Python scripts: {len(py_script_files)}"


def test_recommend_layer_and_error_formatter_invariants() -> None:
    cases = [
        ("scripts/demo.ts", "Layer 1"),
        ("src/models/demo.ts", "Layer 1"),
        ("src/runtime/worker/demo.ts", "Layer 2"),
        ("src/page/demo.ts", "Layer 2"),
        ("src/page/components/Demo.tsx", "Layer 3"),
        ("src/runtime/gpu/demo.ts", "Layer 3"),
        ("src/runtime/sw.ts", "Layer 3"),
        ("other/unclassified.ts", "Layer 2"),
    ]
    for posix_path, expected_prefix in cases:
        layer, reason = boundary.recommend_layer(posix_path)
        assert layer.startswith(expected_prefix), f"{posix_path} -> {layer}"
        assert reason.strip() != ""
        # Windows separator normalization must produce identical recommendations
        win_path = posix_path.replace("/", "\\")
        assert boundary.recommend_layer(win_path) == (layer, reason)

    formatted = boundary.format_undocumented_error(["scripts/a.ts", "src/page/B.tsx"])
    assert "scripts/a.ts" in formatted
    assert "src/page/B.tsx" in formatted
    assert "| `scripts/a.ts` |" in formatted
    assert "| `src/page/B.tsx` |" in formatted
def test_summary_table_totals_match_detail_rows() -> None:
    text = BOUNDARY_DOC.read_text(encoding="utf-8")
    detail_rows = re.findall(
        r"^\|\s*`([^`]+\.tsx?)`\s*\|\s*(\d+)\s*\|\s*([^|]+?)\s*\|",
        text,
        re.MULTILINE,
    )
    assert len(detail_rows) > 0

    by_layer: dict[str, tuple[int, int]] = {}
    for _, lines_s, layer in detail_rows:
        fc, lc = by_layer.get(layer, (0, 0))
        by_layer[layer] = (fc + 1, lc + int(lines_s))

    summary_rows = re.findall(
        r"^\|\s*([^|*]+?)\s*\|\s*(\d+)\s*\|\s*([\d,]+)\s*\|\s*$",
        text,
        re.MULTILINE,
    )
    matched = 0
    for layer, fc_s, lc_s in summary_rows:
        if layer not in by_layer:
            continue
        expected_fc, expected_lc = by_layer[layer]
        assert int(fc_s) == expected_fc, f"File count mismatch for {layer}: {fc_s} != {expected_fc}"
        assert int(lc_s.replace(",", "")) == expected_lc, (
            f"Line count mismatch for {layer}: {lc_s} != {expected_lc:,}"
        )
        matched += 1
    assert matched == len(by_layer), f"Only matched {matched}/{len(by_layer)} summary layers"

    tot_match = re.search(
        r"^\|\s*\*\*合計\*\*\s*\|\s*\*\*(\d+)\*\*\s*\|\s*\*\*([\d,]+)\*\*\s*\|",
        text,
        re.MULTILINE,
    )
    assert tot_match is not None
    assert int(tot_match.group(1)) == len(detail_rows)
    assert int(tot_match.group(2).replace(",", "")) == sum(int(n) for _, n, _ in detail_rows)
