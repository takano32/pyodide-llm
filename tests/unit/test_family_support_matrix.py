"""Contract tests for `docs/notes/family-support-matrix.md` (T3123)."""

from __future__ import annotations

import re
from pathlib import Path

from convert.families import FAMILIES, GGUF_DELEGATES
from engine.layout import LAYOUTS

ROOT = Path(__file__).resolve().parents[2]
MATRIX_DOC = ROOT / "docs" / "notes" / "family-support-matrix.md"

_ROW_RE = re.compile(r"^\|\s*`([^`]+)`\s*\|(.+)\|\s*$")


def _parse_matrix_rows() -> list[tuple[str, list[str]]]:
    assert MATRIX_DOC.is_file(), f"missing matrix doc: {MATRIX_DOC}"
    text = MATRIX_DOC.read_text(encoding="utf-8")
    rows: list[tuple[str, list[str]]] = []
    for line in text.splitlines():
        match = _ROW_RE.match(line.strip())
        if not match:
            continue
        family = match.group(1).strip()
        rest_cells = [cell.strip() for cell in match.group(2).split("|")]
        rows.append((family, rest_cells))
    return rows


def test_family_support_matrix_matches_families_keys_one_to_one() -> None:
    rows = _parse_matrix_rows()
    documented = [name for name, _ in rows]
    expected = set(FAMILIES.keys())

    assert len(documented) == len(set(documented)), (
        f"duplicate entries in {MATRIX_DOC.name}: "
        f"{sorted(n for n in set(documented) if documented.count(n) > 1)}"
    )

    missing = sorted(expected - set(documented))
    stale = sorted(set(documented) - expected)
    assert not missing, f"FAMILIES keys missing from {MATRIX_DOC.name}: {missing}"
    assert not stale, f"stale entries in {MATRIX_DOC.name} not in FAMILIES: {stale}"
    assert set(documented) == expected


def test_family_support_matrix_columns_match_registry() -> None:
    rows = _parse_matrix_rows()
    assert rows, f"no rows parsed from {MATRIX_DOC}"

    for key, rest_cells in rows:
        # Columns after family: title, safetensors, gguf, layout, notes
        assert len(rest_cells) == 5, (
            f"row for {key!r} expected 5 columns after family, got {len(rest_cells)}: {rest_cells!r}"
        )
        title, safetensors, gguf, layout, notes = rest_cells
        fam = FAMILIES[key]

        assert title == fam.title, f"row for {key!r} title mismatch: {title!r} != {fam.title!r}"
        expected_st = "yes (renamed)" if fam.renamed else "yes"
        assert safetensors == expected_st, (
            f"row for {key!r} safetensors mismatch: {safetensors!r} != {expected_st!r}"
        )

        if fam.gguf:
            expected_gguf = f"direct (`{fam.gguf}`)"
        elif key in GGUF_DELEGATES:
            expected_gguf = f"delegated (`{GGUF_DELEGATES[key]}`)"
        else:
            expected_gguf = "none"
        assert gguf == expected_gguf, f"row for {key!r} gguf mismatch: {gguf!r} != {expected_gguf!r}"

        expected_layout = f"yes (`{fam.arch}`)" if fam.arch in LAYOUTS else f"no (`{fam.arch}`)"
        assert layout == expected_layout, (
            f"row for {key!r} layout mismatch: {layout!r} != {expected_layout!r}"
        )
        assert notes, f"row for {key!r} has empty notes column"
