"""Sync audit tests for `docs/notes/browser-test-matrix.md` and `tests/browser/` (T2694)."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BROWSER_TESTS_DIR = ROOT / "tests" / "browser"
MATRIX_DOC = ROOT / "docs" / "notes" / "browser-test-matrix.md"

_ROW_RE = re.compile(r"^\|\s*`([^`]+)`\s*\|(.+)\|\s*$")
_VALID_STATUS_MARKERS = {"✅", "⚠️", "❌"}


def _actual_browser_test_files() -> list[str]:
    assert BROWSER_TESTS_DIR.is_dir(), f"missing directory: {BROWSER_TESTS_DIR}"
    return sorted(p.name for p in BROWSER_TESTS_DIR.iterdir() if p.is_file())


def _parse_matrix_rows() -> list[tuple[str, list[str]]]:
    assert MATRIX_DOC.is_file(), f"missing browser test matrix doc: {MATRIX_DOC}"
    text = MATRIX_DOC.read_text(encoding="utf-8")
    rows: list[tuple[str, list[str]]] = []
    for line in text.splitlines():
        match = _ROW_RE.match(line.strip())
        if not match:
            continue
        filename = match.group(1).strip()
        rest_cells = [cell.strip() for cell in match.group(2).split("|")]
        rows.append((filename, rest_cells))
    return rows


def test_browser_matrix_doc_exists_and_non_empty() -> None:
    assert MATRIX_DOC.is_file(), f"expected {MATRIX_DOC} to exist"
    text = MATRIX_DOC.read_text(encoding="utf-8")
    assert "Chromium" in text
    assert "Firefox" in text
    assert "WebKit" in text


def test_browser_matrix_bidirectional_sync_with_tests_browser() -> None:
    actual = _actual_browser_test_files()
    rows = _parse_matrix_rows()
    documented = [name for name, _ in rows]

    assert len(documented) == len(set(documented)), (
        f"duplicate entries in {MATRIX_DOC.name}: "
        f"{sorted(n for n in set(documented) if documented.count(n) > 1)}"
    )

    missing = sorted(set(actual) - set(documented))
    stale = sorted(set(documented) - set(actual))
    assert not missing, f"tests/browser/ files missing from {MATRIX_DOC.name}: {missing}"
    assert not stale, f"stale entries in {MATRIX_DOC.name} not found in tests/browser/: {stale}"
    assert documented == sorted(documented), f"matrix table entries in {MATRIX_DOC.name} must be sorted"


def test_browser_matrix_rows_have_complete_3_engine_columns() -> None:
    rows = _parse_matrix_rows()
    assert rows, f"no matrix rows parsed from {MATRIX_DOC}"

    for filename, rest_cells in rows:
        # Columns after filename: purpose, Chromium, Firefox, WebKit, skip conditions/notes
        assert len(rest_cells) == 5, (
            f"row for {filename!r} expected 5 columns after filename, got {len(rest_cells)}: {rest_cells!r}"
        )
        purpose, chromium, firefox, webkit, notes = rest_cells
        assert purpose, f"row for {filename!r} has empty purpose"
        for engine_name, marker in (("Chromium", chromium), ("Firefox", firefox), ("WebKit", webkit)):
            assert marker in _VALID_STATUS_MARKERS, (
                f"row for {filename!r} has invalid {engine_name} status {marker!r}; "
                f"expected one of {sorted(_VALID_STATUS_MARKERS)}"
            )
        assert notes, f"row for {filename!r} has empty skip conditions / notes"
