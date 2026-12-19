"""T3154.2.2: In-process inventory & ratchet test preventing TS unit test fragmentation."""
from __future__ import annotations

from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent.parent
UNIT_DIR = TESTS_DIR / "unit"

# Baseline before T3154.2.2 consolidation: 30 subdirs, 652 tests/unit/*.ts files, 136,070 lines.
# Consolidated 19 small/duplicate files (914 lines) into 2 files (239 lines): -17 files, -675 lines.
# (Parallel subagent work concurrently moved 1 file into tests/unit/, so ceiling locks live post-edit state.)
MAX_TESTS_SUBDIRS = 30
MAX_UNIT_TS_FILES = 636
MAX_UNIT_TS_LINES = 136_000

CONSOLIDATED_REPLACEMENTS: tuple[str, ...] = (
    "catalog-t3036-t3049-waves-audit.test.ts",
    "mobile-css-layout-t990-t999.test.ts",
)

REMOVED_FRAGMENTED_FILES: tuple[str, ...] = (
    *(f"catalog-t30{i}-new-models-audit.test.ts" for i in range(36, 50)),
    "mobile-code-copy-t990.test.ts",
    "mobile-katex-scroll-t991.test.ts",
    "mobile-attach-chips-t995.test.ts",
    "mobile-picker-filters-t997.test.ts",
    "mobile-safe-area-landscape-t999.test.ts",
)


def _tests_subdirs() -> list[Path]:
    return sorted(p for p in TESTS_DIR.iterdir() if p.is_dir() and not p.name.startswith("__"))


def _unit_ts_files() -> list[Path]:
    return sorted(UNIT_DIR.glob("*.ts"))


def test_tests_subdirectory_count_within_ceiling() -> None:
    subdirs = _tests_subdirs()
    assert len(subdirs) <= MAX_TESTS_SUBDIRS, (
        f"tests/ has {len(subdirs)} subdirectories, exceeding T3154.2.2 ceiling "
        f"of {MAX_TESTS_SUBDIRS}: {[p.name for p in subdirs]}"
    )


def test_unit_ts_file_count_within_ceiling() -> None:
    files = _unit_ts_files()
    assert len(files) <= MAX_UNIT_TS_FILES, (
        f"tests/unit/ has {len(files)} *.ts files, exceeding T3154.2.2 ceiling "
        f"of {MAX_UNIT_TS_FILES}. Consolidate small/overlapping tests instead of adding files."
    )


def test_unit_ts_line_count_within_ceiling() -> None:
    files = _unit_ts_files()
    total_lines = sum(
        len(p.read_text(encoding="utf-8", errors="replace").splitlines()) for p in files
    )
    assert total_lines <= MAX_UNIT_TS_LINES, (
        f"tests/unit/*.ts has {total_lines} lines, exceeding T3154.2.2 ceiling "
        f"of {MAX_UNIT_TS_LINES}."
    )


def test_consolidated_ts_unit_files_present_and_fragments_removed() -> None:
    missing = [name for name in CONSOLIDATED_REPLACEMENTS if not (UNIT_DIR / name).is_file()]
    assert missing == [], f"Missing consolidated TS test files: {missing}"

    reintroduced = [name for name in REMOVED_FRAGMENTED_FILES if (UNIT_DIR / name).exists()]
    assert reintroduced == [], f"Removed fragmented TS test files reappeared: {reintroduced}"
