"""Unit tests for T3157.4.2: shared runtime-test-fixtures.ts extraction and line-count ratchets."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "tests/unit/runtime-test-fixtures.ts"

TARGET_CEILINGS: dict[str, int] = {
    "tests/runtime/kept-check.ts": 625,
    "tests/worker/worker-check.ts": 645,
    "tests/runtime/extensions-dispatch-check.ts": 400,
}

EXPECTED_IMPORTS: dict[str, tuple[str, ...]] = {
    "tests/runtime/kept-check.ts": (
        "OpfsDirectoryHandle",
        "OpfsFileHandle",
        "installOpfsBrowser",
        "readKeptBytes",
        "createSparseSyncHandle",
        "byteSlicer",
    ),
    "tests/worker/worker-check.ts": (
        "createBufferWriter",
        "createCheckReporter",
        "createCountedBodyStream",
        "createRangeResponder",
        "createSequentialWriter",
        "installHangWatchdog",
    ),
    "tests/runtime/extensions-dispatch-check.ts": (
        "buildSyntheticPlan",
        "createFakeCacheRoom",
        "createMockGpuBuffer",
        "createMockGpuDevice",
        "detRand",
        "maxDiff",
        "runForwardTokens",
    ),
}


def _line_count(path: Path) -> int:
    return len(path.read_text(encoding="utf-8").splitlines())


def test_runtime_test_fixtures_exists_and_is_strictly_typed() -> None:
    assert FIXTURES.is_file(), f"Missing {FIXTURES}"
    text = FIXTURES.read_text(encoding="utf-8")

    # Strip single-line comments before static hygiene checks.
    code = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("//"))
    assert re.search(r":\s*any\b|\bas\s+any\b|<any>", code) is None, "Must not contain `any`"
    assert re.search(r"\bas\s+\w+", code) is None, "Must not contain `as` casts"
    assert re.search(r"[)\]\w]!(?:\.|\[|,|;|\)|$)", code) is None, (
        "Must not contain non-null assertions (`!`)"
    )

    for symbol in (
        "OpfsFile",
        "OpfsFileHandle",
        "OpfsDirectoryHandle",
        "installOpfsBrowser",
        "readKeptBytes",
        "createSparseSyncHandle",
        "createBufferWriter",
        "createSequentialWriter",
        "createCountedBodyStream",
        "createRangeResponder",
        "createCheckReporter",
        "installHangWatchdog",
        "detRand",
        "maxDiff",
        "byteSlicer",
        "buildSyntheticPlan",
        "runForwardTokens",
        "createFakeCacheRoom",
        "createMockGpuBuffer",
        "createMockGpuPipeline",
        "createMockGpuDevice",
    ):
        assert (
            f"export function {symbol}" in text
            or f"export async function {symbol}" in text
            or f"export class {symbol}" in text
        ), f"Missing exported fixture symbol: {symbol}"


def test_target_files_import_shared_runtime_test_fixtures() -> None:
    for rel_path, symbols in EXPECTED_IMPORTS.items():
        path = ROOT / rel_path
        assert path.is_file(), f"Missing target test file: {rel_path}"
        text = path.read_text(encoding="utf-8")
        assert "runtime-test-fixtures.ts" in text, (
            f"{rel_path} must import from runtime-test-fixtures.ts"
        )
        for symbol in symbols:
            assert symbol in text, f"{rel_path} must reuse {symbol} from runtime-test-fixtures.ts"


def test_target_files_stay_below_reduced_line_count_ceilings() -> None:
    for rel_path, ceiling in TARGET_CEILINGS.items():
        path = ROOT / rel_path
        actual = _line_count(path)
        assert actual <= ceiling, (
            f"{rel_path} has {actual} lines, exceeding reduced ceiling {ceiling}"
        )
