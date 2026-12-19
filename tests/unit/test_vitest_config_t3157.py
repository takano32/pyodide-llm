"""Unit tests for T3157.2.2: vitest.config.ts cleanliness, path accuracy, and discovery."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VITEST_CONFIG = ROOT / "vitest.config.ts"
TESTS_DIR = ROOT / "tests"

MOCK_CALL_RE = re.compile(r"\bvi\.(?:doMock|mock)\(")
QUOTED_TEST_PATH_RE = re.compile(r'"(tests/[^"]+)"')


def _extract_mock_isolated_tests(config_text: str) -> list[str]:
    match = re.search(
        r"const\s+MOCK_ISOLATED_TESTS(?:\s*:\s*[^=]+)?\s*=\s*\[(.*?)\];",
        config_text,
        re.DOTALL,
    )
    assert match is not None, "MOCK_ISOLATED_TESTS array not found in vitest.config.ts"
    return QUOTED_TEST_PATH_RE.findall(match.group(1))


def test_vitest_config_has_no_stale_paths_or_monorepo_refs() -> None:
    assert VITEST_CONFIG.is_file(), f"Missing {VITEST_CONFIG}"
    text = VITEST_CONFIG.read_text(encoding="utf-8")

    # No legacy monorepo references or dead workspace aliases.
    for forbidden in ("apps/", "packages/", "@pyodide-llm/", "resolve:", "alias:"):
        assert forbidden not in text, f"Stale reference {forbidden!r} found in vitest.config.ts"

    # Strict TS hygiene: no casts, no `any`, no non-null assertions.
    assert re.search(r"\bas\s+\w+", text) is None, "vitest.config.ts must not use `as` casts"
    assert re.search(r":\s*any\b", text) is None, "vitest.config.ts must not use `any`"
    assert re.search(r"\w!\.", text) is None, "vitest.config.ts must not use non-null assertions"

    # Every quoted tests/... path or glob in vitest.config.ts must match existing files.
    all_patterns = QUOTED_TEST_PATH_RE.findall(text)
    assert all_patterns, "vitest.config.ts must declare test path patterns"
    for pattern in all_patterns:
        if "*" in pattern:
            matches = list(ROOT.glob(pattern))
            assert matches, f"Glob pattern in vitest.config.ts matches no files: {pattern}"
        else:
            target = ROOT / pattern
            assert target.is_file(), f"Stale non-existent path in vitest.config.ts: {pattern}"


def test_mock_isolated_tests_match_actual_vi_mock_usage() -> None:
    text = VITEST_CONFIG.read_text(encoding="utf-8")
    listed = _extract_mock_isolated_tests(text)
    assert listed, "MOCK_ISOLATED_TESTS should not be empty"
    assert len(listed) == len(set(listed)), "Duplicate entries in MOCK_ISOLATED_TESTS"
    assert listed == sorted(listed), "MOCK_ISOLATED_TESTS should stay sorted"

    actual_mock_files = sorted(
        path.relative_to(ROOT).as_posix()
        for path in TESTS_DIR.rglob("*.test.ts")
        if MOCK_CALL_RE.search(path.read_text(encoding="utf-8"))
    )
    assert listed == actual_mock_files, (
        "MOCK_ISOLATED_TESTS drifted from actual vi.mock()/vi.doMock() test files"
    )


def test_vitest_config_preserves_node26_pool_and_project_structure() -> None:
    text = VITEST_CONFIG.read_text(encoding="utf-8")
    assert 'environment: "node"' in text
    assert 'pool: "threads"' in text
    assert 'name: "isolated"' in text
    assert 'name: "shared"' in text
    assert "extends: true" in text
    assert "configDefaults.exclude" in text
    assert "os.availableParallelism()" in text


def test_npx_vitest_list_succeeds_cleanly() -> None:
    # Full project discovery via --filesOnly (Vitest 5 static parser skips helper-registered
    # contract suites when run without --filesOnly, whereas --filesOnly validates config & globs).
    files_result = subprocess.run(
        ["npx", "vitest", "list", "--filesOnly"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert files_result.returncode == 0, (
        f"npx vitest list --filesOnly failed (rc={files_result.returncode}):\n"
        f"{files_result.stdout}\n{files_result.stderr}"
    )

    lines = [line.strip() for line in files_result.stdout.splitlines() if line.strip()]
    isolated_files = [
        line.removeprefix("[isolated] ") for line in lines if line.startswith("[isolated] ")
    ]
    shared_files = [
        line.removeprefix("[shared] ") for line in lines if line.startswith("[shared] ")
    ]
    assert isolated_files, "Expected isolated project files in vitest list output"
    assert shared_files, "Expected shared project files in vitest list output"
    assert set(isolated_files).isdisjoint(shared_files), (
        "Isolated and shared projects must not overlap"
    )

    disk_test_files = {path.relative_to(ROOT).as_posix() for path in TESTS_DIR.rglob("*.test.ts")}
    discovered_files = set(isolated_files) | set(shared_files)
    assert discovered_files == disk_test_files, (
        "Vitest discovery mismatch: "
        f"missing={sorted(disk_test_files - discovered_files)}, "
        f"extra={sorted(discovered_files - disk_test_files)}"
    )

    # Also verify full test-case listing succeeds on a standard unit test file.
    case_result = subprocess.run(
        ["npx", "vitest", "list", "tests/page/hf-mirror-retry.test.ts"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert case_result.returncode == 0, (
        f"npx vitest list on hf-mirror-retry.test.ts failed:\n"
        f"{case_result.stdout}\n{case_result.stderr}"
    )
    assert "tests/page/hf-mirror-retry.test.ts >" in case_result.stdout
