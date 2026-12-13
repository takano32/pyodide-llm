"""T2685: Audit & dry-run verification tests for the repository Makefile.

Verifies:
1. `make -pn` parses Makefile cleanly with zero errors or circular dependency warnings.
2. Every `.PHONY` target is defined as a rule and passes `make -n <target>` dry-run.
3. Forced dry-run (`make -n -B`) of core build/codegen targets emits expected recipes.
4. All scripts, config files, and wildcard globs referenced in Makefile exist in-repo.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
MAKEFILE_PATH = ROOT / "Makefile"

EXPECTED_PHONY_TARGETS = (
    "run",
    "models",
    "models-parallel",
    "kernels",
    "python",
    "codegen",
    "catalog",
    "wgsl",
    "clean",
)

REFERENCED_FILES = (
    "scripts/fetch_translations.py",
    "scripts/python_facts.py",
    "scripts/python_archive.py",
    "scripts/build_catalog_split.py",
    "scripts/build_wgsl.py",
    "scripts/quantize.py",
    "scripts/convert_hf.py",
    "kernels/build.py",
    "src/python/llama2_convert.py",
    "src/python/llm.py",
    "tests/contracts/kernel-exports-parity-check.ts",
    "catalog/models.json",
    "LICENSE",
    "package-lock.json",
)

WILDCARD_GLOBS = (
    "src/python/convert/*.py",
    "src/python/convert/families/*.py",
    "src/python/engine/*.py",
    "kernels/*.ts",
    "kernels/*/*.ts",
    "src/runtime/shaders/wgsl/*.wgsl",
)


def _require_make() -> str:
    make_bin = shutil.which("make")
    if make_bin is None:
        pytest.skip("GNU make is not available in PATH")
    return make_bin


def _parse_phony_targets(makefile_text: str) -> list[str]:
    targets: list[str] = []
    for line in makefile_text.splitlines():
        match = re.match(r"^\.PHONY\s*:\s*(.+)$", line)
        if match:
            targets.extend(match.group(1).split())
    return targets


def _run_make(*args: str) -> subprocess.CompletedProcess[str]:
    make_bin = _require_make()
    return subprocess.run(
        [make_bin, *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def test_makefile_parses_cleanly_with_make_pn() -> None:
    assert MAKEFILE_PATH.is_file()
    text = MAKEFILE_PATH.read_text(encoding="utf-8")
    assert ".SECONDARY:" in text
    assert ".DELETE_ON_ERROR:" in text

    result = _run_make("-pn")
    assert result.returncode == 0, f"make -pn failed:\n{result.stderr}"
    assert result.stderr.strip() == "", f"Unexpected make -pn stderr:\n{result.stderr}"

    combined_lower = (result.stdout + result.stderr).lower()
    assert "circular" not in combined_lower
    assert "missing separator" not in combined_lower


def test_phony_targets_match_and_have_explicit_rules() -> None:
    text = MAKEFILE_PATH.read_text(encoding="utf-8")
    phony_targets = _parse_phony_targets(text)

    assert len(phony_targets) == len(set(phony_targets)), "Duplicate .PHONY target declared"
    assert tuple(phony_targets) == EXPECTED_PHONY_TARGETS

    for target in phony_targets:
        rule_pattern = re.compile(rf"^{re.escape(target)}\s*:", re.MULTILINE)
        assert rule_pattern.search(text) is not None, f".PHONY target {target!r} has no rule"


@pytest.mark.parametrize("target", EXPECTED_PHONY_TARGETS)
def test_make_dry_run_succeeds_for_every_phony_target(target: str) -> None:
    result = _run_make("-n", target)
    assert result.returncode == 0, f"make -n {target} failed:\n{result.stderr}"
    assert "circular" not in result.stderr.lower()
    assert "no rule to make target" not in result.stderr.lower()
    assert result.stdout.strip() != ""


@pytest.mark.parametrize(
    ("target", "expected_snippets"),
    [
        ("python", ("python3 scripts/python_archive.py",)),
        ("catalog", ("python3 scripts/build_catalog_split.py",)),
        ("wgsl", ("python3 scripts/build_wgsl.py",)),
        (
            "codegen",
            ("python3 scripts/build_catalog_split.py", "python3 scripts/build_wgsl.py"),
        ),
        (
            "kernels",
            (
                "python3 kernels/build.py src/runtime/built",
                "python3 scripts/python_facts.py",
                "node tests/contracts/kernel-exports-parity-check.ts",
            ),
        ),
    ],
)
def test_forced_dry_run_emits_expected_recipes(target: str, expected_snippets: tuple[str, ...]) -> None:
    result = _run_make("-n", "-B", target)
    assert result.returncode == 0, f"make -n -B {target} failed:\n{result.stderr}"
    for snippet in expected_snippets:
        assert snippet in result.stdout, f"Expected {snippet!r} in `make -n -B {target}` output"


def test_referenced_scripts_files_and_wildcards_exist() -> None:
    text = MAKEFILE_PATH.read_text(encoding="utf-8")

    # Verify every explicit script path mentioned in Makefile exists on disk.
    for script_rel in sorted(set(re.findall(r"(?:scripts|kernels|src/python|tests/contracts)/[A-Za-z0-9_./-]+\.(?:py|ts)", text))):
        assert (ROOT / script_rel).is_file(), f"Referenced script missing: {script_rel}"

    for rel_path in REFERENCED_FILES:
        assert (ROOT / rel_path).exists(), f"Referenced file missing: {rel_path}"

    for pattern in WILDCARD_GLOBS:
        matches = list(ROOT.glob(pattern))
        assert len(matches) > 0, f"Makefile wildcard glob matched no files: {pattern}"
