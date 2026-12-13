"""Unit tests for T2692: naming conventions, non-emptiness, and suite-registration invariants
across tests/contracts/."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONTRACTS_DIR = ROOT / "tests" / "contracts"
RUNNER_PATH = CONTRACTS_DIR / "contract-runner.ts"
PARITY_TEST_PATH = CONTRACTS_DIR / "contracts.test.ts"

_KEBAB_TS_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*(?:\.test)?\.ts$")
_CHECK_SCRIPT_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*-check\.ts$")
_DOMAIN_RUNNER_RE = re.compile(r"^contracts-[a-z0-9]+(?:-[a-z0-9]+)*\.test\.ts$")
_CONTRACT_ARRAY_BLOCK_RE = re.compile(
    r"export const (?:CORE|GPU_KERNEL|UI_FEATURE)_CONTRACT_SCRIPTS\s*:\s*readonly string\[\]\s*=\s*\[([\s\S]*?)\];"
)
_REGISTERED_SCRIPT_RE = re.compile(r'"((?:tests|scripts)/[^"]+\.(?:ts|py))"')

# Explicitly audited standalone *-check.ts scripts (not yet wired into contract-runner.ts / suite / CI).
# Any newly added *-check.ts must be registered in a suite or workflow rather than silently orphaned.
KNOWN_STANDALONE_CHECKS: frozenset[str] = frozenset(
    {
        "backend-check.ts",
        "mobile-ui-check.ts",
        "pyodide-wheel-check.ts",
        "wgsl-adreno-audit-check.ts",
        "wgsl-apple-metal-audit-check.ts",
        "wgsl-d3d12-audit-check.ts",
        "wgsl-mali-matrix-audit-check.ts",
        "wgsl-storage-aliasing-check.ts",
        "wgsl-uniform-std140-check.ts",
        "wgsl-vulkan-subgroup-audit-check.ts",
    }
)


def _registered_contract_runner_scripts() -> list[str]:
    text = RUNNER_PATH.read_text(encoding="utf-8")
    blocks = _CONTRACT_ARRAY_BLOCK_RE.findall(text)
    assert len(blocks) == 3, f"Expected 3 *_CONTRACT_SCRIPTS arrays in contract-runner.ts, found {len(blocks)}"
    scripts: list[str] = []
    for block in blocks:
        scripts.extend(_REGISTERED_SCRIPT_RE.findall(block))
    return scripts


def test_all_contracts_files_follow_kebab_case_naming_and_are_non_empty() -> None:
    files = sorted(p for p in CONTRACTS_DIR.iterdir() if p.is_file())
    assert len(files) >= 90

    for path in files:
        assert _KEBAB_TS_RE.match(path.name), f"Non-kebab-case filename in tests/contracts/: {path.name}"
        content = path.read_text(encoding="utf-8")
        assert content.strip(), f"Empty file in tests/contracts/: {path.name}"


def test_domain_vitest_runners_register_contract_suites() -> None:
    runners = sorted(CONTRACTS_DIR.glob("contracts-*.test.ts"))
    assert [r.name for r in runners] == [
        "contracts-core.test.ts",
        "contracts-gpu-kernels.test.ts",
        "contracts-ui-features.test.ts",
    ]
    parity_text = PARITY_TEST_PATH.read_text(encoding="utf-8")
    for runner in runners:
        assert _DOMAIN_RUNNER_RE.match(runner.name)
        text = runner.read_text(encoding="utf-8")
        assert "registerContractSuite" in text
        assert "./contract-runner.ts" in text
        assert runner.name in parity_text


def test_contract_runner_registry_has_no_duplicates_and_only_existing_files() -> None:
    registered = _registered_contract_runner_scripts()
    assert len(registered) >= 70
    assert len(registered) == len(set(registered)), "Duplicate script in contract-runner.ts"

    for rel_path in registered:
        full_path = ROOT / rel_path
        assert full_path.is_file(), f"Registered contract script missing on disk: {rel_path}"
        if rel_path.startswith("tests/contracts/"):
            assert _CHECK_SCRIPT_RE.match(full_path.name), (
                f"Registered tests/contracts/ entry must follow *-check.ts: {rel_path}"
            )


def test_every_check_script_is_registered_or_explicitly_documented_standalone() -> None:
    checks = sorted(p.name for p in CONTRACTS_DIR.glob("*-check.ts"))
    assert len(checks) >= 80
    for name in checks:
        assert _CHECK_SCRIPT_RE.match(name), f"Invalid check script name: {name}"

    runner_names = {
        Path(p).name for p in _registered_contract_runner_scripts() if p.startswith("tests/contracts/")
    }
    suite_corpus = "\n".join(
        p.read_text(encoding="utf-8")
        for p in [ROOT / "tests" / "suite.sh", *sorted((ROOT / "tests" / "suite").glob("*.sh"))]
        if p.is_file()
    )
    workflows_corpus = "\n".join(
        p.read_text(encoding="utf-8")
        for p in sorted((ROOT / ".github" / "workflows").glob("*.yml"))
    )
    pkg_text = (ROOT / "package.json").read_text(encoding="utf-8")

    unaccounted: list[str] = []
    for name in checks:
        registered = (
            name in runner_names
            or name in suite_corpus
            or name in workflows_corpus
            or name in pkg_text
        )
        if not registered and name not in KNOWN_STANDALONE_CHECKS:
            unaccounted.append(name)

    assert unaccounted == [], (
        f"Unregistered *-check.ts script(s) must be wired into contract-runner.ts / suite / CI: {unaccounted}"
    )

    # Ensure KNOWN_STANDALONE_CHECKS does not contain stale/non-existent entries.
    existing_checks = set(checks)
    assert KNOWN_STANDALONE_CHECKS.issubset(existing_checks)
