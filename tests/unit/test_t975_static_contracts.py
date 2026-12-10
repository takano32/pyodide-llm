"""T975.1: Unified pytest gate for static checks, contracts, and shell harness inventory."""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
NODE_BIN = REPO_ROOT / ".tmp/node26/bin/node"


def _node_cmd() -> str:
    return str(NODE_BIN) if NODE_BIN.exists() else "node"


def _run_node(script: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    if NODE_BIN.exists():
        env["PATH"] = f"{NODE_BIN.parent}:{env.get('PATH', '')}"
    return subprocess.run(
        [_node_cmd(), str(REPO_ROOT / script)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


@pytest.mark.parametrize(
    "script",
    [
        "tests/contracts/schemas-check.ts",
        "tests/contracts/pyodide-optional-check.ts",
        "tests/contracts/updated-check.ts",
        "tests/contracts/shaders-modules-check.ts",
        "tests/worker/worker-modules-check.ts",
    ],
)
def test_t975_1_core_contract_checks_pass_under_pytest(script: str) -> None:
    proc = _run_node(script)
    assert proc.returncode == 0, f"{script} failed:\n{proc.stdout}\n{proc.stderr}"


def test_t975_1_shell_harnesses_have_valid_syntax() -> None:
    sh_files = sorted((REPO_ROOT / "tests").rglob("*.sh"))
    assert len(sh_files) > 0
    for sh in sh_files:
        proc = subprocess.run(["bash", "-n", str(sh)], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"bash -n failed for {sh}: {proc.stderr}"
