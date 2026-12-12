"""tests/unit/test_abba_convert_scripts_t1160.py (T1160): Regression and syntax tests for
`tests/scripts/abba-convert.sh` speedup (`ln -s node_modules`, `FAST=1`, `JOBS=N`) and shell scripts.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
SCRIPTS_DIR = ROOT / "tests" / "scripts"


def test_all_shell_scripts_pass_bash_syntax_check() -> None:
    sh_files = sorted(SCRIPTS_DIR.glob("*.sh"))
    assert len(sh_files) > 0
    for script in sh_files:
        res = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"Syntax error in {script.name}: {res.stderr}"


def test_abba_convert_uses_node_modules_symlink_and_supports_fast_and_jobs() -> None:
    text = (SCRIPTS_DIR / "abba-convert.sh").read_text(encoding="utf-8")
    assert "cp -r node_modules" not in text
    assert 'ln -s "$PWD/node_modules"' in text
    assert "FAST:-0" in text
    assert "JOBS:-1" in text
    assert "run_dtype" in text

    res = subprocess.run(
        ["bash", str(SCRIPTS_DIR / "abba-convert.sh"), "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0
    assert "Usage:" in res.stdout
    assert "FAST=1" in res.stdout
    assert "JOBS=N" in res.stdout
