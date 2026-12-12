"""tests/unit/test_makefile_models_t1155.py (T1155): Contract tests for Makefile batch conversion
parallelism (`MODELS_JOBS` / `models-parallel`), `.DELETE_ON_ERROR:`, and failure cleanup safety.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent


def test_makefile_has_delete_on_error_atomic_staging_and_parallel_target() -> None:
    text = (ROOT / "Makefile").read_text(encoding="utf-8")
    assert ".DELETE_ON_ERROR:" in text
    assert "MODELS_JOBS ?=" in text
    assert "models-parallel:" in text
    assert "public/models.tmp" in text
    assert "rm -rf public/models.tmp" in text
    assert "rm -f $@.tmp" in text


def test_makefile_dry_run_parses_cleanly() -> None:
    if shutil.which("make") is None:
        return
    res = subprocess.run(
        ["make", "-n", "models-parallel", "MODELS_JOBS=4"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    assert "-j4" in res.stdout
