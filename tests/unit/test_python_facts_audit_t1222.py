"""T1222: Verify unused-export audit and stale-file pruning for scripts/python_facts.py."""
from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "python_facts.py"


def _load_python_facts():
    spec = importlib.util.spec_from_file_location("python_facts_t1222", SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_live_python_facts_have_zero_unused_exports() -> None:
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--audit"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    assert "0 unused" in proc.stdout


def test_audit_detects_unreferenced_export_in_temp_dir(tmp_path: Path) -> None:
    mod = _load_python_facts()
    facts_dir = tmp_path / "facts"
    src_dir = tmp_path / "src"
    facts_dir.mkdir()
    src_dir.mkdir()
    (facts_dir / "used.ts").write_text("export const PYTHON_USED = 1 as const;\n", encoding="utf-8")
    (facts_dir / "orphan.ts").write_text("export const PYTHON_ORPHAN = 2 as const;\n", encoding="utf-8")
    (src_dir / "consumer.ts").write_text("import { PYTHON_USED } from '../facts/used.ts';\nconsole.log(PYTHON_USED);\n", encoding="utf-8")

    counts, unused = mod.audit_unused_exports(facts_dir=facts_dir, search_roots=(src_dir,))
    assert counts["PYTHON_USED"] == 1
    assert counts["PYTHON_ORPHAN"] == 0
    assert unused == [("orphan.ts", "PYTHON_ORPHAN")]


def test_write_prunes_stale_fact_modules_and_writes_lf(tmp_path: Path) -> None:
    mod = _load_python_facts()
    facts_dir = tmp_path / "facts"
    facts_dir.mkdir()
    stale = facts_dir / "obsolete_fact.ts"
    stale.write_text("export const PYTHON_OBSOLETE = 0;\n", encoding="utf-8")

    out_dir = mod.write(tmp_path)
    assert out_dir == facts_dir
    assert not stale.exists(), "Stale generated fact module must be pruned by write()"
    generated_files = sorted(facts_dir.glob("*.ts"))
    assert len(generated_files) == 12
    for f in generated_files:
        assert b"\r" not in f.read_bytes(), f"{f.name} must use LF line endings"
