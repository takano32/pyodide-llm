"""T1221: Verify determinism (sorted targets, LF line endings) and strict byte-level drift detection in scripts/gen_schema.py."""
from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "gen_schema.py"


def _load_gen_schema():
    spec = importlib.util.spec_from_file_location("gen_schema_t1221", SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_gen_schema_output_is_byte_deterministic_and_lf_only() -> None:
    mod = _load_gen_schema()
    packings_doc, families_doc = mod.load_schemas()
    run1 = mod.generate_targets(packings_doc, families_doc)
    run2 = mod.generate_targets(packings_doc, families_doc)

    assert list(run1.keys()) == sorted(run1.keys(), key=lambda p: p.name)
    assert run1 == run2
    for path, content in run1.items():
        assert "\r" not in content, f"CR found in generated output for {path.name}"
        assert content.endswith("\n") and not content.endswith("\n\n"), (
            f"Generated output for {path.name} must end with exactly one LF"
        )


def test_check_generated_drift_detects_crlf_missing_and_content_diff(tmp_path: Path) -> None:
    mod = _load_gen_schema()
    f1 = tmp_path / "packings.py"
    f2 = tmp_path / "packings.ts"
    expected_1 = "# header\nVALUE = 1\n"
    expected_2 = "// header\nexport const VALUE = 2;\n"

    # 1. Exact LF bytes -> 0 errors
    written = mod.write_generated({f1: expected_1, f2: expected_2})
    assert len(written) == 2
    assert mod.check_generated_drift({f1: expected_1, f2: expected_2}) == []
    # Idempotent rewrite returns empty list
    assert mod.write_generated({f1: expected_1, f2: expected_2}) == []

    # 2. CRLF line endings must be rejected by strict byte check
    f1.write_bytes(expected_1.replace("\n", "\r\n").encode("utf-8"))
    crlf_errors = mod.check_generated_drift({f1: expected_1, f2: expected_2})
    assert len(crlf_errors) == 1
    assert "CRLF" in crlf_errors[0]

    # 3. Content drift reports unified diff context
    f1.write_bytes(b"# header\nVALUE = 999\n")
    diff_errors = mod.check_generated_drift({f1: expected_1, f2: expected_2})
    assert len(diff_errors) == 1
    assert "-VALUE = 1" in diff_errors[0]
    assert "+VALUE = 999" in diff_errors[0]

    # 4. Missing file reported cleanly
    f2.unlink()
    missing_errors = mod.check_generated_drift({f2: expected_2})
    assert len(missing_errors) == 1
    assert "missing generated file" in missing_errors[0]


def test_gen_schema_cli_check_passes_live_repo() -> None:
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--check"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    assert "0 drift" in proc.stdout
