"""T3136.1.2 & T3136.3.3: Audit helper scripts hygiene, idempotency, and boundary sync."""
from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"


def _all_script_py_files() -> list[Path]:
    return sorted(
        p for p in SCRIPTS_DIR.rglob("*.py") if p.is_file() and "__pycache__" not in p.parts
    )


def test_scripts_dir_has_zero_ts_files_and_all_py_parse_cleanly() -> None:
    ts_files = sorted(SCRIPTS_DIR.rglob("*.ts"))
    assert ts_files == [], f"Unexpected TypeScript scripts remain in scripts/: {ts_files}"

    py_files = _all_script_py_files()
    assert len(py_files) >= 30
    for py_file in py_files:
        text = py_file.read_text(encoding="utf-8")
        ast.parse(text, filename=str(py_file))
        if py_file.name.startswith("_"):
            continue
        assert 'if __name__ == "__main__"' in text or "if __name__ == '__main__'" in text, (
            f"Missing __main__ guard in {py_file.relative_to(REPO_ROOT)}"
        )


def test_all_scripts_support_help_and_reject_unknown_flags() -> None:
    for py_file in _all_script_py_files():
        if py_file.name.startswith("_"):
            continue
        rel = py_file.relative_to(REPO_ROOT).as_posix()
        help_proc = subprocess.run(
            [sys.executable, str(py_file), "--help"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        assert help_proc.returncode == 0, f"{rel} --help failed (rc={help_proc.returncode}): {help_proc.stderr}"
        combined = (help_proc.stdout + help_proc.stderr).strip()
        assert combined, f"{rel} --help produced empty output"

        bad_proc = subprocess.run(
            [sys.executable, str(py_file), "--nonexistent-t3136-flag"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        assert bad_proc.returncode != 0, f"{rel} accepted unknown flag with exit code 0"
        assert "Traceback (most recent call last):" not in bad_proc.stderr, (
            f"{rel} raised unhandled traceback on unknown flag: {bad_proc.stderr}"
        )


def test_scripts_have_no_stale_ts_or_monorepo_references() -> None:
    forbidden = (
        "validate_wgsl.ts",
        "export_catalog.ts",
        "update_catalog_entry.ts",
        "pyodide-optional.ts",
        "apps/web",
        "packages/contracts",
    )
    for py_file in _all_script_py_files():
        text = py_file.read_text(encoding="utf-8")
        rel = py_file.relative_to(REPO_ROOT).as_posix()
        for token in forbidden:
            assert token not in text, f"Stale reference {token!r} found in {rel}"


def test_readonly_build_scripts_are_idempotent() -> None:
    for cmd in (
        [sys.executable, "scripts/python_archive.py", "--audit"],
        [sys.executable, "scripts/build_catalog_split.py", "--check"],
    ):
        first = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, timeout=30, check=False)
        second = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, timeout=30, check=False)
        assert first.returncode == 0, f"{cmd} first run failed: {first.stderr}"
        assert second.returncode == 0, f"{cmd} second run failed: {second.stderr}"
        assert first.stdout == second.stdout, f"{cmd} stdout was not idempotent"


def test_legacy_monorepo_stubs_do_not_exist() -> None:
    assert not (REPO_ROOT / "apps").exists(), "Legacy monorepo stub directory apps/ must not exist"
    assert not (REPO_ROOT / "packages").exists(), "Legacy monorepo stub directory packages/ must not exist"

    pkg = json.loads((REPO_ROOT / "package.json").read_text(encoding="utf-8"))
    assert "workspaces" not in pkg, "package.json must not retain legacy monorepo workspaces"

    tsconfig = json.loads((REPO_ROOT / "tsconfig.json").read_text(encoding="utf-8"))
    refs = [r.get("path", "") for r in tsconfig.get("references", [])]
    assert not any("apps/" in r or "packages/" in r for r in refs), (
        f"tsconfig.json still references legacy monorepo stubs: {refs}"
    )


def test_python_ts_boundary_doc_synced() -> None:
    doc = (REPO_ROOT / "docs" / "notes" / "python-ts-boundary.md").read_text(encoding="utf-8")
    assert "T3136" in doc
    assert "python_archive.py --audit" in doc
    assert "benchmark.zip" in doc
    assert "ui.zip" in doc
    assert "gpu.zip" in doc
    assert "scripts/validate_wgsl.ts" not in doc
    assert "apps/web/src/index.ts" not in doc
    assert "packages/contracts/src/index.ts" not in doc
