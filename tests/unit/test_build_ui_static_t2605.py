"""T2605: Audit tests for scripts/build_ui_static.py — CLI validation, error handling,
deterministic output, and idempotency."""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import build_ui_static


def _run_cli(*args: str) -> SimpleNamespace:
    stdout = io.StringIO()
    stderr = io.StringIO()
    rc = 0
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        try:
            result = build_ui_static.main(list(args))
            rc = 0 if result is None else int(result)
        except SystemExit as exc:
            code = exc.code
            if code is None:
                rc = 0
            elif isinstance(code, int):
                rc = code
            else:
                print(code, file=stderr)
                rc = 1
    return SimpleNamespace(returncode=rc, stdout=stdout.getvalue(), stderr=stderr.getvalue())


def _make_fake_repo(base: Path, modules: tuple[str, ...]) -> Path:
    page_dir = base / "src/page"
    page_dir.mkdir(parents=True, exist_ok=True)
    for mod in modules:
        (page_dir / f"{mod}.ts").write_text(f"// {mod}\n", encoding="utf-8")
    return base


def test_deterministic_stdout_and_schema_on_real_repo() -> None:
    run1 = _run_cli()
    run2 = _run_cli()
    assert run1.returncode == 0, run1.stderr
    assert run2.returncode == 0, run2.stderr
    assert run1.stderr == ""
    assert run1.stdout == run2.stdout
    assert run1.stdout.endswith("\n")

    data = json.loads(run1.stdout)
    assert data["version"] == 1
    assert data["reasoning_efforts"] == ["off", "low", "medium", "high"]
    assert data["thought_tags"] == [list(p) for p in build_ui_static.THOUGHT_TAG_PAIRS]
    assert data["parameter_bounds"] == build_ui_static.PARAMETER_BOUNDS
    assert set(data["sync_modules"]).issubset(set(build_ui_static.SYNC_UI_MODULES))
    assert len(data["sync_modules"]) > 0


def test_output_generation_and_idempotency_in_tmp_path(tmp_path: Path) -> None:
    fake_repo = _make_fake_repo(tmp_path / "repo", ("fields", "i18n", "repository"))
    out_file = tmp_path / "nested/ui-static.json"

    first = build_ui_static.main(["--repo-root", str(fake_repo), "--output", str(out_file)])
    assert first == 0
    assert out_file.is_file()
    content_first = out_file.read_text(encoding="utf-8")
    mtime_first = out_file.stat().st_mtime_ns

    parsed = json.loads(content_first)
    assert parsed["sync_modules"] == ["fields", "i18n", "repository"]

    # Repeated run must produce byte-identical output and avoid unnecessary rewrite
    second = build_ui_static.main(["--repo-root", str(fake_repo), "--output", str(out_file)])
    assert second == 0
    assert out_file.read_text(encoding="utf-8") == content_first
    assert out_file.stat().st_mtime_ns == mtime_first

    # --check succeeds on up-to-date file
    check_ok = build_ui_static.main(
        ["--repo-root", str(fake_repo), "--output", str(out_file), "--check"]
    )
    assert check_ok == 0

    # --check fails cleanly if output is stale
    out_file.write_text('{"version": 0}\n', encoding="utf-8")
    check_stale = build_ui_static.main(
        ["--repo-root", str(fake_repo), "--output", str(out_file), "--check"]
    )
    assert check_stale == 1


def test_ignores_directories_named_like_module_files(tmp_path: Path) -> None:
    fake_repo = _make_fake_repo(tmp_path / "repo", ("fields",))
    (fake_repo / "src/page/parameters.ts").mkdir()

    payload = build_ui_static.build_ui_static_payload(fake_repo)
    assert payload["sync_modules"] == ["fields"]


def test_cli_error_handling_for_missing_and_invalid_inputs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Missing repo root
    missing_root = tmp_path / "does-not-exist"
    rc_missing = build_ui_static.main(["--repo-root", str(missing_root)])
    assert rc_missing == 1
    assert "Repository root directory does not exist" in capsys.readouterr().err

    # Repo root exists but src/page is missing
    empty_repo = tmp_path / "empty-repo"
    empty_repo.mkdir()
    rc_no_page = build_ui_static.main(["--repo-root", str(empty_repo)])
    assert rc_no_page == 1
    assert "UI page directory does not exist" in capsys.readouterr().err

    # Output path points to an existing directory
    fake_repo = _make_fake_repo(tmp_path / "repo", ("fields",))
    dir_out = tmp_path / "out-dir"
    dir_out.mkdir()
    rc_dir_out = build_ui_static.main(["--repo-root", str(fake_repo), "--output", str(dir_out)])
    assert rc_dir_out == 1
    assert "output path is a directory" in capsys.readouterr().err

    # --check on missing file fails cleanly
    missing_out = tmp_path / "missing.json"
    rc_check_missing = build_ui_static.main(
        ["--repo-root", str(fake_repo), "--output", str(missing_out), "--check"]
    )
    assert rc_check_missing == 1
    assert "output file missing" in capsys.readouterr().err


def test_cli_rejects_unknown_flags_and_check_without_output() -> None:
    unknown = _run_cli("--bogus-flag")
    assert unknown.returncode == 2
    assert "unrecognized arguments" in unknown.stderr

    bad_check = _run_cli("--check")
    assert bad_check.returncode == 2
    assert "--check requires --output" in bad_check.stderr
