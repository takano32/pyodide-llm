"""Unit tests verifying T3161.3.2 script splits: line-count ceilings, hygiene, and import/CLI compatibility."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
SCRIPTS_DIR = ROOT / "scripts"

ENTRY_SCRIPTS = (
    "validate_wgsl.py",
    "gen_schema.py",
    "quantize.py",
    "verify_catalog.py",
)

HELPER_MODULES = (
    "_validate_wgsl_checks.py",
    "_validate_wgsl_budgets.py",
    "_validate_wgsl_runner.py",
    "_gen_schema_render.py",
    "_gen_schema_verify.py",
    "_quantize_bench.py",
    "_verify_catalog_schema.py",
    "_verify_catalog_semantics.py",
)

MAX_ENTRY_LINES = 450


def _load_by_path(name: str, path: Path) -> object:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_entry_scripts_under_line_ceiling() -> None:
    for filename in ENTRY_SCRIPTS:
        path = SCRIPTS_DIR / filename
        assert path.is_file(), f"Missing entry script: {path}"
        line_count = len(path.read_text(encoding="utf-8").splitlines())
        assert line_count < MAX_ENTRY_LINES, f"{filename} has {line_count} lines (must be < {MAX_ENTRY_LINES})"


def test_helper_modules_exist_and_clean() -> None:
    forbidden = ("# noqa", "# type: ignore")
    for filename in (*ENTRY_SCRIPTS, *HELPER_MODULES):
        path = SCRIPTS_DIR / filename
        assert path.is_file(), f"Missing script/helper: {path}"
        text = path.read_text(encoding="utf-8")
        for token in forbidden:
            assert token not in text, f"Forbidden suppression {token!r} found in {filename}"


def test_import_compatibility_package_and_path() -> None:
    from scripts import gen_schema, quantize, validate_wgsl, verify_catalog

    for attr in ("parse_cli_args", "CliOptions", "strip_comments", "strip_valid_subgroups_enable", "validate_static", "main"):
        assert hasattr(validate_wgsl, attr), f"validate_wgsl missing {attr}"
    for attr in ("load_schemas", "generate_targets", "write_generated", "check_generated_drift", "main"):
        assert hasattr(gen_schema, attr), f"gen_schema missing {attr}"
    for attr in ("BENCH_FORMATS", "quantize_dequantize_matrix", "compute_perplexity", "run_ppl_bench", "quantize_checkpoint", "main"):
        assert hasattr(quantize, attr), f"quantize missing {attr}"
    for attr in (
        "CATALOG_PATH",
        "SCHEMA_PATH",
        "VALID_DTYPES",
        "validate_against_schema",
        "validate_catalog_semantics",
        "validate_model_license_and_attribution",
        "verify_catalog",
        "main",
    ):
        assert hasattr(verify_catalog, attr), f"verify_catalog missing {attr}"

    # Verify importlib.util.spec_from_file_location loading matches package-style imports
    for filename in ENTRY_SCRIPTS:
        mod = _load_by_path(f"_t3161_probe_{Path(filename).stem}", SCRIPTS_DIR / filename)
        assert hasattr(mod, "main"), f"Path-loaded {filename} missing main()"


def test_cli_help_exit_codes(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import gen_schema
    import quantize
    import validate_wgsl
    import verify_catalog

    entries = [
        ("validate_wgsl.py", validate_wgsl.main),
        ("gen_schema.py", gen_schema.main),
        ("quantize.py", quantize.main),
        ("verify_catalog.py", verify_catalog.main),
    ]
    for filename, main_fn in entries:
        monkeypatch.setattr(sys, "argv", [str(SCRIPTS_DIR / filename), "--help"])
        try:
            rc = main_fn()
        except SystemExit as exc:
            rc = exc.code
        assert rc in (0, None), f"{filename} --help exited {rc}"
        captured = capsys.readouterr()
        assert captured.out.strip(), f"{filename} --help produced empty stdout"
