"""tests/unit/test_export_catalog.py (T3136.1.1): Unit tests for scripts/export_catalog.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import export_catalog


def test_parse_cli_args_valid_and_invalid(tmp_path: Path) -> None:
    assert export_catalog.parse_cli_args([]) == export_catalog.CliOptions(
        help=False, output_path=export_catalog.CATALOG_PATH
    )
    assert export_catalog.parse_cli_args(["--help"]).help is True
    assert export_catalog.parse_cli_args(["-h"]).help is True

    custom = tmp_path / "custom.json"
    assert export_catalog.parse_cli_args(["-o", str(custom)]).output_path == custom.resolve()
    assert export_catalog.parse_cli_args([f"--output={custom}"]).output_path == custom.resolve()

    for bad in (["--unknown"], ["positional"], ["--output"], ["-o"], ["--output="], ["--output", "--help"]):
        with pytest.raises(ValueError):
            export_catalog.parse_cli_args(bad)


def test_strip_undefined_recursive() -> None:
    assert export_catalog.strip_undefined(
        {"keep": 1, "drop": None, "nested": {"a": "x", "b": None}, "list": [{"c": True, "d": None}]}
    ) == {"keep": 1, "nested": {"a": "x"}, "list": [{"c": True}]}


def test_export_catalog_deterministic_and_errors(tmp_path: Path) -> None:
    out_path = tmp_path / "nested" / "models.json"
    s1 = export_catalog.export_catalog(out_path)
    b1 = out_path.read_bytes()
    s2 = export_catalog.export_catalog(out_path)
    b2 = out_path.read_bytes()

    assert s1 == s2
    assert b1 == b2
    assert b1.endswith(b"\n")
    assert s1["totalModels"] > 0
    assert s1["hfModels"] > 0
    assert json.loads(b1.decode("utf-8")) == json.loads(export_catalog.CATALOG_PATH.read_text("utf-8"))

    with pytest.raises(ValueError, match="must not be empty"):
        export_catalog.export_catalog("")
    with pytest.raises(ValueError, match="Output path is a directory"):
        export_catalog.export_catalog(tmp_path)
