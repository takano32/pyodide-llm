"""tests/unit/test_validate_wgsl.py (T3136.1.1): Unit tests for scripts/validate_wgsl.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import validate_wgsl


def test_parse_cli_args() -> None:
    assert validate_wgsl.parse_cli_args([]) == validate_wgsl.CliOptions()
    assert validate_wgsl.parse_cli_args(["--strict-naga", "--json"]) == validate_wgsl.CliOptions(
        strict_naga=True, json=True
    )
    assert validate_wgsl.parse_cli_args(["-h"]).help is True
    with pytest.raises(ValueError, match="unknown argument"):
        validate_wgsl.parse_cli_args(["--bogus"])


def test_strip_comments_nested() -> None:
    src = "a // line\n/* outer /* inner */ still */ b"
    assert validate_wgsl.strip_comments(src) == "a \n b"


def test_strip_valid_subgroups_enable() -> None:
    assert (
        validate_wgsl.strip_valid_subgroups_enable("enable f16, subgroups;\n@compute @workgroup_size(1) fn main() {}")
        == "enable f16;\n@compute @workgroup_size(1) fn main() {}"
    )
    assert (
        validate_wgsl.strip_valid_subgroups_enable(
            "enable subgroups;\nrequires subgroup_id;\n@compute @workgroup_size(1) fn main() {}"
        )
        == "// enable subgroups;\n// requires subgroup_id;\n@compute @workgroup_size(1) fn main() {}"
    )
    assert validate_wgsl.strip_valid_subgroups_enable("enable subgroup;\nfn main() {}") is None


def test_validate_static_and_cli_json(capsys: pytest.CaptureFixture[str]) -> None:
    bad = validate_wgsl.validate_static(
        {"name": "broken", "kind": "shader", "code": "@compute @workgroup_size(64) fn main() { let x = 1u;"}
    )
    assert any("unclosed '{'" in err["message"] for err in bad)

    rc = validate_wgsl.main(["--json"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True
    assert out["shaders"] > 300
    assert out["modules"] > 20
    assert out["errors"] == []
