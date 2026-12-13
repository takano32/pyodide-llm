"""T2859: Unit tests for read-only mounted CSV/JSON attachment analysis in tools_sandbox.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "python"))

from engine.tools_sandbox import (
    SandboxSecurityError,
    execute_python_sandbox,
    validate_python_ast,
)


def test_ro_mounted_csv_data_analysis_with_csv_module(tmp_path: Path) -> None:
    csv_path = tmp_path / "sales.csv"
    original_csv = "region,units,revenue\nTokyo,10,2500\nOsaka,5,1250\nTokyo,7,1750\n"
    csv_path.write_text(original_csv, encoding="utf-8")

    code = """
import csv
with open("sales.csv", "r", encoding="utf-8") as fh:
    rows = list(csv.DictReader(fh))
tokyo_rev = sum(int(r["revenue"]) for r in rows if r["region"] == "Tokyo")
total_units = sum(int(r["units"]) for r in rows)
print(f"tokyo_rev={tokyo_rev},total_units={total_units}")
{"tokyo_rev": tokyo_rev, "total_units": total_units}
"""
    res = execute_python_sandbox(code, ro_mounts={"sales.csv": csv_path})
    assert res.ok, res.error
    assert "tokyo_rev=4250,total_units=22" in res.stdout
    assert "'tokyo_rev': 4250" in res.result_repr
    assert csv_path.read_text(encoding="utf-8") == original_csv


def test_ro_mounted_json_data_analysis_and_attachment_helpers(tmp_path: Path) -> None:
    json_path = tmp_path / "metrics.json"
    payload = {"models": [{"id": "a", "tok_s": 42.5}, {"id": "b", "tok_s": 17.5}]}
    raw_json = json.dumps(payload)
    json_path.write_text(raw_json, encoding="utf-8")

    code = """
import json, statistics
files = list_attachments()
with open("/data/metrics.json", "rb") as fh:
    data = json.loads(fh.read().decode("utf-8"))
avg = statistics.mean(m["tok_s"] for m in data["models"])
text = read_attachment("data/metrics.json")
print(files, avg, len(text) > 0)
"""
    res = execute_python_sandbox(code, ro_mounts={"data/metrics.json": json_path})
    assert res.ok, res.error
    assert "['data/metrics.json'] 30.0 True" in res.stdout
    assert json_path.read_text(encoding="utf-8") == raw_json


@pytest.mark.parametrize("mode", ["w", "a", "x", "r+", "w+", "wb", "ab", "rb+"])
def test_blocks_write_modes_on_ro_mounted_attachments(tmp_path: Path, mode: str) -> None:
    csv_path = tmp_path / "data.csv"
    csv_path.write_text("k,v\nx,1\n", encoding="utf-8")

    code = f'open("data.csv", {mode!r})'
    res = execute_python_sandbox(code, ro_mounts={"data.csv": csv_path})
    assert not res.ok
    assert "SandboxSecurityError" in res.error
    assert "read-only" in res.error
    assert csv_path.read_text(encoding="utf-8") == "k,v\nx,1\n"


@pytest.mark.parametrize(
    "bad_path",
    [
        "../secret.csv",
        "sub/../../etc/passwd",
        "/etc/passwd",
        "dir\\data.csv",
        "data.csv\x00.txt",
    ],
)
def test_blocks_path_traversal_and_unmounted_paths(tmp_path: Path, bad_path: str) -> None:
    csv_path = tmp_path / "data.csv"
    csv_path.write_text("k,v\nx,1\n", encoding="utf-8")

    res = execute_python_sandbox(f"open({bad_path!r}, 'r')", ro_mounts={"data.csv": csv_path})
    assert not res.ok
    assert ("SandboxSecurityError" in res.error) or ("FileNotFoundError" in res.error)


def test_blocks_integer_fd_open_and_unmounted_default_open() -> None:
    assert validate_python_ast("open('/etc/passwd').read()") != []
    res_default = execute_python_sandbox("open('/etc/passwd').read()")
    assert not res_default.ok
    assert "Forbidden builtin or identifier: 'open'" in res_default.error

    res_fd = execute_python_sandbox("open(0)", ro_mounts={"data.csv": b"a,b\n1,2\n"})
    assert not res_fd.ok
    assert "SandboxSecurityError" in res_fd.error


def test_rejects_unsafe_mount_keys_and_missing_source(tmp_path: Path) -> None:
    with pytest.raises(SandboxSecurityError):
        execute_python_sandbox("1+1", ro_mounts={"../escape.csv": "a,b\n1,2\n"})

    with pytest.raises(FileNotFoundError):
        execute_python_sandbox("1+1", ro_mounts={"missing.csv": tmp_path / "does_not_exist.csv"})
