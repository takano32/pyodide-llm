"""T2601: Audit and resilience tests for scripts/build_benchmark_tables.py."""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from scripts import build_benchmark_tables as bbt


def _run_cli(*args: str) -> SimpleNamespace:
    stdout = io.StringIO()
    stderr = io.StringIO()
    rc = 0
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        try:
            result = bbt.main(list(args))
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


def _sample_archive(
    *,
    exported_at: str,
    device_key: str,
    device_label: str,
    user_agent: str,
    adapter: str,
    threads: int,
    memory_gb: int,
    tok_s: float,
    gpu_ms: float,
) -> dict[str, Any]:
    return {
        "schemaVersion": 1,
        "exportedAt": exported_at,
        "deviceKey": device_key,
        "deviceLabel": device_label,
        "mode": "quick",
        "environment": {
            "userAgent": user_agent,
            "threads": threads,
            "memory": memory_gb,
        },
        "adapter": {
            "adapter": adapter,
            "maxBufferSize": 2 * 1024 * 1024 * 1024,
        },
        "nextgen": {
            "ratios": {"mxfp4": 3.5, "moe": 2.2, "sparse": 1.8, "vit": 2.9},
        },
        "results": {
            "cpu": {"data": {"decodeTokPerSec": tok_s, "decodeGbPerSec": 18.4}},
            "gpu": {"data": {"layerDecodeMs": gpu_ms, "layerDecodeGbPerSec": 85.0}},
        },
    }


def _populate_bench_dir(bench_dir: Path) -> None:
    bench_dir.mkdir(parents=True, exist_ok=True)
    archives = {
        "2026-12-12-windows.json": _sample_archive(
            exported_at="2026-12-12T10:00:00Z",
            device_key="windows-chrome-rtx-4070",
            device_label="Windows 11 RTX 4070 · 日本語",
            user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/135.0",
            adapter="NVIDIA GeForce RTX 4070",
            threads=16,
            memory_gb=32,
            tok_s=92.5,
            gpu_ms=0.5,
        ),
        "2026-12-11-android.json": _sample_archive(
            exported_at="2026-12-11T09:00:00Z",
            device_key="android-chrome-immortalis-g715",
            device_label="Android Xiaomi 13T Pro",
            user_agent="Mozilla/5.0 (Linux; Android 15; 23078PND5G) Chrome/135.0",
            adapter="ARM Immortalis-G715 MC11",
            threads=8,
            memory_gb=12,
            tok_s=28.0,
            gpu_ms=4.1,
        ),
    }
    for name, payload in archives.items():
        (bench_dir / name).write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )


def test_cli_help_exits_zero_and_lists_flags() -> None:
    proc = _run_cli("--help")
    assert proc.returncode == 0
    assert proc.stderr == ""
    assert "--comparison" in proc.stdout
    assert "--bench-dir" in proc.stdout
    assert "--tables-dir" in proc.stdout
    assert "--output" in proc.stdout


def test_cli_rejects_unknown_argument_cleanly() -> None:
    proc = _run_cli("--not-a-real-flag")
    assert proc.returncode == 2
    assert "unrecognized arguments" in proc.stderr
    assert "Traceback" not in proc.stderr


def test_manifest_deterministic_idempotent_in_tmp_dir(tmp_path: Path) -> None:
    tables_dir = tmp_path / "tables"
    tables_dir.mkdir()
    (tables_dir / "zeta.ts").write_text("export const z = 1;\n", encoding="utf-8")
    (tables_dir / "alpha.ts").write_text("export const a = 1;\n", encoding="utf-8")
    (tables_dir / "mid.ts").write_text("export const m = 1;\n", encoding="utf-8")
    (tables_dir / "ignored.md").write_text("# ignored\n", encoding="utf-8")
    (tables_dir / "dir_named.ts").mkdir()

    out_path = tmp_path / "out" / "manifest.json"
    first = _run_cli("--tables-dir", str(tables_dir), "--output", str(out_path))
    assert first.returncode == 0
    assert first.stderr == ""
    first_bytes = out_path.read_bytes()

    second = _run_cli("--tables-dir", str(tables_dir), "--output", str(out_path))
    assert second.returncode == 0
    assert second.stderr == ""
    second_bytes = out_path.read_bytes()

    assert first_bytes == second_bytes
    text = first_bytes.decode("utf-8")
    assert text.endswith("\n")
    manifest = json.loads(text)
    assert manifest == {
        "count": 3,
        "modes": ["quick", "everything", "gpu"],
        "modules": ["alpha", "mid", "zeta"],
    }


def test_comparison_deterministic_idempotent_and_utf8_in_tmp_dir(tmp_path: Path) -> None:
    bench_dir = tmp_path / "benchmarks"
    _populate_bench_dir(bench_dir)
    out_path = tmp_path / "comparison.json"

    run1 = _run_cli("--comparison", "--bench-dir", str(bench_dir), "--output", str(out_path))
    assert run1.returncode == 0
    assert run1.stderr == ""
    raw1 = out_path.read_bytes()

    run2 = _run_cli("--comparison", "--bench-dir", str(bench_dir), "--output", str(out_path))
    assert run2.returncode == 0
    assert run2.stderr == ""
    raw2 = out_path.read_bytes()

    assert raw1 == raw2
    decoded = raw1.decode("utf-8")
    # UTF-8 characters should be preserved (ensure_ascii=False)
    assert "日本語" in decoded
    payload = json.loads(decoded)
    assert payload["archiveCount"] == 2
    assert list(payload["platforms"].keys()) == ["Android", "Windows"]
    assert len(payload["platforms"]["Android"]) == 1
    assert len(payload["platforms"]["Windows"]) == 1
    assert payload["platforms"]["Windows"][0]["nextgen"] == {
        "mxfp4": 3.5,
        "moe": 2.2,
        "sparse": 1.8,
        "vit": 2.9,
    }
    assert isinstance(payload["comparisonMarkdown"], str)
    assert "Android" in payload["comparisonMarkdown"]
    assert "Windows" in payload["comparisonMarkdown"]


def test_empty_bench_dir_produces_valid_empty_comparison(tmp_path: Path) -> None:
    empty_dir = tmp_path / "empty_bench"
    empty_dir.mkdir()

    proc = _run_cli("--comparison", "--bench-dir", str(empty_dir))
    assert proc.returncode == 0
    assert proc.stderr == ""
    payload = json.loads(proc.stdout)
    assert payload["archiveCount"] == 0
    assert payload["platforms"] == {}
    assert isinstance(payload["comparisonMarkdown"], str)


def test_missing_and_non_directory_paths_fail_cleanly(tmp_path: Path) -> None:
    missing_dir = tmp_path / "does_not_exist"
    regular_file = tmp_path / "not_a_dir.txt"
    regular_file.write_text("hello", encoding="utf-8")

    for args in [
        ("--tables-dir", str(missing_dir)),
        ("--tables-dir", str(regular_file)),
        ("--comparison", "--bench-dir", str(missing_dir)),
        ("--comparison", "--bench-dir", str(regular_file)),
    ]:
        proc = _run_cli(*args)
        assert proc.returncode == 1
        assert proc.stdout == ""
        assert proc.stderr.startswith("error:")
        assert "Traceback" not in proc.stderr


def test_malformed_or_schema_invalid_benchmark_json_fails_cleanly(tmp_path: Path) -> None:
    bad_json_dir = tmp_path / "bad_json"
    bad_json_dir.mkdir()
    (bad_json_dir / "broken.json").write_text("{not valid json", encoding="utf-8")

    proc_json = _run_cli("--comparison", "--bench-dir", str(bad_json_dir))
    assert proc_json.returncode == 1
    assert proc_json.stdout == ""
    assert proc_json.stderr.startswith("error:")
    assert "Traceback" not in proc_json.stderr

    bad_schema_dir = tmp_path / "bad_schema"
    bad_schema_dir.mkdir()
    (bad_schema_dir / "invalid.json").write_text(json.dumps({"schemaVersion": 1}), encoding="utf-8")

    proc_schema = _run_cli("--comparison", "--bench-dir", str(bad_schema_dir))
    assert proc_schema.returncode == 1
    assert proc_schema.stdout == ""
    assert proc_schema.stderr.startswith("error:")
    assert "Traceback" not in proc_schema.stderr


def test_output_path_is_directory_fails_cleanly(tmp_path: Path) -> None:
    tables_dir = tmp_path / "tables"
    tables_dir.mkdir()
    (tables_dir / "one.ts").write_text("export const x = 1;\n", encoding="utf-8")
    out_dir = tmp_path / "existing_dir"
    out_dir.mkdir()

    proc = _run_cli("--tables-dir", str(tables_dir), "--output", str(out_dir))
    assert proc.returncode == 1
    assert proc.stdout == ""
    assert proc.stderr.startswith("error:")
    assert "Traceback" not in proc.stderr


def test_python_api_validation_raises_typed_errors(tmp_path: Path) -> None:
    missing = tmp_path / "missing"
    file_path = tmp_path / "file.txt"
    file_path.write_text("x", encoding="utf-8")

    with pytest.raises(FileNotFoundError):
        bbt.collect_table_manifest(missing)
    with pytest.raises(NotADirectoryError):
        bbt.collect_table_manifest(file_path)
    with pytest.raises(FileNotFoundError):
        bbt.build_platform_comparison_table(missing)
    with pytest.raises(NotADirectoryError):
        bbt.build_platform_comparison_table(file_path)
