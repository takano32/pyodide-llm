"""Unit tests for T2604: CLI argument validation, error handling, deterministic output,
and idempotency of scripts/build_models_facts.py."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = ROOT / "scripts" / "build_models_facts.py"
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import build_models_facts


def _write_sample_catalog(path: Path) -> Path:
    payload = {
        "version": 2,
        "defaultModel": "tiny-lm",
        "licenses": {
            "org-b/model-b": "MIT License",
            "org-a/model-a": "Apache License 2.0",
        },
        "models": [
            {"id": "tiny-lm", "japanese": True},
            {
                "id": "hf-think-vision",
                "group": "hf",
                "japanese": True,
                "thinks": True,
                "hf": {
                    "repo": "org-a/model-a",
                    "mmproj": {"file": "mmproj.gguf", "bytes": 12345},
                },
            },
            {
                "id": "orig-en",
                "group": "original",
                "japanese": False,
            },
        ],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def test_build_models_facts_is_deterministic_and_sorted(tmp_path: Path) -> None:
    catalog_path = _write_sample_catalog(tmp_path / "models.json")

    first = build_models_facts.build_models_facts(catalog_path)
    second = build_models_facts.build_models_facts(catalog_path)

    assert first == second
    assert first == {
        "version": 2,
        "defaultModel": "tiny-lm",
        "totalModels": 3,
        "byGroup": {"hf": 1, "original": 1, "site": 1},
        "japaneseCount": 2,
        "thinkingCount": 1,
        "visionCount": 1,
        "licenseKeys": ["org-a/model-a", "org-b/model-b"],
    }
    assert list(first["byGroup"].keys()) == ["hf", "original", "site"]
    assert build_models_facts.serialize_models_facts(first) == (
        build_models_facts.serialize_models_facts(second)
    )


def test_cli_output_generation_idempotency_and_check_mode(tmp_path: Path) -> None:
    catalog_path = _write_sample_catalog(tmp_path / "models.json")
    out_path = tmp_path / "nested" / "facts.json"

    rc1 = build_models_facts.main(["--catalog", str(catalog_path), "--output", str(out_path)])
    assert rc1 == 0
    assert out_path.is_file()
    first_bytes = out_path.read_bytes()
    first_mtime_ns = out_path.stat().st_mtime_ns

    # Second run is byte-for-byte identical and avoids rewriting unchanged file.
    rc2 = build_models_facts.main(["--catalog", str(catalog_path), "--output", str(out_path)])
    assert rc2 == 0
    assert out_path.read_bytes() == first_bytes
    assert out_path.stat().st_mtime_ns == first_mtime_ns

    # --check succeeds when up to date and fails on drift.
    rc_check_ok = build_models_facts.main(
        ["--catalog", str(catalog_path), "--output", str(out_path), "--check"]
    )
    assert rc_check_ok == 0

    out_path.write_text('{"stale": true}\n', encoding="utf-8")
    rc_check_drift = build_models_facts.main(
        ["--catalog", str(catalog_path), "--output", str(out_path), "--check"]
    )
    assert rc_check_drift == 1


def test_cli_json_stdout_matches_serialized_facts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    catalog_path = _write_sample_catalog(tmp_path / "models.json")
    rc = build_models_facts.main(["--catalog", str(catalog_path), "--json"])
    assert rc == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    parsed = json.loads(captured.out)
    assert parsed == build_models_facts.build_models_facts(catalog_path)
    assert captured.out.endswith("\n")


@pytest.mark.parametrize(
    ("raw_content", "expected_error"),
    [
        ("{not valid json", "Invalid JSON"),
        ("[]", "Catalog root must be a JSON object"),
        ('{"models": "bad"}', "Catalog 'models' must be a JSON array"),
        ('{"models": [], "licenses": []}', "Catalog 'licenses' must be a JSON object"),
        ('{"models": ["not-a-dict"]}', "Catalog model entry at index 0 must be a JSON object"),
        ('{"models": [{"group": 123}]}', "Catalog model group at index 0 must be a string"),
    ],
)
def test_corrupt_or_malformed_catalog_fails_cleanly(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    raw_content: str,
    expected_error: str,
) -> None:
    bad_path = tmp_path / "bad.json"
    bad_path.write_text(raw_content, encoding="utf-8")

    with pytest.raises(ValueError, match=expected_error):
        build_models_facts.build_models_facts(bad_path)

    rc = build_models_facts.main(["--catalog", str(bad_path)])
    assert rc == 1
    captured = capsys.readouterr()
    assert expected_error in captured.err


def test_missing_catalog_and_invalid_cli_arguments(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    missing = tmp_path / "does-not-exist.json"
    with pytest.raises(FileNotFoundError):
        build_models_facts.build_models_facts(missing)

    rc_missing = build_models_facts.main(["--catalog", str(missing)])
    assert rc_missing == 1
    assert "Catalog file not found" in capsys.readouterr().err

    # --check without --output is rejected cleanly by argparse (exit code 2).
    with pytest.raises(SystemExit) as exc_info:
        build_models_facts.main(["--check"])
    assert exc_info.value.code == 2

    # Unknown CLI flag is rejected cleanly by argparse (exit code 2).
    with pytest.raises(SystemExit) as unknown_exc:
        build_models_facts.main(["--unknown-flag"])
    assert unknown_exc.value.code == 2


def test_subprocess_cli_on_repo_catalog_and_tmp_output(tmp_path: Path) -> None:
    out_path = tmp_path / "repo_facts.json"
    proc = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "--output", str(out_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert proc.stdout.startswith("build_models_facts: ok (")
    data = json.loads(out_path.read_text(encoding="utf-8"))
    assert data["totalModels"] > 100
    assert data["japaneseCount"] > 0
    assert data["licenseKeys"] == sorted(data["licenseKeys"])
