"""tests/unit/test_verify_catalog_t2625.py (T2625):
Audit tests for `scripts/verify_catalog.py` covering CLI argument validation,
error handling, deterministic output, and idempotency using `tmp_path`.
"""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from scripts import verify_catalog

SHA_A = "a" * 40
SHA_B = "b" * 40


def _make_valid_catalog() -> dict[str, Any]:
    return {
        "version": 1,
        "defaultModel": "hf-demo-1b",
        "groups": {
            "site": "Built-in",
            "original": "Original",
            "hf": "Hugging Face",
        },
        "formerIds": {
            "legacy-demo-1b": "hf-demo-1b",
        },
        "licenses": {
            "example/demo-1b": "Apache License 2.0",
            "example/demo-1b-gguf": "Apache License 2.0",
        },
        "notices": {},
        "licenseTexts": {},
        "models": [
            {
                "group": "hf",
                "id": "hf-demo-1b",
                "name": "Example Demo 1B",
                "note": "answers questions · English · fetches 1.0 GB (GGUF) → int8 1.0 GB",
                "japanese": False,
                "original": "example/demo-1b",
                "hf": {
                    "repo": "example/demo-1b-gguf",
                    "revision": SHA_A,
                    "weights": "demo-1b.Q8_0.gguf",
                    "vocabulary": {
                        "repo": "example/demo-1b",
                        "revision": SHA_B,
                        "tokenizer": "tokenizer.json",
                    },
                },
                "download": 1_000_000_000,
                "converted": 1_000_000_000,
                "conversion": {},
                "options": {},
                "generation": {
                    "steps": 0,
                    "temperature": 0.7,
                },
                "prompt": "Hello",
                "placeholder": "Ask anything",
                "family": "demo",
                "architecture": "llama",
                "params_b": 1,
                "context_length": 2048,
            }
        ],
    }


def _write_json(path: Path, payload: Any) -> Path:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def _run_cli(*args: str) -> SimpleNamespace:
    stdout = io.StringIO()
    stderr = io.StringIO()
    rc = 0
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        try:
            result = verify_catalog.main(list(args))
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


def test_cli_valid_catalog_pass_and_idempotency(tmp_path: Path) -> None:
    catalog_file = _write_json(tmp_path / "models.json", _make_valid_catalog())
    before_bytes = catalog_file.read_bytes()

    r1 = _run_cli("--catalog", str(catalog_file), "--schema", str(verify_catalog.SCHEMA_PATH))
    r2 = _run_cli("--catalog", str(catalog_file), "--schema", str(verify_catalog.SCHEMA_PATH))

    assert r1.returncode == 0
    assert r2.returncode == 0
    assert r1.stdout == r2.stdout
    assert r1.stderr == ""
    assert "verify_catalog: ok (1 models, default=hf-demo-1b)" in r1.stdout
    # Idempotency: input file is untouched and no extra files are created
    assert catalog_file.read_bytes() == before_bytes
    assert list(tmp_path.iterdir()) == [catalog_file]


def test_cli_json_output_is_deterministic(tmp_path: Path) -> None:
    catalog_file = _write_json(tmp_path / "models.json", _make_valid_catalog())

    r1 = _run_cli("--catalog", str(catalog_file), "--json")
    r2 = _run_cli("--catalog", str(catalog_file), "--json")

    assert r1.returncode == 0
    assert r1.stdout == r2.stdout
    assert r1.stderr == ""
    data = json.loads(r1.stdout)
    assert data == {"defaultModel": "hf-demo-1b", "ok": True, "totalModels": 1}


def test_cli_rejects_unknown_argument() -> None:
    res = _run_cli("--unknown-flag-t2625")
    assert res.returncode == 2
    assert "unrecognized arguments" in res.stderr


def test_cli_help_exits_zero() -> None:
    res = _run_cli("--help")
    assert res.returncode == 0
    assert "--catalog" in res.stdout
    assert "--schema" in res.stdout
    assert "--json" in res.stdout


def test_cli_missing_catalog_or_schema_returns_nonzero(tmp_path: Path) -> None:
    missing_catalog = tmp_path / "does-not-exist.json"
    res_cat = _run_cli("--catalog", str(missing_catalog))
    assert res_cat.returncode == 1
    assert "verify_catalog: error:" in res_cat.stderr

    valid_catalog = _write_json(tmp_path / "models.json", _make_valid_catalog())
    missing_schema = tmp_path / "missing-schema.json"
    res_schema = _run_cli("--catalog", str(valid_catalog), "--schema", str(missing_schema))
    assert res_schema.returncode == 1
    assert "verify_catalog: error:" in res_schema.stderr


def test_cli_malformed_json_returns_nonzero_and_json_error(tmp_path: Path) -> None:
    bad_json = tmp_path / "broken.json"
    bad_json.write_text("{not valid json", encoding="utf-8")

    res_text = _run_cli("--catalog", str(bad_json))
    assert res_text.returncode == 1
    assert "verify_catalog: error:" in res_text.stderr

    res_json = _run_cli("--catalog", str(bad_json), "--json")
    assert res_json.returncode == 1
    payload = json.loads(res_json.stdout)
    assert payload["ok"] is False
    assert isinstance(payload["error"], str) and len(payload["error"]) > 0


def test_cli_invalid_schema_and_semantic_errors_detected(tmp_path: Path) -> None:
    # 1. Schema violation: missing required top-level key
    bad_schema_catalog = _make_valid_catalog()
    del bad_schema_catalog["defaultModel"]
    p_schema = _write_json(tmp_path / "bad_schema.json", bad_schema_catalog)
    r_schema = _run_cli("--catalog", str(p_schema))
    assert r_schema.returncode == 1
    assert "failed schema validation" in r_schema.stderr

    # 2. Semantic violation: unpinned revision & missing license
    bad_sem_catalog = _make_valid_catalog()
    bad_sem_catalog["models"][0]["hf"]["revision"] = "main"
    p_sem = _write_json(tmp_path / "bad_sem.json", bad_sem_catalog)
    r_sem = _run_cli("--catalog", str(p_sem))
    assert r_sem.returncode == 1
    assert "failed semantic validation" in r_sem.stderr
    assert "40-char commit SHA" in r_sem.stderr


def test_semantic_error_order_is_deterministic_regardless_of_key_order(tmp_path: Path) -> None:
    cat_a = _make_valid_catalog()
    cat_a["formerIds"] = {"old-z": "missing-z", "old-a": "missing-a"}

    cat_b = _make_valid_catalog()
    cat_b["formerIds"] = {"old-a": "missing-a", "old-z": "missing-z"}

    p_a = _write_json(tmp_path / "cat_a.json", cat_a)
    p_b = _write_json(tmp_path / "cat_b.json", cat_b)

    r_a = _run_cli("--catalog", str(p_a), "--json")
    r_b = _run_cli("--catalog", str(p_b), "--json")

    assert r_a.returncode == 1
    assert r_b.returncode == 1
    assert r_a.stdout == r_b.stdout


def test_main_in_process_returns_zero_on_real_catalog(capsys: pytest.CaptureFixture[str]) -> None:
    rc = verify_catalog.main([])
    captured = capsys.readouterr()
    assert rc == 0
    assert captured.err == ""
    assert captured.out.startswith("verify_catalog: ok (")
