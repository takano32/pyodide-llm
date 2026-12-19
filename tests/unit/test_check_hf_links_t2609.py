"""T2609: Audit and resilience tests for scripts/check_hf_links.py (no real network calls)."""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from scripts import check_hf_links as chl


def _run_cli(*args: str) -> SimpleNamespace:
    stdout = io.StringIO()
    stderr = io.StringIO()
    rc = 0
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        try:
            result = chl.main(list(args))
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


def _write_sample_catalog(path: Path) -> Path:
    payload: dict[str, Any] = {
        "models": [
            {
                "id": "model-alpha",
                "hf": {
                    "repo": "org-a/model-alpha-GGUF",
                    "revision": "1111111111111111111111111111111111111111",
                    "weights": "alpha-Q8_0.gguf",
                    "vocabulary": {
                        "repo": "org-a/model-alpha",
                        "revision": "2222222222222222222222222222222222222222",
                        "tokenizer": "tokenizer.json",
                    },
                },
            },
            {
                "id": "model-beta",
                "hf": {
                    "repo": "org-b/model-beta-GGUF",
                    "revision": "3333333333333333333333333333333333333333",
                    "weights": ["beta-00001.gguf", "beta-00002.gguf"],
                    "mmproj": {
                        "repo": "org-b/model-beta-GGUF",
                        "revision": "3333333333333333333333333333333333333333",
                        "file": "mmproj-f16.gguf",
                    },
                },
            },
        ]
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def test_cli_help_and_invalid_numeric_flags() -> None:
    help_proc = _run_cli("--help")
    assert help_proc.returncode == 0
    assert help_proc.stderr == ""
    assert "--catalog" in help_proc.stdout
    assert "--concurrency" in help_proc.stdout
    assert "--timeout" in help_proc.stdout
    assert "--limit" in help_proc.stdout
    assert "--dry-run" in help_proc.stdout

    for bad_args in [
        ("--unknown-flag",),
        ("--concurrency", "0"),
        ("--concurrency", "-2"),
        ("--timeout", "0"),
        ("--timeout", "-500"),
        ("--limit", "-1"),
    ]:
        proc = _run_cli(*bad_args)
        assert proc.returncode == 2
        assert proc.stdout == ""
        assert "Traceback" not in proc.stderr


def test_cli_dry_run_is_deterministic_and_idempotent(tmp_path: Path) -> None:
    catalog_path = _write_sample_catalog(tmp_path / "models.json")

    first = _run_cli("--catalog", str(catalog_path), "--dry-run", "--json")
    second = _run_cli("--catalog", str(catalog_path), "--dry-run", "--json")
    assert first.returncode == 0
    assert second.returncode == 0
    assert first.stderr == ""
    assert first.stdout == second.stdout

    parsed = json.loads(first.stdout)
    assert parsed["checked"] == 0
    assert parsed["targets"] == 5
    assert len(parsed["sample"]) == 3

    limited = _run_cli("--catalog", str(catalog_path), "--dry-run", "--json", "--limit", "2")
    assert limited.returncode == 0
    assert json.loads(limited.stdout)["targets"] == 2


def test_cli_missing_or_invalid_catalog_fails_cleanly(tmp_path: Path) -> None:
    missing = tmp_path / "missing.json"
    dir_path = tmp_path / "a_dir"
    dir_path.mkdir()
    bad_json = tmp_path / "broken.json"
    bad_json.write_text("{not json", encoding="utf-8")
    bad_root = tmp_path / "list.json"
    bad_root.write_text("[]", encoding="utf-8")
    bad_models = tmp_path / "bad_models.json"
    bad_models.write_text(json.dumps({"models": "not-a-list"}), encoding="utf-8")

    for bad_path in [missing, dir_path, bad_json, bad_root, bad_models]:
        proc = _run_cli("--catalog", str(bad_path), "--dry-run")
        assert proc.returncode == 1
        assert proc.stdout == ""
        assert proc.stderr.startswith("check_hf_links: error:")
        assert "Traceback" not in proc.stderr


def test_http_200_302_403_404_and_exception_classification_and_retries() -> None:
    assert chl.classify_status(200) == (True, "ok", "HTTP 200", None)
    assert chl.classify_status(
        302,
        location="https://cdn-lfs.hf.co/blobs/abc",
        expected_repo="org-a/model-alpha",
    ) == (True, "ok", "HTTP 302", None)
    assert chl.classify_status(
        307,
        location="https://huggingface.co/new-org/renamed-model/resolve/main/file.gguf",
        expected_repo="org-a/model-alpha",
    ) == (
        True,
        "redirect",
        "HTTP 307 (repo redirected: org-a/model-alpha -> new-org/renamed-model)",
        "new-org/renamed-model",
    )
    assert chl.classify_status(403, error_header="GatedRepo") == (
        False,
        "gated",
        "HTTP 403 (GatedRepo)",
        None,
    )
    assert chl.classify_status(404) == (False, "missing", "HTTP 404 (not found)", None)
    assert chl.classify_status(503) == (False, "error", "HTTP 503", None)

    target = chl.HfTarget(
        url="https://huggingface.co/org-a/model-alpha/resolve/main/a.gguf",
        repo="org-a/model-alpha",
        revision="main",
        file="a.gguf",
        kinds=["weights"],
        modelIds=["model-alpha"],
    )

    # 404 should not retry; transient 503 / network error should retry once
    calls_404 = 0

    def probe_404(_url: str, _timeout: float) -> tuple[int, str | None, str | None]:
        nonlocal calls_404
        calls_404 += 1
        return (404, None, None)

    outcome_404 = chl.probe_target(target, retries=2, probe_fn=probe_404)
    assert calls_404 == 1
    assert outcome_404.ok is False
    assert outcome_404.category == "missing"

    calls_flaky = 0

    def probe_flaky(_url: str, _timeout: float) -> tuple[int, str | None, str | None]:
        nonlocal calls_flaky
        calls_flaky += 1
        if calls_flaky == 1:
            raise TimeoutError("simulated timeout")
        return (200, None, None)

    outcome_recovered = chl.probe_target(target, retries=1, probe_fn=probe_flaky)
    assert calls_flaky == 2
    assert outcome_recovered.ok is True
    assert outcome_recovered.status == 200

    def probe_always_error(_url: str, _timeout: float) -> tuple[int, str | None, str | None]:
        raise ConnectionError("network down")

    outcome_err = chl.probe_target(target, retries=1, probe_fn=probe_always_error)
    assert outcome_err.ok is False
    assert outcome_err.status == 0
    assert outcome_err.category == "error"
    assert "network down" in outcome_err.detail


def test_main_mocked_probe_deterministic_json_out_and_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    catalog_path = _write_sample_catalog(tmp_path / "models.json")
    json_out = tmp_path / "out" / "report.json"
    summary_path = tmp_path / "step_summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary_path))

    def ok_probe(url: str, _timeout: float) -> tuple[int, str | None, str | None]:
        if "alpha-Q8_0.gguf" in url:
            return (
                301,
                None,
                "https://huggingface.co/new-org/model-alpha-GGUF/resolve/main/alpha-Q8_0.gguf",
            )
        return (200, None, None)

    chl.main(
        [
            "--catalog",
            str(catalog_path),
            "--concurrency",
            "2",
            "--json",
            "--summary",
            "--json-out",
            str(json_out),
        ],
        probe_fn=ok_probe,
    )
    out1 = capsys.readouterr().out
    bytes1 = json_out.read_bytes()

    chl.main(
        [
            "--catalog",
            str(catalog_path),
            "--concurrency",
            "4",
            "--json",
            "--json-out",
            str(json_out),
        ],
        probe_fn=ok_probe,
    )
    out2 = capsys.readouterr().out
    bytes2 = json_out.read_bytes()

    assert out1 == out2
    assert bytes1 == bytes2
    report = json.loads(bytes1.decode("utf-8"))
    assert report["checked"] == 5
    assert report["ok"] == 5
    assert report["failed"] == 0
    assert report["warned"] == 1
    assert report["gated"] == 0
    assert summary_path.exists()
    summary_text = summary_path.read_text(encoding="utf-8")
    assert "## Hugging Face Catalog Link Check" in summary_text
    assert "new-org/model-alpha-GGUF" in summary_text


def test_main_exits_nonzero_on_404_or_directory_json_out(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    catalog_path = _write_sample_catalog(tmp_path / "models.json")
    json_out = tmp_path / "fail-report.json"

    def failing_probe(url: str, _timeout: float) -> tuple[int, str | None, str | None]:
        if "beta-00002.gguf" in url:
            return (404, None, None)
        if "tokenizer.json" in url:
            return (403, "GatedRepo", None)
        return (200, None, None)

    with pytest.raises(SystemExit) as exc_info:
        chl.main(
            ["--catalog", str(catalog_path), "--concurrency", "2", "--json-out", str(json_out)],
            probe_fn=failing_probe,
        )
    assert exc_info.value.code == 1
    captured = capsys.readouterr()
    assert "3/5 ok, 0 redirected, 2 failed (gated: 1)" in captured.out
    report = json.loads(json_out.read_text(encoding="utf-8"))
    assert report["failed"] == 2
    assert report["gated"] == 1

    # Passing an existing directory to --json-out fails cleanly without traceback
    out_dir = tmp_path / "existing_dir"
    out_dir.mkdir()
    with pytest.raises(SystemExit) as dir_exc:
        chl.main(
            ["--catalog", str(catalog_path), "--json-out", str(out_dir)],
            probe_fn=lambda _u, _t: (200, None, None),
        )
    assert dir_exc.value.code == 1
    err_out = capsys.readouterr().err
    assert "check_hf_links: error: Output path is a directory" in err_out


def test_probe_target_falls_back_to_safetensors_index_json_for_sharded_models() -> None:
    target = chl.HfTarget(
        url="https://huggingface.co/org-s/sharded-3b/resolve/main/model.safetensors",
        repo="org-s/sharded-3b",
        revision="main",
        file="model.safetensors",
        kinds=["weights"],
        modelIds=["sharded-3b"],
    )
    probed: list[str] = []

    def sharded_probe(url: str, _timeout: float) -> tuple[int, str | None, str | None]:
        probed.append(url)
        if url.endswith("/model.safetensors.index.json"):
            return (200, None, None)
        return (404, None, None)

    outcome = chl.probe_target(target, retries=1, probe_fn=sharded_probe)
    assert outcome.ok is True
    assert outcome.status == 200
    assert outcome.category == "ok"
    assert "model.safetensors.index.json" in outcome.detail
    assert len(probed) == 2

    # When neither model.safetensors nor model.safetensors.index.json exists, still fails as missing.
    missing_outcome = chl.probe_target(target, retries=1, probe_fn=lambda _u, _t: (404, None, None))
    assert missing_outcome.ok is False
    assert missing_outcome.category == "missing"


def test_parse_retry_after_and_http_429_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    assert chl.parse_retry_after({"retry-after": "42"}) == 42.0
    assert chl.parse_retry_after({"ratelimit": '"resolvers";r=0;t=125'}) == 125.0
    assert chl.parse_retry_after({"retry-after": "not-a-number"}) is None
    assert chl.parse_retry_after(None) is None

    monkeypatch.setenv("HF_TOKEN", "hf_test_secret_token")
    hdrs = chl._build_request_headers()
    assert hdrs["Authorization"] == "Bearer hf_test_secret_token"
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    assert "Authorization" not in chl._build_request_headers()

    target = chl.HfTarget(
        url="https://huggingface.co/org-r/model-r/resolve/main/tokenizer.json",
        repo="org-r/model-r",
        revision="main",
        file="tokenizer.json",
        kinds=["vocabulary"],
        modelIds=["model-r"],
    )
    sleeps: list[float] = []
    calls = 0

    def probe_429_then_ok(_url: str, _timeout: float) -> tuple[int, str | None, str | None, float | None]:
        nonlocal calls
        calls += 1
        if calls == 1:
            return (429, "rate limited", None, 12.0)
        if calls == 2:
            return (429, "rate limited", None, None)
        return (200, None, None, None)

    outcome = chl.probe_target(
        target,
        retries=0,
        rate_limit_retries=3,
        rate_limit_backoff_s=10.0,
        sleep_fn=sleeps.append,
        probe_fn=probe_429_then_ok,
    )
    assert outcome.ok is True
    assert outcome.status == 200
    assert calls == 3
    assert sleeps == [12.0, 20.0]

    # Exhausting rate_limit_retries returns the 429 error outcome
    sleeps_exhausted: list[float] = []
    exhausted = chl.probe_target(
        target,
        retries=0,
        rate_limit_retries=2,
        rate_limit_backoff_s=5.0,
        sleep_fn=sleeps_exhausted.append,
        probe_fn=lambda _u, _t: (429, "still limited", None),
    )
    assert exhausted.ok is False
    assert exhausted.status == 429
    assert exhausted.category == "error"
    assert sleeps_exhausted == [5.0, 10.0]
