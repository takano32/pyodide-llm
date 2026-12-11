"""tests/unit/test_hf_mirror_retry.py (T1129):
Integration tests for HF 429 rate-limit (Retry-After), 502/503 transient failure backoff,
and automatic mirror failover in convert/hf_mirror.py.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src/python"))

from convert.hf_mirror import DEFAULT_HF_ENDPOINT, fetch_with_mirror_retry


def test_429_respects_retry_after_and_succeeds():
    calls: list[str] = []
    sleeps: list[float] = []
    responses = [
        (429, b"", {"Retry-After": "1.5"}),
        (200, b"weights-ok", {}),
    ]

    def fetcher(url: str):
        calls.append(url)
        return responses.pop(0)

    body, ep = fetch_with_mirror_retry(
        "org/model",
        "model.gguf",
        fetcher=fetcher,
        endpoints=[DEFAULT_HF_ENDPOINT],
        max_retries=2,
        sleeper=sleeps.append,
    )
    assert body == b"weights-ok"
    assert ep == DEFAULT_HF_ENDPOINT
    assert len(calls) == 2
    assert sleeps == [1.5]


def test_502_503_exhausts_primary_and_fails_over_to_mirror():
    calls: list[str] = []
    sleeps: list[float] = []
    mirror = "https://hf-mirror.example"

    def fetcher(url: str):
        calls.append(url)
        if url.startswith(DEFAULT_HF_ENDPOINT):
            return (503 if len(calls) == 1 else 502, b"bad gateway", None)
        return (200, b"from-mirror", None)

    body, ep = fetch_with_mirror_retry(
        "org/model",
        "config.json",
        fetcher=fetcher,
        endpoints=[DEFAULT_HF_ENDPOINT, mirror],
        max_retries=1,
        base_delay=0.1,
        sleeper=sleeps.append,
    )
    assert body == b"from-mirror"
    assert ep == mirror
    assert len(calls) == 3
    assert sleeps == [0.1]


def test_non_retryable_404_fails_immediately_and_exhaustion_reports_mirrors():
    sleeps: list[float] = []
    with pytest.raises(RuntimeError, match="non-retryable HTTP 404"):
        fetch_with_mirror_retry(
            "org/missing",
            "model.gguf",
            fetcher=lambda _u: (404, b"not found", None),
            sleeper=sleeps.append,
        )
    assert sleeps == []

    with pytest.raises(RuntimeError, match=r"exhausting mirrors.*last HTTP 503"):
        fetch_with_mirror_retry(
            "org/model",
            "model.gguf",
            fetcher=lambda _u: (503, b"unavailable", None),
            endpoints=[DEFAULT_HF_ENDPOINT, "https://backup.example"],
            max_retries=1,
            base_delay=0.01,
            sleeper=sleeps.append,
        )
    assert len(sleeps) == 2


def test_unsafe_fallback_mirror_rejected_before_fetch():
    called = False

    def fetcher(_u: str):
        nonlocal called
        called = True
        return (200, b"", None)

    with pytest.raises(ValueError, match="Disallowed HF mirror"):
        fetch_with_mirror_retry(
            "org/model",
            "model.gguf",
            fetcher=fetcher,
            endpoints=[DEFAULT_HF_ENDPOINT, "http://evil.example"],
        )
    assert not called
