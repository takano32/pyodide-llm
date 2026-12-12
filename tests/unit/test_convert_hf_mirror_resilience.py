"""T1538: Resilience, boundary-value, and malformed/corrupted-input unit tests for convert/hf_mirror.py."""

from __future__ import annotations

from typing import Any

import pytest
from convert.hf_mirror import (
    DEFAULT_HF_ENDPOINT,
    _parse_retry_after,
    fetch_with_mirror_retry,
    is_custom_mirror,
    resolve_hf_url,
    validate_hf_endpoint,
)

# ---------------------------------------------------------------------------
# validate_hf_endpoint & is_custom_mirror
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, DEFAULT_HF_ENDPOINT),
        ("", DEFAULT_HF_ENDPOINT),
        ("   \t  ", DEFAULT_HF_ENDPOINT),
        ("HTTPS://HUGGINGFACE.CO/", DEFAULT_HF_ENDPOINT),
        ("https://hf-mirror.com///", "https://hf-mirror.com"),
        ("http://localhost:8080/prefix/", "http://localhost:8080/prefix"),
        ("http://127.0.0.1:1/hf", "http://127.0.0.1:1/hf"),
        ("http://[::1]:65535/mirror/", "http://[::1]:65535/mirror"),
        ("https://mirror.example.com:443/v1", "https://mirror.example.com:443/v1"),
    ],
)
def test_validate_hf_endpoint_valid_boundaries(raw: str | None, expected: str) -> None:
    assert validate_hf_endpoint(raw) == expected


@pytest.mark.parametrize("bad_type", [123, b"https://hf-mirror.com", ["https://hf-mirror.com"], {}])
def test_validate_hf_endpoint_rejects_non_string(bad_type: Any) -> None:
    with pytest.raises(TypeError, match="string or None"):
        validate_hf_endpoint(bad_type)


@pytest.mark.parametrize(
    "bad_url",
    [
        "javascript:alert(1)",
        "file:///etc/passwd",
        "data:text/plain,abc",
        "blob:https://huggingface.co/uuid",
        "ftp://mirror.example.com",
        "http://huggingface.co",
        "http://127.0.0.2:8080",
        "http://localhost.evil.com",
        "https://user:pass@hf-mirror.com",
        "https://token@hf-mirror.com",
        "https://hf-mirror.com?a=1",
        "https://hf-mirror.com#section",
        "https://hf-mirror.com/a/../b",
        "https://hf-mirror.com\\@evil.com",
        "https://hf-mirror.com/has space",
        "https://hf-mirror.com/\r\nX-Header: 1",
        "https://hf-mirror.com/\x00bad",
        "https://hf-mirror.com:0",
        "https://hf-mirror.com:65536",
        "https://hf-mirror.com:notaport",
        "http://[::1",
        "https:///no-host",
    ],
)
def test_validate_hf_endpoint_rejects_malformed_and_unsafe_urls(bad_url: str) -> None:
    with pytest.raises(ValueError):
        validate_hf_endpoint(bad_url)


def test_is_custom_mirror_normalization() -> None:
    assert not is_custom_mirror(None)
    assert not is_custom_mirror("HTTPS://HUGGINGFACE.CO///")
    assert is_custom_mirror("https://hf-mirror.com")
    assert is_custom_mirror("http://[::1]:8000")


# ---------------------------------------------------------------------------
# resolve_hf_url
# ---------------------------------------------------------------------------


def test_resolve_hf_url_valid_and_strips_slashes() -> None:
    url = resolve_hf_url(
        " /org/model/ ",
        "/subdir/weights.safetensors/",
        revision=" /v1.0/ ",
        endpoint="https://hf-mirror.com/",
    )
    assert url == "https://hf-mirror.com/org/model/resolve/v1.0/subdir/weights.safetensors"


@pytest.mark.parametrize(
    ("kwargs", "exc"),
    [
        ({"repo_id": 123, "filename": "a.bin"}, TypeError),
        ({"repo_id": "org/m", "filename": None}, TypeError),
        ({"repo_id": "org/m", "filename": "a.bin", "revision": 42}, TypeError),
        ({"repo_id": "", "filename": "a.bin"}, ValueError),
        ({"repo_id": "   ", "filename": "a.bin"}, ValueError),
        ({"repo_id": "org/../evil", "filename": "a.bin"}, ValueError),
        ({"repo_id": "org/./m", "filename": "a.bin"}, ValueError),
        ({"repo_id": "org//m", "filename": "a.bin"}, ValueError),
        ({"repo_id": "org\\m", "filename": "a.bin"}, ValueError),
        ({"repo_id": "org/m", "filename": "../../etc/passwd"}, ValueError),
        ({"repo_id": "org/m", "filename": "a.bin?token=x"}, ValueError),
        ({"repo_id": "org/m", "filename": "a.bin#frag"}, ValueError),
        ({"repo_id": "org/m", "filename": "a.bin\r\n"}, ValueError),
        ({"repo_id": "org/m", "filename": "a.bin", "revision": "../main"}, ValueError),
    ],
)
def test_resolve_hf_url_rejects_malformed_segments(kwargs: dict[str, Any], exc: type[Exception]) -> None:
    with pytest.raises(exc):
        resolve_hf_url(**kwargs)


# ---------------------------------------------------------------------------
# _parse_retry_after
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("headers", "expected"),
    [
        (None, None),
        ({}, None),
        ({"Retry-After": "0"}, 0.0),
        ({"retry-after": " 2.5 "}, 2.5),
        ({"RETRY-AFTER": "999"}, 5.0),
        ({"Retry-After": "-1"}, None),
        ({"Retry-After": "nan"}, None),
        ({"Retry-After": "inf"}, None),
        ({"Retry-After": "-inf"}, None),
        ({"Retry-After": "Wed, 21 Oct 2026 07:28:00 GMT"}, None),
        ({123: "1"}, None),  # type: ignore[dict-item]
        ({"Retry-After": 123}, None),  # type: ignore[dict-item]
        ("not-a-mapping", None),
    ],
)
def test_parse_retry_after_boundaries_and_corrupted_headers(headers: Any, expected: float | None) -> None:
    assert _parse_retry_after(headers) == expected


# ---------------------------------------------------------------------------
# fetch_with_mirror_retry
# ---------------------------------------------------------------------------


def test_fetch_with_mirror_retry_zero_retries_206_and_bytearray_and_dedup() -> None:
    calls: list[str] = []

    def fetcher(url: str) -> tuple[int, Any, dict[str, str] | None]:
        calls.append(url)
        if len(calls) == 1:
            return (504, b"", None)
        return (206, bytearray(b"partial-ok"), {})

    body, ep = fetch_with_mirror_retry(
        "org/model",
        "model.gguf",
        fetcher=fetcher,
        endpoints=(
            "https://huggingface.co/",
            "https://huggingface.co",
            "https://mirror.example/",
        ),
        max_retries=0,
        base_delay=0.0,
    )
    assert body == b"partial-ok"
    assert isinstance(body, bytes)
    assert ep == "https://mirror.example"
    assert len(calls) == 2


@pytest.mark.parametrize(
    ("kwargs", "exc"),
    [
        ({"fetcher": "not-callable"}, TypeError),
        ({"fetcher": lambda _u: (200, b"", None), "sleeper": 123}, TypeError),
        ({"fetcher": lambda _u: (200, b"", None), "endpoints": "https://hf-mirror.com"}, TypeError),
        ({"fetcher": lambda _u: (200, b"", None), "endpoints": 123}, TypeError),
        ({"fetcher": lambda _u: (200, b"", None), "max_retries": -1}, ValueError),
        ({"fetcher": lambda _u: (200, b"", None), "max_retries": True}, ValueError),
        ({"fetcher": lambda _u: (200, b"", None), "max_retries": 1.5}, ValueError),
        ({"fetcher": lambda _u: (200, b"", None), "base_delay": -0.1}, ValueError),
        ({"fetcher": lambda _u: (200, b"", None), "base_delay": float("nan")}, ValueError),
        ({"fetcher": lambda _u: (200, b"", None), "base_delay": float("inf")}, ValueError),
        ({"fetcher": lambda _u: (200, b"", None), "base_delay": False}, ValueError),
    ],
)
def test_fetch_with_mirror_retry_rejects_invalid_arguments(kwargs: dict[str, Any], exc: type[Exception]) -> None:
    with pytest.raises(exc):
        fetch_with_mirror_retry("org/model", "model.gguf", **kwargs)


@pytest.mark.parametrize(
    "bad_result",
    [
        None,
        (200, b"missing-headers"),
        (True, b"bool-status", None),
        ("200", b"str-status", None),
        (200, "not-bytes-body", None),
        (200, None, None),
    ],
)
def test_fetch_with_mirror_retry_rejects_corrupted_fetcher_returns(bad_result: Any) -> None:
    with pytest.raises(ValueError):
        fetch_with_mirror_retry(
            "org/model",
            "model.gguf",
            fetcher=lambda _u: bad_result,
            max_retries=0,
        )


def test_fetch_with_mirror_retry_rejects_bad_repo_before_calling_fetcher() -> None:
    called = False

    def fetcher(_u: str) -> tuple[int, bytes, None]:
        nonlocal called
        called = True
        return (200, b"ok", None)

    with pytest.raises(ValueError, match="repo_id"):
        fetch_with_mirror_retry("org/../evil", "model.gguf", fetcher=fetcher)
    assert not called
