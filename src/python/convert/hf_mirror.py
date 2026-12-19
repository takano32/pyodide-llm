"""convert/hf_mirror.py (T948.2.1 / T1538): Safe custom Hugging Face mirror URL validation & resolution."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping, Sequence
from typing import cast
from urllib.parse import urlparse

DEFAULT_HF_ENDPOINT: str = "https://huggingface.co"
_LOCAL_HOSTS: frozenset[str] = frozenset({"localhost", "127.0.0.1", "::1"})
RETRYABLE_HF_STATUSES: frozenset[int] = frozenset({429, 502, 503, 504})
_MAX_RETRY_AFTER_SECONDS: float = 5.0

Fetcher = Callable[[str], tuple[int, bytes, Mapping[str, str] | None]]
Sleeper = Callable[[float], object]


def validate_hf_endpoint(raw: str | None) -> str:
    """Validate and normalize a custom HF mirror base URL.

    Allows `https://` endpoints and loopback `http://localhost` / `http://127.0.0.1` / `http://[::1]`.
    Rejects `javascript:`, `file:`, `data:`, `blob:`, non-localhost `http://`, embedded credentials,
    control characters/whitespace, backslashes, path traversal, and URLs with query strings or fragments.
    """
    if raw is None:
        return DEFAULT_HF_ENDPOINT
    if not isinstance(cast(object, raw), str):
        raise TypeError(f"HF mirror endpoint must be a string or None, got {type(raw).__name__}")
    cleaned = raw.strip()
    if not cleaned:
        return DEFAULT_HF_ENDPOINT
    if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in cleaned):
        raise ValueError(f"HF mirror endpoint must not contain whitespace or control characters: {raw!r}")
    if "\\" in cleaned:
        raise ValueError(f"HF mirror endpoint must not contain backslashes: {raw!r}")

    try:
        parsed = urlparse(cleaned)
    except ValueError as exc:
        raise ValueError(f"Malformed HF mirror endpoint {raw!r}: {exc}") from exc

    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()

    if not host:
        raise ValueError(f"Invalid HF mirror endpoint (missing host): {raw!r}")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("HF mirror endpoint must not contain embedded credentials")
    if parsed.query or parsed.fragment:
        raise ValueError("HF mirror endpoint must not contain query parameters or fragments")

    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError(f"Invalid port in HF mirror endpoint {raw!r}: {exc}") from exc
    if port is not None and not (1 <= port <= 65535):
        raise ValueError(f"Port out of range in HF mirror endpoint {raw!r}: {port}")

    if scheme == "https" or (scheme == "http" and host in _LOCAL_HOSTS):
        pass
    else:
        raise ValueError(
            f"Disallowed HF mirror scheme/host {scheme!r}://{host!r}: "
            "only https:// or http://localhost is permitted"
        )

    path_part = parsed.path.rstrip("/")
    if path_part and ".." in path_part.split("/"):
        raise ValueError(f"HF mirror endpoint path must not contain traversal segments: {raw!r}")

    port_part = f":{port}" if port is not None else ""
    host_part = f"[{host}]" if ":" in host else host
    return f"{scheme}://{host_part}{port_part}{path_part}"


def is_custom_mirror(endpoint: str | None) -> bool:
    """Return True when the validated endpoint differs from the default huggingface.co."""
    return validate_hf_endpoint(endpoint) != DEFAULT_HF_ENDPOINT


def _check_segment(value: str, label: str) -> str:
    if not isinstance(cast(object, value), str):
        raise TypeError(f"{label} must be a string, got {type(value).__name__}")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise ValueError(f"Invalid {label}: {value!r}")
    cleaned = value.strip().strip("/")
    parts = cleaned.split("/") if cleaned else []
    if (
        not cleaned
        or ".." in parts
        or "." in parts
        or "" in parts
        or "\\" in cleaned
        or any(ch in "?#" for ch in cleaned)
    ):
        raise ValueError(f"Invalid {label}: {value!r}")
    return cleaned


def resolve_hf_url(
    repo_id: str,
    filename: str,
    *,
    revision: str = "main",
    endpoint: str | None = None,
) -> str:
    """Build a safe Hugging Face file download URL under the validated mirror endpoint."""
    base = validate_hf_endpoint(endpoint)
    repo = _check_segment(repo_id, "repo_id")
    rev = _check_segment(revision, "revision")
    fname = _check_segment(filename, "filename")
    return f"{base}/{repo}/resolve/{rev}/{fname}"


def _parse_retry_after(headers: Mapping[str, str] | None) -> float | None:
    if not headers or not isinstance(cast(object, headers), Mapping):
        return None
    for k, v in headers.items():
        if not isinstance(cast(object, k), str) or not isinstance(cast(object, v), str):
            continue
        if k.lower() == "retry-after":
            try:
                sec = float(v.strip())
            except ValueError:
                return None
            if math.isfinite(sec) and sec >= 0.0:
                return min(sec, _MAX_RETRY_AFTER_SECONDS)
            return None
    return None


def fetch_with_mirror_retry(
    repo_id: str,
    filename: str,
    *,
    fetcher: Fetcher,
    endpoints: Sequence[str] | None = None,
    revision: str = "main",
    max_retries: int = 2,
    base_delay: float = 0.05,
    sleeper: Sleeper | None = None,
) -> tuple[bytes, str]:
    """T1129: Fetch a Hugging Face file with 429/502/503/504 backoff retry and mirror failover.

    `fetcher(url)` must return `(status_code: int, body: bytes, headers: Mapping[str, str] | None)`.
    Returns `(body, used_endpoint)`.
    """
    if not callable(fetcher):
        raise TypeError("fetcher must be callable")
    if sleeper is not None and not callable(sleeper):
        raise TypeError("sleeper must be callable")
    raw_mr = cast(object, max_retries)
    if isinstance(raw_mr, bool) or not isinstance(raw_mr, int) or raw_mr < 0:
        raise ValueError(f"max_retries must be a non-negative integer, got {max_retries!r}")
    raw_bd = cast(object, base_delay)
    if (
        isinstance(raw_bd, bool)
        or not isinstance(raw_bd, (int, float))
        or not math.isfinite(float(base_delay))
        or float(base_delay) < 0.0
    ):
        raise ValueError(f"base_delay must be a finite non-negative number, got {base_delay!r}")
    endpoints_obj = cast(object, endpoints)
    if endpoints_obj is not None and (isinstance(endpoints_obj, (str, bytes)) or not isinstance(endpoints_obj, Sequence)):
        raise TypeError("endpoints must be a sequence of URL strings or None")

    sleep_fn: Sleeper = time.sleep if sleeper is None else sleeper
    raw_eps: list[str] = list(endpoints) if endpoints else [DEFAULT_HF_ENDPOINT]
    validated: list[str] = []
    for ep in raw_eps:
        norm = validate_hf_endpoint(ep)
        if norm not in validated:
            validated.append(norm)

    # Validate repo/revision/filename before performing any network fetch.
    urls = [(ep, resolve_hf_url(repo_id, filename, revision=revision, endpoint=ep)) for ep in validated]

    last_status = 0
    for ep, url in urls:
        for attempt in range(max_retries + 1):
            result = fetcher(url)
            if not isinstance(cast(object, result), tuple) or len(result) != 3:
                raise ValueError("fetcher must return a 3-tuple of (status, body, headers)")
            status, body, headers = result
            raw_status = cast(object, status)
            if isinstance(raw_status, bool) or not isinstance(raw_status, int):
                raise ValueError(f"fetcher returned invalid HTTP status: {status!r}")
            if status in (200, 206):
                if isinstance(body, bytearray):
                    return bytes(body), ep
                if not isinstance(cast(object, body), bytes):
                    raise ValueError(f"fetcher returned non-bytes body of type {type(body).__name__}")
                return body, ep
            last_status = status
            if status not in RETRYABLE_HF_STATUSES:
                raise RuntimeError(f"HF fetch failed with non-retryable HTTP {status} for {url}")
            if attempt < max_retries:
                ra = _parse_retry_after(headers)
                delay = ra if ra is not None else float(base_delay) * (2**attempt)
                sleep_fn(delay)

    raise RuntimeError(
        f"HF fetch failed after exhausting mirrors {validated} (last HTTP {last_status})"
    )
