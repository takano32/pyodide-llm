"""convert/hf_mirror.py (T948.2.1): Safe custom Hugging Face mirror URL validation & resolution."""

from __future__ import annotations

from urllib.parse import urlparse

DEFAULT_HF_ENDPOINT = "https://huggingface.co"
_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


def validate_hf_endpoint(raw: str | None) -> str:
    """Validate and normalize a custom HF mirror base URL.

    Allows `https://` endpoints and loopback `http://localhost` / `http://127.0.0.1` / `http://[::1]`.
    Rejects `javascript:`, `file:`, `data:`, `blob:`, non-localhost `http://`, embedded credentials,
    and URLs with query strings or fragments.
    """
    if raw is None:
        return DEFAULT_HF_ENDPOINT
    cleaned = raw.strip()
    if not cleaned:
        return DEFAULT_HF_ENDPOINT

    parsed = urlparse(cleaned)
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()

    if not host:
        raise ValueError(f"Invalid HF mirror endpoint (missing host): {raw!r}")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("HF mirror endpoint must not contain embedded credentials")
    if parsed.query or parsed.fragment:
        raise ValueError("HF mirror endpoint must not contain query parameters or fragments")

    if scheme == "https" or scheme == "http" and host in _LOCAL_HOSTS:
        pass
    else:
        raise ValueError(
            f"Disallowed HF mirror scheme/host {scheme!r}://{host!r}: "
            "only https:// or http://localhost is permitted"
        )

    port_part = f":{parsed.port}" if parsed.port is not None else ""
    host_part = f"[{host}]" if ":" in host else host
    path_part = parsed.path.rstrip("/")
    return f"{scheme}://{host_part}{port_part}{path_part}"


def is_custom_mirror(endpoint: str | None) -> bool:
    """Return True when the validated endpoint differs from the default huggingface.co."""
    return validate_hf_endpoint(endpoint) != DEFAULT_HF_ENDPOINT


def _check_segment(value: str, label: str) -> str:
    cleaned = value.strip().strip("/")
    if not cleaned or ".." in cleaned.split("/") or "\\" in cleaned:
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


RETRYABLE_HF_STATUSES = frozenset({429, 502, 503, 504})


def _parse_retry_after(headers: dict[str, str] | None) -> float | None:
    if not headers:
        return None
    for k, v in headers.items():
        if k.lower() == "retry-after":
            try:
                sec = float(v.strip())
                if sec >= 0.0:
                    return min(sec, 5.0)
            except ValueError:
                return None
    return None


def fetch_with_mirror_retry(
    repo_id: str,
    filename: str,
    *,
    fetcher,
    endpoints: list[str] | tuple[str, ...] | None = None,
    revision: str = "main",
    max_retries: int = 2,
    base_delay: float = 0.05,
    sleeper=None,
) -> tuple[bytes, str]:
    """T1129: Fetch a Hugging Face file with 429/502/503/504 backoff retry and mirror failover.

    `fetcher(url)` must return `(status_code: int, body: bytes, headers: dict[str, str] | None)`.
    Returns `(body, used_endpoint)`.
    """
    import time

    sleep_fn = time.sleep if sleeper is None else sleeper
    raw_eps = list(endpoints) if endpoints else [DEFAULT_HF_ENDPOINT]
    validated: list[str] = []
    for ep in raw_eps:
        norm = validate_hf_endpoint(ep)
        if norm not in validated:
            validated.append(norm)

    last_status = 0
    for ep in validated:
        url = resolve_hf_url(repo_id, filename, revision=revision, endpoint=ep)
        for attempt in range(max_retries + 1):
            status, body, headers = fetcher(url)
            if status in (200, 206):
                return body, ep
            last_status = status
            if status not in RETRYABLE_HF_STATUSES:
                raise RuntimeError(f"HF fetch failed with non-retryable HTTP {status} for {url}")
            if attempt < max_retries:
                ra = _parse_retry_after(headers)
                delay = ra if ra is not None else base_delay * (2**attempt)
                sleep_fn(delay)

    raise RuntimeError(
        f"HF fetch failed after exhausting mirrors {validated} (last HTTP {last_status})"
    )
