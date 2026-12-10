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

    if scheme == "https":
        pass
    elif scheme == "http" and host in _LOCAL_HOSTS:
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
