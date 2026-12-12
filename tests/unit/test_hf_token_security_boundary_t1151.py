"""tests/unit/test_hf_token_security_boundary_t1151.py (T1151): Security boundary tests ensuring
Hugging Face private/gated tokens remain memory-only and never leak to localStorage, URLs, or logs.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from engine.support_report import (
    DiagnosticRingBuffer,
    build_support_report,
    redact_sensitive_text,
    sanitize_value,
)

ROOT = Path(__file__).resolve().parent.parent.parent


@pytest.mark.parametrize(
    ("raw", "secret"),
    [
        ("GET https://huggingface.co/org/private/resolve/main/config.json?hf_token=hf_SecretToken123456", "hf_SecretToken123456"),
        ("Redirected to https://example.com/app#hf_token=my_frag_secret_987", "my_frag_secret_987"),
        ("Header Authorization: Bearer hf_BearerSecretValue99999", "hf_BearerSecretValue99999"),
        ("Auth URL https://alice:pass_secret_123@huggingface.co/org/gated", "pass_secret_123"),
        ("Query https://example.com/?token=rawtok456&hftoken=hftok789", "rawtok456"),
        ("Query https://example.com/?token=rawtok456&hftoken=hftok789", "hftok789"),
    ],
)
def test_redact_sensitive_text_blocks_all_hf_token_vectors(raw: str, secret: str) -> None:
    redacted = redact_sensitive_text(raw)
    assert secret not in redacted


def test_sanitize_value_and_report_strip_all_token_key_variants() -> None:
    payload = {
        "active_model_id": "org/gated-model",
        "hf_token": "hf_TopSecretValue11111",
        "hfToken": "hf_CamelCaseSecret22222",
        "auth_token": "tok_auth_33333",
        "access_token": "tok_access_44444",
        "token": "tok_plain_55555",
        "headers": {"Authorization": "Bearer hf_HeaderSecret66666", "X-Ok": "1"},
    }
    cleaned = sanitize_value(payload)
    assert cleaned["active_model_id"] == "org/gated-model"
    assert cleaned["headers"] == {"X-Ok": "1"}
    for forbidden in ("hf_token", "hfToken", "auth_token", "access_token", "token"):
        assert forbidden not in cleaned

    ring = DiagnosticRingBuffer()
    ring.push("convert", "401 Unauthorized for https://user:hf_UrlSecret77777@huggingface.co/m#hf_token=frag888")
    report = build_support_report(
        model=payload,
        timeline=ring.entries(),
        recent_errors=[{"detail": "Failed with hf_ErrorSecret99999"}],
    )
    serialized = json.dumps(report)
    for leaked in (
        "hf_TopSecretValue11111",
        "hf_CamelCaseSecret22222",
        "tok_auth_33333",
        "tok_access_44444",
        "tok_plain_55555",
        "hf_HeaderSecret66666",
        "hf_UrlSecret77777",
        "frag888",
        "hf_ErrorSecret99999",
    ):
        assert leaked not in serialized


def test_source_tree_never_persists_hf_token_to_storage_or_url() -> None:
    """Static security boundary audit across src/page and src/runtime."""
    forbidden_patterns = [
        re.compile(r"(?:localStorage|sessionStorage)\.setItem\s*\([^)]*(?:hf_?token|authorization|bearer)", re.IGNORECASE),
        re.compile(r"history\.(?:pushState|replaceState)\s*\([^)]*(?:hf_?token|authorization)", re.IGNORECASE),
        re.compile(r"searchParams\.(?:set|append)\s*\(\s*['\"](?:hf_?token|token|authorization)['\"]", re.IGNORECASE),
    ]
    for folder in (ROOT / "src" / "page", ROOT / "src" / "runtime"):
        for path in folder.rglob("*.ts"):
            content = path.read_text(encoding="utf-8")
            for pat in forbidden_patterns:
                assert not pat.search(content), f"Forbidden token persistence pattern in {path}: {pat.pattern}"
