"""T1460: Privacy & 100%-offline contract tests verifying diagnostic report generation
performs zero outbound network requests and strips all sensitive/conversation data."""
from __future__ import annotations

import ast
import json
import re
import socket
from pathlib import Path

from engine.support_report import (
    FORBIDDEN_CONTENT_KEYS,
    DiagnosticRingBuffer,
    build_support_report,
    format_support_report_markdown,
)

ROOT = Path(__file__).resolve().parents[2]

FORBIDDEN_NET_MODULES = frozenset(
    {
        "urllib",
        "http",
        "socket",
        "ssl",
        "ftplib",
        "smtplib",
        "requests",
        "httpx",
        "aiohttp",
        "websockets",
    }
)

TS_NETWORK_API_RE = re.compile(
    r"\b(?:fetch\s*\(|sendBeacon\s*\(|new\s+XMLHttpRequest\b|new\s+WebSocket\b|new\s+EventSource\b)"
)


def test_t1460_python_support_report_imports_no_network_modules():
    """AST gate: src/python/engine/support_report.py imports zero networking modules."""
    src = (ROOT / "src/python/engine/support_report.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    offending = sorted(imported & FORBIDDEN_NET_MODULES)
    assert not offending, f"support_report.py must stay 100% offline, found network imports: {offending}"


def test_t1460_ts_diagnostics_and_support_report_have_zero_outbound_network_calls():
    """Static gate: TS diagnostic/support report modules never invoke browser network APIs."""
    for rel in ("src/page/support-report.ts", "src/page/diagnostics.ts"):
        text = (ROOT / rel).read_text(encoding="utf-8")
        matches = TS_NETWORK_API_RE.findall(text)
        assert not matches, f"{rel} must stay 100% offline, found outbound API calls: {matches}"


def test_t1460_runtime_report_generation_succeeds_with_sockets_blocked(monkeypatch):
    """Runtime gate: report generation & Markdown formatting succeed with socket.socket disabled."""
    def _deny_socket(*_args, **_kwargs):
        raise RuntimeError("Outbound network access is forbidden during diagnostic report generation")

    monkeypatch.setattr(socket, "socket", _deny_socket)

    ring = DiagnosticRingBuffer()
    ring.push("worker", "Load error for /home/user/model.gguf with hf_SecretToken1234567890", level="error", code="E_LOAD")

    secret_payload = {k: f"LEAK_{k}" for k in FORBIDDEN_CONTENT_KEYS}
    report = build_support_report(
        environment={"user_agent": "Mozilla/5.0 Chrome/131.0", **secret_payload},
        webgpu={"available": True, "adapter_info": {"vendor": "mock", "device": "Offline GPU"}},
        timeline=ring.entries(),
        recent_errors=ring.entries(),
    )
    md = format_support_report_markdown(report)
    serialized = json.dumps(report, ensure_ascii=False)

    assert report["privacy"] == {
        "conversation_excluded": True,
        "tokens_redacted": True,
        "paths_redacted": True,
    }
    for k in FORBIDDEN_CONTENT_KEYS:
        assert f"LEAK_{k}" not in serialized
        assert f"LEAK_{k}" not in md
    assert "hf_SecretToken1234567890" not in serialized
    assert "/home/user/model.gguf" not in serialized
