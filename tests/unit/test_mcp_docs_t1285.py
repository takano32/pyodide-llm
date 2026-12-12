"""T1285: Contract test verifying docs/mcp.md covers browser-to-local MCP setup & security invariants."""

from pathlib import Path

from engine.mcp_client import DEFAULT_MAX_RESPONSE_BYTES, MAX_TIMEOUT_SEC


def test_mcp_doc_documents_browser_bridge_and_security_controls() -> None:
    doc = Path("docs/mcp.md").read_text(encoding="utf-8")
    assert "Browser Pyodide LLM" in doc
    assert "127.0.0.1" in doc
    assert "0.0.0.0" in doc
    assert "169.254.169.254" in doc
    assert "Access-Control-Allow-Origin" in doc
    assert "Access-Control-Allow-Private-Network" in doc
    assert "Cross-Origin-Resource-Policy" in doc
    assert "McpSecurityPolicy" in doc
    assert "confirm_before_call=True" in doc
    assert "redact_sensitive_fields" in doc
    assert str(DEFAULT_MAX_RESPONSE_BYTES) in doc
    assert str(MAX_TIMEOUT_SEC) in doc
