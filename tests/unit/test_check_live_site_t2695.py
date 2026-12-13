"""T2695: Mocked unit tests for scripts/ci/check_live_site.py —
URL normalization, HTML `_astro/` asset extraction, all-200 pass path,
HEAD->GET fallback, 404/500 failure detection, timeout/URLError handling,
COOP/COEP verification, and `--json` CLI output (no external network calls).
"""

from __future__ import annotations

import json
import threading
import urllib.error
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from scripts.ci import check_live_site as monitor


@contextmanager
def _mock_site_server(
    routes: dict[str, tuple[int, bytes, dict[str, str]]],
    *,
    reject_head: bool = False,
) -> Iterator[str]:
    class Handler(BaseHTTPRequestHandler):
        def do_HEAD(self) -> None:
            if reject_head:
                self.send_response(405)
                self.end_headers()
                return
            entry = routes.get(self.path)
            if entry is None:
                self.send_response(404)
                self.end_headers()
                return
            status, _body, headers = entry
            self.send_response(status)
            for k, v in headers.items():
                self.send_header(k, v)
            self.end_headers()

        def do_GET(self) -> None:
            entry = routes.get(self.path)
            if entry is None:
                self.send_response(404)
                self.end_headers()
                self.wfile.write(b"Not Found")
                return
            status, body, headers = entry
            self.send_response(status)
            for k, v in headers.items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            _ = (format, args)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}/pyodide-llm"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_normalize_base_url_and_resolve_route_url() -> None:
    assert monitor.normalize_base_url("https://takano32.github.io/pyodide-llm") == (
        "https://takano32.github.io/pyodide-llm/"
    )
    assert monitor.normalize_base_url("https://takano32.github.io/pyodide-llm/?x=1#top") == (
        "https://takano32.github.io/pyodide-llm/"
    )
    assert monitor.resolve_route_url("https://takano32.github.io/pyodide-llm", "/") == (
        "https://takano32.github.io/pyodide-llm/"
    )
    assert monitor.resolve_route_url("https://takano32.github.io/pyodide-llm", "/benchmark/") == (
        "https://takano32.github.io/pyodide-llm/benchmark/"
    )
    assert monitor.resolve_route_url("https://takano32.github.io/pyodide-llm", "/decide/") == (
        "https://takano32.github.io/pyodide-llm/decide/"
    )

    for bad in ("", "ftp://example.com/", "not-a-url"):
        with pytest.raises(ValueError, match="base"):
            monitor.normalize_base_url(bad)


def test_extract_astro_assets_filters_same_origin_and_deduplicates() -> None:
    html = """
    <!doctype html>
    <html>
      <head>
        <link rel="stylesheet" href="/pyodide-llm/_astro/main.abc123.css">
        <link rel="modulepreload" href="./_astro/chunk.xyz.js">
        <link rel="stylesheet" href="https://cdn.example.com/_astro/external.css">
        <script type="module" src="/pyodide-llm/_astro/app.def456.js"></script>
        <script type="module" src="/pyodide-llm/_astro/app.def456.js"></script>
        <script src="/pyodide-llm/coi-serviceworker.min.js"></script>
      </head>
      <body>OK</body>
    </html>
    """
    assets = monitor.extract_astro_assets(html, "https://takano32.github.io/pyodide-llm/")
    assert assets == [
        "https://takano32.github.io/pyodide-llm/_astro/app.def456.js",
        "https://takano32.github.io/pyodide-llm/_astro/chunk.xyz.js",
        "https://takano32.github.io/pyodide-llm/_astro/main.abc123.css",
    ]


def test_check_live_site_all_200_pass_and_cli_json(capsys: pytest.CaptureFixture[str]) -> None:
    coop_headers = {
        "Content-Type": "text/html; charset=utf-8",
        "Cross-Origin-Opener-Policy": "same-origin",
        "Cross-Origin-Embedder-Policy": "require-corp",
    }
    html_home = b'<!doctype html><html><head><link rel="stylesheet" href="/pyodide-llm/_astro/home.css"><script src="/pyodide-llm/_astro/home.js"></script></head><body>Home</body></html>'
    html_bench = b'<!doctype html><html><head><script src="/pyodide-llm/_astro/bench.js"></script></head><body>Bench</body></html>'
    html_decide = b'<!doctype html><html><head><script src="/pyodide-llm/_astro/home.js"></script></head><body>Decide</body></html>'

    mock_routes = {
        "/pyodide-llm/": (200, html_home, coop_headers),
        "/pyodide-llm/benchmark/": (200, html_bench, coop_headers),
        "/pyodide-llm/decide/": (200, html_decide, coop_headers),
        "/pyodide-llm/_astro/home.css": (200, b"body{}", {"Content-Type": "text/css"}),
        "/pyodide-llm/_astro/home.js": (200, b"export{};", {"Content-Type": "application/javascript"}),
        "/pyodide-llm/_astro/bench.js": (200, b"export{};", {"Content-Type": "application/javascript"}),
    }

    with _mock_site_server(mock_routes) as base_url:
        rc = monitor.main(["--base-url", base_url, "--timeout", "5", "--require-coop-coep", "--json"])
        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["ok"] is True
        assert payload["failures"] == []
        assert len(payload["routes"]) == 3
        assert len(payload["assets"]) == 3
        assert all(r["status"] == 200 and r["coop"] == "same-origin" for r in payload["routes"])
        assert all(a["ok"] is True and a["method"] == "HEAD" for a in payload["assets"])


def test_check_live_site_head_405_falls_back_to_get() -> None:
    html = b'<!doctype html><html><head><script src="/pyodide-llm/_astro/app.js"></script></head><body>OK</body></html>'
    mock_routes = {
        "/pyodide-llm/": (200, html, {}),
        "/pyodide-llm/benchmark/": (200, html, {}),
        "/pyodide-llm/decide/": (200, html, {}),
        "/pyodide-llm/_astro/app.js": (200, b"console.log(1);", {}),
    }

    with _mock_site_server(mock_routes, reject_head=True) as base_url:
        report = monitor.check_live_site(base_url, timeout=5.0, retries=0)
        assert report["ok"] is True
        assert len(report["assets"]) == 1
        assert report["assets"][0]["method"] == "GET"
        assert report["assets"][0]["status"] == 200


def test_check_live_site_detects_route_500_and_asset_404(capsys: pytest.CaptureFixture[str]) -> None:
    html = b'<!doctype html><html><head><script src="/pyodide-llm/_astro/missing.js"></script></head><body>OK</body></html>'
    mock_routes = {
        "/pyodide-llm/": (200, html, {}),
        "/pyodide-llm/benchmark/": (500, b"Internal Error", {}),
        "/pyodide-llm/decide/": (200, b"<!doctype html><html><body>Decide</body></html>", {}),
    }

    with _mock_site_server(mock_routes) as base_url:
        rc = monitor.main(["--base-url", base_url, "--retries", "0"])
        assert rc == 1
        captured = capsys.readouterr()
        assert "FAIL" in captured.out
        assert "/benchmark/" in captured.err
        assert "missing.js" in captured.err


def test_check_live_site_handles_timeout_and_urlerror() -> None:
    class FailingOpener:
        def __init__(self, exc: BaseException) -> None:
            self.exc = exc

        def open(self, req: Any, timeout: float = 0.0) -> Any:
            _ = (req, timeout)
            raise self.exc

    timeout_report = monitor.check_live_site(
        "https://example.test/app/",
        timeout=1.0,
        retries=0,
        opener=FailingOpener(TimeoutError("timed out")),  # type: ignore[arg-type]
    )
    assert timeout_report["ok"] is False
    assert len(timeout_report["failures"]) == 3
    assert all("timed out" in f for f in timeout_report["failures"])

    url_err_report = monitor.check_live_site(
        "https://example.test/app/",
        timeout=1.0,
        retries=0,
        opener=FailingOpener(urllib.error.URLError("DNS lookup failed")),  # type: ignore[arg-type]
    )
    assert url_err_report["ok"] is False
    assert all("DNS lookup failed" in f for f in url_err_report["failures"])


def test_cli_validation_rejects_invalid_timeout_and_base_url(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc_url:
        monitor.main(["--base-url", "not-a-url"])
    assert exc_url.value.code == 2
    assert "Invalid base URL" in capsys.readouterr().err

    with pytest.raises(SystemExit) as exc_timeout:
        monitor.main(["--timeout", "0"])
    assert exc_timeout.value.code == 2
    assert "timeout" in capsys.readouterr().err
