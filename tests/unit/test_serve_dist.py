"""Unit tests for scripts/serve_dist.py, Dockerfile, and .dockerignore (T940.3)."""

from __future__ import annotations

import http.client
import threading
from pathlib import Path

from scripts import serve_dist

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def _run_server(root: Path) -> tuple[serve_dist.ThreadingHTTPServer, threading.Thread, int]:
    server = serve_dist.create_server(root, host="127.0.0.1", port=0)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, port


def test_serve_dist_coi_headers_mime_types_and_404(tmp_path: Path) -> None:
    (tmp_path / "index.html").write_text("<h1>hello</h1>", encoding="utf-8")
    (tmp_path / "app.js").write_text("console.log(1);", encoding="utf-8")
    (tmp_path / "mod.mjs").write_text("export const x = 1;", encoding="utf-8")
    (tmp_path / "kernel.wasm").write_bytes(b"\x00asm\x01\x00\x00\x00")

    server, thread, port = _run_server(tmp_path)
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        for req_path, expected_mime in [
            ("/", "text/html; charset=utf-8"),
            ("/app.js", "application/javascript; charset=utf-8"),
            ("/mod.mjs", "application/javascript; charset=utf-8"),
            ("/kernel.wasm", "application/wasm"),
        ]:
            conn.request("GET", req_path)
            resp = conn.getresponse()
            _ = resp.read()
            assert resp.status == 200, f"{req_path} returned {resp.status}"
            assert resp.getheader("Cross-Origin-Opener-Policy") == "same-origin"
            assert resp.getheader("Cross-Origin-Embedder-Policy") == "require-corp"
            assert resp.getheader("Content-Type") == expected_mime

        conn.request("GET", "/does-not-exist.txt")
        resp404 = conn.getresponse()
        _ = resp404.read()
        assert resp404.status == 404
        assert resp404.getheader("Cross-Origin-Opener-Policy") == "same-origin"
        conn.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_serve_dist_blocks_path_traversal_and_directory_listing(tmp_path: Path) -> None:
    dist_dir = tmp_path / "dist"
    dist_dir.mkdir()
    (dist_dir / "index.html").write_text("ok", encoding="utf-8")
    empty_sub = dist_dir / "empty_dir"
    empty_sub.mkdir()
    secret = tmp_path / "secret.txt"
    secret.write_text("top-secret", encoding="utf-8")

    server, thread, port = _run_server(dist_dir)
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        for bad_path in ["/../secret.txt", "/%2e%2e/secret.txt", "/empty_dir/", "/empty_dir"]:
            conn.request("GET", bad_path)
            resp = conn.getresponse()
            body = resp.read().decode("utf-8", errors="ignore")
            assert resp.status == 403, f"{bad_path} should be 403, got {resp.status}"
            assert "top-secret" not in body
        conn.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_dockerfile_multistage_nonroot_healthcheck_and_dockerignore() -> None:
    dockerfile = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "AS builder" in dockerfile
    assert "FROM python:" in dockerfile
    assert "COPY --from=builder" in dockerfile
    assert "USER appuser" in dockerfile
    assert "HEALTHCHECK" in dockerfile
    assert "serve_dist.py" in dockerfile

    dockerignore = (REPO_ROOT / ".dockerignore").read_text(encoding="utf-8")
    for pattern in [".git", "node_modules", ".tmp", ".venv", "*.gguf"]:
        assert pattern in dockerignore
