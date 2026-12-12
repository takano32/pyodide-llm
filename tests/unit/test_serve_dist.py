"""Unit tests for scripts/serve_dist.py, Dockerfile, and .dockerignore (T940.3, T1488)."""

from __future__ import annotations

import errno
import http.client
import socket
import threading
import zipfile
from pathlib import Path

import pytest

from scripts import serve_dist

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def _run_server(
    root: Path,
    *,
    port: int = 0,
    fallback: bool = True,
    max_port_attempts: int = serve_dist.DEFAULT_PORT_FALLBACK_ATTEMPTS,
) -> tuple[serve_dist.ThreadingHTTPServer, threading.Thread, int]:
    server = serve_dist.create_server(
        root,
        host="127.0.0.1",
        port=port,
        fallback=fallback,
        max_port_attempts=max_port_attempts,
    )
    actual_port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, actual_port


def test_serve_dist_coi_headers_mime_types_and_404(tmp_path: Path) -> None:
    (tmp_path / "index.html").write_text("<h1>hello</h1>", encoding="utf-8")
    (tmp_path / "app.js").write_text("console.log(1);", encoding="utf-8")
    (tmp_path / "mod.mjs").write_text("export const x = 1;", encoding="utf-8")
    (tmp_path / "kernel.wasm").write_bytes(b"\x00asm\x01\x00\x00\x00")
    (tmp_path / "matmul.wgsl").write_text("@compute @workgroup_size(1) fn main() {}\n", encoding="utf-8")
    with zipfile.ZipFile(tmp_path / "bundle.zip", "w") as zf:
        zf.writestr("hello.txt", "hi")

    server, thread, port = _run_server(tmp_path)
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        for req_path, expected_mime in [
            ("/", "text/html; charset=utf-8"),
            ("/app.js", "application/javascript; charset=utf-8"),
            ("/mod.mjs", "application/javascript; charset=utf-8"),
            ("/kernel.wasm", "application/wasm"),
            ("/matmul.wgsl", "text/wgsl; charset=utf-8"),
            ("/bundle.zip", "application/zip"),
        ]:
            conn.request("GET", req_path)
            resp = conn.getresponse()
            body = resp.read()
            assert resp.status == 200, f"{req_path} returned {resp.status}"
            assert body, f"{req_path} returned empty body"
            assert resp.getheader("Cross-Origin-Opener-Policy") == "same-origin"
            assert resp.getheader("Cross-Origin-Embedder-Policy") == "require-corp"
            assert resp.getheader("Cross-Origin-Resource-Policy") == "same-origin"
            assert resp.getheader("X-Content-Type-Options") == "nosniff"
            assert resp.getheader("Content-Type") == expected_mime

        conn.request("HEAD", "/matmul.wgsl")
        resp_head = conn.getresponse()
        assert resp_head.read() == b""
        assert resp_head.status == 200
        assert resp_head.getheader("Cross-Origin-Opener-Policy") == "same-origin"
        assert resp_head.getheader("Cross-Origin-Embedder-Policy") == "require-corp"
        assert resp_head.getheader("Content-Type") == "text/wgsl; charset=utf-8"

        conn.request("GET", "/does-not-exist.txt")
        resp404 = conn.getresponse()
        _ = resp404.read()
        assert resp404.status == 404
        assert resp404.getheader("Cross-Origin-Opener-Policy") == "same-origin"
        assert resp404.getheader("Cross-Origin-Embedder-Policy") == "require-corp"
    finally:
        conn.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_serve_dist_port_conflict_auto_fallback(tmp_path: Path) -> None:
    (tmp_path / "index.html").write_text("fallback-ok", encoding="utf-8")

    blocker = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server: serve_dist.ThreadingHTTPServer | None = None
    thread: threading.Thread | None = None
    conn: http.client.HTTPConnection | None = None
    try:
        blocker.bind(("127.0.0.1", 0))
        blocker.listen(1)
        occupied_port = int(blocker.getsockname()[1])

        server, thread, actual_port = _run_server(tmp_path, port=occupied_port)
        assert actual_port > 0
        assert actual_port != occupied_port

        conn = http.client.HTTPConnection("127.0.0.1", actual_port, timeout=5)
        conn.request("GET", "/")
        resp = conn.getresponse()
        body = resp.read().decode("utf-8")
        assert resp.status == 200
        assert body == "fallback-ok"
        assert resp.getheader("Cross-Origin-Opener-Policy") == "same-origin"
        assert resp.getheader("Cross-Origin-Embedder-Policy") == "require-corp"
    finally:
        if conn is not None:
            conn.close()
        if server is not None:
            server.shutdown()
            server.server_close()
        if thread is not None:
            thread.join(timeout=2)
        blocker.close()


def test_serve_dist_port_conflict_ephemeral_fallback_and_strict_mode(tmp_path: Path) -> None:
    (tmp_path / "kernel.wasm").write_bytes(b"\x00asm\x01\x00\x00\x00")

    blocker = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server: serve_dist.ThreadingHTTPServer | None = None
    thread: threading.Thread | None = None
    conn: http.client.HTTPConnection | None = None
    try:
        blocker.bind(("127.0.0.1", 0))
        blocker.listen(1)
        occupied_port = int(blocker.getsockname()[1])

        with pytest.raises(OSError) as exc_info:
            serve_dist.create_server(tmp_path, host="127.0.0.1", port=occupied_port, fallback=False)
        assert exc_info.value.errno == errno.EADDRINUSE

        # Exhaust sequential attempts (max_port_attempts=1) to verify OS ephemeral fallback.
        server, thread, actual_port = _run_server(
            tmp_path,
            port=occupied_port,
            fallback=True,
            max_port_attempts=1,
        )
        assert actual_port > 0
        assert actual_port != occupied_port

        conn = http.client.HTTPConnection("127.0.0.1", actual_port, timeout=5)
        conn.request("GET", "/kernel.wasm")
        resp = conn.getresponse()
        data = resp.read()
        assert resp.status == 200
        assert data == b"\x00asm\x01\x00\x00\x00"
        assert resp.getheader("Content-Type") == "application/wasm"
    finally:
        if conn is not None:
            conn.close()
        if server is not None:
            server.shutdown()
            server.server_close()
        if thread is not None:
            thread.join(timeout=2)
        blocker.close()


def test_serve_dist_blocks_path_traversal_and_directory_listing(tmp_path: Path) -> None:
    dist_dir = tmp_path / "dist"
    dist_dir.mkdir()
    (dist_dir / "index.html").write_text("ok", encoding="utf-8")
    empty_sub = dist_dir / "empty_dir"
    empty_sub.mkdir()
    secret = tmp_path / "secret.txt"
    secret.write_text("top-secret", encoding="utf-8")

    server, thread, port = _run_server(dist_dir)
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        for bad_path in ["/../secret.txt", "/%2e%2e/secret.txt", "/empty_dir/", "/empty_dir"]:
            conn.request("GET", bad_path)
            resp = conn.getresponse()
            body = resp.read().decode("utf-8", errors="ignore")
            assert resp.status == 403, f"{bad_path} should be 403, got {resp.status}"
            assert "top-secret" not in body
    finally:
        conn.close()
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
