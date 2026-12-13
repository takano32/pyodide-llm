"""T2621: Audit & unit tests for scripts/serve_dist.py.

Covers COOP/COEP/CORP/nosniff headers, strict MIME types, path traversal and
symlink containment, deterministic & idempotent GET/HEAD responses, port
fallback, and CLI argument validation.
"""

from __future__ import annotations

import http.client
import threading
from collections.abc import Iterator
from http import HTTPStatus
from pathlib import Path

import pytest

from scripts import serve_dist


def _start_ephemeral_server(root: Path) -> tuple[serve_dist.ThreadingHTTPServer, threading.Thread, int]:
    server = serve_dist.create_server(root, host="127.0.0.1", port=0, fallback=False)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, port


def _request(port: int, method: str, path: str) -> tuple[int, dict[str, str], bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.request(method, path)
        resp = conn.getresponse()
        body = resp.read()
        headers = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, headers, body
    finally:
        conn.close()


@pytest.fixture()
def sample_dist(tmp_path: Path) -> Iterator[tuple[Path, int]]:
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("<!doctype html><h1>ok</h1>", encoding="utf-8")
    (dist / "app.js").write_text("export const x = 1;\n", encoding="utf-8")
    (dist / "shader.wgsl").write_text("@compute fn main() {}\n", encoding="utf-8")
    (dist / "module.wasm").write_bytes(b"\x00asm\x01\x00\x00\x00")
    (dist / "data.bin").write_bytes(b"\xde\xad\xbe\xef")
    (dist / "unknown.xyz").write_bytes(b"raw")
    (dist / "empty_dir").mkdir()
    sub = dist / "sub"
    sub.mkdir()
    (sub / "index.html").write_text("<p>sub</p>", encoding="utf-8")

    outside = tmp_path / "secret.txt"
    outside.write_text("top-secret", encoding="utf-8")
    (dist / "escape_link.txt").symlink_to(outside)
    escape_dir = dist / "escape_index_dir"
    escape_dir.mkdir()
    (escape_dir / "index.html").symlink_to(outside)

    server, thread, port = _start_ephemeral_server(dist)
    try:
        yield dist, port
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_content_type_for_strict_mime_types_and_fallback() -> None:
    assert serve_dist.content_type_for(Path("index.HTML")) == "text/html; charset=utf-8"
    assert serve_dist.content_type_for(Path("worker.mjs")) == "application/javascript; charset=utf-8"
    assert serve_dist.content_type_for(Path("model.wasm")) == "application/wasm"
    assert serve_dist.content_type_for(Path("kernel.wgsl")) == "text/wgsl; charset=utf-8"
    assert serve_dist.content_type_for(Path("catalog.json")) == "application/json; charset=utf-8"
    assert serve_dist.content_type_for(Path("unknown.customext")) == "application/octet-stream"


@pytest.mark.parametrize(
    ("raw_path", "expected_status"),
    [
        ("/../secret.txt", HTTPStatus.FORBIDDEN),
        ("/%2e%2e/secret.txt", HTTPStatus.FORBIDDEN),
        ("/sub/../../secret.txt", HTTPStatus.FORBIDDEN),
        ("/foo\\bar.txt", HTTPStatus.FORBIDDEN),
        ("/index.html%00.png", HTTPStatus.FORBIDDEN),
        ("/escape_link.txt", HTTPStatus.FORBIDDEN),
        ("/escape_index_dir/", HTTPStatus.FORBIDDEN),
        ("/empty_dir/", HTTPStatus.FORBIDDEN),
        ("/does-not-exist.js", HTTPStatus.NOT_FOUND),
    ],
)
def test_resolve_safe_path_blocks_traversal_symlinks_and_dir_listing(
    sample_dist: tuple[Path, int],
    raw_path: str,
    expected_status: HTTPStatus,
) -> None:
    dist, _ = sample_dist
    target, status = serve_dist.resolve_safe_path(dist, raw_path)
    assert target is None
    assert status is expected_status


def test_http_coi_headers_mime_types_and_idempotency(sample_dist: tuple[Path, int]) -> None:
    _, port = sample_dist
    expected_coi = {k.lower(): v for k, v in serve_dist.COI_HEADERS}

    cases = [
        ("/", 200, "text/html; charset=utf-8", b"<!doctype html><h1>ok</h1>"),
        ("/sub/?v=123", 200, "text/html; charset=utf-8", b"<p>sub</p>"),
        ("/app.js", 200, "application/javascript; charset=utf-8", b"export const x = 1;\n"),
        ("/shader.wgsl", 200, "text/wgsl; charset=utf-8", b"@compute fn main() {}\n"),
        ("/module.wasm", 200, "application/wasm", b"\x00asm\x01\x00\x00\x00"),
        ("/unknown.xyz", 200, "application/octet-stream", b"raw"),
    ]
    for path, expected_code, expected_mime, expected_body in cases:
        status1, headers1, body1 = _request(port, "GET", path)
        status2, headers2, body2 = _request(port, "GET", path)
        head_status, head_headers, head_body = _request(port, "HEAD", path)

        assert status1 == status2 == head_status == expected_code
        assert body1 == body2 == expected_body
        assert head_body == b""
        assert headers1["content-type"] == headers2["content-type"] == head_headers["content-type"] == expected_mime
        assert headers1["content-length"] == head_headers["content-length"] == str(len(expected_body))
        for k, v in expected_coi.items():
            assert headers1[k] == v
            assert head_headers[k] == v


def test_http_error_responses_preserve_coi_headers(sample_dist: tuple[Path, int]) -> None:
    _, port = sample_dist
    expected_coi = {k.lower(): v for k, v in serve_dist.COI_HEADERS}

    for path, expected_code in (
        ("/../secret.txt", 403),
        ("/escape_link.txt", 403),
        ("/empty_dir/", 403),
        ("/missing.wasm", 404),
    ):
        status, headers, body = _request(port, "GET", path)
        assert status == expected_code
        assert headers["content-type"] == "text/plain; charset=utf-8"
        assert str(expected_code).encode() in body
        for k, v in expected_coi.items():
            assert headers[k] == v


def test_create_server_port_fallback_and_validation(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="port must be between 0 and 65535"):
        serve_dist.create_server(tmp_path, host="127.0.0.1", port=-1)
    with pytest.raises(ValueError, match="port must be between 0 and 65535"):
        serve_dist.create_server(tmp_path, host="127.0.0.1", port=70000)

    first = serve_dist.create_server(tmp_path, host="127.0.0.1", port=0, fallback=False)
    busy_port = int(first.server_address[1])
    second: serve_dist.ThreadingHTTPServer | None = None
    try:
        second = serve_dist.create_server(tmp_path, host="127.0.0.1", port=busy_port, fallback=True)
        assert int(second.server_address[1]) != busy_port
    finally:
        if second is not None:
            second.server_close()
        first.server_close()


def test_cli_validation_rejects_invalid_port_host_root_and_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    valid_dir = tmp_path / "dist"
    valid_dir.mkdir()
    not_a_dir = tmp_path / "file.txt"
    not_a_dir.write_text("x", encoding="utf-8")

    # Missing root directory
    with pytest.raises(SystemExit) as exc_missing:
        serve_dist.main(["--root", str(tmp_path / "missing"), "--port", "0"])
    assert exc_missing.value.code == 2

    # Root is a file rather than a directory
    with pytest.raises(SystemExit) as exc_file:
        serve_dist.main(["--root", str(not_a_dir), "--port", "0"])
    assert exc_file.value.code == 2

    # Out-of-range ports
    for bad_port in ("-1", "65536"):
        with pytest.raises(SystemExit) as exc_port:
            serve_dist.main(["--root", str(valid_dir), "--port", bad_port])
        assert exc_port.value.code == 2

    # Empty host
    with pytest.raises(SystemExit) as exc_host:
        serve_dist.main(["--root", str(valid_dir), "--host", "   ", "--port", "0"])
    assert exc_host.value.code == 2

    # Invalid PORT environment variable
    monkeypatch.setenv("PORT", "not-a-number")
    with pytest.raises(SystemExit) as exc_env:
        serve_dist.main(["--root", str(valid_dir)])
    assert exc_env.value.code == 2
