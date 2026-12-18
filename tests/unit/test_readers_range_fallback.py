"""T3129: HTTP Range unsupported mirror diagnostics, streaming fallback, and memory-cap guard tests."""
from __future__ import annotations

import http.server
import socket
import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "python"))

from convert.readers import (
    HttpRangeError,
    diagnose_http_range_error,
    fetch_http_range,
    parse_content_range,
)

PAYLOAD = bytes(range(256)) * 4  # 1024 bytes


class _RangeTestHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        return

    def do_GET(self) -> None:
        path = self.path
        if path == "/range-ok":
            rng = self.headers.get("Range", "")
            start, end = rng.removeprefix("bytes=").split("-")
            s, e = int(start), int(end)
            body = PAYLOAD[s : e + 1]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {s}-{e}/{len(PAYLOAD)}")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if path == "/ignore-range-200":
            self.send_response(200)
            self.send_header("Content-Length", str(len(PAYLOAD)))
            self.end_headers()
            self.wfile.write(PAYLOAD)
            return

        if path == "/ignore-range-200-no-cl":
            self.protocol_version = "HTTP/1.0"
            self.send_response(200)
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(PAYLOAD)
            return

        if path == "/ignore-range-200-truncated":
            short = PAYLOAD[:16]
            self.send_response(200)
            self.send_header("Content-Length", str(len(short)))
            self.end_headers()
            self.wfile.write(short)
            return

        if path == "/wrong-content-range":
            body = PAYLOAD[0:10]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes 0-9/{len(PAYLOAD)}")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if path == "/truncated-206":
            body = PAYLOAD[10:15]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes 10-29/{len(PAYLOAD)}")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if path == "/reject-416":
            self.send_response(416)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return

        self.send_response(404)
        self.send_header("Content-Length", "0")
        self.end_headers()


@contextmanager
def _mock_server() -> Iterator[str]:
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _RangeTestHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_diagnose_http_range_error_extended_cases() -> None:
    r200_no_cl = diagnose_http_range_error(200, "missing Content-Length", url="https://mirror.example/m.gguf")
    assert r200_no_cl["kind"] == "range_unsupported"
    assert "200" in r200_no_cl["message"]

    r206_wrong = diagnose_http_range_error(206, "wrong Content-Range 'bytes 0-9/100'", url="https://mirror.example/m.gguf")
    assert r206_wrong["kind"] == "range_unsupported"
    assert "Content-Range" in r206_wrong["message"]


def test_parse_content_range_validation() -> None:
    assert parse_content_range("bytes 0-9/100") == (0, 9, 100)
    assert parse_content_range("bytes 10-19/*") == (10, 19, None)
    assert parse_content_range(None) is None
    assert parse_content_range("items 0-9/100") is None
    assert parse_content_range("bytes 10-5/100") is None
    assert parse_content_range("bytes 0-100/100") is None


def test_fetch_http_range_valid_206() -> None:
    with _mock_server() as base:
        data = fetch_http_range(f"{base}/range-ok", 32, 95)
        assert data == PAYLOAD[32:96]


def test_fetch_http_range_200_without_fallback_raises_range_unsupported() -> None:
    with _mock_server() as base:
        with pytest.raises(HttpRangeError) as exc_info:
            fetch_http_range(f"{base}/ignore-range-200", 16, 47, allow_streaming_fallback=False)
        err = exc_info.value
        assert err.status == 200
        assert err.diagnosis["kind"] == "range_unsupported"


def test_fetch_http_range_200_streaming_fallback_extracts_exact_slice() -> None:
    with _mock_server() as base:
        data = fetch_http_range(
            f"{base}/ignore-range-200",
            100,
            163,
            allow_streaming_fallback=True,
            max_bytes=2048,
            chunk_size=64,
        )
        assert data == PAYLOAD[100:164]


def test_fetch_http_range_200_content_length_exceeds_memory_cap() -> None:
    with _mock_server() as base:
        with pytest.raises(HttpRangeError) as exc_info:
            fetch_http_range(
                f"{base}/ignore-range-200",
                0,
                31,
                allow_streaming_fallback=True,
                max_bytes=128,
            )
        assert exc_info.value.status == 200
        assert exc_info.value.diagnosis["kind"] == "memory_cap"


def test_fetch_http_range_200_missing_content_length_streaming_and_cap() -> None:
    with _mock_server() as base:
        # Requested slice finishes before memory cap is exceeded.
        data = fetch_http_range(
            f"{base}/ignore-range-200-no-cl",
            0,
            63,
            allow_streaming_fallback=True,
            max_bytes=128,
            chunk_size=32,
        )
        assert data == PAYLOAD[0:64]

        # Requested slice starts past memory cap -> abort streaming with memory_cap error.
        with pytest.raises(HttpRangeError) as exc_info:
            fetch_http_range(
                f"{base}/ignore-range-200-no-cl",
                512,
                543,
                allow_streaming_fallback=True,
                max_bytes=128,
                chunk_size=32,
            )
        assert exc_info.value.status == 200
        assert exc_info.value.diagnosis["kind"] == "memory_cap"


def test_fetch_http_range_200_truncated_stream_raises_range_unsupported() -> None:
    with _mock_server() as base:
        with pytest.raises(HttpRangeError) as exc_info:
            fetch_http_range(
                f"{base}/ignore-range-200-truncated",
                10,
                63,
                allow_streaming_fallback=True,
                max_bytes=256,
            )
        assert exc_info.value.diagnosis["kind"] == "range_unsupported"


def test_fetch_http_range_wrong_content_range_and_truncated_206() -> None:
    with _mock_server() as base:
        with pytest.raises(HttpRangeError) as wrong_exc:
            fetch_http_range(f"{base}/wrong-content-range", 10, 19)
        assert wrong_exc.value.status == 206
        assert wrong_exc.value.diagnosis["kind"] == "range_unsupported"

        with pytest.raises(HttpRangeError) as trunc_exc:
            fetch_http_range(f"{base}/truncated-206", 10, 29)
        assert trunc_exc.value.status == 206
        assert trunc_exc.value.diagnosis["kind"] == "range_unsupported"


def test_fetch_http_range_416_and_mirror_failover() -> None:
    with _mock_server() as base:
        with pytest.raises(HttpRangeError) as exc_info:
            fetch_http_range(f"{base}/reject-416", 0, 15)
        assert exc_info.value.status == 416
        assert exc_info.value.diagnosis["kind"] == "range_unsupported"

        # Failover from 200, 416, and wrong-206 to a Range-capable mirror.
        for bad in ("/ignore-range-200", "/reject-416", "/wrong-content-range"):
            data = fetch_http_range(
                f"{base}{bad}",
                20,
                51,
                mirror_urls=(f"{base}/range-ok",),
            )
            assert data == PAYLOAD[20:52]


def test_fetch_http_range_rejects_invalid_arguments() -> None:
    with pytest.raises(ValueError, match="start must be"):
        fetch_http_range("http://127.0.0.1:1/x", -1, 10)
    with pytest.raises(ValueError, match="end must be"):
        fetch_http_range("http://127.0.0.1:1/x", 10, 5)
    with pytest.raises(ValueError, match="exceeds max_bytes"):
        fetch_http_range("http://127.0.0.1:1/x", 0, 100, max_bytes=32)


def test_fetch_http_range_connection_error_raises_network_diagnosis() -> None:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        unused_port = sock.getsockname()[1]
    with pytest.raises(HttpRangeError) as exc_info:
        fetch_http_range(f"http://127.0.0.1:{unused_port}/m.gguf", 0, 15, timeout=1.0)
    assert exc_info.value.status is None
    assert exc_info.value.diagnosis["kind"] in ("network", "cors")
