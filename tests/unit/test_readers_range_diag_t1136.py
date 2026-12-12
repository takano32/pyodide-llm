"""T1136: readers.py truncated range block guard and HTTP Range / CORS diagnostic helper tests."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "python"))

from convert.readers import SOURCES, diagnose_http_range_error


def test_of32_readers_reject_truncated_range_chunks_cleanly() -> None:
    for name in ("Q4_0", "Q4_1", "Q5_0", "Q5_1", "IQ4_NL"):
        entry = SOURCES[name]
        with pytest.raises(ValueError, match="not a multiple of block size"):
            entry.read(bytes(entry.size + 3))


def test_diagnose_http_range_error_covers_range_cors_and_network() -> None:
    r416 = diagnose_http_range_error(416, "Range Not Satisfiable", url="https://example.com/m.gguf")
    assert r416["kind"] == "range_unsupported"
    assert "416" in r416["message"]
    assert "ローカル" in r416["suggestion"]

    r200 = diagnose_http_range_error(200, "missing Content-Range header", url="https://example.com/m.gguf")
    assert r200["kind"] == "range_unsupported"
    assert "200" in r200["message"]

    rcors = diagnose_http_range_error(None, "TypeError: Failed to fetch", url="https://example.com/m.gguf")
    assert rcors["kind"] == "cors"
    assert "Access-Control-Expose-Headers" in rcors["suggestion"]

    rnet = diagnose_http_range_error(503, "Service Unavailable", url="https://example.com/m.gguf")
    assert rnet["kind"] == "network"
    assert "503" in rnet["message"]
