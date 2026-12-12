"""tests/unit/test_safetensors_header_limit_t1147.py (T1147): Unit tests for oversized,
corrupted, and truncated Safetensors JSON header size defense checks.
"""

from __future__ import annotations

import json
import struct

import pytest
from convert.conduct import safetensors_head
from convert.readers import (
    MAX_SAFETENSORS_HEADER_BYTES,
    PYODIDE_SAFE_HEADER_BYTES,
    check_safetensors_header_size,
)
from convert.sources import Safetensors


def _make_safetensors_bytes(header_obj: dict[str, object], payload: bytes = b"") -> bytes:
    hdr = json.dumps(header_obj).encode("utf-8")
    return struct.pack("<Q", len(hdr)) + hdr + payload


def test_check_safetensors_header_size_boundaries() -> None:
    assert check_safetensors_header_size(2) == 2
    assert check_safetensors_header_size(1024, file_size=2048) == 1024
    assert check_safetensors_header_size(MAX_SAFETENSORS_HEADER_BYTES) == MAX_SAFETENSORS_HEADER_BYTES

    for bad in (-1, 0, 1, True, MAX_SAFETENSORS_HEADER_BYTES + 1, 1 << 60):
        with pytest.raises(ValueError):
            check_safetensors_header_size(bad)  # type: ignore[arg-type]

    # Header claiming more bytes than file size
    with pytest.raises(ValueError, match="exceeds file size"):
        check_safetensors_header_size(1000, file_size=500)

    # Custom tighter Pyodide budget
    with pytest.raises(ValueError, match="out of bounds"):
        check_safetensors_header_size(PYODIDE_SAFE_HEADER_BYTES + 1, max_bytes=PYODIDE_SAFE_HEADER_BYTES)


def test_safetensors_source_rejects_oversized_and_truncated_headers() -> None:
    # Oversized header (> custom max_header_bytes) is rejected before reading the header body
    read_calls: list[tuple[int, int]] = []
    evil_prefix = struct.pack("<Q", 50 * 1024 * 1024) + b"{}"

    def read_evil(offset: int, length: int) -> bytes:
        read_calls.append((offset, length))
        return evil_prefix[offset : offset + length]

    with pytest.raises(ValueError, match="This is not a safetensors file"):
        Safetensors(read_evil, max_header_bytes=PYODIDE_SAFE_HEADER_BYTES)
    assert read_calls == [(0, 8)], "Must reject oversized header before reading header body"

    # Truncated <8 bytes file
    with pytest.raises(ValueError, match="This is not a safetensors file"):
        Safetensors(lambda off, n: b"\x01\x02"[off : off + n])

    # Header length exceeds file_size
    raw = _make_safetensors_bytes({"w": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}, b"\x00" * 8)
    with pytest.raises(ValueError, match="This is not a safetensors file"):
        Safetensors(lambda off, n: raw[off : off + n], file_size=12)

    # Valid small safetensors passes
    st = Safetensors(lambda off, n: raw[off : off + n], file_size=len(raw), max_header_bytes=PYODIDE_SAFE_HEADER_BYTES)
    assert "w" in st


def test_conduct_safetensors_head_rejects_header_past_eof_without_range_fetch() -> None:
    # File is only 64 bytes, but 8-byte header length claims 20 MiB -> must raise without requesting a range
    evil = struct.pack("<Q", MAX_SAFETENSORS_HEADER_BYTES + 1) + b"{}" + b"\x00" * 54
    gen = safetensors_head("model.safetensors")
    req = next(gen)
    assert req[0] == "range"
    with pytest.raises(ValueError, match="This is not a safetensors file."):
        gen.send((evil, len(evil)))
