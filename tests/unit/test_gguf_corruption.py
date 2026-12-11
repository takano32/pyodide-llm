"""tests/unit/test_gguf_corruption.py (T1123):
Verify that corrupted, truncated, or unknown-quantization GGUF files raise clear, actionable
ValueError / Incomplete exceptions (never raw struct.error) and fail fast on size mismatches.
"""
import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src/python"))

from convert.gguf import Incomplete, gguf_model, gguf_read, gguf_validate_size


def _pack_str(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _minimal_gguf_header(
    *,
    version: int = 3,
    ggml_type: int = 0,
    ndim: int = 2,
    dims: tuple[int, ...] = (32, 16),
    duplicate_tensor: bool = False,
) -> bytes:
    kv = [
        ("general.architecture", 8, _pack_str("llama")),
        ("llama.block_count", 4, struct.pack("<I", 1)),
        ("llama.embedding_length", 4, struct.pack("<I", 32)),
        ("llama.feed_forward_length", 4, struct.pack("<I", 64)),
        ("llama.attention.head_count", 4, struct.pack("<I", 4)),
        ("llama.attention.head_count_kv", 4, struct.pack("<I", 4)),
        ("llama.context_length", 4, struct.pack("<I", 128)),
        ("llama.attention.layer_norm_rms_epsilon", 6, struct.pack("<f", 1e-5)),
    ]
    tensors = [("token_embd.weight", ndim, dims, ggml_type, 0)]
    if duplicate_tensor:
        tensors.append(("token_embd.weight", ndim, dims, ggml_type, 0))

    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<IQQ", version, len(tensors), len(kv))
    for k, kind, payload in kv:
        buf += _pack_str(k) + struct.pack("<I", kind) + payload
    for name, r, shape, t_type, off in tensors:
        buf += _pack_str(name) + struct.pack("<I", r)
        for d in shape:
            buf += struct.pack("<Q", d)
        buf += struct.pack("<IQ", t_type, off)
    return bytes(buf)


def test_truncated_header_every_byte_offset_raises_incomplete_not_struct_error():
    raw = _minimal_gguf_header()
    meta, tensors, base = gguf_read(raw)
    assert meta["general.architecture"] == "llama"
    assert "token_embd.weight" in tensors
    assert base >= len(raw)

    # Every prefix shorter than the full header must raise Incomplete with an informative message
    for cut in range(len(raw)):
        with pytest.raises(Incomplete) as exc_info:
            gguf_read(raw[:cut])
        assert "truncated" in str(exc_info.value).lower()


def test_bad_magic_and_unsupported_version():
    with pytest.raises(ValueError, match="not a GGUF"):
        gguf_read(b"XXXX" + b"\x00" * 32)
    with pytest.raises(ValueError, match="version 99"):
        gguf_read(_minimal_gguf_header(version=99))


def test_zero_rank_and_duplicate_tensor_rejected():
    with pytest.raises(ValueError, match="invalid rank 0"):
        gguf_read(_minimal_gguf_header(ndim=0, dims=()))
    with pytest.raises(ValueError, match="duplicate tensor name"):
        gguf_read(_minimal_gguf_header(duplicate_tensor=True))


def test_unknown_quantization_type_gives_actionable_message():
    raw = _minimal_gguf_header(ggml_type=999)
    meta, tensors, base = gguf_read(raw)
    with pytest.raises(ValueError, match=r"token_embd\.weight is stored as ggml type 999, which is not read\."):
        gguf_model(meta, tensors, base)


def test_gguf_validate_size_detects_truncation_and_invalid_ranges():
    raw = _minimal_gguf_header(ggml_type=0, dims=(32, 16))
    meta, tensors, base = gguf_read(raw)
    payload_bytes = 32 * 16 * 4
    exact_size = base + payload_bytes

    # Exact size passes
    header, _cfg = gguf_model(meta, tensors, base, file_size=exact_size)
    gguf_validate_size(header, base, exact_size)

    # 1 byte short fails with clear truncation diagnostics and recovery hint
    with pytest.raises(ValueError, match=r"truncated.*requires.*Re-download"):
        gguf_model(meta, tensors, base, file_size=exact_size - 1)

    # File shorter than header base fails cleanly
    with pytest.raises(ValueError, match=r"truncated.*header ends at byte"):
        gguf_validate_size(header, base, base - 1)

    # Corrupted inverted offset range fails cleanly
    bad_header = {"model.embed_tokens.weight": {"dtype": "F32", "shape": [16, 32], "data_offsets": [100, 50]}}
    with pytest.raises(ValueError, match=r"invalid byte range"):
        gguf_validate_size(bad_header, base, exact_size)
