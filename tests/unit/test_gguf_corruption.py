"""tests/unit/test_gguf_corruption.py (T1123, T1534):
Verify that corrupted, truncated, oversized, or unknown-quantization GGUF files raise clear,
actionable ValueError / Incomplete exceptions (never raw struct.error) and fail fast on
boundary violations and size mismatches.
"""
from __future__ import annotations

import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src/python"))

from convert.gguf import (
    MAX_GGUF_ALIGNMENT,
    MAX_GGUF_ARRAY_DEPTH,
    MAX_GGUF_ARRAY_LEN,
    MAX_GGUF_DIM,
    MAX_GGUF_DIMS,
    MAX_GGUF_METADATA_ENTRIES,
    MAX_GGUF_OFFSET,
    MAX_GGUF_STRING_BYTES,
    MAX_GGUF_TENSORS,
    Incomplete,
    gguf_model,
    gguf_read,
    gguf_validate_size,
    gguf_weights,
)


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
    extra_kv: list[tuple[str, int, bytes]] | None = None,
    offset: int = 0,
) -> bytes:
    kv: list[tuple[str, int, bytes]] = [
        ("general.architecture", 8, _pack_str("llama")),
        ("llama.block_count", 4, struct.pack("<I", 1)),
        ("llama.embedding_length", 4, struct.pack("<I", 32)),
        ("llama.feed_forward_length", 4, struct.pack("<I", 64)),
        ("llama.attention.head_count", 4, struct.pack("<I", 4)),
        ("llama.attention.head_count_kv", 4, struct.pack("<I", 4)),
        ("llama.context_length", 4, struct.pack("<I", 128)),
        ("llama.attention.layer_norm_rms_epsilon", 6, struct.pack("<f", 1e-5)),
    ]
    if extra_kv:
        kv.extend(extra_kv)
    tensors = [("token_embd.weight", ndim, dims, ggml_type, offset)]
    if duplicate_tensor:
        tensors.append(("token_embd.weight", ndim, dims, ggml_type, offset))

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


def test_empty_input_and_short_magic_raise_incomplete():
    for prefix in (b"", b"G", b"GG", b"GGU"):
        with pytest.raises(Incomplete, match="truncated"):
            gguf_read(prefix)


def test_bad_magic_and_unsupported_version():
    with pytest.raises(ValueError, match="not a GGUF"):
        gguf_read(b"XXXX" + b"\x00" * 32)
    for bad_ver in (0, 1, 4, 99):
        with pytest.raises(ValueError, match=f"version {bad_ver}"):
            gguf_read(_minimal_gguf_header(version=bad_ver))


def test_header_dos_limits_reject_adversarial_counts_and_sizes():
    # Excessive tensor count
    with pytest.raises(ValueError, match="tensor count"):
        gguf_read(b"GGUF" + struct.pack("<IQQ", 3, MAX_GGUF_TENSORS + 1, 0))
    # Excessive metadata entry count
    with pytest.raises(ValueError, match="metadata entry count"):
        gguf_read(b"GGUF" + struct.pack("<IQQ", 3, 0, MAX_GGUF_METADATA_ENTRIES + 1))
    # Excessive string length
    with pytest.raises(ValueError, match="string length"):
        gguf_read(b"GGUF" + struct.pack("<IQQQ", 3, 0, 1, MAX_GGUF_STRING_BYTES + 1))
    # Unknown metadata value type
    bad_val_type = b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + _pack_str("k") + struct.pack("<I", 999)
    with pytest.raises(ValueError, match="value of type 999"):
        gguf_read(bad_val_type)
    # Excessive array length
    big_arr = b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + _pack_str("arr") + struct.pack("<IIQ", 9, 4, MAX_GGUF_ARRAY_LEN + 1)
    with pytest.raises(ValueError, match="array length"):
        gguf_read(big_arr)
    # Excessive nested array depth
    nested = bytearray(b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + _pack_str("deep"))
    nested += struct.pack("<I", 9)
    for _ in range(MAX_GGUF_ARRAY_DEPTH):
        nested += struct.pack("<IQ", 9, 1)
    with pytest.raises(ValueError, match="nested array depth"):
        gguf_read(bytes(nested))


def test_tensor_rank_dim_offset_and_alignment_bounds():
    with pytest.raises(ValueError, match="invalid rank 0"):
        gguf_read(_minimal_gguf_header(ndim=0, dims=()))
    with pytest.raises(ValueError, match=f"invalid rank {MAX_GGUF_DIMS + 1}"):
        gguf_read(_minimal_gguf_header(ndim=MAX_GGUF_DIMS + 1, dims=(1,) * (MAX_GGUF_DIMS + 1)))
    with pytest.raises(ValueError, match="invalid dimension 0"):
        gguf_read(_minimal_gguf_header(ndim=2, dims=(32, 0)))
    with pytest.raises(ValueError, match="invalid dimension"):
        gguf_read(_minimal_gguf_header(ndim=1, dims=(MAX_GGUF_DIM + 1,)))
    with pytest.raises(ValueError, match="offset .* exceeds limit"):
        gguf_read(_minimal_gguf_header(offset=MAX_GGUF_OFFSET + 1))
    with pytest.raises(ValueError, match="duplicate tensor name"):
        gguf_read(_minimal_gguf_header(duplicate_tensor=True))
    # Invalid alignment values (0, bool, > MAX_GGUF_ALIGNMENT)
    with pytest.raises(ValueError, match="invalid general.alignment"):
        gguf_read(_minimal_gguf_header(extra_kv=[("general.alignment", 4, struct.pack("<I", 0))]))
    with pytest.raises(ValueError, match="invalid general.alignment"):
        gguf_read(_minimal_gguf_header(extra_kv=[("general.alignment", 7, struct.pack("<?", True))]))
    with pytest.raises(ValueError, match="invalid general.alignment"):
        gguf_read(_minimal_gguf_header(extra_kv=[("general.alignment", 4, struct.pack("<I", MAX_GGUF_ALIGNMENT + 1))]))


def test_invalid_utf8_in_metadata_string_replaces_safely():
    bad_utf8 = b"\xff\xfehello"
    raw = _minimal_gguf_header(extra_kv=[("general.name", 8, struct.pack("<Q", len(bad_utf8)) + bad_utf8)])
    meta, _, _ = gguf_read(raw)
    assert meta["general.name"].endswith("hello")
    assert "\ufffd" in meta["general.name"]


def test_unknown_architecture_and_quantization_and_misaligned_row():
    raw = _minimal_gguf_header(ggml_type=999)
    meta, tensors, base = gguf_read(raw)
    with pytest.raises(ValueError, match=r"token_embd\.weight is stored as ggml type 999, which is not read\."):
        gguf_model(meta, tensors, base)

    # Missing / unsupported architecture
    meta_no_arch = dict(meta)
    meta_no_arch.pop("general.architecture")
    with pytest.raises(ValueError, match="holds a None"):
        gguf_model(meta_no_arch, tensors, base)

    # Q4_0 (ggml_type=2) requires row width multiple of 32
    raw_q4_bad = _minimal_gguf_header(ggml_type=2, dims=(15, 4))
    meta_q4, tensors_q4, base_q4 = gguf_read(raw_q4_bad)
    with pytest.raises(ValueError, match="not a multiple of 32"):
        gguf_model(meta_q4, tensors_q4, base_q4)


def test_gguf_weights_rejects_malformed_or_non_object_config_json():
    raw = _minimal_gguf_header(ggml_type=0, dims=(32, 16))
    with pytest.raises(ValueError, match="not JSON"):
        gguf_weights(raw, "{not-valid-json")
    with pytest.raises(ValueError, match="not the configuration of a model"):
        gguf_weights(raw, "[]")


def test_gguf_validate_size_detects_truncation_bool_and_invalid_ranges():
    raw = _minimal_gguf_header(ggml_type=0, dims=(32, 16))
    meta, tensors, base = gguf_read(raw)
    payload_bytes = 32 * 16 * 4
    exact_size = base + payload_bytes

    # Exact size passes
    header, _cfg = gguf_model(meta, tensors, base, file_size=exact_size)
    gguf_validate_size(header, base, exact_size)

    # Bool file_size must not pass isinstance(..., int)
    with pytest.raises(ValueError, match="truncated"):
        gguf_validate_size(header, base, True)  # type: ignore[arg-type]

    # 1 byte short fails with clear truncation diagnostics and recovery hint
    with pytest.raises(ValueError, match=r"truncated.*requires.*Re-download"):
        gguf_model(meta, tensors, base, file_size=exact_size - 1)

    # File shorter than header base fails cleanly
    with pytest.raises(ValueError, match=r"truncated.*header ends at byte"):
        gguf_validate_size(header, base, base - 1)

    # Corrupted negative or inverted offset range fails cleanly
    bad_header = {"model.embed_tokens.weight": {"dtype": "F32", "shape": [16, 32], "data_offsets": [100, 50]}}
    with pytest.raises(ValueError, match=r"invalid byte range"):
        gguf_validate_size(bad_header, base, exact_size)
    neg_header = {"model.embed_tokens.weight": {"dtype": "F32", "shape": [16, 32], "data_offsets": [-1, 50]}}
    with pytest.raises(ValueError, match=r"invalid byte range"):
        gguf_validate_size(neg_header, base, exact_size)
