# tests/unit/test_security_boundaries.py (T924.3.1, T924.3.2):
# Boundary fuzz and DoS-resistance tests for untrusted GGUF, safetensors, Jinja chat templates,
# and tokenizer.bin binary inputs.
import random
import struct

import pytest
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
    gguf_read,
)
from convert.readers import (
    MAX_SAFETENSORS_HEADER_BYTES,
    MAX_TENSOR_DIM,
    MAX_TENSOR_DIMS,
    validate_safetensors_header,
)
from convert.template import (
    MAX_LOOP_STEPS,
    MAX_TEMPLATE_CHARS,
    MAX_TEMPLATE_DEPTH,
    rendered,
    validate_template_source,
)
from engine.pretokenize import MAX_TOKEN_BYTES, MAX_VOCAB_SIZE, pieces_of
from engine.tokenizer import Tokenizer


def _gguf_header(version=3, tensors=0, entries=0):
    return b"GGUF" + struct.pack("<IIQQ", version, tensors, entries)[:12]


def _pack_gguf_head(version=3, tensor_count=0, entry_count=0):
    return b"GGUF" + struct.pack("<IQQ", version, tensor_count, entry_count)


def _pack_str(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


# --- T924.3.1: Malformed GGUF & safetensors boundary fuzzing ---


def test_gguf_rejects_excessive_tensor_and_metadata_counts():
    with pytest.raises(ValueError, match="tensor count"):
        gguf_read(_pack_gguf_head(3, MAX_GGUF_TENSORS + 1, 0))
    with pytest.raises(ValueError, match="metadata entry count"):
        gguf_read(_pack_gguf_head(3, 0, MAX_GGUF_METADATA_ENTRIES + 1))


def test_gguf_rejects_oversized_string_and_array():
    # Oversized metadata key string length (without needing giant buffer)
    bad_str = _pack_gguf_head(3, 0, 1) + struct.pack("<Q", MAX_GGUF_STRING_BYTES + 1)
    with pytest.raises(ValueError, match="string length"):
        gguf_read(bad_str)

    # Oversized metadata array length
    bad_arr = _pack_gguf_head(3, 0, 1) + _pack_str("k") + struct.pack("<IIQ", 9, 4, MAX_GGUF_ARRAY_LEN + 1)
    with pytest.raises(ValueError, match="array length"):
        gguf_read(bad_arr)

    # Excessively nested arrays
    nested = _pack_gguf_head(3, 0, 1) + _pack_str("k") + struct.pack("<I", 9)
    for _ in range(MAX_GGUF_ARRAY_DEPTH):
        nested += struct.pack("<IQ", 9, 1)
    nested += struct.pack("<IQ", 4, 1) + struct.pack("<I", 0)
    with pytest.raises(ValueError, match="nested array depth"):
        gguf_read(nested)


def test_gguf_rejects_invalid_tensor_rank_dim_offset_and_alignment():
    # Excessive rank
    bad_rank = _pack_gguf_head(3, 1, 0) + _pack_str("w") + struct.pack("<I", MAX_GGUF_DIMS + 1)
    with pytest.raises(ValueError, match="rank"):
        gguf_read(bad_rank)

    # Zero dimension
    zero_dim = _pack_gguf_head(3, 1, 0) + _pack_str("w") + struct.pack("<IQ", 1, 0)
    with pytest.raises(ValueError, match="invalid dimension"):
        gguf_read(zero_dim)

    # Giant dimension
    huge_dim = _pack_gguf_head(3, 1, 0) + _pack_str("w") + struct.pack("<IQ", 1, MAX_GGUF_DIM + 1)
    with pytest.raises(ValueError, match="invalid dimension"):
        gguf_read(huge_dim)

    # Giant offset
    huge_off = _pack_gguf_head(3, 1, 0) + _pack_str("w") + struct.pack("<IQIQ", 1, 16, 0, MAX_GGUF_OFFSET + 1)
    with pytest.raises(ValueError, match="offset"):
        gguf_read(huge_off)

    # Excessive alignment
    bad_align = _pack_gguf_head(3, 0, 1) + _pack_str("general.alignment") + struct.pack("<II", 4, MAX_GGUF_ALIGNMENT + 1)
    with pytest.raises(ValueError, match="general.alignment"):
        gguf_read(bad_align)


def test_gguf_random_fuzz_never_hangs_or_crashes():
    rng = random.Random(20261210)
    for _ in range(50):
        payload = b"GGUF" + struct.pack("<I", rng.choice([2, 3])) + bytes(rng.getrandbits(8) for _ in range(rng.randint(0, 64)))
        try:
            gguf_read(payload)
        except (ValueError, Incomplete):
            pass


def test_safetensors_header_boundary_guards():
    valid = {"w": {"dtype": "F32", "shape": [4, 4], "data_offsets": [0, 64]}}
    assert validate_safetensors_header(128, valid, file_size=8 + 128 + 64) == valid

    with pytest.raises(ValueError, match="header length"):
        validate_safetensors_header(-1, valid)
    with pytest.raises(ValueError, match="header length"):
        validate_safetensors_header(MAX_SAFETENSORS_HEADER_BYTES + 1, valid)
    with pytest.raises(ValueError, match="invalid shape"):
        validate_safetensors_header(64, {"w": {"shape": [1] * (MAX_TENSOR_DIMS + 1), "data_offsets": [0, 4]}})
    with pytest.raises(ValueError, match="invalid dimension"):
        validate_safetensors_header(64, {"w": {"shape": [MAX_TENSOR_DIM + 1], "data_offsets": [0, 4]}})
    with pytest.raises(ValueError, match="invalid data_offsets"):
        validate_safetensors_header(64, {"w": {"shape": [4], "data_offsets": [-4, 16]}})
    with pytest.raises(ValueError, match="invalid data_offsets"):
        validate_safetensors_header(64, {"w": {"shape": [4], "data_offsets": [32, 16]}})
    with pytest.raises(ValueError, match="exceeds payload size"):
        validate_safetensors_header(64, {"w": {"shape": [4], "data_offsets": [0, 128]}}, file_size=8 + 64 + 64)


# --- T924.3.2: Jinja template DoS / sandbox escape & corrupted tokenizer binary ---


def test_template_rejects_oversized_deeply_nested_and_forbidden_attrs():
    with pytest.raises(ValueError, match="length"):
        validate_template_source("a" * (MAX_TEMPLATE_CHARS + 1))

    deep = "{% if true %}" * (MAX_TEMPLATE_DEPTH + 1) + "x" + "{% endif %}" * (MAX_TEMPLATE_DEPTH + 1)
    with pytest.raises(ValueError, match="nesting depth"):
        validate_template_source(deep)

    for probe in [
        "{{ ''.__class__.__mro__[1].__subclasses__() }}",
        "{{ lipsum.__globals__ }}",
        "{{ x.f_globals }}",
        "{{ x.gi_frame }}",
    ]:
        with pytest.raises(ValueError, match="forbidden attribute"):
            rendered(probe, {})


def test_template_blocks_range_loop_bomb_and_renders_valid_template():
    bomb = f"{{% for i in range({MAX_LOOP_STEPS + 1}) %}}x{{% endfor %}}"
    with pytest.raises(Exception, match="loop step limit"):
        rendered(bomb, {})

    ok = rendered("{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}", {
        "messages": [{"role": "user", "content": "hello"}],
    })
    assert ok == "user: hello\n"


def _make_tokenizer_bin(pieces: list[tuple[float, bytes]]) -> bytes:
    max_len = max((len(p) for _, p in pieces), default=0)
    out = bytearray(struct.pack("<i", max_len))
    for score, piece in pieces:
        out.extend(struct.pack("<fi", score, len(piece)))
        out.extend(piece)
    return bytes(out)


def test_tokenizer_rejects_invalid_vocab_size_and_huge_piece_length():
    good = _make_tokenizer_bin([(0.0, b"<unk>"), (0.0, b"<s>"), (0.0, b"</s>"), (-1.0, b"a")])
    for bad_size in (0, -5, True, MAX_VOCAB_SIZE + 1):
        with pytest.raises(ValueError, match="Invalid vocab_size"):
            Tokenizer(good, bad_size)

    huge_piece = struct.pack("<ifi", 16, 0.0, MAX_TOKEN_BYTES + 1) + b"a" * 16
    with pytest.raises(ValueError, match="piece length"):
        list(pieces_of(huge_piece))


def test_tokenizer_handles_corrupted_utf8_pieces_safely():
    corrupted = _make_tokenizer_bin([
        (0.0, b"<unk>"),
        (0.0, b"<s>"),
        (0.0, b"</s>"),
        (-1.0, b"\xff\xfe\x80"),
        (-1.0, b"ok"),
    ])
    tok = Tokenizer(corrupted, 5, kind="bytebpe")
    decoded = tok.decode(1, 3)
    assert isinstance(decoded, bytes)
    assert decoded == b"\xff\xfe\x80"
