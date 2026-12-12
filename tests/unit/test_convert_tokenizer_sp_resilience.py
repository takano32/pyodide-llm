"""tests/unit/test_convert_tokenizer_sp_resilience.py (T1550): Resilience & boundary tests for convert.tokenizer_sp."""

from __future__ import annotations

import struct
from typing import Any

import pytest
from convert.tokenizer_sp import (
    MAX_VARINT_BYTES,
    UNMATCHABLE,
    protobuf_fields,
    sentencepiece_charsmap,
    sentencepiece_options,
    sentencepiece_pieces,
    sentencepiece_specials,
)


def _encode_varint(value: int) -> bytes:
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def _field_varint(field: int, value: int) -> bytes:
    return _encode_varint((field << 3) | 0) + _encode_varint(value)


def _field_bytes(field: int, payload: bytes) -> bytes:
    return _encode_varint((field << 3) | 2) + _encode_varint(len(payload)) + payload


def _field_fixed32(field: int, value: float) -> bytes:
    return _encode_varint((field << 3) | 5) + struct.pack("<f", value)


def _make_piece(text: bytes, score: float = 0.0, piece_type: int = 1) -> bytes:
    return _field_bytes(1, text) + _field_fixed32(2, score) + _field_varint(3, piece_type)


def _make_model(
    pieces: list[bytes],
    *,
    model_type: int = 1,
    charsmap: bytes = b"",
    add_dummy_prefix: int = 1,
    remove_extra_whitespaces: int = 1,
) -> bytes:
    out = bytearray()
    for p in pieces:
        out.extend(_field_bytes(1, p))
    out.extend(_field_bytes(2, _field_varint(3, model_type)))
    norm = _field_bytes(2, charsmap) + _field_varint(3, add_dummy_prefix) + _field_varint(4, remove_extra_whitespaces)
    out.extend(_field_bytes(3, norm))
    return bytes(out)


def test_empty_model_inputs_return_safe_defaults() -> None:
    assert UNMATCHABLE == -1e9
    assert list(protobuf_fields(b"")) == []
    assert list(sentencepiece_pieces(b"")) == []
    assert sentencepiece_specials(b"") == []
    assert sentencepiece_charsmap(b"") == b""
    assert sentencepiece_options(b"") == {"tokenizer_kind": "unigram", "collapse": True}


@pytest.mark.parametrize("bad_input", [None, "abc", 123, ["a"], {"a": 1}])
def test_non_bytes_inputs_raise_type_error(bad_input: Any) -> None:
    with pytest.raises(TypeError, match="bytes-like"):
        list(protobuf_fields(bad_input))
    with pytest.raises(TypeError, match="bytes-like"):
        list(sentencepiece_pieces(bad_input))
    with pytest.raises(TypeError, match="bytes-like"):
        sentencepiece_specials(bad_input)
    with pytest.raises(TypeError, match="bytes-like"):
        sentencepiece_charsmap(bad_input)
    with pytest.raises(TypeError, match="bytes-like"):
        sentencepiece_options(bad_input)


def test_bytearray_and_memoryview_inputs_work() -> None:
    model = _make_model(
        [
            _make_piece(b"<unk>", 0.0, 2),
            _make_piece(b"<s>", 0.0, 3),
            _make_piece("▁hello".encode(), -1.5, 1),
        ],
        model_type=2,
        charsmap=b"\x01\x02",
        add_dummy_prefix=0,
        remove_extra_whitespaces=0,
    )
    for buf in (bytearray(model), memoryview(model)):
        pieces = list(sentencepiece_pieces(buf))
        assert pieces == [("<unk>", 0.0, False), ("<s>", 0.0, False), ("▁hello", -1.5, True)]
        assert sentencepiece_specials(buf) == ["<s>"]
        assert sentencepiece_charsmap(buf) == b"\x01\x02"
        assert sentencepiece_options(buf) == {"tokenizer_kind": "bpe", "unknown": 0, "prefixed": "never"}


def test_protobuf_wire_format_corruption_guards() -> None:
    # Field number 0 is illegal in protobuf
    with pytest.raises(ValueError, match="field number 0"):
        list(protobuf_fields(b"\x00\x01"))

    # Truncated varint (MSB set at EOF)
    with pytest.raises(ValueError, match="truncated protobuf varint"):
        list(protobuf_fields(b"\x08\x80"))

    # Overlong varint (> 10 bytes)
    overlong = b"\x08" + (b"\x80" * MAX_VARINT_BYTES) + b"\x01"
    with pytest.raises(ValueError, match="exceeds 10 bytes"):
        list(protobuf_fields(overlong))

    # Truncated fixed64 (wire type 1)
    with pytest.raises(ValueError, match="truncated protobuf fixed64"):
        list(protobuf_fields(bytes([(1 << 3) | 1]) + b"\x00\x01\x02"))

    # Truncated fixed32 (wire type 5)
    with pytest.raises(ValueError, match="truncated protobuf fixed32"):
        list(protobuf_fields(bytes([(1 << 3) | 5]) + b"\x00\x01"))

    # Truncated length-delimited payload (wire type 2)
    with pytest.raises(ValueError, match="truncated protobuf length-delimited"):
        list(protobuf_fields(bytes([(1 << 3) | 2, 10]) + b"abc"))

    # Extreme claimed length in length-delimited payload
    huge_len = _encode_varint((1 << 3) | 2) + _encode_varint(10**12) + b"x"
    with pytest.raises(ValueError, match="truncated protobuf length-delimited"):
        list(protobuf_fields(huge_len))

    # Unsupported wire types (3, 4, 6, 7)
    for wt in (3, 4, 6, 7):
        with pytest.raises(ValueError, match="unsupported protobuf wire type"):
            list(protobuf_fields(bytes([(1 << 3) | wt])))


def test_sentencepiece_pieces_rejects_corrupted_fields_and_invalid_utf8() -> None:
    # Non-bytes piece entry (field 1 encoded as varint instead of length-delimited)
    with pytest.raises(ValueError, match="length-delimited bytes"):
        list(sentencepiece_pieces(_field_varint(1, 42)))

    # Invalid UTF-8 in piece text
    bad_utf8 = _field_bytes(1, _make_piece(b"\xff\xfe\xfd", -1.0, 1))
    with pytest.raises(ValueError, match="invalid UTF-8"):
        list(sentencepiece_pieces(bad_utf8))

    # Non-finite score (NaN and Inf)
    for bad_score in (float("nan"), float("inf"), float("-inf")):
        bad_model = _field_bytes(1, _make_piece(b"ok", bad_score, 1))
        with pytest.raises(ValueError, match="non-finite"):
            list(sentencepiece_pieces(bad_model))

    # Wrong wire type for score (varint instead of 4-byte fixed32)
    bad_score_wire = _field_bytes(1, _field_bytes(1, b"ok") + _field_varint(2, 123))
    with pytest.raises(ValueError, match="score field"):
        list(sentencepiece_pieces(bad_score_wire))

    # Wrong wire type for text (varint instead of bytes)
    bad_text_wire = _field_bytes(1, _field_varint(1, 99))
    with pytest.raises(ValueError, match="text field"):
        list(sentencepiece_pieces(bad_text_wire))


def test_sentencepiece_specials_and_charsmap_and_options_corrupted_fields() -> None:
    # Invalid UTF-8 in control piece
    bad_ctrl = _field_bytes(1, _make_piece(b"\x80\x81", 0.0, 3))
    with pytest.raises(ValueError, match="invalid UTF-8"):
        sentencepiece_specials(bad_ctrl)

    # Non-bytes normalizer_spec
    with pytest.raises(ValueError, match="length-delimited bytes"):
        sentencepiece_charsmap(_field_varint(3, 1))

    # Non-bytes precompiled_charsmap inside normalizer_spec
    bad_cmap = _field_bytes(3, _field_varint(2, 123))
    with pytest.raises(ValueError, match="precompiled_charsmap must be bytes"):
        sentencepiece_charsmap(bad_cmap)

    # Unsupported trainer_spec.model_type (e.g. WORD=3 or CHAR=4)
    bad_kind = _make_model([_make_piece(b"a")], model_type=3)
    with pytest.raises(ValueError, match="neither unigram nor BPE"):
        sentencepiece_options(bad_kind)

    # Wrong wire type for trainer_spec
    with pytest.raises(ValueError, match="length-delimited bytes"):
        sentencepiece_options(_field_varint(2, 1))
