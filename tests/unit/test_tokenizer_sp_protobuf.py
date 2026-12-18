"""tests/unit/test_tokenizer_sp_protobuf.py (T3133): Protobuf extension fields & wire-type diagnostics for convert.tokenizer_sp."""

from __future__ import annotations

import struct

import pytest
from convert.tokenizer_sp import (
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


def _field_fixed64(field: int, value: bytes) -> bytes:
    assert len(value) == 8
    return _encode_varint((field << 3) | 1) + value


def _field_bytes(field: int, payload: bytes) -> bytes:
    return _encode_varint((field << 3) | 2) + _encode_varint(len(payload)) + payload


def _field_fixed32(field: int, value: bytes) -> bytes:
    assert len(value) == 4
    return _encode_varint((field << 3) | 5) + value


def _piece(text: bytes, score: float = 0.0, piece_type: int = 1, extra: bytes = b"") -> bytes:
    return _field_bytes(1, text) + _field_fixed32(2, struct.pack("<f", score)) + _field_varint(3, piece_type) + extra


def _unknown_extension_block(base_field: int) -> bytes:
    """One unknown field of each supported wire type (0 varint, 1 fixed64, 2 bytes, 5 fixed32)."""
    return (
        _field_varint(base_field, 123456789)
        + _field_fixed64(base_field + 1, struct.pack("<Q", 0x0102030405060708))
        + _field_bytes(base_field + 2, b"\x0b\x0f\xff\xfeopaque-ext")
        + _field_fixed32(base_field + 3, struct.pack("<f", -3.25))
    )


def test_protobuf_fields_decodes_all_supported_wire_types() -> None:
    f64 = struct.pack("<d", 3.141592653589793)
    f32 = struct.pack("<f", -2.5)
    payload = (
        _field_varint(1, 0)
        + _field_varint(2, 1 << 63)
        + _field_fixed64(15, f64)
        + _field_bytes(16, b"hello")
        + _field_fixed32(1000, f32)
    )
    decoded = list(protobuf_fields(payload))
    assert decoded == [
        (1, 0),
        (2, 1 << 63),
        (15, f64),
        (16, b"hello"),
        (1000, f32),
    ]
    assert list(protobuf_fields(memoryview(bytearray(payload)))) == decoded


def test_unknown_extension_fields_skipped_in_model_trainer_normalizer_and_piece() -> None:
    ext_top_before = _unknown_extension_block(50)
    ext_top_mid = _unknown_extension_block(60)
    ext_top_after = _unknown_extension_block(70)
    ext_piece = _unknown_extension_block(20)
    ext_trainer = _unknown_extension_block(100)
    ext_norm = _unknown_extension_block(30)

    pieces = [
        _piece(b"<unk>", 0.0, 2, extra=ext_piece),
        _piece(b"<s>", 0.0, 3, extra=ext_piece),
        _piece("▁hello".encode(), -1.25, 1, extra=ext_piece),
    ]
    trainer = _field_varint(3, 2) + ext_trainer + _field_varint(35, 0)
    norm = _field_bytes(2, b"\xaa\xbb\xcc") + ext_norm + _field_varint(3, 0) + _field_varint(4, 0)

    model = (
        ext_top_before
        + _field_bytes(1, pieces[0])
        + ext_top_mid
        + _field_bytes(1, pieces[1])
        + _field_bytes(2, trainer)
        + _field_bytes(1, pieces[2])
        + _field_bytes(3, norm)
        + ext_top_after
    )

    assert list(sentencepiece_pieces(model)) == [
        ("<unk>", 0.0, False),
        ("<s>", 0.0, False),
        ("▁hello", -1.25, True),
    ]
    assert sentencepiece_specials(model) == ["<s>"]
    assert sentencepiece_charsmap(model) == b"\xaa\xbb\xcc"
    assert sentencepiece_options(model) == {
        "tokenizer_kind": "bpe",
        "unknown": 0,
        "prefixed": "never",
    }


@pytest.mark.parametrize(
    ("wire_type", "label"),
    [
        (3, "deprecated proto2 start group"),
        (4, "deprecated proto2 end group"),
        (6, "invalid"),
        (7, "invalid"),
    ],
)
def test_unsupported_wire_type_diagnostics(wire_type: int, label: str) -> None:
    prefix = _field_varint(1, 42)
    bad = prefix + _encode_varint((9 << 3) | wire_type)
    with pytest.raises(ValueError) as exc_info:
        list(protobuf_fields(bad))
    msg = str(exc_info.value)
    assert f"unsupported protobuf wire type {wire_type}" in msg
    assert label in msg
    assert "field 9" in msg
    assert f"offset {len(prefix)}" in msg


@pytest.mark.parametrize("short_len", [0, 1, 3, 7])
def test_truncated_fixed64_reports_field_and_offset(short_len: int) -> None:
    prefix = _field_varint(1, 7)
    data = prefix + _encode_varint((42 << 3) | 1) + (b"\x00" * short_len)
    with pytest.raises(ValueError, match=rf"truncated protobuf fixed64 field 42 at offset {len(prefix)}"):
        list(protobuf_fields(data))


@pytest.mark.parametrize("short_len", [0, 1, 2, 3])
def test_truncated_fixed32_reports_field_and_offset(short_len: int) -> None:
    prefix = _field_varint(1, 7)
    data = prefix + _encode_varint((12 << 3) | 5) + (b"\x00" * short_len)
    with pytest.raises(ValueError, match=rf"truncated protobuf fixed32 field 12 at offset {len(prefix)}"):
        list(protobuf_fields(data))


def test_truncated_length_delimited_and_varint_report_offsets() -> None:
    # Truncated length-delimited payload
    prefix = _field_varint(1, 1)
    bad_len = prefix + _encode_varint((7 << 3) | 2) + _encode_varint(5) + b"ab"
    with pytest.raises(
        ValueError,
        match=rf"truncated protobuf length-delimited field 7 at offset {len(prefix)} \(need 5 bytes, have 2\)",
    ):
        list(protobuf_fields(bad_len))

    # Truncated varint inside value
    bad_varint = prefix + _encode_varint((8 << 3) | 0) + b"\x80\x80"
    with pytest.raises(ValueError, match=rf"truncated protobuf varint at offset {len(prefix) + 1}"):
        list(protobuf_fields(bad_varint))

    # Field number 0 with offset
    bad_zero = prefix + b"\x00"
    with pytest.raises(ValueError, match=rf"invalid protobuf field number 0 at offset {len(prefix)}"):
        list(protobuf_fields(bad_zero))


def test_invalid_wire_type_inside_nested_spec_is_reported() -> None:
    # Start-group wire type inside trainer_spec
    bad_trainer = _field_varint(3, 1) + _encode_varint((99 << 3) | 3)
    model = _field_bytes(2, bad_trainer)
    with pytest.raises(ValueError, match=r"deprecated proto2 start group.*field 99"):
        sentencepiece_options(model)

    # Invalid wire type 6 inside normalizer_spec
    bad_norm = _field_bytes(2, b"") + _encode_varint((88 << 3) | 6)
    model_norm = _field_bytes(3, bad_norm)
    with pytest.raises(ValueError, match=r"unsupported protobuf wire type 6 \(invalid\) for field 88"):
        sentencepiece_charsmap(model_norm)
