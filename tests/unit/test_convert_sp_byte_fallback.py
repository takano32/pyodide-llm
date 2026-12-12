"""tests/unit/test_convert_sp_byte_fallback.py (T1593): SentencePiece byte_fallback flag encoding behavior tests."""

from __future__ import annotations

import struct

import pytest
from convert.tokenizer import tokenizer_bin
from convert.tokenizer_sp import (
    sentencepiece_charsmap,
    sentencepiece_options,
    sentencepiece_pieces,
)
from llm import Tokenizer

NORMAL, UNKNOWN, CONTROL, BYTE = 1, 2, 3, 6
UNIGRAM, BPE = 1, 2
BOS_ID = 1
UNK_ID = 0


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


def _piece(text: str, score: float, piece_type: int) -> bytes:
    return _field_bytes(1, text.encode("utf-8")) + _field_fixed32(2, score) + _field_varint(3, piece_type)


def _build_sp_model(
    *,
    model_type: int = UNIGRAM,
    byte_fallback: bool | None = True,
    include_byte_pieces: bool = True,
) -> tuple[bytes, int]:
    """Construct a synthetic SentencePiece .model protobuf with optional byte_fallback and <0x00>..<0xFF> pieces."""
    pieces: list[tuple[str, float, int]] = [
        ("<unk>", 0.0, UNKNOWN),
        ("<s>", 0.0, CONTROL),
        ("</s>", 0.0, CONTROL),
    ]
    if include_byte_pieces:
        pieces.extend((f"<0x{b:02X}>", 0.0, BYTE) for b in range(256))
    words = ["▁", "▁a", "▁b", "a", "b", "▁hi", "hi"]
    pieces.extend((w, -1.0 - idx * 0.1, NORMAL) for idx, w in enumerate(words))

    out = bytearray()
    for text, score, ptype in pieces:
        out.extend(_field_bytes(1, _piece(text, score, ptype)))

    trainer = bytearray(_field_varint(3, model_type))
    if byte_fallback is not None:
        trainer.extend(_field_varint(35, 1 if byte_fallback else 0))
    out.extend(_field_bytes(2, bytes(trainer)))

    # identity normalizer with add_dummy_prefix=True, remove_extra_whitespaces=False
    norm = _field_bytes(1, b"identity") + _field_varint(3, 1) + _field_varint(4, 0)
    out.extend(_field_bytes(3, norm))
    return bytes(out), len(pieces)


def _load_tokenizer(model: bytes, vocab_size: int) -> tuple[Tokenizer, dict[str, object]]:
    opts = sentencepiece_options(model)
    blob = tokenizer_bin(sentencepiece_pieces(model), vocab_size, charsmap=sentencepiece_charsmap(model))
    tok = Tokenizer(
        blob,
        vocab_size,
        kind=str(opts["tokenizer_kind"]),
        collapse=bool(opts.get("collapse", False)),
        unknown=opts.get("unknown"),  # type: ignore[arg-type]
    )
    return tok, opts


def _decode_all(tok: Tokenizer, tokens: list[int]) -> str:
    raw = bytearray()
    prev = BOS_ID
    for tid in tokens:
        raw.extend(tok.decode(prev, tid))
        prev = tid
    return raw.decode("utf-8")


@pytest.mark.parametrize("model_type,kind_name", [(UNIGRAM, "unigram"), (BPE, "bpe")])
def test_byte_fallback_enabled_encodes_unknown_and_multibyte_utf8_losslessly(model_type: int, kind_name: str) -> None:
    model, size = _build_sp_model(model_type=model_type, byte_fallback=True, include_byte_pieces=True)
    pieces = list(sentencepiece_pieces(model))

    # Byte tokens <0x00>..<0xFF> exist at IDs 3..258 and are marked non-matchable (matchable=False)
    assert len(pieces) == size
    for b in range(256):
        text, _score, matchable = pieces[3 + b]
        assert text == f"<0x{b:02X}>"
        assert matchable is False

    tok, opts = _load_tokenizer(model, size)
    assert opts == {"tokenizer_kind": kind_name}
    assert "unknown" not in opts

    # Unknown ASCII ('Z'), 3-byte kanji ('漢'), and 4-byte emoji ('🚀') spell out as UTF-8 <0xXX> byte tokens
    sample = "a Z漢🚀 b"
    ids = tok.encode(sample)
    assert UNK_ID not in ids
    expected_utf8_bytes = [3 + b for b in "Z漢🚀".encode()]
    for byte_id in expected_utf8_bytes:
        assert byte_id in ids
    assert _decode_all(tok, ids) == sample


@pytest.mark.parametrize("model_type,kind_name", [(UNIGRAM, "unigram"), (BPE, "bpe")])
def test_byte_fallback_disabled_without_byte_pieces_falls_back_to_unk(model_type: int, kind_name: str) -> None:
    model, size = _build_sp_model(model_type=model_type, byte_fallback=False, include_byte_pieces=False)
    tok, opts = _load_tokenizer(model, size)
    assert opts == {"tokenizer_kind": kind_name, "unknown": UNK_ID}

    # Unknown ASCII + multi-byte UTF-8 collapse to a single <unk> token (ID 0)
    ids = tok.encode("a Z漢🚀 b")
    assert ids.count(UNK_ID) == 1
    assert _decode_all(tok, ids) == "a  b"


@pytest.mark.parametrize("model_type,kind_name", [(UNIGRAM, "unigram"), (BPE, "bpe")])
def test_explicit_byte_fallback_false_overrides_present_byte_pieces(model_type: int, kind_name: str) -> None:
    """TrainerSpec.byte_fallback=False must disable byte fallback even when <0xXX> BYTE pieces exist in the model."""
    model, size = _build_sp_model(model_type=model_type, byte_fallback=False, include_byte_pieces=True)
    tok, opts = _load_tokenizer(model, size)
    assert opts == {"tokenizer_kind": kind_name, "unknown": UNK_ID}

    ids = tok.encode("a 漢🚀 b")
    assert UNK_ID in ids
    # No <0xXX> byte tokens (IDs 3..258) should be emitted when byte_fallback=False
    assert all(not (3 <= tid < 259) for tid in ids)


def test_byte_fallback_true_without_byte_pieces_safely_uses_unk() -> None:
    model, size = _build_sp_model(model_type=UNIGRAM, byte_fallback=True, include_byte_pieces=False)
    tok, opts = _load_tokenizer(model, size)
    assert opts == {"tokenizer_kind": "unigram", "unknown": UNK_ID}

    ids = tok.encode("a 漢 b")
    assert UNK_ID in ids


def test_encoding_difference_between_byte_fallback_true_and_false() -> None:
    with_fb, size_with = _build_sp_model(model_type=UNIGRAM, byte_fallback=True, include_byte_pieces=True)
    without_fb, size_without = _build_sp_model(model_type=UNIGRAM, byte_fallback=False, include_byte_pieces=True)
    assert size_with == size_without

    tok_with, opts_with = _load_tokenizer(with_fb, size_with)
    tok_without, opts_without = _load_tokenizer(without_fb, size_without)
    assert "unknown" not in opts_with
    assert opts_without["unknown"] == UNK_ID

    text = "hi 日本語🚀 a"
    ids_with = tok_with.encode(text)
    ids_without = tok_without.encode(text)

    assert ids_with != ids_without
    assert UNK_ID not in ids_with
    assert UNK_ID in ids_without
    assert len(ids_with) > len(ids_without)
    assert _decode_all(tok_with, ids_with) == text
    assert _decode_all(tok_without, ids_without) == "hi  a"


def test_corrupted_byte_fallback_wire_type_is_rejected() -> None:
    # Field 35 in TrainerSpec encoded as length-delimited bytes instead of varint
    bad_trainer = _field_varint(3, UNIGRAM) + _field_bytes(35, b"true")
    model = _field_bytes(1, _piece("<unk>", 0.0, UNKNOWN)) + _field_bytes(2, bad_trainer)
    with pytest.raises(ValueError, match="trainer_spec.byte_fallback"):
        sentencepiece_options(model)
