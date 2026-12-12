# tests/unit/test_translation_vocab_cache.py (T1379)
from __future__ import annotations

import struct

from engine.translating import (
    MAX_VOCAB_CACHE,
    clear_vocabulary_cache,
    vocabulary,
    vocabulary_cache_info,
)


def _varint(value: int) -> bytes:
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def _field_bytes(field_no: int, payload: bytes) -> bytes:
    return _varint((field_no << 3) | 2) + _varint(len(payload)) + payload


def _field_varint(field_no: int, value: int) -> bytes:
    return _varint((field_no << 3) | 0) + _varint(value)


def _field_float(field_no: int, value: float) -> bytes:
    return _varint((field_no << 3) | 5) + struct.pack("<f", value)


def _synthetic_spm(tag: str) -> bytes:
    """Build a minimal valid SentencePiece protobuf binary with 3 pieces (<unk>, </s>, tag)."""
    pieces = [
        _field_bytes(1, b"<unk>") + _field_float(2, 0.0) + _field_varint(3, 2),
        _field_bytes(1, b"</s>") + _field_float(2, 0.0) + _field_varint(3, 3),
        _field_bytes(1, f"▁{tag}".encode()) + _field_float(2, -1.0) + _field_varint(3, 1),
    ]
    trainer_spec = _field_varint(3, 1)  # UNIGRAM = 1
    body = b"".join(_field_bytes(1, p) for p in pieces) + _field_bytes(2, trainer_spec)
    return body


def test_vocabulary_cache_reuses_parsed_tokenizer_and_evicts_lru():
    clear_vocabulary_cache()
    spm_a = _synthetic_spm("alpha")
    spm_b = _synthetic_spm("beta")

    tok1 = vocabulary(spm_a)
    tok2 = vocabulary(spm_a)
    assert tok1 is tok2
    info = vocabulary_cache_info()
    assert info["misses"] == 1
    assert info["hits"] == 1
    assert info["size"] == 1

    tok_b = vocabulary(spm_b)
    assert tok_b is not tok1
    assert vocabulary_cache_info()["size"] == 2

    # Fill beyond MAX_VOCAB_CACHE and verify bounded LRU eviction
    for idx in range(MAX_VOCAB_CACHE + 2):
        vocabulary(_synthetic_spm(f"extra-{idx}"))
    assert vocabulary_cache_info()["size"] == MAX_VOCAB_CACHE

    clear_vocabulary_cache()
    assert vocabulary_cache_info()["size"] == 0
    assert vocabulary_cache_info()["hits"] == 0
