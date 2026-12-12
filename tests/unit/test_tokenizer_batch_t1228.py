"""T1228: Regression and bulk-copy optimization tests for engine.tokenizer."""

from __future__ import annotations

import struct

import pytest
from engine.pretokenize import BYTE_CHARS
from engine.tokenizer import Tokenizer


def _build_tokenizer_bin(vocab: list[tuple[bytes, float]]) -> bytes:
    max_len = max((len(p) for p, _ in vocab), default=1)
    out = bytearray(struct.pack("<I", max_len))
    for piece, score in vocab:
        out.extend(struct.pack("<fI", score, len(piece)))
        out.extend(piece)
    return bytes(out)


def _make_unigram_tokenizer(*, with_unknown: bool = False) -> Tokenizer:
    vocab: list[tuple[bytes, float]] = [
        (b"<unk>", -1e9),
        (b"<s>", -1e9),
        (b"</s>", -1e9),
    ]
    if not with_unknown:
        vocab.extend((b"<0x%02X>" % b, -1e9) for b in range(256))
    vocab.extend(
        [
            (b" ", -1.0),
            (b"a", -1.5),
            (b"b", -1.5),
            (b"ab", -0.5),
            (b"aba", -0.2),
            (b" hello", -0.1),
            (b" world", -0.1),
        ]
    )
    data = _build_tokenizer_bin(vocab)
    return Tokenizer(
        data,
        len(vocab),
        kind="unigram",
        unknown=0 if with_unknown else None,
    )


def _make_bytebpe_tokenizer() -> Tokenizer:
    vocab: list[tuple[bytes, float]] = [
        (b"<|endoftext|>", -1e9),
    ]
    for b in range(256):
        ch = chr(b).translate(BYTE_CHARS).encode("utf-8")
        vocab.append((ch, -1000.0 - b))
    # Merge "hi"
    hi = b"hi".decode("latin-1").translate(BYTE_CHARS).encode("utf-8")
    vocab.append((hi, -1.0))
    data = _build_tokenizer_bin(vocab)
    return Tokenizer(data, len(vocab), kind="bytebpe")


def test_unigram_large_encode_linear_and_utf8_byte_fallback() -> None:
    tok = _make_unigram_tokenizer(with_unknown=False)
    # 6000-char string exercises Viterbi backtracking without O(N^2) list prepends
    long_text = ("aba hello world " * 375).strip()
    ids = tok.encode(long_text)
    assert len(ids) > 500
    assert tok.decode_batch(ids, bos=1) == "".join(tok.decode_stream(ids, bos=1))
    assert tok.decode_batch(ids, bos=1) == long_text

    # Multi-byte UTF-8 character not in vocab falls back to 3 byte tokens and decodes cleanly
    jp = "あいう"
    jp_ids = tok.encode(jp)
    assert tok.decode_batch(jp_ids, bos=1) == jp
    assert tok.decode_batch(jp_ids, bos=1) == "".join(tok.decode_stream(jp_ids, bos=1))


def test_unigram_unknown_run_collapses_to_single_token() -> None:
    tok = _make_unigram_tokenizer(with_unknown=True)
    ids = tok.encode("abXYZab")
    assert ids.count(0) == 1
    # Unknown token decodes to empty string in both decode_batch and decode_stream
    assert tok.decode_batch(ids, bos=1) == "".join(tok.decode_stream(ids, bos=1))


def test_encode_batch_and_decode_batch_parity_and_cache() -> None:
    tok = _make_bytebpe_tokenizer()
    texts = ["hi there", "hi <|endoftext|> hi", "日本語テスト", ""]
    specials = ("<|endoftext|>",)
    batched = tok.encode_batch(texts, specials=specials)
    singles = [tok.encode(t, specials=specials) for t in texts]
    assert batched == singles

    for ids in batched:
        assert tok.decode_batch(ids, bos=0) == "".join(tok.decode_stream(ids, bos=0))

    # decode_bytes caches decoded bytes per token ID (same object identity on repeat)
    sample_id = batched[0][0]
    first = tok.decode(None, sample_id, bos=0)
    second = tok.decode(None, sample_id, bos=0)
    assert first is second

    with pytest.raises(ValueError):
        tok.encode_batch(["hi"], literal=True)
