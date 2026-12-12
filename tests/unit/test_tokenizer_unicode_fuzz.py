# tests/unit/test_tokenizer_unicode_fuzz.py (T1370)
from __future__ import annotations

import random

import pytest
from convert.tokenizer import tokenizer_bin
from engine.tokenizer import BYTE_CHARS, Tokenizer

EMOJI_POOL = [
    "😀",
    "🚀",
    "👨‍👩‍👧‍👦",
    "🇯🇵",
    "👍🏽",
    "❤️‍🔥",
    "1️⃣",
    "🏳️‍🌈",
    "👩🏽‍💻",
]
RTL_POOL = [
    "مرحبا",
    "العالم",
    "שלום",
    "עולם",
    "\u200f",
    "\u200e",
    "\u202e",
    "\u202c",
    "\u2066",
    "\u2069",
]
COMBINING_POOL = [
    "e\u0301",
    "a\u0300\u0327",
    "o\u0308\u0304",
    "か\u3099",
    "Z\u0300\u0301\u0302\u0303\u0304",
    "न\u094d\u092f",
]
ASTRAL_AND_MISC_POOL = [
    "hello",
    "world",
    "日本語",
    "한국어",
    "𠀀",
    "你",
    "\n",
    "\t",
    " ",
    "  ",
    "!",
    "?",
    "\x00",
    "\u00a0",
    "\u200b",
]
SURROGATE_POOL = ["\ud800", "\ud83d", "\udbff", "\udc00", "\ude00", "\udfff"]


def _build_bpe_or_unigram(kind: str) -> Tokenizer:
    pieces = (
        [("<unk>", 0.0, False), ("<s>", 0.0, False), ("</s>", 0.0, False)]
        + [(f"<0x{b:02X}>", -1.0, True) for b in range(256)]
        + [("▁", -0.5, True), ("▁hello", -0.5, True), ("▁world", -0.5, True), ("▁日本語", -0.5, True)]
    )
    data = tokenizer_bin(pieces, len(pieces))
    return Tokenizer(data, len(pieces), kind=kind)


def _build_bytebpe() -> Tokenizer:
    pieces = [("<unk>", 0.0, False), ("<s>", 0.0, False), ("</s>", 0.0, False)] + [
        (BYTE_CHARS[b], -1.0, True) for b in range(256)
    ]
    data = tokenizer_bin(pieces, len(pieces), spaces=False)
    return Tokenizer(data, len(pieces), kind="bytebpe")


def _fuzz_strings(seed: int, count: int, include_surrogates: bool) -> list[str]:
    rng = random.Random(seed)
    pool = EMOJI_POOL + RTL_POOL + COMBINING_POOL + ASTRAL_AND_MISC_POOL
    if include_surrogates:
        pool = pool + SURROGATE_POOL
    samples: list[str] = []
    for _ in range(count):
        length = rng.randint(1, 24)
        samples.append("".join(rng.choice(pool) for _ in range(length)))
    return samples


@pytest.mark.parametrize("kind", ["bpe", "unigram", "bytebpe"])
def test_unicode_fuzz_roundtrip_reversible(kind: str):
    tok = _build_bytebpe() if kind == "bytebpe" else _build_bpe_or_unigram(kind)
    fixed_cases = [
        "".join(EMOJI_POOL),
        " ".join(RTL_POOL),
        " ".join(COMBINING_POOL),
        "hello 👨‍👩‍👧‍👦 \u200fمرحبا\u202c e\u0301 日本語 𠀀",
        "\t\n\x00\u200b",
    ]
    for sample in fixed_cases + _fuzz_strings(seed=1370, count=80, include_surrogates=False):
        ids = tok.encode(sample)
        assert isinstance(ids, list)
        assert tok.decode_batch(ids) == sample
        assert "".join(tok.decode_stream(ids)) == sample


@pytest.mark.parametrize("kind", ["bpe", "unigram", "bytebpe"])
def test_lone_surrogate_fuzz_never_raises_and_replaces_with_fffd(kind: str):
    tok = _build_bytebpe() if kind == "bytebpe" else _build_bpe_or_unigram(kind)
    edge_cases = [
        "\ud800",
        "\udfff",
        "prefix \ud800 middle \udfff suffix",
        "😀\ud83d\udc00🚀",
        "\u200fمرحبا\ud800e\u0301",
    ]
    for sample in edge_cases + _fuzz_strings(seed=2370, count=40, include_surrogates=True):
        expected = "".join("\ufffd" if 0xD800 <= ord(ch) <= 0xDFFF else ch for ch in sample)
        ids = tok.encode(sample)
        assert tok.decode_batch(ids) == expected
        assert "".join(tok.decode_stream(ids)) == expected
