"""T3117: Unit tests for WordPiece, WordLevel, and ByteLevel pre_tokenizer extensions."""

from __future__ import annotations

import pytest
from convert.tokenizer import (
    pretokenizer_name,
    tokenizer_bin,
    tokenizer_json_options,
    tokenizer_json_pieces,
)
from engine.tokenizer import Tokenizer


def _build_tokenizer(spec: dict, **extra) -> Tokenizer:
    pieces = list(tokenizer_json_pieces(spec))
    options = tokenizer_json_options(spec)
    kwargs = {}
    mapping = {
        "tokenizer_kind": "kind",
        "nfkc": "nfkc",
        "nfc": "nfc",
        "pretokenizer": "pretokenizer",
        "ignore_merges": "ignore_merges",
        "lowercase": "lowercase",
        "unknown": "unknown",
        "spaced": "spaced",
        "continuing_subword_prefix": "continuing_subword_prefix",
        "max_input_chars_per_word": "max_input_chars_per_word",
    }
    for opt_key, arg_name in mapping.items():
        if opt_key in options:
            kwargs[arg_name] = options[opt_key]
    kwargs.update(extra)
    data = tokenizer_bin(pieces, len(pieces), spaces=False)
    return Tokenizer(data, len(pieces), **kwargs)


def _bert_wordpiece_spec(**overrides) -> dict:
    spec = {
        "normalizer": {"type": "BertNormalizer", "lowercase": True},
        "pre_tokenizer": {"type": "BertPreTokenizer"},
        "added_tokens": [
            {"id": 0, "content": "[PAD]", "special": True},
            {"id": 1, "content": "[UNK]", "special": True},
            {"id": 2, "content": "[CLS]", "special": True},
            {"id": 3, "content": "[SEP]", "special": True},
        ],
        "model": {
            "type": "WordPiece",
            "unk_token": "[UNK]",
            "continuing_subword_prefix": "##",
            "max_input_chars_per_word": 20,
            "vocab": {
                "[PAD]": 0,
                "[UNK]": 1,
                "[CLS]": 2,
                "[SEP]": 3,
                "hello": 4,
                "play": 5,
                "##ing": 6,
                "##s": 7,
                "world": 8,
                ",": 9,
                "!": 10,
                "un": 11,
                "##known": 12,
            },
        },
    }
    spec.update(overrides)
    return spec


def _wordlevel_spec(**overrides) -> dict:
    spec = {
        "normalizer": {"type": "Lowercase"},
        "pre_tokenizer": {"type": "WhitespaceSplit"},
        "added_tokens": [
            {"id": 0, "content": "<unk>", "special": True},
            {"id": 1, "content": "<bos>", "special": True},
        ],
        "model": {
            "type": "WordLevel",
            "unk_token": "<unk>",
            "vocab": {
                "<unk>": 0,
                "<bos>": 1,
                "hello": 2,
                "world": 3,
                "fast": 4,
                "cat": 5,
            },
        },
    }
    spec.update(overrides)
    return spec


def test_wordpiece_options_and_roundtrip():
    spec = _bert_wordpiece_spec()
    opts = tokenizer_json_options(spec)
    assert opts["tokenizer_kind"] == "wordpiece"
    assert opts["lowercase"] is True
    assert opts["pretokenizer"] == "bert"
    assert opts["unknown"] == 1
    assert opts["max_input_chars_per_word"] == 20
    assert "continuing_subword_prefix" not in opts

    pieces = list(tokenizer_json_pieces(spec))
    assert [m for _, _, m in pieces[:5]] == [False, False, False, False, True]

    tok = _build_tokenizer(spec)
    ids = tok.encode("Hello, playing worlds!", specials=("[CLS]", "[SEP]"))
    assert ids == [2, 4, 9, 5, 6, 8, 7, 10][:0] + [4, 9, 5, 6, 8, 7, 10]
    decoded = tok.decode_batch(ids, bos=-1)
    assert "hello" in decoded and "playing" in decoded and "worlds" in decoded


def test_wordpiece_specials_and_unknown_fallback():
    spec = _bert_wordpiece_spec()
    tok = _build_tokenizer(spec)
    assert tok.encode("[CLS] hello [SEP]", specials=("[CLS]", "[SEP]")) == [2, 4, 3]
    # Out-of-vocabulary word -> [UNK] (1)
    assert tok.encode("hello xyzzy world") == [4, 1, 8]
    # Word longer than max_input_chars_per_word (20) -> [UNK] (1)
    assert tok.encode("a" * 21) == [1]


def test_wordpiece_custom_prefix_and_pretokenizer_variants():
    spec = _bert_wordpiece_spec(
        pre_tokenizer={"type": "Whitespace"},
        model={
            "type": "WordPiece",
            "unk_token": "[UNK]",
            "continuing_subword_prefix": "@@",
            "vocab": {"[UNK]": 0, "play": 1, "@@ing": 2},
        },
        added_tokens=[{"id": 0, "content": "[UNK]", "special": True}],
    )
    opts = tokenizer_json_options(spec)
    assert opts["pretokenizer"] == "whitespace"
    assert opts["continuing_subword_prefix"] == "@@"
    tok = _build_tokenizer(spec)
    ids = tok.encode("playing")
    assert ids == [1, 2]
    assert tok.decode_batch(ids, bos=-1) == "playing"

    # Sequence pre_tokenizer with WhitespaceSplit + Punctuation -> bert
    seq_spec = _bert_wordpiece_spec(
        pre_tokenizer={"type": "Sequence", "pretokenizers": [{"type": "WhitespaceSplit"}, {"type": "Punctuation"}]}
    )
    assert tokenizer_json_options(seq_spec)["pretokenizer"] == "bert"


def test_wordlevel_options_roundtrip_and_unknown():
    spec = _wordlevel_spec()
    opts = tokenizer_json_options(spec)
    assert opts == {
        "tokenizer_kind": "wordlevel",
        "nfkc": False,
        "nfc": False,
        "pretokenizer": "whitespace",
        "lowercase": True,
        "unknown": 0,
    }
    tok = _build_tokenizer(spec)
    ids = tok.encode("Hello fast cat")
    assert ids == [2, 4, 5]
    assert tok.decode_batch(ids, bos=-1) == "hello fast cat"
    # Unknown word -> <unk> (0)
    assert tok.encode("hello dog cat") == [2, 0, 5]
    # Special token protected
    assert tok.encode("<bos> world", specials=("<bos>",)) == [1, 3]


def test_bytelevel_no_regex_and_add_prefix_space():
    vocab = {"a": 0, "b": 1, "Ġ": 2, "ab": 3, "Ġa": 4, "Ġb": 5}
    base = {
        "model": {"type": "BPE", "vocab": vocab, "merges": ["a b", "Ġ a", "Ġ b"]},
        "added_tokens": [],
    }

    # Standard ByteLevel preserves existing behavior
    std = {**base, "pre_tokenizer": {"type": "ByteLevel", "use_regex": True, "add_prefix_space": False}}
    std_opts = tokenizer_json_options(std)
    assert std_opts["pretokenizer"] == "gpt2"
    assert "spaced" not in std_opts

    # use_regex=False -> pretokenizer "none"
    noregex = {**base, "pre_tokenizer": {"type": "ByteLevel", "use_regex": False, "add_prefix_space": False}}
    noregex_opts = tokenizer_json_options(noregex)
    assert noregex_opts["pretokenizer"] == "none"
    assert "spaced" not in noregex_opts
    assert pretokenizer_name(noregex["pre_tokenizer"]) == "none"

    # add_prefix_space=True -> spaced=True
    prefixed = {**base, "pre_tokenizer": {"type": "ByteLevel", "use_regex": True, "add_prefix_space": True}}
    prefixed_opts = tokenizer_json_options(prefixed)
    assert prefixed_opts["pretokenizer"] == "gpt2"
    assert prefixed_opts["spaced"] is True
    tok_pref = _build_tokenizer(prefixed)
    assert tok_pref.encode("ab") == [2, 3]
    assert tok_pref.decode_batch(tok_pref.encode("ab")) == " ab"

    # Both use_regex=False and add_prefix_space=True
    both = {**base, "pre_tokenizer": {"type": "ByteLevel", "use_regex": False, "add_prefix_space": True}}
    both_opts = tokenizer_json_options(both)
    assert both_opts["pretokenizer"] == "none"
    assert both_opts["spaced"] is True


@pytest.mark.parametrize(
    "bad_spec,match",
    [
        ({"model": {"type": "Char", "vocab": {"a": 0}}}, "only Unigram, byte-level BPE, WordPiece, and WordLevel"),
        ({"model": {"type": "WordPiece", "vocab": {}}}, "missing or empty vocab"),
        ({"model": {"type": "WordLevel", "vocab": ["a", "b"]}}, "missing or empty vocab"),
        ({"model": {"type": "WordPiece", "vocab": {"a": -1}}}, "invalid vocab entry"),
        ({"model": {"type": "WordLevel", "vocab": {"a": True}}}, "invalid vocab entry"),
        ({"model": {"type": "WordPiece", "vocab": {"a": 0, "b": 0}}}, "duplicate id"),
        ({"model": {"type": "WordPiece", "vocab": {"a": 0, "b": 2}}}, "no piece with id 1"),
        ({"model": {"type": "WordPiece", "unk_token": "[MISSING]", "vocab": {"a": 0}}}, "not in vocab"),
        ({"model": {"type": "WordLevel", "unk_token": 123, "vocab": {"a": 0}}}, "invalid unk_token"),
        ({"model": {"type": "WordPiece", "continuing_subword_prefix": 42, "vocab": {"a": 0}}}, "continuing_subword_prefix"),
        ({"model": {"type": "WordPiece", "max_input_chars_per_word": 0, "vocab": {"a": 0}}}, "max_input_chars_per_word"),
        ({"model": {"type": "WordPiece", "max_input_chars_per_word": True, "vocab": {"a": 0}}}, "max_input_chars_per_word"),
    ],
)
def test_invalid_configs_rejected(bad_spec, match):
    with pytest.raises(ValueError, match=match):
        list(tokenizer_json_pieces(bad_spec))


def test_invalid_word_pretokenizer_rejected():
    bad = _bert_wordpiece_spec(pre_tokenizer={"type": "ByteLevel"})
    with pytest.raises(ValueError, match="does not know"):
        tokenizer_json_options(bad)
