"""T3077: Contract and unit tests for expanded GGUF_PRETOKENIZERS and engine pre-tokenizer modes."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "src" / "python"))

from convert.gguf_tokenizer import (
    CONTROL,
    GGUF_IGNORE_MERGES,
    GGUF_NFC,
    GGUF_PRETOKENIZERS,
    NORMAL,
    gguf_bytebpe,
    gguf_tokenizer,
)
from engine.pretokenize import (
    BYTE_CHARS,
    DEEPSEEK_LLM_LETTERS,
    SUPPORTED_PRETOKENIZERS,
    pretokenize,
)
from engine.tokenizer import Tokenizer

REQUIRED_T3077_NAMES: tuple[str, ...] = (
    "deepseek-llm",
    "deepseek-coder",
    "deepseek-v3",
    "deepseek3",
    "falcon",
    "falcon3",
    "mpt",
    "starcoder",
    "refact",
    "command-r",
    "olmo",
    "chatglm-bpe",
    "glm4",
    "exaone",
    "exaone4",
    "baichuan",
    "superbpe",
    "bailingmoe",
    "seed-coder",
    "hunyuan",
    "hunyuan-dense",
    "kimi-k2",
    "lfm3",
    "nemotron",
    "granite",
    "chameleon",
    "dbrx",
    "jais",
    "codeshell",
    "bloom",
    "gpt-2",
)

DIVERSE_SAMPLES: tuple[str, ...] = (
    "Hello, world! It's 2026-12-17.",
    "DON'T we'll We'Ll HTTPServer's",
    "日本語のテスト：東京タワー1234567円！",
    "漢字とカタカナ、ひらがな。English混在text",
    "안녕하세요 세계 987654321",
    "def foo(x: int = 42) -> str:\n    return f'{x + 1}'\n\n",
    "    four spaces  two spaces   three   \n\t\ttabs\r\n",
    "🚀🔥✨ emoji 👨‍👩‍👧‍👦 test!?\n\n",
    "$100 + €20 = ¥3000 (1,234,567)",
    "e\u0301te\u0301 か\u3099き\u3099",
    "<sentinel:12> IMGIMGABCDZ hello  world    foo\tbar",
    "a  1   22   333   4444   55555   666666   7777777",
    "foo.bar/baz::qux->val | a & b ^ c ~ d `e`",
    "",
    "   ",
    "\n\n\r\n",
)


def _byte_level_vocab_meta(pre: str) -> dict[str, Any]:
    """Minimal valid byte-level BPE GGUF metadata covering all 256 single-byte tokens plus one merge."""
    tokens = ["<|endoftext|>"] + [BYTE_CHARS[b] for b in range(256)] + ["He"]
    token_types = [CONTROL] + [NORMAL] * 257
    return {
        "tokenizer.ggml.model": "gpt2",
        "tokenizer.ggml.pre": pre,
        "tokenizer.ggml.tokens": tokens,
        "tokenizer.ggml.token_type": token_types,
        "tokenizer.ggml.merges": ["H e"],
        "tokenizer.ggml.bos_token_id": 0,
        "tokenizer.ggml.eos_token_id": 0,
    }


class TestGgufPretokenizerContract:
    def test_all_required_t3077_names_are_registered(self) -> None:
        missing = [name for name in REQUIRED_T3077_NAMES if name not in GGUF_PRETOKENIZERS]
        assert missing == []

    def test_every_gguf_pretokenizer_maps_to_explicitly_supported_engine_mode(self) -> None:
        unsupported = {
            gguf_name: mode
            for gguf_name, mode in GGUF_PRETOKENIZERS.items()
            if mode not in SUPPORTED_PRETOKENIZERS
        }
        assert unsupported == {}

    def test_nfc_and_ignore_merges_only_reference_registered_names(self) -> None:
        assert set(GGUF_NFC) <= set(GGUF_PRETOKENIZERS)
        assert set(GGUF_IGNORE_MERGES) <= set(GGUF_PRETOKENIZERS)

    def test_default_pretokenizer_remains_refused(self) -> None:
        assert "default" not in GGUF_PRETOKENIZERS
        meta = _byte_level_vocab_meta("default")
        with pytest.raises(ValueError, match="splits text as default"):
            gguf_bytebpe(meta, meta["tokenizer.ggml.tokens"], lambda _i: NORMAL)

    @pytest.mark.parametrize("gguf_name", sorted(GGUF_PRETOKENIZERS))
    def test_every_gguf_pretokenizer_runs_losslessly_without_raising(self, gguf_name: str) -> None:
        meta = _byte_level_vocab_meta(gguf_name)
        _pieces, options, spaces = gguf_bytebpe(meta, meta["tokenizer.ggml.tokens"], lambda _i: NORMAL)
        assert spaces is False
        assert options["pretokenizer"] == GGUF_PRETOKENIZERS[gguf_name]
        assert options["nfc"] is (gguf_name in GGUF_NFC)
        assert options["ignore_merges"] is (gguf_name in GGUF_IGNORE_MERGES)
        mode = options["pretokenizer"]
        for sample in DIVERSE_SAMPLES:
            pieces = pretokenize(sample, mode)
            assert isinstance(pieces, list)
            assert "".join(pieces) == sample


class TestNewPretokenizerBehavior:
    def test_deepseek_v3_splits_digits_by_three_cjk_and_punct_letters(self) -> None:
        assert pretokenize("1234567", "deepseek-v3") == ["123", "456", "7"]
        assert pretokenize("東京タワー2026", "deepseek-v3") == ["東京タワー", "202", "6"]
        assert pretokenize(".hello def foo(x):", "deepseek-v3") == [".hello", " def", " foo", "(x", "):"]
        assert pretokenize("a   b", "deepseek-v3") == ["a", "  ", " b"]
        assert pretokenize("🚀🔥 test", "deepseek-v3") == ["🚀🔥", " test"]

    def test_deepseek_coder_splits_single_digits_cjk_code_and_spaces(self) -> None:
        assert pretokenize("2026", "deepseek-coder") == ["2", "0", "2", "6"]
        assert pretokenize("def foo(x=12):\n    return x", "deepseek-coder") == [
            "def", " foo", "(", "x", "=", "1", "2", "):", "\n", "   ", " return", " x",
        ]
        assert pretokenize("日本語123", "deepseek-coder") == ["日本語", "1", "2", "3"]
        assert pretokenize("🚀 test", "deepseek-coder") == ["🚀", " test"]

    def test_deepseek_llm_preserves_digit_runs_and_splits_cjk_and_trailing_spaces(self) -> None:
        assert pretokenize("2026", "deepseek-llm") == ["2026"]
        assert pretokenize("Hello   \n東京123", "deepseek-llm") == ["Hello", "   ", "\n", "東京", "123"]
        assert pretokenize("🚀🔥 test", "deepseek-llm") == ["🚀🔥", " test"]

    def test_falcon_splits_punctuation_and_three_digit_ascii_groups(self) -> None:
        assert pretokenize("1234567", "falcon") == ["123", "456", "7"]
        assert pretokenize("a+b=c", "falcon") == ["a", "+", "b", "=", "c"]
        assert pretokenize("    four  two", "falcon") == ["   ", " four", " ", " two"]
        assert pretokenize("日本語🚀", "falcon") == ["日本語", "🚀"]

    def test_bloom_and_viking_word_and_digit_splitting(self) -> None:
        assert pretokenize("Hello, world! 12345", "bloom") == ["Hello", ",", " world", "!", " 12345"]
        assert pretokenize("Hello, world! 12345", "viking") == [
            "Hello", ",", " world", "!", " ", "1", "2", "3", "4", "5",
        ]
        assert pretokenize("東京、大阪。", "bloom") == ["東京", "、", "大阪", "。"]
        assert pretokenize("a   b", "bloom") == ["a", "  ", " b"]

    def test_superbpe_keeps_multiword_spaces_and_groups_digits_from_right(self) -> None:
        assert pretokenize("hello world   foo", "superbpe") == ["hello world   foo"]
        assert pretokenize("1234567", "superbpe") == ["1", "234", "567"]
        assert pretokenize("東京20261217🚀", "superbpe") == ["東京", "20", "261", "217", "🚀"]

    def test_seed_coder_does_not_swallow_newlines_after_punctuation(self) -> None:
        assert pretokenize("foo!\n\nbar", "seed-coder") == ["foo", "!", "\n\n", "bar"]
        assert pretokenize("foo!\n\nbar", "qwen") == ["foo", "!\n\n", "bar"]
        assert pretokenize("x = 42\n    y = 9", "seed-coder") == [
            "x", " =", " ", "4", "2", "\n", "   ", " y", " =", " ", "9",
        ]

    def test_bailingmoe_splits_contractions_single_digits_and_spaces(self) -> None:
        assert pretokenize("It's 2026!", "bailingmoe") == ["It", "'s", " ", "2", "0", "2", "6", "!"]
        assert pretokenize("日本語  🚀", "bailingmoe") == ["日本語", " ", " 🚀"]

    def test_kimi_k2_isolates_han_from_latin_and_kana(self) -> None:
        assert pretokenize("東京Tower", "kimi-k2") == ["東京", "Tower"]
        assert pretokenize(" 東京", "kimi-k2") == [" ", "東京"]
        assert pretokenize("HelloWorld It's 12345", "kimi-k2") == ["Hello", "World", " It's", " ", "123", "45"]
        assert pretokenize("日本語のtext🚀", "kimi-k2") == ["日本語", "のtext", "🚀"]

    def test_chameleon_splits_sentinels_image_tokens_indentation_digits_and_punct(self) -> None:
        assert pretokenize("<sentinel:7> IMGIMGABCDZ", "chameleon") == ["<", "sentinel", ":", "7", ">", " ", "IMGIMGABCDZ"]
        assert pretokenize("    a  b\tc", "chameleon") == ["    ", "a", "  ", "b", "\t", "c"]
        assert pretokenize("x=42!", "chameleon") == ["x", "=", "4", "2", "!"]
        assert pretokenize("日本語🚀", "chameleon") == ["日本語", "🚀"]

    def test_alias_flags_match_llama_cpp(self) -> None:
        for name in ("falcon3", "llama3", "glm4", "nemotron", "pixtral", "qwen4"):
            assert name in GGUF_IGNORE_MERGES
        for name in ("chatglm-bpe", "dbrx", "lfm3", "mpt", "olmo", "starcoder", "bloom", "superbpe"):
            assert name not in GGUF_IGNORE_MERGES
        for name in ("qwen2", "qwen35", "qwen4", "deepseek-r1-qwen", "baichuan"):
            assert name in GGUF_NFC
        assert GGUF_PRETOKENIZERS["deepseek3"] == "deepseek-v3"
        assert GGUF_PRETOKENIZERS["hunyuan-dense"] == "deepseek-v3"
        assert GGUF_PRETOKENIZERS["hunyuan"] == "qwen"
        assert GGUF_PRETOKENIZERS["granite"] == "gpt2"
        assert GGUF_PRETOKENIZERS["exaone4"] == "gpt2"
        assert GGUF_PRETOKENIZERS["exaone"] == "gpt2-digits"
        assert GGUF_PRETOKENIZERS["command-r"] == "gpt2-digits"
        assert GGUF_PRETOKENIZERS["starcoder"] == "gpt2-digits"
        assert GGUF_PRETOKENIZERS["refact"] == "gpt2-digits"
        assert GGUF_PRETOKENIZERS["codeshell"] == "gpt2-digits"


class TestLlamaCppRegexParity:
    """Verify every newly added pure-stdlib pre-tokenizer matches llama.cpp's Unicode regexes."""

    @staticmethod
    def _run_regex_stages(regex_mod: Any, exprs: list[str], text: str, flags: int = 0) -> list[str]:
        pieces = [text]
        for expr in exprs:
            pat = regex_mod.compile(expr, flags)
            nxt: list[str] = []
            for p in pieces:
                at = 0
                for m in pat.finditer(p):
                    if m.start() > at:
                        nxt.append(p[at:m.start()])
                    if m.end() > m.start():
                        nxt.append(p[m.start():m.end()])
                    at = m.end()
                if at < len(p):
                    nxt.append(p[at:])
            pieces = nxt
        return pieces

    @pytest.mark.parametrize(
        "mode, exprs, use_v1",
        [
            (
                "deepseek-v3",
                [
                    r"\p{N}{1,3}",
                    "[一-龥぀-ゟ゠-ヿ]+",
                    r'[!"#$%&\'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+',
                ],
                False,
            ),
            (
                "deepseek-llm",
                [
                    "[\r\n]",
                    rf"\s?[{DEEPSEEK_LLM_LETTERS}]+",
                    r"\s?[!-/:-~！-／：-～‘-‟　-。]+",
                    r"\s+$",
                    "[一-龥ࠀ-一가-퟿]+",
                    r"\p{N}+",
                ],
                False,
            ),
            (
                "deepseek-coder",
                ["[\r\n]", r"\s?\p{L}+", r"\s?\p{P}+", "[一-龥ࠀ-一가-퟿]+", r"\p{N}"],
                False,
            ),
            (
                "falcon",
                [
                    r"[\p{P}\$\+<=>\^~\|`]+",
                    r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)",
                    r"[0-9][0-9][0-9]",
                ],
                False,
            ),
            ("bloom", [r" ?[^(\s|.,!?…。，、।۔،)]+"], False),
            ("viking", [r" ?[^(\s|.,!?…。，、।۔،)]+", r"\p{N}"], False),
            ("superbpe", [r"\p{N}+", r"\d{1,3}(?=(?:\d{3})*(?!\d))"], False),
            (
                "bailingmoe",
                [r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"],
                False,
            ),
            (
                "seed-coder",
                [r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}\r\n]+|\s*[\r\n]+|\s+(?!\S)|\s+"],
                False,
            ),
            (
                "kimi-k2",
                [
                    r"[\p{Han}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}--[\p{Han}]]*[\p{Ll}\p{Lm}\p{Lo}\p{M}--[\p{Han}]]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}--[\p{Han}]]+[\p{Ll}\p{Lm}\p{Lo}\p{M}--[\p{Han}]]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
                ],
                True,
            ),
            (
                "chameleon",
                [
                    r"<sentinel:[0-9]+>",
                    r"(IMGIMG)((A|B|C|D|E|F|G|H|I){1,4})Z",
                    "([\t\n]|    |  )",
                    r"\p{N}",
                    r"[\p{P}!-/:-@\[-`{-~]",
                    r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)",
                ],
                False,
            ),
        ],
    )
    def test_matches_llama_cpp_regex(self, mode: str, exprs: list[str], use_v1: bool) -> None:
        regex_mod = pytest.importorskip("regex")
        flags = regex_mod.VERSION1 if use_v1 else 0
        for sample in DIVERSE_SAMPLES:
            assert pretokenize(sample, mode) == self._run_regex_stages(regex_mod, exprs, sample, flags), (mode, sample)


class TestTokenizerEndToEndRoundTrip:
    @pytest.mark.parametrize(
        "gguf_pre",
        ["deepseek-v3", "deepseek-coder", "deepseek-llm", "falcon", "falcon3", "glm4", "kimi-k2", "superbpe", "chameleon", "bloom", "bailingmoe", "seed-coder", "nemotron"],
    )
    def test_gguf_tokenizer_to_engine_encode_decode_roundtrip(self, gguf_pre: str) -> None:
        meta = _byte_level_vocab_meta(gguf_pre)
        vocab_size = len(meta["tokenizer.ggml.tokens"])
        blob, options, _cfg, _controls, _added = gguf_tokenizer(meta, vocab_size)
        tok = Tokenizer(
            blob,
            vocab_size,
            kind=options["tokenizer_kind"],
            nfkc=options["nfkc"],
            nfc=options["nfc"],
            pretokenizer=options["pretokenizer"],
            ignore_merges=options["ignore_merges"],
        )
        sample = "Hello 東京 🚀 2026  def f(x):\n    return x"
        ids = tok.encode(sample)
        assert ids
        assert tok.decode_batch(ids) == sample
