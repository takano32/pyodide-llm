# Byte-level BPE (GPT-2, SmolLM2, Qwen): the pre-tokenizers and the whole path tokenizer.json -> converter ->
# tokenizer.bin -> engine, against Hugging Face's own tokenizers. The vocabularies are trained here in a second,
# so nothing is downloaded and no file is checked in.
import json
import os
import random
import unicodedata

import pytest
from conftest import CORPUS, TEXTS
from llama2_convert import tokenizer_bin, tokenizer_json_options, tokenizer_json_pieces
from llm import Tokenizer, pretokenize

tokenizers = pytest.importorskip("tokenizers", reason="pip install tokenizers to check against the real one")

GPT2_PATTERN = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"
QWEN_PATTERN = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*"
                r"|\s*[\r\n]+|\s+(?!\S)|\s+")
# T229: Qwen3.5's (Qwen/Qwen3.5-0.8B's tokenizer.json), Qwen's with the combining marks taken into a word
QWEN35_PATTERN = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
                  r"|\s*[\r\n]+|\s+(?!\S)|\s+")
# T254: MiniCPM5's (openbmb/MiniCPM5-1B's tokenizer.json), two Splits: the numbers cut off three at a time, then Llama
# 3's pattern with \p{N}+ on each piece
MINICPM5_PATTERNS = (r"\p{N}{1,3}", QWEN_PATTERN.replace(r"|\p{N}|", r"|\p{N}+|"))
# T340: Spark-X2.5's (XHToken/Spark-X2.5-1.7B's tokenizer.json), three Splits and then Digits(individual_digits)
SPARK_PATTERNS = (r"\p{N}{1,3}", "[一-龥぀-ゟ゠-ヿ]+",
                  r"""[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^""" + "\r\n" + r"""\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+"""
                  + r"""| ?[\p{P}\p{S}]+|[""" + "\r\n" + r"""]|\s+(?!\S)|\s+""")
# T611: Mistral's Tekken (cyberagent/Mistral-Nemo-Japanese-Instruct-2408's tokenizer.json), one Split whose letters are
# told apart by their cases
TEKKEN_PATTERN = (r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?"
                  r"[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+"
                  r"|\s+(?!\S)|\s+")
# T256: GPT-4o's (o200k's: microsoft/Phi-4-mini-instruct's and kakaocorp/kanana-2-3b-instruct's tokenizer.json),
# Tekken's with a contraction after each word, whatever its case, and the numbers three at a time
GPT4O_PATTERN = (r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
                 r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
                 r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+")
# where GPT-4o's is not Tekken's: contractions after words of each case and of none, after a mark, the folds of (?i)
# (ſ for s), an apostrophe that is no contraction, numbers of more than three digits
GPT4OED = ["it's DON'T", "WE'LL we'll We'Ll", "HTTPServer's", "x'ſ X'ſt", "あ's ʰ'd", "e\u0301's", "'s alone", "''s",
           "can't've", "I'M I'm", "1234567 89", "Don't'", "o'clock", "rock'n'roll", "ǅ'S"]
# where Tekken's is none of the others: words cut where the case turns, capitals before a word, title case, the
# letters of no case on both sides, slashes after punctuation, contractions (which it does not name)
TEKKENED = ["HelloWorld", "HTTPServer", "iPhone", "ǅungla ǈ", "ABCdef GHI", "東京Tower", "カタカナABCdef", "ʰaʰ",
            "a/b//c", "x:// y", ".../\n", "it's DON'T", "e\u0301E\u0301", "\u0301ABC", "日本語のtextとTEXT"]
# where Spark-X2.5's is none of the others: punctuation before a word, the ideographs and the kana (and what of their
# blocks is no letter: ゠, ・, ー, ゛, the voicing marks), the symbols, a line break after a space
SPARKED = [".hello", "-abc def", "'s it's", "(Hello) [x]", "漢字とカタカナ、ひらがな。", "ア゠イ・ウー", "がき゛く",
           "日本語text混ざる", "a\r\n b", " \n\n x", "$100 + €20 = ¥3", "→→ ←", "#tag @user", "龥龦", "x‍y", "2026年10月15日"]
# where the two stages are not Llama 3's one: runs of spaces before a number, numbers of more than three digits,
# numbers next to words, contractions, line breaks and punctuation
NUMBERED = ["a  1", "Hello 123  45 world", "12345 a1b", "1  \n 2", "in 2013,  2014 and   20156", "x\t\t7", " 1", "  1",
            "1  ", "1 2  3   4", "①②③④ Ⅻ", "a\n\n 12", "it's 1's", "3.14159", "1,234,567", "\r\n  42", "２０２６年１０月", "!!  7"]
# texts with marks: a letter and its accent, a kana and its voicing mark, Devanagari and Thai vowel signs, an
# enclosing mark, a mark that begins the text, follows a digit, a space, a line break, punctuation
MARKED = ["e\u0301te\u0301", "\u304b\u3099\u304d", "\u0915\u093e\u092e", "\u0e01\u0e31\u0e19", "a\u20dd b",
          "\u0301a", "1\u0301", " \u0301a", "\n\u0301a", "!\u0301!", "a\u0301\u0301 \u0301", "it's\u0301", "'\u0301s"]


def trained(pattern, digits):
    """A small byte-level BPE, and the tokenizer.json it saves. pattern: a Split's, or those of several (T254).
    digits: a Digits(individual_digits) in front, or "after" the Splits (T340)."""
    from tokenizers import Tokenizer as Real
    from tokenizers import decoders, models, pre_tokenizers, trainers
    real = Real(models.BPE())
    steps = ([pre_tokenizers.Digits(individual_digits=True)] if digits is True else [])
    steps += [pre_tokenizers.Split(tokenizers.Regex(one), behavior="isolated")
              for one in ((pattern,) if isinstance(pattern, str) else pattern or ())]
    steps += [pre_tokenizers.Digits(individual_digits=True)] if digits == "after" else []
    steps += [pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=not pattern)]
    real.pre_tokenizer = pre_tokenizers.Sequence(steps)
    real.decoder = decoders.ByteLevel()
    real.train_from_iterator([CORPUS] * 8, trainers.BpeTrainer(
        vocab_size=900, special_tokens=["<|endoftext|>"], initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    return real, json.loads(real.to_str())


@pytest.mark.parametrize("name, pattern, digits", [
    ("gpt2", None, False), ("gpt2-digits", None, True), ("qwen", QWEN_PATTERN, False), ("qwen35", QWEN35_PATTERN, False),
    ("minicpm5", MINICPM5_PATTERNS, False), ("spark2_5", SPARK_PATTERNS, "after"),
    ("tekken", TEKKEN_PATTERN, False), ("gpt4o", GPT4O_PATTERN, False)])
@pytest.mark.parametrize("text", TEXTS + MARKED + NUMBERED + SPARKED + TEKKENED + GPT4OED)
def test_matches_the_real_tokenizer(name, pattern, digits, text):
    real, spec = trained(pattern, digits)
    options = tokenizer_json_options(spec)
    assert options["tokenizer_kind"] == "bytebpe" and options["pretokenizer"] == name
    vocab_size = real.get_vocab_size()
    mine = Tokenizer(tokenizer_bin(list(tokenizer_json_pieces(spec)), vocab_size), vocab_size,
                     kind="bytebpe", pretokenizer=options["pretokenizer"])
    assert mine.encode(text) == real.encode(text, add_special_tokens=False).ids


@pytest.mark.parametrize("name, pattern, digits", [
    ("gpt2", None, False), ("gpt2-digits", None, True), ("qwen", QWEN_PATTERN, False), ("qwen35", QWEN35_PATTERN, False),
    ("minicpm5", MINICPM5_PATTERNS, False), ("spark2_5", SPARK_PATTERNS, "after"), ("tekken", TEKKEN_PATTERN, False),
    ("gpt4o", GPT4O_PATTERN, False)])
def test_decodes_every_piece(name, pattern, digits):
    real, spec = trained(pattern, digits)
    vocab_size = real.get_vocab_size()
    mine = Tokenizer(tokenizer_bin(list(tokenizer_json_pieces(spec)), vocab_size), vocab_size,
                     kind="bytebpe", pretokenizer=name)
    for id in range(vocab_size):
        # skip_special_tokens=False: the engine hands the page every piece, and stop tokens end the run instead
        assert mine.decode(0, id).decode("utf-8", "replace") == real.decode([id], skip_special_tokens=False)


@pytest.mark.parametrize("text", TEXTS + MARKED + NUMBERED)
def test_pretokenizers_follow_the_patterns(text):
    """The engine runs the patterns on the characters' classes, because re has no \\p{L} (T200)."""
    regex = pytest.importorskip("regex", reason="pip install regex to check the patterns themselves")
    assert pretokenize(text, "gpt2") == regex.findall(GPT2_PATTERN, text)
    assert pretokenize(text, "qwen") == regex.findall(QWEN_PATTERN, text)
    assert pretokenize(text, "qwen35") == regex.findall(QWEN35_PATTERN, text)
    assert pretokenize(text, "gpt2-digits") == digits_then_gpt2(regex, text)
    assert pretokenize(text, "minicpm5") == threes_then_the_rest(regex, text)


@pytest.mark.parametrize("text", TEXTS + MARKED + NUMBERED + SPARKED)
def test_spark_follows_its_patterns(text):
    regex = pytest.importorskip("regex", reason="pip install regex to check the patterns themselves")
    assert pretokenize(text, "spark2_5") == sparked(regex, text)


@pytest.mark.parametrize("text", TEXTS + MARKED + NUMBERED + SPARKED + TEKKENED)
def test_tekken_follows_its_pattern(text):
    regex = pytest.importorskip("regex", reason="pip install regex to check the patterns themselves")
    assert pretokenize(text, "tekken") == regex.findall(TEKKEN_PATTERN, text)


@pytest.mark.parametrize("text", TEXTS + MARKED + NUMBERED + SPARKED + TEKKENED + GPT4OED)
def test_gpt4o_follows_its_pattern(text):
    regex = pytest.importorskip("regex", reason="pip install regex to check the patterns themselves")
    assert pretokenize(text, "gpt4o") == regex.findall(GPT4O_PATTERN, text)


def test_gpt4o_split_removed_and_inverted_is_the_isolated_one():
    """T256: Phi-4 mini's tokenizer.json has GPT-4o's Split as Removed with invert (keep the matches, remove what lies
    between), kanana-2's as Isolated. The pattern matches every character, so the real tokenizers cuts the same pieces
    either way, and the converter reads both as gpt4o (only that name: test_refuses_what_the_engine_cannot_split)."""
    from tokenizers import Regex, pre_tokenizers
    isolated = pre_tokenizers.Split(Regex(GPT4O_PATTERN), behavior="isolated")
    removed = pre_tokenizers.Split(Regex(GPT4O_PATTERN), behavior="removed", invert=True)
    for text in TEXTS + MARKED + NUMBERED + SPARKED + TEKKENED + GPT4OED + ["\x1c\x1d a\x1fb", "\x00\x7f"]:
        assert removed.pre_tokenize_str(text) == isolated.pre_tokenize_str(text), text
        assert [piece for piece, _ in removed.pre_tokenize_str(text)] == pretokenize(text, "gpt4o"), text


def test_a_pattern_of_whole_matches_every_character():
    """T256 review: what the converter's WHOLE says of a name (nothing lies between two matches of its pattern, so a
    Removed Split with invert cuts the pieces an Isolated one does) for every character of the Basic Multilingual Plane,
    alone, between two letters, before a number and before a mark, by the real tokenizers (the other test has hand-picked texts only)."""
    from convert.tokenizer import WHOLE
    from tokenizers import Regex, pre_tokenizers
    patterns = {"gpt4o": GPT4O_PATTERN}
    assert sorted(patterns) == sorted(WHOLE)
    for name in WHOLE:
        isolated = pre_tokenizers.Split(Regex(patterns[name]), behavior="isolated")
        removed = pre_tokenizers.Split(Regex(patterns[name]), behavior="removed", invert=True)
        for code in range(0x10000):
            if 0xD800 <= code < 0xE000:
                continue
            for text in (chr(code), f"a{chr(code)}b", f"a{chr(code)}1", f"{chr(code)}\u0301"):
                same = removed.pre_tokenize_str(text) == isolated.pre_tokenize_str(text)
                assert same and "".join(piece for piece, _ in removed.pre_tokenize_str(text)) == text, (name, text)


def sparked(regex, text):
    """Spark-X2.5's pre_tokenizer (T340) by the regex module's patterns themselves: each Split (Isolated) keeps every
    match and every stretch between two matches of each piece of the one before, and then Digits(individual_digits)
    cuts every number off a piece (\\p{N}, as Rust's char::is_numeric)."""
    def isolated(pattern, piece):
        pieces, at = [], 0
        for match in regex.finditer(pattern, piece):
            pieces += [piece[at:match.start()]] if match.start() > at else []
            pieces.append(match.group())
            at = match.end()
        return pieces + ([piece[at:]] if at < len(piece) else [])
    pieces = [text] if text else []
    for pattern in SPARK_PATTERNS:
        pieces = [part for piece in pieces for part in isolated(pattern, piece)]
    return [part for piece in pieces for part in regex.findall(r"\p{N}|\P{N}+", piece)]


def threes_then_the_rest(regex, text):
    """MiniCPM5's pre_tokenizer (T254): Split(\\p{N}{1,3}, Isolated) keeps every match and every stretch between
    two matches as a piece, and the second Split's pattern runs on each piece as if it were the whole text."""
    first, second = MINICPM5_PATTERNS
    return [part for chunk in regex.findall(rf"{first}|\P{{N}}+", text) for part in regex.findall(second, chunk)]


def digits_then_gpt2(regex, text):
    """SmolLM2's pre_tokenizer: Digits(individual_digits) splits off every character Rust's char::is_numeric calls a
    number (\\p{N}: ², Ⅱ and ① too, not only \\d), and GPT-2's pattern runs on each piece (T206)."""
    return [part for chunk in regex.findall(r"\p{N}|\P{N}+", text) for part in regex.findall(GPT2_PATTERN, chunk)]


# T200's review: a class of CharClasses or a translated pattern that is wrong shows only next to the characters it
# concerns, which TEXTS has few of. Characters of every class and every kind the patterns name, each next to each.
# (Not the letters new in the regex module's Unicode, where Python's unicodedata and the regex module disagree.)
# T206: \x1c to \x1f (spaces to str.isspace, not to \s) and ſ (which (?i:'s) folds to s) are in, as the real one has them.
PIECES = ["a", "b", "s", "t", "d", "m", "l", "r", "e", "v", "S", "T", "L", "D", "x", "'", "'s", "'LL", "'ve", "'T",
          " ", "  ", "\t", "\n", "\r", "\r\n", "\x0b", "\x0c", "\x85", "\xa0", " ", "　", "0", "7", "123",
          ".", ",", "!", "-", "_", "(", '"', "@", "é", "ß", "Ω", "я", "あ", "カ", "漢", "한", "ｱ", "Ａ", "１", "٣", "²", "Ⅻ",
          "①", "́", "‍", "、", "。", "\U0001f600", "\U00020bb7", "\U0001d7ce", "\U00010140", "’",
          "\x1c", "\x1f", "ſ", "'ſ", "'ſt",
          # T229: combining marks of the three kinds (Mn, Mc, Me), which Qwen3.5's pattern takes into a word
          "\u3099", "\u093e", "\u0e31", "\u20dd"]


def test_pretokenizers_follow_the_patterns_on_random_texts():
    regex = pytest.importorskip("regex", reason="pip install regex to check the patterns themselves")
    patterns = {"gpt2": GPT2_PATTERN, "qwen": QWEN_PATTERN, "qwen35": QWEN35_PATTERN,
                "llama3": QWEN_PATTERN.replace(r"|\p{N}|", r"|\p{N}{1,3}|")}
    rng = random.Random(200)
    for _ in range(3000):
        text = "".join(rng.choices(PIECES, k=rng.randrange(0, 16)))
        for name, pattern in patterns.items():
            assert pretokenize(text, name) == regex.findall(pattern, text), (name, text)
        assert pretokenize(text, "gpt2-digits") == digits_then_gpt2(regex, text), text
        assert pretokenize(text, "minicpm5") == threes_then_the_rest(regex, text), text


# T340: and the characters Spark-X2.5's pattern tells apart besides: punctuation and symbols of every kind, the edges of
# its block of ideographs and kana (and what of it is no letter), a format character
SPARK_PIECES = PIECES + ["゠", "・", "ー", "゛", "゙", "〇", "龥", "龦", "぀", "ヿ", "ゟ", "$", "+", "€", "→", "©",
                         "«", "¡", "​", "\x00", "\x7f", "", ".a", "-A", "\r\n "]


def test_spark_follows_its_patterns_on_random_texts():
    regex = pytest.importorskip("regex", reason="pip install regex to check the patterns themselves")
    rng = random.Random(340)
    for _ in range(3000):
        text = "".join(rng.choices(SPARK_PIECES, k=rng.randrange(0, 16)))
        assert pretokenize(text, "spark2_5") == sparked(regex, text), text


# T611: and the cases Tekken's pattern tells apart: title case, the letters of no case (Lm, Lo), the slash
TEKKEN_PIECES = SPARK_PIECES + ["ǅ", "ǈ", "ʰ", "ー", "ª", "/", "//", "A/", "Ab", "aB", "ÉÀ", "ßẞ", "Σσς", "ǅa", "aǅ"]


def test_tekken_follows_its_pattern_on_random_texts():
    regex = pytest.importorskip("regex", reason="pip install regex to check the patterns themselves")
    rng = random.Random(611)
    for _ in range(3000):
        text = "".join(rng.choices(TEKKEN_PIECES, k=rng.randrange(0, 16)))
        assert pretokenize(text, "tekken") == regex.findall(TEKKEN_PATTERN, text), text


# T256: and the contractions GPT-4o's pattern takes after a word: an apostrophe and the letters of each, of each case,
# after letters of each case and of none, after a mark
GPT4O_PIECES = TEKKEN_PIECES + ["'re", "'RE", "'Ve", "'m", "'M", "'d", "'D", "'ll", "'lL", "ǅ'", "ʰ'", "\u0301'", "''"]


def test_gpt4o_follows_its_pattern_on_random_texts():
    regex = pytest.importorskip("regex", reason="pip install regex to check the patterns themselves")
    rng = random.Random(256)
    for _ in range(3000):
        text = "".join(rng.choices(GPT4O_PIECES, k=rng.randrange(0, 16)))
        assert pretokenize(text, "gpt4o") == regex.findall(GPT4O_PATTERN, text), text


def test_minicpm5_is_not_llama3_before_a_number():
    """T254: what one pattern cannot say. Llama 3's \\s+(?!\\S) leaves the last space of a run before a number to
    stand alone; cut off from the number first, the run is one piece. Elsewhere the two are the same pieces."""
    assert pretokenize("a  1", "llama3") == ["a", " ", " ", "1"]
    assert pretokenize("a  1", "minicpm5") == ["a", "  ", "1"]
    assert pretokenize("12345  x", "minicpm5") == pretokenize("12345  x", "llama3") == ["123", "45", " ", " x"]
    rng = random.Random(254)
    differ = 0
    for _ in range(2000):
        text = "".join(rng.choices(PIECES, k=rng.randrange(0, 16)))
        ours, llama3 = pretokenize(text, "minicpm5"), pretokenize(text, "llama3")
        differ += ours != llama3
        # the only difference: runs of white space that Llama 3 cuts once more. Joined again they are the same text,
        # and without the pieces of white space the same pieces
        space = lambda piece: all(c.isspace() and not "\x1c" <= c <= "\x1f" for c in piece)
        assert "".join(ours) == "".join(llama3) == text
        assert [piece for piece in ours if not space(piece)] == [piece for piece in llama3 if not space(piece)], text
    assert differ > 20


# T206: the classes against the real pre_tokenizers themselves (Oniguruma's \s, \p{L}, \p{N} and (?i), and Rust's
# char::is_numeric for Digits), at every code point but the surrogates. Each code point c goes into a few places that
# tell its class apart: next to letters, to punctuation, to digits, after a space, and after an apostrophe (for (?i)'s
# folds, of s, t, m, d and of the r, e, l of 're, 've, 'll).
# T254: and twice and after a space before a digit, where MiniCPM5's two stages are not one pattern (a run of white
# space before a number)
def around(c):
    return f"a{c}a!{c}!1{c}1 {c}'{c}'{c}e'r{c}'{c}l\n{c}{c}1 {c}1{c}{c}\n"


# T340: and for Spark-X2.5's, next to its block of ideographs and kana, before an ASCII letter after ASCII punctuation
# and after other punctuation, a symbol, a mark, and a character of none of its classes
def sparked_around(c):
    return around(c) + f"漢{c}カ.{c}b{c}x€{c}é́{c}\x00{c}​{c}y"


# T611: and for Tekken's, next to letters of each case and of none, after punctuation, before a slash
def tekkened(c):
    return around(c) + f"A{c}B{c}b{c}Bあ{c}ʰ{c}.{c}/{c}é́{c}y"


# T256: and for GPT-4o's, as a contraction's letter after a word of each case and of none, and as the letter before one
def gpt4oed(c):
    return tekkened(c) + f"A'{c} b'{c}e ʰ'{c}l x{c}'s X{c}'S あ{c}'d '{c}'{c}{c}y"

def real_pretokenizer(name):
    from tokenizers import Regex, pre_tokenizers
    byte_level = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    if name == "gpt2":
        return byte_level
    if name == "gpt2-digits":
        return pre_tokenizers.Sequence([pre_tokenizers.Digits(individual_digits=True), byte_level])
    if name == "minicpm5":
        return pre_tokenizers.Sequence([pre_tokenizers.Split(Regex(pattern), behavior="isolated") for pattern in MINICPM5_PATTERNS])
    if name == "tekken":
        return pre_tokenizers.Split(Regex(TEKKEN_PATTERN), behavior="isolated")
    if name == "gpt4o":
        return pre_tokenizers.Split(Regex(GPT4O_PATTERN), behavior="isolated")
    if name == "spark2_5":
        return pre_tokenizers.Sequence([*(pre_tokenizers.Split(Regex(pattern), behavior="isolated") for pattern in SPARK_PATTERNS),
                                        pre_tokenizers.Digits(individual_digits=True)])
    pattern = {"qwen": QWEN_PATTERN, "qwen35": QWEN35_PATTERN}.get(name) or QWEN_PATTERN.replace(r"|\p{N}|", r"|\p{N}{1,3}|")
    return pre_tokenizers.Split(Regex(pattern), behavior="isolated")


# 17 to 29 s for each of the four on CI's runner, so only the full suite runs it (tests/suite.sh full, T193)
@pytest.mark.skipif(not os.environ.get("EVERY_CODE_POINT"), reason="EVERY_CODE_POINT=1: tests/suite.sh full runs it")
@pytest.mark.parametrize("name", ["gpt2", "gpt2-digits", "qwen", "llama3", "qwen35", "minicpm5", "spark2_5", "tekken",
                                  "gpt4o"])
def test_pretokenizers_split_every_character_as_the_real_ones_do(name):
    real, placed = real_pretokenizer(name), {"spark2_5": sparked_around, "tekken": tekkened, "gpt4o": gpt4oed}.get(name, around)

    def ends(text):
        """Where the real pieces end, and where the engine's do (the real offsets are the text's characters)."""
        theirs = [end for _, (_, end) in real.pre_tokenize_str(text)]
        mine, at = [], 0
        for piece in pretokenize(text, name):
            at += len(piece)
            mine.append(at)
        return theirs, mine

    def differs(code):
        theirs, mine = ends(placed(chr(code)))
        return theirs != mine

    codes = [code for code in range(0x110000) if not 0xD800 <= code < 0xE000]
    wrong, alone = [], []
    for start in range(0, len(codes), 4096):
        chunk = codes[start:start + 4096]
        theirs, mine = ends("".join(placed(chr(code)) for code in chunk))
        if theirs != mine:  # which of them
            culprits = [code for code in chunk if differs(code)]
            wrong += culprits
            # T206's review: a chunk that splits otherwise where no one of its code points does (the places of two
            # next to each other) fails too, not pass for want of a code point to name
            alone += [] if culprits else [f"U+{chunk[0]:04X} to U+{chunk[-1]:04X}"]
    assert not alone, f"{name}: these chunks split otherwise than the real one, no code point of them alone: {alone}"
    # Not the characters Python's Unicode has not assigned yet (Cn): the real tokenizers' Rust can know them (CI's
    # Python 3.14 and Rust's char::is_numeric of Unicode 17: Tolong Siki's digits U+11DE0 to U+11DE9, U+16FF4 to U+16FF6)
    unassigned = [code for code in wrong if unicodedata.category(chr(code)) == "Cn"]
    if unassigned:
        print(f"{name}: {len(unassigned)} code points unassigned in Python's Unicode "
              f"{unicodedata.unidata_version} split otherwise: " + ", ".join(f"U+{code:04X}" for code in unassigned[:20]))
    wrong = [code for code in wrong if code not in unassigned]
    shown = ", ".join(f"U+{code:04X} ({unicodedata.category(chr(code))})" for code in wrong[:40])
    # (T630's review: the other way about, a Python whose Unicode is newer than the real one's, is said by its cause:
    # nothing tells which Unicode the real tokenizers splits by, so its code points cannot be left out one by one)
    newer = tuple(map(int, unicodedata.unidata_version.split("."))) > (16, 0, 0)
    assert not wrong, (f"{name}: {len(wrong)} code points split otherwise than the real one: {shown}" +
                       (f". Python's Unicode is {unicodedata.unidata_version}, newer than the 16.0.0 the real tokenizers was "
                        "seen to split by (T630): run these on a Python of Unicode 16 (CI's tests.yml keeps 3.14), or, where "
                        "this tokenizers knows the new Unicode, they are wrong" if newer else ""))


# T215: SmolLM2's vocabulary has no piece for 21 bytes (0x04, 0x06, 0x13, 0x14, 0x16, 0x1D, 0xC0, 0xC1, 0xF1, 0xF2,
# 0xF5 to 0xFF). Hugging Face's BPE, without byte_fallback or an unk_token, leaves such a byte out and merges its
# neighbours as if it were not there; the engine stopped on a KeyError. These are some of SmolLM2's, and 'z', which the
# corpus has: every piece and merge with one of them goes.
LACKING = "\x04\x1d\xc0\xf1z"


def lacking(pattern, digits, ignore_merges=False):
    """The trained vocabulary without the pieces of LACKING's bytes, as a real tokenizer and a tokenizer.json."""
    from llm import BYTE_CHARS
    gone = set(LACKING.encode("utf-8").decode("latin-1").translate(BYTE_CHARS))
    _, spec = trained(pattern, digits)
    model = spec["model"]
    kept = [text for text, _ in sorted(model["vocab"].items(), key=lambda item: item[1]) if not gone & set(text)]
    specials = len(spec["added_tokens"])  # the trainer puts the special tokens first
    assert [token["id"] for token in spec["added_tokens"]] == list(range(specials))
    model["vocab"] = {text: id for id, text in enumerate(kept)}
    merges = [merge if isinstance(merge, list) else merge.split(" ") for merge in model["merges"]]
    model["merges"] = [merge for merge in merges if not gone & set("".join(merge))]
    model["ignore_merges"] = ignore_merges
    assert not model.get("byte_fallback") and model.get("unk_token") is None
    return tokenizers.Tokenizer.from_str(json.dumps(spec)), spec


@pytest.mark.parametrize("name, pattern, digits, ignore_merges", [
    ("gpt2", None, False, False), ("gpt2", None, False, True), ("gpt2-digits", None, True, False),
    ("qwen", QWEN_PATTERN, False, False)])
def test_leaves_out_the_bytes_the_vocabulary_lacks(name, pattern, digits, ignore_merges):
    real, spec = lacking(pattern, digits, ignore_merges)
    options = tokenizer_json_options(spec)
    vocab_size = real.get_vocab_size()
    mine = Tokenizer(tokenizer_bin(list(tokenizer_json_pieces(spec)), vocab_size), vocab_size,
                     kind="bytebpe", pretokenizer=options["pretokenizer"], ignore_merges=options["ignore_merges"])
    # each lacking character alone, between the letters of a word (whose neighbours then merge), at the ends of words
    # and runs of them; U+40000 is 0xF1 0x80 0x80 0x80 (the vocabulary has 0x80), U+0400 is 0xD0 0x80 (it has both)
    texts = [char for char in LACKING] + ["\U00040000", "\u0400"]
    texts += [f"{a}{char}{b}" for char in LACKING + "\U00040000" for a, b in
              (("Th", "e quick"), ("the", " end"), (" ", "dog"), ("1", "23"), ("it", "'s"), ("\n", "\n"), ("", ""))]
    texts += [LACKING * 3, "lazy dog, lazzy, zz z", "The" + LACKING + "quick", "a\x04\x04b\x1d\x1dc"]
    texts += [text[:k] + LACKING[k % len(LACKING)] + text[k:] for text in TEXTS for k in range(0, len(text) + 1, 3)]
    wrong = [text for text in texts if mine.encode(text) != real.encode(text, add_special_tokens=False).ids]
    assert not wrong, f"{len(wrong)} of {len(texts)} texts differ, as {wrong[0]!r}"


def test_refuses_what_the_engine_cannot_split():
    with pytest.raises(ValueError, match="does not know"):
        tokenizer_json_options({"model": {"type": "BPE"}, "pre_tokenizer": {"type": "Whitespace"}})
    # T254: MiniCPM5's two Splits as its tokenizer.json has them, and nothing that is those two patterns otherwise
    split = lambda pattern, **more: {"type": "Split", "pattern": {"Regex": pattern}, "behavior": "Isolated", "invert": False, **more}
    byte_level = {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False}
    first, second = MINICPM5_PATTERNS
    named = lambda *steps: tokenizer_json_options({"model": {"type": "BPE"}, "pre_tokenizer": {"type": "Sequence", "pretokenizers": list(steps)}})
    assert named(split(first), split(second), byte_level)["pretokenizer"] == "minicpm5"
    for steps in ([split(second), split(first), byte_level], [split(first), split(second)],
                  [split(first, behavior="Removed"), split(second), byte_level],
                  [split(first), split(second, invert=True), byte_level],
                  [split(first), split(second), {**byte_level, "use_regex": True}],
                  # (the review of T254: use_regex left out is the tokenizers' default, True, and the ByteLevel would split once
                  # more: the line `is False` says so, and no test did until a mutant that read it as `not` went through)
                  [split(first), split(second), {key: value for key, value in byte_level.items() if key != "use_regex"}],
                  [split(first), split(second), {**byte_level, "add_prefix_space": True}],
                  [split(first), byte_level, split(second)],
                  [split(first), split(second), byte_level, {"type": "Digits", "individual_digits": True}],
                  [split(first), split(first), split(second), byte_level],
                  [split(first), {"type": "Split", "pattern": {"String": " "}, "behavior": "Isolated", "invert": False}, byte_level],
                  [split(first), split(QWEN_PATTERN), byte_level]):
        with pytest.raises(ValueError, match="does not know"):
            named(*steps)
    # T340: Spark-X2.5's three Splits with the Digits behind them, and nothing that is those otherwise
    digits = {"type": "Digits", "individual_digits": True}
    one, two, three = (split(pattern) for pattern in SPARK_PATTERNS)
    assert named(one, two, three, digits, byte_level)["pretokenizer"] == "spark2_5"
    for steps in ([one, two, three, byte_level], [digits, one, two, three, byte_level], [one, two, three, byte_level, digits],
                  [one, two, three, {**digits, "individual_digits": False}, byte_level],
                  [one, two, three, digits, digits, byte_level], [one, two, three, digits, {**byte_level, "use_regex": True}],
                  [one, two, three, digits, {**byte_level, "add_prefix_space": True}], [one, two, three, digits],
                  [one, three, two, digits, byte_level], [one, two, split(SPARK_PATTERNS[2], behavior="Removed"), digits, byte_level],
                  [split(first), split(second), digits, byte_level]):
        with pytest.raises(ValueError, match="does not know"):
            named(*steps)
    # T611: Tekken's one Split with the ByteLevel behind it, and nothing that is that otherwise
    tekken = split(TEKKEN_PATTERN)
    assert named(tekken, byte_level)["pretokenizer"] == "tekken"
    for steps in ([tekken], [tekken, {**byte_level, "use_regex": True}], [tekken, {**byte_level, "add_prefix_space": True}],
                  [split(TEKKEN_PATTERN, behavior="Removed"), byte_level], [tekken, digits, byte_level],
                  [byte_level, tekken], [tekken, tekken, byte_level],
                  # T256: Removed with invert is Isolated only for a pattern that matches every character (WHOLE)
                  [split(TEKKEN_PATTERN, behavior="Removed", invert=True), byte_level]):
        with pytest.raises(ValueError, match="does not know"):
            named(*steps)
    # T256: GPT-4o's one Split, Isolated or Removed with invert (Phi-4 mini's), with the ByteLevel behind it, and
    # nothing that is that otherwise
    gpt4o = split(GPT4O_PATTERN)
    for steps in ([gpt4o, byte_level], [split(GPT4O_PATTERN, behavior="Removed", invert=True), byte_level]):
        assert named(*steps)["pretokenizer"] == "gpt4o"
    for steps in ([gpt4o], [gpt4o, {**byte_level, "use_regex": True}], [gpt4o, {**byte_level, "add_prefix_space": True}],
                  [split(GPT4O_PATTERN, behavior="Removed"), byte_level], [split(GPT4O_PATTERN, invert=True), byte_level],
                  [split(GPT4O_PATTERN, behavior="MergedWithPrevious", invert=True), byte_level], [gpt4o, digits, byte_level],
                  [byte_level, gpt4o], [gpt4o, gpt4o, byte_level], [split(GPT4O_PATTERN.replace("{1,3}", "")), byte_level]):
        with pytest.raises(ValueError, match="does not know"):
            named(*steps)
    with pytest.raises(ValueError, match="adds a space"):
        tokenizer_json_options({"model": {"type": "BPE"},
                                "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": True}})


def test_added_tokens_that_are_not_special_are_one_token_wherever_they_are():
    """T143: the real tokenizers read an added token that is not special as one token wherever it is written, before
    it splits the text: Pythia's runs of 2 to 24 spaces (T215's finding: "    x " is [50274, 89, 209] there) and
    Qwen3's <think>. The converter names them all as specials; a special token only where the template writes it."""
    from conftest import vocabulary_conversion
    from tokenizers import AddedToken
    real, _ = trained(None, False)
    real.add_tokens([AddedToken(" " * count, normalized=True) for count in range(24, 1, -1)]
                    + [AddedToken("<think>", normalized=False), AddedToken("</think>", normalized=False),
                       # DeepSeek's are written with U+2581, which a byte-level tokenizer.bin keeps as it is
                       AddedToken("<｜tool▁sep｜>", normalized=False)])
    real.add_special_tokens(["<|im_end|>"])
    vocab_size = real.get_vocab_size()
    options = vocabulary_conversion(real.to_str().encode(), "tokenizer.json", vocab_size).options
    specials = tuple(options["specials"])
    assert "<think>" in specials and " " * 24 in specials and "  " in specials and "<|im_end|>" not in specials
    assert list(specials) == sorted(specials, key=lambda token: (-len(token), token)), "the longest first"
    mine = Tokenizer(vocabulary_conversion(real.to_str().encode(), "tokenizer.json", vocab_size).tokenizer, vocab_size,
                     kind="bytebpe", pretokenizer=options["pretokenizer"])
    texts = ["    x ", "def f():\n    return 1\n", " " * 30 + "a", "a  b   c    d", "<think> hi </think>", "x<think>y",
             "\t    \n  ", "<thin k>", "a<｜tool▁sep｜>b", *TEXTS]
    wrong = [text for text in texts if mine.encode(text, specials) != real.encode(text, add_special_tokens=False).ids]
    assert not wrong, f"{len(wrong)} of {len(texts)} texts differ, as {wrong[0]!r}"
    assert mine.encode("    x ", specials)[0] == real.token_to_id("    ")
