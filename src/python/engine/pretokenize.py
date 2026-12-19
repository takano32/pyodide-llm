# The tokenizers: llama2.c's BPE, Unigram (Viterbi) and byte-level BPE with its pre-tokenizers, the normalization of
# a sentencepiece model's own charsmap, and the bytes and characters of GPT-2's vocabulary.
#
# This file is under the Mozilla Public License 2.0 (the LICENSE file at the top of the repository), and it is
# derived from two works under the MIT License, whose notice follows: tairov/llama2.py
# (https://github.com/tairov/llama2.py; its LICENSE names no copyright holder) and karpathy/llama2.c
# (https://github.com/karpathy/llama2.c), Copyright (c) 2023 Andrej.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
from __future__ import annotations

import re
import struct
import unicodedata
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from typing import Any, Literal, cast

from engine.proxy import plain

BOS = 1  # beginning-of-sequence token, also what the model emits when a story is over

# T663: the characters a tokenizer.json's NFC and NFKC (the tokenizers library's, of Unicode 9.0's tables) leave as
# they are where Python's (Unicode 16.0's) changes them or what is around them: marks given a combining class after 9.0
# (U+089B, U+1AC3: Python puts them in their canonical order, the library keeps them where they are written), their
# compatibility decompositions (U+32FF ㋿: Python's NFKC makes it 令和) and the first halves of their canonical
# compositions (U+11935 U+11930: Python's NFC makes U+11938). To the library each is a starter with no decomposition,
# which nothing composes with, so a text is normalized in the stretches between them and they are kept. Found by
# holding every code point against the real normalizers (tests/unit/test_tokenizer.py's T663 test, EVERY_CODE_POINT=1): a
# Python of a newer Unicode than 16.0 has more, which that test names.
# T678: the Unicode of the Python the table was made against. Pyodide follows the latest Python (the second rule of
# AGENTS.md), so a Pyodide on a newer Unicode reads the characters it adds otherwise than the library, and CI's full test
# above runs on a Python 3.14 that does not name them (T630): the full suite says it (tests/runtime/pyodide-unicode.ts).
UNNORMALIZED_UNICODE = "16.0.0"
UNNORMALIZED = re.compile("([" + "".join(
    re.escape(chr(first)) + ("-" + re.escape(chr(last)) if last != first else "") for first, last in (
        (0x7FD, 0x7FD), (0x897, 0x89F), (0x8CA, 0x8D3), (0x9FE, 0x9FE), (0xC3C, 0xC3C), (0xD3B, 0xD3C), (0xEBA, 0xEBA),
        (0x1715, 0x1715), (0x1ABF, 0x1ACE), (0x1DF6, 0x1DFA), (0x32FF, 0x32FF), (0xA7F2, 0xA7F4), (0xA82C, 0xA82C),
        (0xAB69, 0xAB69), (0x105C9, 0x105C9), (0x105D2, 0x105D2), (0x105DA, 0x105DA), (0x105E4, 0x105E4),
        (0x10781, 0x10785), (0x10787, 0x107B0), (0x107B2, 0x107BA), (0x10D24, 0x10D27), (0x10D69, 0x10D6D),
        (0x10EAB, 0x10EAC), (0x10EFD, 0x10EFF), (0x10F46, 0x10F50), (0x10F82, 0x10F85), (0x11070, 0x11070),
        (0x1133B, 0x1133B), (0x11382, 0x11385), (0x1138B, 0x1138B), (0x1138E, 0x1138E), (0x11390, 0x11391),
        (0x113C2, 0x113C2), (0x113C5, 0x113C5), (0x113C7, 0x113C8), (0x113CE, 0x113D0), (0x1145E, 0x1145E),
        (0x11839, 0x1183A), (0x11935, 0x11935), (0x11938, 0x11938), (0x1193D, 0x1193E), (0x11943, 0x11943),
        (0x119E0, 0x119E0), (0x11A34, 0x11A34), (0x11A47, 0x11A47), (0x11A99, 0x11A99), (0x11D42, 0x11D42),
        (0x11D44, 0x11D45), (0x11D97, 0x11D97), (0x11F41, 0x11F42), (0x1611E, 0x1611E), (0x16121, 0x16129),
        (0x1612F, 0x1612F), (0x16D63, 0x16D63), (0x16D67, 0x16D6A), (0x16FF0, 0x16FF1), (0x1CCD6, 0x1CCF9),
        (0x1E030, 0x1E06D), (0x1E08F, 0x1E08F), (0x1E130, 0x1E136), (0x1E2AE, 0x1E2AE), (0x1E2EC, 0x1E2EF),
        (0x1E4EC, 0x1E4EF), (0x1E5EE, 0x1E5EF), (0x1F16C, 0x1F16C), (0x1FBF0, 0x1FBF9))) + "])")


def normalized_as_read(text: str, form: Literal["NFC", "NFD", "NFKC", "NFKD"]) -> str:
    """The text in the normalization form ("NFC", "NFKC") as the tokenizers library makes it (T663: UNNORMALIZED)."""
    if unicodedata.is_normalized(form, text):  # (so is each stretch between the characters: nearly every text, quickly)
        return text
    parts = UNNORMALIZED.split(text)
    return "".join(part if i % 2 else unicodedata.normalize(form, part) for i, part in enumerate(parts))


def longest_written(words: Iterable[str]) -> str:
    """A regular expression that matches the longest of the words written at a place: the words as a trie, each
    character one branch, a word that ends where longer ones go on an optional rest (greedy, so the longer is tried
    first). T509: as one alternation of the words, the longest first, re tried every word at each place a word could
    begin: a Gemma 3's 6,242 <unusedN> at each "<", 88 µs, and 32 ms for an HTML text of 4,000 characters."""
    trie: dict[str, Any] = {}
    for word in words:
        node: dict[str, Any] = trie
        for char in word:
            node = node.setdefault(char, {})
        node[""] = {}

    def written(node: dict[str, Any]) -> str:
        branches = [re.escape(char) + written(rest) for char, rest in sorted(node.items()) if char]
        if not branches:
            return ""
        body = branches[0] if len(branches) == 1 else "(?:" + "|".join(branches) + ")"
        return f"(?:{body})?" if "" in node else body

    return written(trie)


def byte_chars() -> dict[int, str]:
    """GPT-2's byte <-> character table: every byte becomes one printable character, so that a byte-level BPE
    vocabulary is plain text. 0x20 is "\u0120", 0x0A is "\u010a"."""
    printable = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    chars, extra = list(printable), 0
    for byte in range(256):
        if byte not in printable:
            printable.append(byte)
            chars.append(256 + extra)
            extra += 1
    return {byte: chr(char) for byte, char in zip(printable, chars, strict=False)}


BYTE_CHARS: dict[int, str] = byte_chars()
CHAR_BYTES: dict[str, int] = {char: byte for byte, char in BYTE_CHARS.items()}


def letter(char: str) -> bool:
    return unicodedata.category(char)[0] == "L"


def number(char: str) -> bool:
    return unicodedata.category(char)[0] == "N"


def mark(char: str) -> bool:
    return unicodedata.category(char)[0] == "M"


class CharClasses(dict[int, str]):
    r"""What the pre-tokenizer's patterns tell apart, one character for each character (T200): the ASCII letters,
    the apostrophe, the space, \r and \n as they are (the contractions and the line breaks name them) and ſ (U+017F,
    which (?i:'s) takes for s), any other whitespace "\t", any other letter (\p{L}) "a", a number (\p{N}) "0", a
    combining mark (\p{M}) "~" (T229: Qwen3.5's pattern takes one into a word, the others take it for anything else),
    anything else "!". A text goes through str.translate() with it, and the standard re module runs the patterns on
    what comes out: \p{L}, \p{N} and \p{M}, which re has not, become [A-Za-zſ], 0 and ~. A character is classed the
    first time it is seen.

    Whitespace is what the real tokenizers' regex (Oniguruma) calls \s (T206): str.isspace less \x1c to \x1f, which
    Oniguruma takes for neither whitespace nor a letter nor a number."""

    def __missing__(self, code: int) -> str:
        char = chr(code)
        if char.isascii() and char.isalpha() or char in "' \r\nſ":
            kind = char
        elif char.isspace() and not "\x1c" <= char <= "\x1f":
            kind = "\t"
        elif letter(char):
            kind = "a"
        elif number(char):
            kind = "0"
        elif mark(char):
            kind = "~"
        else:
            kind = "!"
        self[code] = kind
        return kind


CHAR_CLASSES: CharClasses = CharClasses()
# pretokenize()'s patterns on the classes: \p{L} is [A-Za-zſ], \p{N} is 0, \s is [ \t\r\n], \p{M} is ~, anything
# else ['!] (['!~] where the pattern does not name the marks).
# Under (?i) re takes ſ for s, as Oniguruma does; GPT-2's case-sensitive 's does not.
CONTRACTED = "'s|'t|'re|'ve|'m|'ll|'d"
SPACES = r"[ \t\r\n]+(?![^ \t\r\n])|[ \t\r\n]+"
PATTERNS: dict[str, re.Pattern[str]] = {
    "gpt2": re.compile(CONTRACTED + r"| ?[A-Za-zſ]+| ?0+| ?['!~]+|" + SPACES),
    "qwen": re.compile(f"(?i:{CONTRACTED})" + r"|[^\r\nA-Za-zſ0]?[A-Za-zſ]+|0| ?['!~]+[\r\n]*|[ \t\r\n]*[\r\n]+|" + SPACES),
    "llama3": re.compile(f"(?i:{CONTRACTED})" + r"|[^\r\nA-Za-zſ0]?[A-Za-zſ]+|0{1,3}| ?['!~]+[\r\n]*|[ \t\r\n]*[\r\n]+|" + SPACES),
    "qwen35": re.compile(f"(?i:{CONTRACTED})" + r"|[^\r\nA-Za-zſ0]?[A-Za-zſ~]+|0| ?['!]+[\r\n]*|[ \t\r\n]*[\r\n]+|" + SPACES),
    # T3077: bailingmoe (single [\r\n] tail) and seed-coder (punctuation does not swallow [\r\n])
    "bailingmoe": re.compile(f"(?i:{CONTRACTED})" + r"|[^\r\nA-Za-zſ0]?[A-Za-zſ]+|0| ?['!~]+[\r\n]*|[ \t\r\n]*[\r\n]|" + SPACES),
    "seed-coder": re.compile(f"(?i:{CONTRACTED})" + r"|[^\r\nA-Za-zſ0]?[A-Za-zſ]+|0| ?['!~]+|[ \t\r\n]*[\r\n]+|" + SPACES),
    # LFM2.5-VL-3B: llama3 with single [\r\n] and single trailing \s
    "lfm25": re.compile(f"(?i:{CONTRACTED})" + r"|[^\r\nA-Za-zſ0]?[A-Za-zſ]+|0{1,3}| ?['!~]+[\r\n]*|[ \t\r\n]*[\r\n]|[ \t\r\n]+(?![^ \t\r\n])|[ \t\r\n]"),
}
DIGITS = re.compile("0|[^0]+")  # Digits(individual_digits) on the classes: every number a piece of its own
THREES = re.compile("0{1,3}|[^0]+")  # Split(\p{N}{1,3}) on the classes: numbers cut off, three at a time (T254)
# the pre-tokenizers of two stages: what cuts the text first, and the pattern that then runs on each piece alone
STAGED: dict[str, tuple[re.Pattern[str], re.Pattern[str]]] = {
    "gpt2-digits": (DIGITS, PATTERNS["gpt2"]),
    "minicpm5": (THREES, PATTERNS["llama3"]),
}


class SparkClasses(dict[int, str]):
    r"""T340: the classes Spark-X2.5's pre-tokenizer tells apart, which are others than CharClasses' (its patterns name
    punctuation and symbols, \p{P} and \p{S}, apart from what is neither; the ASCII letters apart from the others; and a
    block of the CJK ideographs and the kana, whatever their categories): the ASCII letters "A", any other letter "a",
    the ASCII punctuation and symbols "!" (all 32 of them, which its first pattern names one by one), any other
    punctuation or symbol "p", a combining mark "~", a number "0", the space, \r and \n as they are, any other
    whitespace "\t" (Oniguruma's \s, as CharClasses has it), anything else "x". A character of KANJI_KANA is "k" (a
    letter), "q" (punctuation or a symbol), "m" (a mark) or "z" (unassigned) instead: it is what it was and of that
    block too. (None of the block is a number or whitespace.)"""

    def __missing__(self, code: int) -> str:
        char = chr(code)
        kind = unicodedata.category(char)[0]
        if char in " \r\n":
            found = char
        elif char.isspace() and not "\x1c" <= char <= "\x1f":
            found = "\t"
        elif kind == "N":
            found = "0"
        elif any(low <= code <= high for low, high in KANJI_KANA):
            found = {"L": "k", "P": "q", "S": "q", "M": "m"}.get(kind, "z")
        elif kind == "L":
            found = "A" if char.isascii() else "a"
        elif kind in "PS":
            found = "!" if char.isascii() else "p"
        else:
            found = "~" if kind == "M" else "x"
        self[code] = found
        return found


# T340: the block Spark-X2.5's second Split takes whole ([一-龥぀-ゟ゠-ヿ]+: the ideographs to U+9FA5, the hiragana
# and the katakana blocks)
KANJI_KANA = ((0x4E00, 0x9FA5), (0x3040, 0x309F), (0x30A0, 0x30FF))
SPARK_CLASSES: SparkClasses = SparkClasses()


class TekkenClasses(dict[int, str]):
    r"""T611: the classes Mistral's Tekken pre-tokenizer tells apart (its pattern names the letters by their cases): an
    upper or title case letter (Lu, Lt) "U", a lower case letter (Ll) "l", a letter of neither case (Lm, Lo, which its
    pattern takes on both sides) "o", a combining mark "~", a number "0", the space, \r, \n and "/" as they are (its
    punctuation takes "/" after it as it takes a line break), any other whitespace "\t" (Oniguruma's \s, as CharClasses
    has it), anything else "!"."""

    def __missing__(self, code: int) -> str:
        char = chr(code)
        kind = unicodedata.category(char)
        if char in " \r\n/":
            found = char
        elif char.isspace() and not "\x1c" <= char <= "\x1f":
            found = "\t"
        elif kind in ("Lu", "Lt"):
            found = "U"
        elif kind == "Ll":
            found = "l"
        elif kind in ("Lm", "Lo"):
            found = "o"
        else:
            found = {"M": "~", "N": "0"}.get(kind[0], "!")
        self[code] = found
        return found


TEKKEN_CLASSES: TekkenClasses = TekkenClasses()
# T256: the letters of the contractions, which GPT-4o's pattern takes after a word whatever their case (ſ: (?i) takes
# it for s, as Oniguruma does)
CONTRACTION_UPPER, CONTRACTION_LOWER = "STREVMLD", "strevmldſ"


class GptFourClasses(TekkenClasses):
    r"""T256: the classes GPT-4o's pattern (o200k's: Phi-4 mini's and kanana-2's) tells apart: TekkenClasses', with the
    apostrophe and the letters of the contractions as they are, and any other lower case letter "w" (not Tekken's "l",
    which (?i:'ll) would take for the letter). An upper case letter of a contraction is still one of the "U" letters, a
    lower case one or ſ one of the "w" ones: the patterns name them with their classes."""

    def __missing__(self, code: int) -> str:
        char = chr(code)
        found = char if char in "'" + CONTRACTION_UPPER + CONTRACTION_LOWER else TEKKEN_CLASSES[code].replace("l", "w")
        self[code] = found
        return found


GPT4O_CLASSES: GptFourClasses = GptFourClasses()
GPT4O_UPPER, GPT4O_LOWER = "Uo~" + CONTRACTION_UPPER, "wo~" + CONTRACTION_LOWER
GPT4O_LETTERS = "Uwo" + CONTRACTION_UPPER + CONTRACTION_LOWER
# The pre-tokenizers of their own classes: the classes, and a pattern for each of their stages, each of which cuts
# every piece of the one before (Split, Isolated: what a pattern matches is a piece, and so is what lies between two
# matches). Spark-X2.5's (T340) on SparkClasses; Tekken's (T611), one Split, on TekkenClasses; GPT-4o's (T256), one
# Split, on GptFourClasses
# T3077: Additional llama.cpp pre-tokenizer character classes and multi-stage rules
HAN_RANGES = (
    (0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xF900, 0xFAFF),
    (0x20000, 0x2A6DF), (0x2A700, 0x2B73F), (0x2B740, 0x2B81F),
    (0x2B820, 0x2CEAF), (0x2CEB0, 0x2EBEF), (0x2F800, 0x2FA1F),
)
CJK_HANGUL_RANGES = ((0x0800, 0x9FA5), (0xAC00, 0xD7FF))
DEEPSEEK_LLM_LETTERS = (
    "A-Za-zµÀ-ÖØ-öø-ƺƼ-ƿǄ-ʓʕ-ʯͰ-ͳͶͷͻ-ͽͿΆΈ-ΊΌΎ-ΡΣ-ϵϷ-ҁҊ-ԯԱ-ՖႠ-ჅᎠ-Ᏽᏸ-ᏽᲐ-ᲺᲽ-Ჿᴀ-ᴫᵫ-ᵷᵹ-ᶚ"
    "Ḁ-ἕἘ-Ἕἠ-ὅὈ-Ὅὐ-ὗὙὛὝὟ-ώᾀ-ᾴᾶ-ᾼιῂ-ῄῆ-ῌῐ-ΐῖ-Ίῠ-Ῥῲ-ῴῶ-ῼℂℇℊ-ℓℕℙ-ℝℤΩℨK-ℭℯ-ℴℹℼ-ℿⅅ-ⅉⅎↃↄ"
    "Ⰰ-ⱻⱾ-ⳤⳫ-ⳮⳲⳳꙀ-ꙭꚀ-ꚛꜢ-ꝯꝱ-ꞇꞋ-ꞎꭰ-ꮿﬀ-ﬆﬓ-ﬗＡ-Ｚａ-ｚ𐐀-𐑏𐒰-𐓓𐓘-𐓻𐲀-𐲲𐳀-𐳲𑢠-𑣟𞤀-𞥃"
)
_ONIG_WS = "\x09\x0a\x0b\x0c\x0d \x85\xa0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a\u2028\u2029\u202f\u205f\u3000"


class KimiK2Classes(GptFourClasses):
    """T3077: Kimi-K2 pre-tokenizer classes: GPT-4o classes with Han characters isolated as 'h'."""

    def __missing__(self, code: int) -> str:
        if any(low <= code <= high for low, high in HAN_RANGES):
            self[code] = "h"
            return "h"
        return super().__missing__(code)


class DeepseekCoderClasses(dict[int, str]):
    """T3077: DeepSeek-Coder pre-tokenizer classes distinguishing letters, punctuation, digits, and CJK/Hangul."""

    def __missing__(self, code: int) -> str:
        char = chr(code)
        if char in "\r\n":
            found = char
        elif char.isspace() and not "\x1c" <= char <= "\x1f":
            found = "\t"
        else:
            cat = unicodedata.category(char)[0]
            if any(low <= code <= high for low, high in CJK_HANGUL_RANGES):
                found = {"L": "c", "P": "k", "N": "m"}.get(cat, "z")
            else:
                found = {"L": "a", "P": "p", "N": "0"}.get(cat, "!")
        self[code] = found
        return found


class FalconClasses(dict[int, str]):
    """T3077: Falcon pre-tokenizer classes distinguishing ASCII digits ('9'), punctuation/symbols (';'), and GPT-2 classes."""

    def __missing__(self, code: int) -> str:
        char = chr(code)
        if char.isascii() and char.isalpha() or char in "' \r\nſ":
            found = char
        elif char.isspace() and not "\x1c" <= char <= "\x1f":
            found = "\t"
        elif "0" <= char <= "9":
            found = "9"
        elif number(char):
            found = "0"
        elif letter(char):
            found = "a"
        elif unicodedata.category(char)[0] == "P" or char in "$+<=>^~|`":
            found = ";"
        else:
            found = "!"
        self[code] = found
        return found


class BloomClasses(dict[int, str]):
    """T3077: BLOOM / Poro / Viking pre-tokenizer classes."""

    def __missing__(self, code: int) -> str:
        char = chr(code)
        if char == " ":
            found = " "
        elif char.isspace() and not "\x1c" <= char <= "\x1f":
            found = "\t"
        elif char in "(|.,!?…。，、।۔،)":
            found = "p"
        elif number(char):
            found = "0"
        else:
            found = "a"
        self[code] = found
        return found


class SuperBpeClasses(dict[int, str]):
    """T3077: SuperBPE pre-tokenizer classes separating ASCII digits ('9') and other Unicode numbers ('0')."""

    def __missing__(self, code: int) -> str:
        char = chr(code)
        if "0" <= char <= "9":
            found = "9"
        elif number(char):
            found = "0"
        else:
            found = "a"
        self[code] = found
        return found


class ChameleonPunctClasses(dict[int, str]):
    r"""T3077: Chameleon punctuation stage classes matching [\p{P}!-/:-@\[-`{-~]."""

    def __missing__(self, code: int) -> str:
        char = chr(code)
        if unicodedata.category(char)[0] == "P" or (
            0x21 <= code <= 0x2F or 0x3A <= code <= 0x40 or 0x5B <= code <= 0x60 or 0x7B <= code <= 0x7E
        ):
            found = "p"
        else:
            found = "a"
        self[code] = found
        return found


KIMI_K2_CLASSES: KimiK2Classes = KimiK2Classes()
DEEPSEEK_CODER_CLASSES: DeepseekCoderClasses = DeepseekCoderClasses()
FALCON_CLASSES: FalconClasses = FalconClasses()
BLOOM_CLASSES: BloomClasses = BloomClasses()
SUPERBPE_CLASSES: SuperBpeClasses = SuperBpeClasses()
CHAMELEON_PUNCT_CLASSES: ChameleonPunctClasses = ChameleonPunctClasses()

STAGES: dict[str, tuple[dict[int, str], tuple[re.Pattern[str], ...]]] = {
    "spark2_5": (SPARK_CLASSES, (
        re.compile("0|[^0]+"),
        re.compile("[kqmz]+|[^kqmz]+"),
        re.compile("!A+|[^\r\nAak!pq]?[Aak~m]+| ?[!pq]+|[\r\n]|[ \t\r\n]+(?![^ \t\r\n])|[ \t\r\n]+"),
    )),
    "deepseek-v3": (SPARK_CLASSES, (
        re.compile("0{1,3}|[^0]+"),
        re.compile("[kqmz]+|[^kqmz]+"),
        re.compile("!A+|[^\r\nAak!pq]?[Aak~m]+| ?[!pq]+[\r\n]*|[ \t\r\n]*[\r\n]+|" + SPACES),
    )),
    "tekken": (TEKKEN_CLASSES, (re.compile(
        "[^\r\nUlo0]?[Uo~]*[lo~]+|[^\r\nUlo0]?[Uo~]+[lo~]*|0"
        "| ?[^ \t\r\nUlo0]+[\r\n/]*|[ \t\r\n]*[\r\n]+|" + SPACES
    ),)),
    "gpt4o": (GPT4O_CLASSES, (re.compile(
        f"[^\r\n{GPT4O_LETTERS}0]?[{GPT4O_UPPER}]*[{GPT4O_LOWER}]+(?i:{CONTRACTED})?"
        f"|[^\r\n{GPT4O_LETTERS}0]?[{GPT4O_UPPER}]+[{GPT4O_LOWER}]*(?i:{CONTRACTED})?"
        f"|0{{1,3}}| ?[^ \t\r\n{GPT4O_LETTERS}0]+[\r\n/]*|[ \t\r\n]*[\r\n]+|" + SPACES
    ),)),
    "kimi-k2": (KIMI_K2_CLASSES, (re.compile(
        f"h+|[^\r\n{GPT4O_LETTERS}h0]?[{GPT4O_UPPER}]*[{GPT4O_LOWER}]+(?i:{CONTRACTED})?"
        f"|[^\r\n{GPT4O_LETTERS}h0]?[{GPT4O_UPPER}]+[{GPT4O_LOWER}]*(?i:{CONTRACTED})?"
        f"|0{{1,3}}| ?[^ \t\r\n{GPT4O_LETTERS}h0]+[\r\n]*|[ \t\r\n]*[\r\n]+|" + SPACES
    ),)),
    "deepseek-coder": (DEEPSEEK_CODER_CLASSES, (
        re.compile("[\r\n]"),
        re.compile("[\t\r\n]?[ac]+"),
        re.compile("[\t\r\n]?[pk]+"),
        re.compile("[ckmz]+"),
        re.compile("[0m]"),
    )),
    "falcon": (FALCON_CLASSES, (
        re.compile("[;']+"),
        re.compile(CONTRACTED + r"| ?[A-Za-zſ]+| ?[09]+| ?[';!]+|" + SPACES),
        re.compile("999"),
    )),
    "bloom": (BLOOM_CLASSES, (
        re.compile(" ?[^ \tp]+"),
    )),
    "viking": (BLOOM_CLASSES, (
        re.compile(" ?[^ \tp]+"),
        re.compile("0"),
    )),
    "superbpe": (SUPERBPE_CLASSES, (
        re.compile("[09]+"),
        re.compile(r"9{1,3}(?=(?:9{3})*(?!9))"),
    )),
}

# T3077: Pre-tokenizers combining literal-text regex stages (table=None) with Unicode class-table stages
MIXED_STAGES: dict[str, tuple[tuple[dict[int, str] | None, re.Pattern[str]], ...]] = {
    "deepseek-llm": (
        (None, re.compile("[\r\n]")),
        (None, re.compile(f"[{_ONIG_WS}]?[{DEEPSEEK_LLM_LETTERS}]+")),
        (None, re.compile(f"[{_ONIG_WS}]?[!-/:-~！-／：-～‘-‟　-。]+")),
        (None, re.compile(f"[{_ONIG_WS}]+\\Z")),
        (None, re.compile("[一-龥ࠀ-一가-퟿]+")),
        (CHAR_CLASSES, re.compile("0+")),
    ),
    "chameleon": (
        (None, re.compile(r"<sentinel:[0-9]+>")),
        (None, re.compile(r"IMGIMG[A-I]{1,4}Z")),
        (None, re.compile("[\t\n]|    |  ")),
        (CHAR_CLASSES, re.compile("0")),
        (CHAMELEON_PUNCT_CLASSES, re.compile("p")),
        (CHAR_CLASSES, PATTERNS["gpt2"]),
    ),
}


def bert_pretokenize(text: str) -> list[str]:
    """Split text like Hugging Face BertPreTokenizer: whitespace split + isolate punctuation."""
    tokens: list[str] = []
    start: int | None = None
    for i, ch in enumerate(text):
        cat = unicodedata.category(ch)
        is_ws = ch.isspace()
        is_punct = cat.startswith("P") or (ch.isascii() and not ch.isalnum() and not is_ws)
        if is_ws:
            if start is not None:
                tokens.append(text[start:i])
                start = None
        elif is_punct:
            if start is not None:
                tokens.append(text[start:i])
                start = None
            tokens.append(ch)
        elif start is None:
            start = i
    if start is not None:
        tokens.append(text[start:])
    return tokens


def isolated(pattern: re.Pattern[str], classes: str, start: int, end: int) -> Iterator[tuple[int, int]]:
    """The pieces a Split (Isolated) cuts classes[start:end] into, as (start, end): every match of the pattern and every
    stretch between two (none of the patterns matches nothing)."""
    at = start
    for match in pattern.finditer(classes, start, end):
        if match.start() > at:
            yield at, match.start()
        yield match.span()
        at = match.end()
    if at < end:
        yield at, end


def _make_pattern_runner(regex: re.Pattern[str]) -> Callable[[str], list[str]]:
    def _run(text: str) -> list[str]:
        classes = text.translate(CHAR_CLASSES)
        return [text[match.start():match.end()] for match in regex.finditer(classes)]
    return _run


def _make_staged_runner(first: re.Pattern[str], then: re.Pattern[str]) -> Callable[[str], list[str]]:
    def _run(text: str) -> list[str]:
        classes = text.translate(CHAR_CLASSES)
        return [
            text[match.start():match.end()]
            for piece in first.finditer(classes)
            for match in then.finditer(classes, piece.start(), piece.end())
        ]
    return _run


def _make_stages_runner(
    table: dict[int, str],
    stages: tuple[re.Pattern[str], ...],
) -> Callable[[str], list[str]]:
    def _run(text: str) -> list[str]:
        classes, spans = text.translate(table), [(0, len(text))]
        for stage in stages:
            spans = [piece for start, end in spans for piece in isolated(stage, classes, start, end)]
        return [text[start:end] for start, end in spans]
    return _run


def _make_mixed_stages_runner(
    stages: tuple[tuple[dict[int, str] | None, re.Pattern[str]], ...],
) -> Callable[[str], list[str]]:
    def _run(text: str) -> list[str]:
        spans = [(0, len(text))]
        translated: dict[int, str] = {}
        for table, stage in stages:
            if table is None:
                source = text
            else:
                key = id(table)
                source = translated.get(key)
                if source is None:
                    source = text.translate(table)
                    translated[key] = source
            spans = [piece for start, end in spans for piece in isolated(stage, source, start, end)]
        return [text[start:end] for start, end in spans]
    return _run


# T3148.2.2: Declarative pre-tokenizer dispatch registry (SSOT for pretokenize() and SUPPORTED_PRETOKENIZERS).
PRETOKENIZER_REGISTRY: dict[str, Callable[[str], list[str]]] = {
    "none": lambda text: [text] if text else [],
    "whitespace": lambda text: text.split(),
    "bert": bert_pretokenize,
    **{name: _make_pattern_runner(regex) for name, regex in PATTERNS.items()},
    **{name: _make_staged_runner(first, then) for name, (first, then) in STAGED.items()},
    **{name: _make_stages_runner(table, stages) for name, (table, stages) in STAGES.items()},
    **{name: _make_mixed_stages_runner(stages) for name, stages in MIXED_STAGES.items()},
}

SUPPORTED_PRETOKENIZERS: frozenset[str] = frozenset(PRETOKENIZER_REGISTRY)


def pretokenize(text: str, pattern: str) -> list[str]:
    r"""Split text the way the tokenizer.json's pre_tokenizer does. Those patterns need \p{L} and \p{N}, which the
    standard re module has not, so they run on the text's character classes (CharClasses) and the pieces are cut
    from the text at the same places (T200: a loop of Python over the characters did it before, a tenth as fast).

    "gpt2" is what ByteLevel(use_regex) applies:
        's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
    "gpt2-digits" is the same after Digits(individual_digits), which SmolLM2 puts in front of it: every number is a
    piece of its own, \p{N} as Rust's char::is_numeric says (², Ⅱ and ① too, not only \d: T206), and GPT-2's
    pattern runs on each piece as if the piece were the whole text.
    "qwen" is the pattern Qwen2 spells out (the contractions match whatever the case, digits come one by one,
    and a piece of anything-but-a-line-break may lead a word):
        (?i:'s|…)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
    "llama3" is Llama 3's, which is Qwen's with the digits taken up to three at a time (\p{N}{1,3}).
    "qwen35" is Qwen3.5's (T229), which is Qwen's with the combining marks (\p{M}) taken into the word they follow:
        (?i:'s|…)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
    "minicpm5" is MiniCPM5's (T254), two Splits one after the other: \p{N}{1,3} cuts the numbers off first, up to
    three at a time, and then Llama 3's pattern with \p{N}+ for its numbers runs on each piece as if the piece were
    the whole text. A number piece is one piece either way, so the second stage here is Llama 3's pattern itself. It is
    not Llama 3's on the whole text: before a number, \s+(?!\S) ends at the piece's end and takes all of a run of
    spaces, where Llama 3's leaves the last one of them to stand alone ("a  1": "a", "  ", "1", not "a", " ", " ", "1").
    "spark2_5" is Spark-X2.5's (T340), three Splits and then Digits(individual_digits), each on every piece of the one
    before: \p{N}{1,3}, which with the Digits after it is every number a piece of its own (and nothing else has a number
    then); [一-龥぀-ゟ゠-ヿ]+, the ideographs and the kana; and
        [!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+|[\r\n]|\s+(?!\S)|\s+
    which leaves what it does not match (a character of none of those classes, alone) a piece too (SparkClasses).
    "tekken" is Mistral's Tekken (T611: Mistral Nemo's), one Split, whose letters are told apart by their cases
    (TekkenClasses):
        [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+
    "gpt4o" is GPT-4o's (o200k's, T256: Phi-4 mini's and kanana-2's), Tekken's with a contraction after each word,
    whatever its case, and numbers up to three at a time (GptFourClasses):
        [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+
    All nine are checked against the real patterns in tests/unit/test_bytebpe.py and tests/unit/test_llama3.py.
    """
    handler = PRETOKENIZER_REGISTRY.get(pattern)
    if handler is None:
        handler = PRETOKENIZER_REGISTRY["gpt2"]
    return handler(text)


# T216: what may follow the pieces of a tokenizer.bin: this, the length of a sentencepiece model's precompiled_charsmap
# (uint32) and the charsmap itself
CHARSMAP = b"charsmap"


# T924.1.3: tokenizer binary boundary limits against malformed / adversarial vocabularies
MAX_VOCAB_SIZE = 1_000_000
MAX_TOKEN_BYTES = 65_536


def pieces_of(data: bytes | bytearray | memoryview) -> Iterator[tuple[float, bytes, int]]:
    """The pieces of a tokenizer.bin, one (score, piece, end) at a time: its score, its bytes and where it ends, after
    the 4 bytes of max_token_length; as far as the file holds whole pieces (T639.7: the one walk Tokenizer and
    check_tokenizer() read). It does not know the vocabulary's size, so past the last piece it reads what follows
    (charsmap_after()'s) as pieces: the reader stops at the size it knows."""
    offset = 4
    while offset + 8 <= len(data):
        score, length = struct.unpack_from("<fi", data, offset)
        end = offset + 8 + int(length)
        if length > MAX_TOKEN_BYTES:
            raise ValueError(f"tokenizer piece length {length} exceeds limit {MAX_TOKEN_BYTES}.")
        if length < 0 or end > len(data):
            return
        yield float(score), bytes(data[offset + 8:end]), end
        offset = end


def charsmap_after(data: bytes | bytearray | memoryview, offset: int) -> tuple[bytes | None, int]:
    """(a sentencepiece model's precompiled_charsmap, where it ends) if the tokenizer.bin has one at offset, after its
    pieces (T216), else (None, offset)."""
    if bytes(data[offset:offset + len(CHARSMAP)]) != CHARSMAP or offset + len(CHARSMAP) + 4 > len(data):
        return None, offset
    (size,) = struct.unpack_from("<I", data, offset + len(CHARSMAP))
    start = offset + len(CHARSMAP) + 4
    return bytes(data[start:start + int(size)]), start + int(size)


class Charsmap:
    """sentencepiece's normalizer, from the model's own precompiled_charsmap (T216): the length of a Darts-clone double
    array (uint32), the array, and the normalized texts, each ended by a NUL. The array's keys are UTF-8 texts and its
    values where their normalized text begins. At each place the longest key that begins there is replaced, and where
    none does, one character is kept: sentencepiece's Normalizer::NormalizePrefix, which walks the array as Darts-clone's
    commonPrefixSearch does (a unit: bit 31 a value, bits 0-7 its label, bit 8 a leaf below, and its offset from bit 10,
    shifted by 8 more where bit 9 says). The model's own map: not Python's NFKC, whose Unicode is another version (the
    four letters T126 found in tiny-lm), and not a table of the nmt_ kinds, which differ between models (rinna's)."""

    units: tuple[int, ...]
    texts: bytes
    found: dict[int, bytes]
    starts: frozenset[int]
    begins: re.Pattern[bytes] | None

    def __init__(self, blob: bytes | bytearray | memoryview) -> None:
        (size,) = struct.unpack_from("<I", blob)
        self.units = cast(tuple[int, ...], struct.unpack_from(f"<{int(size) // 4}I", blob, 4))
        self.texts = bytes(blob[4 + int(size):])
        self.found = {}  # the normalized text at each value, read once
        # T222: the bytes a key may begin with, the root's children (the first step of the walk below). The text
        # between two of them is kept as it is, without a walk at each byte. No continuation byte of UTF-8 begins a
        # character, so the text is cut between characters, as the walk cuts it
        units, root = self.units, self.offset(self.units[0])
        begins = bytes(byte for byte in [*range(0x80), *range(0xC0, 0x100)]
                       if root ^ byte < len(units) and units[root ^ byte] & 0x800000FF == byte)
        self.starts = frozenset(begins)  # a walk begins at once where one is, without a search
        self.begins = re.compile(b"[" + re.escape(begins) + b"]") if begins else None

    @staticmethod
    def offset(unit: int) -> int:
        return (unit >> 10) << ((unit & 0x200) >> 6)

    def replaced(self, text: str) -> str:
        data, units, out, i = text.encode("utf-8"), self.units, list[bytes](), 0
        offset, begins, starts = self.offset, self.begins, self.starts
        root, size = offset(units[0]), len(units)
        while i < len(data):
            if data[i] not in starts:
                found = begins.search(data, i) if begins else None
                if not found:
                    out.append(data[i:])
                    break
                out.append(data[i:found.start()])
                i = found.start()
            node, longest, value = root, 0, 0
            for j in range(i, len(data)):
                node ^= data[j]
                if node >= size or units[node] & 0x800000FF != data[j]:
                    break
                unit = units[node]
                node ^= offset(unit)
                if unit & 0x100:
                    longest, value = j + 1 - i, units[node] & 0x7FFFFFFF
            if longest:
                if value not in self.found:
                    self.found[value] = self.texts[value:self.texts.index(b"\0", value)]
                out.append(self.found[value])
                i += longest
            else:  # one character as it is (Python's texts are always well-formed UTF-8)
                length = 1 if data[i] < 0xC0 else 2 if data[i] < 0xE0 else 3 if data[i] < 0xF0 else 4
                out.append(data[i:i + length])
                i += length
        return b"".join(out).decode("utf-8")


# T649.1: what PLaMo's tokenizer cuts a text around before its search: every <|plamo:…|> written in it (whether its
# vocabulary has that piece or not), the mark it writes at a cut (U+EE00, a character of the Private Use Area), and
# what a character no piece begins with costs
PLAMO_SPECIAL = re.compile(r"(<\|plamo:[^|\s]{,64}\|>)")
PLAMO_CUT = "\uee00"
PLAMO_UNKNOWN = 10_000_000
# T665: what the spelling of each of PLaMo's control pieces has in it (Tokenizer.literal_pieces)
PLAMO_CONTROL = re.compile(r"<\|plamo:|plamo\|>")


def plamo_breaks(breaks: Mapping[str, int | None]) -> re.Pattern[str] | None:
    """The pattern of the runs a "plamo" tokenizer cuts a text around (Tokenizer's breaks), or None: one character so
    many times or more, then so many spaces or more, in that order (tokenization_plamo.py's)."""
    unknown = set(breaks) - {"spaces", "repeats"}
    if unknown:
        raise ValueError(f"Unsupported breaks: {sorted(unknown)} (the runs a text is cut around: spaces, repeats)")
    repeats = breaks.get("repeats")
    spaces = breaks.get("spaces")
    patterns = ([rf"(.)\2{{{repeats - 1},}}"] if repeats is not None else []) + \
               ([rf" {{{spaces},}}"] if spaces is not None else [])
    return re.compile(f"({'|'.join(patterns)})") if patterns else None


# T639.1: the settings of the reading a model is given with its options (a Llama's, the converter's), each under the
# name of the Tokenizer's argument it is: a setting that is added is a line here and an argument of the Tokenizer, whose
# default is the default
SETTINGS: dict[str, str] = {
    "tokenizer_kind": "kind",
    "nfkc": "nfkc",
    "nfc": "nfc",
    "pretokenizer": "pretokenizer",
    "ignore_merges": "ignore_merges",
    "collapse": "collapse",
    "unknown": "unknown",
    "lowercase": "lowercase",
    "prefixed": "prefixed",
    "spaced": "spaced",
    "breaks": "breaks",
    "replaced": "replaced",
    "stripped": "stripped",
    "continuing_subword_prefix": "continuing_subword_prefix",
    "max_input_chars_per_word": "max_input_chars_per_word",
}
# T258: the whitespace an added token with lstrip or rstrip takes in with it (the real tokenizers' char::is_whitespace,
# Unicode's White_Space: str.isspace less \x1c to \x1f, which tests/unit/test_stripped.py holds this to)
WHITE_SPACE = "\x09\x0a\x0b\x0c\x0d \x85\xa0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a\u2028\u2029\u202f\u205f\u3000"


def strippings(stripped: Any) -> tuple[frozenset[str], frozenset[str]]:
    """T258: a Tokenizer's stripped, checked: {"right": the specials that take in the whitespace after them (a
    tokenizer.json's rstrip), "left": those that take in the whitespace before them (lstrip)}, each a list of strings
    (an entry's options, a JsProxy in Pyodide: unwrapped as every other one). Nothing: ((), ())."""
    said: Any = plain(stripped) or {}
    if not isinstance(said, dict):
        raise ValueError(f"Unsupported stripped: {stripped!r} (the specials that take in the whitespace on their right "
                         "and on their left: {\"right\": [...], \"left\": [...]})")
    said_dict = cast(dict[Any, Any], said)
    sides = (said_dict.get("right") or (), said_dict.get("left") or ())
    if (
        set(said_dict) - {"right", "left"}
        or not all(isinstance(side, (list, tuple)) for side in sides)
        or not all(isinstance(s, str) and s for side in sides for s in cast(list[Any] | tuple[Any, ...], side))
    ):
        raise ValueError(f"Unsupported stripped: {stripped!r} (the specials that take in the whitespace on their right "
                         "and on their left: {\"right\": [...], \"left\": [...]})")
    return frozenset(cast(Sequence[str], sides[0])), frozenset(cast(Sequence[str], sides[1]))


def replacements(replaced: Any) -> tuple[tuple[str, str], ...]:
    """T617: the pairs (what is written, what the model reads in its place) of a Tokenizer's replaced, checked: two
    strings each, neither empty (an entry's options, a JsProxy in Pyodide: unwrapped as every other one)"""
    pairs = tuple(tuple(pair) for pair in plain(replaced) or ())
    if not all(len(pair) == 2 and all(isinstance(side, str) and side for side in pair) for pair in pairs):
        raise ValueError(f"Unsupported replaced: {replaced!r} (pairs of two strings that are not empty: what is written, what the model reads)")
    return cast(tuple[tuple[str, str], ...], pairs)


class Unreplaced:
    """T617: what a model writes with its replacements turned back (rinna's "<NL>" a newline again), as the text comes
    out a token or so at a time. A replacement may be written over several tokens ("<", "N", "L", ">"), so the end of
    what came that could still become one is held back until the next text says (or until the end: final)."""

    pairs: list[tuple[str, str]]
    held: str

    def __init__(self, pairs: Iterable[tuple[str, str]]) -> None:
        self.pairs = [(read, said) for said, read in pairs]  # what the model writes, what it is turned back into
        self.held = ""

    def __call__(self, text: str, final: bool = False) -> str:
        text = self.held + text
        for read, said in self.pairs:
            text = text.replace(read, said)
        keep = 0 if final else max((k for read, _ in self.pairs for k in range(1, len(read)) if text.endswith(read[:k])), default=0)
        self.held = text[len(text) - keep:] if keep else ""
        return text[:len(text) - keep] if keep else text
