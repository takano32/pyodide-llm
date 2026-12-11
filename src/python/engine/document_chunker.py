from typing import Any

# This file is under the Mozilla Public License 2.0 (the LICENSE file at the top of the repository), and its cutting
# of a text into chunks (split() and the ways it cuts: the chunks are the same as those of the Rust function it was
# read from, on 14,000 random texts) and (T667) its translating again of a chunk that ran away in smaller pieces
# (Document) are derived from tanakh/plamo-translate-desktop's engine::document
# (https://github.com/tanakh/plamo-translate-desktop at 3d69a116c45a8116159f1a405311a59039ec4b95), which is under the
# MIT License (it is under Apache-2.0 too; this is the MIT License's notice), Copyright (c) 2026 Hideyuki Tanaka.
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
"""engine/document.py (T666): a long text translated by PLaMo 3 Translate a piece at a time, each piece with the pieces
before it and their translations as its history (engine/pfml.py's). The text is cut into paragraphs at its empty
lines, and as many whole paragraphs as fit go into one piece (a chunk); a paragraph too long for one is cut at the
first of these that makes its parts fit: a line that ends a sentence, a sentence, a line, a clause (after a comma or
at a space), and last a number of characters. What lies between the chunks (the empty lines) and the whitespace the
text begins with are written out as they are, so that the chunks and what lies between them are the text again.

The form is tanakh/plamo-translate-desktop's engine::document (3d69a116c45a8116159f1a405311a59039ec4b95; the notice
above). Where it differs: a text of only whitespace is written out as it is (theirs writes nothing), and the numbers
of tokens are this page's (a context of 4096 at most, where theirs is 32768: CHUNK_TOKENS, HISTORY_TOKENS).

T667: a translation that runs away (falls into a loop: engine/repetition.py; runs out of room; or stops far too
short) is taken back (Withdrawn) and its text is translated again in smaller pieces: a chunk in pieces of RETRY_TOKENS,
such a piece a sentence at a time, and a sentence that still runs away is cut (Cut, a mark where the page writes its
words) after the first time of its loop, once it was translated once more with DRY's penalty (T668: PENALIZED), as
theirs. A translation that ran away is never history. Where theirs stops the document at a full context,
this one takes the run as one that ran out of room (its pieces' prompts are shorter).

A chunk is translated by the model's generate() from a fresh start (a new cache of keys and values): generate()
is called once for each chunk (its loop only tells where a translation falls into a loop: loops=True). The positions
(and a Withdrawn's characters) are of characters as Python counts them, code points (a JavaScript string counts UTF-16
units: a character past U+FFFF is 2 there), the tokens
the model's tokenizer's, read literally (a mark typed in the text is its characters, as pfml_tokens() reads it)."""

from engine.tokenizer import WHITE_SPACE

# T666: the most tokens of a chunk and of the history: a sixth and a third of what a context of 4096 leaves, as
# tanakh's share theirs out (1024 and 4096, for a context of 32768), so that a full history, a chunk, the request's
# marks and a translation of LONGER times the chunk and MORE fit in 4096 (1280 + 640 + about 60 + 2048). Measured on
# PLaMo 3 Translate 0.8B (tests/eval/document_measure.ts): TASKS.md's T666.
CHUNK_TOKENS = 640
HISTORY_TOKENS = 1280
# the share of what the context leaves (after the context, the glossary and ROOM) that a chunk and the history take at
# most, and the least that is left to share (a context and a glossary that take all of it still leave this)
CHUNK_SHARE, HISTORY_SHARE = 6, 3
ROOM, LEAST = 64, 384
# the tokens a glossary's pair costs beside its two texts (its two marks), and a pair of the history (its elements'
# marks and words)
GLOSSARY_PAIR, HISTORY_PAIR = 2, 16
# the characters that end a sentence wherever they are, the Latin ones that end one before whitespace (or at the end),
# what closes a quotation or a parenthesis after them (it belongs to the sentence), and what ends a clause
TERMINALS = "。！？．"
LATIN_TERMINALS = ".!?"
CLOSINGS = "」』）)\"'”’"
JAPANESE_QUOTES = "」』"
CLAUSES = "、，,;；:："
# what lies between paragraphs besides newlines (on the blank line), and what the separator after one takes in
BLANK = " \t\r"
ASCII_SPACE = " \t\n\x0c\r"
# a chunk's translation is no longer than this many times its tokens and MORE (tanakh's: a runaway translation stops
# there; T667 tells it from one that is only long)
LONGER, MORE = 3, 128
# T667 (tanakh's): the tokens of a piece a chunk that ran away is translated again in, and how short a translation of
# a text of SHORT_SOURCE tokens or more is where it stopped far too short (less than a SHORTER-th of them)
RETRY_TOKENS = 256
SHORT_SOURCE, SHORTER = 200, 4
# T667: the sampling settings a sentence that still runs away is translated again with before it is cut (None: it is
# cut as it ran). T668: tanakh's, llama.cpp's DRY (engine/sampler.py's Sampling) with a multiplier of 0.8, a base of
# 1.75 and runs of 2 tokens allowed, llama.cpp's breakers, over all the tokens the run wrote (theirs looks at the
# generated tokens alone, as many as the context holds)
PENALIZED = {"dry_multiplier": 0.8, "dry_base": 1.75, "dry_allowed_length": 2, "dry_penalty_last_n": -1,
                 "dry_sequence_breakers": ("\n", ":", "\"", "*")}
# why a translation ran away: it fell into a loop, it ran out of room, it stopped far too short
LOOP, LONG, SHORT = "loop", "long", "short"


def blank(char):
    return char in WHITE_SPACE


def trimmed(text, start, end):
    """where text[start:end] ends without the whitespace at its end"""
    while end > start and blank(text[end - 1]):
        end -= 1
    return end


def paragraphs(text, start):
    """the paragraphs of text from start: (start, end, the end of the separator after it), the end without the
    whitespace at its end and the separator to the next paragraph (or to the end of the text). A paragraph ends at an
    empty line (one of only spaces, tabs and carriage returns)."""
    found = []
    at = start
    while at < len(text):
        if text[at] == "\n":
            after = at + 1
            while after < len(text) and text[after] in BLANK:
                after += 1
            if after < len(text) and text[after] == "\n":
                end = trimmed(text, start, at)
                separated = after
                while separated < len(text) and text[separated] in ASCII_SPACE:
                    separated += 1
                if end > start:
                    found.append((start, end, separated))
                start = at = separated
                continue
        at += 1
    if start < len(text):
        end = trimmed(text, start, len(text))
        if end > start:
            found.append((start, end, len(text)))
    return found


def ends_sentence(text, start, end):
    """whether the line text[start:end] ends a sentence: in a terminal (Latin or not) and what closes after it, or in a
    Japanese quote's closing (read from its end back, not cut out: a paragraph of many lines none of which ends a
    sentence would copy its growing front for each line)"""
    core = end
    while core > start and text[core - 1] in CLOSINGS:
        core -= 1
    return any(char in JAPANESE_QUOTES for char in text[core:end]) or (core > start and text[core - 1] in TERMINALS + LATIN_TERMINALS)


def lines_after_sentences(text, start, end, separated):
    """the parts of text[start:end] cut at the newlines after a line that ends a sentence"""
    parts, part = [], start
    at = start
    while (newline := text.find("\n", at, end)) >= 0:
        line_end = trimmed(text, part, newline)
        following = newline
        while following < end and blank(text[following]):
            following += 1
        if line_end > part and following < end and ends_sentence(text, part, line_end):
            parts.append((part, line_end, following))
            part = following
        at = max(following, newline + 1)
    return [*parts, (part, end, separated)]


def sentences(text, start, end, separated, at_newlines=False):
    """the parts of text[start:end] cut after each sentence (with what closes after it; at_newlines: and after each
    newline), the whitespace after it the separator"""
    parts, sentence = [], start
    at = start
    while at < end:
        char = text[at]
        at += 1
        latin = char in LATIN_TERMINALS and (at >= end or blank(text[at]))
        if not (char in TERMINALS or latin or (at_newlines and char == "\n")):
            continue
        while at < end and text[at] in CLOSINGS:
            at += 1
        sentence_end = trimmed(text, sentence, at)
        while at < end and blank(text[at]):
            at += 1
        if at >= end:
            break
        if sentence_end > sentence:
            parts.append((sentence, sentence_end, at))
        sentence = at
    if sentence < end:
        parts.append((sentence, end, separated))
    elif parts:
        parts[-1] = (*parts[-1][:2], separated)
    return parts


def clauses(text, start, end, separated):
    """the parts of text[start:end] cut after each comma (and the like) and at each run of whitespace"""
    parts, part = [], start
    at = start
    while at < end:
        char = text[at]
        if blank(char):
            part_end, at = at, at + 1
        elif char in CLAUSES:
            part_end = at = at + 1
        else:
            at += 1
            continue
        while at < end and blank(text[at]):
            at += 1
        if part_end > part and at < end:
            parts.append((part, part_end, at))
            part = at
    return [*parts, (part, end, separated)]


def by_characters(text, start, end, separated, most, count):
    """the parts of text[start:end] cut every so many characters (as many as seven eighths of most tokens take, at the
    text's own characters to the token), with nothing between them"""
    tokens = max(count(text[start:end]), 1)
    each = max((end - start) * most * 7 // 8 // tokens, 1)
    cuts = list(range(start, end, each))[1:]
    return [(a, b, b) for a, b in zip([start, *cuts], cuts, strict=False)] + [((cuts or [start])[-1], end, separated)]


# the ways a paragraph too long is cut, the first first: each part that is still too long is cut the next way
CUTS = (lines_after_sentences, sentences, lambda *part: sentences(*part, at_newlines=True), clauses, by_characters)


def refined(text, part, most, count, way=0):
    """the part as it is where it fits in most tokens, else its parts cut the way-th way (CUTS), each refined"""
    start, end, separated = part
    if count(text[start:end]) <= most:
        return [part]
    cut = CUTS[way]
    if cut is by_characters:
        return by_characters(text, start, end, separated, most, count)
    splitter: Any = cut
    return [each for piece in splitter(text, start, end, separated) for each in refined(text, piece, most, count, way + 1)]


def split(text, most, count):
    """text cut into chunks of at most most tokens (count(text): its number of tokens) where they can be: (the
    whitespace the text begins with, [(a chunk, the separator after it) ...]), which joined are the text again. A
    chunk is as many paragraphs (or parts of one too long) as fit, with what lies between them. Only a chunk cut at
    characters may be more where counting a part alone is fewer than counting it in its place."""
    body = 0
    while body < len(text) and blank(text[body]):
        body += 1
    parts = [each for paragraph in paragraphs(text, body) for each in refined(text, paragraph, most, count)]
    counts = [count(text[start:end]) for start, end, _ in parts]
    chunks = []
    i = 0
    while i < len(parts):
        start, end, separated = parts[i]
        estimate = counts[i]
        j = i + 1
        # (the sum of the parts and what lies between them, counted again whole near most: a token may join two)
        while j < len(parts):
            following, following_end, following_separated = parts[j]
            guess = estimate + count(text[end:following]) + counts[j]
            if guess > most - most // 16:
                exact = count(text[start:following_end])
                if exact > most:
                    break
                guess = exact
            estimate, end, separated = guess, following_end, following_separated
            j += 1
        chunks.append((text[start:end], text[end:separated]))
        i = j
    return text[:body], chunks


def budgets(count, context_length, context=None, glossary=(), chunk_tokens=CHUNK_TOKENS, history_tokens=HISTORY_TOKENS):
    """the most tokens of a chunk and of the history: CHUNK_SHARE's and HISTORY_SHARE's share of what the context
    leaves after the context text, the glossary and ROOM (LEAST at the least), and at most chunk_tokens and
    history_tokens"""
    fixed = (count(context) if context else 0) + sum(count(term) + count(said) + GLOSSARY_PAIR for term, said in glossary or ()) + ROOM
    left = max(context_length - fixed, LEAST)
    return min(left // CHUNK_SHARE, chunk_tokens), min(left // HISTORY_SHARE, history_tokens)


def recent(pairs, costs, most):
    """the latest of the pairs whose costs add up to most at the most, the earliest first (as pfml_pieces() takes
    them): taken from the latest back, until the next would be too many"""
    used, first = 0, len(pairs)
    for at in range(len(pairs) - 1, -1, -1):
        used += costs[at]
        if used > most:
            break
        first = at
    return pairs[first:]


def sentences_of(text):
    """T667: text cut at its sentences (in its paragraphs: a newline in one is whitespace), as split() returns its
    chunks (theirs, for a piece that ran away again)"""
    body = 0
    while body < len(text) and blank(text[body]):
        body += 1
    return text[:body], [(text[start:end], text[end:separated]) for paragraph in paragraphs(text, body)
                         for start, end, separated in sentences(text, *paragraph)]


class Withdrawn:
    """T667: what translate_document() yields where it takes back the last characters it wrote (of a translation that
    ran away, to be translated again)"""
    __slots__ = ("characters",)

    def __init__(self, characters):
        self.characters = characters

    def __repr__(self):
        return f"Withdrawn({self.characters})"


class Cut:
    """T667: what translate_document() yields where it cut a translation that still ran away (after its loop's first
    time, or as far as it ran): the page writes a mark there, in its own words. index: the chunk's; reason: LOOP,
    LONG or SHORT; source: the text whose translation was cut"""
    __slots__ = ("index", "reason", "source")

    def __init__(self, index, reason, source):
        self.index, self.reason, self.source = index, reason, source

    def __repr__(self):
        return f"Cut({self.index}, {self.reason!r}, {self.source!r})"


def applied(pieces, mark=""):
    """T667: the text translate_document()'s pieces write: each text added, each Withdrawn's characters taken back from
    the end of the text (never a mark), each Cut written as mark"""
    text = ""
    for piece in pieces:
        if isinstance(piece, Withdrawn):
            text = text[:len(text) - piece.characters]
        else:
            text += mark if isinstance(piece, Cut) else piece
    return text
# ---------------------------------------------------------------------------
# T1263: Structure-aware code (Python / TypeScript / Rust) & Markdown chunking
# ---------------------------------------------------------------------------

import re as _re
from dataclasses import dataclass as _dataclass

_PY_BOUNDARY_RE = _re.compile(r"^(?:(?:async\s+)?def\s+([A-Za-z_]\w*)|class\s+([A-Za-z_]\w*))")
_TS_BOUNDARY_RE = _re.compile(
    r"^(?:export\s+)?(?:default\s+)?(?:async\s+)?(?:function|class|interface|type|enum)\s+([A-Za-z_$][\w$]*)"
    r"|^(?:export\s+)?const\s+([A-Za-z_$][\w$]*)\s*=\s*(?:async\s*)?\("
)
_RS_BOUNDARY_RE = _re.compile(
    r"^(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:unsafe\s+)?(?:fn|struct|enum|trait|impl|mod)\s+([A-Za-z_]\w*)"
)
_MD_HEADING_RE = _re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_MD_FENCE_RE = _re.compile(r"^\s*(```|~~~)")


@_dataclass(frozen=True)
class CodeChunk:
    """Structure-aware source/Markdown chunk with character offsets and 1-based line numbers."""

    text: str
    start_char: int
    end_char: int
    start_line: int
    end_line: int
    kind: str
    symbol: str


def detect_source_kind(filename: str) -> str:
    """Detect structural chunking language from filename extension."""
    lower = filename.strip().lower()
    if lower.endswith((".py", ".pyi")):
        return "python"
    if lower.endswith((".ts", ".tsx", ".mts", ".js", ".jsx", ".mjs")):
        return "typescript"
    if lower.endswith(".rs"):
        return "rust"
    if lower.endswith((".md", ".markdown")):
        return "markdown"
    return "plain"


def _line_starts(text: str) -> list[int]:
    starts = [0]
    pos = 0
    while (nl := text.find("\n", pos)) >= 0:
        pos = nl + 1
        starts.append(pos)
    return starts


def _char_to_line(line_starts: list[int], offset: int) -> int:
    lo, hi = 0, len(line_starts) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if line_starts[mid] <= offset:
            lo = mid + 1
        else:
            hi = mid - 1
    return max(1, hi + 1)


def find_structural_boundaries(text: str, kind: str) -> list[tuple[int, str]]:
    """Return sorted `(char_offset, symbol_name)` structural boundaries for Python/TS/Rust/Markdown."""
    if not text:
        return []
    boundaries: list[tuple[int, str]] = []
    in_fence = False
    fence_marker = ""
    pending_decorator_offset: int | None = None
    offset = 0

    for line in text.splitlines(keepends=True):
        stripped = line.rstrip("\r\n")
        if kind == "markdown":
            fence_m = _MD_FENCE_RE.match(stripped)
            if fence_m:
                marker = fence_m.group(1)
                if not in_fence:
                    in_fence = True
                    fence_marker = marker
                elif marker == fence_marker:
                    in_fence = False
                    fence_marker = ""
                offset += len(line)
                continue
            if not in_fence:
                hm = _MD_HEADING_RE.match(stripped)
                if hm:
                    boundaries.append((offset, hm.group(2).strip()))
        elif kind == "python":
            if stripped.startswith("@") and pending_decorator_offset is None:
                pending_decorator_offset = offset
            else:
                pm = _PY_BOUNDARY_RE.match(stripped)
                if pm:
                    sym = pm.group(1) or pm.group(2) or ""
                    start_at = pending_decorator_offset if pending_decorator_offset is not None else offset
                    boundaries.append((start_at, sym))
                    pending_decorator_offset = None
                elif stripped.strip() and not stripped.startswith("#"):
                    pending_decorator_offset = None
        elif kind == "typescript":
            tm = _TS_BOUNDARY_RE.match(stripped)
            if tm:
                sym = tm.group(1) or tm.group(2) or ""
                boundaries.append((offset, sym))
        elif kind == "rust":
            rm = _RS_BOUNDARY_RE.match(stripped)
            if rm:
                boundaries.append((offset, rm.group(1) or ""))
        offset += len(line)

    return boundaries


def _split_oversized_span(
    text: str,
    start: int,
    end: int,
    chunk_size: int,
    overlap: int,
    symbol: str,
) -> list[tuple[int, int, str]]:
    spans: list[tuple[int, int, str]] = []
    cur = start
    while cur < end:
        raw_end = min(end, cur + chunk_size)
        if raw_end < end:
            nl = text.rfind("\n", cur + max(1, chunk_size // 2), raw_end)
            cut = nl + 1 if nl >= 0 else raw_end
        else:
            cut = end
        if cut <= cur:
            cut = min(end, cur + chunk_size)
        spans.append((cur, cut, symbol))
        if cut >= end:
            break
        if overlap > 0:
            back_target = max(cur + 1, cut - overlap)
            nl_back = text.find("\n", back_target, cut)
            next_cur = nl_back + 1 if (nl_back >= 0 and nl_back + 1 < cut) else back_target
            cur = max(cur + 1, next_cur)
        else:
            cur = cut
    return spans


def chunk_structured_code(
    text: str,
    *,
    filename: str = "",
    kind: str | None = None,
    chunk_size: int = 800,
    overlap: int = 120,
) -> list[CodeChunk]:
    """T1263: Split Python/TypeScript/Rust/Markdown text on structural boundaries with bounded overlap."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must satisfy 0 <= overlap < chunk_size")
    if not text or not text.strip():
        return []

    resolved_kind = kind if kind is not None else detect_source_kind(filename)
    boundaries = find_structural_boundaries(text, resolved_kind)
    n = len(text)

    # Build atomic structural units (start, end, symbol)
    units: list[tuple[int, int, str]] = []
    if not boundaries:
        units.append((0, n, ""))
    else:
        if boundaries[0][0] > 0:
            units.append((0, boundaries[0][0], ""))
        for i, (b_start, sym) in enumerate(boundaries):
            b_end = boundaries[i + 1][0] if i + 1 < len(boundaries) else n
            if b_end > b_start:
                units.append((b_start, b_end, sym))

    # Pack adjacent units up to chunk_size; subdivide oversized units on line boundaries.
    raw_spans: list[tuple[int, int, str]] = []
    cur_start: int | None = None
    cur_end = 0
    cur_sym = ""

    for u_start, u_end, u_sym in units:
        u_len = u_end - u_start
        if u_len > chunk_size:
            if cur_start is not None:
                raw_spans.append((cur_start, cur_end, cur_sym))
                cur_start = None
            raw_spans.extend(_split_oversized_span(text, u_start, u_end, chunk_size, overlap, u_sym))
            continue

        if cur_start is None:
            cur_start, cur_end, cur_sym = u_start, u_end, u_sym
        elif (u_end - cur_start) <= chunk_size:
            cur_end = u_end
            if not cur_sym and u_sym:
                cur_sym = u_sym
        else:
            raw_spans.append((cur_start, cur_end, cur_sym))
            cur_start, cur_end, cur_sym = u_start, u_end, u_sym

    if cur_start is not None:
        raw_spans.append((cur_start, cur_end, cur_sym))

    # Apply bounded overlap between consecutive structural spans when requested and non-overlapping.
    final_spans: list[tuple[int, int, str]] = []
    for idx, (s, e, sym) in enumerate(raw_spans):
        if idx > 0 and overlap > 0:
            prev_s, prev_e, _ = final_spans[-1]
            if s >= prev_e:
                back = max(prev_s + 1, prev_e - overlap)
                nl = text.find("\n", back, prev_e)
                ov_start = nl + 1 if (nl >= 0 and nl + 1 < prev_e) else back
                if ov_start < prev_e and (e - ov_start) <= chunk_size + overlap:
                    s = ov_start
        final_spans.append((s, e, sym))

    starts = _line_starts(text)
    chunks: list[CodeChunk] = []
    for s, e, sym in final_spans:
        piece = text[s:e].strip()
        if not piece:
            continue
        start_line = _char_to_line(starts, s)
        end_line = _char_to_line(starts, max(s, e - 1))
        chunks.append(
            CodeChunk(
                text=piece,
                start_char=s,
                end_char=e,
                start_line=start_line,
                end_line=end_line,
                kind=resolved_kind,
                symbol=sym,
            )
        )
    return chunks
