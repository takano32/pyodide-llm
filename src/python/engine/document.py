"""Whole-document translation & sliding-window Document state (re-exports chunker helpers)."""

from __future__ import annotations

import time

from engine.document_chunker import (
    ASCII_SPACE,
    BLANK,
    CHUNK_SHARE,
    CHUNK_TOKENS,
    CLAUSES,
    CLOSINGS,
    CUTS,
    GLOSSARY_PAIR,
    HISTORY_PAIR,
    HISTORY_SHARE,
    HISTORY_TOKENS,
    JAPANESE_QUOTES,
    LATIN_TERMINALS,
    LEAST,
    LONG,
    LONGER,
    LOOP,
    MORE,
    PENALIZED,
    RETRY_TOKENS,
    ROOM,
    SHORT,
    SHORT_SOURCE,
    SHORTER,
    TERMINALS,
    Cut,
    Withdrawn,
    applied,
    blank,
    budgets,
    by_characters,
    clauses,
    ends_sentence,
    lines_after_sentences,
    paragraphs,
    recent,
    refined,
    sentences,
    sentences_of,
    split,
    trimmed,
)
from engine.pfml import FORMED, pfml_tokens
from engine.proxy import plain

__all__ = [
    "ASCII_SPACE",
    "AUTOMATIC",
    "BLANK",
    "CHUNK",
    "CHUNK_SHARE",
    "CHUNK_TOKENS",
    "CLAUSES",
    "CLOSINGS",
    "CUT",
    "CUTS",
    "Cut",
    "Document",
    "FINER",
    "GLOSSARY_PAIR",
    "HISTORY_PAIR",
    "HISTORY_SHARE",
    "HISTORY_TOKENS",
    "JAPANESE_SHARE",
    "JAPANESE_QUOTES",
    "KANA",
    "KANJI",
    "LATIN_TERMINALS",
    "LEAST",
    "LONG",
    "LONGER",
    "LOOP",
    "MORE",
    "PENALIZED",
    "RETRY_TOKENS",
    "ROOM",
    "SHORT",
    "SHORTER",
    "SHORT_SOURCE",
    "TERMINALS",
    "WITHDRAWN",
    "Withdrawn",
    "applied",
    "automatic_target",
    "blank",
    "budgets",
    "by_characters",
    "clauses",
    "ends_sentence",
    "japanese",
    "lines_after_sentences",
    "page_translation",
    "paragraphs",
    "recent",
    "refined",
    "sentences",
    "sentences_of",
    "split",
    "translate_document",
    "trimmed",
]


class Document:
    """T667: a document's translation as it goes (translate_document()'s): the history, the sums of the stats, how many
    were taken back and cut, and how many characters of text it wrote (where a run began, for its Withdrawn). Its
    generators yield what translate_document() yields and return what they say."""

    def __init__(self, model, count, history_most, request, settings, penalized):
        self.model, self.count, self.history_most = model, count, history_most
        self.request, self.settings, self.penalized = request, settings, penalized
        self.pairs, self.costs = [], []
        self.sums = {"tokens": 0, "sampled": 0, "prompt_tokens": 0, "seconds": 0.0, "prompt_seconds": 0.0}
        self.retries = self.cut = self.written = 0
        # (T669: when the document began, and when its first text was written)
        self.began, self.first = time.perf_counter(), None

    def out(self, text):
        if text:
            self.written += len(text)
            if self.first is None:
                self.first = time.perf_counter()
            yield text

    def withdraw(self, start):
        """take back what was written after start"""
        if self.written > start:
            yield Withdrawn(self.written - start)
            self.written = start

    def run(self, source, penalized=None):
        """source translated once with the latest history, written as it comes. Returns its translation, why it ran
        away (LOOP, LONG, SHORT; None: it did not), and the characters of it worth keeping where it fell into a loop"""
        request = pfml_tokens(self.model.tokenizer, source, self.request["target"],
                              **{k: v for k, v in self.request.items() if k != "target"},
                              history=recent(self.pairs, self.costs, self.history_most))
        source_tokens = self.count(source)
        written = []
        try:
            for piece in self.model.generate(request, steps=len(request) + 1 + LONGER * source_tokens + MORE, echo=False,
                                             loops=True, **{**self.settings, **(penalized or {})}):
                written.append(piece)
                yield from self.out(piece)
        except ValueError as error:
            glossary = self.request.get("glossary") or ()
            if glossary and "tokens long, but only" in str(error):
                noun = "term" if len(glossary) == 1 else "terms"
                msg = str(error)
                raise ValueError(f"{msg[:-1]} (the glossary has {len(glossary)} {noun})." if msg.endswith(".") else f"{msg} (the glossary has {len(glossary)} {noun})") from None
            raise
        stats = self.model.stats
        for key in self.sums:
            self.sums[key] += stats.get(key, 0.0) if key == "prompt_seconds" else stats[key]
        tokens = stats["tokens"] - stats["prompt_tokens"]
        if stats["loop"] is not None:
            reason = LOOP
        elif stats["sampled"] <= tokens:  # (a stop token ends a run with one more draw than there are tokens after the prompt)
            reason = LONG
        elif source_tokens >= SHORT_SOURCE and tokens * SHORTER < source_tokens:
            reason = SHORT
        else:
            reason = None
        return "".join(written), reason, stats["loop"]

    def stats(self, chunks):
        """T669: the stats of the whole document as an answer's are (generate()'s keys, which the page reads): the sums
        over its runs, the speeds of those sums (the tokens drawn over the seconds that drew them, the prompts' over
        theirs), the seconds to its first text, no thought; and chunks, retries and cut"""
        sums = self.sums
        drawing = sums["seconds"] - sums["prompt_seconds"]
        return {**sums, "tokens_per_second": sums["sampled"] / drawing if drawing > 0 else 0.0,
                "prompt_tokens_per_second": sums["prompt_tokens"] / sums["prompt_seconds"] if sums["prompt_seconds"] > 0 else 0.0,
                "first_token_seconds": self.first - self.began if self.first is not None else 0.0,
                "thought": None, "thought_cut": False, "chunks": chunks, "retries": self.retries, "cut": self.cut}

    def remember(self, source, translation):
        translation = translation.strip()
        if translation:
            self.pairs.append((source, translation))
            self.costs.append(self.count(source) + self.count(translation) + HISTORY_PAIR)

    def piece(self, index, text, level=0):
        """text translated (of the chunk index); where it runs away, taken back and translated again in the pieces of
        the first finer way from level (FINER) that cuts it in more than one, or, where none does, cut (last())"""
        start = self.written
        translation, reason, keep = yield from self.run(text)
        if reason is None:
            self.remember(text, translation)
            return
        self.retries += 1
        for finer in range(level, len(FINER)):
            leading, pieces = FINER[finer](text, self.count)
            if len(pieces) > 1:
                break
        else:
            yield from self.last(index, text, start, reason, keep)
            return
        yield from self.withdraw(start)
        yield from self.out(leading)
        for piece, separator in pieces:
            yield from self.piece(index, piece, finer + 1)
            yield from self.out(separator)

    def last(self, index, text, start, reason, keep):
        """text that no finer way cuts, whose translation from start ran away for reason: translated once more with the
        penalized settings where there are, and what still ran away cut after its loop's first time (or kept as far as
        it ran) and marked"""
        if self.penalized is not None:
            yield from self.withdraw(start)
            translation, reason, keep = yield from self.run(text, self.penalized)
            if reason is None:
                self.remember(text, translation)
                return
        if reason == LOOP:
            yield from self.withdraw(start + keep)
        self.cut += 1
        yield Cut(index, reason, text)


# T667: the finer ways a text that ran away is cut, the first first (each returns what split() returns)
FINER = (lambda text, count: split(text, RETRY_TOKENS, count), lambda text, count: sentences_of(text))


def translate_document(model, text, target, source=None, form=None, context=None, glossary=(),
                       chunk_tokens=CHUNK_TOKENS, history_tokens=HISTORY_TOKENS, told=None, penalized=PENALIZED,
                       **settings):
    """Yield the translation of text, piece by piece as it is written: the whitespace it begins with, then each
    chunk's translation (split()'s) and the separator after the chunk as it is. model: a PLaMo 3 Translate (its
    tokenizer and generate()); target, source, form, context, glossary: pfml_pieces()'s; settings: generate()'s
    sampling (none: greedy). told(index, count, chunk): called before each chunk is translated (where a page would
    say how far it is).

    Each chunk is a new request (pfml_tokens()), its history the latest chunks and their translations that fit in
    the history's budget (budgets(), recent()), and generate() runs it from the start, its translation at most
    LONGER times the chunk's tokens and MORE, ended where it falls into a loop (loops=True). T667: a translation that
    runs away is taken back (a Withdrawn is yielded: the last so many characters written are not the translation) and
    its text translated again in smaller pieces (Document.piece()); one that no finer way cuts is cut where it ran
    away and a Cut is yielded, where the page writes its mark (penalized: the sampling settings of one more try before
    that, T668's). applied() puts the pieces together. A translation that ran away is not put in the history.
    model.stats is left with the sums over the runs (tokens, sampled, prompt_tokens, seconds, prompt_seconds), T669: the
    rest of an answer's stats made of them (Document.stats()), and the numbers of chunks (chunks), of translations taken
    back (retries) and of pieces cut (cut), also where it was stopped (closed) on the way."""
    tokenizer = model.tokenizer

    def count(said):
        return len(tokenizer.encode(said, literal=True))

    chunk_most, history_most = budgets(count, model.seq_len, context, glossary, chunk_tokens, history_tokens)
    leading, chunks = split(text, chunk_most, count)
    document = Document(model, count, history_most,
                        {"target": target, "source": source, "form": form, "context": context, "glossary": glossary},
                        settings, penalized)
    try:
        yield from document.out(leading)
        for index, (chunk, separator) in enumerate(chunks):
            if told is not None:
                told(index, len(chunks), chunk)
            yield from document.piece(index, chunk)
            yield from document.out(separator)
    finally:
        # (T669: also where the page stopped it: the runs that ended so far)
        model.stats = document.stats(len(chunks))


# T669: the page's target "automatic": Japanese into English, anything else into Japanese (the owner, 2026-11-26), a
# text Japanese where it has a kana and the kana and kanji are a tenth of its letters (hiragana, katakana and its extensions, the half-width katakana: AGENTS.md's 「答えが
# 日本語かは、かなで数える」, kanji alone are Chinese as much)
AUTOMATIC = "auto"
KANA = ((0x3041, 0x30FF), (0x31F0, 0x31FF), (0xFF66, 0xFF9F))
KANJI = ((0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xF900, 0xFAFF), (0x20000, 0x3FFFF))
# a text is Japanese where its kana and kanji are at least this share of its letters (tanakh/plamo-translate-desktop's
# design.md, 9: one kana used to be enough, which sent an English text that quotes a Japanese word into English)
JAPANESE_SHARE = 0.1
# what the page is told as a translation goes, besides its text: a chunk begins (its index and the number of them), the
# last characters written are taken back (code points, as Python counts them: Withdrawn's), a cut's mark goes here (why)
CHUNK, WITHDRAWN, CUT = "chunk", "withdrawn", "cut"


def japanese(text):
    """whether a text is Japanese: it has a kana, and its kana and kanji are a tenth of its letters or more (kanji alone
    could be Chinese; a letter is what str.isalpha() says, so the middle dot ・ and the combining marks are none)"""
    kana = kanji = letters = 0
    for char in text:
        if not char.isalpha():
            continue
        letters += 1
        code = ord(char)
        if any(low <= code <= high for low, high in KANA):
            kana += 1
        elif any(low <= code <= high for low, high in KANJI):
            kanji += 1
    return kana > 0 and (kana + kanji) >= JAPANESE_SHARE * letters


def automatic_target(text):
    """the language AUTOMATIC translates a text into: English for a Japanese one, Japanese for any other"""
    return "en" if japanese(text) else FORMED


def page_translation(model, text, target=AUTOMATIC, form=None, alone=False, context=None, glossary=(), **settings):
    """T669: the translation the page asks for (worker.ts's generate()), translate_document()'s as the worker hands it on:
    each text as it is, and the rest as tuples, (CHUNK, index, count) before a chunk, (WITHDRAWN, characters) and (CUT,
    reason). target: a code of pfml.py's LANGUAGES (or easy Japanese), or AUTOMATIC (automatic_target(), the form then
    said only where that is Japanese); form: pfml_pieces()'s; the source's language is the model's to tell. alone: the
    model is on the GPU alone, which has no CPU to draw a step with DRY's penalty (the GPU's sampling has none): the try
    with it before a cut is left out, and what still runs away is cut as it ran (the owner, 2026-11-26).
    T670: context and glossary are pfml_pieces()'s, every chunk's request the same (the page's fields: a text, and
    [term, translation] pairs that src/page/translating.ts's glossaryOf() read; a page's array is unwrapped here,
    engine/proxy.py). settings: generate()'s sampling."""
    glossary = [tuple(plain(pair)) for pair in plain(glossary) or ()]
    if target == AUTOMATIC:
        target = automatic_target(text)
        form = form if target == FORMED else None
    told = []
    pieces = translate_document(model, text, target, form=form, context=context, glossary=glossary, told=lambda index, count, _: told.append((CHUNK, index, count)),
                                penalized=None if alone else PENALIZED, **settings)
    try:
        for piece in pieces:
            yield from told
            told.clear()
            if isinstance(piece, Withdrawn):
                yield WITHDRAWN, piece.characters
            elif isinstance(piece, Cut):
                yield CUT, piece.reason
            else:
                yield piece
        yield from told
    finally:
        pieces.close()
