"""Whole-document translation & sliding-window Document state (re-exports chunker helpers)."""

from __future__ import annotations

import time
from collections.abc import Callable, Generator, Iterable, Iterator, Mapping
from typing import Any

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
    TokenCounter,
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

    model: Any
    count: TokenCounter
    history_most: int
    request: dict[str, Any]
    settings: dict[str, Any]
    penalized: Mapping[str, Any] | None
    pairs: list[tuple[str, str]]
    costs: list[int]
    sums: dict[str, float]
    retries: int
    cut: int
    written: int
    began: float
    first: float | None

    def __init__(
        self,
        model: Any,
        count: TokenCounter,
        history_most: int,
        request: dict[str, Any],
        settings: dict[str, Any],
        penalized: Mapping[str, Any] | None,
    ) -> None:
        self.model, self.count, self.history_most = model, count, history_most
        self.request, self.settings, self.penalized = request, settings, penalized
        self.pairs, self.costs = [], []
        self.sums = {"tokens": 0, "sampled": 0, "prompt_tokens": 0, "seconds": 0.0, "prompt_seconds": 0.0}
        self.retries = self.cut = self.written = 0
        self.began, self.first = time.perf_counter(), None

    def out(self, text: str) -> Generator[str, None, None]:
        if text:
            self.written += len(text)
            if self.first is None:
                self.first = time.perf_counter()
            yield text

    def withdraw(self, start: int) -> Generator[Withdrawn, None, None]:
        """take back what was written after start"""
        if self.written > start:
            yield Withdrawn(self.written - start)
            self.written = start

    def run(
        self,
        source: str,
        penalized: Mapping[str, Any] | None = None,
    ) -> Generator[str, None, tuple[str, str | None, int | None]]:
        """source translated once with the latest history, written as it comes. Returns its translation, why it ran
        away (LOOP, LONG, SHORT; None: it did not), and the characters of it worth keeping where it fell into a loop"""
        request = pfml_tokens(
            self.model.tokenizer,
            source,
            self.request["target"],
            **{k: v for k, v in self.request.items() if k != "target"},
            history=recent(self.pairs, self.costs, self.history_most),
        )
        source_tokens = self.count(source)
        written: list[str] = []
        try:
            for piece in self.model.generate(
                request,
                steps=len(request) + 1 + LONGER * source_tokens + MORE,
                echo=False,
                loops=True,
                **{**self.settings, **(penalized or {})},
            ):
                written.append(piece)
                yield from self.out(piece)
        except ValueError as error:
            glossary = self.request.get("glossary") or ()
            if glossary and "tokens long, but only" in str(error):
                noun = "term" if len(glossary) == 1 else "terms"
                msg = str(error)
                raise ValueError(
                    f"{msg[:-1]} (the glossary has {len(glossary)} {noun})."
                    if msg.endswith(".")
                    else f"{msg} (the glossary has {len(glossary)} {noun})"
                ) from None
            raise
        stats = self.model.stats
        for key in self.sums:
            self.sums[key] += stats.get(key, 0.0) if key == "prompt_seconds" else stats[key]
        tokens = stats["tokens"] - stats["prompt_tokens"]
        if stats["loop"] is not None:
            reason: str | None = LOOP
        elif stats["sampled"] <= tokens:
            reason = LONG
        elif source_tokens >= SHORT_SOURCE and tokens * SHORTER < source_tokens:
            reason = SHORT
        else:
            reason = None
        return "".join(written), reason, stats["loop"]

    def stats(self, chunks: int) -> dict[str, Any]:
        """T669: the stats of the whole document as an answer's are (generate()'s keys, which the page reads): the sums
        over its runs, the speeds of those sums (the tokens drawn over the seconds that drew them, the prompts' over
        theirs), the seconds to its first text, no thought; and chunks, retries and cut"""
        sums = self.sums
        drawing = sums["seconds"] - sums["prompt_seconds"]
        return {
            **sums,
            "tokens_per_second": sums["sampled"] / drawing if drawing > 0 else 0.0,
            "prompt_tokens_per_second": sums["prompt_tokens"] / sums["prompt_seconds"] if sums["prompt_seconds"] > 0 else 0.0,
            "first_token_seconds": self.first - self.began if self.first is not None else 0.0,
            "thought": None,
            "thought_cut": False,
            "chunks": chunks,
            "retries": self.retries,
            "cut": self.cut,
        }

    def remember(self, source: str, translation: str) -> None:
        translation = translation.strip()
        if translation:
            self.pairs.append((source, translation))
            self.costs.append(self.count(source) + self.count(translation) + HISTORY_PAIR)

    def piece(self, index: int, text: str, level: int = 0) -> Generator[str | Withdrawn | Cut, None, None]:
        """text translated (of the chunk index); where it runs away, taken back and translated again in the pieces of
        the first finer way from level (FINER) that cuts it in more than one, or, where none does, cut (last())"""
        start = self.written
        translation, reason, keep = yield from self.run(text)
        if reason is None:
            self.remember(text, translation)
            return
        self.retries += 1
        leading = ""
        pieces: list[tuple[str, str]] = []
        finer = level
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

    def last(
        self,
        index: int,
        text: str,
        start: int,
        reason: str,
        keep: int | None,
    ) -> Generator[str | Withdrawn | Cut, None, None]:
        """text that no finer way cuts, whose translation from start ran away for reason: translated once more with the
        penalized settings where there are, and what still ran away cut after its loop's first time (or kept as far as
        it ran) and marked"""
        if self.penalized is not None:
            yield from self.withdraw(start)
            translation, retry_reason, keep = yield from self.run(text, self.penalized)
            if retry_reason is None:
                self.remember(text, translation)
                return
            reason = retry_reason
        if reason == LOOP and keep is not None:
            yield from self.withdraw(start + keep)
        self.cut += 1
        yield Cut(index, reason, text)


def _finer_retry(text: str, count: TokenCounter) -> tuple[str, list[tuple[str, str]]]:
    return split(text, RETRY_TOKENS, count)


def _finer_sentences(text: str, _count: TokenCounter) -> tuple[str, list[tuple[str, str]]]:
    return sentences_of(text)


FINER: tuple[Callable[[str, TokenCounter], tuple[str, list[tuple[str, str]]]], ...] = (
    _finer_retry,
    _finer_sentences,
)


def translate_document(
    model: Any,
    text: str,
    target: str,
    source: str | None = None,
    form: str | None = None,
    context: str | None = None,
    glossary: Iterable[tuple[str, str]] = (),
    chunk_tokens: int = CHUNK_TOKENS,
    history_tokens: int = HISTORY_TOKENS,
    told: Callable[[int, int, str], Any] | None = None,
    penalized: Mapping[str, Any] | None = PENALIZED,
    **settings: Any,
) -> Generator[str | Withdrawn | Cut, None, None]:
    """Yield the translation of text, piece by piece as it is written."""
    tokenizer = model.tokenizer
    glossary_list = list(glossary) if glossary else []

    def count(said: str) -> int:
        return len(tokenizer.encode(said, literal=True))

    chunk_most, history_most = budgets(count, model.seq_len, context, glossary_list, chunk_tokens, history_tokens)
    leading, chunks = split(text, chunk_most, count)
    document = Document(
        model,
        count,
        history_most,
        {"target": target, "source": source, "form": form, "context": context, "glossary": glossary_list},
        settings,
        penalized,
    )
    try:
        yield from document.out(leading)
        for index, (chunk, separator) in enumerate(chunks):
            if told is not None:
                told(index, len(chunks), chunk)
            yield from document.piece(index, chunk)
            yield from document.out(separator)
    finally:
        model.stats = document.stats(len(chunks))


AUTOMATIC = "auto"
KANA = ((0x3041, 0x30FF), (0x31F0, 0x31FF), (0xFF66, 0xFF9F))
KANJI = ((0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xF900, 0xFAFF), (0x20000, 0x3FFFF))
JAPANESE_SHARE = 0.1
CHUNK, WITHDRAWN, CUT = "chunk", "withdrawn", "cut"


def japanese(text: str) -> bool:
    """whether a text is Japanese: it has a kana, and its kana and kanji are a tenth of its letters or more"""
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


def automatic_target(text: str) -> str:
    """the language AUTOMATIC translates a text into: English for a Japanese one, Japanese for any other"""
    return "en" if japanese(text) else FORMED


def page_translation(
    model: Any,
    text: str,
    target: str = AUTOMATIC,
    form: str | None = None,
    alone: bool = False,
    context: str | None = None,
    glossary: Any = (),
    **settings: Any,
) -> Iterator[Any]:
    """T669: the translation the page asks for (worker.ts's generate()), translate_document()'s as the worker hands it on."""
    glossary_pairs: list[tuple[str, str]] = [tuple(plain(pair)) for pair in plain(glossary) or ()]
    if target == AUTOMATIC:
        target = automatic_target(text)
        form = form if target == FORMED else None
    told: list[tuple[str, int, int]] = []

    def _on_told(index: int, count: int, _chunk: str) -> None:
        told.append((CHUNK, index, count))

    pieces = translate_document(
        model,
        text,
        target,
        form=form,
        context=context,
        glossary=glossary_pairs,
        told=_on_told,
        penalized=None if alone else PENALIZED,
        **settings,
    )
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
