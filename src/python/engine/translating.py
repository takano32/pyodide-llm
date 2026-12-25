# T648.4: a translator of Firefox Translations (engine/translation.py's Translator) as the page's worker has a model:
# generate(prompt, **settings) hands over a piece of text a step, stats says what the last answer took, backend how it
# runs. The worker reads it by the names it reads of a Llama (src/runtime/contracts/python.ts's Answering), and its
# generate() runs it as it runs a Llama's: the page's answer is the prompt translated.
#
#     translation(model, source, target, "en", kernels=path, disable=[...], sentences=cut, shortlist=lex)
#
# model: the bytes of the model's file (engine/marian.py reads it where it is: the weights are views of these bytes).
# source, target: the bytes of the two vocabularies, sentencepiece models (the same bytes for a model of one
# vocabulary), read as the converter reads one (convert.tokenizer: the converter's archive is placed first).
# sentences: a function of the text that gives its sentences, every character of the text in one of them (the page's
# Intl.Segmenter, as Firefox cuts a text: the worker hands it); none, the text is one sentence. The language translated
# into says what goes between two sentences of the translation where the source has no line between them (SPACES).
#
# shortlist: the bytes of the model's binary shortlist (lex.50.50.*.s2t.bin), whose rows alone the output layer then
# has, as Firefox translates (T650: fxtranslate's translations with it, faster); none, the whole vocabulary's.
#
# Every sentence is translated by itself, greedily (with the shortlist where one is given), and a sentence of more
# than PIECES pieces is cut into stretches of PIECES that are translated by themselves (fxtranslate's and Marian's
# max-length-break of 128, less the </s>). The settings of an answer (the temperature, the steps...) are a Llama's and
# are not read: a translation is the greedy search's.
from __future__ import annotations

import codecs
import hashlib
import os
import time
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator
from typing import Any, TypedDict, cast

import numpy as np
from numpy.typing import NDArray

from engine.marian import read_marian, read_shortlist
from engine.proxy import plain
from engine.tokenizer import Tokenizer
from engine.translation import Translator

PIECES: int = 127
# the decoder's bound of a sentence (Translator.steps(): min(2 S + 4, 256)), which the page reads as the context's
STEPS: int = 256

# what goes between two sentences of a translation into a language where the source has no line between them
SPACES: dict[str, str] = {"en": " ", "ja": ""}

MAX_VOCAB_CACHE: int = 8
MAX_SPM_BYTES: int = 64 * 1024 * 1024  # 64 MiB safety cap for SentencePiece model blobs
MAX_PROMPT_CHARS: int = 2_000_000
MAX_SENTENCES: int = 100_000

SentenceSplitter = Callable[[str], Iterable[str]]


class VocabCacheInfo(TypedDict):
    size: int
    maxsize: int
    hits: int
    misses: int


class TranslationStats(TypedDict):
    tokens: int
    seconds: float
    tokens_per_second: float
    sampled: int
    prompt_tokens: int
    prompt_seconds: float
    prompt_tokens_per_second: float
    first_token_seconds: float
    thought: None
    thought_cut: bool


_VOCAB_CACHE: OrderedDict[tuple[int, str], Tokenizer] = OrderedDict()
_VOCAB_CACHE_STATS: dict[str, int] = {"hits": 0, "misses": 0}


def _require_bytes(
    value: object,
    name: str,
    *,
    max_bytes: int | None = None,
    allow_empty: bool = False,
) -> bytes:
    unwrapped = plain(value)
    if isinstance(unwrapped, (bytes, bytearray)):
        raw = bytes(unwrapped)
    elif isinstance(unwrapped, memoryview):
        raw = unwrapped.tobytes()
    else:
        raise TypeError(
            f"{name} must be bytes-like (bytes, bytearray, memoryview), got {type(unwrapped).__name__}"
        )
    if not allow_empty and len(raw) == 0:
        raise ValueError(f"{name} must not be empty")
    if max_bytes is not None and len(raw) > max_bytes:
        raise ValueError(f"{name} size ({len(raw)} bytes) exceeds limit ({max_bytes} bytes)")
    return raw


def _require_buffer(value: object, name: str) -> Any:
    unwrapped = plain(value)
    if isinstance(unwrapped, (bytes, bytearray, memoryview)):
        raw_view = cast("bytes | bytearray | memoryview[Any]", unwrapped)
        if len(raw_view) == 0:
            raise ValueError(f"{name} must not be empty")
        return raw_view
    if isinstance(unwrapped, np.ndarray):
        arr = cast(NDArray[Any], unwrapped)
        if arr.nbytes == 0:
            raise ValueError(f"{name} must not be empty")
        return arr
    raise TypeError(
        f"{name} must be a byte buffer (bytes, bytearray, memoryview, ndarray), got {type(unwrapped).__name__}"
    )


def _require_prompt(text: object, name: str = "prompt") -> str:
    if not isinstance(text, str):
        raise TypeError(f"{name} must be a str, got {type(text).__name__}")
    if len(text) > MAX_PROMPT_CHARS:
        raise ValueError(f"{name} length ({len(text)}) exceeds MAX_PROMPT_CHARS ({MAX_PROMPT_CHARS})")
    return text


def clear_vocabulary_cache() -> None:
    """T1379: Evict all cached translation SentencePiece Tokenizer instances."""
    _VOCAB_CACHE.clear()
    _VOCAB_CACHE_STATS["hits"] = 0
    _VOCAB_CACHE_STATS["misses"] = 0


def vocabulary_cache_info() -> VocabCacheInfo:
    """T1379: Return current SentencePiece vocabulary cache size, capacity, hits, and misses."""
    return {
        "size": len(_VOCAB_CACHE),
        "maxsize": MAX_VOCAB_CACHE,
        "hits": _VOCAB_CACHE_STATS["hits"],
        "misses": _VOCAB_CACHE_STATS["misses"],
    }


def vocabulary(spm: bytes | bytearray | memoryview) -> Tokenizer:
    """The engine's Tokenizer of a sentencepiece model's bytes, cached by content digest (T1379)."""
    import convert.tokenizer as _conv_tok

    raw = _require_bytes(spm, "spm", max_bytes=MAX_SPM_BYTES, allow_empty=False)
    key = (len(raw), hashlib.sha256(raw).hexdigest())
    cached = _VOCAB_CACHE.get(key)
    if cached is not None:
        _VOCAB_CACHE.move_to_end(key)
        _VOCAB_CACHE_STATS["hits"] += 1
        return cached

    _VOCAB_CACHE_STATS["misses"] += 1
    conv_tok: Any = _conv_tok
    pieces = list(conv_tok.sentencepiece_pieces(raw))
    if not pieces:
        raise ValueError("SentencePiece vocabulary contains no pieces")
    options: dict[str, Any] = dict(conv_tok.sentencepiece_options(raw))
    kind = options.pop("tokenizer_kind", None)
    if not isinstance(kind, str) or not kind:
        raise ValueError("SentencePiece vocabulary is missing tokenizer_kind")
    data = conv_tok.tokenizer_bin(pieces, len(pieces), charsmap=conv_tok.sentencepiece_charsmap(raw))
    tok = Tokenizer(data, len(pieces), kind=kind, **options)
    if MAX_VOCAB_CACHE > 0:
        _VOCAB_CACHE[key] = tok
        while len(_VOCAB_CACHE) > MAX_VOCAB_CACHE:
            _VOCAB_CACHE.popitem(last=False)
    return tok


def whole(text: str) -> list[str]:
    """The sentences of a text where nothing cuts them: the text."""
    return [_require_prompt(text, "text")]


def translation(
    model: bytes | bytearray | memoryview | NDArray[Any],
    source: bytes | bytearray | memoryview,
    target: bytes | bytearray | memoryview,
    language: str,
    kernels: str | os.PathLike[str] | None = None,
    disable: Iterable[str] | None = (),
    sentences: SentenceSplitter | None = None,
    shortlist: bytes | bytearray | memoryview | NDArray[Any] | None = None,
) -> Translation:
    """The Translation of a model's bytes and its vocabularies' (the worker's way in: the head of this file), into
    language (its BCP 47 code: SPACES says what sets its sentences apart).
    kernels: the path of the SIMD kernels (engine/kernels.py), whose affine_q8 then does every affine, unless disable
    (?without=) names "kernels"; else NumPy does (T648.3: the same numbers). shortlist: the bytes of the model's
    shortlist, or none (T650)."""
    from engine.kernels import load_kernels

    if not isinstance(cast(object, language), str):
        raise TypeError(f"language must be a str, got {type(language).__name__}")
    if language not in SPACES:
        raise ValueError(f"No translation into {language!r} is known here (the page knows {', '.join(SPACES)}).")
    if sentences is not None and not callable(sentences):
        raise TypeError(f"sentences must be callable or None, got {type(sentences).__name__}")
    if kernels is not None and not isinstance(cast(object, kernels), (str, os.PathLike)):
        raise TypeError(f"kernels must be a path or None, got {type(kernels).__name__}")

    raw_disable = plain(disable)
    if raw_disable is None:
        disable_list: list[str] = []
    elif isinstance(raw_disable, (str, bytes, bytearray)) or not isinstance(raw_disable, Iterable):
        raise TypeError(f"disable must be an iterable of strings, got {type(raw_disable).__name__}")
    else:
        disable_list = []
        for idx, item in enumerate(cast(Iterable[Any], raw_disable)):
            if not isinstance(item, str):
                raise TypeError(f"disable[{idx}] must be a str, got {type(item).__name__}")
            disable_list.append(item)

    model_buf = _require_buffer(model, "model")
    source_bytes = _require_bytes(source, "source", max_bytes=MAX_SPM_BYTES, allow_empty=False)
    target_bytes = _require_bytes(target, "target", max_bytes=MAX_SPM_BYTES, allow_empty=False)
    shortlist_buf = _require_buffer(shortlist, "shortlist") if shortlist is not None else None

    found = load_kernels(os.fspath(kernels)) if kernels and "kernels" not in disable_list else None
    source_vocabulary = vocabulary(source_bytes)
    target_vocabulary = source_vocabulary if target_bytes == source_bytes else vocabulary(target_bytes)
    lex = read_shortlist(shortlist_buf) if shortlist_buf is not None else None
    translator = Translator(read_marian(model_buf), source_vocabulary, target_vocabulary, kernels=found, shortlist=lex)
    backend = ("int8, SIMD kernels" if found else "int8, NumPy") + (", shortlist" if lex is not None else "")
    return Translation(translator, backend, sentences, SPACES[language])


class Translation:
    """A Translator that answers a prompt with its translation, a piece of text a step. backend: the words of how it
    runs, for the page's status line."""

    def __init__(
        self,
        translator: Translator,
        backend: str,
        sentences: SentenceSplitter | None = None,
        space: str = " ",
    ) -> None:
        if cast(object, translator) is None:
            raise TypeError("translator must not be None")
        for attr in ("source", "eos", "context", "steps", "piece"):
            if not hasattr(translator, attr):
                raise TypeError(f"translator is missing required attribute {attr!r}")
        if not isinstance(cast(object, backend), str):
            raise TypeError(f"backend must be a str, got {type(backend).__name__}")
        if not backend.strip():
            raise ValueError("backend must be a non-empty string")
        if sentences is not None and not callable(sentences):
            raise TypeError(f"sentences must be callable or None, got {type(sentences).__name__}")
        if not isinstance(cast(object, space), str):
            raise TypeError(f"space must be a str, got {type(space).__name__}")

        self.translator: Translator = translator
        self.backend: str = backend
        self.seq_len: int = STEPS
        self.sentences: SentenceSplitter = sentences or whole
        self.space: str = space
        self.stats: TranslationStats | dict[str, Any] = {}
        self._run: object | None = None

    def stretches(self, text: str) -> list[list[int]]:
        """The source's ids of a sentence: each stretch of at most PIECES pieces, with its </s>."""
        validated = _require_prompt(text, "text")
        tr: Any = self.translator
        pieces: list[int] = [int(x) for x in tr.source.encode(validated)]
        eos = int(tr.eos[0])
        return [[*pieces[at : at + PIECES], eos] for at in range(0, len(pieces), PIECES)]

    def generate(self, prompt: str, **settings: Any) -> Iterator[str]:
        """The translation of prompt, a piece of text a step of the decoder (and the space or the lines between two
        sentences). What it took is left in stats once the generator is closed, by the names of a Llama's."""
        validated = _require_prompt(prompt, "prompt")
        return self._generate_iter(validated)

    def _generate_iter(self, prompt: str) -> Iterator[str]:
        run = self._run = object()
        translator: Any = self.translator
        eos = int(translator.eos[1])
        start = time.perf_counter()
        source_tokens = written = steps = 0
        encoding = 0.0
        first: float | None = None
        began = False  # something was written: what follows is set apart from it
        lines = 0  # the lines of the source between the last sentence written and the next
        try:
            raw_sentences = plain(self.sentences(prompt))
            if isinstance(raw_sentences, (str, bytes, bytearray)) or not isinstance(raw_sentences, Iterable):
                raise TypeError(
                    f"sentences(prompt) must return an iterable of strings, got {type(raw_sentences).__name__}"
                )
            sentence_count = 0
            for sentence in cast(Iterable[Any], raw_sentences):
                sentence_count += 1
                if sentence_count > MAX_SENTENCES:
                    raise ValueError(f"sentences(prompt) exceeded MAX_SENTENCES ({MAX_SENTENCES})")
                if not isinstance(sentence, str):
                    raise TypeError(
                        f"sentences(prompt) yielded non-str segment {type(sentence).__name__}"
                    )
                core = sentence.strip()
                lines += sentence[: len(sentence) - len(sentence.lstrip())].count("\n")
                for ids in self.stretches(core) if core else []:
                    # (between two sentences the source's lines, or the target's space where it has none)
                    gap = ("\n" * lines or self.space) if began else ""
                    lines = 0
                    source_tokens += len(ids)
                    encoded = time.perf_counter()
                    context = translator.context(ids)
                    encoding += max(0.0, time.perf_counter() - encoded)
                    utf8 = codecs.getincrementaldecoder("utf-8")("replace")
                    leading = True  # the stretch's first spaces are not written (Translator.text())
                    stretch_steps = 0
                    for logits in translator.steps(ids, context=context):
                        stretch_steps += 1
                        if stretch_steps > STEPS:
                            raise ValueError(f"Decoder exceeded maximum step bound ({STEPS})")
                        logits_arr = np.asarray(logits)
                        if logits_arr.size == 0:
                            raise ValueError("Decoder produced empty logits")
                        if np.issubdtype(logits_arr.dtype, np.floating) and np.any(np.isnan(logits_arr)):
                            raise ValueError("Decoder produced NaN logits")
                        steps += 1
                        token = int(logits_arr.argmax())  # (the first of equal largest)
                        if token == eos:
                            break
                        written += 1
                        text = utf8.decode(translator.piece(token))
                        if leading:
                            text = text.lstrip()
                            leading = not text
                        if text:
                            text, gap, began = gap + text, "", True
                            first = first if first is not None else time.perf_counter()
                            yield text
                    text = utf8.decode(b"", final=True)
                    if text:
                        yield text
                if core:
                    lines = sentence[len(sentence.rstrip()) :].count("\n")
        finally:
            if run is self._run:
                now = time.perf_counter()
                elapsed = max(0.0, now - start)
                decoding = max(0.0, elapsed - encoding)
                self.stats = {
                    "tokens": source_tokens + written,
                    "seconds": elapsed,
                    "tokens_per_second": steps / decoding if decoding > 0 else 0.0,
                    "sampled": steps,
                    "prompt_tokens": source_tokens,
                    "prompt_seconds": encoding,
                    "prompt_tokens_per_second": source_tokens / encoding if encoding > 0 else 0.0,
                    "first_token_seconds": max(0.0, first - start) if first is not None else 0.0,
                    "thought": None,
                    "thought_cut": False,
                }


__all__ = [
    "MAX_PROMPT_CHARS",
    "MAX_SENTENCES",
    "MAX_SPM_BYTES",
    "MAX_VOCAB_CACHE",
    "PIECES",
    "SPACES",
    "STEPS",
    "SentenceSplitter",
    "Translation",
    "TranslationStats",
    "VocabCacheInfo",
    "clear_vocabulary_cache",
    "translation",
    "vocabulary",
    "vocabulary_cache_info",
    "whole",
]
