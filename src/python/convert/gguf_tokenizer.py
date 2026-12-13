# convert/gguf_tokenizer.py (T774, T1535): GGUF tokenizer extraction split from convert/gguf.py.
# GGUF as a source (T74): the header's metadata and tensor table shown as a safetensors-like header, what llama.cpp
# wrote differently put back, and the checks against the original's config.json. What a family's GGUF is called, says
# and holds otherwise than another's is the family's (convert/families/, T359), looked up by general.architecture.
from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any, TypeGuard

from convert.tokenizer import UNMATCHABLE, tokenizer_bin

# A GGUF file holds what config.json, tokenizer.json and model.safetensors hold, in one. What is read of it is what the
# families of convert/families/ that name a GGUF architecture need (FAMILIES, by their gguf), in the types of
# convert/readers.py's SOURCES; tests/eval/gguf_check.py is the separate reference this is held to.

Piece = tuple[str, float, bool]
KindLookup = Callable[[int], int]
VocabResult = tuple[list[Piece], dict[str, Any], bool]
VocabReader = Callable[[Mapping[str, Any], Sequence[str], KindLookup], VocabResult | None]

GGUF_PRETOKENIZERS: dict[str, str] = {
    "gpt-2": "gpt2",
    "gpt2": "gpt2",
    "smollm": "gpt2-digits",
    "qwen2": "qwen",
    "llama-bpe": "llama3",
    "qwen35": "qwen35",
    "granite-docling": "gpt2",
    "minicpm5": "minicpm5",
    "lfm2": "llama3",
    "smaug-bpe": "llama3",
    "deepseek-r1-qwen": "qwen",
    "spark2_5": "spark2_5",
    "tekken": "tekken",
    "gpt-4o": "gpt4o",
    "kanana2": "gpt4o",
}

GGUF_NFC: tuple[str, ...] = ("qwen2", "qwen35", "deepseek-r1-qwen")

GGUF_IGNORE_MERGES: tuple[str, ...] = ("llama-bpe", "smaug-bpe", "tekken", "kanana2")

NORMAL: int = 1
UNKNOWN: int = 2
CONTROL: int = 3
USER_DEFINED: int = 4
UNUSED: int = 5
BYTE: int = 6


def _is_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_positive_int(value: Any) -> bool:
    return _is_int(value) and value > 0


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _require_metadata(metadata: Any) -> Mapping[str, Any]:
    if not isinstance(metadata, Mapping):
        raise ValueError(f"GGUF tokenizer metadata must be a mapping (got {type(metadata).__name__}).")
    return metadata


def gguf_tokenizer(
    metadata: Mapping[str, Any],
    vocab_size: int,
) -> tuple[bytes, dict[str, Any], dict[str, Any], list[str], list[str]]:
    """tokenizer.bin, the engine's options, the tokenizer_config and the special tokens of a GGUF's vocabulary, of the
    kinds of GGUF_VOCABULARIES (tokenizer.ggml.model: a byte-level BPE one, gpt2, or a sentencepiece BPE one, llama)."""
    meta = _require_metadata(metadata)
    if not _is_positive_int(vocab_size):
        raise ValueError(f"GGUF tokenizer vocab_size must be a positive integer (got {vocab_size!r}).")
    model = meta.get("tokenizer.ggml.model")
    raw_tokens = meta.get("tokenizer.ggml.tokens", [])
    if not isinstance(raw_tokens, (list, tuple)) or not all(isinstance(t, str) for t in raw_tokens):
        raise ValueError("GGUF tokenizer.ggml.tokens must be a list of strings.")
    raw_kinds = meta.get("tokenizer.ggml.token_type", [])
    if raw_kinds is None:
        raw_kinds = []
    if not isinstance(raw_kinds, (list, tuple)) or not all(_is_int(k) for k in raw_kinds):
        raise ValueError("GGUF tokenizer.ggml.token_type must be a list of integers.")
    tokens: Sequence[str] = raw_tokens
    kinds: Sequence[int] = raw_kinds
    if kinds and len(kinds) != len(tokens):
        raise ValueError(
            f"GGUF tokenizer.ggml.token_type length ({len(kinds)}) does not match tokens ({len(tokens)})."
        )
    raw_scores = meta.get("tokenizer.ggml.scores")
    if isinstance(raw_scores, (list, tuple)) and raw_scores and len(raw_scores) != len(tokens):
        raise ValueError(
            f"GGUF tokenizer.ggml.scores length ({len(raw_scores)}) does not match tokens ({len(tokens)})."
        )

    def kind(token_id: int) -> int:
        return kinds[token_id] if 0 <= token_id < len(kinds) else NORMAL

    read = GGUF_VOCABULARIES.get(model) if isinstance(model, str) else None
    found = read(meta, tokens, kind) if read is not None else None
    if not found:
        raise ValueError(f"This GGUF has a {model} vocabulary: only byte-level BPE ones (gpt2) are supported.")
    pieces, options, spaces = found

    def special(key: str) -> str:
        raw_id = meta.get(key)
        if _is_int(raw_id) and 0 <= raw_id < len(tokens):
            return tokens[raw_id]
        return ""

    chat_template = meta.get("tokenizer.chat_template")
    if chat_template is not None and not isinstance(chat_template, str):
        raise ValueError(f"GGUF tokenizer.chat_template must be a string or None (got {type(chat_template).__name__}).")
    config: dict[str, Any] = {
        "chat_template": chat_template,
        "bos_token": special("tokenizer.ggml.bos_token_id"),
        "eos_token": special("tokenizer.ggml.eos_token_id"),
    }
    # the added tokens tokenizer.json does not call special are llama.cpp's user-defined ones (type 4). (A
    # sentencepiece model has none to add: its user-defined pieces are matchable, as its own file's are)
    controls = [text for token_id, text in enumerate(tokens) if token_id < len(kinds) and kinds[token_id] == CONTROL]
    added = [text for token_id, text in enumerate(tokens) if token_id < len(kinds) and kinds[token_id] == USER_DEFINED]
    return tokenizer_bin(pieces, vocab_size, spaces=spaces), options, config, controls, [] if spaces else added


def gguf_bytebpe(
    metadata: Mapping[str, Any],
    tokens: Sequence[str],
    kind: KindLookup,
) -> VocabResult:
    """(the pieces, the engine's options, False: a space is no U+2581) of a GGUF's byte-level BPE vocabulary, split as
    its tokenizer.ggml.pre says: one of GGUF_PRETOKENIZERS, or it is refused. T505.3: and so is one that does not say
    (the owner, 2026-10-13): llama.cpp reads such a file as "default", which splits as no model of these does (the
    GGUF of a Llama 3 or a Qwen made before the key was there would be split as a GPT-2's, and answer badly without a
    word)."""
    meta = _require_metadata(metadata)
    if not isinstance(tokens, (list, tuple)) or not all(isinstance(t, str) for t in tokens):
        raise ValueError("GGUF tokenizer.ggml.tokens must be a list of strings.")
    if not callable(kind):
        raise ValueError("GGUF token kind lookup must be callable.")
    pre = meta.get("tokenizer.ggml.pre", "default")
    if not isinstance(pre, str) or pre not in GGUF_PRETOKENIZERS:
        raise ValueError(f"This GGUF splits text as {pre}, which the engine does not know.")
    raw_merges = meta.get("tokenizer.ggml.merges", [])
    if raw_merges is None:
        raw_merges = []
    if not isinstance(raw_merges, (list, tuple)):
        raise ValueError("GGUF tokenizer.ggml.merges must be a list of strings.")
    ranks: dict[str, float] = {}
    for rank, merge in enumerate(raw_merges):
        if not isinstance(merge, str):
            raise ValueError(f"GGUF merge entry at index {rank} must be a string (got {type(merge).__name__}).")
        parts = merge.split(" ")
        if len(parts) != 2 or not parts[0] or not parts[1]:
            raise ValueError(f"GGUF merge entry at index {rank} is malformed: {merge!r}.")
        left, right = parts
        ranks.setdefault(left + right, -float(rank))
    # what tokenizer.json calls special: llama.cpp's control tokens (type 3). Its padding up to the vocabulary's size
    # ([PAD151665] ..., type 5, unused) is text no piece of tokenizer.json has: empty, as the safetensors path pads (T143)
    pieces: list[Piece] = [
        ("" if kind(token_id) == UNUSED else text, ranks.get(text, UNMATCHABLE), text in ranks and kind(token_id) != CONTROL)
        for token_id, text in enumerate(tokens)
    ]
    # Qwen's tokenizer.json normalizes to NFC, which a GGUF does not say: the page's safetensors path does it
    options: dict[str, Any] = {
        "tokenizer_kind": "bytebpe",
        "nfkc": False,
        "nfc": pre in GGUF_NFC,
        "pretokenizer": GGUF_PRETOKENIZERS[pre],
        "ignore_merges": pre in GGUF_IGNORE_MERGES,
    }
    return pieces, options, False


def sentencepiece_bpe(metadata: Mapping[str, Any]) -> bool:
    """T505.2: whether a GGUF's sentencepiece vocabulary (tokenizer.ggml.model "llama") is one the engine reads as
    llama2.c's BPE (merge the pair whose piece scores highest), which is how llama.cpp reads every such vocabulary.
    The GGUF does not say what the model was: a sentencepiece BPE model scores a piece by minus the number of its
    merge, so its normal pieces' scores are whole numbers and nearly all different (a Mistral 7B's 31,741: 31,727
    different ones). A Unigram model's are logarithms, and merged as a BPE's would be another tokenizer; a vocabulary
    converted from a tokenizer.json has no scores at all (TheBloke's TinyLlama: every score 0; llm-jp's: -1000), and
    its merges are anyone's guess. Those are left refused, and so is one that puts no space before the text
    (add_space_prefix false: the engine's sentencepiece reading always does)."""
    if not isinstance(metadata, Mapping):
        return False
    tokens = metadata.get("tokenizer.ggml.tokens", [])
    kinds = metadata.get("tokenizer.ggml.token_type", [])
    scores = metadata.get("tokenizer.ggml.scores", [])
    if not (
        isinstance(tokens, (list, tuple))
        and isinstance(kinds, (list, tuple))
        and isinstance(scores, (list, tuple))
    ):
        return False
    if not kinds and tokens:
        kinds = [NORMAL] * len(tokens)
    if not (len(tokens) == len(kinds) == len(scores)) or metadata.get("tokenizer.ggml.add_space_prefix", True) is not True:
        return False
    # T505.3: a vocabulary that comes with its normalizer (sentencepiece's precompiled_charsmap) normalizes otherwise
    # than by identity, and nothing here reads that map from a GGUF
    if metadata.get("tokenizer.ggml.precompiled_charsmap"):
        return False
    normal = [score for score, k in zip(scores, kinds, strict=False) if _is_int(k) and k == NORMAL]
    if not normal or not all(_is_finite_number(score) for score in normal):
        return False
    normal_floats = [float(score) for score in normal]
    return all(score.is_integer() for score in normal_floats) and 2 * len(set(normal_floats)) > len(normal_floats)


def gguf_sentencepiece(
    metadata: Mapping[str, Any],
    tokens: Sequence[str],
    kind: KindLookup,
) -> VocabResult | None:
    """(the pieces, the engine's options, True: a space is written U+2581) of a GGUF's sentencepiece BPE vocabulary
    (None for one that sentencepiece_bpe() does not take for one), which holds the model's pieces, scores and types as
    they are: the same tokenizer.bin as the model's own file gives (convert/tokenizer.py's sentencepiece_pieces() and
    sentencepiece_options()). What a GGUF does not hold is the
    model's normalizer (its precompiled_charsmap): identity, as llama.cpp reads it and as a Llama's and a Mistral's
    is. collapse and unknown: sentencepiece_options()'s, from llama.cpp's key and from the types of the pieces.
    The dummy prefix stands before the first text alone, as for a model whose tokenizer_config.json says nothing else
    (T308's "prefixed", which a GGUF cannot say). llama.cpp puts it before the text after every special token too;
    that was held to two real files: a Mistral 7B v0.2's ids are the original's either way, and a v0.3's (whose
    [INST] is a token) are the original tokenizer's of the same text without it and not with it (a space twice)."""
    if not sentencepiece_bpe(metadata):
        return None
    if not isinstance(tokens, (list, tuple)) or not all(isinstance(t, str) for t in tokens):
        raise ValueError("GGUF tokenizer.ggml.tokens must be a list of strings.")
    if not callable(kind):
        raise ValueError("GGUF token kind lookup must be callable.")
    scores = metadata["tokenizer.ggml.scores"]
    if len(scores) != len(tokens):
        raise ValueError(f"GGUF tokenizer.ggml.scores length ({len(scores)}) does not match tokens ({len(tokens)}).")
    pieces: list[Piece] = []
    for token_id, text in enumerate(tokens):
        raw_score = scores[token_id]
        if not _is_finite_number(raw_score):
            raise ValueError(f"GGUF tokenizer.ggml.scores[{token_id}] is not a finite number: {raw_score!r}.")
        pieces.append((text, float(raw_score), kind(token_id) in (NORMAL, USER_DEFINED)))
    types = [kind(token_id) for token_id in range(len(tokens))]
    unknown = types.index(UNKNOWN) if UNKNOWN in types and BYTE not in types else None
    options: dict[str, Any] = {
        "tokenizer_kind": "bpe",
        **({"collapse": True} if metadata.get("tokenizer.ggml.remove_extra_whitespaces") is True else {}),
        **({"unknown": unknown} if unknown is not None else {}),
    }
    return pieces, options, True


GGUF_VOCABULARIES: dict[str, VocabReader] = {"gpt2": gguf_bytebpe, "llama": gguf_sentencepiece}
