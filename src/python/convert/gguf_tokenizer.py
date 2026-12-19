# convert/gguf_tokenizer.py (T774, T1535): GGUF tokenizer extraction split from convert/gguf.py.
# GGUF as a source (T74): the header's metadata and tensor table shown as a safetensors-like header, what llama.cpp
# wrote differently put back, and the checks against the original's config.json. What a family's GGUF is called, says
# and holds otherwise than another's is the family's (convert/families/, T359), looked up by general.architecture.
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any, cast

from convert._shared_helpers import (
    is_finite_number as _is_finite_number,
)
from convert._shared_helpers import (
    is_int as _is_int,
)
from convert._shared_helpers import (
    is_positive_int as _is_positive_int,
)
from convert.tokenizer import UNMATCHABLE, tokenizer_bin

# A GGUF file holds what config.json, tokenizer.json and model.safetensors hold, in one. What is read of it is what the
# families of convert/families/ that name a GGUF architecture need (FAMILIES, by their gguf), in the types of
# convert/readers.py's SOURCES; tests/eval/gguf_check.py is the separate reference this is held to.

Piece = tuple[str, float, bool]
KindLookup = Callable[[int], int]
VocabResult = tuple[list[Piece], dict[str, Any], bool]
VocabReader = Callable[[Mapping[str, Any], Sequence[str], KindLookup], VocabResult | None]

GGUF_PRETOKENIZERS: dict[str, str] = {
    # GPT-2 family (llama.cpp LLAMA_VOCAB_PRE_TYPE_GPT2 / MPT / OLMO / JAIS / TRILLION / GRANITE_DOCLING)
    "gpt-2": "gpt2",
    "gpt2": "gpt2",
    "phi-2": "gpt2",
    "mpt": "gpt2",
    "olmo": "gpt2",
    "jais": "gpt2",
    "trillion": "gpt2",
    "granite": "gpt2",
    "granite-docling": "gpt2",
    "exaone4": "gpt2",
    "jina-es": "gpt2",
    "jina-de": "gpt2",
    "jina-v1-en": "gpt2",
    "jina-v2-es": "gpt2",
    "jina-v2-de": "gpt2",
    "jina-v2-code": "gpt2",
    "gigachat": "gpt2",
    "a.x-4.0": "gpt2",
    "mellum": "gpt2",
    "modern-bert": "gpt2",
    "roberta-bpe": "gpt2",
    # GPT-2 with individual digits (LLAMA_VOCAB_PRE_TYPE_SMOLLM / STARCODER / REFACT / COMMAND_R / CODESHELL / EXAONE)
    "smollm": "gpt2-digits",
    "starcoder": "gpt2-digits",
    "refact": "gpt2-digits",
    "command-r": "gpt2-digits",
    "codeshell": "gpt2-digits",
    "exaone": "gpt2-digits",
    "minerva-7b": "gpt2-digits",
    "mellum2": "gpt2-digits",
    # Qwen2 / StableLM2 / Hunyuan / Grok-2 family
    "qwen2": "qwen",
    "deepseek-r1-qwen": "qwen",
    "baichuan": "qwen",
    "stablelm2": "qwen",
    "hunyuan": "qwen",
    "kormo": "qwen",
    "f2llmv2": "qwen",
    "domyn-edge": "qwen",
    "megrez": "qwen",
    "solar-open": "qwen",
    "grok-2": "qwen",
    # Qwen3.5 / Qwen4 family
    "qwen35": "qwen35",
    "qwen4": "qwen35",
    # Llama 3 / ChatGLM4 / DBRX / LFM / Falcon3 family
    "llama-bpe": "llama3",
    "llama3": "llama3",
    "llama-v3": "llama3",
    "falcon3": "llama3",
    "falcon-h1": "llama3",
    "midm-2.0": "llama3",
    "jina-v5-nano": "llama3",
    "lfm2": "llama3",
    "lfm3": "llama3",
    "smaug-bpe": "llama3",
    "dbrx": "llama3",
    "chatglm-bpe": "llama3",
    "glm4": "llama3",
    "glm5": "llama3",
    # DeepSeek families
    "deepseek-llm": "deepseek-llm",
    "deepseek-coder": "deepseek-coder",
    "deepseek-v3": "deepseek-v3",
    "deepseek3": "deepseek-v3",
    "hunyuan-dense": "deepseek-v3",
    "joyai-llm": "deepseek-v3",
    "hy_v4": "deepseek-v3",
    # MiniCPM5 / Spark-X2.5
    "minicpm5": "minicpm5",
    "spark2_5": "spark2_5",
    # Tekken / Pixtral / Nemotron
    "tekken": "tekken",
    "pixtral": "tekken",
    "nemotron": "tekken",
    "nemotron-3.5-embed": "tekken",
    # GPT-4o / o200k family
    "gpt-4o": "gpt4o",
    "kanana2": "gpt4o",
    "llama4": "gpt4o",
    "talkie": "gpt4o",
    "inkling2": "gpt4o",
    "minimax-m2": "gpt4o",
    # Standalone llama.cpp pre-tokenizer patterns (T3077)
    "falcon": "falcon",
    "bloom": "bloom",
    "poro-chat": "bloom",
    "gpt3-finnish": "bloom",
    "viking": "viking",
    "superbpe": "superbpe",
    "bailingmoe": "bailingmoe",
    "bailingmoe2": "bailingmoe",
    "llada-moe": "bailingmoe",
    "seed-coder": "seed-coder",
    "kimi-k2": "kimi-k2",
    "chameleon": "chameleon",
}

GGUF_NFC: tuple[str, ...] = ("qwen2", "qwen35", "qwen4", "deepseek-r1-qwen", "baichuan")

GGUF_IGNORE_MERGES: tuple[str, ...] = (
    "llama-bpe",
    "llama3",
    "llama-v3",
    "falcon3",
    "falcon-h1",
    "midm-2.0",
    "jina-v5-nano",
    "smaug-bpe",
    "glm4",
    "glm5",
    "qwen4",
    "tekken",
    "pixtral",
    "nemotron",
    "nemotron-3.5-embed",
    "kanana2",
    "inkling2",
)

NORMAL: int = 1
UNKNOWN: int = 2
CONTROL: int = 3
USER_DEFINED: int = 4
UNUSED: int = 5
BYTE: int = 6
UNIGRAM_MODELS: frozenset[str] = frozenset({"t5", "ugm"})
WORDPIECE_MODELS: frozenset[str] = frozenset({"bert", "wpm"})
RWKV_MODELS: frozenset[str] = frozenset({"rwkv"})
PLAMO2_MODELS: frozenset[str] = frozenset({"plamo2"})


def _require_metadata(metadata: Any) -> Mapping[str, Any]:
    if not isinstance(metadata, Mapping):
        raise ValueError(f"GGUF tokenizer metadata must be a mapping (got {type(metadata).__name__}).")
    return cast(Mapping[str, Any], metadata)


def _as_seq(value: object) -> Sequence[Any] | None:
    if isinstance(value, (list, tuple)):
        return cast(Sequence[Any], value)
    return None


def gguf_tokenizer(
    metadata: Mapping[str, Any],
    vocab_size: int,
) -> tuple[bytes, dict[str, Any], dict[str, Any], list[str], list[str]]:
    """tokenizer.bin, the engine's options, the tokenizer_config and the special tokens of a GGUF's vocabulary, of the
    kinds of GGUF_VOCABULARIES (tokenizer.ggml.model: byte-level BPE gpt2, SentencePiece BPE llama, Unigram t5/ugm,
    WordPiece bert/wpm, RWKV Trie rwkv, or PLaMo2 Byte-Trie plamo2)."""
    meta = _require_metadata(metadata)
    if not _is_positive_int(vocab_size):
        raise ValueError(f"GGUF tokenizer vocab_size must be a positive integer (got {vocab_size!r}).")
    model = meta.get("tokenizer.ggml.model")
    raw_tokens = _as_seq(meta.get("tokenizer.ggml.tokens", []))
    if raw_tokens is None or not all(isinstance(t, str) for t in raw_tokens):
        raise ValueError("GGUF tokenizer.ggml.tokens must be a list of strings.")
    raw_kinds_val: object = meta.get("tokenizer.ggml.token_type", [])
    if raw_kinds_val is None:
        raw_kinds_val = cast(list[Any], [])
    raw_kinds = _as_seq(raw_kinds_val)
    if raw_kinds is None or not all(_is_int(k) for k in raw_kinds):
        raise ValueError("GGUF tokenizer.ggml.token_type must be a list of integers.")
    tokens: Sequence[str] = cast(Sequence[str], raw_tokens)
    kinds: Sequence[int] = cast(Sequence[int], raw_kinds)
    if kinds and len(kinds) != len(tokens):
        raise ValueError(
            f"GGUF tokenizer.ggml.token_type length ({len(kinds)}) does not match tokens ({len(tokens)})."
        )
    raw_scores = _as_seq(meta.get("tokenizer.ggml.scores"))
    if raw_scores is not None and raw_scores and len(raw_scores) != len(tokens):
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
    if isinstance(model, str) and model in UNIGRAM_MODELS:
        config["unk_token"] = special("tokenizer.ggml.unknown_token_id")
        config["pad_token"] = special("tokenizer.ggml.padding_token_id")
    elif isinstance(model, str) and model in WORDPIECE_MODELS:
        cls_tok = special("tokenizer.ggml.cls_token_id")
        sep_tok = special("tokenizer.ggml.sep_token_id")
        bos_tok = config["bos_token"] or cls_tok
        eos_tok = config["eos_token"] or sep_tok
        config["bos_token"] = bos_tok
        config["eos_token"] = eos_tok
        config["cls_token"] = cls_tok or bos_tok
        config["sep_token"] = sep_tok or eos_tok
        config["unk_token"] = special("tokenizer.ggml.unknown_token_id")
        config["pad_token"] = special("tokenizer.ggml.padding_token_id")
        config["mask_token"] = special("tokenizer.ggml.mask_token_id")
    elif isinstance(model, str) and model in (RWKV_MODELS | PLAMO2_MODELS):
        config["unk_token"] = special("tokenizer.ggml.unknown_token_id")
        config["pad_token"] = special("tokenizer.ggml.padding_token_id")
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
    if not isinstance(tokens, (list, tuple)) or not all(isinstance(cast(object, t), str) for t in tokens):
        raise ValueError("GGUF tokenizer.ggml.tokens must be a list of strings.")
    if not callable(kind):
        raise ValueError("GGUF token kind lookup must be callable.")
    pre = meta.get("tokenizer.ggml.pre", "default")
    if not isinstance(pre, str) or pre not in GGUF_PRETOKENIZERS:
        raise ValueError(f"This GGUF splits text as {pre}, which the engine does not know.")
    raw_merges_val: object = meta.get("tokenizer.ggml.merges", [])
    if raw_merges_val is None:
        raw_merges_val = cast(list[Any], [])
    raw_merges = _as_seq(raw_merges_val)
    if raw_merges is None:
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
    if not isinstance(cast(object, metadata), Mapping):
        return False
    tokens = _as_seq(metadata.get("tokenizer.ggml.tokens", []))
    kinds = _as_seq(metadata.get("tokenizer.ggml.token_type", []))
    scores = _as_seq(metadata.get("tokenizer.ggml.scores", []))
    if tokens is None or kinds is None or scores is None:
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
    if not isinstance(tokens, (list, tuple)) or not all(isinstance(cast(object, t), str) for t in tokens):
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


def gguf_unigram(
    metadata: Mapping[str, Any],
    tokens: Sequence[str],
    kind: KindLookup,
) -> VocabResult:
    """(the pieces, the engine's options, True: a space is written U+2581) of a GGUF's SentencePiece Unigram vocabulary
    (tokenizer.ggml.model in {"t5", "ugm"}: T5, mT5, Gemma v1, XLM-RoBERTa, Rinna, LLM-jp).

    Reads log-probability float scores, token types (NORMAL and USER_DEFINED matchable; CONTROL, UNKNOWN, UNUSED, and
    BYTE unmatchable), optional tokenizer.ggml.pre (validated as a string when present), and SentencePiece options
    (add_space_prefix, remove_extra_whitespaces, unknown_token_id)."""
    meta = _require_metadata(metadata)
    if not isinstance(tokens, (list, tuple)) or not all(isinstance(cast(object, t), str) for t in tokens):
        raise ValueError("GGUF tokenizer.ggml.tokens must be a list of strings.")
    if not tokens:
        raise ValueError("GGUF Unigram tokenizer.ggml.tokens must not be empty.")
    if not callable(kind):
        raise ValueError("GGUF token kind lookup must be callable.")
    pre = meta.get("tokenizer.ggml.pre")
    if pre is not None and not isinstance(pre, str):
        raise ValueError(f"GGUF tokenizer.ggml.pre must be a string or None (got {type(pre).__name__}).")
    scores = _as_seq(meta.get("tokenizer.ggml.scores"))
    if scores is None:
        raise ValueError("GGUF Unigram tokenizer.ggml.scores must be a list of numbers.")
    if len(scores) != len(tokens):
        raise ValueError(f"GGUF tokenizer.ggml.scores length ({len(scores)}) does not match tokens ({len(tokens)}).")
    add_space_prefix = meta.get("tokenizer.ggml.add_space_prefix")
    if add_space_prefix is not None and not isinstance(add_space_prefix, bool):
        raise ValueError(
            f"GGUF tokenizer.ggml.add_space_prefix must be a bool or None (got {type(add_space_prefix).__name__})."
        )
    remove_extra_whitespaces = meta.get("tokenizer.ggml.remove_extra_whitespaces")
    if remove_extra_whitespaces is not None and not isinstance(remove_extra_whitespaces, bool):
        raise ValueError(
            "GGUF tokenizer.ggml.remove_extra_whitespaces must be a bool or None "
            f"(got {type(remove_extra_whitespaces).__name__})."
        )
    raw_unk = meta.get("tokenizer.ggml.unknown_token_id")
    if raw_unk is not None and not _is_int(raw_unk):
        raise ValueError(
            f"GGUF tokenizer.ggml.unknown_token_id must be an integer or None (got {type(raw_unk).__name__})."
        )

    pieces: list[Piece] = []
    for token_id, text in enumerate(tokens):
        raw_score = scores[token_id]
        if not _is_finite_number(raw_score):
            raise ValueError(f"GGUF tokenizer.ggml.scores[{token_id}] is not a finite number: {raw_score!r}.")
        pieces.append((text, float(raw_score), kind(token_id) in (NORMAL, USER_DEFINED)))

    types = [kind(token_id) for token_id in range(len(tokens))]
    has_byte = BYTE in types
    unknown: int | None = None
    if not has_byte:
        if _is_int(raw_unk) and 0 <= raw_unk < len(tokens):
            unknown = raw_unk
        elif UNKNOWN in types:
            unknown = types.index(UNKNOWN)

    options: dict[str, Any] = {
        "tokenizer_kind": "unigram",
        **({"collapse": True} if remove_extra_whitespaces is True else {}),
        **({"unknown": unknown} if unknown is not None else {}),
        **({"prefixed": "never"} if add_space_prefix is False else {}),
    }
    return pieces, options, True


def _optional_bool(meta: Mapping[str, Any], key: str) -> bool | None:
    value = meta.get(key)
    if value is not None and not isinstance(value, bool):
        raise ValueError(f"GGUF {key} must be a bool or None (got {type(value).__name__}).")
    return value


def _optional_int(meta: Mapping[str, Any], key: str) -> int | None:
    value = meta.get(key)
    if value is not None and not _is_int(value):
        raise ValueError(f"GGUF {key} must be an integer or None (got {type(value).__name__}).")
    return value


def gguf_wordpiece(
    metadata: Mapping[str, Any],
    tokens: Sequence[str],
    kind: KindLookup,
) -> VocabResult:
    """(the pieces, the engine's options, False: a space is no U+2581) of a GGUF's WordPiece vocabulary
    (tokenizer.ggml.model in {"bert", "wpm"}: BERT, Nomic-BERT, ModernBERT, DistilBERT, E5, MPNet).

    Reads optional float scores (defaulting to 0.0 when absent), token types (NORMAL and USER_DEFINED matchable;
    CONTROL, UNKNOWN, UNUSED, and BYTE unmatchable), ## continuation pieces, optional NFC/lowercase metadata flags,
    optional tokenizer.ggml.pre (validated as a string when present), and special token IDs."""
    meta = _require_metadata(metadata)
    if not isinstance(tokens, (list, tuple)) or not all(isinstance(cast(object, t), str) for t in tokens):
        raise ValueError("GGUF tokenizer.ggml.tokens must be a list of strings.")
    if not tokens:
        raise ValueError("GGUF WordPiece tokenizer.ggml.tokens must not be empty.")
    if not callable(kind):
        raise ValueError("GGUF token kind lookup must be callable.")
    pre = meta.get("tokenizer.ggml.pre")
    if pre is not None and not isinstance(pre, str):
        raise ValueError(f"GGUF tokenizer.ggml.pre must be a string or None (got {type(pre).__name__}).")

    raw_scores_val = meta.get("tokenizer.ggml.scores")
    raw_scores: Sequence[Any] | None = None
    if raw_scores_val is not None:
        raw_scores = _as_seq(raw_scores_val)
        if raw_scores is None:
            raise ValueError("GGUF WordPiece tokenizer.ggml.scores must be a list of numbers or None.")
        if len(raw_scores) != len(tokens):
            raise ValueError(
                f"GGUF tokenizer.ggml.scores length ({len(raw_scores)}) does not match tokens ({len(tokens)})."
            )

    nfc = _optional_bool(meta, "tokenizer.ggml.nfc")
    do_lower_case = _optional_bool(meta, "tokenizer.ggml.do_lower_case")
    lowercase = _optional_bool(meta, "tokenizer.ggml.lowercase")
    if do_lower_case is not None and lowercase is not None and do_lower_case != lowercase:
        raise ValueError(
            "GGUF tokenizer.ggml.do_lower_case and tokenizer.ggml.lowercase disagree "
            f"({do_lower_case!r} vs {lowercase!r})."
        )
    resolved_lowercase = lowercase if lowercase is not None else do_lower_case

    raw_unk = _optional_int(meta, "tokenizer.ggml.unknown_token_id")
    for key in (
        "tokenizer.ggml.padding_token_id",
        "tokenizer.ggml.cls_token_id",
        "tokenizer.ggml.bos_token_id",
        "tokenizer.ggml.sep_token_id",
        "tokenizer.ggml.eos_token_id",
        "tokenizer.ggml.mask_token_id",
    ):
        _optional_int(meta, key)

    pieces: list[Piece] = []
    for token_id, text in enumerate(tokens):
        if raw_scores is None:
            score = 0.0
        else:
            raw_score = raw_scores[token_id]
            if not _is_finite_number(raw_score):
                raise ValueError(f"GGUF tokenizer.ggml.scores[{token_id}] is not a finite number: {raw_score!r}.")
            score = float(raw_score)
        pieces.append((text, score, kind(token_id) in (NORMAL, USER_DEFINED)))

    types = [kind(token_id) for token_id in range(len(tokens))]
    unknown: int | None = None
    if _is_int(raw_unk) and 0 <= raw_unk < len(tokens):
        unknown = raw_unk
    elif UNKNOWN in types:
        unknown = types.index(UNKNOWN)

    options: dict[str, Any] = {
        "tokenizer_kind": "wordpiece",
        "continuing_subword_prefix": "##",
        "nfc": bool(nfc) if nfc is not None else False,
        **({"lowercase": resolved_lowercase} if resolved_lowercase is not None else {}),
        **({"pretokenizer": pre} if pre is not None else {}),
        **({"unknown": unknown} if unknown is not None else {}),
    }
    return pieces, options, False


def gguf_rwkv(
    metadata: Mapping[str, Any],
    tokens: Sequence[str],
    kind: KindLookup,
) -> VocabResult:
    """(the pieces, the engine's options, False: a space is no U+2581) of a GGUF's RWKV greedy longest-match Trie
    vocabulary (tokenizer.ggml.model == "rwkv").

    Reads optional float scores (defaulting to 0.0 when absent), token types (NORMAL and USER_DEFINED matchable;
    CONTROL, UNKNOWN, UNUSED, and BYTE unmatchable), optional tokenizer.ggml.pre (validated as a string when present),
    and special token IDs."""
    meta = _require_metadata(metadata)
    if not isinstance(tokens, (list, tuple)) or not all(isinstance(cast(object, t), str) for t in tokens):
        raise ValueError("GGUF tokenizer.ggml.tokens must be a list of strings.")
    if not tokens:
        raise ValueError("GGUF RWKV tokenizer.ggml.tokens must not be empty.")
    if not callable(kind):
        raise ValueError("GGUF token kind lookup must be callable.")
    pre = meta.get("tokenizer.ggml.pre")
    if pre is not None and not isinstance(pre, str):
        raise ValueError(f"GGUF tokenizer.ggml.pre must be a string or None (got {type(pre).__name__}).")

    raw_scores_val = meta.get("tokenizer.ggml.scores")
    raw_scores: Sequence[Any] | None = None
    if raw_scores_val is not None:
        raw_scores = _as_seq(raw_scores_val)
        if raw_scores is None:
            raise ValueError("GGUF RWKV tokenizer.ggml.scores must be a list of numbers or None.")
        if len(raw_scores) != len(tokens):
            raise ValueError(
                f"GGUF tokenizer.ggml.scores length ({len(raw_scores)}) does not match tokens ({len(tokens)})."
            )

    raw_unk = _optional_int(meta, "tokenizer.ggml.unknown_token_id")
    for key in (
        "tokenizer.ggml.padding_token_id",
        "tokenizer.ggml.bos_token_id",
        "tokenizer.ggml.eos_token_id",
    ):
        _optional_int(meta, key)

    pieces: list[Piece] = []
    for token_id, text in enumerate(tokens):
        if raw_scores is None:
            score = 0.0
        else:
            raw_score = raw_scores[token_id]
            if not _is_finite_number(raw_score):
                raise ValueError(f"GGUF tokenizer.ggml.scores[{token_id}] is not a finite number: {raw_score!r}.")
            score = float(raw_score)
        pieces.append((text, score, kind(token_id) in (NORMAL, USER_DEFINED)))

    types = [kind(token_id) for token_id in range(len(tokens))]
    has_byte = BYTE in types
    unknown: int | None = None
    if not has_byte:
        if _is_int(raw_unk) and 0 <= raw_unk < len(tokens):
            unknown = raw_unk
        elif UNKNOWN in types:
            unknown = types.index(UNKNOWN)

    options: dict[str, Any] = {
        "tokenizer_kind": "rwkv",
        **({"pretokenizer": pre} if pre is not None else {}),
        **({"unknown": unknown} if unknown is not None else {}),
    }
    return pieces, options, False


def gguf_plamo2(
    metadata: Mapping[str, Any],
    tokens: Sequence[str],
    kind: KindLookup,
) -> VocabResult:
    """(the pieces, the engine's options, False: a space is no U+2581) of a GGUF's PLaMo2 Byte-Trie vocabulary
    (tokenizer.ggml.model == "plamo2").

    Reads required finite float scores, token types (NORMAL and USER_DEFINED matchable; CONTROL, UNKNOWN, UNUSED,
    and BYTE unmatchable), optional tokenizer.ggml.pre (validated as a string when present), and special token IDs.
    When BYTE fallback tokens are present, unknown option is omitted so byte fallback takes precedence."""
    meta = _require_metadata(metadata)
    if not isinstance(tokens, (list, tuple)) or not all(isinstance(cast(object, t), str) for t in tokens):
        raise ValueError("GGUF tokenizer.ggml.tokens must be a list of strings.")
    if not tokens:
        raise ValueError("GGUF PLaMo2 tokenizer.ggml.tokens must not be empty.")
    if not callable(kind):
        raise ValueError("GGUF token kind lookup must be callable.")
    pre = meta.get("tokenizer.ggml.pre")
    if pre is not None and not isinstance(pre, str):
        raise ValueError(f"GGUF tokenizer.ggml.pre must be a string or None (got {type(pre).__name__}).")

    raw_scores = _as_seq(meta.get("tokenizer.ggml.scores"))
    if raw_scores is None:
        raise ValueError("GGUF PLaMo2 tokenizer.ggml.scores must be a list of numbers.")
    if len(raw_scores) != len(tokens):
        raise ValueError(
            f"GGUF tokenizer.ggml.scores length ({len(raw_scores)}) does not match tokens ({len(tokens)})."
        )

    raw_unk = _optional_int(meta, "tokenizer.ggml.unknown_token_id")
    for key in (
        "tokenizer.ggml.padding_token_id",
        "tokenizer.ggml.bos_token_id",
        "tokenizer.ggml.eos_token_id",
    ):
        _optional_int(meta, key)

    pieces: list[Piece] = []
    for token_id, text in enumerate(tokens):
        raw_score = raw_scores[token_id]
        if not _is_finite_number(raw_score):
            raise ValueError(f"GGUF tokenizer.ggml.scores[{token_id}] is not a finite number: {raw_score!r}.")
        pieces.append((text, float(raw_score), kind(token_id) in (NORMAL, USER_DEFINED)))

    types = [kind(token_id) for token_id in range(len(tokens))]
    has_byte = BYTE in types
    unknown: int | None = None
    if not has_byte:
        if _is_int(raw_unk) and 0 <= raw_unk < len(tokens):
            unknown = raw_unk
        elif UNKNOWN in types:
            unknown = types.index(UNKNOWN)

    options: dict[str, Any] = {
        "tokenizer_kind": "plamo2",
        **({"pretokenizer": pre} if pre is not None else {}),
        **({"unknown": unknown} if unknown is not None else {}),
    }
    return pieces, options, False


GGUF_VOCABULARIES: dict[str, VocabReader] = {
    "gpt2": gguf_bytebpe,
    "llama": gguf_sentencepiece,
    "t5": gguf_unigram,
    "ugm": gguf_unigram,
    "bert": gguf_wordpiece,
    "wpm": gguf_wordpiece,
    "rwkv": gguf_rwkv,
    "plamo2": gguf_plamo2,
}
