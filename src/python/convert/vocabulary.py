# A model's vocabulary, read (T640.1): what each kind of tokenizer file gives the conversion, as one value. The
# conversion (convert/conversion.py) reads the vocabulary first, and the rules of how a text begins and where an
# answer stops (convert/beginning.py) read only this value.
import base64
import json
import math
import struct
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from typing import Any, NamedTuple, cast

import numpy as np
from engine.tokenizer import PLAMO_SPECIAL, byte_chars
from numpy.typing import NDArray

from convert.gguf import gguf_tokenizer
from convert.template import config_token
from convert.tokenizer import (
    Later,
    Only,
    described_options,
    marks_past,
    prefixed_texts,
    sentencepiece_charsmap,
    sentencepiece_options,
    sentencepiece_pieces,
    sentencepiece_specials,
    tokenizer_bin,
    tokenizer_json_charsmap,
    tokenizer_json_options,
    tokenizer_json_pieces,
    with_a_row,
    written_out,
)


def described(tokenizer_config: Any) -> dict[str, Any]:
    """A tokenizer_config.json, read: its text, its bytes or the dict itself. {} for none and for one that is no JSON
    or no object."""
    try:
        config: Any = json.loads(tokenizer_config) if isinstance(tokenizer_config, (str, bytes)) else tokenizer_config
    except ValueError:
        config = None
    return cast(dict[str, Any], config) if isinstance(config, dict) else {}


class Vocabulary(NamedTuple):
    """tokenizer: the bytes of tokenizer.bin. options: the tokenizer's, as the engine gets them. described: the
    tokenizer_config.json, read (described()). specials: the tokenizer's special tokens, the ones a chat template
    writes between the turns. added: the added tokens that are not special, one token wherever they are written
    (T143). bos: the id of the BOS the tokenizer names, where it names one (T143). dropped (T509): {id: text} of the
    added tokens a tokenizer.json has past the model's last row, which convert.tokenizer's with_a_row() leaves out."""
    tokenizer: bytes
    options: dict[str, Any]
    described: dict[str, Any]
    specials: tuple[str, ...] = ()
    added: tuple[str, ...] = ()
    bos: object = None
    dropped: object = None


def named_bos(pieces: Sequence[tuple[str, float, bool]], said: Mapping[str, Any]) -> int | None:
    """T143: the BOS is the token the tokenizer names, which transformers begins a text with, where config.json says
    another: DeepSeek-R1's Distill says 151643 there, its end of a sentence, and <｜begin▁of▁sentence｜> (151646)
    in tokenizer_config.json (T138's review: perplexity 2.5 to 2.7 times higher with the former)"""
    named = config_token(said, "bos_token")
    return next((tid for tid, (text, _, _) in enumerate(pieces) if named and text == named), None)


def stripping(added: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, list[str]]]:
    """T258: the engine's "stripped" of a tokenizer.json's added tokens (engine/tokenizer.py's strippings()): those
    whose rstrip and lstrip take in the whitespace on their right and on their left (Phi-3's and Phi-4 mini's turn
    marks eat the newline their templates write after them). Nothing where none does, so that the options of a
    tokenizer without such tokens stay what they were."""
    sides = {side: sorted(str(token["content"]) for token in added if token.get(strip) and token.get("content"))
             for side, strip in (("right", "rstrip"), ("left", "lstrip"))}
    sides = {side: tokens for side, tokens in sides.items() if tokens}
    return {"stripped": sides} if sides else {}


def _require_positive_vocab_size(vocab_size: int) -> int:
    """Validate that vocab_size (embedding row count) is a strictly positive int."""
    vs_obj: object = cast(object, vocab_size)
    if isinstance(vs_obj, bool) or not isinstance(vs_obj, int) or vs_obj <= 0:
        raise ValueError(f"vocab_size must be a positive int, got {vocab_size!r}")
    return vs_obj


def tokenizer_json(data: str | bytes | bytearray, vocab_size: int, said: dict[str, Any], last: bool) -> Vocabulary:
    """The vocabulary of a tokenizer.json (its bytes). last (T257): see Conversion."""
    _require_positive_vocab_size(vocab_size)
    try:
        parsed = json.loads(data)
    except ValueError:
        raise ValueError("tokenizer.json is not JSON.") from None
    if not last and written_out(parsed) and prefixed_texts(parsed):
        if not marks_past(parsed, vocab_size):
            raise Later("This tokenizer.json writes out a sentencepiece model, whose own file is read first.")
        # T659: its marks are its own, and nothing else will do: read at once, or refused in its own words
        try:
            return json_vocabulary(parsed, vocab_size, said)
        except ValueError as error:
            raise Only(*error.args) from error
    return json_vocabulary(parsed, vocab_size, said)


def json_vocabulary(parsed: Mapping[str, Any], vocab_size: int, said: dict[str, Any]) -> Vocabulary:
    """The vocabulary of a tokenizer.json, parsed."""
    _require_positive_vocab_size(vocab_size)
    options = tokenizer_json_options(parsed)
    every = list(tokenizer_json_pieces(parsed))
    pieces = with_a_row(every, parsed, vocab_size)
    # (T509: the added tokens past the model's last row, which beginning_and_stops() holds to what the model uses)
    dropped = {tid: text for tid, (text, _, _) in enumerate(every[len(pieces):], len(pieces))}
    del every
    tokenizer = tokenizer_bin(pieces, vocab_size, spaces=options["tokenizer_kind"] != "bytebpe",
                              charsmap=tokenizer_json_charsmap(parsed))
    added_objs: list[dict[str, Any]] = [
        cast(dict[str, Any], token)
        for token in parsed.get("added_tokens", [])
        if isinstance(token, dict)
        and isinstance((tid := cast(dict[str, Any], token).get("id", 0)), int)
        and not isinstance(tid, bool)
        and 0 <= tid < vocab_size
    ]
    options = {**options, **stripping(added_objs)}
    specials = [str(token["content"]) for token in added_objs if token.get("special")]
    # T143: the added tokens it does not call special are read as one token wherever they are too, by the real
    # tokenizers before it splits the text: Qwen3's <think>, Pythia's runs of 2 to 24 spaces (T215's finding)
    added = [str(token["content"]) for token in added_objs if not token.get("special")]
    return Vocabulary(tokenizer, options, said, tuple(specials), tuple(added), named_bos(pieces, said), dropped)


def sentencepiece(data: bytes | bytearray | memoryview, vocab_size: int, said: dict[str, Any], last: bool) -> Vocabulary:
    """The vocabulary of a sentencepiece model (its bytes)."""
    _require_positive_vocab_size(vocab_size)
    pieces = list(sentencepiece_pieces(data))
    tokenizer = tokenizer_bin(pieces, vocab_size, charsmap=sentencepiece_charsmap(data))
    # (T265, T308) and what only tokenizer_config.json says of a sentencepiece model. A model with no dummy
    # prefix has none after a special token either (T400: its "never" over a legacy tokenizer's "wanting")
    own = sentencepiece_options(data)
    options = {**own, **described_options(said), **({"prefixed": "never"} if own.get("prefixed") else {})}
    return Vocabulary(tokenizer, options, said, tuple(sentencepiece_specials(data)), (), named_bos(pieces, said), {})


def plamo_rows(data: bytes | bytearray | memoryview) -> list[list[Any]]:
    """T649.1: the rows of PLaMo's tokenizer.jsonl (its bytes): [piece, score, kind] on each line, the kind NORMAL,
    BYTE (<0xNN>, one for each of the 256 bytes), CONTROL or UNKNOWN"""
    try:
        rows = [json.loads(line) for line in bytes(data).decode("utf-8").splitlines() if line.strip()]
    except ValueError:
        raise ValueError("tokenizer.jsonl is not a line of JSON on each line.") from None
    for row in rows:
        if not (isinstance(row, list) and len(cast(list[Any], row)) >= 3 and isinstance(row[0], str) and row[2] in PLAMO_KINDS
                and isinstance(row[1], (int, float)) and not isinstance(row[1], bool)):
            raise ValueError(f"tokenizer.jsonl has a line that is not [piece, score, kind]: {json.dumps(row)[:80]}")
        # the engine adds the scores up as round(score * 1e4) (engine.tokenizer's plamo_pieces()), of what tokenizer.bin
        # holds: a float32
        if not math.isfinite(row[1]) or abs(row[1]) > 1e6 or round(struct.unpack("<f", struct.pack("<f", row[1]))[0] * 1e4) != round(row[1] * 1e4):
            raise ValueError(f"tokenizer.jsonl has a score that a float32 does not hold to four decimals: {row[1]!r}")
    # (PLaMo's own takes the last of two rows of one piece, the engine the first)
    if len({row[0] for row in rows}) < len(rows):
        raise ValueError("tokenizer.jsonl has a piece twice.")
    found = {row[0] for row in rows if row[2] == "BYTE"}
    if found != {f"<0x{byte:02X}>" for byte in range(256)}:
        raise ValueError("tokenizer.jsonl does not have a piece for each of the 256 bytes.")
    return rows


PLAMO_KINDS = ("NORMAL", "BYTE", "CONTROL", "UNKNOWN")


def plamo(data: bytes | bytearray | memoryview, vocab_size: int, said: dict[str, Any], last: bool) -> Vocabulary:
    """T649.1: the vocabulary of PLaMo's tokenizer.jsonl (its bytes), read by the engine's "plamo" kind. A byte piece
    never matches text; every other piece does, a control one too (with a score of 0, as PLaMo's search has it).
    The specials are the control pieces PLaMo cuts a text around (<|plamo:…|>); the others its search finds as it
    finds any piece. breaks: what tokenizer_config.json says of the runs to cut around."""
    _require_positive_vocab_size(vocab_size)
    rows = plamo_rows(data)
    pieces = [(str(text), float(score), kind != "BYTE") for text, score, kind, *_ in rows]
    breaks = {name: said[key] for name, key in (("spaces", "break_around_consecutive_spaces_threshold"),
                                                ("repeats", "break_around_repeated_chars_threshold"))
              if isinstance(said.get(key), int) and not isinstance(said.get(key), bool)}
    options: dict[str, Any] = {"tokenizer_kind": "plamo", **({"breaks": breaks} if breaks else {})}
    specials = [str(text) for text, _, kind, *_ in rows if kind in ("CONTROL", "UNKNOWN") and PLAMO_SPECIAL.fullmatch(str(text))]
    return Vocabulary(tokenizer_bin(pieces, vocab_size, spaces=False), options, said, tuple(specials), (),
                      named_bos(pieces, said), {})


# the kind of a tokenizer file -> what reads it: (its bytes, config.json's vocab_size, the tokenizer_config.json read,
# last) -> a Vocabulary. A GGUF's vocabulary is gguf_vocabulary()'s (its kinds are convert/gguf.py's GGUF_VOCABULARIES)

QWEN_TIKTOKEN_SPECIALS = ("<|endoftext|>", "<|im_start|>", "<|im_end|>", *(f"<|extra_{i}|>" for i in range(205)))


def qwen_tiktoken(data: bytes | bytearray | memoryview, vocab_size: int, said: dict[str, Any], last: bool) -> Vocabulary:
    """T618: the vocabulary of Qwen v1's qwen.tiktoken (base64_bytes rank per line), read by the engine's bytebpe
    with the qwen pretokenizer. Ranks map to -float(rank) so lower-rank merges win first."""
    _require_positive_vocab_size(vocab_size)
    byte_to_char = byte_chars()
    ranked: dict[int, str] = {}
    for line in bytes(data).decode("utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 2:
            raise ValueError(f"qwen.tiktoken has a malformed line: {line[:80]}")
        raw = base64.b64decode(parts[0])
        rank = int(parts[1])
        ranked[rank] = "".join(byte_to_char[b] for b in raw)
    if not ranked:
        raise ValueError("qwen.tiktoken is empty.")
    n_base = max(ranked) + 1
    pieces = [(ranked[i], -float(i), True) if i in ranked else ("", -1e9, False) for i in range(n_base)]
    specials: list[str] = []
    for sp in QWEN_TIKTOKEN_SPECIALS:
        if len(pieces) >= vocab_size:
            break
        pieces.append((sp, -1e9, False))
        specials.append(sp)
    options: dict[str, Any] = {"tokenizer_kind": "bytebpe", "pretokenizer": "qwen"}
    return Vocabulary(tokenizer_bin(pieces, vocab_size, spaces=False), options, said, tuple(specials), (),
                      named_bos(pieces, said), {})


VOCABULARIES: dict[str, Callable[..., Vocabulary]] = {
    "tokenizer.json": tokenizer_json,
    "sentencepiece": sentencepiece,
    "tokenizer.jsonl": plamo,
    "tiktoken": qwen_tiktoken,
}


def vocabulary_kind(name: str) -> str:
    """The kind of a tokenizer file by its name: a .json is a tokenizer.json, a .jsonl PLaMo's tokenizer.jsonl (T649.1),
    anything else a sentencepiece model."""
    name = name.lower()
    return "tokenizer.json" if name.endswith(".json") else "tokenizer.jsonl" if name.endswith(".jsonl") else "tiktoken" if name.endswith(".tiktoken") else "sentencepiece"


def vocabulary_of(
    data: Any,
    name: str,
    vocab_size: int,
    tokenizer_config: Any = None,
    last: bool = True,
) -> Vocabulary:
    """The Vocabulary of a tokenizer file (its bytes and its name)."""
    _require_positive_vocab_size(vocab_size)
    return VOCABULARIES[vocabulary_kind(name)](data, vocab_size, described(tokenizer_config), last)


def gguf_vocabulary(metadata: Mapping[str, Any], vocab_size: int) -> Vocabulary:
    """The Vocabulary a GGUF holds (gguf_tokenizer()'s): the BOS it names is the config's (gguf_model()), none here."""
    _require_positive_vocab_size(vocab_size)
    tokenizer, options, tokenizer_config, specials, added = gguf_tokenizer(metadata, vocab_size)
    return Vocabulary(tokenizer, options, described(tokenizer_config), tuple(specials), tuple(added))


# T1144: Large-vocabulary (150K-256K: Qwen / Gemma 3-4) embedding quantization & memory efficiency helpers
LARGE_VOCAB_THRESHOLD = 100_000
DEFAULT_EMBED_CHUNK_BYTES = 16 * 1024 * 1024


class EmbeddingProfile(NamedTuple):
    """Memory footprint & quantization recommendation for a model's vocabulary embedding table."""

    vocab_size: int
    hidden_size: int
    is_large_vocab: bool
    fp32_bytes: int
    fp16_bytes: int
    int8_bytes: int
    int6_bytes: int
    int4_bytes: int
    recommended_dtype: str
    recommended_chunk_rows: int
    memory_saving_ratio: float


def analyze_vocab_embedding(
    vocab_size: int,
    hidden_size: int,
    *,
    group_size: int = 32,
    target_chunk_bytes: int = DEFAULT_EMBED_CHUNK_BYTES,
    tied_classifier: bool = True,
) -> EmbeddingProfile:
    """Analyze embedding table memory footprint and choose a memory-safe chunk size & dtype (T1144)."""
    for name, val in (
        ("vocab_size", cast(object, vocab_size)),
        ("hidden_size", cast(object, hidden_size)),
        ("group_size", cast(object, group_size)),
        ("target_chunk_bytes", cast(object, target_chunk_bytes)),
    ):
        if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
            raise ValueError(f"{name} must be a positive int, got {val!r}")

    tables = 1 if tied_classifier else 2
    elems = vocab_size * hidden_size * tables
    groups_per_row = (hidden_size + group_size - 1) // group_size
    scale_bytes = vocab_size * groups_per_row * 4 * tables

    fp32_bytes = elems * 4
    fp16_bytes = elems * 2
    int8_bytes = elems + scale_bytes
    int6_bytes = (elems * 6 + 7) // 8 + scale_bytes
    int4_bytes = (elems + 1) // 2 + scale_bytes

    is_large = vocab_size >= LARGE_VOCAB_THRESHOLD
    if vocab_size >= 200_000 and not tied_classifier:
        recommended_dtype = "int4"
        rec_bytes = int4_bytes
    elif vocab_size >= 150_000:
        recommended_dtype = "int6"
        rec_bytes = int6_bytes
    else:
        recommended_dtype = "int8"
        rec_bytes = int8_bytes

    row_fp32_bytes = hidden_size * 4
    chunk_rows = max(1, min(vocab_size, target_chunk_bytes // row_fp32_bytes))
    saving_ratio = 1.0 - (rec_bytes / fp16_bytes) if fp16_bytes > 0 else 0.0

    return EmbeddingProfile(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        is_large_vocab=is_large,
        fp32_bytes=fp32_bytes,
        fp16_bytes=fp16_bytes,
        int8_bytes=int8_bytes,
        int6_bytes=int6_bytes,
        int4_bytes=int4_bytes,
        recommended_dtype=recommended_dtype,
        recommended_chunk_rows=chunk_rows,
        memory_saving_ratio=saving_ratio,
    )


def _quantize_embedding_block(
    block: NDArray[Any],
    *,
    bits: int,
    group_size: int,
) -> tuple[NDArray[Any], NDArray[Any]]:
    if block.ndim != 2:
        raise ValueError(f"Expected 2D embedding block, got shape {block.shape}")
    n_rows, hidden_size = block.shape
    if hidden_size % group_size != 0:
        raise ValueError(f"hidden_size ({hidden_size}) must be divisible by group_size ({group_size})")
    f32 = np.asarray(block, dtype=np.float32)
    if not np.all(np.isfinite(f32)):
        raise ValueError("Embedding block contains non-finite (NaN/Inf) values.")

    n_groups = hidden_size // group_size
    grouped = f32.reshape(n_rows, n_groups, group_size)
    max_abs = np.max(np.abs(grouped), axis=-1)
    qmax = (1 << (bits - 1)) - 1  # 127 for 8-bit, 31 for 6-bit, 7 for 4-bit
    scales = np.where(max_abs > 0.0, max_abs / float(qmax), np.float32(1.0)).astype(np.float32)
    inv_scales = np.where(max_abs > 0.0, float(qmax) / np.where(max_abs > 0.0, max_abs, 1.0), 0.0).astype(np.float32)
    q_int = np.rint(grouped * inv_scales[:, :, None]).clip(-qmax, qmax).astype(np.int8).reshape(n_rows, hidden_size)

    if bits == 4:
        # Pack two signed 4-bit values ([-7, 7] biased by +8 -> [1, 15]) per byte
        u4 = (q_int.astype(np.int16) + 8).astype(np.uint8)
        lo = u4[:, 0::2] & 0x0F
        hi = (u4[:, 1::2] & 0x0F) << 4
        packed = (lo | hi).astype(np.uint8)
        return packed, scales
    return q_int, scales


def dequantize_embedding_chunk(
    q_data: NDArray[Any],
    scales: NDArray[Any],
    *,
    bits: int = 8,
    group_size: int = 32,
) -> NDArray[Any]:
    """Dequantize a chunk produced by `quantize_embedding_chunked()` back to float32."""
    if bits not in (4, 6, 8):
        raise ValueError(f"Unsupported embedding quantization bits: {bits!r} (expected 4, 6, or 8)")
    gs_obj: object = cast(object, group_size)
    if isinstance(gs_obj, bool) or not isinstance(gs_obj, int) or gs_obj <= 0:
        raise ValueError(f"group_size must be a positive int, got {group_size!r}")
    if q_data.ndim != 2 or scales.ndim != 2:
        raise ValueError(f"Expected 2D q_data and scales, got {q_data.shape} and {scales.shape}")
    if q_data.shape[0] != scales.shape[0]:
        raise ValueError(f"Row count mismatch between q_data ({q_data.shape[0]}) and scales ({scales.shape[0]})")
    if bits == 4:
        n_rows, half_hidden = q_data.shape
        hidden_size = half_hidden * 2
        lo = (q_data & 0x0F).astype(np.int16) - 8
        hi = ((q_data >> 4) & 0x0F).astype(np.int16) - 8
        unpacked = np.empty((n_rows, hidden_size), dtype=np.float32)
        unpacked[:, 0::2] = lo
        unpacked[:, 1::2] = hi
    else:
        n_rows, hidden_size = q_data.shape
        unpacked = q_data.astype(np.float32)
    if hidden_size % gs_obj != 0:
        raise ValueError(f"hidden_size ({hidden_size}) must be divisible by group_size ({group_size})")
    n_groups = hidden_size // gs_obj
    if scales.shape[1] != n_groups:
        raise ValueError(f"scales group count ({scales.shape[1]}) != expected {n_groups}")
    return (unpacked.reshape(n_rows, n_groups, gs_obj) * scales[:, :, None]).reshape(n_rows, hidden_size)


def quantize_embedding_chunked(
    source: NDArray[Any] | Iterable[NDArray[Any]],
    vocab_size: int,
    hidden_size: int,
    *,
    bits: int = 8,
    group_size: int = 32,
    chunk_rows: int | None = None,
    target_chunk_bytes: int = DEFAULT_EMBED_CHUNK_BYTES,
) -> Iterator[tuple[int, int, NDArray[Any], NDArray[Any]]]:
    """Stream-quantize a large vocabulary embedding table in memory-bounded row chunks (T1144).

    Yields `(row_start, row_end, q_data, scales)` where peak float32 working memory per chunk
    is bounded by `target_chunk_bytes` (default 16 MiB).
    """
    if bits not in (4, 6, 8):
        raise ValueError(f"Unsupported embedding quantization bits: {bits!r} (expected 4, 6, or 8)")
    profile = analyze_vocab_embedding(
        vocab_size,
        hidden_size,
        group_size=group_size,
        target_chunk_bytes=target_chunk_bytes,
    )
    step_obj: object = cast(object, profile.recommended_chunk_rows if chunk_rows is None else chunk_rows)
    if isinstance(step_obj, bool) or not isinstance(step_obj, int) or step_obj <= 0:
        raise ValueError(f"chunk_rows must be a positive int, got {step_obj!r}")
    step = step_obj

    if isinstance(source, np.ndarray):
        source_arr = cast(NDArray[Any], source)
        if source_arr.shape != (vocab_size, hidden_size):
            raise ValueError(f"Embedding shape mismatch: expected {(vocab_size, hidden_size)}, got {source_arr.shape}")
        for start in range(0, vocab_size, step):
            end = min(start + step, vocab_size)
            q_data, scales = _quantize_embedding_block(source_arr[start:end], bits=bits, group_size=group_size)
            yield start, end, q_data, scales
        return

    row_cursor = 0
    for piece in source:
        arr = np.asarray(piece)
        if arr.ndim != 2 or arr.shape[1] != hidden_size:
            raise ValueError(f"Chunk shape mismatch: expected (*, {hidden_size}), got {arr.shape}")
        n = arr.shape[0]
        for sub_start in range(0, n, step):
            sub_end = min(sub_start + step, n)
            q_data, scales = _quantize_embedding_block(arr[sub_start:sub_end], bits=bits, group_size=group_size)
            yield row_cursor + sub_start, row_cursor + sub_end, q_data, scales
        row_cursor += n
    if row_cursor != vocab_size:
        raise ValueError(f"Total streamed embedding rows ({row_cursor}) != vocab_size ({vocab_size})")
