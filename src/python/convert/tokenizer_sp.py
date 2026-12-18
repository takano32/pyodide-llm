# convert/tokenizer_sp.py (T774, T1550, T3133): SentencePiece protobuf readers split from convert/tokenizer.py.
# The tokenizer's conversion: tokenizer.json (Unigram, byte-level BPE, a sentencepiece BPE model written out) and
# sentencepiece models to tokenizer.bin and the options the engine needs.
from __future__ import annotations

import math
import struct
from collections.abc import Iterator

UNMATCHABLE: float = -1e9  # control, unknown and byte pieces must never match user text: llm.py skips such scores
MAX_VARINT_BYTES: int = 10  # 64-bit protobuf varint upper bound
MAX_MODEL_BYTES: int = 256 * 1024 * 1024  # 256 MiB defensive upper bound

BytesLike = bytes | bytearray | memoryview


def _as_bytes_view(data: BytesLike, label: str = "protobuf data") -> memoryview:
    if not isinstance(data, (bytes, bytearray, memoryview)):  # pyright: ignore[reportUnnecessaryIsInstance]
        raise TypeError(f"{label} must be bytes-like, got {type(data).__name__}")
    view = memoryview(data)
    if view.ndim != 1 or view.itemsize != 1:
        view = view.cast("B")
    if len(view) > MAX_MODEL_BYTES:
        raise ValueError(f"{label} exceeds maximum supported size ({len(view)} > {MAX_MODEL_BYTES} bytes)")
    return view


def _require_nested_bytes(value: int | bytes, field_name: str) -> bytes:
    if not isinstance(value, bytes):
        raise ValueError(f"SentencePiece {field_name} must be length-delimited bytes")
    return value


def _require_int_field(value: int | bytes, field_name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"SentencePiece {field_name} must be a varint integer")
    return value


def protobuf_fields(data: BytesLike) -> Iterator[tuple[int, int | bytes]]:
    """Yield (field number, value) of one protobuf message; nested messages come back as bytes.

    Supports wire types 0 (varint), 1 (fixed64), 2 (length-delimited), and 5 (fixed32).
    Raises ValueError with field and byte-offset diagnostics for deprecated proto2 groups (3, 4),
    invalid wire types (6, 7), field number 0, or truncated/overlong encodings.
    """
    view = _as_bytes_view(data)
    n = len(view)
    i = 0

    def varint() -> int:
        nonlocal i
        start = i
        value = 0
        shift = 0
        while True:
            if i >= n:
                raise ValueError(f"truncated protobuf varint at offset {start}")
            if shift >= MAX_VARINT_BYTES * 7:
                raise ValueError(f"protobuf varint exceeds {MAX_VARINT_BYTES} bytes at offset {start}")
            byte = view[i]
            i += 1
            value |= (byte & 0x7F) << shift
            shift += 7
            if not (byte & 0x80):
                return value

    while i < n:
        field_offset = i
        key = varint()
        field, wire_type = key >> 3, key & 7
        if field == 0:
            raise ValueError(f"invalid protobuf field number 0 at offset {field_offset}")
        if wire_type == 0:
            yield field, varint()
        elif wire_type == 1:
            if i + 8 > n:
                raise ValueError(
                    f"truncated protobuf fixed64 field {field} at offset {field_offset} (need 8 bytes, have {n - i})"
                )
            yield field, bytes(view[i : i + 8])
            i += 8
        elif wire_type == 2:
            size = varint()
            if size < 0 or i + size > n:
                raise ValueError(
                    f"truncated protobuf length-delimited field {field} at offset {field_offset} "
                    f"(need {size} bytes, have {n - i})"
                )
            yield field, bytes(view[i : i + size])
            i += size
        elif wire_type == 5:
            if i + 4 > n:
                raise ValueError(
                    f"truncated protobuf fixed32 field {field} at offset {field_offset} (need 4 bytes, have {n - i})"
                )
            yield field, bytes(view[i : i + 4])
            i += 4
        elif wire_type in (3, 4):
            kind = "start group" if wire_type == 3 else "end group"
            raise ValueError(
                f"unsupported protobuf wire type {wire_type} (deprecated proto2 {kind}) "
                f"for field {field} at offset {field_offset}"
            )
        else:
            raise ValueError(
                f"unsupported protobuf wire type {wire_type} (invalid) for field {field} at offset {field_offset}"
            )


def sentencepiece_pieces(model: BytesLike) -> Iterator[tuple[str, float, bool]]:
    """(text, score, matchable) of a sentencepiece model (spiece.model, tokenizer.model), given as bytes."""
    NORMAL, USER_DEFINED = 1, 4
    for field, value in protobuf_fields(model):
        if field == 1:  # ModelProto.pieces
            piece = dict(protobuf_fields(_require_nested_bytes(value, "piece entry")))
            if 2 in piece:
                raw_score = piece[2]
                if not isinstance(raw_score, bytes) or len(raw_score) != 4:
                    raise ValueError("invalid SentencePiece piece score field")
                score = float(struct.unpack("<f", raw_score)[0])
                if not math.isfinite(score):
                    raise ValueError(f"non-finite SentencePiece piece score: {score!r}")
            else:
                score = 0.0
            raw_text = piece.get(1, b"")
            if not isinstance(raw_text, bytes):
                raise ValueError("invalid SentencePiece piece text field")
            try:
                text = raw_text.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise ValueError("invalid UTF-8 in SentencePiece piece") from exc
            piece_type = _require_int_field(piece.get(3, NORMAL), "piece type")
            yield text, score, piece_type in (NORMAL, USER_DEFINED)


def sentencepiece_specials(model: BytesLike) -> list[str]:
    """The control pieces of a sentencepiece model (<s>, </s>, sarashina's <|user|>): the special tokens a chat
    template writes between the turns. The engine's search of the vocabulary never finds them, so a template read
    from the model (T127) needs them named; without, "</s>" became four tokens of text."""
    CONTROL = 3
    specials: list[str] = []
    for field, value in protobuf_fields(model):
        if field == 1:
            piece = dict(protobuf_fields(_require_nested_bytes(value, "piece entry")))
            if piece.get(3) == CONTROL and piece.get(1):
                raw_text = piece[1]
                if not isinstance(raw_text, bytes):
                    raise ValueError("invalid SentencePiece control piece text field")
                try:
                    specials.append(raw_text.decode("utf-8"))
                except UnicodeDecodeError as exc:
                    raise ValueError("invalid UTF-8 in SentencePiece control piece") from exc
    return specials


def sentencepiece_charsmap(model: BytesLike) -> bytes:
    """A sentencepiece model's normalizer: its normalizer_spec's precompiled_charsmap (T216), b"" for none (identity:
    Llama's, Mistral's)."""
    for field, value in protobuf_fields(model):
        if field == 3:  # normalizer_spec
            spec = dict(protobuf_fields(_require_nested_bytes(value, "normalizer_spec")))
            raw_map = spec.get(2, b"")
            if not isinstance(raw_map, bytes):
                raise ValueError("SentencePiece precompiled_charsmap must be bytes")
            return bytes(raw_map)
    return b""


def sentencepiece_options(model: BytesLike) -> dict[str, object]:
    """Llama(tokenizer_kind=, collapse=, unknown=) from the pieces and the trainer and normalizer specs of a
    sentencepiece model. Its normalizer is its own map, in tokenizer.bin (sentencepiece_charsmap, T216).

    prefixed (T400): "never" where the normalizer adds no dummy prefix (add_dummy_prefix false: sarashina2.2's and
    CAT-Translate's), as T257 says it of a Gemma's: no "▁" before the first text either.
    collapse: remove_extra_whitespaces, runs of spaces made one and the ends trimmed. Said only where on: rinna's
    models are nmt_nfkc with it (and no byte pieces to spell a newline with), Llama's and Mistral's identity without
    it, tiny-lm's nfkc without it (the review of T126). unknown: the id of the unknown piece, for a model without byte
    pieces (rinna's): a character the vocabulary lacks is that piece, as in sentencepiece, and not bytes spelled with
    whatever pieces happen to be at byte + 3."""
    UNIGRAM, BPE = 1, 2
    UNKNOWN, BYTE = 2, 6
    kind: int = UNIGRAM
    collapse: bool = True
    dummy: bool = True  # sentencepiece's own defaults
    unknown: int | None = None
    spelled: bool = False
    byte_fallback: bool | None = None
    index: int = 0
    for field, value in protobuf_fields(model):
        if field == 1:  # a piece: its type
            piece = dict(protobuf_fields(_require_nested_bytes(value, "piece entry")))
            piece_type = _require_int_field(piece.get(3, 1), "piece type")
            unknown = index if piece_type == UNKNOWN and unknown is None else unknown
            spelled |= piece_type == BYTE
            index += 1
        elif field == 2:  # trainer_spec: model_type (3) and byte_fallback (35)
            trainer = dict(protobuf_fields(_require_nested_bytes(value, "trainer_spec")))
            kind = _require_int_field(trainer.get(3, UNIGRAM), "trainer_spec.model_type")
            if 35 in trainer:
                byte_fallback = bool(_require_int_field(trainer[35], "trainer_spec.byte_fallback"))
        elif field == 3:  # normalizer_spec: its add_dummy_prefix and remove_extra_whitespaces
            spec = dict(protobuf_fields(_require_nested_bytes(value, "normalizer_spec")))
            dummy = bool(_require_int_field(spec.get(3, 1), "normalizer_spec.add_dummy_prefix"))
            collapse = bool(_require_int_field(spec.get(4, 1), "normalizer_spec.remove_extra_whitespaces"))
    if kind not in (UNIGRAM, BPE):
        raise ValueError("This sentencepiece model is neither unigram nor BPE.")
    use_byte_fallback = spelled and (byte_fallback is not False)
    return {
        "tokenizer_kind": "unigram" if kind == UNIGRAM else "bpe",
        **({"collapse": True} if collapse else {}),
        **({"unknown": unknown} if unknown is not None and not use_byte_fallback else {}),
        **({} if dummy else {"prefixed": "never"}),
    }
