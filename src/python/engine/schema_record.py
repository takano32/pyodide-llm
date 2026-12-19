# engine/schema_record.py (T320, T1230, hardened in T1668): input assembly (encode_record), JSONPath schema validation,
# and option lexical row lookup shared by typed decision models (NeoHorse-Jev-4B, T336; Clef-Flash, T316).
# Ported from Cloudflare/clef-flash's joint_schema_model.py.
from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final, cast

import numpy as np
from numpy.typing import NDArray

SYSTEM_PROMPT: Final[str] = (
    "Read the complete state and schema. Decide every field jointly. Each answer "
    "must be exactly one of that field's allowed options."
)
QUESTION_TYPES: Final[dict[str, int]] = {"noul": 0, "choice": 1, "score": 2}
DEFAULT_SPECIALS: Final[tuple[str, ...]] = ("<|im_start|>", "<|im_end|>")
_SIMPLE_IDENT_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _require_int(value: object, name: str, *, min_value: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if min_value is not None and value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value}")
    return value


def format_jsonpath(segments: Sequence[str | int]) -> str:
    """Format a sequence of object keys / array indices as a JSONPath string (e.g. $.questions.mood.type)."""
    parts = ["$"]
    for seg in segments:
        if isinstance(seg, int) and not isinstance(seg, bool):
            parts.append(f"[{seg}]")
        else:
            seg_str = str(seg)
            if _SIMPLE_IDENT_RE.match(seg_str):
                parts.append(f".{seg_str}")
            else:
                escaped = seg_str.replace("\\", "\\\\").replace("'", "\\'")
                parts.append(f"['{escaped}']")
    return "".join(parts)


class SchemaValidationError(ValueError):
    """ValueError carrying the exact JSONPath of a schema validation failure (T1230)."""

    def __init__(self, path: str, message: str) -> None:
        self.path = path
        self.detail = message
        super().__init__(f"{path}: {message}")


def validate_record_schema(record: Any) -> None:
    """Validate a decision record structure and raise SchemaValidationError with JSONPath on errors."""
    if not isinstance(record, Mapping):
        raise SchemaValidationError("$", "record must be an object")
    rec_map = cast(Mapping[str, Any], record)
    if "state" not in rec_map:
        raise SchemaValidationError("$.state", "missing required field 'state'")
    questions = rec_map.get("questions")
    if not isinstance(questions, Mapping) or not questions:
        raise SchemaValidationError("$.questions", "'questions' must be a non-empty object")
    questions_map = cast(Mapping[Any, Any], questions)

    for qid, question in questions_map.items():
        q_seg = str(qid)
        q_path = format_jsonpath(("questions", q_seg))
        if not isinstance(question, Mapping):
            raise SchemaValidationError(q_path, "question entry must be an object")
        q_map = cast(Mapping[str, Any], question)
        if "type" not in q_map:
            raise SchemaValidationError(format_jsonpath(("questions", q_seg, "type")), "missing required field 'type'")
        qtype = q_map["type"]
        if not isinstance(qtype, str) or qtype not in QUESTION_TYPES:
            raise SchemaValidationError(
                format_jsonpath(("questions", q_seg, "type")),
                f"Unknown question type: {qtype!r} (expected one of {sorted(QUESTION_TYPES)})",
            )
        c_path = format_jsonpath(("questions", q_seg, "criteria"))
        criteria = q_map.get("criteria")
        if qtype == "noul":
            if criteria is not None and not isinstance(criteria, Mapping):
                raise SchemaValidationError(c_path, "noul 'criteria' must be an object when provided")
        elif qtype == "choice":
            if not isinstance(criteria, Mapping) or not criteria:
                raise SchemaValidationError(c_path, "choice 'criteria' must be a non-empty object")
        elif qtype == "score" and (not isinstance(criteria, (list, tuple)) or not criteria):
            raise SchemaValidationError(c_path, "score 'criteria' must be a non-empty list")


def render(value: Any) -> str:
    """Render a state, instruction, or option semantics payload deterministically (compact sorted JSON for non-strings)."""
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True, allow_nan=False)


def question_options(question: Any, *, path: str = "$") -> list[tuple[str, Any]]:
    """Return ordered (option_id, description) pairs for a noul, choice, or score question."""
    if not isinstance(question, Mapping):
        raise SchemaValidationError(path, "question entry must be an object")
    q_map = cast(Mapping[str, Any], question)
    if "type" not in q_map:
        raise SchemaValidationError(f"{path}.type", "missing required field 'type'")
    raw_type = q_map["type"]
    if not isinstance(raw_type, str) or raw_type not in QUESTION_TYPES:
        raise SchemaValidationError(f"{path}.type", f"Unknown question type: {raw_type!r}")
    question_type = raw_type
    if question_type == "noul":
        raw_criteria = q_map.get("criteria")
        if raw_criteria is not None and not isinstance(raw_criteria, Mapping):
            raise SchemaValidationError(f"{path}.criteria", "noul 'criteria' must be an object when provided")
        criteria: dict[str, Any] = {
            "true": "The proposition is true or the answer is yes.",
            "false": "The proposition is false or the answer is no.",
        }
        if raw_criteria is not None:
            criteria.update(cast(Mapping[str, Any], raw_criteria))
        return [(key, criteria[key]) for key in ("true", "false")]
    if question_type == "choice":
        raw_criteria = q_map.get("criteria")
        if not isinstance(raw_criteria, Mapping) or not raw_criteria:
            raise SchemaValidationError(f"{path}.criteria", "choice 'criteria' must be a non-empty object")
        return sorted((str(key), value) for key, value in cast(Mapping[Any, Any], raw_criteria).items())
    raw_criteria = q_map.get("criteria")
    if not isinstance(raw_criteria, (list, tuple)) or not raw_criteria:
        raise SchemaValidationError(f"{path}.criteria", "score 'criteria' must be a non-empty list")
    return [(str(index), value) for index, value in enumerate(cast(list[Any] | tuple[Any, ...], raw_criteria))]


@dataclass(frozen=True)
class EncodedQuestion:
    question_id: str
    question_type: int
    question_span: tuple[int, int]
    option_spans: tuple[tuple[int, int], ...]
    option_ids: tuple[str, ...]


@dataclass(frozen=True)
class EncodedRecord:
    input_ids: tuple[int, ...]
    questions: tuple[EncodedQuestion, ...]
    record_id: str


def _encode_piece(tokenizer: Any, text: str, specials: Sequence[str] = ()) -> list[int]:
    """Encode one piece with no leading BOS (supports engine.Tokenizer or a callable(text) -> list[int])."""
    encode_fn = getattr(tokenizer, "encode", None)
    if callable(encode_fn):
        raw_ids = encode_fn(text, specials=specials)
    elif callable(tokenizer):
        raw_ids = tokenizer(text)
    else:
        raise TypeError("tokenizer must be callable or provide an .encode() method")
    if isinstance(raw_ids, (str, bytes, bytearray)) or not isinstance(raw_ids, Iterable):
        raise TypeError(f"tokenizer must return an iterable of ints, got {type(raw_ids).__name__}")
    ids: list[int] = []
    for tok in cast(Iterable[Any], raw_ids):
        if isinstance(tok, bool) or not isinstance(tok, int):
            raise ValueError(f"tokenizer returned non-integer token id: {tok!r}")
        ids.append(tok)
    return ids


def encode_record(
    tokenizer: Any,
    record: Mapping[str, Any],
    max_length: int = 16384,
    max_state_tokens: int | None = None,
    specials: Sequence[str] = DEFAULT_SPECIALS,
) -> EncodedRecord:
    """Assemble prompt tokens and track question/option token spans without a leading BOS.

    Piece-by-piece encodes system prompt, STATE, SCHEMA FIELDS, each question instruction and allowed option, and the
    assistant decision suffix. If the total exceeds max_length, state tokens are truncated from the right; if the
    fixed prefix + schema + suffix already exceeds max_length, raises ValueError.
    """
    max_len = _require_int(max_length, "max_length", min_value=1)
    state_cap = _require_int(max_state_tokens, "max_state_tokens", min_value=0) if max_state_tokens is not None else None
    validate_record_schema(record)
    schema_ids = _encode_piece(tokenizer, "\n\nSCHEMA FIELDS:\n")
    questions: list[EncodedQuestion] = []
    for question_index, (question_id, question) in enumerate(record["questions"].items()):
        q_path = format_jsonpath(("questions", str(question_id)))
        schema_ids.extend(
            _encode_piece(
                tokenizer,
                f"\nFIELD {question_index + 1}\nID: {question_id}\nTYPE: {question['type']}\nINSTRUCTION: ",
            )
        )
        question_start = len(schema_ids)
        instructions = question.get("instructions")
        if instructions is None or instructions == "":
            instructions = str(question_id)
        schema_ids.extend(_encode_piece(tokenizer, render(instructions)))
        question_end = len(schema_ids)
        schema_ids.extend(_encode_piece(tokenizer, "\nALLOWED OPTIONS:\n"))

        option_spans: list[tuple[int, int]] = []
        option_ids: list[str] = []
        for option_index, (option_id, description) in enumerate(question_options(question, path=q_path)):
            schema_ids.extend(_encode_piece(tokenizer, f"OPTION {option_index + 1}: "))
            option_start = len(schema_ids)
            semantics: dict[str, Any] = {"option_id": option_id}
            if description is not None:
                semantics["description"] = description
            schema_ids.extend(_encode_piece(tokenizer, render(semantics)))
            option_spans.append((option_start, len(schema_ids)))
            option_ids.append(option_id)
            schema_ids.extend(_encode_piece(tokenizer, "\n"))
        schema_ids.extend(_encode_piece(tokenizer, "END FIELD\n"))
        questions.append(
            EncodedQuestion(
                question_id=str(question_id),
                question_type=QUESTION_TYPES[str(question["type"])],
                question_span=(question_start, question_end),
                option_spans=tuple(option_spans),
                option_ids=tuple(option_ids),
            )
        )

    prefix_ids = _encode_piece(
        tokenizer,
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\nSTATE:\n",
        specials=specials,
    )
    suffix_ids = _encode_piece(
        tokenizer,
        "\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nJOINT SCHEMA DECISIONS:",
        specials=specials,
    )
    state_ids = _encode_piece(tokenizer, render(record["state"]))
    if state_cap is not None:
        state_ids = state_ids[:state_cap]
    fixed_length = len(prefix_ids) + len(schema_ids) + len(suffix_ids)
    if fixed_length > max_len:
        raise ValueError(f"schema requires {fixed_length} tokens before state; maximum is {max_len}")
    state_ids = state_ids[: max_len - fixed_length]
    schema_offset = len(prefix_ids) + len(state_ids)

    shifted_questions = tuple(
        EncodedQuestion(
            question_id=q.question_id,
            question_type=q.question_type,
            question_span=(q.question_span[0] + schema_offset, q.question_span[1] + schema_offset),
            option_spans=tuple((s + schema_offset, e + schema_offset) for s, e in q.option_spans),
            option_ids=q.option_ids,
        )
        for q in questions
    )
    input_ids = tuple(prefix_ids + state_ids + schema_ids + suffix_ids)
    if not input_ids or not shifted_questions:
        raise ValueError("record produced no model input or questions")
    return EncodedRecord(
        input_ids=input_ids,
        questions=shifted_questions,
        record_id=str(record.get("id", "unknown")),
    )


def option_rows(output_embedding: Any, record: EncodedRecord) -> list[NDArray[np.float32]]:
    """Average the output-embedding (lm_head) float32 rows over each option's token span.

    output_embedding: either a 2D array (vocab, dim), a callable(token_id) -> float32 (dim,), or a Llama model whose
    embedding(token, table=model.wcls) reads float32 rows from float32/float16/quantized storage.
    Returns a list of float32 arrays of shape (n_options, dim), one per question in record.questions.
    """
    if output_embedding is None:
        raise ValueError("output_embedding must not be None")

    row_of: Callable[[int], NDArray[np.float32]]
    if hasattr(output_embedding, "embedding") and hasattr(output_embedding, "wcls"):
        row_of = lambda tok: np.asarray(output_embedding.embedding(tok, table=output_embedding.wcls), dtype=np.float32)
    elif callable(output_embedding):
        row_of = lambda tok: np.asarray(output_embedding(tok), dtype=np.float32)
    else:
        def _index_row(tok: int) -> NDArray[np.float32]:
            if tok < 0:
                raise IndexError(f"negative token id {tok} is not allowed")
            return np.asarray(output_embedding[tok], dtype=np.float32)

        row_of = _index_row

    total_tokens = len(record.input_ids)
    lexical_options: list[NDArray[np.float32]] = []
    for question in record.questions:
        if not question.option_spans:
            raise ValueError(f"question {question.question_id!r} has no option spans")
        vectors: list[NDArray[np.float32]] = []
        for start, end in question.option_spans:
            if start < 0 or end < start or end > total_tokens:
                raise ValueError(
                    f"option span ({start}, {end}) in question {question.question_id!r} "
                    f"is out of bounds for {total_tokens} tokens"
                )
            token_ids = record.input_ids[start:end]
            if not token_ids:
                raise ValueError(f"option span ({start}, {end}) in question {question.question_id!r} is empty")
            fetched: list[NDArray[np.float32]] = []
            for tok in token_ids:
                row = row_of(int(tok))
                if row.ndim != 1 or row.size == 0:
                    raise ValueError(f"output_embedding row for token {tok} must be non-empty 1D, got shape {row.shape}")
                if not np.all(np.isfinite(row)):
                    raise ValueError(f"output_embedding row for token {tok} contains non-finite values")
                fetched.append(row)
            rows = np.stack(fetched, axis=0)
            vectors.append(rows.mean(axis=0, dtype=np.float32))
        lexical_options.append(np.stack(vectors, axis=0))
    return lexical_options


__all__ = [
    "DEFAULT_SPECIALS",
    "QUESTION_TYPES",
    "SYSTEM_PROMPT",
    "EncodedQuestion",
    "EncodedRecord",
    "SchemaValidationError",
    "encode_record",
    "format_jsonpath",
    "option_rows",
    "question_options",
    "render",
    "validate_record_schema",
]
