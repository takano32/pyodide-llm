# engine/schema_record.py (T320, T1230): input assembly (encode_record), JSONPath schema validation,
# and option lexical row lookup shared by typed decision models (NeoHorse-Jev-4B, T336; Clef-Flash, T316).
# Ported from Cloudflare/clef-flash's joint_schema_model.py.
from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

SYSTEM_PROMPT = (
    "Read the complete state and schema. Decide every field jointly. Each answer "
    "must be exactly one of that field's allowed options."
)
QUESTION_TYPES = {"noul": 0, "choice": 1, "score": 2}
DEFAULT_SPECIALS = ("<|im_start|>", "<|im_end|>")
_SIMPLE_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def format_jsonpath(segments: Sequence[str | int]) -> str:
    """Format a sequence of object keys / array indices as a JSONPath string (e.g. $.questions.mood.type)."""
    parts = ["$"]
    for seg in segments:
        if isinstance(seg, int):
            parts.append(f"[{seg}]")
        elif _SIMPLE_IDENT_RE.match(seg):
            parts.append(f".{seg}")
        else:
            escaped = seg.replace("\\", "\\\\").replace("'", "\\'")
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
    if "state" not in record:
        raise SchemaValidationError("$.state", "missing required field 'state'")
    questions = record.get("questions")
    if not isinstance(questions, Mapping) or not questions:
        raise SchemaValidationError("$.questions", "'questions' must be a non-empty object")

    for qid, question in questions.items():
        q_seg = str(qid)
        q_path = format_jsonpath(("questions", q_seg))
        if not isinstance(question, Mapping):
            raise SchemaValidationError(q_path, "question entry must be an object")
        if "type" not in question:
            raise SchemaValidationError(format_jsonpath(("questions", q_seg, "type")), "missing required field 'type'")
        qtype = question["type"]
        if not isinstance(qtype, str) or qtype not in QUESTION_TYPES:
            raise SchemaValidationError(
                format_jsonpath(("questions", q_seg, "type")),
                f"Unknown question type: {qtype!r} (expected one of {sorted(QUESTION_TYPES)})",
            )
        c_path = format_jsonpath(("questions", q_seg, "criteria"))
        criteria = question.get("criteria")
        if qtype == "noul":
            if criteria is not None and not isinstance(criteria, Mapping):
                raise SchemaValidationError(c_path, "noul 'criteria' must be an object when provided")
        elif qtype == "choice":
            if not isinstance(criteria, Mapping) or not criteria:
                raise SchemaValidationError(c_path, "choice 'criteria' must be a non-empty object")
        elif qtype == "score" and (not isinstance(criteria, (list, tuple)) or not criteria):
            raise SchemaValidationError(c_path, "score 'criteria' must be a non-empty list")


def render(value):
    """Render a state, instruction, or option semantics payload deterministically (compact sorted JSON for non-strings)."""
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def question_options(question, *, path: str = "$"):
    """Return ordered (option_id, description) pairs for a noul, choice, or score question."""
    if not isinstance(question, Mapping):
        raise SchemaValidationError(path, "question entry must be an object")
    if "type" not in question:
        raise SchemaValidationError(f"{path}.type", "missing required field 'type'")
    question_type = str(question["type"])
    if question_type not in QUESTION_TYPES:
        raise SchemaValidationError(f"{path}.type", f"Unknown question type: {question_type!r}")
    if question_type == "noul":
        raw_criteria = question.get("criteria")
        if raw_criteria is not None and not isinstance(raw_criteria, Mapping):
            raise SchemaValidationError(f"{path}.criteria", "noul 'criteria' must be an object when provided")
        criteria = {
            "true": "The proposition is true or the answer is yes.",
            "false": "The proposition is false or the answer is no.",
        }
        criteria.update(raw_criteria or {})
        return [(key, criteria[key]) for key in ("true", "false")]
    if question_type == "choice":
        raw_criteria = question.get("criteria")
        if not isinstance(raw_criteria, Mapping) or not raw_criteria:
            raise SchemaValidationError(f"{path}.criteria", "choice 'criteria' must be a non-empty object")
        return sorted((str(key), value) for key, value in raw_criteria.items())
    raw_criteria = question.get("criteria")
    if not isinstance(raw_criteria, (list, tuple)) or not raw_criteria:
        raise SchemaValidationError(f"{path}.criteria", "score 'criteria' must be a non-empty list")
    return [(str(index), value) for index, value in enumerate(raw_criteria)]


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


def _encode_piece(tokenizer, text, specials=()):
    """Encode one piece with no leading BOS (supports engine.Tokenizer or a callable(text) -> list[int])."""
    if hasattr(tokenizer, "encode"):
        return list(tokenizer.encode(text, specials=specials))
    return list(tokenizer(text))


def encode_record(tokenizer, record, max_length=16384, max_state_tokens=None, specials=DEFAULT_SPECIALS):
    """Assemble prompt tokens and track question/option token spans without a leading BOS.

    Piece-by-piece encodes system prompt, STATE, SCHEMA FIELDS, each question instruction and allowed option, and the
    assistant decision suffix. If the total exceeds max_length, state tokens are truncated from the right; if the
    fixed prefix + schema + suffix already exceeds max_length, raises ValueError.
    """
    validate_record_schema(record)
    schema_ids = _encode_piece(tokenizer, "\n\nSCHEMA FIELDS:\n")
    questions = []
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

        option_spans = []
        option_ids = []
        for option_index, (option_id, description) in enumerate(question_options(question, path=q_path)):
            schema_ids.extend(_encode_piece(tokenizer, f"OPTION {option_index + 1}: "))
            option_start = len(schema_ids)
            semantics = {"option_id": option_id}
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
    if max_state_tokens is not None:
        state_ids = state_ids[:max_state_tokens]
    fixed_length = len(prefix_ids) + len(schema_ids) + len(suffix_ids)
    if fixed_length > max_length:
        raise ValueError(f"schema requires {fixed_length} tokens before state; maximum is {max_length}")
    state_ids = state_ids[: max_length - fixed_length]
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


def option_rows(output_embedding, record):
    """Average the output-embedding (lm_head) float32 rows over each option's token span.

    output_embedding: either a 2D array (vocab, dim), a callable(token_id) -> float32 (dim,), or a Llama model whose
    embedding(token, table=model.wcls) reads float32 rows from float32/float16/quantized storage.
    Returns a list of float32 arrays of shape (n_options, dim), one per question in record.questions.
    """
    if hasattr(output_embedding, "embedding") and hasattr(output_embedding, "wcls"):
        row_of = lambda tok: output_embedding.embedding(tok, table=output_embedding.wcls)
    elif callable(output_embedding):
        row_of = lambda tok: np.asarray(output_embedding(tok), dtype=np.float32)
    else:
        row_of = lambda tok: np.asarray(output_embedding[tok], dtype=np.float32)

    lexical_options = []
    for question in record.questions:
        vectors = []
        for start, end in question.option_spans:
            token_ids = record.input_ids[start:end]
            if not token_ids:
                raise ValueError(f"option span ({start}, {end}) in question {question.question_id!r} is empty")
            rows = np.stack([row_of(int(tok)) for tok in token_ids], axis=0)
            vectors.append(rows.mean(axis=0, dtype=np.float32))
        lexical_options.append(np.stack(vectors, axis=0))
    return lexical_options
