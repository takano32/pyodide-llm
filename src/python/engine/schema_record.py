# engine/schema_record.py (T320): input assembly (encode_record) and option lexical row lookup shared by typed
# decision models (NeoHorse-Jev-4B, T336; Clef-Flash, T316). Ported from Cloudflare/clef-flash's joint_schema_model.py.
import json
from dataclasses import dataclass

import numpy as np

SYSTEM_PROMPT = (
    "Read the complete state and schema. Decide every field jointly. Each answer "
    "must be exactly one of that field's allowed options."
)
QUESTION_TYPES = {"noul": 0, "choice": 1, "score": 2}
DEFAULT_SPECIALS = ("<|im_start|>", "<|im_end|>")


def render(value):
    """Render a state, instruction, or option semantics payload deterministically (compact sorted JSON for non-strings)."""
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def question_options(question):
    """Return ordered (option_id, description) pairs for a noul, choice, or score question."""
    question_type = str(question["type"])
    if question_type not in QUESTION_TYPES:
        raise ValueError(f"Unknown question type: {question_type!r}")
    if question_type == "noul":
        criteria = {
            "true": "The proposition is true or the answer is yes.",
            "false": "The proposition is false or the answer is no.",
        }
        criteria.update(question.get("criteria") or {})
        return [(key, criteria[key]) for key in ("true", "false")]
    if question_type == "choice":
        return sorted((str(key), value) for key, value in question["criteria"].items())
    return [(str(index), value) for index, value in enumerate(question["criteria"])]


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
    schema_ids = _encode_piece(tokenizer, "\n\nSCHEMA FIELDS:\n")
    questions = []
    for question_index, (question_id, question) in enumerate(record["questions"].items()):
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
        for option_index, (option_id, description) in enumerate(question_options(question)):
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
