# tests/unit/test_engine_schema_record_resilience.py (T1668): resilience & boundary tests for engine.schema_record.
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
from engine.schema_record import (
    DEFAULT_SPECIALS,
    QUESTION_TYPES,
    SYSTEM_PROMPT,
    EncodedQuestion,
    EncodedRecord,
    SchemaValidationError,
    encode_record,
    format_jsonpath,
    option_rows,
    question_options,
    render,
    validate_record_schema,
)


def _byte_tok(text: str) -> list[int]:
    return list(text.encode("utf-8"))


class _EncodeMethodTokenizer:
    def __init__(self) -> None:
        self.seen_specials: list[tuple[str, ...]] = []

    def encode(self, text: str, specials: tuple[str, ...] | list[str] = ()) -> list[int]:
        self.seen_specials.append(tuple(specials))
        return list(text.encode("utf-8"))


def _sample_record() -> dict[str, Any]:
    return {
        "id": "rec-42",
        "state": {"user": "alice", "score": 7},
        "questions": {
            "is_valid": {"type": "noul", "instructions": "Is the input valid?"},
            "mood": {
                "type": "choice",
                "instructions": "Select mood",
                "criteria": {"sad": "unhappy", "happy": "cheerful"},
            },
            "rating": {
                "type": "score",
                "criteria": ["low", "medium", "high"],
            },
        },
    }


def test_format_jsonpath_segments_and_escaping() -> None:
    assert format_jsonpath([]) == "$"
    assert format_jsonpath(["questions", "mood", "type"]) == "$.questions.mood.type"
    assert format_jsonpath(["items", 0, "name"]) == "$.items[0].name"
    assert format_jsonpath(["a.b", "c'd", "e\\f"]) == "$['a.b']['c\\'d']['e\\\\f']"
    # bool must be treated as a string key, not an array index
    assert format_jsonpath([True, False]) == "$.True.False"


def test_validate_record_schema_error_paths() -> None:
    with pytest.raises(SchemaValidationError) as exc:
        validate_record_schema(["not", "a", "dict"])
    assert exc.value.path == "$"

    with pytest.raises(SchemaValidationError) as exc:
        validate_record_schema({"questions": {"q1": {"type": "noul"}}})
    assert exc.value.path == "$.state"

    for bad_questions in (None, {}, [], "bad"):
        with pytest.raises(SchemaValidationError) as exc:
            validate_record_schema({"state": "ok", "questions": bad_questions})
        assert exc.value.path == "$.questions"

    with pytest.raises(SchemaValidationError) as exc:
        validate_record_schema({"state": "ok", "questions": {"q.1": "not-a-dict"}})
    assert exc.value.path == "$.questions['q.1']"

    with pytest.raises(SchemaValidationError) as exc:
        validate_record_schema({"state": "ok", "questions": {"q1": {}}})
    assert exc.value.path == "$.questions.q1.type"

    for bad_type in ("unknown", 123, None, True):
        with pytest.raises(SchemaValidationError) as exc:
            validate_record_schema({"state": "ok", "questions": {"q1": {"type": bad_type}}})
        assert exc.value.path == "$.questions.q1.type"

    with pytest.raises(SchemaValidationError) as exc:
        validate_record_schema({"state": "ok", "questions": {"q1": {"type": "noul", "criteria": ["bad"]}}})
    assert exc.value.path == "$.questions.q1.criteria"

    for bad_choice in (None, {}, ["a"]):
        with pytest.raises(SchemaValidationError) as exc:
            validate_record_schema({"state": "ok", "questions": {"q1": {"type": "choice", "criteria": bad_choice}}})
        assert exc.value.path == "$.questions.q1.criteria"

    for bad_score in (None, [], (), {"0": "a"}):
        with pytest.raises(SchemaValidationError) as exc:
            validate_record_schema({"state": "ok", "questions": {"q1": {"type": "score", "criteria": bad_score}}})
        assert exc.value.path == "$.questions.q1.criteria"


def test_render_deterministic_and_rejects_non_finite() -> None:
    assert render("plain text") == "plain text"
    assert render({"b": 2, "a": 1}) == '{"a":1,"b":2}'
    assert render(["日本語", 1]) == '["日本語",1]'
    for bad in (float("nan"), float("inf"), float("-inf"), {"x": math.nan}, [math.inf]):
        with pytest.raises(ValueError):
            render(bad)


def test_question_options_normal_and_invalid() -> None:
    noul_default = question_options({"type": "noul"})
    assert [k for k, _ in noul_default] == ["true", "false"]

    noul_override = question_options({"type": "noul", "criteria": {"true": "yes!"}})
    assert noul_override[0] == ("true", "yes!")
    assert noul_override[1][0] == "false"

    choice_opts = question_options({"type": "choice", "criteria": {"z": "last", "a": "first"}})
    assert choice_opts == [("a", "first"), ("z", "last")]

    score_opts = question_options({"type": "score", "criteria": ("low", "high")})
    assert score_opts == [("0", "low"), ("1", "high")]

    with pytest.raises(SchemaValidationError) as exc:
        question_options("not-a-mapping", path="$.questions.q")
    assert exc.value.path == "$.questions.q"

    with pytest.raises(SchemaValidationError) as exc:
        question_options({}, path="$.questions.q")
    assert exc.value.path == "$.questions.q.type"

    with pytest.raises(SchemaValidationError) as exc:
        question_options({"type": 99}, path="$.questions.q")
    assert exc.value.path == "$.questions.q.type"


def test_encode_record_normal_truncation_and_guards() -> None:
    rec = _sample_record()
    tok = _EncodeMethodTokenizer()
    encoded = encode_record(tok, rec, max_length=4096)
    assert encoded.record_id == "rec-42"
    assert len(encoded.questions) == 3
    assert [q.question_id for q in encoded.questions] == ["is_valid", "mood", "rating"]
    assert [q.question_type for q in encoded.questions] == [
        QUESTION_TYPES["noul"],
        QUESTION_TYPES["choice"],
        QUESTION_TYPES["score"],
    ]
    assert DEFAULT_SPECIALS in tok.seen_specials
    assert SYSTEM_PROMPT.startswith("Read the complete state")

    # Truncating state with max_state_tokens=0 still keeps valid shifted spans
    encoded_zero_state = encode_record(_byte_tok, rec, max_length=4096, max_state_tokens=0)
    assert len(encoded_zero_state.input_ids) < len(encoded.input_ids)
    for q in encoded_zero_state.questions:
        assert 0 <= q.question_span[0] < q.question_span[1] <= len(encoded_zero_state.input_ids)
        for s, e in q.option_spans:
            assert 0 <= s < e <= len(encoded_zero_state.input_ids)

    # max_length too small for fixed prompt + schema + suffix
    with pytest.raises(ValueError, match="schema requires"):
        encode_record(_byte_tok, rec, max_length=10)

    # Boundary & type guards on max_length and max_state_tokens
    for bad_max_len in (0, -5, True, False, 12.5, "100"):
        with pytest.raises(ValueError, match="max_length"):
            encode_record(_byte_tok, rec, max_length=bad_max_len)  # type: ignore[arg-type]

    for bad_state_cap in (-1, -100, True, False, 1.5, "10"):
        with pytest.raises(ValueError, match="max_state_tokens"):
            encode_record(_byte_tok, rec, max_state_tokens=bad_state_cap)  # type: ignore[arg-type]

    # Invalid tokenizer objects
    with pytest.raises(TypeError, match="tokenizer"):
        encode_record(object(), rec)

    with pytest.raises(ValueError, match="non-integer token id"):
        encode_record(lambda _text: [True, 1], rec)

    with pytest.raises(ValueError, match="non-integer token id"):
        encode_record(lambda _text: ["not-an-int"], rec)


def test_option_rows_all_backends_and_boundary_guards() -> None:
    rec = encode_record(_byte_tok, _sample_record(), max_length=4096)
    vocab = np.arange(256 * 4, dtype=np.float32).reshape(256, 4)

    # 1. 2D ndarray backend
    from_array = option_rows(vocab, rec)
    assert len(from_array) == 3
    assert from_array[0].shape == (2, 4)
    assert from_array[1].shape == (2, 4)
    assert from_array[2].shape == (3, 4)
    assert all(arr.dtype == np.float32 for arr in from_array)

    # 2. Callable backend
    from_callable = option_rows(lambda tok: vocab[tok], rec)
    for a, b in zip(from_array, from_callable, strict=True):
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-6)

    # 3. Model-like object with .embedding(tok, table=model.wcls)
    class _FakeModel:
        def __init__(self, table: np.ndarray) -> None:
            self.wcls = table

        def embedding(self, tok: int, *, table: np.ndarray) -> np.ndarray:
            return table[tok]

    from_model = option_rows(_FakeModel(vocab), rec)
    for a, b in zip(from_array, from_model, strict=True):
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-6)

    # None output_embedding rejected
    with pytest.raises(ValueError, match="must not be None"):
        option_rows(None, rec)

    # Negative token id rejected for array indexing
    neg_record = EncodedRecord(
        input_ids=(-1, 2),
        questions=(
            EncodedQuestion(
                question_id="q",
                question_type=0,
                question_span=(0, 1),
                option_spans=((0, 1),),
                option_ids=("true",),
            ),
        ),
        record_id="neg",
    )
    with pytest.raises(IndexError, match="negative token id"):
        option_rows(vocab, neg_record)

    # Empty option_spans rejected
    no_spans_record = EncodedRecord(
        input_ids=(1, 2, 3),
        questions=(
            EncodedQuestion(
                question_id="q",
                question_type=0,
                question_span=(0, 1),
                option_spans=(),
                option_ids=(),
            ),
        ),
        record_id="no-spans",
    )
    with pytest.raises(ValueError, match="no option spans"):
        option_rows(vocab, no_spans_record)

    # Out-of-bounds and empty spans rejected
    for bad_span in ((-1, 1), (0, 10), (2, 1), (1, 1)):
        bad_span_record = EncodedRecord(
            input_ids=(1, 2, 3),
            questions=(
                EncodedQuestion(
                    question_id="q",
                    question_type=0,
                    question_span=(0, 1),
                    option_spans=(bad_span,),
                    option_ids=("true",),
                ),
            ),
            record_id="bad-span",
        )
        with pytest.raises(ValueError, match="option span"):
            option_rows(vocab, bad_span_record)

    # Non-1D / empty embedding row rejected
    simple_record = EncodedRecord(
        input_ids=(1, 2),
        questions=(
            EncodedQuestion(
                question_id="q",
                question_type=0,
                question_span=(0, 1),
                option_spans=((0, 2),),
                option_ids=("true",),
            ),
        ),
        record_id="simple",
    )
    with pytest.raises(ValueError, match="non-empty 1D"):
        option_rows(lambda _tok: np.zeros((2, 2), dtype=np.float32), simple_record)
    with pytest.raises(ValueError, match="non-empty 1D"):
        option_rows(lambda _tok: np.zeros((0,), dtype=np.float32), simple_record)

    # NaN / Inf embedding row rejected
    with pytest.raises(ValueError, match="non-finite"):
        option_rows(lambda _tok: np.array([1.0, np.nan], dtype=np.float32), simple_record)
    with pytest.raises(ValueError, match="non-finite"):
        option_rows(lambda _tok: np.array([np.inf, 0.0], dtype=np.float32), simple_record)
