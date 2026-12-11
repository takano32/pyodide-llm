"""tests/unit/test_decide_guards.py (T1612):
Unit test coverage, error guards, NaN/Inf probability sanitization, and boundary validation
for `src/python/engine/decide.py`.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src/python"))

from engine.decide import (
    _extract_question_summaries,
    _extract_vocab_index,
    _next_logits,
    evaluate_decision,
    evaluate_decision_constrained,
    evaluate_jsonl_batch,
    export_batch_csv,
    export_batch_json,
    validate_questions_payload,
)
from engine.grammar import SchemaError


class _VocabListTokenizer:
    eos_id = 0

    def __init__(self, vocab: list[str]) -> None:
        self.vocab = vocab

    def encode(self, _text: str) -> list[int]:
        return [1]


class _IdToTokenTokenizer:
    eos_token_id = 0
    vocab_size = 3

    def id_to_token(self, i: int) -> str:
        return ["<eos>", "{", "}"][i]


class _DecodeTokenizer:
    vocab_size = 2

    def decode(self, ids: list[int]) -> str:
        return ["a", "b"][ids[0]]


class _DummyGrammarModel:
    def __init__(self, vocab: list[str], preferred_sequence: list[int]) -> None:
        self.tokenizer = _VocabListTokenizer(vocab)
        self._seq = preferred_sequence
        self._step = 0

    def forward(self, _token: int, _pos: int) -> np.ndarray:
        logits = np.full(len(self.tokenizer.vocab), -10.0, dtype=np.float32)
        if self._step < len(self._seq):
            logits[self._seq[self._step]] = 10.0
        self._step += 1
        return logits


def test_extract_vocab_index_variants_and_invalid_tokenizer():
    vi1 = _extract_vocab_index(_VocabListTokenizer(["<eos>", "yes", "no"]))
    assert vi1.size == 3 and vi1.eos_token_id == 0

    vi2 = _extract_vocab_index(_IdToTokenTokenizer())
    assert vi2.size == 3 and vi2.vocab == ("<eos>", "{", "}")

    vi3 = _extract_vocab_index(_DecodeTokenizer())
    assert vi3.size == 2 and vi3.vocab == ("a", "b")

    with pytest.raises(ValueError, match="tokenizer must expose"):
        _extract_vocab_index(object())


def test_next_logits_forward_callable_and_invalid_model():
    class _ForwardObj:
        def forward(self, tok: int, pos: int) -> list[float]:
            return [float(tok), float(pos)]

    out1 = _next_logits(_ForwardObj(), 3, 5)
    assert out1.dtype == np.float32
    np.testing.assert_array_equal(out1, np.array([3.0, 5.0], dtype=np.float32))

    out2 = _next_logits(lambda tok, pos: [float(tok + pos)], 2, 4)
    np.testing.assert_array_equal(out2, np.array([6.0], dtype=np.float32))

    with pytest.raises(TypeError, match="forward"):
        _next_logits("not-a-model", 0, 0)


def test_evaluate_decision_argument_guards():
    model = _DummyGrammarModel(["<eos>", "{", "}"], [1, 2, 0])
    with pytest.raises(TypeError, match="record must be a dict"):
        evaluate_decision(model, "not-a-dict")  # type: ignore[arg-type]

    for bad_temp in (-0.1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="temperature must be a finite non-negative"):
            evaluate_decision(model, {"questions": []}, temperature=bad_temp)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="Unknown decision head_kind"):
        evaluate_decision(model, {"questions": []}, head_kind="nonexistent")

    for bad_max in (0, -1, True):
        with pytest.raises(ValueError, match="max_tokens must be a positive integer"):
            evaluate_decision_constrained(
                model,
                {"questions": []},
                json_schema={"type": "object", "properties": {}},
                max_tokens=bad_max,  # type: ignore[arg-type]
            )


def test_evaluate_decision_constrained_schema_error_and_fallback():
    vocab = ["<eos>", "{", '"a"', ":", "1", "}"]
    model = _DummyGrammarModel(vocab, [1, 2, 3, 4, 5, 0])
    bad_schema = {"type": "unsupported_type_xyz"}

    with pytest.raises(SchemaError):
        evaluate_decision_constrained(model, {"questions": []}, json_schema=bad_schema, fallback_unconstrained=False)

    res = evaluate_decision_constrained(
        _DummyGrammarModel(vocab, [1, 2, 3, 4, 5, 0]),
        {"questions": []},
        json_schema=bad_schema,
        fallback_unconstrained=True,
        max_tokens=16,
    )
    assert res["fallback_used"] is True
    assert res["constraint_applied"] is False
    assert res["valid"] is False
    assert res["fallback_reason"]


def test_extract_question_summaries_sanitizes_nan_inf_and_normalizes():
    record = {
        "questions": {
            "sentiment": {"type": "choice", "options": ["pos", "neg", "neu"]},
            "flag": {"type": "noul"},
            "parsed_only": {"type": "choice", "options": ["A", "B"]},
        }
    }
    raw_result = {
        "probabilities": {
            "sentiment": [float("nan"), float("inf"), -5.0],  # all invalid -> uniform fallback
            "flag": [0.2, 0.6],  # unnormalized -> [0.25, 0.75]
        },
        "parsed": {"parsed_only": "B"},
    }
    summaries, mean_conf = _extract_question_summaries(record, raw_result)
    assert len(summaries) == 3
    assert math.isfinite(mean_conf)

    # sentiment fell back cleanly to uniform 1/3 each (no NaN)
    sent = summaries[0]
    assert all(math.isfinite(p) for p in sent["probabilities"])
    assert math.isclose(sum(sent["probabilities"]), 1.0, rel_tol=1e-6)

    # flag normalized to [0.25, 0.75]
    flag = summaries[1]
    assert flag["top_choice"] == "no"
    assert math.isclose(flag["confidence"], 0.75, rel_tol=1e-6)

    # parsed_only picked B with confidence 1.0
    po = summaries[2]
    assert po["top_choice"] == "B" and po["confidence"] == 1.0


def test_evaluate_jsonl_batch_empty_errors_cancel_and_exports():
    # Empty batch is zero-division safe
    empty_res = evaluate_jsonl_batch(None, "   \n\n  ")
    assert empty_res["total_lines"] == 0
    assert empty_res["evaluated_count"] == 0
    assert empty_res["avg_confidence"] == 0.0
    assert empty_res["avg_latency_ms"] == 0.0

    # Mixed valid, malformed JSON, non-object JSON, and eval exception + progress callback
    jsonl = "\n".join(
        [
            json.dumps({"questions": [{"name": "q1", "options": ["yes", "no"]}]}),
            "{bad-json",
            "[1, 2, 3]",
            json.dumps({"questions": [{"name": "q1", "options": ["yes", "no"]}], "boom": True}),
            json.dumps({"questions": [{"name": "q1", "options": ["yes", "no"]}]}),
        ]
    )
    progress_calls: list[tuple[int, int]] = []

    def _eval(rec: dict, _temp: float) -> dict:
        if rec.get("boom"):
            raise RuntimeError("simulated boom")
        return {"probabilities": {"q1": [0.9, 0.1]}}

    batch = evaluate_jsonl_batch(
        None,
        jsonl,
        eval_fn=_eval,
        on_progress=lambda done, total: progress_calls.append((done, total)),
        cancel_check=lambda: len(progress_calls) >= 4,
    )
    assert batch["cancelled"] is True
    assert batch["total_lines"] == 5
    assert batch["evaluated_count"] == 1
    assert batch["error_count"] == 3
    assert batch["choice_distribution"] == {"q1": {"yes": 1}}

    csv_text = export_batch_csv(batch)
    assert "line,question,top_choice,confidence,latency_ms,probabilities_json" in csv_text
    assert "q1,yes," in csv_text
    parsed_json = json.loads(export_batch_json(batch))
    assert parsed_json["evaluated_count"] == 1


def test_validate_questions_payload_normalizes_and_rejects_bad_inputs():
    norm = validate_questions_payload([{"name": "q1", "type": "choice", "prompt": "Pick", "options": ["a", "b"]}])
    assert norm == [{"name": "q1", "type": "choice", "prompt": "Pick", "options": ["a", "b"], "nullable": False}]

    with pytest.raises(ValueError, match="JSON array"):
        validate_questions_payload({"name": "q1"})
    with pytest.raises(ValueError, match="object"):
        validate_questions_payload(["not-an-object"])
    with pytest.raises(ValueError, match="strings"):
        validate_questions_payload([{"name": 123, "type": "choice", "prompt": "x"}])
    with pytest.raises(ValueError, match="list of strings"):
        validate_questions_payload([{"name": "q1", "type": "choice", "prompt": "x", "options": [1, 2]}])
    with pytest.raises(ValueError, match="boolean"):
        validate_questions_payload([{"name": "q1", "type": "choice", "prompt": "x", "nullable": "yes"}])
