"""Unit tests for engine/decide.py metrics, JSONL batch evaluation, and CSV/JSON export (T954.3.1)."""

from __future__ import annotations

import csv
import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "python"))

from engine.decide import (
    evaluate_decision_with_metrics,
    evaluate_jsonl_batch,
    export_batch_csv,
    export_batch_json,
)


def _dummy_eval_fn(record: dict, temperature: float) -> dict:
    """Deterministic evaluator returning temperature-sensitive probabilities."""
    state = str(record.get("state", "")).lower()
    if "refund" in state:
        probs = [0.85, 0.10, 0.05] if temperature <= 1.0 else [0.55, 0.25, 0.20]
    else:
        probs = [0.15, 0.70, 0.15]
    return {"questions": [{"name": "action", "probabilities": probs}]}


SAMPLE_JSONL = "\n".join(
    [
        json.dumps(
            {
                "state": {"ticket": "Customer asks for a refund"},
                "questions": [
                    {
                        "name": "action",
                        "type": "choice",
                        "options": ["Approve refund", "Request details", "Escalate"],
                    }
                ],
            }
        ),
        "{broken json line",
        json.dumps(
            {
                "state": {"ticket": "Missing order number"},
                "questions": [
                    {
                        "name": "action",
                        "type": "choice",
                        "options": ["Approve refund", "Request details", "Escalate"],
                    }
                ],
            }
        ),
        "[1, 2, 3]",
    ]
)


def test_evaluate_jsonl_batch_aggregation_and_malformed_line_resilience():
    ticks: list[tuple[int, int]] = []
    batch = evaluate_jsonl_batch(
        None,
        SAMPLE_JSONL,
        temperature=1.0,
        on_progress=lambda done, total: ticks.append((done, total)),
        eval_fn=_dummy_eval_fn,
    )

    assert batch["total_lines"] == 4
    assert batch["evaluated_count"] == 2
    assert batch["error_count"] == 2
    assert batch["cancelled"] is False
    assert ticks == [(1, 4), (2, 4), (3, 4), (4, 4)]
    assert batch["choice_distribution"] == {
        "action": {"Approve refund": 1, "Request details": 1}
    }
    assert 0.7 <= batch["avg_confidence"] <= 0.85
    assert batch["avg_latency_ms"] >= 0.0
    assert [err["line"] for err in batch["errors"]] == [2, 4]


def test_evaluate_jsonl_batch_cancellation():
    calls = {"n": 0}

    def cancel_after_one() -> bool:
        return calls["n"] >= 1

    def counting_eval(record: dict, temp: float) -> dict:
        calls["n"] += 1
        return _dummy_eval_fn(record, temp)

    batch = evaluate_jsonl_batch(
        None,
        SAMPLE_JSONL,
        cancel_check=cancel_after_one,
        eval_fn=counting_eval,
    )
    assert batch["cancelled"] is True
    assert batch["evaluated_count"] == 1


def test_export_batch_csv_and_json_roundtrip():
    batch = evaluate_jsonl_batch(None, SAMPLE_JSONL, eval_fn=_dummy_eval_fn)

    csv_text = export_batch_csv(batch)
    rows = list(csv.DictReader(io.StringIO(csv_text)))
    assert len(rows) == 2
    assert rows[0]["question"] == "action"
    assert rows[0]["top_choice"] == "Approve refund"
    probs = json.loads(rows[0]["probabilities_json"])
    assert abs(sum(probs.values()) - 1.0) < 1e-5

    json_text = export_batch_json(batch)
    parsed = json.loads(json_text)
    assert parsed["evaluated_count"] == 2
    assert parsed["error_count"] == 2


def test_evaluate_decision_with_metrics_using_fake_joint_head():
    import numpy as np

    class FakeTokenizer:
        def encode(self, text: str, specials=()) -> list[int]:
            return [1, 2, 3, 4]

    class FakeModel:
        tokenizer = FakeTokenizer()

        def hidden_states(self, ids: list[int], pos: int = 0) -> np.ndarray:
            return np.ones((len(ids), 4), dtype=np.float32)

        class weights:
            token_embedding_table = np.ones((16, 4), dtype=np.float32)

    class FakeJointHead:
        def probabilities(self, _hs, _enc, _lex) -> dict:
            return {"action": {"Approve": 0.75, "Reject": 0.25}}

    record = {
        "state": "Refund request",
        "questions": {"action": {"type": "choice", "prompt": "Next?", "criteria": {"Approve": "Approve refund", "Reject": "Reject refund"}}},
    }
    res = evaluate_decision_with_metrics(
        FakeModel(),
        record,
        head_kind="joint",
        head=FakeJointHead(),
        temperature=1.0,
    )
    assert res["head_kind"] == "joint"
    assert res["latency_ms"] >= 0.0
    assert abs(res["confidence"] - 0.75) < 1e-5
    assert res["questions"][0]["top_choice"] == "Approve"
