"""tests/unit/test_quant_quality.py (T923.3.1):
Unit tests for quantization quality metrics (Perplexity, chrF, BLEU, exact-match),
schema validation, regression detection thresholds, and Markdown diff reporting.
"""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from tests.eval.quant_quality import (
    DEFAULT_BASELINE,
    DEFAULT_DATASET,
    QUANT_FORMATS,
    check_regression,
    compute_bleu,
    compute_chrf,
    compute_exact_match,
    compute_perplexity,
    render_markdown_report,
    run_synthetic_suite,
    validate_eval_result,
)


class TestQuantMetrics:
    def test_perplexity_perfect_vs_noisy_logits(self) -> None:
        perfect = np.full((3, 8), -10.0, dtype=np.float32)
        for i, tid in enumerate([1, 3, 5]):
            perfect[i, tid] = 10.0
        ppl_perfect = compute_perplexity(perfect, [1, 3, 5])
        assert ppl_perfect == pytest.approx(1.0, abs=1e-4)

        uniform = np.zeros((3, 8), dtype=np.float32)
        ppl_uniform = compute_perplexity(uniform, [1, 3, 5])
        assert ppl_uniform == pytest.approx(8.0, abs=1e-4)

        with pytest.raises(ValueError):
            compute_perplexity(uniform, [1, 3])
        with pytest.raises(ValueError):
            compute_perplexity(uniform, [1, 3, 99])

    def test_chrf_bleu_and_exact_match(self) -> None:
        assert compute_chrf("東京です。", "東京です。") == 100.0
        assert compute_chrf("", "東京です。") == 0.0
        assert 50.0 < compute_chrf("東京です", "東京です。") < 95.0

        assert compute_bleu("It is sunny today.", "It is sunny today.") == 100.0
        assert compute_bleu("", "It is sunny today.") == 0.0

        assert compute_exact_match(["a", " b "], ["a", "b"]) == 1.0
        assert compute_exact_match(["a", "c"], ["a", "b"]) == 0.5


class TestRegressionDetection:
    def test_baseline_passes_and_degradation_triggers_regression(self) -> None:
        dataset = json.loads(Path(DEFAULT_DATASET).read_text(encoding="utf-8"))
        baseline = json.loads(Path(DEFAULT_BASELINE).read_text(encoding="utf-8"))
        current = run_synthetic_suite(dataset)

        validate_eval_result(current)
        assert set(current["formats"].keys()) == set(QUANT_FORMATS)
        assert check_regression(current, baseline) == []

        # Inject Perplexity regression + chrF drop on Q4_K
        degraded = deepcopy(current)
        degraded["formats"]["Q4_K"]["perplexity"] *= 1.25
        degraded["formats"]["Q4_K"]["chrf"] -= 5.0
        degraded["formats"]["MXFP4"]["exact_match"] -= 0.25

        regs = check_regression(degraded, baseline)
        metrics_hit = {(r["format"], r["metric"]) for r in regs}
        assert ("Q4_K", "perplexity") in metrics_hit
        assert ("Q4_K", "chrf") in metrics_hit
        assert ("MXFP4", "exact_match") in metrics_hit

        md = render_markdown_report(degraded, baseline, regs)
        assert "| `Q4_K` |" in md
        assert "REGRESSION" in md

    def test_schema_validation_rejects_malformed(self) -> None:
        with pytest.raises(ValueError):
            validate_eval_result({"schema_version": 999, "formats": {}})
        with pytest.raises(ValueError):
            validate_eval_result({"schema_version": 1, "formats": {"Q8_0": {"perplexity": 0.5, "exact_match": 1.0, "chrf": 100.0, "bleu": 100.0, "num_items": 1}}})
