"""tests/unit/test_quantize_ppl_bench_t1146.py (T1146): Unit tests for scripts/quantize.py
lightweight PPL degradation benchmark mode across int8, int6, Q4_K, and Q6_K.
"""

from __future__ import annotations

import json

import pytest

from scripts import quantize as quantize_script


def test_run_ppl_bench_all_four_formats_pass_and_stay_fast() -> None:
    report = quantize_script.run_ppl_bench()
    assert report["passed"] is True
    assert report["elapsed_ms"] < 5000.0
    assert [r["format"] for r in report["results"]] == ["int8", "int6", "q4_k", "q6_k"]

    by_fmt = {r["format"]: r for r in report["results"]}
    for fmt in ("int8", "int6", "q4_k", "q6_k"):
        row = by_fmt[fmt]
        assert row["passed"] is True
        assert row["ppl_quant"] > 0.0
        assert abs(row["ppl_delta_pct"]) <= row["max_allowed_delta_pct"]

    # Higher precision formats should have smaller logit error than Q4_K
    assert by_fmt["int8"]["max_logit_abs_err"] < by_fmt["q4_k"]["max_logit_abs_err"]
    assert by_fmt["q6_k"]["max_logit_abs_err"] < by_fmt["q4_k"]["max_logit_abs_err"]


def test_run_ppl_bench_flags_regression_on_tight_budget_and_cli_json(capsys: pytest.CaptureFixture[str]) -> None:
    # CLI --bench-ppl --json succeeds with default thresholds
    rc = quantize_script.main(["--bench-ppl", "--json", "--bench-formats", "int8,q6_k"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is True
    assert len(payload["results"]) == 2

    # Impossible negative delta budget must fail with exit code 1
    rc_fail = quantize_script.main(["--bench-ppl", "--bench-formats", "q4_k", "--max-ppl-delta", "-50.0"])
    assert rc_fail == 1


def test_run_ppl_bench_validation_errors() -> None:
    with pytest.raises(ValueError, match="multiple of 256"):
        quantize_script.run_ppl_bench(dim=128)
    with pytest.raises(ValueError, match="Unsupported format"):
        quantize_script.run_ppl_bench(formats=("int3",))
