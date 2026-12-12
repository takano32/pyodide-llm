"""T1606: Resilience, boundary, and memory-limit unit tests for engine/benchmark_report.py."""

from __future__ import annotations

import math
from typing import Any

import pytest
from engine import benchmark_report as report_mod
from engine.benchmark_report import (
    MAX_BENCHMARK_ROWS,
    MAX_SAMPLES,
    QUICK_MAX_RAM_MB,
    aggregate_benchmark_runs,
    format_benchmark_markdown,
    quick_mode_budget_ok,
    summarize_samples,
)


class _HugeFakeSequence(list[Any]):
    """Lightweight sequence reporting an extreme length without allocating memory."""

    def __init__(self, reported_len: int) -> None:
        super().__init__()
        self._reported_len = reported_len

    def __len__(self) -> int:
        return self._reported_len


class TestSummarizeSamples:
    def test_empty_and_all_none_and_zero_samples(self) -> None:
        zero = {"median": 0.0, "min": 0.0, "max": 0.0, "spread": 0.0}
        assert summarize_samples([]) == zero
        assert summarize_samples([None, None]) == zero
        assert summarize_samples([0.0, 0.0, 0.0]) == zero

    def test_single_even_odd_and_none_mixed_samples(self) -> None:
        single = summarize_samples([42.0])
        assert single == {"median": 42.0, "min": 42.0, "max": 42.0, "spread": 0.0}

        even = summarize_samples([10.0, None, 20.0, 30.0, 40.0])
        assert even["median"] == pytest.approx(25.0)
        assert even["min"] == 10.0
        assert even["max"] == 40.0
        assert even["spread"] == pytest.approx(30.0 / 25.0)

    @pytest.mark.parametrize("bad_val", [math.nan, math.inf, -math.inf, -0.001, -10.0])
    def test_rejects_non_finite_and_negative_samples(self, bad_val: float) -> None:
        with pytest.raises(ValueError):
            summarize_samples([1.0, bad_val, 2.0])

    @pytest.mark.parametrize("bad_val", [True, False, "10.0", [1.0], {"v": 1.0}])
    def test_rejects_non_numeric_sample_elements(self, bad_val: Any) -> None:
        with pytest.raises(TypeError, match="must be a real number"):
            summarize_samples([1.0, bad_val])

    @pytest.mark.parametrize("bad_seq", [None, 123, "123", b"123", {"a": 1.0}])
    def test_rejects_non_sequence_values(self, bad_seq: Any) -> None:
        with pytest.raises(TypeError, match="must be a sequence"):
            summarize_samples(bad_seq)

    def test_rejects_extreme_sample_count(self) -> None:
        with pytest.raises(ValueError, match="exceeds maximum"):
            summarize_samples(_HugeFakeSequence(MAX_SAMPLES + 1))


class TestAggregateBenchmarkRuns:
    def test_empty_rows_and_default_section_and_none_metrics(self) -> None:
        empty = aggregate_benchmark_runs("quick", [])
        assert empty == {"mode": "quick", "section_count": 0, "row_count": 0, "sections": {}}

        agg = aggregate_benchmark_runs(
            "  everything  ",
            [
                {"name": "no-section", "tok_s": None, "ms": None},
                {"section": "", "name": "blank-section", "tok_s": 0.0, "ms": 0.0},
                {"section": "gpu", "name": "matvec", "tok_s": 120.5, "ms": 8.3, "ok": True},
            ],
        )
        assert agg["mode"] == "everything"
        assert agg["section_count"] == 2
        assert agg["row_count"] == 3
        assert len(agg["sections"]["general"]) == 2
        assert len(agg["sections"]["gpu"]) == 1

    @pytest.mark.parametrize("bad_mode", [None, 123, ["quick"]])
    def test_rejects_non_string_mode(self, bad_mode: Any) -> None:
        with pytest.raises(TypeError, match="mode must be str"):
            aggregate_benchmark_runs(bad_mode, [])

    @pytest.mark.parametrize("empty_mode", ["", "   ", "\t\n"])
    def test_rejects_empty_mode(self, empty_mode: str) -> None:
        with pytest.raises(ValueError, match="mode must not be empty"):
            aggregate_benchmark_runs(empty_mode, [])

    def test_rejects_invalid_rows_and_corrupted_metrics(self) -> None:
        with pytest.raises(TypeError, match="rows must be a sequence"):
            aggregate_benchmark_runs("quick", "not-rows")  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="must be a mapping"):
            aggregate_benchmark_runs("quick", ["not-a-dict"])  # type: ignore[list-item]
        with pytest.raises(ValueError, match="exceeds maximum"):
            aggregate_benchmark_runs("quick", _HugeFakeSequence(MAX_BENCHMARK_ROWS + 1))

        for bad_metric in (math.nan, math.inf, -1.0):
            with pytest.raises(ValueError):
                aggregate_benchmark_runs("quick", [{"name": "c", "tok_s": bad_metric}])
            with pytest.raises(ValueError):
                aggregate_benchmark_runs("quick", [{"name": "c", "ms": bad_metric}])
        with pytest.raises(TypeError):
            aggregate_benchmark_runs("quick", [{"name": "c", "tok_s": True}])


class TestFormatBenchmarkMarkdown:
    def test_empty_and_missing_sections_and_cell_sanitization(self) -> None:
        assert format_benchmark_markdown({}) == "# Benchmark Report (unknown)\n"
        assert format_benchmark_markdown({"mode": "quick", "sections": None}) == "# Benchmark Report (quick)\n"

        md = format_benchmark_markdown(
            {
                "mode": "quick",
                "sections": {
                    "cpu | simd": [
                        {"name": "case|a\nline2", "tok_s": None, "ms": 12.345, "ok": False},
                        {"name": None, "tok_s": 0.0, "ms": None},
                    ]
                },
            }
        )
        assert "## cpu \\| simd" in md
        assert "| case\\|a line2 | - | 12.35 | fail |" in md
        assert "| - | 0.00 | - | pass |" in md

    def test_rejects_malformed_summary_structures_and_extreme_rows(self) -> None:
        with pytest.raises(TypeError, match="summary must be a mapping"):
            format_benchmark_markdown(None)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="summary\\['sections'\\] must be a mapping"):
            format_benchmark_markdown({"sections": []})
        with pytest.raises(TypeError, match="rows must be a sequence"):
            format_benchmark_markdown({"sections": {"cpu": "bad"}})
        with pytest.raises(TypeError, match="must be a mapping"):
            format_benchmark_markdown({"sections": {"cpu": [123]}})
        with pytest.raises(ValueError, match="exceeds maximum"):
            format_benchmark_markdown({"sections": {"cpu": _HugeFakeSequence(MAX_BENCHMARK_ROWS + 1)}})
        with pytest.raises(ValueError, match="must be finite"):
            format_benchmark_markdown({"sections": {"cpu": [{"name": "x", "tok_s": math.nan}]}})
        with pytest.raises(ValueError, match="must be non-negative"):
            format_benchmark_markdown({"sections": {"cpu": [{"name": "x", "ms": -5.0}]}})


class TestQuickModeBudgetAndExports:
    def test_budget_boundaries_and_invalid_inputs(self) -> None:
        assert quick_mode_budget_ok(0.0) is True
        assert quick_mode_budget_ok(float(QUICK_MAX_RAM_MB)) is True
        assert quick_mode_budget_ok(float(QUICK_MAX_RAM_MB) + 0.01) is False
        assert quick_mode_budget_ok(100.0, max_ram_mb=100.0) is True
        assert quick_mode_budget_ok(100.1, max_ram_mb=100.0) is False

        for bad_est in (-1.0, math.nan, math.inf, -math.inf):
            with pytest.raises(ValueError):
                quick_mode_budget_ok(bad_est)
        for bad_budget in (0.0, -512.0, math.nan, math.inf):
            with pytest.raises(ValueError):
                quick_mode_budget_ok(128.0, max_ram_mb=bad_budget)
        with pytest.raises(TypeError):
            quick_mode_budget_ok(True)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            quick_mode_budget_ok(128.0, max_ram_mb="512")  # type: ignore[arg-type]

    def test_public_all_exports(self) -> None:
        for name in report_mod.__all__:
            assert hasattr(report_mod, name)
