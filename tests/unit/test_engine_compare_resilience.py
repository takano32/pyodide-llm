"""T1610: Comprehensive resilience, boundary, and numeric-guard unit tests for engine.compare."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "python"))

from engine.compare import (
    CompareSession,
    LogitComparisonResult,
    ModelRunMetrics,
    ModelRunResult,
    compare_logits,
    compute_comparison_delta,
    compute_run_metrics,
    render_comparison_markdown,
    resolve_fair_seed,
)


def test_compare_logits_identical_perturbed_and_multidim() -> None:
    a = np.array([[1.0, 2.5, -0.5], [0.2, 0.8, 3.0]], dtype=np.float32)
    same = compare_logits(a, a.copy())
    assert isinstance(same, LogitComparisonResult)
    assert same.shape == (2, 3)
    assert same.max_abs_diff == 0.0
    assert same.mean_abs_diff == 0.0
    assert same.rmse == 0.0
    assert same.cosine_similarity == pytest.approx(1.0)
    assert same.top1_match is True
    assert same.within_tolerance is True

    # Small perturbation within tolerance
    b = a + 1e-6
    close = compare_logits(a, b, atol=1e-5, rtol=1e-4)
    assert close.within_tolerance is True
    assert close.top1_match is True
    assert close.max_abs_diff == pytest.approx(1e-6, rel=5e-2)

    # Opposite vectors -> cosine similarity -1.0, top1 mismatch, outside tolerance
    opp = compare_logits([1.0, 3.0], [-1.0, -3.0], atol=1e-5, rtol=1e-4)
    assert opp.cosine_similarity == pytest.approx(-1.0)
    assert opp.top1_match is False
    assert opp.within_tolerance is False


@pytest.mark.parametrize(
    "a,b,pattern",
    [
        ([], [], "empty"),
        (np.zeros((0, 4)), np.zeros((0, 4)), "empty"),
        ([1.0, 2.0], [1.0, 2.0, 3.0], "Shape mismatch"),
        ([[1.0, 2.0], [3.0, 4.0]], [1.0, 2.0, 3.0, 4.0], "Shape mismatch"),
        ([1.0, float("nan")], [1.0, 2.0], "NaN or Inf"),
        ([1.0, 2.0], [1.0, float("inf")], "NaN or Inf"),
        ([float("-inf"), 2.0], [1.0, 2.0], "NaN or Inf"),
    ],
)
def test_compare_logits_rejects_empty_mismatched_and_non_finite(a: Any, b: Any, pattern: str) -> None:
    with pytest.raises(ValueError, match=pattern):
        compare_logits(a, b)


def test_compare_logits_zero_norm_guard_and_opt_in() -> None:
    zeros = np.zeros(4, dtype=np.float32)
    nonzero = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)

    with pytest.raises(ValueError, match="Zero-norm"):
        compare_logits(zeros, nonzero)
    with pytest.raises(ValueError, match="Zero-norm"):
        compare_logits(zeros, zeros)

    res_allowed = compare_logits(zeros, nonzero, allow_zero_norm=True)
    assert res_allowed.cosine_similarity is None
    assert res_allowed.max_abs_diff == pytest.approx(4.0)

    res_both_zero = compare_logits(zeros, zeros, allow_zero_norm=True)
    assert res_both_zero.cosine_similarity is None
    assert res_both_zero.within_tolerance is True


@pytest.mark.parametrize("bad_tol", [-1e-5, float("nan"), float("inf"), float("-inf"), True, "1e-5"])
def test_compare_logits_rejects_invalid_tolerances(bad_tol: Any) -> None:
    with pytest.raises(ValueError, match="atol"):
        compare_logits([1.0, 2.0], [1.0, 2.0], atol=bad_tol)
    with pytest.raises(ValueError, match="rtol"):
        compare_logits([1.0, 2.0], [1.0, 2.0], rtol=bad_tol)


def test_resolve_fair_seed_boundaries_and_guards() -> None:
    assert resolve_fair_seed("hello", 0) == 0
    assert resolve_fair_seed("hello", 0xFFFF_FFFF) == 0x7FFF_FFFF
    s1 = resolve_fair_seed("こんにちは")
    s2 = resolve_fair_seed("こんにちは")
    assert s1 == s2 and 0 <= s1 <= 0x7FFF_FFFF

    with pytest.raises(TypeError, match="prompt must be a str"):
        resolve_fair_seed(123)  # type: ignore[arg-type]
    for bad_seed in (-1, True, False, 1.5, "42"):
        with pytest.raises(ValueError, match="seed"):
            resolve_fair_seed("hello", bad_seed)  # type: ignore[arg-type]


def test_compute_run_metrics_boundaries_and_guards() -> None:
    # Zero tokens
    m0 = compute_run_metrics(start_ms=10.0, first_token_ms=None, end_ms=10.0, tokens=0, memory_mb=0.0)
    assert m0.tokens_per_second == 0.0
    assert m0.ttft_ms is None
    assert m0.total_ms == 0.0
    assert m0.memory_mb == 0.0

    # Single token with zero elapsed time -> tok/s is None (no ZeroDivisionError)
    m1_zero = compute_run_metrics(start_ms=5.0, first_token_ms=5.0, end_ms=5.0, tokens=1)
    assert m1_zero.tokens_per_second is None
    assert m1_zero.ttft_ms == 0.0

    # Multiple tokens where first_token_ms == end_ms falls back to total_ms
    m_fallback = compute_run_metrics(start_ms=0.0, first_token_ms=500.0, end_ms=500.0, tokens=10)
    assert m_fallback.tokens_per_second == pytest.approx(20.0)

    # Guard rejections
    with pytest.raises(ValueError, match="start_ms"):
        compute_run_metrics(start_ms=float("nan"), first_token_ms=None, end_ms=10.0, tokens=1)
    with pytest.raises(ValueError, match="end_ms must be >= start_ms"):
        compute_run_metrics(start_ms=20.0, first_token_ms=None, end_ms=10.0, tokens=1)
    with pytest.raises(ValueError, match="first_token_ms must lie within"):
        compute_run_metrics(start_ms=10.0, first_token_ms=25.0, end_ms=20.0, tokens=2)
    with pytest.raises(ValueError, match="tokens"):
        compute_run_metrics(start_ms=0.0, first_token_ms=None, end_ms=10.0, tokens=-1)
    with pytest.raises(ValueError, match="memory_mb"):
        compute_run_metrics(start_ms=0.0, first_token_ms=None, end_ms=10.0, tokens=1, memory_mb=-5.0)
    with pytest.raises(ValueError, match="memory_mb"):
        compute_run_metrics(start_ms=0.0, first_token_ms=None, end_ms=10.0, tokens=1, memory_mb=float("inf"))

    # Direct ModelRunMetrics validation
    with pytest.raises(ValueError, match="ttft_ms"):
        ModelRunMetrics(ttft_ms=-1.0)
    with pytest.raises(ValueError, match="tokens_per_second"):
        ModelRunMetrics(tokens_per_second=float("nan"))
    with pytest.raises(ValueError, match="tokens"):
        ModelRunMetrics(tokens=True)  # type: ignore[arg-type]


def test_session_delta_and_markdown_resilience() -> None:
    # Zero baseline metrics must not raise ZeroDivisionError in delta ratios
    res_a = ModelRunResult(
        label="Model|A",
        status="ok",
        output="out a",
        metrics=ModelRunMetrics(ttft_ms=0.0, tokens_per_second=0.0, memory_mb=100.0, tokens=0, total_ms=0.0),
    )
    res_b = ModelRunResult(
        label="Model\nB",
        status="ok",
        output="out b",
        metrics=ModelRunMetrics(ttft_ms=10.0, tokens_per_second=5.0, memory_mb=80.0, tokens=5, total_ms=20.0),
    )
    delta = compute_comparison_delta(res_a, res_b)
    assert delta.ttft_ratio is None
    assert delta.tok_s_ratio is None
    assert delta.total_ms_ratio is None
    assert delta.memory_diff_mb == pytest.approx(-20.0)

    # Validation guards on ModelRunResult / CompareSession / render_comparison_markdown
    with pytest.raises(ValueError, match="Invalid status"):
        ModelRunResult(label="A", status="bogus")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="ModelRunResult"):
        compute_comparison_delta("bad", res_b)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="label_a"):
        CompareSession("hi", "   ", "B")
    with pytest.raises(ValueError, match="label_b"):
        CompareSession("hi", "A", "")
    with pytest.raises(TypeError, match="CompareSession"):
        render_comparison_markdown("not-a-session")  # type: ignore[arg-type]

    # Cancelled session ignores start_a / start_b and renders safely with sanitized table cells
    session = CompareSession("Test prompt", "Model|A", "Model\nB", seed=7)
    session.cancel()
    session.start_a()
    session.start_b()
    assert session.state == "cancelled"
    assert session.result_a.status == "cancelled"
    assert session.result_b.status == "cancelled"
    md = render_comparison_markdown(session)
    assert "Model\\|A" in md
    assert "Model B" in md
    assert "Comparison cancelled" in md
