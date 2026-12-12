"""Unit tests for engine.compare (T933.3.1, T1229)."""

from __future__ import annotations

import math

import pytest
from engine.compare import (
    CompareSession,
    ModelRunMetrics,
    ModelRunResult,
    compute_comparison_delta,
    compute_run_metrics,
    render_comparison_markdown,
    resolve_fair_seed,
)


def test_fair_seed_resolution_is_deterministic_and_shared() -> None:
    s1 = resolve_fair_seed("Explain WebGPU")
    s2 = resolve_fair_seed("Explain WebGPU")
    s3 = resolve_fair_seed("Explain WebAssembly")
    assert s1 == s2
    assert 0 <= s1 <= 0x7FFF_FFFF
    assert s1 != s3

    assert resolve_fair_seed("any", seed=42) == 42

    session = CompareSession("Explain WebGPU", "Model A", "Model B", seed=12345)
    assert session.sampling_kwargs() == {"seed": 12345}
    session.start_a()
    kwargs_a = session.sampling_kwargs()
    session.finish_a(status="ok", output="A")
    session.start_b()
    kwargs_b = session.sampling_kwargs()
    assert kwargs_a == kwargs_b == {"seed": 12345}

    with pytest.raises(ValueError):
        resolve_fair_seed("x", seed=-1)
    with pytest.raises(ValueError):
        resolve_fair_seed("x", seed=True)  # type: ignore[arg-type]


def test_compute_run_metrics_ttft_tok_s_and_total_time() -> None:
    # 11 tokens: TTFT = 200 ms, decode of remaining 10 tokens = 500 ms => 20.0 tok/s, total = 700 ms
    m = compute_run_metrics(
        start_ms=1000.0,
        first_token_ms=1200.0,
        end_ms=1700.0,
        tokens=11,
        memory_mb=410.5,
    )
    assert m.ttft_ms == pytest.approx(200.0)
    assert m.total_ms == pytest.approx(700.0)
    assert m.tokens_per_second == pytest.approx(20.0)
    assert m.memory_mb == pytest.approx(410.5)
    assert m.tokens == 11

    # Single token uses total_ms
    m1 = compute_run_metrics(start_ms=0.0, first_token_ms=250.0, end_ms=250.0, tokens=1)
    assert m1.ttft_ms == pytest.approx(250.0)
    assert m1.total_ms == pytest.approx(250.0)
    assert m1.tokens_per_second == pytest.approx(4.0)

    # Zero tokens
    m0 = compute_run_metrics(start_ms=10.0, first_token_ms=None, end_ms=60.0, tokens=0)
    assert m0.ttft_ms is None
    assert m0.total_ms == pytest.approx(50.0)
    assert m0.tokens_per_second == 0.0

    # Invalid timestamps or metrics rejected
    with pytest.raises(ValueError):
        compute_run_metrics(start_ms=100.0, first_token_ms=110.0, end_ms=90.0, tokens=5)
    with pytest.raises(ValueError):
        compute_run_metrics(start_ms=100.0, first_token_ms=50.0, end_ms=200.0, tokens=5)
    with pytest.raises(ValueError):
        compute_run_metrics(start_ms=math.nan, first_token_ms=None, end_ms=200.0, tokens=5)
    with pytest.raises(ValueError):
        compute_run_metrics(start_ms=0.0, first_token_ms=10.0, end_ms=20.0, tokens=2, memory_mb=-1.0)


def test_compare_session_and_markdown_export() -> None:
    session = CompareSession("Explain WebGPU", "Qwen2.5 0.5B Q8_0", "Qwen2.5 0.5B Q4_K", seed=77)
    session.start_a()
    assert session.state == "running_a"
    metrics_a = compute_run_metrics(
        start_ms=0.0,
        first_token_ms=250.0,
        end_ms=525.0,
        tokens=12,
        memory_mb=520.0,
    )
    session.finish_a(
        status="ok",
        output="WebGPU runs shaders on GPU.",
        metrics=metrics_a,
    )
    assert session.state == "releasing_a"

    session.start_b()
    assert session.state == "running_b"
    metrics_b = compute_run_metrics(
        start_ms=0.0,
        first_token_ms=180.0,
        end_ms=330.0,
        tokens=10,
        memory_mb=320.0,
    )
    session.finish_b(
        status="ok",
        output="WebGPU accelerates browser compute.",
        metrics=metrics_b,
    )
    assert session.state == "done"

    delta = session.delta()
    assert delta.tok_s_ratio == pytest.approx(1.5)
    assert delta.ttft_diff_ms == pytest.approx(-70.0)
    assert delta.total_ms_diff == pytest.approx(-195.0)
    assert delta.total_ms_ratio == pytest.approx(330.0 / 525.0)
    assert delta.memory_diff_mb == pytest.approx(-200.0)
    assert "1.50× tok/s" in delta.summary
    assert "Total -195 ms" in delta.summary

    md = render_comparison_markdown(session)
    assert "## Model Comparison" in md
    assert "**Seed:** `77`" in md
    assert "| Total |" in md
    assert "Qwen2.5 0.5B Q8_0" in md
    assert "Qwen2.5 0.5B Q4_K" in md
    assert "WebGPU runs shaders on GPU." in md
    assert "WebGPU accelerates browser compute." in md


def test_partial_failure_and_missing_metrics_handling() -> None:
    a = ModelRunResult(
        label="Model A",
        status="ok",
        output="OK",
        metrics=ModelRunMetrics(ttft_ms=None, tokens_per_second=25.0, memory_mb=None, tokens=5),
    )
    b = ModelRunResult(label="Model B", status="error", error="Out of memory")
    delta = compute_comparison_delta(a, b)
    assert delta.tok_s_ratio is None
    assert delta.ttft_diff_ms is None
    assert delta.total_ms_diff is None
    assert "failed" in delta.summary.lower()

    session = CompareSession("Hi", "Model A", "Model B")
    session.start_a()
    session.cancel()
    assert session.state == "cancelled"
    assert session.result_a.status == "cancelled"
    assert session.result_b.status == "cancelled"
    md = render_comparison_markdown(session)
    assert "cancelled" in md.lower()
