"""Unit tests for engine.compare (T933.3.1)."""

from __future__ import annotations

from engine.compare import (
    CompareSession,
    ModelRunMetrics,
    ModelRunResult,
    compute_comparison_delta,
    render_comparison_markdown,
)


def test_compare_session_and_markdown_export() -> None:
    session = CompareSession("Explain WebGPU", "Qwen2.5 0.5B Q8_0", "Qwen2.5 0.5B Q4_K")
    session.start_a()
    assert session.state == "running_a"
    session.finish_a(
        status="ok",
        output="WebGPU runs shaders on GPU.",
        metrics=ModelRunMetrics(ttft_ms=250.0, tokens_per_second=40.0, memory_mb=520.0, tokens=12),
    )
    assert session.state == "releasing_a"

    session.start_b()
    assert session.state == "running_b"
    session.finish_b(
        status="ok",
        output="WebGPU accelerates browser compute.",
        metrics=ModelRunMetrics(ttft_ms=180.0, tokens_per_second=60.0, memory_mb=320.0, tokens=10),
    )
    assert session.state == "done"

    delta = session.delta()
    assert delta.tok_s_ratio == 1.5
    assert delta.ttft_diff_ms == -70.0
    assert delta.memory_diff_mb == -200.0
    assert "1.50× tok/s" in delta.summary

    md = render_comparison_markdown(session)
    assert "## Model Comparison" in md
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
    assert "failed" in delta.summary.lower()

    session = CompareSession("Hi", "Model A", "Model B")
    session.start_a()
    session.cancel()
    assert session.state == "cancelled"
    assert session.result_a.status == "cancelled"
    assert session.result_b.status == "cancelled"
    md = render_comparison_markdown(session)
    assert "cancelled" in md.lower()
