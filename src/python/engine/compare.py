"""Two-model / quantization side-by-side prompt comparison session & Markdown exporter (T933.1)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

RunStatus = Literal["pending", "running", "ok", "error", "cancelled"]
SessionState = Literal["idle", "running_a", "releasing_a", "running_b", "done", "cancelled"]


@dataclass(frozen=True)
class ModelRunMetrics:
    ttft_ms: float | None = None
    tokens_per_second: float | None = None
    memory_mb: float | None = None
    tokens: int = 0


@dataclass(frozen=True)
class ModelRunResult:
    label: str
    status: RunStatus = "pending"
    output: str = ""
    metrics: ModelRunMetrics = ModelRunMetrics()
    error: str | None = None


@dataclass(frozen=True)
class ComparisonDelta:
    ttft_diff_ms: float | None
    ttft_ratio: float | None
    tok_s_diff: float | None
    tok_s_ratio: float | None
    memory_diff_mb: float | None
    summary: str


def compute_comparison_delta(a: ModelRunResult, b: ModelRunResult) -> ComparisonDelta:
    """Compute B-vs-A deltas and ratios for TTFT, tok/s, and memory, tolerating missing/failed runs."""
    ttft_diff: float | None = None
    ttft_ratio: float | None = None
    if (
        a.status == "ok"
        and b.status == "ok"
        and a.metrics.ttft_ms is not None
        and b.metrics.ttft_ms is not None
    ):
        ttft_diff = b.metrics.ttft_ms - a.metrics.ttft_ms
        if a.metrics.ttft_ms > 0:
            ttft_ratio = b.metrics.ttft_ms / a.metrics.ttft_ms

    tok_s_diff: float | None = None
    tok_s_ratio: float | None = None
    if (
        a.status == "ok"
        and b.status == "ok"
        and a.metrics.tokens_per_second is not None
        and b.metrics.tokens_per_second is not None
    ):
        tok_s_diff = b.metrics.tokens_per_second - a.metrics.tokens_per_second
        if a.metrics.tokens_per_second > 0:
            tok_s_ratio = b.metrics.tokens_per_second / a.metrics.tokens_per_second

    mem_diff: float | None = None
    if (
        a.status == "ok"
        and b.status == "ok"
        and a.metrics.memory_mb is not None
        and b.metrics.memory_mb is not None
    ):
        mem_diff = b.metrics.memory_mb - a.metrics.memory_mb

    parts: list[str] = []
    if tok_s_ratio is not None:
        parts.append(f"{b.label} {tok_s_ratio:.2f}× tok/s vs {a.label}")
    if ttft_diff is not None:
        sign = "+" if ttft_diff >= 0 else ""
        parts.append(f"TTFT {sign}{ttft_diff:.0f} ms")
    if mem_diff is not None:
        sign = "+" if mem_diff >= 0 else ""
        parts.append(f"Mem {sign}{mem_diff:.0f} MB")

    if not parts:
        if a.status == "error" or b.status == "error":
            summary = "Partial comparison (one or both models failed)"
        elif a.status == "cancelled" or b.status == "cancelled":
            summary = "Comparison cancelled"
        else:
            summary = "Insufficient metrics for delta"
    else:
        summary = " · ".join(parts)

    return ComparisonDelta(
        ttft_diff_ms=ttft_diff,
        ttft_ratio=ttft_ratio,
        tok_s_diff=tok_s_diff,
        tok_s_ratio=tok_s_ratio,
        memory_diff_mb=mem_diff,
        summary=summary,
    )


class CompareSession:
    """State machine for sequential memory-safe 2-model comparison."""

    def __init__(self, prompt: str, label_a: str, label_b: str) -> None:
        self.prompt = prompt
        self.state: SessionState = "idle"
        self.result_a = ModelRunResult(label=label_a)
        self.result_b = ModelRunResult(label=label_b)

    def start_a(self) -> None:
        self.state = "running_a"
        self.result_a = ModelRunResult(label=self.result_a.label, status="running")

    def finish_a(
        self,
        *,
        status: RunStatus,
        output: str = "",
        metrics: ModelRunMetrics | None = None,
        error: str | None = None,
    ) -> None:
        self.result_a = ModelRunResult(
            label=self.result_a.label,
            status=status,
            output=output,
            metrics=metrics or ModelRunMetrics(),
            error=error,
        )
        self.state = "cancelled" if status == "cancelled" else "releasing_a"

    def start_b(self) -> None:
        if self.state == "cancelled":
            return
        self.state = "running_b"
        self.result_b = ModelRunResult(label=self.result_b.label, status="running")

    def finish_b(
        self,
        *,
        status: RunStatus,
        output: str = "",
        metrics: ModelRunMetrics | None = None,
        error: str | None = None,
    ) -> None:
        self.result_b = ModelRunResult(
            label=self.result_b.label,
            status=status,
            output=output,
            metrics=metrics or ModelRunMetrics(),
            error=error,
        )
        self.state = "cancelled" if status == "cancelled" else "done"

    def cancel(self) -> None:
        self.state = "cancelled"
        if self.result_a.status in ("pending", "running"):
            self.result_a = ModelRunResult(label=self.result_a.label, status="cancelled")
        if self.result_b.status in ("pending", "running"):
            self.result_b = ModelRunResult(label=self.result_b.label, status="cancelled")

    def delta(self) -> ComparisonDelta:
        return compute_comparison_delta(self.result_a, self.result_b)


def _fmt_opt(val: float | None, suffix: str = "", digits: int = 1) -> str:
    if val is None:
        return "—"
    return f"{val:.{digits}f}{suffix}"


def render_comparison_markdown(session: CompareSession) -> str:
    """Render side-by-side comparison metrics and outputs as Markdown."""
    a, b = session.result_a, session.result_b
    delta = session.delta()
    lines = [
        "## Model Comparison",
        "",
        f"**Prompt:** {session.prompt}",
        f"**Summary:** {delta.summary}",
        "",
        "| Model | Status | TTFT | Speed | Memory | Tokens |",
        "|---|---|---:|---:|---:|---:|",
        f"| {a.label} | `{a.status}` | {_fmt_opt(a.metrics.ttft_ms, ' ms', 0)} | {_fmt_opt(a.metrics.tokens_per_second, ' tok/s', 1)} | {_fmt_opt(a.metrics.memory_mb, ' MB', 0)} | {a.metrics.tokens} |",
        f"| {b.label} | `{b.status}` | {_fmt_opt(b.metrics.ttft_ms, ' ms', 0)} | {_fmt_opt(b.metrics.tokens_per_second, ' tok/s', 1)} | {_fmt_opt(b.metrics.memory_mb, ' MB', 0)} | {b.metrics.tokens} |",
        "",
        f"### {a.label}",
        a.output if a.status == "ok" else f"*{a.status}: {a.error or 'no output'}*",
        "",
        f"### {b.label}",
        b.output if b.status == "ok" else f"*{b.status}: {b.error or 'no output'}*",
    ]
    return "\n".join(lines)
