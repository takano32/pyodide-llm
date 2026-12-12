"""Two-model / quantization side-by-side prompt comparison session & Markdown exporter (T933.1, T1229)."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Literal

RunStatus = Literal["pending", "running", "ok", "error", "cancelled"]
SessionState = Literal["idle", "running_a", "releasing_a", "running_b", "done", "cancelled"]


def resolve_fair_seed(prompt: str, seed: int | None = None) -> int:
    """Return a deterministic non-negative 31-bit seed shared by both compared models."""
    if seed is not None:
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError("seed must be a non-negative integer")
        return seed & 0x7FFF_FFFF
    digest = hashlib.sha256(prompt.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little") & 0x7FFF_FFFF


@dataclass(frozen=True)
class ModelRunMetrics:
    ttft_ms: float | None = None
    tokens_per_second: float | None = None
    memory_mb: float | None = None
    tokens: int = 0
    total_ms: float | None = None


def compute_run_metrics(
    *,
    start_ms: float,
    first_token_ms: float | None,
    end_ms: float,
    tokens: int,
    memory_mb: float | None = None,
) -> ModelRunMetrics:
    """Compute TTFT, decode tok/s, and total latency from monotonic millisecond timestamps."""
    for name, val in (("start_ms", start_ms), ("end_ms", end_ms)):
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
            raise ValueError(f"{name} must be a finite number")
    if isinstance(tokens, bool) or not isinstance(tokens, int) or tokens < 0:
        raise ValueError("tokens must be a non-negative integer")
    if end_ms < start_ms:
        raise ValueError("end_ms must be >= start_ms")

    total_ms = float(end_ms - start_ms)
    ttft_ms: float | None = None
    if first_token_ms is not None:
        if (
            isinstance(first_token_ms, bool)
            or not isinstance(first_token_ms, (int, float))
            or not math.isfinite(first_token_ms)
        ):
            raise ValueError("first_token_ms must be a finite number")
        if first_token_ms < start_ms or first_token_ms > end_ms:
            raise ValueError("first_token_ms must lie within [start_ms, end_ms]")
        ttft_ms = float(first_token_ms - start_ms)

    tok_s: float | None
    if tokens == 0:
        tok_s = 0.0
    elif tokens == 1:
        tok_s = (1000.0 / total_ms) if total_ms > 0 else None
    elif first_token_ms is not None and end_ms > first_token_ms:
        decode_sec = (end_ms - first_token_ms) / 1000.0
        tok_s = (tokens - 1) / decode_sec
    elif total_ms > 0:
        tok_s = tokens / (total_ms / 1000.0)
    else:
        tok_s = None

    if memory_mb is not None and (
        isinstance(memory_mb, bool)
        or not isinstance(memory_mb, (int, float))
        or not math.isfinite(memory_mb)
        or memory_mb < 0
    ):
        raise ValueError("memory_mb must be a non-negative finite number")

    return ModelRunMetrics(
        ttft_ms=ttft_ms,
        tokens_per_second=tok_s,
        memory_mb=float(memory_mb) if memory_mb is not None else None,
        tokens=tokens,
        total_ms=total_ms,
    )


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
    total_ms_diff: float | None = None
    total_ms_ratio: float | None = None


def compute_comparison_delta(a: ModelRunResult, b: ModelRunResult) -> ComparisonDelta:
    """Compute B-vs-A deltas and ratios for TTFT, tok/s, total time, and memory."""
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

    total_diff: float | None = None
    total_ratio: float | None = None
    if (
        a.status == "ok"
        and b.status == "ok"
        and a.metrics.total_ms is not None
        and b.metrics.total_ms is not None
    ):
        total_diff = b.metrics.total_ms - a.metrics.total_ms
        if a.metrics.total_ms > 0:
            total_ratio = b.metrics.total_ms / a.metrics.total_ms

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
    if total_diff is not None:
        sign = "+" if total_diff >= 0 else ""
        parts.append(f"Total {sign}{total_diff:.0f} ms")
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
        total_ms_diff=total_diff,
        total_ms_ratio=total_ratio,
    )


class CompareSession:
    """State machine for sequential memory-safe 2-model comparison with shared fixed seed."""

    def __init__(self, prompt: str, label_a: str, label_b: str, *, seed: int | None = None) -> None:
        self.prompt = prompt
        self.seed = resolve_fair_seed(prompt, seed)
        self.state: SessionState = "idle"
        self.result_a = ModelRunResult(label=label_a)
        self.result_b = ModelRunResult(label=label_b)

    def sampling_kwargs(self) -> dict[str, int]:
        """Return shared deterministic sampling kwargs so both models use the same RNG seed."""
        return {"seed": self.seed}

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
        f"**Seed:** `{session.seed}`",
        f"**Summary:** {delta.summary}",
        "",
        "| Model | Status | TTFT | Speed | Total | Memory | Tokens |",
        "|---|---|---:|---:|---:|---:|---:|",
        f"| {a.label} | `{a.status}` | {_fmt_opt(a.metrics.ttft_ms, ' ms', 0)} | {_fmt_opt(a.metrics.tokens_per_second, ' tok/s', 1)} | {_fmt_opt(a.metrics.total_ms, ' ms', 0)} | {_fmt_opt(a.metrics.memory_mb, ' MB', 0)} | {a.metrics.tokens} |",
        f"| {b.label} | `{b.status}` | {_fmt_opt(b.metrics.ttft_ms, ' ms', 0)} | {_fmt_opt(b.metrics.tokens_per_second, ' tok/s', 1)} | {_fmt_opt(b.metrics.total_ms, ' ms', 0)} | {_fmt_opt(b.metrics.memory_mb, ' MB', 0)} | {b.metrics.tokens} |",
        "",
        f"### {a.label}",
        a.output if a.status == "ok" else f"*{a.status}: {a.error or 'no output'}*",
        "",
        f"### {b.label}",
        b.output if b.status == "ok" else f"*{b.status}: {b.error or 'no output'}*",
    ]
    return "\n".join(lines)
