"""Two-model / quantization side-by-side prompt comparison session, logit diffing & Markdown exporter (T933.1, T1229, T1610)."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Literal, TypeVar

import numpy as np
from numpy.typing import ArrayLike

__all__ = [
    "CompareSession",
    "ComparisonDelta",
    "LogitComparisonResult",
    "ModelRunMetrics",
    "ModelRunResult",
    "RunStatus",
    "SessionState",
    "compare_logits",
    "compute_comparison_delta",
    "compute_run_metrics",
    "render_comparison_markdown",
    "resolve_fair_seed",
]

RunStatus = Literal["pending", "running", "ok", "error", "cancelled"]
SessionState = Literal["idle", "running_a", "releasing_a", "running_b", "done", "cancelled"]

_VALID_RUN_STATUSES: frozenset[str] = frozenset({"pending", "running", "ok", "error", "cancelled"})
_T = TypeVar("_T")


def _validate_finite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def _validate_non_negative_finite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"{name} must be a non-negative finite number")
    numeric = float(value)
    if numeric < 0.0:
        raise ValueError(f"{name} must be a non-negative finite number")
    return numeric


def _validate_non_negative_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _validate_instance(value: object, expected: type[_T], name: str) -> _T:
    if not isinstance(value, expected):
        raise TypeError(f"{name} must be a {expected.__name__}, got {type(value).__name__}")
    return value


def resolve_fair_seed(prompt: str, seed: int | None = None) -> int:
    """Return a deterministic non-negative 31-bit seed shared by both compared models."""
    prompt_str = _validate_instance(prompt, str, "prompt")
    if seed is not None:
        return _validate_non_negative_int(seed, "seed") & 0x7FFF_FFFF
    digest = hashlib.sha256(prompt_str.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little") & 0x7FFF_FFFF


@dataclass(frozen=True)
class ModelRunMetrics:
    ttft_ms: float | None = None
    tokens_per_second: float | None = None
    memory_mb: float | None = None
    tokens: int = 0
    total_ms: float | None = None

    def __post_init__(self) -> None:
        _validate_non_negative_int(self.tokens, "tokens")
        for field_name in ("ttft_ms", "tokens_per_second", "memory_mb", "total_ms"):
            val: object = getattr(self, field_name)
            if val is not None:
                _validate_non_negative_finite(val, field_name)


def compute_run_metrics(
    *,
    start_ms: float,
    first_token_ms: float | None,
    end_ms: float,
    tokens: int,
    memory_mb: float | None = None,
) -> ModelRunMetrics:
    """Compute TTFT, decode tok/s, and total latency from monotonic millisecond timestamps."""
    start_f = _validate_finite(start_ms, "start_ms")
    end_f = _validate_finite(end_ms, "end_ms")
    tok_count = _validate_non_negative_int(tokens, "tokens")
    if end_f < start_f:
        raise ValueError("end_ms must be >= start_ms")

    total_ms = end_f - start_f
    ttft_ms: float | None = None
    first_f: float | None = None
    if first_token_ms is not None:
        first_f = _validate_finite(first_token_ms, "first_token_ms")
        if first_f < start_f or first_f > end_f:
            raise ValueError("first_token_ms must lie within [start_ms, end_ms]")
        ttft_ms = first_f - start_f

    tok_s: float | None
    if tok_count == 0:
        tok_s = 0.0
    elif tok_count == 1:
        tok_s = (1000.0 / total_ms) if total_ms > 0 else None
    elif first_f is not None and end_f > first_f:
        decode_sec = (end_f - first_f) / 1000.0
        tok_s = (tok_count - 1) / decode_sec
    elif total_ms > 0:
        tok_s = tok_count / (total_ms / 1000.0)
    else:
        tok_s = None

    validated_memory: float | None = None
    if memory_mb is not None:
        validated_memory = _validate_non_negative_finite(memory_mb, "memory_mb")

    return ModelRunMetrics(
        ttft_ms=ttft_ms,
        tokens_per_second=tok_s,
        memory_mb=validated_memory,
        tokens=tok_count,
        total_ms=total_ms,
    )


@dataclass(frozen=True)
class ModelRunResult:
    label: str
    status: RunStatus = "pending"
    output: str = ""
    metrics: ModelRunMetrics = ModelRunMetrics()
    error: str | None = None

    def __post_init__(self) -> None:
        _validate_instance(self.label, str, "label")
        if self.status not in _VALID_RUN_STATUSES:
            raise ValueError(f"Invalid status {self.status!r}; expected one of {sorted(_VALID_RUN_STATUSES)}")
        _validate_instance(self.output, str, "output")
        _validate_instance(self.metrics, ModelRunMetrics, "metrics")
        if self.error is not None:
            _validate_instance(self.error, str, "error")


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


@dataclass(frozen=True)
class LogitComparisonResult:
    """T1610: Numeric divergence metrics between two logit or activation tensors."""

    shape: tuple[int, ...]
    max_abs_diff: float
    mean_abs_diff: float
    rmse: float
    cosine_similarity: float | None
    top1_match: bool
    within_tolerance: bool
    atol: float
    rtol: float


def compare_logits(
    a: ArrayLike,
    b: ArrayLike,
    *,
    atol: float = 1e-5,
    rtol: float = 1e-4,
    allow_zero_norm: bool = False,
) -> LogitComparisonResult:
    """T1610: Compare two logit/activation tensors with explicit shape, finiteness, norm, and tolerance guards."""
    atol_f = _validate_non_negative_finite(atol, "atol")
    rtol_f = _validate_non_negative_finite(rtol, "rtol")

    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)

    if arr_a.size == 0 or arr_b.size == 0:
        raise ValueError("Cannot compare empty logit/activation tensors")
    if arr_a.shape != arr_b.shape:
        raise ValueError(f"Shape mismatch between tensors: {arr_a.shape} != {arr_b.shape}")
    if not bool(np.all(np.isfinite(arr_a))) or not bool(np.all(np.isfinite(arr_b))):
        raise ValueError("Logit/activation tensors contain NaN or Inf values")

    diff = np.abs(arr_a - arr_b)
    max_abs_diff = float(diff.max())
    mean_abs_diff = float(diff.mean())
    rmse = float(np.sqrt(np.mean(diff * diff)))

    flat_a = arr_a.reshape(-1)
    flat_b = arr_b.reshape(-1)
    norm_a = float(np.linalg.norm(flat_a))
    norm_b = float(np.linalg.norm(flat_b))
    cosine_similarity: float | None
    if norm_a == 0.0 or norm_b == 0.0:
        if not allow_zero_norm:
            raise ValueError("Zero-norm vector encountered; cosine similarity is undefined")
        cosine_similarity = None
    else:
        raw_cos = float(np.dot(flat_a, flat_b) / (norm_a * norm_b))
        cosine_similarity = float(max(-1.0, min(1.0, raw_cos)))

    top1_match = int(np.argmax(flat_a)) == int(np.argmax(flat_b))
    within_tolerance = bool(np.allclose(arr_a, arr_b, rtol=rtol_f, atol=atol_f))

    return LogitComparisonResult(
        shape=tuple(int(dim) for dim in arr_a.shape),
        max_abs_diff=max_abs_diff,
        mean_abs_diff=mean_abs_diff,
        rmse=rmse,
        cosine_similarity=cosine_similarity,
        top1_match=top1_match,
        within_tolerance=within_tolerance,
        atol=atol_f,
        rtol=rtol_f,
    )


def compute_comparison_delta(a: ModelRunResult, b: ModelRunResult) -> ComparisonDelta:
    """Compute B-vs-A deltas and ratios for TTFT, tok/s, total time, and memory."""
    res_a = _validate_instance(a, ModelRunResult, "a")
    res_b = _validate_instance(b, ModelRunResult, "b")

    ttft_diff: float | None = None
    ttft_ratio: float | None = None
    if (
        res_a.status == "ok"
        and res_b.status == "ok"
        and res_a.metrics.ttft_ms is not None
        and res_b.metrics.ttft_ms is not None
    ):
        ttft_diff = res_b.metrics.ttft_ms - res_a.metrics.ttft_ms
        if res_a.metrics.ttft_ms > 0:
            ttft_ratio = res_b.metrics.ttft_ms / res_a.metrics.ttft_ms

    tok_s_diff: float | None = None
    tok_s_ratio: float | None = None
    if (
        res_a.status == "ok"
        and res_b.status == "ok"
        and res_a.metrics.tokens_per_second is not None
        and res_b.metrics.tokens_per_second is not None
    ):
        tok_s_diff = res_b.metrics.tokens_per_second - res_a.metrics.tokens_per_second
        if res_a.metrics.tokens_per_second > 0:
            tok_s_ratio = res_b.metrics.tokens_per_second / res_a.metrics.tokens_per_second

    total_diff: float | None = None
    total_ratio: float | None = None
    if (
        res_a.status == "ok"
        and res_b.status == "ok"
        and res_a.metrics.total_ms is not None
        and res_b.metrics.total_ms is not None
    ):
        total_diff = res_b.metrics.total_ms - res_a.metrics.total_ms
        if res_a.metrics.total_ms > 0:
            total_ratio = res_b.metrics.total_ms / res_a.metrics.total_ms

    mem_diff: float | None = None
    if (
        res_a.status == "ok"
        and res_b.status == "ok"
        and res_a.metrics.memory_mb is not None
        and res_b.metrics.memory_mb is not None
    ):
        mem_diff = res_b.metrics.memory_mb - res_a.metrics.memory_mb

    parts: list[str] = []
    if tok_s_ratio is not None:
        parts.append(f"{res_b.label} {tok_s_ratio:.2f}× tok/s vs {res_a.label}")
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
        if res_a.status == "error" or res_b.status == "error":
            summary = "Partial comparison (one or both models failed)"
        elif res_a.status == "cancelled" or res_b.status == "cancelled":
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
        la = _validate_instance(label_a, str, "label_a")
        lb = _validate_instance(label_b, str, "label_b")
        if not la.strip():
            raise ValueError("label_a must be a non-empty string")
        if not lb.strip():
            raise ValueError("label_b must be a non-empty string")
        self.prompt = _validate_instance(prompt, str, "prompt")
        self.seed = resolve_fair_seed(self.prompt, seed)
        self.state: SessionState = "idle"
        self.result_a = ModelRunResult(label=la)
        self.result_b = ModelRunResult(label=lb)

    def sampling_kwargs(self) -> dict[str, int]:
        """Return shared deterministic sampling kwargs so both models use the same RNG seed."""
        return {"seed": self.seed}

    def start_a(self) -> None:
        if self.state == "cancelled":
            return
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
    if val is None or not math.isfinite(val):
        return "—"
    return f"{val:.{digits}f}{suffix}"


def _sanitize_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\r", " ").replace("\n", " ")


def render_comparison_markdown(session: CompareSession) -> str:
    """Render side-by-side comparison metrics and outputs as Markdown."""
    sess = _validate_instance(session, CompareSession, "session")
    a, b = sess.result_a, sess.result_b
    delta = sess.delta()
    label_a = _sanitize_cell(a.label)
    label_b = _sanitize_cell(b.label)
    lines = [
        "## Model Comparison",
        "",
        f"**Prompt:** {sess.prompt}",
        f"**Seed:** `{sess.seed}`",
        f"**Summary:** {delta.summary}",
        "",
        "| Model | Status | TTFT | Speed | Total | Memory | Tokens |",
        "|---|---|---:|---:|---:|---:|---:|",
        f"| {label_a} | `{a.status}` | {_fmt_opt(a.metrics.ttft_ms, ' ms', 0)} | {_fmt_opt(a.metrics.tokens_per_second, ' tok/s', 1)} | {_fmt_opt(a.metrics.total_ms, ' ms', 0)} | {_fmt_opt(a.metrics.memory_mb, ' MB', 0)} | {a.metrics.tokens} |",
        f"| {label_b} | `{b.status}` | {_fmt_opt(b.metrics.ttft_ms, ' ms', 0)} | {_fmt_opt(b.metrics.tokens_per_second, ' tok/s', 1)} | {_fmt_opt(b.metrics.total_ms, ' ms', 0)} | {_fmt_opt(b.metrics.memory_mb, ' MB', 0)} | {b.metrics.tokens} |",
        "",
        f"### {a.label}",
        a.output if a.status == "ok" else f"*{a.status}: {a.error or 'no output'}*",
        "",
        f"### {b.label}",
        b.output if b.status == "ok" else f"*{b.status}: {b.error or 'no output'}*",
    ]
    return "\n".join(lines)
