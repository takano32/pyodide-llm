"""engine/diagnostics.py (T925.1): Model token probability (Top-k / Logprobs), entropy,
and layer-wise activation / NaN / Inf diagnostics.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class TopKCandidate:
    token_id: int
    text: str
    prob: float
    logprob: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "token_id": self.token_id,
            "text": self.text,
            "prob": self.prob,
            "logprob": self.logprob,
        }


@dataclass(frozen=True)
class TokenDiagnostic:
    token_id: int
    text: str
    prob: float
    logprob: float
    entropy: float
    step_ms: float
    top_k: list[TopKCandidate] = field(default_factory=lambda: list[TopKCandidate]())

    def to_dict(self) -> dict[str, Any]:
        return {
            "token_id": self.token_id,
            "text": self.text,
            "prob": self.prob,
            "logprob": self.logprob,
            "entropy": self.entropy,
            "step_ms": self.step_ms,
            "top_k": [c.to_dict() for c in self.top_k],
        }


@dataclass(frozen=True)
class LayerDiagnostic:
    layer_name: str
    min_val: float
    max_val: float
    l2_norm: float
    nan_count: int
    inf_count: int
    has_anomaly: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer_name": self.layer_name,
            "min_val": self.min_val,
            "max_val": self.max_val,
            "l2_norm": self.l2_norm,
            "nan_count": self.nan_count,
            "inf_count": self.inf_count,
            "has_anomaly": self.has_anomaly,
        }


def compute_token_diagnostics(
    logits: NDArray[Any],
    chosen_id: int,
    *,
    top_k: int = 5,
    step_ms: float = 0.0,
    text: str = "",
    token_text_fn: Callable[[int], str] | None = None,
) -> TokenDiagnostic:
    """Compute Top-k probabilities, logprobs, and Shannon entropy (nats) from 1D logits."""
    arr = np.asarray(logits, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        raise ValueError("logits must be non-empty")
    if not (0 <= int(chosen_id) < arr.size):
        raise ValueError(f"chosen_id {chosen_id} out of range [0, {arr.size})")

    finite_mask = np.isfinite(arr)
    if not np.all(finite_mask):
        safe = np.where(finite_mask, arr, -1e9)
    else:
        safe = arr

    max_l = float(np.max(safe))
    shifted = safe - max_l
    exp_v = np.exp(shifted)
    sum_exp = float(np.sum(exp_v))
    probs = exp_v / max(1e-30, sum_exp)
    log_sum_exp = math.log(max(1e-30, sum_exp))
    logprobs = shifted - log_sum_exp

    # Shannon entropy H = -sum(p * log(p))
    nonzero = probs > 0.0
    entropy = float(-np.sum(probs[nonzero] * np.log(probs[nonzero])))

    k = max(1, min(int(top_k), arr.size))
    top_indices = np.argsort(-probs, kind="stable")[:k]
    candidates: list[TopKCandidate] = []
    for idx in top_indices:
        tid = int(idx)
        cand_text = token_text_fn(tid) if token_text_fn is not None else f"<{tid}>"
        candidates.append(
            TopKCandidate(
                token_id=tid,
                text=cand_text,
                prob=round(float(probs[tid]), 6),
                logprob=round(float(logprobs[tid]), 6),
            )
        )

    cid = int(chosen_id)
    return TokenDiagnostic(
        token_id=cid,
        text=text or (token_text_fn(cid) if token_text_fn is not None else f"<{cid}>"),
        prob=round(float(probs[cid]), 6),
        logprob=round(float(logprobs[cid]), 6),
        entropy=round(entropy, 6),
        step_ms=round(float(step_ms), 3),
        top_k=candidates,
    )


def summarize_layer_activations(layer_tensors: Mapping[str, NDArray[Any]]) -> dict[str, Any]:
    """Summarize min/max/L2-norm and detect NaN/Inf anomalies across layer activations."""
    layers: list[LayerDiagnostic] = []
    anomaly_layers: list[str] = []

    for name, raw in layer_tensors.items():
        arr = np.asarray(raw, dtype=np.float64)
        nan_count = int(np.isnan(arr).sum())
        inf_count = int(np.isinf(arr).sum())
        has_anomaly = nan_count > 0 or inf_count > 0

        finite = arr[np.isfinite(arr)]
        if finite.size > 0:
            min_v = round(float(np.min(finite)), 6)
            max_v = round(float(np.max(finite)), 6)
            norm_v = round(float(np.linalg.norm(finite)), 6)
        else:
            min_v = 0.0
            max_v = 0.0
            norm_v = 0.0

        diag = LayerDiagnostic(
            layer_name=str(name),
            min_val=min_v,
            max_val=max_v,
            l2_norm=norm_v,
            nan_count=nan_count,
            inf_count=inf_count,
            has_anomaly=has_anomaly,
        )
        layers.append(diag)
        if has_anomaly:
            anomaly_layers.append(str(name))

    return {
        "healthy": len(anomaly_layers) == 0,
        "anomaly_layers": anomaly_layers,
        "layers": [layer.to_dict() for layer in layers],
    }


class DiagnosticsCollector:
    """Opt-in collector for per-token Top-k/entropy and layer-wise diagnostics."""

    def __init__(self, *, top_k: int = 5) -> None:
        self.top_k = max(1, int(top_k))
        self.tokens: list[TokenDiagnostic] = []
        self.layer_summary: dict[str, Any] = {"healthy": True, "anomaly_layers": [], "layers": []}

    def record_token(
        self,
        logits: NDArray[Any],
        chosen_id: int,
        *,
        step_ms: float = 0.0,
        text: str = "",
        token_text_fn: Callable[[int], str] | None = None,
    ) -> TokenDiagnostic:
        entry = compute_token_diagnostics(
            logits,
            chosen_id,
            top_k=self.top_k,
            step_ms=step_ms,
            text=text,
            token_text_fn=token_text_fn,
        )
        self.tokens.append(entry)
        return entry

    def record_layers(self, layer_tensors: Mapping[str, NDArray[Any]]) -> dict[str, Any]:
        self.layer_summary = summarize_layer_activations(layer_tensors)
        return self.layer_summary

    def to_dict(self) -> dict[str, Any]:
        return {
            "tokens": [t.to_dict() for t in self.tokens],
            "layers": self.layer_summary,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)

    def to_markdown(self) -> str:
        lines = [
            "## Model Diagnostics Report",
            "",
            "| # | Token | Prob | Logprob | Entropy | Step (ms) |",
            "|---:|---|---:|---:|---:|---:|",
        ]
        for idx, t in enumerate(self.tokens, start=1):
            lines.append(
                f"| {idx} | `{t.text}` | {t.prob:.4f} | {t.logprob:.4f} | {t.entropy:.4f} | {t.step_ms:.2f} |"
            )
        lines.append("")
        lines.append(f"- Layer health: {'OK' if self.layer_summary.get('healthy', True) else 'ANOMALY'}")
        anomalies = self.layer_summary.get("anomaly_layers", [])
        if anomalies:
            lines.append(f"- Anomaly layers: {', '.join(anomalies)}")
        return "\n".join(lines)
