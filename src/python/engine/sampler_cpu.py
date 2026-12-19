# T1198 / T969.3: Python SSOT CPU-parity sampling reference helpers matching kernels/kernel/sample.ts.
from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

import numpy as np
from numpy.typing import NDArray

REPETITION_WINDOW = 64


# T969.3: Python SSOT reference helpers replacing src/runtime/shaders/likecpu.ts.
def penalize_like_cpu(logits: Any, history: Iterable[int], penalty: float, presence: float = 0.0, written: int | None = None) -> NDArray[np.float32] | Any:
    """Apply repetition + presence penalties in-place matching kernels/kernel/sample.ts."""
    if penalty == 1.0 and not (presence > 0.0):
        return logits
    arr = np.asarray(logits, dtype=np.float32)
    p = np.float32(penalty)
    less = np.float32(presence) if presence > 0.0 else np.float32(0.0)
    hist = list(history)[-REPETITION_WINDOW:]
    if written is None:
        sampled = set(hist)
    else:
        w = min(int(written), REPETITION_WINDOW)
        sampled: set[int] = set(hist[-w:]) if w > 0 else set()
    for token in set(hist):
        value = np.float32(arr[token])
        if penalty == 1.0:
            base_val = value
        elif value > np.float32(0.0):
            base_val = np.float32(value / p)
        else:
            base_val = np.float32(value * p)
        arr[token] = np.float32(base_val - (less if token in sampled else np.float32(0.0)))
    return arr


def argmax_like_cpu(logits: Any) -> int:
    """First index of the largest logit (ignoring NaN)."""
    best = -math.inf
    first = 0
    for i, v in enumerate(logits):
        fv = float(v)
        if fv > best:
            best = fv
            first = i
    return first


def finite_like_cpu(logits: Any) -> Any:
    """Raise ValueError(NOT_FINITE) when largest logit is NaN, +inf, or all -inf (T195)."""
    best = -math.inf
    for v in logits:
        fv = float(v)
        if math.isnan(fv):
            best = math.nan
        elif fv > best:
            best = fv
    if not math.isfinite(best):
        raise ValueError(f"the largest logit is {best}: no token is drawn from logits that are not finite (T195)")
    return logits


def walk_like_cpu(logits: Any, temperature: float, topp: float, topk: int = 0, minp: float = 0.0) -> dict[str, Any]:
    """Kernel-parity probability walk (float32 probs, float64 cumulative sums)."""
    finite_like_cpu(logits)
    best = np.float32(logits[argmax_like_cpu(logits)])
    nucleus = topp > 0.0 and topp < 1.0
    temp32 = np.float32(temperature)
    lowest = (
        np.float32(best - np.float32(temp32 * np.float32(16.118095)))
        if nucleus
        else np.float32(-3.4028234663852886e38)
    )
    inverse = np.float32(np.float32(1.0) / temp32)
    probs: list[np.float32] = []
    index: list[int] = []
    for i, raw in enumerate(logits):
        v = np.float32(raw)
        if v >= lowest:
            probs.append(np.float32(np.float32(v - best) * inverse))
            index.append(i)
    simd = len(probs) - (len(probs) % 4)
    exp_floor = float(np.float32(math.exp(-87.0)))
    probs_f = [
        (exp_floor if k < simd else 0.0) if float(x) < -87.0 else float(np.float32(math.exp(float(x))))
        for k, x in enumerate(probs)
    ]
    total = sum(probs_f)
    top = max(probs_f) if probs_f else 0.0
    order = list(range(len(probs_f)))
    narrowed = topk > 0 and topk < len(probs_f)
    if narrowed:
        order.sort(key=lambda k: (-probs_f[k], index[k]))
        order = order[:topk]
        total = sum(probs_f[k] for k in order)
    least = float(np.float32(np.float32(min(float(np.float32(minp)), 1.0)) * np.float32(top))) if minp > 0.0 else 0.0
    last = len(order) - 1
    if nucleus or narrowed:
        cutoff = min(((1.0 - float(np.float32(topp))) / (len(order) - 1 if len(order) > 1 else 1)) * total, top) if nucleus else 0.0
        order = [k for k in order if probs_f[k] >= cutoff and probs_f[k] >= least]
        order.sort(key=lambda k: (-probs_f[k], index[k]))
        limit = float(np.float32(topp)) * total if nucleus else math.inf
        s = 0.0
        last = len(order) - 1
        for k, idx in enumerate(order):
            s += probs_f[idx]
            if s >= limit:
                last = k
                break
    elif minp > 0.0:
        order = [k for k in order if probs_f[k] >= least]
        last = len(order) - 1
    tokens: list[int] = []
    cumulative: list[float] = []
    s = 0.0
    for k in range(last + 1):
        idx = order[k]
        s += probs_f[idx]
        tokens.append(index[idx])
        cumulative.append(s)
    return {"tokens": tokens, "cumulative": cumulative, "mass": s}


def sample_like_cpu(logits: Any, temperature: float, topp: float, random_value: float, topk: int = 0, minp: float = 0.0) -> int:
    """Draw a token matching kernels/kernel/sample.ts."""
    if temperature == 0.0:
        return argmax_like_cpu(finite_like_cpu(logits))
    walk = walk_like_cpu(logits, temperature, topp, topk, minp)
    goal = random_value * walk["mass"]
    for tok, cum in zip(walk["tokens"], walk["cumulative"], strict=True):
        if cum > goal:
            return int(tok)
    return int(walk["tokens"][-1])
