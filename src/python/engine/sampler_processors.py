# T1198: Logit processors (DRY, frequency penalty, logit bias, logit mask), distribution transforms
# (XTC, Mirostat v2), stop-string matcher, and sampling parameter normalization.
#
# This file is under the Mozilla Public License 2.0 (the LICENSE file at the top of the repository).
# T668: DRY's penalty (dry_penalties()) takes its form from llama.cpp's llama_sampler_dry_apply()
# (src/llama-sampler.cpp, https://github.com/ggml-org/llama.cpp, commit b1b770d9, 2026-11-21),
# under the MIT License, Copyright (c) 2023-2026 The ggml authors.
from __future__ import annotations

import math
from collections.abc import Collection, Iterable, Sequence
from typing import Any, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

REPETITION_WINDOW = 64
NOT_FINITE = "The model computed logits that are not finite numbers (NaN or infinity), so no token can be drawn: its weights are broken or its numbers overflowed."
F32_MAX_LOG = float(np.float32(88.7228391))
CAPPED_BASE = float(np.float32(1.000001))
MAX_STOP_STRINGS = 16
MAX_STOP_STRING_CHARS = 256


def dry_cap(base: float) -> int:
    """T668: the largest exponent of DRY's penalty for a float32 base (0: none), llama.cpp's max_exponent: the
    logarithm of the largest float32 over the base's, in float32 (llama.cpp's logf() may differ from the float32 of
    the float64 logarithm in the last bit: only a quotient on a whole number would tell), where the base is more than
    1.000001. The kernel is handed it (a WebAssembly side module has no logarithm without a data segment)."""
    return int(np.float32(F32_MAX_LOG) / np.float32(math.log(base))) if base > CAPPED_BASE else 0


def dry_penalties(
    window: Sequence[int],
    breaking: Collection[int],
    multiplier: float,
    base: float,
    allowed: int,
) -> dict[int, np.float32]:
    """T668: DRY's penalty of each token it penalizes, {token: the float32 taken off its logit}, after the tokens of
    window (the latest written, the oldest first). breaking: the tokens that are sequence breakers. multiplier and
    base are float32 (as the kernel takes them), allowed a whole number.

    llama.cpp's llama_sampler_dry_apply()'s steps (the notice at the head of this file), and kernels/kernel/sample.ts's
    dry() and shaders/likecpu.ts's dryLikeCpu() take the same: (1) a run reaches back no further than the latest
    breaker; (2) for each shift k, how long a run of the tokens up to the k-th latest is also the end of the window
    (the Z-algorithm on the window backwards), at most (1)'s; (3) the token after each run of allowed tokens or more
    would carry it on, and the longest of its runs counts; (4) a token that is no breaker loses
    multiplier * base ** (that run - allowed), the exponent at most FLOAT_MAX_LOG / log(base) (in float32) where the
    base is more than 1.000001. The power is multiplied out (the base times itself, in float64) where llama.cpp calls
    pow(): the three of this page give the same float32 that way, and llama.cpp's differs from it only in the last
    bits of a float64 (in a float32 only where it falls on a border)."""
    count = len(window)
    if count <= allowed:
        return {}
    back = window[::-1]  # back[j]: the j-th latest
    # (1) the latest breaker limits a run
    limit = count
    for j in range(count):
        if back[j] in breaking:
            limit = j
            break
    if limit < allowed:
        return {}
    # (2) repeats[k]: how long a run up to the k-th latest is also the end of the window (at most limit)
    repeats = [0] * count
    left = right = 0
    for k in range(1, count):
        if k > right:
            n = 0
            while n + k < count and back[n] == back[n + k]:
                n += 1
            if n > 0:
                left, right = k, k + n - 1
        elif repeats[k - left] < right - k + 1:
            n = repeats[k - left]
        else:
            i = right + 1
            while i < count and back[i] == back[i - k]:
                i += 1
            n = i - k
            left, right = k, i - 1
        repeats[k] = min(n, limit)
    # (3) the longest run each token would carry on
    longest: dict[int, int] = {}
    for k in range(1, count):
        if repeats[k] >= allowed:
            token = back[k - 1]
            if longest.get(token, -1) < repeats[k]:
                longest[token] = repeats[k]
    # (4) the penalties
    most = dry_cap(base)
    penalties: dict[int, np.float32] = {}
    for token, run in longest.items():
        if token in breaking:
            continue
        exponent = run - allowed
        if most > 0 and exponent > most:
            exponent = most
        power = 1.0
        for _ in range(exponent):
            power *= base
        penalties[token] = np.float32(multiplier * power)
    return penalties


def dry_window(written: Sequence[int], last: int) -> Sequence[int]:
    """T668: the tokens written that DRY looks at: the latest last of them (-1: all)"""
    return written if last < 0 else written[max(len(written) - last, 0):]


def greedy(logits: NDArray[Any]) -> int:
    """Greedy argmax sampling: take the token with the highest probability. NumPy's argmax takes a NaN for the
    largest, so the logit it picks is finite exactly when the largest one is (T195)."""
    token = int(np.argmax(logits))
    if not math.isfinite(logits[token]):
        raise ValueError(NOT_FINITE)
    return token


def apply_logit_mask(logits: NDArray[Any], mask: ArrayLike) -> NDArray[Any]:
    """Apply a grammar/constraint logit mask in-place (T916).

    Accepts either a boolean array (True = allowed, False = disallowed -> -inf)
    or a float additive mask (0.0 = allowed, -inf = disallowed).
    Raises ValueError if the mask disallows every token.
    """
    arr: NDArray[Any] = np.asarray(mask)
    if arr.shape != logits.shape:
        raise ValueError(f"logit mask shape {arr.shape} does not match logits shape {logits.shape}")
    if arr.dtype == np.bool_:
        if not np.any(arr):
            raise ValueError("logit mask disallowed all tokens")
        logits[~arr] = -np.inf
    else:
        allowed = np.isfinite(arr)
        if not np.any(allowed):
            raise ValueError("logit mask disallowed all tokens")
        logits += arr.astype(logits.dtype, copy=False)
    return logits


def apply_frequency_penalty(logits: NDArray[Any], written: Sequence[int], penalty: float) -> NDArray[Any]:
    """T959.1.1: subtract frequency_penalty * count(token in recent written) from logits in-place."""
    if penalty == 0.0 or not written:
        return logits
    recent = written[-REPETITION_WINDOW:]
    tokens, counts = np.unique(recent, return_counts=True)
    logits[tokens] -= np.float32(penalty) * counts.astype(np.float32)
    return logits


def apply_logit_bias(logits: NDArray[Any], logit_bias: Sequence[tuple[int, float]]) -> NDArray[Any]:
    """T959.1.1: add per-token additive bias to logits in-place, ignoring out-of-vocabulary ids."""
    if not logit_bias:
        return logits
    vocab = logits.size
    for tid, bias in logit_bias:
        if 0 <= tid < vocab:
            logits[tid] += np.float32(bias)
    return logits


def apply_xtc(
    candidates: NDArray[Any],
    probabilities: NDArray[Any],
    xtc_probability: float,
    xtc_threshold: float,
    rng: np.random.Generator,
) -> tuple[NDArray[Any], NDArray[Any]]:
    """T959.1.4: Exclude Top Choices (XTC) sampler step.

    With probability xtc_probability, excludes all candidates whose probability is at least xtc_threshold
    except the lowest-probability one among them, then renormalizes.
    """
    if xtc_probability <= 0.0 or probabilities.size < 2:
        return candidates, probabilities
    if rng.random() >= xtc_probability:
        return candidates, probabilities
    above = np.flatnonzero(probabilities >= xtc_threshold)
    if above.size < 2:
        return candidates, probabilities
    # Keep the lowest-probability token among those >= threshold (ties: keep the last one)
    min_prob = probabilities[above].min()
    keep_among_above = int(above[np.flatnonzero(probabilities[above] == min_prob)[-1]])
    keep_mask = np.ones(probabilities.size, dtype=np.bool_)
    keep_mask[above] = False
    keep_mask[keep_among_above] = True
    kept_candidates = candidates[keep_mask]
    kept_probs = probabilities[keep_mask]
    total = float(kept_probs.sum())
    if total > 0.0 and math.isfinite(total):
        kept_probs = kept_probs / total
    return kept_candidates, kept_probs


def sample_mirostat_v2(
    logits: NDArray[Any],
    temperature: float,
    tau: float,
    eta: float,
    mu_state: list[float],
    rng: np.random.Generator,
) -> int:
    """T959.1.3: Mirostat v2 adaptive target-entropy sampler (Basu et al. 2021 / llama.cpp)."""
    best = logits.max()
    if not math.isfinite(best):
        raise ValueError(NOT_FINITE)
    probs = np.exp((logits - best) / temperature).astype(np.float64)
    probs /= probs.sum()
    order = np.argsort(-probs, kind="stable")
    sorted_probs = probs[order]
    surprisals = -np.log2(np.maximum(sorted_probs, 1e-12))
    keep = max(int(np.count_nonzero(surprisals <= mu_state[0])), 1)
    kept_tokens = order[:keep]
    kept_probs = sorted_probs[:keep]
    kept_probs = kept_probs / kept_probs.sum()
    cumulative = np.cumsum(kept_probs)
    chosen_idx = min(int(np.searchsorted(cumulative, float(rng.random() * cumulative[-1]), side="right")), keep - 1)
    observed = -math.log2(max(float(kept_probs[chosen_idx]), 1e-12))
    mu_state[0] = max(0.0, mu_state[0] - eta * (observed - tau))
    return int(kept_tokens[chosen_idx])


class StopStringMatcher:
    """T959.1.2: streaming multi-token stop string detector with minimal safe holdback buffer.

    Holds back only the longest trailing suffix that could still complete one of the stop strings,
    emitting all earlier characters immediately and stopping cleanly on the earliest match.
    """

    def __init__(self, stops: str | Iterable[Any] | None = None) -> None:
        cleaned: list[str] = []
        raw_list: list[Any]
        if isinstance(stops, str):
            raw_list = [stops]
        elif stops is None:
            raw_list = []
        else:
            raw_list = list(stops)
        for item in raw_list:
            if isinstance(item, str) and item and item not in cleaned:
                cleaned.append(item[:MAX_STOP_STRING_CHARS])
                if len(cleaned) >= MAX_STOP_STRINGS:
                    break
        self.stops: tuple[str, ...] = tuple(cleaned)
        self.max_len = max((len(s) for s in self.stops), default=0)
        self._buf = ""
        self.matched: str | None = None

    @property
    def active(self) -> bool:
        return bool(self.stops)

    def feed(self, piece: str) -> tuple[str, bool]:
        if not self.stops:
            return piece, False
        self._buf += piece
        earliest = -1
        hit: str | None = None
        for stop in self.stops:
            idx = self._buf.find(stop)
            if idx != -1 and (earliest == -1 or idx < earliest):
                earliest = idx
                hit = stop
        if earliest != -1:
            emit = self._buf[:earliest]
            self._buf = ""
            self.matched = hit
            return emit, True
        hold = 0
        limit = min(len(self._buf), self.max_len - 1)
        for length in range(limit, 0, -1):
            suffix = self._buf[-length:]
            if any(stop.startswith(suffix) for stop in self.stops):
                hold = length
                break
        safe_end = len(self._buf) - hold
        emit = self._buf[:safe_end]
        self._buf = self._buf[safe_end:]
        return emit, False

    def flush(self) -> str:
        rem = self._buf
        self._buf = ""
        return rem


_FLOAT_SAMPLING_BOUNDS: tuple[tuple[str, float, float, float], ...] = (
    ("temperature", 0.0, 2.0, 0.0),
    ("topp", 0.0, 1.0, 0.9),
    ("repetition_penalty", 0.1, 10.0, 1.0),
    ("min_p", 0.0, 1.0, 0.0),
    ("presence_penalty", 0.0, 2.0, 0.0),
    ("frequency_penalty", 0.0, 2.0, 0.0),
    ("mirostat_tau", 0.1, 20.0, 5.0),
    ("mirostat_eta", 0.001, 1.0, 0.1),
    ("xtc_probability", 0.0, 1.0, 0.0),
    ("xtc_threshold", 0.001, 0.5, 0.1),
)


def _clamp_finite_float(val: Any, low: float, high: float, default: float) -> float:
    if isinstance(val, bool):
        return default
    try:
        num = float(val)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(num):
        return default
    return min(max(num, low), high)


def _clamp_int_range(val: Any, low: int, high: int, default: int) -> int:
    if isinstance(val, bool):
        return default
    try:
        num = float(val)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(num):
        return default
    return min(max(int(round(num)), low), high)


def _normalize_logit_bias_param(raw_bias: object, vocab_size: int | None) -> tuple[tuple[int, float], ...]:
    pairs: list[Any] = (
        list(cast(dict[Any, Any], raw_bias).items())
        if isinstance(raw_bias, dict)
        else (list(cast(Sequence[Any], raw_bias)) if isinstance(raw_bias, (list, tuple)) else [])
    )
    clean_bias: dict[int, float] = {}
    for entry in pairs:
        if not isinstance(entry, (list, tuple)):
            continue
        entry_seq = cast(Sequence[Any], entry)
        if len(entry_seq) != 2:
            continue
        raw_tid, raw_val = entry_seq
        if isinstance(raw_tid, bool) or isinstance(raw_val, bool):
            continue
        try:
            tid = int(raw_tid.strip()) if isinstance(raw_tid, str) else int(raw_tid)
            val = float(raw_val)
        except (TypeError, ValueError):
            continue
        if tid < 0 or (vocab_size is not None and tid >= vocab_size) or not math.isfinite(val):
            continue
        clean_bias[tid] = min(max(val, -100.0), 100.0)
    return tuple(sorted(clean_bias.items()))


def _normalize_stop_param(raw_stop: object) -> list[str]:
    raw_stops: list[Any] = (
        [raw_stop]
        if isinstance(raw_stop, str)
        else (list(cast(Sequence[Any], raw_stop)) if isinstance(raw_stop, (list, tuple)) else [])
    )
    clean_stops: list[str] = []
    for s in raw_stops:
        if isinstance(s, str) and s and s not in clean_stops:
            clean_stops.append(s[:MAX_STOP_STRING_CHARS])
            if len(clean_stops) >= MAX_STOP_STRINGS:
                break
    return clean_stops


def normalize_sampling_params(raw: dict[str, Any], vocab_size: int | None = None) -> dict[str, Any]:
    """T959.2.3: safely normalize untrusted sampling parameters (URL / OpenAI-compatible API).

    Clamps out-of-range numeric values, drops negative or out-of-vocabulary logit_bias ids,
    sanitizes stop strings, and preserves valid keys for Sampling / generate().
    """
    if not isinstance(cast(object, raw), dict):
        return {}
    out: dict[str, Any] = {}
    for key, low, high, default in _FLOAT_SAMPLING_BOUNDS:
        if key in raw:
            out[key] = _clamp_finite_float(raw[key], low, high, default)
    if "top_k" in raw:
        out["top_k"] = _clamp_int_range(raw["top_k"], 0, 1 << 20, 0)
    if "mirostat_mode" in raw:
        out["mirostat_mode"] = 2 if _clamp_int_range(raw["mirostat_mode"], 0, 2, 0) == 2 else 0
    if "logit_bias" in raw:
        out["logit_bias"] = _normalize_logit_bias_param(raw["logit_bias"], vocab_size)
    if "stop" in raw:
        out["stop"] = _normalize_stop_param(raw["stop"])
    return out
