"""T3070: Pure-NumPy math helpers for classic, code, and multilingual LLM families.

Covers:
- ALiBi (Attention with Linear Biases) slopes and bias tensors (`bloom`, `mpt`, `baichuan`, `falcon`)
- Squared ReLU (`relu2`) activation (`arcee`, `bitnet`)
- xIELU (`xielu`) activation (`apertus`)
"""

from __future__ import annotations

import math
from typing import Any, Final, TypeGuard, cast

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "DEFAULT_ALIBI_BIAS_MAX",
    "DEFAULT_XIELU_ALPHA_N",
    "DEFAULT_XIELU_ALPHA_P",
    "DEFAULT_XIELU_BETA",
    "DEFAULT_XIELU_EPS",
    "alibi_bias",
    "QUICK_GELU_SCALE",
    "alibi_slopes",
    "quick_gelu",
    "relu2",
    "xielu",
]

DEFAULT_ALIBI_BIAS_MAX: Final[float] = 8.0
DEFAULT_XIELU_ALPHA_P: Final[float] = 0.8
DEFAULT_XIELU_ALPHA_N: Final[float] = 0.8
DEFAULT_XIELU_BETA: Final[float] = 0.5
DEFAULT_XIELU_EPS: Final[float] = -1e-6
QUICK_GELU_SCALE: Final[float] = 1.702


def _is_positive_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _is_non_negative_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _validate_finite_float(value: object, name: str, *, strictly_positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.floating, np.integer)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}.")
    out = float(cast(int | float, value))
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {out!r}.")
    if strictly_positive and out <= 0.0:
        raise ValueError(f"{name} must be > 0, got {out!r}.")
    return out


def _as_finite_f32(value: Any, name: str) -> NDArray[np.float32]:
    if value is None:
        raise ValueError(f"{name} must not be None.")
    arr = np.asarray(value)
    if arr.dtype == np.bool_ or not (
        np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.integer)
    ):
        raise TypeError(f"{name} must have numeric dtype, got {arr.dtype}.")
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"{name} contains non-finite values (NaN/Inf).")
    with np.errstate(over="ignore"):
        out = arr.astype(np.float32, copy=False)
    if not bool(np.all(np.isfinite(out))):
        raise ValueError(f"{name} overflowed float32 range.")
    return out


def _softplus(x: float) -> float:
    # Numerically stable log(1 + exp(x))
    return float(np.logaddexp(0.0, x))


def alibi_slopes(n_heads: int, *, bias_max: float = DEFAULT_ALIBI_BIAS_MAX) -> NDArray[np.float32]:
    """Compute Press et al. (2021) ALiBi geometric slopes for `n_heads` attention heads.

    For power-of-2 head counts `h`, slopes are `r^1, r^2, ..., r^h` where
    `r = 2 ** (-bias_max / h)` (default `bias_max = 8.0`).
    For non-power-of-2 head counts, combines the largest power-of-2 below `n_heads`
    with extra interleaved slopes from `2 * closest_pow2` taking odd exponents.
    """
    if not _is_positive_int(n_heads):
        raise ValueError(f"n_heads must be a positive integer, got {n_heads!r}.")
    max_bias = _validate_finite_float(bias_max, "bias_max", strictly_positive=True)

    def _pow2_slopes(n: int) -> list[float]:
        start = 2.0 ** (-(2.0 ** -(math.log2(n) - math.log2(max_bias))))
        return [start * (start**i) for i in range(n)]

    closest = 1 << (n_heads.bit_length() - 1)
    if closest == n_heads:
        return np.asarray(_pow2_slopes(n_heads), dtype=np.float32)

    base = _pow2_slopes(closest)
    extra = _pow2_slopes(2 * closest)[0::2][: n_heads - closest]
    return np.asarray(base + extra, dtype=np.float32)


def alibi_bias(
    n_heads: int,
    seq_len: int,
    *,
    causal: bool = True,
    bias_max: float = DEFAULT_ALIBI_BIAS_MAX,
    offset: int = 0,
) -> NDArray[np.float32]:
    """Build an additive ALiBi attention bias tensor of shape `(n_heads, seq_len, seq_len)`.

    For query position `q` and key position `k`, the bias is `slope[h] * (k - q)`
    (with `k <= q` yielding non-positive distances and `k == q` equal to 0).
    When `causal=True`, strictly upper-triangular entries (`k > q`) are masked with `-inf`.
    """
    if not _is_positive_int(seq_len):
        raise ValueError(f"seq_len must be a positive integer, got {seq_len!r}.")
    if not _is_non_negative_int(offset):
        raise ValueError(f"offset must be a non-negative integer, got {offset!r}.")

    slopes = alibi_slopes(n_heads, bias_max=bias_max).astype(np.float64)
    q_pos = np.arange(offset, offset + seq_len, dtype=np.float64)[:, None]
    k_pos = np.arange(seq_len, dtype=np.float64)[None, :]
    rel = k_pos - q_pos  # (seq_len, seq_len), negative for past keys

    bias = slopes[:, None, None] * rel[None, :, :]
    if causal:
        mask = k_pos > q_pos
        bias = np.where(mask[None, :, :], -np.inf, bias)
    return bias.astype(np.float32)


def relu2(x: Any) -> NDArray[np.float32]:
    """Compute squared ReLU activation `max(x, 0)^2` in float32."""
    xf = _as_finite_f32(x, "x")
    r = np.maximum(xf, np.float32(0.0))
    with np.errstate(over="ignore"):
        out = (r * r).astype(np.float32)
    if not bool(np.all(np.isfinite(out))):
        raise ValueError("relu2 output overflowed float32 range.")
    return out


def xielu(
    x: Any,
    *,
    alpha_p: float = DEFAULT_XIELU_ALPHA_P,
    alpha_n: float = DEFAULT_XIELU_ALPHA_N,
    beta: float = DEFAULT_XIELU_BETA,
    eps: float = DEFAULT_XIELU_EPS,
) -> NDArray[np.float32]:
    """Compute the xIELU activation used by Apertus (Swiss AI) in float32.

    For `x > 0`:
        `softplus(alpha_p) * x^2 + beta * x`
    For `x <= 0`:
        `softplus(alpha_n) * (exp(min(x, eps)) - 1 - x) + beta * x`
    """
    xf = _as_finite_f32(x, "x").astype(np.float64)
    ap = _softplus(_validate_finite_float(alpha_p, "alpha_p"))
    an = _softplus(_validate_finite_float(alpha_n, "alpha_n"))
    b = _validate_finite_float(beta, "beta")
    e = _validate_finite_float(eps, "eps")

    pos = ap * xf * xf + b * xf
    clipped = np.minimum(xf, e)
    neg = an * (np.exp(np.clip(clipped, -80.0, 80.0)) - 1.0 - xf) + b * xf
    out = np.where(xf > 0.0, pos, neg).astype(np.float32)
    if not bool(np.all(np.isfinite(out))):
        raise ValueError("xielu output overflowed float32 range.")
    return out


def quick_gelu(x: Any) -> NDArray[np.float32]:
    """T3132: QuickGELU activation ``x * sigmoid(1.702 * x)`` in float32."""
    xf = _as_finite_f32(x, "x").astype(np.float64)
    scaled = np.clip(-QUICK_GELU_SCALE * xf, -80.0, 80.0)
    out = (xf / (1.0 + np.exp(scaled))).astype(np.float32)
    if not bool(np.all(np.isfinite(out))):
        raise ValueError("quick_gelu output overflowed float32 range.")
    return out
