"""src/python/convert/weight_stats.py (T1154): Weight distribution statistics (-1 / 0 / +1 ratios
and scale health diagnostics) for binary (Bonsai 1-bit) and ternary (BitNet 1.58-bit) conversion.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from engine.packing import unpack_binary, unpack_ternary
from numpy.typing import NDArray


@dataclass(frozen=True)
class WeightDistributionStats:
    """Distribution and scale diagnostics for a packed binary or ternary weight tensor."""

    kind: str  # "binary" | "ternary"
    tensor_name: str
    total_weights: int
    neg_count: int
    zero_count: int
    pos_count: int
    invalid_count: int
    neg_ratio: float
    zero_ratio: float
    pos_ratio: float
    scale_count: int
    zero_scale_count: int
    non_finite_scale_count: int
    scale_min: float
    scale_mean: float
    scale_max: float
    warnings: tuple[str, ...] = field(default_factory=tuple)

    @property
    def healthy(self) -> bool:
        return len(self.warnings) == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "tensor_name": self.tensor_name,
            "total_weights": self.total_weights,
            "counts": {
                "-1": self.neg_count,
                "0": self.zero_count,
                "+1": self.pos_count,
                "invalid": self.invalid_count,
            },
            "ratios": {
                "-1": round(self.neg_ratio, 6),
                "0": round(self.zero_ratio, 6),
                "+1": round(self.pos_ratio, 6),
            },
            "scales": {
                "count": self.scale_count,
                "zero_count": self.zero_scale_count,
                "non_finite_count": self.non_finite_scale_count,
                "min": self.scale_min,
                "mean": self.scale_mean,
                "max": self.scale_max,
            },
            "healthy": self.healthy,
            "warnings": list(self.warnings),
        }


def _analyze_unpacked(
    kind: str,
    unpacked: NDArray[Any],
    scales: NDArray[Any],
    *,
    tensor_name: str = "",
) -> WeightDistributionStats:
    vals = np.asarray(unpacked, dtype=np.int8).reshape(-1)
    total = int(vals.size)
    neg = int(np.count_nonzero(vals == -1))
    zero = int(np.count_nonzero(vals == 0))
    pos = int(np.count_nonzero(vals == 1))
    invalid = total - neg - zero - pos

    denom = float(total) if total > 0 else 1.0
    neg_ratio = neg / denom
    zero_ratio = zero / denom
    pos_ratio = pos / denom

    sc = np.asarray(scales, dtype=np.float32).reshape(-1)
    scale_count = int(sc.size)
    finite_mask = np.isfinite(sc)
    non_finite = int(scale_count - np.count_nonzero(finite_mask))
    finite_sc = sc[finite_mask]
    zero_scales = int(np.count_nonzero(finite_sc == 0.0))
    if finite_sc.size > 0:
        s_min = float(np.min(finite_sc))
        s_mean = float(np.mean(finite_sc))
        s_max = float(np.max(finite_sc))
    else:
        s_min = s_mean = s_max = 0.0

    warnings: list[str] = []
    if total == 0:
        warnings.append("empty_tensor")
    if invalid > 0:
        warnings.append(f"invalid_codes={invalid}")
    if non_finite > 0:
        warnings.append(f"non_finite_scales={non_finite}")
    if scale_count > 0 and zero_scales == scale_count:
        warnings.append("all_zero_scales")
    elif scale_count > 0 and (zero_scales / scale_count) > 0.5:
        warnings.append(f"excessive_zero_scales={zero_scales}/{scale_count}")
    if s_max > 1000.0:
        warnings.append(f"extreme_scale_max={s_max:.3g}")
    if total > 0:
        if neg_ratio > 0.95 or pos_ratio > 0.95:
            warnings.append("collapsed_sign_distribution")
        if kind == "ternary" and zero_ratio > 0.95:
            warnings.append("collapsed_zero_distribution")

    return WeightDistributionStats(
        kind=kind,
        tensor_name=tensor_name,
        total_weights=total,
        neg_count=neg,
        zero_count=zero,
        pos_count=pos,
        invalid_count=invalid,
        neg_ratio=neg_ratio,
        zero_ratio=zero_ratio,
        pos_ratio=pos_ratio,
        scale_count=scale_count,
        zero_scale_count=zero_scales,
        non_finite_scale_count=non_finite,
        scale_min=s_min,
        scale_mean=s_mean,
        scale_max=s_max,
        warnings=tuple(warnings),
    )


def analyze_packed_ternary(
    packed: NDArray[Any],
    scales: NDArray[Any],
    *,
    tensor_name: str = "",
) -> WeightDistributionStats:
    """Compute -1 / 0 / +1 distribution and scale diagnostics for packed BitNet/PQ2_0 ternary weights."""
    return _analyze_unpacked("ternary", unpack_ternary(packed), scales, tensor_name=tensor_name)


def analyze_packed_binary(
    packed: NDArray[Any],
    scales: NDArray[Any],
    *,
    tensor_name: str = "",
) -> WeightDistributionStats:
    """Compute -1 / +1 distribution and scale diagnostics for packed Bonsai 1-bit binary weights."""
    return _analyze_unpacked("binary", unpack_binary(packed), scales, tensor_name=tensor_name)


def format_weight_distribution_log(stats: WeightDistributionStats) -> str:
    """Format a concise single-line diagnostic log string for binary/ternary conversion monitoring."""
    label = f" tensor={stats.tensor_name}" if stats.tensor_name else ""
    status = "OK" if stats.healthy else f"WARN({','.join(stats.warnings)})"
    return (
        f"[weight-stats] {stats.kind}{label} n={stats.total_weights} "
        f"(-1: {stats.neg_ratio * 100:.1f}%, 0: {stats.zero_ratio * 100:.1f}%, +1: {stats.pos_ratio * 100:.1f}%) "
        f"scale[min={stats.scale_min:.4g}, mean={stats.scale_mean:.4g}, max={stats.scale_max:.4g}] "
        f"status={status}"
    )
