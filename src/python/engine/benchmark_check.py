"""T973.1, T1605: Canonical Python benchmark CPU verification & section planning.

Unifies CPU numerical verification from src/runtime/benchmark/gpu/
(check, layercheck, generatecheck, ternary, halves) and section planning
from src/runtime/benchmark/{sections,nextgen}.ts.
"""

from __future__ import annotations

import math
import operator
from collections.abc import Sequence
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from engine.sampler import penalize_like_cpu, sample_like_cpu, walk_like_cpu

BENCHMARK_MODES: tuple[str, ...] = ("quick", "everything", "gpu")
MAX_VERIFY_ELEMENTS: int = 16_777_216  # 16M-element defensive memory ceiling
MAX_TERNARY_TRITS: int = 16_777_216


def _require_finite_float(
    value: Any,
    name: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
    strict_min: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.floating, np.integer)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    out = float(cast(int | float | np.floating[Any] | np.integer[Any], value))
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if min_value is not None and (out <= min_value if strict_min else out < min_value):
        op = ">" if strict_min else ">="
        raise ValueError(f"{name} must be {op} {min_value}, got {out!r}")
    if max_value is not None and out > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {out!r}")
    return out


def _require_int(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer, got bool {value!r}")
    try:
        return operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be an integer, got {value!r}") from exc


def _as_float_array(
    values: Any,
    name: str,
    dtype: type[np.floating[Any]],
    *,
    max_elements: int | None = None,
) -> NDArray[Any]:
    if values is None or isinstance(values, (str, bytes, bytearray)):
        raise ValueError(f"{name} must be a numeric array, got {type(values).__name__}")
    try:
        arr = np.asarray(values, dtype=dtype)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} could not be converted to {dtype.__name__}: {exc}") from exc
    limit = MAX_VERIFY_ELEMENTS if max_elements is None else max_elements
    if arr.size > limit:
        raise ValueError(f"{name} exceeds maximum supported element count ({arr.size} > {limit})")
    return arr


def max_relative_error(
    got: NDArray[Any] | Sequence[float],
    want: NDArray[Any] | Sequence[float],
    floor: float = 1e-30,
) -> float:
    """Compute max(|got - want|) / max(max(|want|), floor)."""
    floor_f = _require_finite_float(floor, "floor", min_value=0.0, strict_min=True)
    g = _as_float_array(got, "got", np.float64).reshape(-1)
    w = _as_float_array(want, "want", np.float64).reshape(-1)
    if g.shape != w.shape:
        raise ValueError(f"Shape mismatch: {g.shape} vs {w.shape}")
    if g.size == 0:
        return 0.0
    if not (np.all(np.isfinite(g)) and np.all(np.isfinite(w))):
        return math.inf
    denom = max(float(np.max(np.abs(w))), floor_f)
    return float(np.max(np.abs(g - w))) / denom


def verify_layer_output(
    got: NDArray[Any] | Sequence[float],
    want: NDArray[Any] | Sequence[float],
    tolerance: float = 1e-3,
) -> dict[str, Any]:
    """Verify a GPU layer output tensor against float64 CPU reference."""
    tol = _require_finite_float(tolerance, "tolerance", min_value=0.0)
    rel = max_relative_error(got, want)
    return {"ok": rel <= tol, "rel_error": rel, "tolerance": tol}


def verify_ternary_packing(trits: Sequence[int]) -> dict[str, Any]:
    """Verify 2-bit packed ternary weights {-1, 0, +1} round-trip cleanly (4 trits/byte)."""
    raw_trits: object = cast(object, trits)
    if raw_trits is None or isinstance(raw_trits, (str, bytes, bytearray)):
        raise ValueError(f"trits must be a sequence of integers, got {type(trits).__name__}")
    if not isinstance(raw_trits, (Sequence, np.ndarray)):
        raise ValueError(f"trits must be a sequence of integers, got {type(trits).__name__}")
    if len(trits) > MAX_TERNARY_TRITS:
        raise ValueError(f"trits exceeds maximum supported count ({len(trits)} > {MAX_TERNARY_TRITS})")
    vals: list[int] = [_require_int(t, "trit") for t in trits]
    if any(t not in (-1, 0, 1) for t in vals):
        raise ValueError("Ternary weights must be in {-1, 0, +1}")
    padded = vals + [0] * ((4 - len(vals) % 4) % 4)
    enc_map: dict[int, int] = {-1: 0, 0: 1, 1: 2}
    dec_map: dict[int, int] = {0: -1, 1: 0, 2: 1}
    packed = bytearray()
    for i in range(0, len(padded), 4):
        b = (
            (enc_map[padded[i]] << 0)
            | (enc_map[padded[i + 1]] << 2)
            | (enc_map[padded[i + 2]] << 4)
            | (enc_map[padded[i + 3]] << 6)
        )
        packed.append(b)
    unpacked: list[int] = []
    for b in packed:
        unpacked.extend(dec_map[(b >> shift) & 0x3] for shift in (0, 2, 4, 6))
    unpacked = unpacked[: len(vals)]
    return {"ok": unpacked == vals, "packed_bytes": len(packed), "count": len(vals)}


def verify_float16_roundtrip(
    values: NDArray[Any] | Sequence[float],
    tolerance: float = 1e-3,
) -> dict[str, Any]:
    """Verify IEEE-754 float16 conversion precision (benchmark/gpu/halves.ts)."""
    tol = _require_finite_float(tolerance, "tolerance", min_value=0.0)
    f32 = _as_float_array(values, "values", np.float32)
    with np.errstate(over="ignore", invalid="ignore"):
        f16 = f32.astype(np.float16).astype(np.float32)
    rel = max_relative_error(f16, f32)
    return {"ok": rel <= tol, "rel_error": rel}


def verify_sampler_step(
    logits: NDArray[Any] | Sequence[float],
    *,
    gpu_token: int,
    history: Sequence[int],
    temperature: float,
    topp: float,
    random_value: float,
    penalty: float = 1.0,
    presence: float = 0.0,
    edge: float = 1e-4,
) -> dict[str, Any]:
    """Verify a GPU-sampled token against Python CPU sampler reference (generatecheck.ts)."""
    cpu_logits = _as_float_array(logits, "logits", np.float32).reshape(-1).copy()
    if cpu_logits.size == 0:
        raise ValueError("logits must not be empty")
    if not np.all(np.isfinite(cpu_logits)):
        raise ValueError("logits must contain only finite values")

    tok_id = _require_int(gpu_token, "gpu_token")
    if tok_id < 0 or tok_id >= cpu_logits.size:
        raise ValueError(f"gpu_token {tok_id} out of range for vocab size {cpu_logits.size}")

    raw_hist: object = cast(object, history)
    if raw_hist is None or isinstance(raw_hist, (str, bytes, bytearray)):
        raise ValueError(f"history must be a sequence of token IDs, got {type(history).__name__}")
    hist_ids = [_require_int(h, "history token") for h in history]

    temp = _require_finite_float(temperature, "temperature", min_value=0.0)
    top_p = _require_finite_float(topp, "topp", min_value=0.0, max_value=1.0, strict_min=True)
    rand_val = _require_finite_float(random_value, "random_value", min_value=0.0, max_value=1.0)
    pen = _require_finite_float(penalty, "penalty", min_value=0.0, strict_min=True)
    pres = _require_finite_float(presence, "presence")
    edge_val = _require_finite_float(edge, "edge", min_value=0.0)

    penalize_like_cpu(cpu_logits, hist_ids, pen, pres)
    expected = sample_like_cpu(cpu_logits, temp, top_p, rand_val)
    if tok_id == expected:
        return {"ok": True, "exact": True, "expected": expected, "got": tok_id}
    if temp == 0.0:
        return {"ok": False, "exact": False, "expected": expected, "got": tok_id}
    walk = walk_like_cpu(cpu_logits, temp, top_p)
    goal = rand_val * walk["mass"]
    band = edge_val * walk["mass"]
    acceptable = [
        tok
        for j, tok in enumerate(walk["tokens"])
        if walk["cumulative"][j] > goal - band
        and (walk["cumulative"][j - 1] if j > 0 else 0.0) <= goal + band
    ]
    return {"ok": tok_id in acceptable, "exact": False, "expected": expected, "got": tok_id, "acceptable": acceptable}


def plan_benchmark_sections(mode: str, *, has_webgpu: bool) -> list[str]:
    """Return ordered section list for the 3 benchmark modes (quick / everything / gpu)."""
    if not isinstance(cast(object, mode), str) or mode not in BENCHMARK_MODES:
        raise ValueError(f"Unknown benchmark mode: {mode!r}")
    if not isinstance(cast(object, has_webgpu), bool):
        raise ValueError(f"has_webgpu must be a bool, got {has_webgpu!r}")
    if mode == "quick":
        return ["device", "cpu", "gpu"] if has_webgpu else ["device", "cpu"]
    if mode == "gpu":
        return ["device", "gpu", "gpu-check"] if has_webgpu else ["device"]
    # everything
    sections = ["device", "cpu", "line", "storage", "model", "nextgen"]
    if has_webgpu:
        sections.extend(["gpu", "gpu-check"])
    return sections
