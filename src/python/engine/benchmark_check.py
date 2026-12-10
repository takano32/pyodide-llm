"""T973.1: Canonical Python benchmark CPU verification & section planning.

Unifies CPU numerical verification from src/runtime/benchmark/gpu/
(check, layercheck, generatecheck, ternary, halves) and section planning
from src/runtime/benchmark/{sections,nextgen}.ts.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from engine.sampler import penalize_like_cpu, sample_like_cpu, walk_like_cpu

BENCHMARK_MODES = ("quick", "everything", "gpu")


def max_relative_error(got: np.ndarray, want: np.ndarray, floor: float = 1e-30) -> float:
    """Compute max(|got - want|) / max(max(|want|), floor)."""
    g = np.asarray(got, dtype=np.float64).reshape(-1)
    w = np.asarray(want, dtype=np.float64).reshape(-1)
    if g.shape != w.shape:
        raise ValueError(f"Shape mismatch: {g.shape} vs {w.shape}")
    if g.size == 0:
        return 0.0
    if not (np.all(np.isfinite(g)) and np.all(np.isfinite(w))):
        return math.inf
    denom = max(float(np.max(np.abs(w))), floor)
    return float(np.max(np.abs(g - w))) / denom


def verify_layer_output(got: np.ndarray, want: np.ndarray, tolerance: float = 1e-3) -> dict[str, Any]:
    """Verify a GPU layer output tensor against float64 CPU reference."""
    rel = max_relative_error(got, want)
    return {"ok": rel <= tolerance, "rel_error": rel, "tolerance": tolerance}


def verify_ternary_packing(trits: Sequence[int]) -> dict[str, Any]:
    """Verify 2-bit packed ternary weights {-1, 0, +1} round-trip cleanly (4 trits/byte)."""
    vals = [int(t) for t in trits]
    if any(t not in (-1, 0, 1) for t in vals):
        raise ValueError("Ternary weights must be in {-1, 0, +1}")
    padded = vals + [0] * ((4 - len(vals) % 4) % 4)
    enc_map = {-1: 0, 0: 1, 1: 2}
    dec_map = {0: -1, 1: 0, 2: 1}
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


def verify_float16_roundtrip(values: np.ndarray, tolerance: float = 1e-3) -> dict[str, Any]:
    """Verify IEEE-754 float16 conversion precision (benchmark/gpu/halves.ts)."""
    f32 = np.asarray(values, dtype=np.float32)
    f16 = f32.astype(np.float16).astype(np.float32)
    rel = max_relative_error(f16, f32)
    return {"ok": rel <= tolerance, "rel_error": rel}


def verify_sampler_step(
    logits: np.ndarray,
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
    cpu_logits = np.asarray(logits, dtype=np.float32).copy()
    penalize_like_cpu(cpu_logits, history, penalty, presence)
    expected = sample_like_cpu(cpu_logits, temperature, topp, random_value)
    if gpu_token == expected:
        return {"ok": True, "exact": True, "expected": expected, "got": gpu_token}
    if temperature == 0.0:
        return {"ok": False, "exact": False, "expected": expected, "got": gpu_token}
    walk = walk_like_cpu(cpu_logits, temperature, topp)
    goal = random_value * walk["mass"]
    band = edge * walk["mass"]
    acceptable = [
        tok
        for j, tok in enumerate(walk["tokens"])
        if walk["cumulative"][j] > goal - band
        and (walk["cumulative"][j - 1] if j > 0 else 0.0) <= goal + band
    ]
    return {"ok": gpu_token in acceptable, "exact": False, "expected": expected, "got": gpu_token, "acceptable": acceptable}


def plan_benchmark_sections(mode: str, *, has_webgpu: bool) -> list[str]:
    """Return ordered section list for the 3 benchmark modes (quick / everything / gpu)."""
    if mode not in BENCHMARK_MODES:
        raise ValueError(f"Unknown benchmark mode: {mode!r}")
    if mode == "quick":
        return ["device", "cpu", "gpu"] if has_webgpu else ["device", "cpu"]
    if mode == "gpu":
        return ["device", "gpu", "gpu-check"] if has_webgpu else ["device"]
    # everything
    sections = ["device", "cpu", "line", "storage", "model", "nextgen"]
    if has_webgpu:
        sections.extend(["gpu", "gpu-check"])
    return sections
