"""T970.2: Canonical Python load-time planner for forward/ runtime execution.

Covers architecture classification, form/size derivation, memory footprint,
initial thread split calculation, GPU fit / GPU-alone hole planning, and
GPU device-loss recovery state transitions. Hot-path 1-token execution
(engineloop.ts, cache.ts, staging.ts, control.ts, threads.ts Atomics) stays in TS.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from engine.layout import LAYOUTS

GPU_RECOVERY_MAX_RETRIES = 2
ALIGN_BYTES = 16


def _align(n: int, step: int = ALIGN_BYTES) -> int:
    return ((n + step - 1) // step) * step


def architecture_of(arch: str) -> dict[str, Any]:
    """Return canonical architecture descriptor from engine.layout.LAYOUTS SSOT."""
    lay = LAYOUTS.get(arch, LAYOUTS["llama"])
    return {
        "positions": bool(lay.rope == "none"),
        "gate": bool(getattr(lay, "gate", False) or getattr(lay, "head_gate", False)),
        "headGate": bool(getattr(lay, "head_gate", False)),
        "rope": bool(lay.rope and lay.rope != "none"),
        "gatedFfn": bool(lay.gated_ffn),
        "layerNorm": bool(lay.layer_norm),
        "activation": str(lay.activation),
        "local": bool(lay.local),
    }


def sizes_of_form(header: Sequence[int], form: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Derive canonical layer/head/FFN dimensions from a 7-int checkpoint header + form."""
    if len(header) < 7:
        raise ValueError(f"Expected 7-int header, got {len(header)}")
    dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_raw, seq_len = [int(x) for x in header[:7]]
    form = form or {}
    arch = str(form.get("arch", "llama"))
    spec = architecture_of(arch)
    head_dim = int(form.get("head_dim") or (dim // max(n_heads, 1)))
    kv_dim = n_kv_heads * head_dim
    double_layers = form.get("double") or []
    moe = form.get("moe") or {}
    max_hidden = max(
        2 * hidden_dim if double_layers else hidden_dim,
        int(moe.get("expert_dim", 0) or 0),
        int(moe.get("shared_dim", 0) or 0),
    )
    return {
        "arch": arch,
        "dim": dim,
        "hidden": max_hidden,
        "layers": n_layers,
        "heads": n_heads,
        "kv_heads": n_kv_heads,
        "head_dim": head_dim,
        "kv_dim": kv_dim,
        "vocab": abs(vocab_raw),
        "seq_len": seq_len,
        "gate": bool(spec.get("gate", False)),
        "head_gate": bool(spec.get("headGate", False)),
        "rope": bool(spec.get("rope", True)),
        "gated_ffn": bool(spec.get("gatedFfn", True)),
    }


def plan_memory_footprint(
    header: Sequence[int],
    form: Mapping[str, Any] | None = None,
    *,
    half_kv: bool = True,
    max_seq_len: int | None = None,
) -> dict[str, int]:
    """Compute load-time KV-cache and scratch workspace byte budgets."""
    sz = sizes_of_form(header, form)
    seq = int(max_seq_len if max_seq_len is not None else sz["seq_len"])
    kv_elem_bytes = 2 if half_kv else 4
    kv_bytes_per_layer = 2 * seq * sz["kv_dim"] * kv_elem_bytes
    kv_total = sz["layers"] * kv_bytes_per_layer
    # Activation scratch: stream + q/k/v + ffn hidden + logits
    scratch = _align(
        4 * (
            4 * sz["dim"]
            + 2 * sz["heads"] * sz["head_dim"]
            + 3 * sz["hidden"]
            + sz["vocab"]
        )
    )
    return {
        "kv_bytes_per_layer": kv_bytes_per_layer,
        "kv_total_bytes": kv_total,
        "scratch_bytes": scratch,
        "total_runtime_bytes": kv_total + scratch,
    }


def plan_thread_splits(rows: int, threads: int, align: int = 1) -> list[tuple[int, int]]:
    """Partition `rows` across `threads` workers with optional row alignment."""
    if rows <= 0 or threads <= 0:
        return []
    n = min(threads, max(1, rows // max(align, 1)))
    if n <= 1:
        return [(0, rows)]
    splits: list[tuple[int, int]] = []
    start = 0
    for i in range(n):
        if i == n - 1:
            end = rows
        else:
            raw_end = round((i + 1) * rows / n)
            end = min(rows, max(start, (raw_end // align) * align))
        if end > start:
            splits.append((start, end))
            start = end
    if start < rows:
        if splits:
            prev_s, _ = splits[-1]
            splits[-1] = (prev_s, rows)
        else:
            splits.append((0, rows))
    return splits


def plan_gpu_fit(
    model_bytes: int,
    kv_bytes: int,
    *,
    max_buffer_size: int,
    max_storage_binding: int,
    vram_budget: int,
) -> dict[str, Any]:
    """Decide whether a model fits on WebGPU alone, hybrid, or CPU-only."""
    needed = model_bytes + kv_bytes
    if max_buffer_size <= 0 or max_storage_binding <= 0 or vram_budget <= 0:
        return {"mode": "cpu", "fits_alone": False, "reason": "no_webgpu_limits"}
    if needed <= vram_budget and model_bytes <= max_buffer_size:
        return {"mode": "gpu-alone", "fits_alone": True, "reason": "fits_vram_budget"}
    if kv_bytes <= vram_budget and max_storage_binding >= 16 * 1024 * 1024:
        return {"mode": "gpu-hybrid", "fits_alone": False, "reason": "exceeds_alone_budget"}
    return {"mode": "cpu", "fits_alone": False, "reason": "insufficient_vram"}


@dataclass
class GpuRecoveryPlanner:
    """Deterministic WebGPU device-lost recovery state machine (GPU_RECOVERY_MAX_RETRIES = 2)."""

    max_retries: int = GPU_RECOVERY_MAX_RETRIES
    retries: int = 0
    fell_back_to_cpu: bool = False

    def on_device_lost(self, reason: str = "unknown") -> dict[str, Any]:
        if self.fell_back_to_cpu or self.retries >= self.max_retries:
            self.fell_back_to_cpu = True
            return {"action": "fallback-cpu", "retries": self.retries, "reason": reason}
        self.retries += 1
        return {"action": "retry-gpu", "retries": self.retries, "reason": reason}

    def reset(self) -> None:
        self.retries = 0
        self.fell_back_to_cpu = False
