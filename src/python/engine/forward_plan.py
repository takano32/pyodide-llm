"""T970.2, T1623: Canonical Python load-time planner for forward/ runtime execution.

Covers architecture classification, form/size derivation, memory footprint,
initial thread split calculation, GPU fit / GPU-alone hole planning, and
GPU device-loss recovery state transitions. Hot-path 1-token execution
(engineloop.ts, cache.ts, staging.ts, control.ts, threads.ts Atomics) stays in TS.
"""

from __future__ import annotations

import operator
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

from engine.layout import LAYOUTS

GPU_RECOVERY_MAX_RETRIES: int = 2
ALIGN_BYTES: int = 16
MIN_HYBRID_STORAGE_BINDING_BYTES: int = 16 * 1024 * 1024
MAX_PLAN_LAYERS: int = 4096
MAX_PLAN_SEQ_LEN: int = 16_777_216


def _require_int(
    value: Any,
    name: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer, got bool {value!r}")
    try:
        parsed = operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be an integer, got {value!r}") from exc
    if min_value is not None and parsed < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {parsed}")
    if max_value is not None and parsed > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {parsed}")
    return parsed


def _align(n: int, step: int = ALIGN_BYTES) -> int:
    n_val = _require_int(n, "n", min_value=0)
    step_val = _require_int(step, "step", min_value=1)
    return ((n_val + step_val - 1) // step_val) * step_val


def architecture_of(arch: str) -> dict[str, Any]:
    """Return canonical architecture descriptor from engine.layout.LAYOUTS SSOT."""
    raw_arch = cast(object, arch)
    if not isinstance(raw_arch, str) or not raw_arch.strip():
        raise ValueError(f"arch must be a non-empty string, got {arch!r}")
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
    raw_header = cast(object, header)
    if raw_header is None or isinstance(raw_header, (str, bytes, bytearray)) or not isinstance(raw_header, Sequence):
        raise ValueError(f"header must be a 7-int sequence, got {type(header).__name__}")
    if len(header) < 7:
        raise ValueError(f"Expected 7-int header, got {len(header)}")
    dim = _require_int(header[0], "header[0] (dim)", min_value=1)
    hidden_dim = _require_int(header[1], "header[1] (hidden_dim)", min_value=1)
    n_layers = _require_int(header[2], "header[2] (n_layers)", min_value=1, max_value=MAX_PLAN_LAYERS)
    n_heads = _require_int(header[3], "header[3] (n_heads)", min_value=1)
    n_kv_heads = _require_int(header[4], "header[4] (n_kv_heads)", min_value=1)
    vocab_raw = _require_int(header[5], "header[5] (vocab)")
    if vocab_raw == 0:
        raise ValueError("header[5] (vocab) must be non-zero")
    seq_len = _require_int(header[6], "header[6] (seq_len)", min_value=1, max_value=MAX_PLAN_SEQ_LEN)

    raw_form = cast(object, form)
    if raw_form is None:
        cfg: Mapping[str, Any] = {}
    elif isinstance(raw_form, Mapping):
        cfg = cast(Mapping[str, Any], raw_form)
    else:
        raise ValueError(f"form must be a mapping or None, got {type(form).__name__}")

    arch = cfg.get("arch", "llama")
    if not isinstance(arch, str) or not arch.strip():
        raise ValueError(f"form.arch must be a non-empty string, got {arch!r}")
    spec = architecture_of(arch)

    raw_head_dim = cfg.get("head_dim")
    if raw_head_dim is None:
        head_dim = dim // n_heads
        if head_dim <= 0:
            raise ValueError(f"Derived head_dim must be >= 1 (dim={dim}, n_heads={n_heads})")
    else:
        head_dim = _require_int(raw_head_dim, "form.head_dim", min_value=1)

    kv_dim = n_kv_heads * head_dim
    double_layers: Any = cfg.get("double") or []
    raw_moe = cfg.get("moe")
    if raw_moe is None:
        moe: Mapping[str, Any] = {}
    elif isinstance(raw_moe, Mapping):
        moe = cast(Mapping[str, Any], raw_moe)
    else:
        raise ValueError(f"form.moe must be a mapping or None, got {type(raw_moe).__name__}")

    expert_dim = _require_int(moe.get("expert_dim") or 0, "form.moe.expert_dim", min_value=0)
    shared_dim = _require_int(moe.get("shared_dim") or 0, "form.moe.shared_dim", min_value=0)
    max_hidden = max(2 * hidden_dim if double_layers else hidden_dim, expert_dim, shared_dim)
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
    raw_half_kv = cast(object, half_kv)
    if not isinstance(raw_half_kv, bool):
        raise ValueError(f"half_kv must be a bool, got {half_kv!r}")
    sz = sizes_of_form(header, form)
    seq = (
        _require_int(max_seq_len, "max_seq_len", min_value=1, max_value=MAX_PLAN_SEQ_LEN)
        if max_seq_len is not None
        else int(sz["seq_len"])
    )
    kv_elem_bytes = 2 if half_kv else 4
    kv_bytes_per_layer = 2 * seq * sz["kv_dim"] * kv_elem_bytes
    kv_total = sz["layers"] * kv_bytes_per_layer
    # Activation scratch: stream + q/k/v + ffn hidden + logits
    scratch = _align(
        4 * (4 * sz["dim"] + 2 * sz["heads"] * sz["head_dim"] + 3 * sz["hidden"] + sz["vocab"])
    )
    return {
        "kv_bytes_per_layer": kv_bytes_per_layer,
        "kv_total_bytes": kv_total,
        "scratch_bytes": scratch,
        "total_runtime_bytes": kv_total + scratch,
    }


def plan_thread_splits(rows: int, threads: int, align: int = 1) -> list[tuple[int, int]]:
    """Partition `rows` across `threads` workers with optional row alignment."""
    rows_i = _require_int(rows, "rows")
    threads_i = _require_int(threads, "threads")
    align_i = _require_int(align, "align", min_value=1)
    if rows_i <= 0 or threads_i <= 0:
        return []
    n = min(threads_i, max(1, rows_i // align_i))
    if n <= 1:
        return [(0, rows_i)]
    splits: list[tuple[int, int]] = []
    start = 0
    for i in range(n):
        if i == n - 1:
            end = rows_i
        else:
            raw_end = round((i + 1) * rows_i / n)
            end = min(rows_i, max(start, (raw_end // align_i) * align_i))
        if end > start:
            splits.append((start, end))
            start = end
    if start < rows_i:
        if splits:
            prev_s, _ = splits[-1]
            splits[-1] = (prev_s, rows_i)
        else:
            splits.append((0, rows_i))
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
    model_b = _require_int(model_bytes, "model_bytes", min_value=0)
    kv_b = _require_int(kv_bytes, "kv_bytes", min_value=0)
    max_buf = _require_int(max_buffer_size, "max_buffer_size")
    max_bind = _require_int(max_storage_binding, "max_storage_binding")
    budget = _require_int(vram_budget, "vram_budget")

    needed = model_b + kv_b
    if max_buf <= 0 or max_bind <= 0 or budget <= 0:
        return {"mode": "cpu", "fits_alone": False, "reason": "no_webgpu_limits"}
    if needed <= budget and model_b <= max_buf:
        return {"mode": "gpu-alone", "fits_alone": True, "reason": "fits_vram_budget"}
    if kv_b <= budget and max_bind >= MIN_HYBRID_STORAGE_BINDING_BYTES:
        return {"mode": "gpu-hybrid", "fits_alone": False, "reason": "exceeds_alone_budget"}
    return {"mode": "cpu", "fits_alone": False, "reason": "insufficient_vram"}


@dataclass
class GpuRecoveryPlanner:
    """Deterministic WebGPU device-lost recovery state machine (GPU_RECOVERY_MAX_RETRIES = 2)."""

    max_retries: int = GPU_RECOVERY_MAX_RETRIES
    retries: int = 0
    fell_back_to_cpu: bool = False

    def __post_init__(self) -> None:
        self.max_retries = _require_int(self.max_retries, "max_retries", min_value=0)
        self.retries = _require_int(self.retries, "retries", min_value=0)
        raw_fell_back = cast(object, self.fell_back_to_cpu)
        if not isinstance(raw_fell_back, bool):
            raise ValueError(f"fell_back_to_cpu must be a bool, got {self.fell_back_to_cpu!r}")

    def on_device_lost(self, reason: str = "unknown") -> dict[str, Any]:
        raw_reason = cast(object, reason)
        if not isinstance(raw_reason, str):
            raise ValueError(f"reason must be a string, got {reason!r}")
        if self.fell_back_to_cpu or self.retries >= self.max_retries:
            self.fell_back_to_cpu = True
            return {"action": "fallback-cpu", "retries": self.retries, "reason": reason}
        self.retries += 1
        return {"action": "retry-gpu", "retries": self.retries, "reason": reason}

    def reset(self) -> None:
        self.retries = 0
        self.fell_back_to_cpu = False
