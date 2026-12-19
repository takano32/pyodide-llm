# scripts/_quantize_bench.py
# Lightweight deterministic perplexity degradation benchmark and mixed-precision
# weight-matrix quantization helpers extracted from scripts/quantize.py (T3161.3.2).
from __future__ import annotations

import math
import sys
import time
from collections.abc import Callable, Collection, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray as _NDArray

NDArray = _NDArray[Any]

_SRC_PYTHON = str(Path(__file__).resolve().parent.parent / "src" / "python")
if _SRC_PYTHON not in sys.path:
    sys.path.insert(0, _SRC_PYTHON)

from convert import imatrix as _imatrix_mod
from convert import superblocks as _superblocks_mod
from convert.imatrix import (
    ImatrixCollector,
    ImatrixData,
    build_mixed_precision_plan,
    resolve_layer_precision,
    validate_mixed_precision_plan,
)
from engine.packing import unpack6

_imatrix_any: Any = _imatrix_mod
_sb_any: Any = _superblocks_mod
resolve_importance: Callable[..., tuple[NDArray, bool]] = _imatrix_any.resolve_importance
pack_q6_k: Callable[[NDArray], NDArray] = _sb_any.pack_q6_k
q4_k: Callable[[NDArray], NDArray] = _sb_any.q4_k
q6_k: Callable[[NDArray], NDArray] = _sb_any.q6_k
quantize_int6_imatrix: Callable[..., tuple[NDArray, NDArray]] = _sb_any.quantize_int6_imatrix
quantize_int8_imatrix: Callable[..., tuple[NDArray, NDArray]] = _sb_any.quantize_int8_imatrix
quantize_q4_k_imatrix: Callable[..., NDArray] = _sb_any.quantize_q4_k_imatrix

BENCH_FORMATS = ("int8", "int6", "q4_k", "q6_k")
DEFAULT_MAX_PPL_DELTA_PCT: dict[str, float] = {
    "int8": 1.0,
    "int6": 2.0,
    "q6_k": 2.0,
    "q4_k": 10.0,
}


def _dequantize_packed_int6(packed: NDArray, scales: NDArray, rows: int, cols: int) -> NDArray:
    """Unpack 6-bit packed bytes via engine.packing.unpack6 with group-32 float32 scales."""
    vals = unpack6(np.asarray(packed, dtype=np.uint8).reshape(-1)).reshape(rows, cols // 32, 32).astype(np.float32)
    sc = np.asarray(scales, dtype=np.float32).reshape(rows, cols // 32, 1)
    return (vals * sc).reshape(rows, cols)


def quantize_dequantize_matrix(
    weight: NDArray,
    fmt: str,
    *,
    importance: NDArray | None = None,
) -> NDArray:
    """Round-trip a 2D float32 weight matrix through int8, int6, q4_k, or q6_k (optionally imatrix-weighted)."""
    w = np.asarray(weight, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got shape {w.shape}")
    rows, cols = w.shape
    fmt_key = fmt.lower()
    if fmt_key == "int8":
        q, sc = quantize_int8_imatrix(w, importance)
        return (q.reshape(rows, cols // 32, 32).astype(np.float32) * sc.reshape(rows, cols // 32, 1)).reshape(rows, cols)
    if fmt_key == "int6":
        packed, sc = quantize_int6_imatrix(w, importance)
        return _dequantize_packed_int6(packed, sc, rows, cols)
    if fmt_key == "q4_k":
        raw = quantize_q4_k_imatrix(w, importance)
        blocks = np.frombuffer(raw.tobytes(), dtype=np.uint8).reshape(rows * (cols // 256), 144)
        return q4_k(blocks).reshape(rows, cols).astype(np.float32)
    if fmt_key == "q6_k":
        raw = pack_q6_k(w)
        blocks = np.frombuffer(raw.tobytes(), dtype=np.uint8).reshape(rows * (cols // 256), 210)
        return q6_k(blocks).reshape(rows, cols).astype(np.float32)
    raise ValueError(f"Unsupported benchmark quantization format: {fmt!r} (expected one of {BENCH_FORMATS})")


def quantize_mixed_precision_weights(
    weights: Mapping[str, NDArray],
    plan: Mapping[str, Any],
    *,
    imatrix: ImatrixData | None = None,
    skip_names: Collection[str] = ("embed", "token_embd.weight"),
) -> tuple[dict[str, NDArray], dict[str, Any]]:
    """Apply a standardized mixed-precision plan across a dictionary of 2D weight matrices."""
    valid_plan = validate_mixed_precision_plan(plan)
    skip_set = set(skip_names)
    q_weights: dict[str, NDArray] = {}
    layer_dtypes: dict[str, str] = {}
    dtype_counts: dict[str, int] = {}
    matched_layers = 0
    fallback_layers = 0

    for name, mat in weights.items():
        if name in skip_set or np.asarray(mat).ndim != 2:
            q_weights[name] = mat
            continue
        dt, matched = resolve_layer_precision(valid_plan, name)
        if matched:
            matched_layers += 1
        else:
            fallback_layers += 1
        imp_vec: NDArray | None = None
        if imatrix is not None:
            imp_vec, _ = resolve_importance(imatrix, name, int(np.asarray(mat).shape[-1]))
        q_weights[name] = quantize_dequantize_matrix(mat, dt, importance=imp_vec)
        layer_dtypes[name] = dt
        dtype_counts[dt] = dtype_counts.get(dt, 0) + 1

    return q_weights, {
        "profile": valid_plan["profile"],
        "matched_layers": matched_layers,
        "fallback_layers": fallback_layers,
        "layer_dtypes": layer_dtypes,
        "dtype_counts": dict(sorted(dtype_counts.items())),
        "estimated_bits_per_weight": valid_plan["estimated_bits_per_weight"],
    }


def _rmsnorm(x: NDArray, eps: float = 1e-5) -> NDArray:
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)


def _silu(x: NDArray) -> NDArray:
    return x / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _forward_tiny_lm(weights: dict[str, NDArray], token_ids: Sequence[int]) -> NDArray:
    """Deterministic 2-layer SwiGLU transformer forward pass returning logits [T, V]."""
    x = weights["embed"][np.asarray(token_ids, dtype=np.int64)]  # [T, D]
    t_len, dim = x.shape
    scale = 1.0 / math.sqrt(float(dim))
    causal_mask = np.triu(np.full((t_len, t_len), -1e9, dtype=np.float32), k=1)

    for layer in range(2):
        h = _rmsnorm(x)
        q = h @ weights[f"l{layer}.wq"].T
        k = h @ weights[f"l{layer}.wk"].T
        v = h @ weights[f"l{layer}.wv"].T
        scores = (q @ k.T) * scale + causal_mask
        scores = scores - np.max(scores, axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs = probs / np.sum(probs, axis=-1, keepdims=True)
        attn = (probs @ v) @ weights[f"l{layer}.wo"].T
        x = x + attn

        h2 = _rmsnorm(x)
        gate = _silu(h2 @ weights[f"l{layer}.w1"].T)
        up = h2 @ weights[f"l{layer}.w3"].T
        x = x + (gate * up) @ weights[f"l{layer}.w2"].T

    return _rmsnorm(x) @ weights["lm_head"].T


def compute_perplexity(logits: NDArray, target_ids: Sequence[int]) -> float:
    """Compute autoregressive perplexity exp(mean(cross_entropy)) over [T, V] logits."""
    if len(target_ids) == 0:
        raise ValueError("target_ids must be non-empty")
    arr = np.asarray(logits, dtype=np.float64)
    if arr.shape[0] != len(target_ids):
        raise ValueError(f"logits length {arr.shape[0]} != target_ids length {len(target_ids)}")
    shifted = arr - np.max(arr, axis=-1, keepdims=True)
    log_probs = shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    nll = -log_probs[np.arange(len(target_ids)), np.asarray(target_ids, dtype=np.int64)]
    return float(math.exp(float(nll.mean())))


def _collect_tiny_lm_imatrix(weights: Mapping[str, NDArray], token_ids: Sequence[int]) -> ImatrixData:
    """Collect per-layer activation E[x^2] statistics on the synthetic tiny LM for mixed-precision benchmarking."""
    collector = ImatrixCollector(dataset_name="bench_ppl")
    collector_any: Any = collector
    observe: Callable[[str, NDArray], None] = collector_any.observe
    x = weights["embed"][np.asarray(token_ids, dtype=np.int64)]
    t_len, dim = x.shape
    scale = 1.0 / math.sqrt(float(dim))
    causal_mask = np.triu(np.full((t_len, t_len), -1e9, dtype=np.float32), k=1)

    for layer in range(2):
        h = _rmsnorm(x)
        observe(f"blk.{layer}.attn_q.weight", h)
        observe(f"blk.{layer}.attn_k.weight", h)
        observe(f"blk.{layer}.attn_v.weight", h)
        q = h @ weights[f"l{layer}.wq"].T
        k = h @ weights[f"l{layer}.wk"].T
        v = h @ weights[f"l{layer}.wv"].T
        scores = (q @ k.T) * scale + causal_mask
        scores = scores - np.max(scores, axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs = probs / np.sum(probs, axis=-1, keepdims=True)
        attn_in = probs @ v
        observe(f"blk.{layer}.attn_output.weight", attn_in)
        x = x + attn_in @ weights[f"l{layer}.wo"].T

        h2 = _rmsnorm(x)
        observe(f"blk.{layer}.ffn_gate.weight", h2)
        observe(f"blk.{layer}.ffn_up.weight", h2)
        gate = _silu(h2 @ weights[f"l{layer}.w1"].T)
        up = h2 @ weights[f"l{layer}.w3"].T
        ffn_in = gate * up
        observe(f"blk.{layer}.ffn_down.weight", ffn_in)
        x = x + ffn_in @ weights[f"l{layer}.w2"].T

    observe("output.weight", _rmsnorm(x))
    return collector.build()


def run_ppl_bench(
    formats: Sequence[str] = BENCH_FORMATS,
    *,
    max_ppl_delta_pct: float | None = None,
    seed: int = 1146,
    vocab_size: int = 64,
    dim: int = 256,
    seq_len: int = 32,
    mixed_precision_profile: str | None = None,
    mixed_precision_plan: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run a fast (<1s) deterministic PPL degradation benchmark across int8, int6, Q4_K, and Q6_K (T1146)."""
    if dim % 256 != 0:
        raise ValueError(f"dim must be a multiple of 256 for Q4_K/Q6_K superblocks, got {dim}")
    if seq_len < 2:
        raise ValueError(f"seq_len must be >= 2, got {seq_len}")
    fmt_list = [f.strip().lower() for f in formats if f.strip()]
    if not fmt_list:
        raise ValueError("At least one quantization format is required")
    for fmt in fmt_list:
        if fmt not in BENCH_FORMATS:
            raise ValueError(f"Unsupported format {fmt!r}; expected one of {BENCH_FORMATS}")

    started = time.perf_counter()
    rng = np.random.default_rng(seed)
    std = 1.0 / math.sqrt(float(dim))
    base_weights: dict[str, NDArray] = {
        "embed": rng.normal(0.0, std, size=(vocab_size, dim)).astype(np.float32),
        "lm_head": rng.normal(0.0, std, size=(vocab_size, dim)).astype(np.float32),
    }
    for layer in range(2):
        for proj in ("wq", "wk", "wv", "wo", "w1", "w2", "w3"):
            base_weights[f"l{layer}.{proj}"] = rng.normal(0.0, std, size=(dim, dim)).astype(np.float32)

    tokens = [int(x) for x in rng.integers(0, vocab_size, size=seq_len + 1)]
    inputs, targets = tokens[:-1], tokens[1:]

    fp32_logits = _forward_tiny_lm(base_weights, inputs)
    fp32_ppl = compute_perplexity(fp32_logits, targets)

    results: list[dict[str, Any]] = []
    all_passed = True
    for fmt in fmt_list:
        t0 = time.perf_counter()
        q_weights = {
            name: (quantize_dequantize_matrix(mat, fmt) if name != "embed" else mat)
            for name, mat in base_weights.items()
        }
        q_logits = _forward_tiny_lm(q_weights, inputs)
        q_ppl = compute_perplexity(q_logits, targets)
        delta_pct = ((q_ppl - fp32_ppl) / fp32_ppl) * 100.0 if fp32_ppl > 0 else 0.0
        max_logit_err = float(np.max(np.abs(q_logits - fp32_logits)))
        threshold = DEFAULT_MAX_PPL_DELTA_PCT[fmt] if max_ppl_delta_pct is None else float(max_ppl_delta_pct)
        passed = math.isfinite(q_ppl) and delta_pct <= threshold
        if not passed:
            all_passed = False
        results.append(
            {
                "format": fmt,
                "ppl_fp32": round(fp32_ppl, 6),
                "ppl_quant": round(q_ppl, 6),
                "ppl_delta_pct": round(delta_pct, 4),
                "max_allowed_delta_pct": threshold,
                "max_logit_abs_err": round(max_logit_err, 6),
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "passed": passed,
            }
        )

    if mixed_precision_profile is not None and mixed_precision_plan is not None:
        raise ValueError("Cannot combine mixed_precision_profile with mixed_precision_plan.")

    mixed_result: dict[str, Any] | None = None
    if mixed_precision_profile is not None or mixed_precision_plan is not None:
        t0 = time.perf_counter()
        bench_im = _collect_tiny_lm_imatrix(base_weights, inputs)
        plan = (
            validate_mixed_precision_plan(mixed_precision_plan)
            if mixed_precision_plan is not None
            else build_mixed_precision_plan(bench_im, profile=str(mixed_precision_profile))
        )
        q_weights, mp_report = quantize_mixed_precision_weights(base_weights, plan, imatrix=bench_im)
        q_logits = _forward_tiny_lm(q_weights, inputs)
        q_ppl = compute_perplexity(q_logits, targets)
        delta_pct = ((q_ppl - fp32_ppl) / fp32_ppl) * 100.0 if fp32_ppl > 0 else 0.0
        max_logit_err = float(np.max(np.abs(q_logits - fp32_logits)))
        threshold = (
            DEFAULT_MAX_PPL_DELTA_PCT.get(plan["low_precision_dtype"], 10.0)
            if max_ppl_delta_pct is None
            else float(max_ppl_delta_pct)
        )
        passed = math.isfinite(q_ppl) and delta_pct <= threshold
        if not passed:
            all_passed = False
        mixed_result = {
            "format": f"mixed:{plan['profile']}",
            "profile": plan["profile"],
            "ppl_fp32": round(fp32_ppl, 6),
            "ppl_quant": round(q_ppl, 6),
            "ppl_delta_pct": round(delta_pct, 4),
            "max_allowed_delta_pct": threshold,
            "max_logit_abs_err": round(max_logit_err, 6),
            "estimated_bits_per_weight": mp_report["estimated_bits_per_weight"],
            "dtype_counts": mp_report["dtype_counts"],
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "passed": passed,
        }
        results.append(mixed_result)

    report_out: dict[str, Any] = {
        "seed": seed,
        "dim": dim,
        "vocab_size": vocab_size,
        "seq_len": seq_len,
        "ppl_fp32": round(fp32_ppl, 6),
        "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 2),
        "passed": all_passed,
        "results": results,
    }
    if mixed_result is not None:
        report_out["mixed_precision"] = mixed_result
    return report_out
