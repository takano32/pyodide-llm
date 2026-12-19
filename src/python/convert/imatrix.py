"""T962: Importance matrix (`imatrix`) calibration statistics, llama.cpp parser, and low-bit quantizers.

Provides:
- `ImatrixCollector`: accumulates activation second moments E[x^2] per linear layer.
- `read_imatrix` / `write_imatrix`: reads and writes llama.cpp-compatible `.imatrix` binary files.
- `resolve_importance`: maps layer names across HF / GGUF / pyodide-llm legacy checkpoints with safe
  uniform fallback for missing or shape-mismatched layers.
- `quantize_ternary_imatrix` / `quantize_binary_imatrix`: importance-weighted threshold & scale
  optimization for ternary (PQ2_0) and 1-bit (Q1_0) packed weights.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
from engine.packing import BINARY_GROUP, TERNARY_GROUP, pack_binary, pack_ternary
from numpy.typing import NDArray

from convert.imatrix_io import (
    ImatrixCollector,
    ImatrixData,
    ImatrixEntry,
    canonicalize_layer_name,
    parse_imatrix_text,
    read_imatrix,
    read_imatrix_gguf,
    resolve_importance,
    summarize_imatrix,
    write_imatrix,
)
from convert.imatrix_profiles import (
    MIXED_PRECISION_PLAN_VERSION,
    MIXED_PRECISION_PROFILES,
    SUPPORTED_MIXED_PRECISION_DTYPES,
    MixedPrecisionProfile,
    build_mixed_precision_plan,
    get_mixed_precision_profile,
    layer_sensitivity_score,
    read_mixed_precision_plan,
    resolve_layer_precision,
    validate_mixed_precision_plan,
    write_mixed_precision_plan,
)

__all__ = [
    "DEFAULT_JA_CODE_CORPUS",
    "ImatrixCollector",
    "ImatrixData",
    "ImatrixEntry",
    "MIXED_PRECISION_PLAN_VERSION",
    "MIXED_PRECISION_PROFILES",
    "MixedPrecisionProfile",
    "SUPPORTED_MIXED_PRECISION_DTYPES",
    "build_mixed_precision_plan",
    "canonicalize_layer_name",
    "classify_calibration_domains",
    "evaluate_imatrix_shift",
    "get_mixed_precision_profile",
    "layer_sensitivity_score",
    "merge_imatrix",
    "parse_imatrix_text",
    "quantize_binary_imatrix",
    "quantize_ternary_imatrix",
    "read_imatrix",
    "read_imatrix_gguf",
    "read_mixed_precision_plan",
    "resolve_importance",
    "resolve_layer_precision",
    "summarize_imatrix",
    "validate_mixed_precision_plan",
    "weighted_quantization_mse",
    "write_imatrix",
    "write_mixed_precision_plan",
]


def _broadcast_importance(values: NDArray[Any], importance: NDArray[Any] | None, group_size: int) -> NDArray[Any]:
    """Broadcast a 1D (K,) or full-shape importance array to match `(n_groups, group_size)`."""
    arr = np.asarray(values, dtype=np.float32)
    if arr.shape[-1] % group_size != 0:
        raise ValueError(f"Last dimension {arr.shape[-1]} must be a multiple of {group_size}.")
    if importance is None:
        return np.ones((arr.size // group_size, group_size), dtype=np.float32)
    imp = np.asarray(importance, dtype=np.float32)
    if imp.ndim == 1 and imp.size == arr.shape[-1]:
        imp = np.broadcast_to(imp, arr.shape)
    elif imp.shape != arr.shape:
        raise ValueError(f"importance shape {imp.shape} incompatible with values shape {arr.shape}")
    return np.maximum(imp.reshape(-1, group_size), np.float32(1e-8)).astype(np.float32, copy=False)


# ------------------------------------------------------------------ Ternary & 1-bit imatrix quantizers (T962.2.2)


def quantize_ternary_imatrix(
    values: NDArray[Any],
    importance: NDArray[Any] | None = None,
    *,
    group_size: int = TERNARY_GROUP,
    threshold_factors: Iterable[float] = (0.25, 0.35, 0.45, 0.55, 0.65, 0.75),
) -> tuple[NDArray[Any], NDArray[Any]]:
    """Quantize float32 weights into packed ternary (PQ2_0) + float16 scales with imatrix threshold search.

    For each group of `group_size` (default 128) weights, searches deadzone thresholds `tau = factor * scale0`
    and computes the importance-weighted optimal float16 scale:
      alpha* = sum(I_j * w_j * q_j) / sum(I_j * q_j^2)
    minimizing weighted MSE sum(I_j * (w_j - alpha * q_j)^2).
    """
    arr = np.asarray(values, dtype=np.float32)
    groups = arr.reshape(-1, group_size)
    imp = _broadcast_importance(arr, importance, group_size)
    n_groups = groups.shape[0]

    abs_g = np.abs(groups)
    # Initial reference scale: weighted mean absolute value per group
    imp_sum = np.sum(imp, axis=1, keepdims=True)
    ref_scale = np.sum(imp * abs_g, axis=1, keepdims=True) / np.maximum(imp_sum, np.float32(1e-8))

    best_err = np.full((n_groups,), np.inf, dtype=np.float64)
    best_q = np.zeros((n_groups, group_size), dtype=np.int8)
    best_scale = np.zeros((n_groups,), dtype=np.float16)

    for factor in threshold_factors:
        thresh = ref_scale * np.float32(factor)
        q = np.where(abs_g > thresh, np.where(groups >= 0, np.int8(1), np.int8(-1)), np.int8(0)).astype(np.int8)
        qf = q.astype(np.float32)
        num = np.sum(imp * groups * qf, axis=1)
        den = np.sum(imp * (qf * qf), axis=1)
        scale_f32 = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
        scale_f32 = np.maximum(scale_f32, np.float32(0.0))
        scale_f16 = np.clip(scale_f32, 0.0, 65504.0).astype(np.float16)
        recon = qf * scale_f16.astype(np.float32)[:, None]
        err = np.sum(imp.astype(np.float64) * (groups.astype(np.float64) - recon.astype(np.float64)) ** 2, axis=1)
        better = err < best_err
        if np.any(better):
            best_err[better] = err[better]
            best_q[better] = q[better]
            best_scale[better] = scale_f16[better]

    # Alternating Lloyd-Max refinement: for a fixed scale alpha, the exact MSE-optimal deadzone is tau = 0.5 * alpha.
    for _ in range(3):
        thresh = best_scale.astype(np.float32)[:, None] * np.float32(0.5)
        q = np.where(abs_g > thresh, np.where(groups >= 0, np.int8(1), np.int8(-1)), np.int8(0)).astype(np.int8)
        qf = q.astype(np.float32)
        num = np.sum(imp * groups * qf, axis=1)
        den = np.sum(imp * (qf * qf), axis=1)
        scale_f32 = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
        scale_f32 = np.maximum(scale_f32, np.float32(0.0))
        scale_f16 = np.clip(scale_f32, 0.0, 65504.0).astype(np.float16)
        recon = qf * scale_f16.astype(np.float32)[:, None]
        err = np.sum(imp.astype(np.float64) * (groups.astype(np.float64) - recon.astype(np.float64)) ** 2, axis=1)
        better = err < best_err
        if not np.any(better):
            break
        best_err[better] = err[better]
        best_q[better] = q[better]
        best_scale[better] = scale_f16[better]

    packed = pack_ternary(best_q).reshape(n_groups, group_size // 4)
    return packed, best_scale


def quantize_binary_imatrix(
    values: NDArray[Any],
    importance: NDArray[Any] | None = None,
    *,
    group_size: int = BINARY_GROUP,
) -> tuple[NDArray[Any], NDArray[Any]]:
    """Quantize float32 weights into packed 1-bit binary (Q1_0) + float16 scales using imatrix weights.

    Optimal binary signs are s_j = +1 if w_j >= 0 else -1, and the importance-weighted optimal
    group scale minimizing sum(I_j * (w_j - alpha * s_j)^2) is:
      alpha* = sum(I_j * |w_j|) / sum(I_j).
    """
    arr = np.asarray(values, dtype=np.float32)
    groups = arr.reshape(-1, group_size)
    imp = _broadcast_importance(arr, importance, group_size)

    signs = np.where(groups < 0, np.int8(-1), np.int8(1)).astype(np.int8)
    num = np.sum(imp * np.abs(groups), axis=1)
    den = np.sum(imp, axis=1)
    scale_f32 = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
    scale_f16 = np.clip(scale_f32, 0.0, 65504.0).astype(np.float16)
    packed = pack_binary(signs).reshape(-1, group_size // 8)
    return packed, scale_f16


def weighted_quantization_mse(
    original: NDArray[Any],
    reconstructed: NDArray[Any],
    importance: NDArray[Any] | None = None,
) -> float:
    """Compute importance-weighted MSE sum(I_j * (w_j - w_hat_j)^2) / sum(I_j)."""
    orig = np.asarray(original, dtype=np.float64)
    rec = np.asarray(reconstructed, dtype=np.float64)
    diff2 = (orig - rec) ** 2
    if importance is None:
        return float(np.mean(diff2))
    imp = np.asarray(importance, dtype=np.float64)
    if imp.ndim == 1 and orig.ndim >= 2 and imp.size == orig.shape[-1]:
        imp = np.broadcast_to(imp, orig.shape)
    denom = float(np.sum(imp))
    if denom <= 0.0:
        return float(np.mean(diff2))
    return float(np.sum(imp * diff2) / denom)


# ------------------------------------------------------------------ Multilingual (JA + Code) calibration (T1131)

_JA_CHAR_RE = re.compile(r"[\u3040-\u309f\u30a0-\u30ff\u4e00-\u9fff\u3000-\u303f\uff01-\uff60]")
_CODE_LINE_RE = re.compile(
    r"(?:\b(?:def|class|return|import|from|async|await|const|let|function|interface|struct|fn|impl|pub|match)\b"
    r"|[{}();\[\]]|=>|::|!=|==)"
)

DEFAULT_JA_CODE_CORPUS: tuple[str, ...] = (
    "量子化モデルの品質を保つには、英語だけでなく日本語の自然文と技術文書をバランスよくキャリブレーションに含める必要がある。",
    "東京の電車網は複雑な乗り換え構造を持ち、時刻表の遅延予測には過去の運行履歴と気象データの両方を組み合わせる。",
    "WebAssembly SIMD と WebGPU を組み合わせることで、ブラウザ内でも大規模言語モデルの推論を低遅延で実行できる。",
    "Importance matrix calibration weights each weight channel by its expected squared activation E[x^2] across representative inputs.",
    "Streaming tokenizers must preserve multi-byte UTF-8 boundaries so Japanese characters never split into replacement glyphs.",
    "def quantize_group(w: list[float], imp: list[float]) -> float:\n    num = sum(i * abs(x) for x, i in zip(w, imp))\n    den = sum(imp) or 1.0\n    return num / den",
    "export function clampScore(value: number, lo = 0, hi = 1): number {\n  return Number.isFinite(value) ? Math.min(hi, Math.max(lo, value)) : lo;\n}",
    "pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 { a.iter().zip(b.iter()).map(|(x, y)| x * y).sum() }",
)


def classify_calibration_domains(texts: Sequence[str]) -> dict[str, Any]:
    """Measure Japanese / code / Latin prose balance of a calibration corpus."""
    ja_chars = 0
    code_chars = 0
    latin_chars = 0
    non_empty = 0

    for raw in texts:
        text = raw.strip()
        if not text:
            continue
        non_empty += 1
        ja_count = len(_JA_CHAR_RE.findall(text))
        is_code = bool(_CODE_LINE_RE.search(text)) and ja_count < len(text) * 0.25
        if ja_count > 0:
            ja_chars += ja_count
        rem = max(len(text) - ja_count, 0)
        if is_code:
            code_chars += rem
        else:
            latin_chars += rem

    total = ja_chars + code_chars + latin_chars
    if total == 0:
        return {
            "line_count": 0,
            "total_chars": 0,
            "ratios": {"japanese": 0.0, "code": 0.0, "latin_prose": 0.0},
            "warnings": ["empty_corpus"],
        }

    ratios = {
        "japanese": ja_chars / total,
        "code": code_chars / total,
        "latin_prose": latin_chars / total,
    }
    warnings: list[str] = []
    if ratios["japanese"] == 0.0:
        warnings.append("missing_japanese_domain")
    if ratios["code"] == 0.0:
        warnings.append("missing_code_domain")
    for domain, ratio in ratios.items():
        if ratio > 0.85:
            warnings.append(f"domain_imbalance:{domain}")

    return {
        "line_count": non_empty,
        "total_chars": total,
        "ratios": ratios,
        "warnings": warnings,
    }


def merge_imatrix(
    items: Sequence[ImatrixData],
    weights: Sequence[float] | None = None,
    *,
    dataset_name: str = "merged",
) -> ImatrixData:
    """Merge multiple `ImatrixData` tables into a single balanced importance matrix.

    Each layer's merged E[x^2] is the weighted average of constituent `mean_sq` vectors,
    rescaled by the combined `ncall` so `ImatrixEntry.mean_sq` reproduces the target mix.
    """
    if not items:
        raise ValueError("merge_imatrix requires at least one ImatrixData item.")
    if weights is None:
        norm_weights = [1.0 / len(items)] * len(items)
    else:
        if len(weights) != len(items):
            raise ValueError(f"weights length ({len(weights)}) must match items length ({len(items)}).")
        if any(not np.isfinite(w) or w <= 0.0 for w in weights):
            raise ValueError("All merge weights must be finite positive numbers.")
        w_sum = float(sum(weights))
        norm_weights = [float(w) / w_sum for w in weights]

    layer_names: list[str] = []
    seen: set[str] = set()
    for item in items:
        for name in item.entries:
            canon = canonicalize_layer_name(name)
            if canon not in seen:
                seen.add(canon)
                layer_names.append(canon)

    canon_maps = [item.canonical_index() for item in items]
    merged_entries: dict[str, ImatrixEntry] = {}
    max_calls = 0

    for canon in layer_names:
        acc: NDArray[Any] | None = None
        weight_used = 0.0
        total_ncall = 0
        for cmap, w in zip(canon_maps, norm_weights, strict=True):
            entry = cmap.get(canon)
            if entry is None:
                continue
            vec = entry.mean_sq.astype(np.float64)
            if acc is None:
                acc = vec * w
            else:
                if acc.shape != vec.shape:
                    raise ValueError(
                        f"Channel shape mismatch while merging {canon!r}: {acc.shape} vs {vec.shape}"
                    )
                acc += vec * w
            weight_used += w
            total_ncall += max(int(entry.ncall), 1)

        if acc is None or weight_used <= 0.0:
            continue
        mean_sq = acc / weight_used
        eff_ncall = max(total_ncall, 1)
        max_calls = max(max_calls, eff_ncall)
        merged_entries[canon] = ImatrixEntry(
            name=canon,
            ncall=eff_ncall,
            values=(mean_sq * float(eff_ncall)).astype(np.float32),
        )

    return ImatrixData(entries=merged_entries, last_call=max_calls, dataset_name=dataset_name)


def evaluate_imatrix_shift(
    baseline: ImatrixData,
    target: ImatrixData,
    *,
    top_k: int = 8,
) -> dict[str, Any]:
    """Quantify per-layer channel importance shift between two calibration datasets."""
    base_idx = baseline.canonical_index()
    targ_idx = target.canonical_index()
    shared = sorted({canonicalize_layer_name(k) for k in baseline.entries} & {canonicalize_layer_name(k) for k in target.entries})

    per_layer: list[dict[str, Any]] = []
    cosines: list[float] = []
    l1_shifts: list[float] = []
    overlaps: list[float] = []

    for canon in shared:
        a = base_idx[canon].mean_sq.astype(np.float64)
        b = targ_idx[canon].mean_sq.astype(np.float64)
        if a.shape != b.shape or a.size == 0:
            continue
        norm_a = float(np.linalg.norm(a))
        norm_b = float(np.linalg.norm(b))
        cos = float(np.dot(a, b) / (norm_a * norm_b)) if norm_a > 0.0 and norm_b > 0.0 else 0.0
        pa = a / float(np.sum(a)) if float(np.sum(a)) > 0.0 else np.full_like(a, 1.0 / a.size)
        pb = b / float(np.sum(b)) if float(np.sum(b)) > 0.0 else np.full_like(b, 1.0 / b.size)
        l1 = float(0.5 * np.sum(np.abs(pa - pb)))
        k = min(max(int(top_k), 1), int(a.size))
        top_a = set(np.argsort(a)[-k:].tolist())
        top_b = set(np.argsort(b)[-k:].tolist())
        jaccard = len(top_a & top_b) / len(top_a | top_b)

        cosines.append(cos)
        l1_shifts.append(l1)
        overlaps.append(jaccard)
        per_layer.append(
            {
                "layer": canon,
                "channels": int(a.size),
                "cosine_similarity": cos,
                "tv_distance": l1,
                "top_k_jaccard": jaccard,
            }
        )

    return {
        "shared_layers": len(per_layer),
        "mean_cosine_similarity": float(np.mean(cosines)) if cosines else 0.0,
        "min_cosine_similarity": float(np.min(cosines)) if cosines else 0.0,
        "mean_tv_distance": float(np.mean(l1_shifts)) if l1_shifts else 0.0,
        "mean_top_k_jaccard": float(np.mean(overlaps)) if overlaps else 0.0,
        "layers": per_layer,
    }
