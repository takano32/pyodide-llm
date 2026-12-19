"""T3137.2.3: Standardized mixed-precision quantization profiles and plan builders for imatrix."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np

from convert.imatrix_io import ImatrixData, ImatrixEntry, canonicalize_layer_name

MIXED_PRECISION_PLAN_VERSION = 1
SUPPORTED_MIXED_PRECISION_DTYPES: tuple[str, ...] = ("int8", "int6", "q6_k", "q4_k")
_DTYPE_ESTIMATED_BPW: dict[str, float] = {
    "int8": 8.5,
    "int6": 6.5,
    "q6_k": 6.5625,
    "q4_k": 4.5,
}
_TINY_LM_ROLE_MAP: dict[str, str] = {
    "wq": "attn_q",
    "wk": "attn_k",
    "wv": "attn_v",
    "wo": "attn_output",
    "w1": "ffn_gate",
    "w2": "ffn_down",
    "w3": "ffn_up",
}
_TINY_LM_RE = re.compile(r"^l(\d+)\.(wq|wk|wv|wo|w1|w2|w3)$")


@dataclass(frozen=True)
class MixedPrecisionProfile:
    """Standardized automatic mixed-precision quantization policy."""

    name: str
    description: str
    default_dtype: str
    high_precision_dtype: str
    low_precision_dtype: str
    high_sensitivity_ratio: float
    low_sensitivity_ratio: float
    protect_embeddings: bool = True
    protect_attention_v_o: bool = True
    checkpoint_dtype: str = "int8"

    def __post_init__(self) -> None:
        for field_name, val in (
            ("default_dtype", self.default_dtype),
            ("high_precision_dtype", self.high_precision_dtype),
            ("low_precision_dtype", self.low_precision_dtype),
        ):
            if val not in SUPPORTED_MIXED_PRECISION_DTYPES:
                raise ValueError(
                    f"MixedPrecisionProfile.{field_name} must be one of {SUPPORTED_MIXED_PRECISION_DTYPES}, got {val!r}."
                )
        if self.checkpoint_dtype not in ("int8", "int6"):
            raise ValueError(
                f"MixedPrecisionProfile.checkpoint_dtype must be 'int8' or 'int6', got {self.checkpoint_dtype!r}."
            )
        if not (0.0 <= self.high_sensitivity_ratio <= 1.0):
            raise ValueError(
                f"MixedPrecisionProfile.high_sensitivity_ratio must be in [0, 1], got {self.high_sensitivity_ratio!r}."
            )
        if not (0.0 <= self.low_sensitivity_ratio <= 1.0):
            raise ValueError(
                f"MixedPrecisionProfile.low_sensitivity_ratio must be in [0, 1], got {self.low_sensitivity_ratio!r}."
            )


MIXED_PRECISION_PROFILES: dict[str, MixedPrecisionProfile] = {
    "balanced": MixedPrecisionProfile(
        name="balanced",
        description="Protects embeddings, output head, attention V/O, and top-25% sensitive layers at int8; middle at int6; bottom-25% at q4_k.",
        default_dtype="int6",
        high_precision_dtype="int8",
        low_precision_dtype="q4_k",
        high_sensitivity_ratio=0.25,
        low_sensitivity_ratio=0.25,
        protect_embeddings=True,
        protect_attention_v_o=True,
        checkpoint_dtype="int8",
    ),
    "quality": MixedPrecisionProfile(
        name="quality",
        description="Keeps embeddings, attention V/O, and top-75% layers at int8; demotes only bottom-25% least-sensitive layers to q6_k.",
        default_dtype="int8",
        high_precision_dtype="int8",
        low_precision_dtype="q6_k",
        high_sensitivity_ratio=0.50,
        low_sensitivity_ratio=0.25,
        protect_embeddings=True,
        protect_attention_v_o=True,
        checkpoint_dtype="int8",
    ),
    "compact": MixedPrecisionProfile(
        name="compact",
        description="Targets smallest footprint with q4_k default while protecting embeddings, output head, and top-20% sensitive layers at q6_k.",
        default_dtype="q4_k",
        high_precision_dtype="q6_k",
        low_precision_dtype="q4_k",
        high_sensitivity_ratio=0.20,
        low_sensitivity_ratio=0.50,
        protect_embeddings=True,
        protect_attention_v_o=False,
        checkpoint_dtype="int6",
    ),
    "uniform_int8": MixedPrecisionProfile(
        name="uniform_int8",
        description="Uniform int8 quantization across all layers with imatrix-guided group scaling.",
        default_dtype="int8",
        high_precision_dtype="int8",
        low_precision_dtype="int8",
        high_sensitivity_ratio=0.0,
        low_sensitivity_ratio=0.0,
        protect_embeddings=True,
        protect_attention_v_o=False,
        checkpoint_dtype="int8",
    ),
    "uniform_int6": MixedPrecisionProfile(
        name="uniform_int6",
        description="Uniform int6 quantization across all layers with imatrix-guided group scaling.",
        default_dtype="int6",
        high_precision_dtype="int6",
        low_precision_dtype="int6",
        high_sensitivity_ratio=0.0,
        low_sensitivity_ratio=0.0,
        protect_embeddings=False,
        protect_attention_v_o=False,
        checkpoint_dtype="int6",
    ),
}


def get_mixed_precision_profile(name: str) -> MixedPrecisionProfile:
    """Resolve a standardized mixed-precision profile by name (case-insensitive)."""
    key = str(name).strip().lower()
    if key not in MIXED_PRECISION_PROFILES:
        available = ", ".join(sorted(MIXED_PRECISION_PROFILES))
        raise ValueError(f"Unknown mixed-precision profile {name!r}; expected one of: {available}.")
    return MIXED_PRECISION_PROFILES[key]


def _canonicalize_plan_layer_name(name: str) -> str:
    """Canonicalize GGUF, HuggingFace, legacy llama2.c, or tiny-LM layer names for plan lookup."""
    stripped = str(name).strip()
    if stripped in ("embed", "token_embedding_table", "token_embd", "token_embd.weight"):
        return "token_embd.weight"
    if stripped in ("lm_head", "lm_head.weight", "wcls", "output", "output.weight"):
        return "output.weight"
    m = _TINY_LM_RE.match(stripped)
    if m:
        return f"blk.{m.group(1)}.{_TINY_LM_ROLE_MAP[m.group(2)]}.weight"
    return canonicalize_layer_name(stripped)


def _is_embedding_or_head(canon: str) -> bool:
    return canon in ("token_embd.weight", "output.weight")


def _is_attention_vo(canon: str) -> bool:
    return ".attn_v." in canon or ".attn_output." in canon


def layer_sensitivity_score(entry: ImatrixEntry) -> float:
    """Compute a deterministic scalar activation sensitivity score from an `ImatrixEntry`."""
    arr = np.asarray(entry.mean_sq, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return 0.0
    finite = np.where(np.isfinite(arr) & (arr >= 0.0), arr, 0.0)
    mean_val = float(np.mean(finite))
    p95_val = float(np.percentile(finite, 95))
    return mean_val + 0.25 * p95_val


def build_mixed_precision_plan(
    imatrix: ImatrixData,
    *,
    profile: str | MixedPrecisionProfile = "balanced",
    layer_overrides: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Build a standardized per-layer mixed-precision quantization plan from an `ImatrixData` table."""
    prof = get_mixed_precision_profile(profile) if isinstance(profile, str) else profile
    if not isinstance(cast(object, prof), MixedPrecisionProfile):
        raise TypeError(f"profile must be a profile name or MixedPrecisionProfile, got {type(profile).__name__}.")

    canon_scores: dict[str, float] = {}
    for raw_name, entry in imatrix.entries.items():
        canon = _canonicalize_plan_layer_name(raw_name)
        score = layer_sensitivity_score(entry)
        if canon not in canon_scores or score > canon_scores[canon]:
            canon_scores[canon] = score

    ordered = sorted(canon_scores.items(), key=lambda kv: (-kv[1], kv[0]))
    rank_of = {name: idx + 1 for idx, (name, _) in enumerate(ordered)}

    rankable: list[str] = []
    assigned: dict[str, tuple[str, str]] = {}
    for canon, _score in ordered:
        if prof.protect_embeddings and _is_embedding_or_head(canon):
            assigned[canon] = (prof.high_precision_dtype, "protected_embedding_or_head")
        elif prof.protect_attention_v_o and _is_attention_vo(canon):
            assigned[canon] = (prof.high_precision_dtype, "protected_attention_vo")
        else:
            rankable.append(canon)

    n_rankable = len(rankable)
    n_high = int(round(n_rankable * prof.high_sensitivity_ratio))
    if prof.high_sensitivity_ratio > 0.0 and n_rankable > 0:
        n_high = max(1, min(n_rankable, n_high))
    n_low = int(round(n_rankable * prof.low_sensitivity_ratio))
    if prof.low_sensitivity_ratio > 0.0 and n_rankable > n_high:
        n_low = max(1, min(n_rankable - n_high, n_low))
    else:
        n_low = min(max(0, n_rankable - n_high), n_low)

    for idx, canon in enumerate(rankable):
        if idx < n_high:
            assigned[canon] = (prof.high_precision_dtype, "high_sensitivity")
        elif n_low > 0 and idx >= n_rankable - n_low:
            assigned[canon] = (prof.low_precision_dtype, "low_sensitivity")
        else:
            assigned[canon] = (prof.default_dtype, "profile_default")

    if layer_overrides:
        for raw_name, raw_dtype in layer_overrides.items():
            dt = str(raw_dtype).strip().lower()
            if dt not in SUPPORTED_MIXED_PRECISION_DTYPES:
                raise ValueError(
                    f"Unsupported override dtype {raw_dtype!r} for layer {raw_name!r}; "
                    f"expected one of {SUPPORTED_MIXED_PRECISION_DTYPES}."
                )
            canon = _canonicalize_plan_layer_name(raw_name)
            assigned[canon] = (dt, "manual_override")
            if canon not in canon_scores:
                canon_scores[canon] = 0.0
                rank_of[canon] = len(rank_of) + 1

    layers: dict[str, dict[str, Any]] = {}
    dtype_counts: dict[str, int] = {}
    bpw_sum = 0.0
    for canon in sorted(assigned.keys(), key=lambda n: (rank_of.get(n, 0), n)):
        dt, reason = assigned[canon]
        dtype_counts[dt] = dtype_counts.get(dt, 0) + 1
        bpw_sum += _DTYPE_ESTIMATED_BPW[dt]
        layers[canon] = {
            "dtype": dt,
            "sensitivity": round(float(canon_scores.get(canon, 0.0)), 6),
            "rank": int(rank_of.get(canon, 0)),
            "reason": reason,
        }

    est_bpw = bpw_sum / len(layers) if layers else _DTYPE_ESTIMATED_BPW[prof.default_dtype]
    return {
        "version": MIXED_PRECISION_PLAN_VERSION,
        "profile": prof.name,
        "description": prof.description,
        "dataset_name": imatrix.dataset_name,
        "default_dtype": prof.default_dtype,
        "high_precision_dtype": prof.high_precision_dtype,
        "low_precision_dtype": prof.low_precision_dtype,
        "checkpoint_dtype": prof.checkpoint_dtype,
        "layer_count": len(layers),
        "dtype_counts": dict(sorted(dtype_counts.items())),
        "estimated_bits_per_weight": round(est_bpw, 4),
        "layers": layers,
    }


def validate_mixed_precision_plan(plan: Mapping[str, Any]) -> dict[str, Any]:
    """Validate a mixed-precision plan dictionary and return a normalized copy."""
    if not isinstance(cast(object, plan), Mapping):
        raise ValueError(f"Mixed-precision plan must be a JSON object, got {type(plan).__name__}.")
    version = plan.get("version")
    if version != MIXED_PRECISION_PLAN_VERSION:
        raise ValueError(
            f"Unsupported mixed-precision plan version {version!r}; expected {MIXED_PRECISION_PLAN_VERSION}."
        )
    profile = str(plan.get("profile", "")).strip()
    if not profile:
        raise ValueError("Mixed-precision plan is missing a non-empty 'profile' field.")
    default_dtype = str(plan.get("default_dtype", "")).strip().lower()
    if default_dtype not in SUPPORTED_MIXED_PRECISION_DTYPES:
        raise ValueError(
            f"Mixed-precision plan default_dtype {default_dtype!r} is unsupported; "
            f"expected one of {SUPPORTED_MIXED_PRECISION_DTYPES}."
        )
    checkpoint_dtype = str(plan.get("checkpoint_dtype", "int8")).strip().lower()
    if checkpoint_dtype not in ("int8", "int6"):
        raise ValueError(
            f"Mixed-precision plan checkpoint_dtype {checkpoint_dtype!r} is unsupported; expected 'int8' or 'int6'."
        )
    raw_layers = plan.get("layers")
    if not isinstance(raw_layers, Mapping):
        raise ValueError("Mixed-precision plan 'layers' must be a mapping.")

    norm_layers: dict[str, dict[str, Any]] = {}
    dtype_counts: dict[str, int] = {}
    bpw_sum = 0.0
    for layer_name, spec in cast(Mapping[str, Any], raw_layers).items():
        canon = _canonicalize_plan_layer_name(str(layer_name))
        if isinstance(spec, str):
            dt = spec.strip().lower()
            entry_dict: dict[str, Any] = {"dtype": dt, "sensitivity": 0.0, "rank": 0, "reason": "explicit"}
        elif isinstance(spec, Mapping):
            spec_map = cast(Mapping[str, Any], spec)
            dt = str(spec_map.get("dtype", "")).strip().lower()
            entry_dict = {
                "dtype": dt,
                "sensitivity": float(spec_map.get("sensitivity", 0.0)),
                "rank": int(spec_map.get("rank", 0)),
                "reason": str(spec_map.get("reason", "plan")),
            }
        else:
            raise ValueError(f"Invalid layer spec for {layer_name!r}: expected mapping or dtype string.")
        if dt not in SUPPORTED_MIXED_PRECISION_DTYPES:
            raise ValueError(
                f"Unsupported dtype {dt!r} for layer {layer_name!r}; expected one of {SUPPORTED_MIXED_PRECISION_DTYPES}."
            )
        norm_layers[canon] = entry_dict
        dtype_counts[dt] = dtype_counts.get(dt, 0) + 1
        bpw_sum += _DTYPE_ESTIMATED_BPW[dt]

    est_bpw = bpw_sum / len(norm_layers) if norm_layers else _DTYPE_ESTIMATED_BPW[default_dtype]
    return {
        "version": MIXED_PRECISION_PLAN_VERSION,
        "profile": profile,
        "description": str(plan.get("description", "")),
        "dataset_name": str(plan.get("dataset_name", "")),
        "default_dtype": default_dtype,
        "high_precision_dtype": str(plan.get("high_precision_dtype", default_dtype)).strip().lower(),
        "low_precision_dtype": str(plan.get("low_precision_dtype", default_dtype)).strip().lower(),
        "checkpoint_dtype": checkpoint_dtype,
        "layer_count": len(norm_layers),
        "dtype_counts": dict(sorted(dtype_counts.items())),
        "estimated_bits_per_weight": round(est_bpw, 4),
        "layers": norm_layers,
    }


def resolve_layer_precision(
    plan: Mapping[str, Any],
    layer_name: str,
    *,
    default_dtype: str | None = None,
) -> tuple[str, bool]:
    """Resolve the target quantization dtype for `layer_name` from a mixed-precision plan."""
    fallback = str(default_dtype or plan.get("default_dtype", "int8")).strip().lower()
    layers = plan.get("layers")
    if isinstance(layers, Mapping):
        layers_map = cast(Mapping[str, Any], layers)
        for candidate in (layer_name, _canonicalize_plan_layer_name(layer_name)):
            spec = layers_map.get(candidate)
            if spec is not None:
                dt = (
                    spec.strip().lower()
                    if isinstance(spec, str)
                    else str(cast(Mapping[str, Any], spec).get("dtype", fallback)).strip().lower()
                )
                if dt in SUPPORTED_MIXED_PRECISION_DTYPES:
                    return dt, True
    return fallback, False


def write_mixed_precision_plan(path: str | Path, plan: Mapping[str, Any]) -> int:
    """Validate and write a standardized mixed-precision plan JSON file; returns bytes written."""
    normalized = validate_mixed_precision_plan(plan)
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(normalized, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    out_path.write_bytes(payload)
    return len(payload)


def read_mixed_precision_plan(path: str | Path) -> dict[str, Any]:
    """Read and validate a standardized mixed-precision plan JSON file."""
    in_path = Path(path)
    if not in_path.is_file():
        raise FileNotFoundError(f"Mixed-precision plan file not found: {in_path}")
    try:
        raw = json.loads(in_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in mixed-precision plan {in_path}: {exc}") from exc
    return validate_mixed_precision_plan(raw)
