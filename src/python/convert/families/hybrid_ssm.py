"""T3068: Hybrid SSM / Mamba2 converter family definitions and config normalization.

Covers:
- falcon_h1 (FalconH1ForCausalLM, GGUF "falcon_h1")
- nemotron_h (NemotronHForCausalLM, GGUF "nemotron_h")
- jamba (JambaForCausalLM, GGUF "jamba")
- bamba (BambaForCausalLM, GGUF "bamba")
- granite_moe_hybrid (GraniteMoeHybridForCausalLM, GGUF "granitemoehybrid")
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final

from convert.families.family import Family, refuse
from convert.families.llama import LLAMA

DEFAULT_MAMBA_STATE_SIZE: Final[int] = 128
DEFAULT_MAMBA_CONV_KERNEL: Final[int] = 4
DEFAULT_MAMBA_N_GROUPS: Final[int] = 1
DEFAULT_MAMBA_CHUNK_SIZE: Final[int] = 256
DEFAULT_RMS_NORM_EPS: Final[float] = 1e-5


@dataclass(frozen=True)
class HybridSSMSpec:
    """Safetensors and GGUF mapping specification for a hybrid SSM / Mamba2 architecture."""

    model_type: str
    title: str
    hf_architecture: str
    gguf_arch: str
    layer_prefix: str
    hf_ssm_tensors: Mapping[str, str]
    gguf_ssm_tensors: Mapping[str, str]
    norm_before_gate: bool = False
    parallel_attn_ssm: bool = False
    uses_moe: bool = False


_DEFAULT_GGUF_SSM_TENSORS: Final[dict[str, str]] = {
    "in_proj": "blk.{i}.ssm_in.weight",
    "conv1d_weight": "blk.{i}.ssm_conv1d.weight",
    "conv1d_bias": "blk.{i}.ssm_conv1d.bias",
    "dt_bias": "blk.{i}.ssm_dt.bias",
    "A_log": "blk.{i}.ssm_a",
    "D": "blk.{i}.ssm_d",
    "norm_weight": "blk.{i}.ssm_norm.weight",
    "out_proj": "blk.{i}.ssm_out.weight",
}


def _hf_ssm_map(module_name: str, *, prefix: str = "model.layers.{i}.") -> dict[str, str]:
    base = f"{prefix}{module_name}"
    return {
        "in_proj": f"{base}.in_proj.weight",
        "conv1d_weight": f"{base}.conv1d.weight",
        "conv1d_bias": f"{base}.conv1d.bias",
        "dt_bias": f"{base}.dt_bias",
        "A_log": f"{base}.A_log",
        "D": f"{base}.D",
        "norm_weight": f"{base}.norm.weight",
        "out_proj": f"{base}.out_proj.weight",
    }


HYBRID_SSM_SPECS: Final[dict[str, HybridSSMSpec]] = {
    "falcon_h1": HybridSSMSpec(
        model_type="falcon_h1",
        title="Falcon-H1",
        hf_architecture="FalconH1ForCausalLM",
        gguf_arch="falcon_h1",
        layer_prefix="model.layers.{i}.",
        hf_ssm_tensors=_hf_ssm_map("mamba"),
        gguf_ssm_tensors=dict(_DEFAULT_GGUF_SSM_TENSORS),
        norm_before_gate=False,
        parallel_attn_ssm=True,
        uses_moe=False,
    ),
    "nemotron_h": HybridSSMSpec(
        model_type="nemotron_h",
        title="Nemotron-H",
        hf_architecture="NemotronHForCausalLM",
        gguf_arch="nemotron_h",
        layer_prefix="backbone.layers.{i}.",
        hf_ssm_tensors=_hf_ssm_map("mixer", prefix="backbone.layers.{i}."),
        gguf_ssm_tensors=dict(_DEFAULT_GGUF_SSM_TENSORS),
        norm_before_gate=True,
        parallel_attn_ssm=False,
        uses_moe=True,
    ),
    "jamba": HybridSSMSpec(
        model_type="jamba",
        title="Jamba",
        hf_architecture="JambaForCausalLM",
        gguf_arch="jamba",
        layer_prefix="model.layers.{i}.",
        hf_ssm_tensors=_hf_ssm_map("mamba"),
        gguf_ssm_tensors=dict(_DEFAULT_GGUF_SSM_TENSORS),
        norm_before_gate=False,
        parallel_attn_ssm=False,
        uses_moe=True,
    ),
    "bamba": HybridSSMSpec(
        model_type="bamba",
        title="Bamba",
        hf_architecture="BambaForCausalLM",
        gguf_arch="bamba",
        layer_prefix="model.layers.{i}.",
        hf_ssm_tensors=_hf_ssm_map("mamba"),
        gguf_ssm_tensors=dict(_DEFAULT_GGUF_SSM_TENSORS),
        norm_before_gate=True,
        parallel_attn_ssm=False,
        uses_moe=False,
    ),
    "granite_moe_hybrid": HybridSSMSpec(
        model_type="granite_moe_hybrid",
        title="Granite 4.0 Hybrid",
        hf_architecture="GraniteMoeHybridForCausalLM",
        gguf_arch="granitemoehybrid",
        layer_prefix="model.layers.{i}.",
        hf_ssm_tensors=_hf_ssm_map("mamba"),
        gguf_ssm_tensors=dict(_DEFAULT_GGUF_SSM_TENSORS),
        norm_before_gate=True,
        parallel_attn_ssm=False,
        uses_moe=True,
    ),
}

FALCON_H1: Final[Family] = LLAMA._replace(title="Falcon-H1", arch="falcon_h1", gguf="falcon_h1")
NEMOTRON_H: Final[Family] = LLAMA._replace(title="Nemotron-H", arch="nemotron_h", gguf="nemotron_h")
JAMBA: Final[Family] = LLAMA._replace(title="Jamba", arch="jamba", gguf="jamba")
BAMBA: Final[Family] = LLAMA._replace(title="Bamba", arch="bamba", gguf="bamba")
GRANITE_MOE_HYBRID: Final[Family] = LLAMA._replace(
    title="Granite 4.0 Hybrid",
    arch="granite_moe_hybrid",
    gguf="granitemoehybrid",
)


def _lookup_first(config: Mapping[str, Any], keys: tuple[str, ...], default: Any = None) -> Any:
    for key in keys:
        if key in config and config[key] is not None:
            return config[key]
    return default


def _require_pos_int(value: Any, name: str, model_type: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        refuse(f"{model_type} requires positive integer {name}, got {value!r}")
    return value


def _derive_layer_types(model_type: str, config: Mapping[str, Any], n_layers: int) -> list[str]:
    """Normalize per-layer block kinds into `('attention' | 'mamba' | 'parallel' | 'mlp')`."""
    explicit = config.get("layer_types")
    if isinstance(explicit, list) and len(explicit) == n_layers:
        return [str(kind) for kind in explicit]

    # Nemotron-H uses a compact pattern string like "M-M-M-*-M-M-M-E".
    pattern = config.get("hybrid_override_pattern")
    if isinstance(pattern, str) and len(pattern) == n_layers:
        mapping = {"M": "mamba", "*": "attention", "E": "moe", "-": "mlp"}
        return [mapping.get(ch, "mamba") for ch in pattern]

    if model_type == "falcon_h1":
        return ["parallel"] * n_layers

    # Jamba / Bamba / Granite hybrid periodic attention layers.
    attn_indices = config.get("attn_layer_indices")
    if isinstance(attn_indices, (list, tuple)):
        attn_set = {int(i) for i in attn_indices}
        return ["attention" if i in attn_set else "mamba" for i in range(n_layers)]

    period = config.get("attn_layer_period")
    offset = int(config.get("attn_layer_offset", 0))
    if isinstance(period, int) and not isinstance(period, bool) and period > 0:
        return ["attention" if (i - offset) % period == 0 else "mamba" for i in range(n_layers)]

    return ["mamba"] * n_layers


def normalize_hybrid_ssm_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize a hybrid SSM / Mamba2 HF `config.json` into canonical Mamba2 + attention keys."""
    if not isinstance(config, Mapping):
        raise TypeError(f"config must be a mapping, got {type(config).__name__}")
    model_type = str(config.get("model_type", "")).strip()
    if model_type not in HYBRID_SSM_SPECS:
        refuse(f"unknown hybrid SSM model_type {model_type!r}; expected one of {sorted(HYBRID_SSM_SPECS)}")
    spec = HYBRID_SSM_SPECS[model_type]

    d_model = _require_pos_int(_lookup_first(config, ("hidden_size", "d_model")), "hidden_size", model_type)
    n_layers = _require_pos_int(_lookup_first(config, ("num_hidden_layers", "n_layer")), "num_hidden_layers", model_type)
    n_heads = _require_pos_int(
        _lookup_first(config, ("mamba_n_heads", "mamba_num_heads", "ssm_num_heads", "n_heads")),
        "mamba_n_heads",
        model_type,
    )
    head_dim = _require_pos_int(
        _lookup_first(config, ("mamba_d_head", "mamba_head_dim", "ssm_head_dim", "head_dim")),
        "mamba_d_head",
        model_type,
    )
    state_size = _require_pos_int(
        _lookup_first(config, ("mamba_d_state", "ssm_state_size", "state_size"), DEFAULT_MAMBA_STATE_SIZE),
        "mamba_d_state",
        model_type,
    )
    n_groups = _require_pos_int(
        _lookup_first(config, ("mamba_n_groups", "n_ssm_groups", "ssm_n_groups", "n_groups"), DEFAULT_MAMBA_N_GROUPS),
        "mamba_n_groups",
        model_type,
    )
    conv_kernel = _require_pos_int(
        _lookup_first(config, ("mamba_d_conv", "mamba_conv_kernel", "ssm_conv_kernel", "conv_kernel"), DEFAULT_MAMBA_CONV_KERNEL),
        "mamba_d_conv",
        model_type,
    )
    chunk_size = _require_pos_int(
        _lookup_first(config, ("mamba_chunk_size", "ssm_chunk_size", "chunk_size"), DEFAULT_MAMBA_CHUNK_SIZE),
        "mamba_chunk_size",
        model_type,
    )
    if n_heads % n_groups != 0:
        refuse(f"{model_type} requires mamba_n_heads ({n_heads}) divisible by mamba_n_groups ({n_groups})")

    d_inner = n_heads * head_dim
    conv_dim = d_inner + 2 * n_groups * state_size
    layer_types = _derive_layer_types(model_type, config, n_layers)
    n_ssm_layers = sum(1 for t in layer_types if t in ("mamba", "parallel"))
    n_attn_layers = sum(1 for t in layer_types if t in ("attention", "parallel"))

    rms_norm_eps = float(_lookup_first(config, ("rms_norm_eps", "layer_norm_epsilon"), DEFAULT_RMS_NORM_EPS))
    norm_before_gate = bool(config.get("norm_before_gate", spec.norm_before_gate))

    return {
        "model_type": model_type,
        "title": spec.title,
        "gguf_arch": spec.gguf_arch,
        "d_model": d_model,
        "n_layers": n_layers,
        "n_heads": n_heads,
        "head_dim": head_dim,
        "d_inner": d_inner,
        "state_size": state_size,
        "n_groups": n_groups,
        "conv_kernel": conv_kernel,
        "conv_dim": conv_dim,
        "chunk_size": chunk_size,
        "rms_norm_eps": rms_norm_eps,
        "norm_before_gate": norm_before_gate,
        "parallel_attn_ssm": spec.parallel_attn_ssm,
        "uses_moe": spec.uses_moe,
        "layer_types": layer_types,
        "n_ssm_layers": n_ssm_layers,
        "n_attn_layers": n_attn_layers,
        "ssm_state_bytes_per_layer": (max(0, conv_kernel - 1) * conv_dim + n_heads * head_dim * state_size) * 4,
        "hf_ssm_tensors": dict(spec.hf_ssm_tensors),
        "gguf_ssm_tensors": dict(spec.gguf_ssm_tensors),
    }


def extract_hybrid_ssm_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Alias for `normalize_hybrid_ssm_config` matching other family modules."""
    return normalize_hybrid_ssm_config(config)


__all__ = [
    "BAMBA",
    "DEFAULT_MAMBA_CHUNK_SIZE",
    "DEFAULT_MAMBA_CONV_KERNEL",
    "DEFAULT_MAMBA_N_GROUPS",
    "DEFAULT_MAMBA_STATE_SIZE",
    "DEFAULT_RMS_NORM_EPS",
    "FALCON_H1",
    "GRANITE_MOE_HYBRID",
    "HYBRID_SSM_SPECS",
    "HybridSSMSpec",
    "JAMBA",
    "NEMOTRON_H",
    "extract_hybrid_ssm_config",
    "normalize_hybrid_ssm_config",
]
