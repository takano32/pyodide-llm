"""T3101: Additional classic, multilingual, code, and hybrid LLM family definitions.

Covers 7 complementary architectures in a dedicated module:
- `phi` (Microsoft Phi-1 / Phi-1.5, `PhiForCausalLM`, GGUF `"phi"`): parallel Attention+MLP, partial RoPE, LayerNorm.
- `phi2` (Microsoft Phi-2, `Phi2ForCausalLM`, GGUF `"phi2"`): parallel Attention+MLP, partial RoPE (0.4), LayerNorm.
- `plamo2` (Preferred Networks PLaMo-2, `Plamo2ForCausalLM`, GGUF `"plamo2"`): hybrid Mamba SSM + Attention + SwiGLU.
- `xverse` (XVERSE, `XverseForCausalLM`, GGUF `"xverse"`): multilingual Llama-style dense Transformer with RoPE/SwiGLU.
- `persimmon` (Adept Persimmon, `PersimmonForCausalLM`, GGUF `"persimmon"`): fused QKV, QK LayerNorm, partial RoPE, ReLU^2.
- `codegen` (Salesforce CodeGen, `CodeGenForCausalLM`, GGUF `"codegen"`): GPT-J parallel Attention+MLP, fused QKV, partial RoPE.
- `granite_hybrid` (IBM Granite Hybrid, `GraniteHybridForCausalLM`, GGUF `"granitehybrid"`): dense Mamba2 + Attention hybrid.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final

from convert.families.family import Family, refuse
from convert.families.gpt2 import GPT2, gpt2_sources
from convert.families.llama import LLAMA

DEFAULT_RMS_NORM_EPS: Final[float] = 1e-5
DEFAULT_LAYER_NORM_EPS: Final[float] = 1e-5
DEFAULT_ROPE_THETA: Final[float] = 10000.0
DEFAULT_PERSIMMON_ROPE_THETA: Final[float] = 25000.0


@dataclass(frozen=True)
class ClassicExtraFamilySpec:
    """Safetensors/GGUF mapping specification for an additional classic/multilingual/code/hybrid family."""

    model_type: str
    title: str
    hf_architecture: str
    gguf_arch: str
    pos_encoding: str  # "rope"
    activation: str  # "gelu_new" | "silu" | "relu2"
    norm_kind: str  # "layernorm" | "rmsnorm"
    layer_prefix: str
    hf_tensors: Mapping[str, str]
    gguf_tensors: Mapping[str, str]
    default_tie_word_embeddings: bool = False
    default_bias: bool = False
    default_norm_eps: float = DEFAULT_RMS_NORM_EPS
    default_rope_theta: float = DEFAULT_ROPE_THETA
    default_partial_rotary_factor: float = 1.0
    parallel_residual: bool = False
    qk_norm: bool = False
    uses_ssm: bool = False
    uses_granite_scaling: bool = False
    tokenizer_kind: str | None = None


def _llama_hf_map(prefix: str = "model.layers.{i}.") -> dict[str, str]:
    return {
        "embed_tokens": "model.embed_tokens.weight",
        "attn_norm": f"{prefix}input_layernorm.weight",
        "q_proj": f"{prefix}self_attn.q_proj.weight",
        "k_proj": f"{prefix}self_attn.k_proj.weight",
        "v_proj": f"{prefix}self_attn.v_proj.weight",
        "o_proj": f"{prefix}self_attn.o_proj.weight",
        "ffn_norm": f"{prefix}post_attention_layernorm.weight",
        "gate_proj": f"{prefix}mlp.gate_proj.weight",
        "up_proj": f"{prefix}mlp.up_proj.weight",
        "down_proj": f"{prefix}mlp.down_proj.weight",
        "output_norm": "model.norm.weight",
        "lm_head": "lm_head.weight",
    }


def _llama_gguf_map() -> dict[str, str]:
    return {
        "embed_tokens": "token_embd.weight",
        "attn_norm": "blk.{i}.attn_norm.weight",
        "q_proj": "blk.{i}.attn_q.weight",
        "k_proj": "blk.{i}.attn_k.weight",
        "v_proj": "blk.{i}.attn_v.weight",
        "o_proj": "blk.{i}.attn_output.weight",
        "ffn_norm": "blk.{i}.ffn_norm.weight",
        "gate_proj": "blk.{i}.ffn_gate.weight",
        "up_proj": "blk.{i}.ffn_up.weight",
        "down_proj": "blk.{i}.ffn_down.weight",
        "output_norm": "output_norm.weight",
        "lm_head": "output.weight",
    }


def _phi_hf_map() -> dict[str, str]:
    return {
        "embed_tokens": "model.embed_tokens.weight",
        "attn_norm": "model.layers.{i}.input_layernorm.weight",
        "attn_norm_bias": "model.layers.{i}.input_layernorm.bias",
        "q_proj": "model.layers.{i}.self_attn.q_proj.weight",
        "q_bias": "model.layers.{i}.self_attn.q_proj.bias",
        "k_proj": "model.layers.{i}.self_attn.k_proj.weight",
        "k_bias": "model.layers.{i}.self_attn.k_proj.bias",
        "v_proj": "model.layers.{i}.self_attn.v_proj.weight",
        "v_bias": "model.layers.{i}.self_attn.v_proj.bias",
        "o_proj": "model.layers.{i}.self_attn.dense.weight",
        "o_bias": "model.layers.{i}.self_attn.dense.bias",
        "up_proj": "model.layers.{i}.mlp.fc1.weight",
        "up_bias": "model.layers.{i}.mlp.fc1.bias",
        "down_proj": "model.layers.{i}.mlp.fc2.weight",
        "down_bias": "model.layers.{i}.mlp.fc2.bias",
        "output_norm": "model.final_layernorm.weight",
        "output_norm_bias": "model.final_layernorm.bias",
        "lm_head": "lm_head.weight",
        "lm_head_bias": "lm_head.bias",
    }


def _phi_gguf_map() -> dict[str, str]:
    return {
        "embed_tokens": "token_embd.weight",
        "attn_norm": "blk.{i}.attn_norm.weight",
        "attn_norm_bias": "blk.{i}.attn_norm.bias",
        "q_proj": "blk.{i}.attn_q.weight",
        "q_bias": "blk.{i}.attn_q.bias",
        "k_proj": "blk.{i}.attn_k.weight",
        "k_bias": "blk.{i}.attn_k.bias",
        "v_proj": "blk.{i}.attn_v.weight",
        "v_bias": "blk.{i}.attn_v.bias",
        "o_proj": "blk.{i}.attn_output.weight",
        "o_bias": "blk.{i}.attn_output.bias",
        "up_proj": "blk.{i}.ffn_up.weight",
        "up_bias": "blk.{i}.ffn_up.bias",
        "down_proj": "blk.{i}.ffn_down.weight",
        "down_bias": "blk.{i}.ffn_down.bias",
        "output_norm": "output_norm.weight",
        "output_norm_bias": "output_norm.bias",
        "lm_head": "output.weight",
        "lm_head_bias": "output.bias",
    }


CLASSIC_EXTRA_FAMILY_SPECS: Final[dict[str, ClassicExtraFamilySpec]] = {
    "phi": ClassicExtraFamilySpec(
        model_type="phi",
        title="Phi",
        hf_architecture="PhiForCausalLM",
        gguf_arch="phi",
        pos_encoding="rope",
        activation="gelu_new",
        norm_kind="layernorm",
        layer_prefix="model.layers.{i}.",
        hf_tensors=_phi_hf_map(),
        gguf_tensors=_phi_gguf_map(),
        default_tie_word_embeddings=False,
        default_bias=True,
        default_norm_eps=DEFAULT_LAYER_NORM_EPS,
        default_rope_theta=DEFAULT_ROPE_THETA,
        default_partial_rotary_factor=0.5,
        parallel_residual=True,
    ),
    "phi2": ClassicExtraFamilySpec(
        model_type="phi2",
        title="Phi-2",
        hf_architecture="Phi2ForCausalLM",
        gguf_arch="phi2",
        pos_encoding="rope",
        activation="gelu_new",
        norm_kind="layernorm",
        layer_prefix="model.layers.{i}.",
        hf_tensors=_phi_hf_map(),
        gguf_tensors=_phi_gguf_map(),
        default_tie_word_embeddings=False,
        default_bias=True,
        default_norm_eps=DEFAULT_LAYER_NORM_EPS,
        default_rope_theta=DEFAULT_ROPE_THETA,
        default_partial_rotary_factor=0.4,
        parallel_residual=True,
    ),
    "plamo2": ClassicExtraFamilySpec(
        model_type="plamo2",
        title="PLaMo 2",
        hf_architecture="Plamo2ForCausalLM",
        gguf_arch="plamo2",
        pos_encoding="rope",
        activation="silu",
        norm_kind="rmsnorm",
        layer_prefix="model.layers.{i}.",
        hf_tensors={
            "embed_tokens": "model.embed_tokens.weight",
            "attn_norm": "model.layers.{i}.pre_mixer_norm.weight",
            "post_mixer_norm": "model.layers.{i}.post_mixer_norm.weight",
            "qkv_proj": "model.layers.{i}.mixer.qkv_proj.weight",
            "o_proj": "model.layers.{i}.mixer.o_proj.weight",
            "q_norm": "model.layers.{i}.mixer.q_weight",
            "k_norm": "model.layers.{i}.mixer.k_weight",
            "ssm_in_proj": "model.layers.{i}.mixer.in_proj.weight",
            "ssm_conv1d": "model.layers.{i}.mixer.conv1d.weight",
            "ssm_bcdt_proj": "model.layers.{i}.mixer.bcdt_proj.weight",
            "ssm_dt_proj": "model.layers.{i}.mixer.dt_proj.weight",
            "ssm_a_log": "model.layers.{i}.mixer.A_log",
            "ssm_d": "model.layers.{i}.mixer.D",
            "ssm_out_proj": "model.layers.{i}.mixer.out_proj.weight",
            "ffn_norm": "model.layers.{i}.pre_mlp_norm.weight",
            "post_ffn_norm": "model.layers.{i}.post_mlp_norm.weight",
            "gate_up_proj": "model.layers.{i}.mlp.gate_up_proj.weight",
            "down_proj": "model.layers.{i}.mlp.down_proj.weight",
            "output_norm": "model.norm.weight",
            "lm_head": "lm_head.weight",
        },
        gguf_tensors={
            "embed_tokens": "token_embd.weight",
            "attn_norm": "blk.{i}.attn_norm.weight",
            "post_mixer_norm": "blk.{i}.post_attention_norm.weight",
            "qkv_proj": "blk.{i}.attn_qkv.weight",
            "o_proj": "blk.{i}.attn_output.weight",
            "q_norm": "blk.{i}.attn_q_norm.weight",
            "k_norm": "blk.{i}.attn_k_norm.weight",
            "ssm_in_proj": "blk.{i}.ssm_in.weight",
            "ssm_conv1d": "blk.{i}.ssm_conv1d.weight",
            "ssm_bcdt_proj": "blk.{i}.ssm_x.weight",
            "ssm_dt_proj": "blk.{i}.ssm_dt.weight",
            "ssm_a_log": "blk.{i}.ssm_a",
            "ssm_d": "blk.{i}.ssm_d",
            "ssm_out_proj": "blk.{i}.ssm_out.weight",
            "ffn_norm": "blk.{i}.ffn_norm.weight",
            "post_ffn_norm": "blk.{i}.post_ffw_norm.weight",
            "gate_up_proj": "blk.{i}.ffn_up.weight",
            "down_proj": "blk.{i}.ffn_down.weight",
            "output_norm": "output_norm.weight",
            "lm_head": "output.weight",
        },
        default_tie_word_embeddings=False,
        default_bias=False,
        default_norm_eps=DEFAULT_RMS_NORM_EPS,
        default_rope_theta=DEFAULT_ROPE_THETA,
        qk_norm=True,
        uses_ssm=True,
        tokenizer_kind="plamo2",
    ),
    "xverse": ClassicExtraFamilySpec(
        model_type="xverse",
        title="XVERSE",
        hf_architecture="XverseForCausalLM",
        gguf_arch="xverse",
        pos_encoding="rope",
        activation="silu",
        norm_kind="rmsnorm",
        layer_prefix="model.layers.{i}.",
        hf_tensors=_llama_hf_map(),
        gguf_tensors=_llama_gguf_map(),
        default_tie_word_embeddings=False,
        default_bias=False,
        default_norm_eps=1e-6,
        default_rope_theta=DEFAULT_ROPE_THETA,
    ),
    "persimmon": ClassicExtraFamilySpec(
        model_type="persimmon",
        title="Persimmon",
        hf_architecture="PersimmonForCausalLM",
        gguf_arch="persimmon",
        pos_encoding="rope",
        activation="relu2",
        norm_kind="layernorm",
        layer_prefix="model.layers.{i}.",
        hf_tensors={
            "embed_tokens": "model.embed_tokens.weight",
            "attn_norm": "model.layers.{i}.input_layernorm.weight",
            "qkv_proj": "model.layers.{i}.self_attn.query_key_value.weight",
            "q_norm": "model.layers.{i}.self_attn.q_layernorm.weight",
            "k_norm": "model.layers.{i}.self_attn.k_layernorm.weight",
            "o_proj": "model.layers.{i}.self_attn.dense.weight",
            "ffn_norm": "model.layers.{i}.post_attention_layernorm.weight",
            "up_proj": "model.layers.{i}.mlp.dense_h_to_4h.weight",
            "down_proj": "model.layers.{i}.mlp.dense_4h_to_h.weight",
            "output_norm": "model.final_layernorm.weight",
            "lm_head": "lm_head.weight",
        },
        gguf_tensors={
            "embed_tokens": "token_embd.weight",
            "attn_norm": "blk.{i}.attn_norm.weight",
            "qkv_proj": "blk.{i}.attn_qkv.weight",
            "q_norm": "blk.{i}.attn_q_norm.weight",
            "k_norm": "blk.{i}.attn_k_norm.weight",
            "o_proj": "blk.{i}.attn_output.weight",
            "ffn_norm": "blk.{i}.ffn_norm.weight",
            "up_proj": "blk.{i}.ffn_up.weight",
            "down_proj": "blk.{i}.ffn_down.weight",
            "output_norm": "output_norm.weight",
            "lm_head": "output.weight",
        },
        default_tie_word_embeddings=False,
        default_bias=True,
        default_norm_eps=DEFAULT_LAYER_NORM_EPS,
        default_rope_theta=DEFAULT_PERSIMMON_ROPE_THETA,
        default_partial_rotary_factor=0.5,
        qk_norm=True,
    ),
    "codegen": ClassicExtraFamilySpec(
        model_type="codegen",
        title="CodeGen",
        hf_architecture="CodeGenForCausalLM",
        gguf_arch="codegen",
        pos_encoding="rope",
        activation="gelu_new",
        norm_kind="layernorm",
        layer_prefix="transformer.h.{i}.",
        hf_tensors={
            "embed_tokens": "transformer.wte.weight",
            "attn_norm": "transformer.h.{i}.ln_1.weight",
            "attn_norm_bias": "transformer.h.{i}.ln_1.bias",
            "qkv_proj": "transformer.h.{i}.attn.qkv_proj.weight",
            "o_proj": "transformer.h.{i}.attn.out_proj.weight",
            "up_proj": "transformer.h.{i}.mlp.fc_in.weight",
            "up_bias": "transformer.h.{i}.mlp.fc_in.bias",
            "down_proj": "transformer.h.{i}.mlp.fc_out.weight",
            "down_bias": "transformer.h.{i}.mlp.fc_out.bias",
            "output_norm": "transformer.ln_f.weight",
            "output_norm_bias": "transformer.ln_f.bias",
            "lm_head": "lm_head.weight",
            "lm_head_bias": "lm_head.bias",
        },
        gguf_tensors={
            "embed_tokens": "token_embd.weight",
            "attn_norm": "blk.{i}.attn_norm.weight",
            "attn_norm_bias": "blk.{i}.attn_norm.bias",
            "qkv_proj": "blk.{i}.attn_qkv.weight",
            "o_proj": "blk.{i}.attn_output.weight",
            "up_proj": "blk.{i}.ffn_up.weight",
            "up_bias": "blk.{i}.ffn_up.bias",
            "down_proj": "blk.{i}.ffn_down.weight",
            "down_bias": "blk.{i}.ffn_down.bias",
            "output_norm": "output_norm.weight",
            "output_norm_bias": "output_norm.bias",
            "lm_head": "output.weight",
            "lm_head_bias": "output.bias",
        },
        default_tie_word_embeddings=False,
        default_bias=True,
        default_norm_eps=DEFAULT_LAYER_NORM_EPS,
        default_rope_theta=DEFAULT_ROPE_THETA,
        default_partial_rotary_factor=0.5,
        parallel_residual=True,
    ),
    "granite_hybrid": ClassicExtraFamilySpec(
        model_type="granite_hybrid",
        title="Granite Hybrid",
        hf_architecture="GraniteHybridForCausalLM",
        gguf_arch="granitehybrid",
        pos_encoding="rope",
        activation="silu",
        norm_kind="rmsnorm",
        layer_prefix="model.layers.{i}.",
        hf_tensors={
            **_llama_hf_map(),
            "ssm_in_proj": "model.layers.{i}.mamba.in_proj.weight",
            "ssm_conv1d": "model.layers.{i}.mamba.conv1d.weight",
            "ssm_dt_bias": "model.layers.{i}.mamba.dt_bias",
            "ssm_a_log": "model.layers.{i}.mamba.A_log",
            "ssm_d": "model.layers.{i}.mamba.D",
            "ssm_norm": "model.layers.{i}.mamba.norm.weight",
            "ssm_out_proj": "model.layers.{i}.mamba.out_proj.weight",
        },
        gguf_tensors={
            **_llama_gguf_map(),
            "ssm_in_proj": "blk.{i}.ssm_in.weight",
            "ssm_conv1d": "blk.{i}.ssm_conv1d.weight",
            "ssm_dt_bias": "blk.{i}.ssm_dt.bias",
            "ssm_a_log": "blk.{i}.ssm_a",
            "ssm_d": "blk.{i}.ssm_d",
            "ssm_norm": "blk.{i}.ssm_norm.weight",
            "ssm_out_proj": "blk.{i}.ssm_out.weight",
        },
        default_tie_word_embeddings=True,
        default_bias=False,
        default_norm_eps=DEFAULT_RMS_NORM_EPS,
        default_rope_theta=DEFAULT_ROPE_THETA,
        uses_ssm=True,
        uses_granite_scaling=True,
    ),
}

def _gpt2_rope_sources(d: Any, prefix: str, rotary: int) -> dict[str, tuple[str, tuple[Any, ...] | None]]:
    return {k: v for k, v in gpt2_sources(d, prefix, rotary).items() if k != "positions"}


_GPT2_ROPE_GGUF_NAMES = (
    {k: v for k, v in GPT2.gguf_names[0].items() if k != "position_embd.weight"},
    GPT2.gguf_names[1],
    GPT2.gguf_names[2],
)

PHI: Final[Family] = LLAMA._replace(
    title="Phi",
    arch="phi",
    sources=_gpt2_rope_sources,
    found=GPT2.found,
    prefix=GPT2.prefix,
    gguf="phi",
    gguf_names=_GPT2_ROPE_GGUF_NAMES,
    gguf_config=GPT2.gguf_config,
    gguf_marks=GPT2.gguf_marks,
)
PHI2: Final[Family] = PHI._replace(title="Phi-2", arch="phi2", gguf="phi2")
PLAMO2: Final[Family] = LLAMA._replace(title="PLaMo 2", arch="plamo2", gguf="plamo2")
XVERSE: Final[Family] = LLAMA._replace(title="XVERSE", arch="xverse", gguf="xverse")
PERSIMMON: Final[Family] = PHI._replace(title="Persimmon", arch="persimmon", gguf="persimmon")
CODEGEN: Final[Family] = PHI._replace(title="CodeGen", arch="codegen", gguf="codegen")
GRANITE_HYBRID: Final[Family] = LLAMA._replace(
    title="Granite Hybrid", arch="granite_hybrid", gguf="granitehybrid"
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


def _require_pos_float(value: Any, name: str, model_type: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or float(value) <= 0.0:
        refuse(f"{model_type} requires positive number {name}, got {value!r}")
    return float(value)


def normalize_classic_extra_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize a classic-extra HF `config.json` into canonical fields."""
    if not isinstance(config, Mapping):
        raise TypeError(f"config must be a mapping, got {type(config).__name__}")
    model_type = str(config.get("model_type", "")).strip()
    if model_type not in CLASSIC_EXTRA_FAMILY_SPECS:
        refuse(
            f"unknown classic_extra model_type {model_type!r}; "
            f"expected one of {sorted(CLASSIC_EXTRA_FAMILY_SPECS)}"
        )
    spec = CLASSIC_EXTRA_FAMILY_SPECS[model_type]

    hidden_size = _require_pos_int(
        _lookup_first(config, ("hidden_size", "n_embd", "d_model")),
        "hidden_size",
        model_type,
    )
    n_layers = _require_pos_int(
        _lookup_first(config, ("num_hidden_layers", "n_layer", "n_layers")),
        "num_hidden_layers",
        model_type,
    )
    n_heads = _require_pos_int(
        _lookup_first(config, ("num_attention_heads", "n_head", "n_heads")),
        "num_attention_heads",
        model_type,
    )
    n_kv_raw = _lookup_first(config, ("num_key_value_heads", "num_kv_heads", "n_head_kv"))
    n_kv_heads = n_heads if n_kv_raw is None else _require_pos_int(n_kv_raw, "num_key_value_heads", model_type)

    head_dim_raw = _lookup_first(config, ("head_dim",))
    if head_dim_raw is not None:
        head_dim = _require_pos_int(head_dim_raw, "head_dim", model_type)
    else:
        if hidden_size % n_heads != 0:
            refuse(f"{model_type} hidden_size ({hidden_size}) must be divisible by num_attention_heads ({n_heads})")
        head_dim = hidden_size // n_heads

    ffn_raw = _lookup_first(config, ("intermediate_size", "n_inner", "ffn_dim", "d_ff"))
    intermediate_size = (
        4 * hidden_size
        if ffn_raw is None
        else _require_pos_int(ffn_raw, "intermediate_size", model_type)
    )

    max_pos = _lookup_first(
        config,
        ("max_position_embeddings", "n_positions", "n_ctx", "max_seq_len"),
        2048,
    )
    max_position_embeddings = _require_pos_int(max_pos, "max_position_embeddings", model_type)

    norm_eps = _require_pos_float(
        _lookup_first(
            config,
            ("rms_norm_eps", "layer_norm_eps", "layer_norm_epsilon", "norm_epsilon"),
            spec.default_norm_eps,
        ),
        "norm_eps",
        model_type,
    )
    rope_theta = _require_pos_float(
        _lookup_first(config, ("rope_theta", "rotary_emb_base"), spec.default_rope_theta),
        "rope_theta",
        model_type,
    )

    partial_raw = _lookup_first(config, ("partial_rotary_factor",))
    rotary_dim_raw = _lookup_first(config, ("rotary_dim",))
    if partial_raw is not None:
        partial_rotary_factor = _require_pos_float(partial_raw, "partial_rotary_factor", model_type)
        if partial_rotary_factor > 1.0:
            refuse(f"{model_type} partial_rotary_factor must be <= 1.0, got {partial_rotary_factor!r}")
        rotary_dim = int(round(head_dim * partial_rotary_factor))
    elif rotary_dim_raw is not None:
        rotary_dim = _require_pos_int(rotary_dim_raw, "rotary_dim", model_type)
        if rotary_dim > head_dim:
            refuse(f"{model_type} rotary_dim ({rotary_dim}) must be <= head_dim ({head_dim})")
        partial_rotary_factor = rotary_dim / head_dim
    else:
        partial_rotary_factor = spec.default_partial_rotary_factor
        rotary_dim = int(round(head_dim * partial_rotary_factor))

    hidden_act = str(
        _lookup_first(config, ("hidden_act", "hidden_activation", "activation_function"), spec.activation)
    )
    tie_word_embeddings = bool(config.get("tie_word_embeddings", spec.default_tie_word_embeddings))
    parallel_residual = bool(
        _lookup_first(config, ("use_parallel_residual", "parallel_attn"), spec.parallel_residual)
    )
    qk_norm = bool(_lookup_first(config, ("qk_layernorm", "qk_norm"), spec.qk_norm))
    has_bias = bool(_lookup_first(config, ("use_bias", "attention_bias", "bias"), spec.default_bias))

    result: dict[str, Any] = {
        "model_type": model_type,
        "title": spec.title,
        "hf_architecture": spec.hf_architecture,
        "gguf_arch": spec.gguf_arch,
        "pos_encoding": spec.pos_encoding,
        "norm_kind": spec.norm_kind,
        "hidden_size": hidden_size,
        "num_hidden_layers": n_layers,
        "num_attention_heads": n_heads,
        "num_key_value_heads": n_kv_heads,
        "head_dim": head_dim,
        "intermediate_size": intermediate_size,
        "max_position_embeddings": max_position_embeddings,
        "norm_eps": norm_eps,
        "rope_theta": rope_theta,
        "partial_rotary_factor": partial_rotary_factor,
        "rotary_dim": rotary_dim,
        "hidden_act": hidden_act,
        "tie_word_embeddings": tie_word_embeddings,
        "has_bias": has_bias,
        "parallel_residual": parallel_residual,
        "qk_norm": qk_norm,
        "uses_ssm": spec.uses_ssm,
        "tokenizer_kind": spec.tokenizer_kind,
        "hf_tensors": dict(spec.hf_tensors),
        "gguf_tensors": dict(spec.gguf_tensors),
    }

    if spec.uses_ssm:
        default_d_state = 64 if model_type == "plamo2" else 128
        mamba_d_state = _require_pos_int(
            _lookup_first(config, ("mamba_d_state", "ssm_state_size", "mamba_state_size"), default_d_state),
            "mamba_d_state",
            model_type,
        )
        mamba_d_conv = _require_pos_int(
            _lookup_first(config, ("mamba_d_conv", "ssm_conv_kernel", "mamba_conv_kernel"), 4),
            "mamba_d_conv",
            model_type,
        )
        mamba_num_heads_raw = _lookup_first(config, ("mamba_num_heads", "mamba_n_heads"))
        mamba_num_heads = (
            0
            if mamba_num_heads_raw is None
            else _require_pos_int(mamba_num_heads_raw, "mamba_num_heads", model_type)
        )
        layer_types_raw = config.get("layer_types")
        layer_types = [str(lt) for lt in layer_types_raw] if isinstance(layer_types_raw, (list, tuple)) else []
        result["mamba_d_state"] = mamba_d_state
        result["mamba_d_conv"] = mamba_d_conv
        result["mamba_num_heads"] = mamba_num_heads
        result["layer_types"] = layer_types

    if spec.uses_granite_scaling:
        result["embedding_multiplier"] = float(config.get("embedding_multiplier", 1.0))
        result["residual_multiplier"] = float(config.get("residual_multiplier", 1.0))
        result["attention_multiplier"] = float(config.get("attention_multiplier", 1.0 / (head_dim**0.5)))
        result["logits_scaling"] = float(config.get("logits_scaling", 1.0))

    return result


def classic_extra_tensor_map(model_type: str, layer_idx: int) -> tuple[dict[str, str], dict[str, str]]:
    """Return `(hf_tensors, gguf_tensors)` formatted for layer `layer_idx`."""
    if model_type not in CLASSIC_EXTRA_FAMILY_SPECS:
        refuse(
            f"unknown classic_extra model_type {model_type!r}; "
            f"expected one of {sorted(CLASSIC_EXTRA_FAMILY_SPECS)}"
        )
    if isinstance(layer_idx, bool) or not isinstance(layer_idx, int) or layer_idx < 0:
        raise ValueError(f"layer_idx must be a non-negative integer, got {layer_idx!r}")
    spec = CLASSIC_EXTRA_FAMILY_SPECS[model_type]
    hf = {role: tmpl.format(i=layer_idx) for role, tmpl in spec.hf_tensors.items()}
    gguf = {role: tmpl.format(i=layer_idx) for role, tmpl in spec.gguf_tensors.items()}
    return hf, gguf


__all__ = [
    "CLASSIC_EXTRA_FAMILY_SPECS",
    "CODEGEN",
    "ClassicExtraFamilySpec",
    "DEFAULT_LAYER_NORM_EPS",
    "DEFAULT_PERSIMMON_ROPE_THETA",
    "DEFAULT_RMS_NORM_EPS",
    "DEFAULT_ROPE_THETA",
    "GRANITE_HYBRID",
    "PERSIMMON",
    "PHI",
    "PHI2",
    "PLAMO2",
    "XVERSE",
    "classic_extra_tensor_map",
    "normalize_classic_extra_config",
]
