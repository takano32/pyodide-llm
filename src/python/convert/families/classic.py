"""T3070: Classic, code-specialized, and multilingual LLM family definitions.

Covers:
- `gemma` (Gemma v1, `GemmaForCausalLM`, GGUF `"gemma"`)
- `falcon` (Falcon, `FalconForCausalLM`, GGUF `"falcon"`)
- `starcoder2` (StarCoder2, `Starcoder2ForCausalLM`, GGUF `"starcoder2"`)
- `baichuan` (Baichuan / Baichuan2, `BaichuanForCausalLM`, GGUF `"baichuan"`)
- `mpt` (MPT, `MPTForCausalLM`, GGUF `"mpt"`)
- `bloom` (BLOOM, `BloomForCausalLM`, GGUF `"bloom"`)
- `opt` (OPT, `OPTForCausalLM`, GGUF `"opt"`)
- `arcee` (Arcee AFM, `ArceeForCausalLM`, GGUF `"arcee"`)
- `apertus` (Apertus, `ApertusForCausalLM`, GGUF `"apertus"`)
- `dbrx` (DBRX, `DbrxForCausalLM`, GGUF `"dbrx"`)
- `arctic` (Snowflake Arctic, `ArcticForCausalLM`, GGUF `"arctic"`)
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final

from convert.families.family import Family, refuse
from convert.families.gpt2 import GPT2, gpt2_sources
from convert.families.llama import LLAMA
from convert.families.stablelm import STABLELM

DEFAULT_RMS_NORM_EPS: Final[float] = 1e-5
DEFAULT_LAYER_NORM_EPS: Final[float] = 1e-5
DEFAULT_ROPE_THETA: Final[float] = 10000.0


@dataclass(frozen=True)
class ClassicFamilySpec:
    """Safetensors/GGUF mapping specification for a classic/code/multilingual family."""

    model_type: str
    title: str
    hf_architecture: str
    gguf_arch: str
    pos_encoding: str  # "rope" | "alibi" | "learned"
    activation: str  # "silu" | "gelu" | "gelu_pytorch_tanh" | "relu" | "relu2" | "xielu"
    norm_kind: str  # "rmsnorm" | "layernorm"
    layer_prefix: str
    hf_tensors: Mapping[str, str]
    gguf_tensors: Mapping[str, str]
    default_tie_word_embeddings: bool = False
    default_bias: bool = False
    default_norm_eps: float = DEFAULT_RMS_NORM_EPS
    uses_moe: bool = False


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


CLASSIC_FAMILY_SPECS: Final[dict[str, ClassicFamilySpec]] = {
    "gemma": ClassicFamilySpec(
        model_type="gemma",
        title="Gemma",
        hf_architecture="GemmaForCausalLM",
        gguf_arch="gemma",
        pos_encoding="rope",
        activation="gelu_pytorch_tanh",
        norm_kind="rmsnorm",
        layer_prefix="model.layers.{i}.",
        hf_tensors=_llama_hf_map(),
        gguf_tensors=_llama_gguf_map(),
        default_tie_word_embeddings=True,
        default_bias=False,
        default_norm_eps=1e-6,
    ),
    "falcon": ClassicFamilySpec(
        model_type="falcon",
        title="Falcon",
        hf_architecture="FalconForCausalLM",
        gguf_arch="falcon",
        pos_encoding="rope",
        activation="gelu",
        norm_kind="layernorm",
        layer_prefix="transformer.h.{i}.",
        hf_tensors={
            "embed_tokens": "transformer.word_embeddings.weight",
            "attn_norm": "transformer.h.{i}.input_layernorm.weight",
            "qkv_proj": "transformer.h.{i}.self_attention.query_key_value.weight",
            "o_proj": "transformer.h.{i}.self_attention.dense.weight",
            "ffn_norm": "transformer.h.{i}.post_attention_layernorm.weight",
            "up_proj": "transformer.h.{i}.mlp.dense_h_to_4h.weight",
            "down_proj": "transformer.h.{i}.mlp.dense_4h_to_h.weight",
            "output_norm": "transformer.ln_f.weight",
            "lm_head": "lm_head.weight",
        },
        gguf_tensors={
            "embed_tokens": "token_embd.weight",
            "attn_norm": "blk.{i}.attn_norm.weight",
            "qkv_proj": "blk.{i}.attn_qkv.weight",
            "o_proj": "blk.{i}.attn_output.weight",
            "ffn_norm": "blk.{i}.ffn_norm.weight",
            "up_proj": "blk.{i}.ffn_up.weight",
            "down_proj": "blk.{i}.ffn_down.weight",
            "output_norm": "output_norm.weight",
            "lm_head": "output.weight",
        },
        default_tie_word_embeddings=False,
        default_bias=False,
        default_norm_eps=1e-5,
    ),
    "starcoder2": ClassicFamilySpec(
        model_type="starcoder2",
        title="StarCoder2",
        hf_architecture="Starcoder2ForCausalLM",
        gguf_arch="starcoder2",
        pos_encoding="rope",
        activation="gelu_pytorch_tanh",
        norm_kind="layernorm",
        layer_prefix="model.layers.{i}.",
        hf_tensors={
            "embed_tokens": "model.embed_tokens.weight",
            "attn_norm": "model.layers.{i}.input_layernorm.weight",
            "q_proj": "model.layers.{i}.self_attn.q_proj.weight",
            "k_proj": "model.layers.{i}.self_attn.k_proj.weight",
            "v_proj": "model.layers.{i}.self_attn.v_proj.weight",
            "o_proj": "model.layers.{i}.self_attn.o_proj.weight",
            "ffn_norm": "model.layers.{i}.post_attention_layernorm.weight",
            "up_proj": "model.layers.{i}.mlp.c_fc.weight",
            "down_proj": "model.layers.{i}.mlp.c_proj.weight",
            "output_norm": "model.norm.weight",
            "lm_head": "lm_head.weight",
        },
        gguf_tensors={
            "embed_tokens": "token_embd.weight",
            "attn_norm": "blk.{i}.attn_norm.weight",
            "q_proj": "blk.{i}.attn_q.weight",
            "k_proj": "blk.{i}.attn_k.weight",
            "v_proj": "blk.{i}.attn_v.weight",
            "o_proj": "blk.{i}.attn_output.weight",
            "ffn_norm": "blk.{i}.ffn_norm.weight",
            "up_proj": "blk.{i}.ffn_up.weight",
            "down_proj": "blk.{i}.ffn_down.weight",
            "output_norm": "output_norm.weight",
            "lm_head": "output.weight",
        },
        default_tie_word_embeddings=True,
        default_bias=True,
        default_norm_eps=1e-5,
    ),
    "baichuan": ClassicFamilySpec(
        model_type="baichuan",
        title="Baichuan",
        hf_architecture="BaichuanForCausalLM",
        gguf_arch="baichuan",
        pos_encoding="alibi",
        activation="silu",
        norm_kind="rmsnorm",
        layer_prefix="model.layers.{i}.",
        hf_tensors={
            "embed_tokens": "model.embed_tokens.weight",
            "attn_norm": "model.layers.{i}.input_layernorm.weight",
            "qkv_proj": "model.layers.{i}.self_attn.W_pack.weight",
            "o_proj": "model.layers.{i}.self_attn.o_proj.weight",
            "ffn_norm": "model.layers.{i}.post_attention_layernorm.weight",
            "gate_proj": "model.layers.{i}.mlp.gate_proj.weight",
            "up_proj": "model.layers.{i}.mlp.up_proj.weight",
            "down_proj": "model.layers.{i}.mlp.down_proj.weight",
            "output_norm": "model.norm.weight",
            "lm_head": "lm_head.weight",
        },
        gguf_tensors=_llama_gguf_map(),
        default_tie_word_embeddings=False,
        default_bias=False,
        default_norm_eps=1e-6,
    ),
    "mpt": ClassicFamilySpec(
        model_type="mpt",
        title="MPT",
        hf_architecture="MPTForCausalLM",
        gguf_arch="mpt",
        pos_encoding="alibi",
        activation="gelu",
        norm_kind="layernorm",
        layer_prefix="transformer.blocks.{i}.",
        hf_tensors={
            "embed_tokens": "transformer.wte.weight",
            "attn_norm": "transformer.blocks.{i}.norm_1.weight",
            "qkv_proj": "transformer.blocks.{i}.attn.Wqkv.weight",
            "o_proj": "transformer.blocks.{i}.attn.out_proj.weight",
            "ffn_norm": "transformer.blocks.{i}.norm_2.weight",
            "up_proj": "transformer.blocks.{i}.ffn.up_proj.weight",
            "down_proj": "transformer.blocks.{i}.ffn.down_proj.weight",
            "output_norm": "transformer.norm_f.weight",
            "lm_head": "transformer.wte.weight",
        },
        gguf_tensors={
            "embed_tokens": "token_embd.weight",
            "attn_norm": "blk.{i}.attn_norm.weight",
            "qkv_proj": "blk.{i}.attn_qkv.weight",
            "o_proj": "blk.{i}.attn_output.weight",
            "ffn_norm": "blk.{i}.ffn_norm.weight",
            "up_proj": "blk.{i}.ffn_up.weight",
            "down_proj": "blk.{i}.ffn_down.weight",
            "output_norm": "output_norm.weight",
            "lm_head": "output.weight",
        },
        default_tie_word_embeddings=True,
        default_bias=False,
        default_norm_eps=1e-5,
    ),
    "bloom": ClassicFamilySpec(
        model_type="bloom",
        title="BLOOM",
        hf_architecture="BloomForCausalLM",
        gguf_arch="bloom",
        pos_encoding="alibi",
        activation="gelu",
        norm_kind="layernorm",
        layer_prefix="transformer.h.{i}.",
        hf_tensors={
            "embed_tokens": "transformer.word_embeddings.weight",
            "embed_norm": "transformer.word_embeddings_layernorm.weight",
            "attn_norm": "transformer.h.{i}.input_layernorm.weight",
            "qkv_proj": "transformer.h.{i}.self_attention.query_key_value.weight",
            "o_proj": "transformer.h.{i}.self_attention.dense.weight",
            "ffn_norm": "transformer.h.{i}.post_attention_layernorm.weight",
            "up_proj": "transformer.h.{i}.mlp.dense_h_to_4h.weight",
            "down_proj": "transformer.h.{i}.mlp.dense_4h_to_h.weight",
            "output_norm": "transformer.ln_f.weight",
            "lm_head": "lm_head.weight",
        },
        gguf_tensors={
            "embed_tokens": "token_embd.weight",
            "embed_norm": "token_embd_norm.weight",
            "attn_norm": "blk.{i}.attn_norm.weight",
            "qkv_proj": "blk.{i}.attn_qkv.weight",
            "o_proj": "blk.{i}.attn_output.weight",
            "ffn_norm": "blk.{i}.ffn_norm.weight",
            "up_proj": "blk.{i}.ffn_up.weight",
            "down_proj": "blk.{i}.ffn_down.weight",
            "output_norm": "output_norm.weight",
            "lm_head": "output.weight",
        },
        default_tie_word_embeddings=True,
        default_bias=True,
        default_norm_eps=1e-5,
    ),
    "opt": ClassicFamilySpec(
        model_type="opt",
        title="OPT",
        hf_architecture="OPTForCausalLM",
        gguf_arch="opt",
        pos_encoding="learned",
        activation="relu",
        norm_kind="layernorm",
        layer_prefix="model.decoder.layers.{i}.",
        hf_tensors={
            "embed_tokens": "model.decoder.embed_tokens.weight",
            "pos_embeddings": "model.decoder.embed_positions.weight",
            "attn_norm": "model.decoder.layers.{i}.self_attn_layer_norm.weight",
            "q_proj": "model.decoder.layers.{i}.self_attn.q_proj.weight",
            "k_proj": "model.decoder.layers.{i}.self_attn.k_proj.weight",
            "v_proj": "model.decoder.layers.{i}.self_attn.v_proj.weight",
            "o_proj": "model.decoder.layers.{i}.self_attn.out_proj.weight",
            "ffn_norm": "model.decoder.layers.{i}.final_layer_norm.weight",
            "up_proj": "model.decoder.layers.{i}.fc1.weight",
            "down_proj": "model.decoder.layers.{i}.fc2.weight",
            "output_norm": "model.decoder.final_layer_norm.weight",
            "lm_head": "lm_head.weight",
        },
        gguf_tensors={
            "embed_tokens": "token_embd.weight",
            "pos_embeddings": "position_embd.weight",
            "attn_norm": "blk.{i}.attn_norm.weight",
            "q_proj": "blk.{i}.attn_q.weight",
            "k_proj": "blk.{i}.attn_k.weight",
            "v_proj": "blk.{i}.attn_v.weight",
            "o_proj": "blk.{i}.attn_output.weight",
            "ffn_norm": "blk.{i}.ffn_norm.weight",
            "up_proj": "blk.{i}.ffn_up.weight",
            "down_proj": "blk.{i}.ffn_down.weight",
            "output_norm": "output_norm.weight",
            "lm_head": "output.weight",
        },
        default_tie_word_embeddings=True,
        default_bias=True,
        default_norm_eps=1e-5,
    ),
    "arcee": ClassicFamilySpec(
        model_type="arcee",
        title="Arcee",
        hf_architecture="ArceeForCausalLM",
        gguf_arch="arcee",
        pos_encoding="rope",
        activation="relu2",
        norm_kind="rmsnorm",
        layer_prefix="model.layers.{i}.",
        hf_tensors=_llama_hf_map(),
        gguf_tensors=_llama_gguf_map(),
        default_tie_word_embeddings=False,
        default_bias=False,
        default_norm_eps=1e-5,
    ),
    "apertus": ClassicFamilySpec(
        model_type="apertus",
        title="Apertus",
        hf_architecture="ApertusForCausalLM",
        gguf_arch="apertus",
        pos_encoding="rope",
        activation="xielu",
        norm_kind="rmsnorm",
        layer_prefix="model.layers.{i}.",
        hf_tensors={
            **_llama_hf_map(),
            "q_norm": "model.layers.{i}.self_attn.q_norm.weight",
            "k_norm": "model.layers.{i}.self_attn.k_norm.weight",
        },
        gguf_tensors={
            **_llama_gguf_map(),
            "q_norm": "blk.{i}.attn_q_norm.weight",
            "k_norm": "blk.{i}.attn_k_norm.weight",
        },
        default_tie_word_embeddings=False,
        default_bias=False,
        default_norm_eps=1e-5,
    ),
    "dbrx": ClassicFamilySpec(
        model_type="dbrx",
        title="DBRX",
        hf_architecture="DbrxForCausalLM",
        gguf_arch="dbrx",
        pos_encoding="rope",
        activation="silu",
        norm_kind="layernorm",
        layer_prefix="transformer.blocks.{i}.",
        hf_tensors={
            "embed_tokens": "transformer.wte.weight",
            "attn_norm": "transformer.blocks.{i}.norm_attn_norm.norm_1.weight",
            "qkv_proj": "transformer.blocks.{i}.norm_attn_norm.attn.Wqkv.weight",
            "o_proj": "transformer.blocks.{i}.norm_attn_norm.attn.out_proj.weight",
            "ffn_norm": "transformer.blocks.{i}.norm_attn_norm.norm_2.weight",
            "router": "transformer.blocks.{i}.ffn.router.layer.weight",
            "experts_v1": "transformer.blocks.{i}.ffn.experts.mlp.v1",
            "experts_w1": "transformer.blocks.{i}.ffn.experts.mlp.w1",
            "experts_w2": "transformer.blocks.{i}.ffn.experts.mlp.w2",
            "output_norm": "transformer.norm_f.weight",
            "lm_head": "lm_head.weight",
        },
        gguf_tensors={
            "embed_tokens": "token_embd.weight",
            "attn_norm": "blk.{i}.attn_norm.weight",
            "qkv_proj": "blk.{i}.attn_qkv.weight",
            "o_proj": "blk.{i}.attn_output.weight",
            "ffn_norm": "blk.{i}.ffn_norm.weight",
            "router": "blk.{i}.ffn_gate_inp.weight",
            "experts_v1": "blk.{i}.ffn_up_exps.weight",
            "experts_w1": "blk.{i}.ffn_gate_exps.weight",
            "experts_w2": "blk.{i}.ffn_down_exps.weight",
            "output_norm": "output_norm.weight",
            "lm_head": "output.weight",
        },
        default_tie_word_embeddings=False,
        default_bias=False,
        default_norm_eps=1e-5,
        uses_moe=True,
    ),
    "arctic": ClassicFamilySpec(
        model_type="arctic",
        title="Arctic",
        hf_architecture="ArcticForCausalLM",
        gguf_arch="arctic",
        pos_encoding="rope",
        activation="silu",
        norm_kind="rmsnorm",
        layer_prefix="model.layers.{i}.",
        hf_tensors={
            **_llama_hf_map(),
            "router": "model.layers.{i}.block_sparse_moe.gate.weight",
            "residual_norm": "model.layers.{i}.residual_layernorm.weight",
            "residual_gate": "model.layers.{i}.residual_mlp.gate_proj.weight",
            "residual_up": "model.layers.{i}.residual_mlp.up_proj.weight",
            "residual_down": "model.layers.{i}.residual_mlp.down_proj.weight",
        },
        gguf_tensors={
            **_llama_gguf_map(),
            "router": "blk.{i}.ffn_gate_inp.weight",
            "experts_gate": "blk.{i}.ffn_gate_exps.weight",
            "experts_up": "blk.{i}.ffn_up_exps.weight",
            "experts_down": "blk.{i}.ffn_down_exps.weight",
        },
        default_tie_word_embeddings=False,
        default_bias=False,
        default_norm_eps=1e-5,
        uses_moe=True,
    ),
}

def _gpt2_rope_sources(d: Any, prefix: str, rotary: int) -> dict[str, tuple[str, tuple[Any, ...] | None]]:
    return {k: v for k, v in gpt2_sources(d, prefix, rotary).items() if k != "positions"}


_GPT2_ROPE_GGUF_NAMES = (
    {k: v for k, v in GPT2.gguf_names[0].items() if k != "position_embd.weight"},
    GPT2.gguf_names[1],
    GPT2.gguf_names[2],
)

GEMMA: Final[Family] = LLAMA._replace(title="Gemma", arch="gemma", gguf="gemma")
FALCON: Final[Family] = LLAMA._replace(
    title="Falcon",
    arch="falcon",
    sources=_gpt2_rope_sources,
    found=GPT2.found,
    prefix=GPT2.prefix,
    gguf="falcon",
    gguf_names=_GPT2_ROPE_GGUF_NAMES,
    gguf_config=GPT2.gguf_config,
    gguf_marks=GPT2.gguf_marks,
)
STARCODER2: Final[Family] = LLAMA._replace(
    title="StarCoder2",
    arch="starcoder2",
    sources=_gpt2_rope_sources,
    found=GPT2.found,
    prefix=GPT2.prefix,
    gguf="starcoder2",
    gguf_names=_GPT2_ROPE_GGUF_NAMES,
    gguf_config=GPT2.gguf_config,
    gguf_marks=GPT2.gguf_marks,
)
BAICHUAN: Final[Family] = LLAMA._replace(title="Baichuan", arch="baichuan", gguf="baichuan")
MPT: Final[Family] = LLAMA._replace(
    title="MPT",
    arch="mpt",
    sources=GPT2.sources,
    found=GPT2.found,
    prefix=GPT2.prefix,
    gguf="mpt",
    gguf_names=GPT2.gguf_names,
    gguf_config=GPT2.gguf_config,
    gguf_marks=GPT2.gguf_marks,
)
BLOOM: Final[Family] = LLAMA._replace(
    title="BLOOM",
    arch="bloom",
    sources=GPT2.sources,
    found=GPT2.found,
    prefix=GPT2.prefix,
    gguf="bloom",
    gguf_names=GPT2.gguf_names,
    gguf_config=GPT2.gguf_config,
    gguf_marks=GPT2.gguf_marks,
)
OPT: Final[Family] = LLAMA._replace(
    title="OPT",
    arch="opt",
    sources=GPT2.sources,
    found=GPT2.found,
    prefix=GPT2.prefix,
    gguf="opt",
    gguf_names=GPT2.gguf_names,
    gguf_config=GPT2.gguf_config,
    gguf_marks=GPT2.gguf_marks,
)
ARCEE: Final[Family] = LLAMA._replace(title="Arcee", arch="arcee", gguf="arcee")
APERTUS: Final[Family] = LLAMA._replace(title="Apertus", arch="apertus", gguf="apertus")
DBRX: Final[Family] = LLAMA._replace(
    title="DBRX",
    arch="dbrx",
    sources=STABLELM.sources,
    found=STABLELM.found,
    gguf="dbrx",
    gguf_names=STABLELM.gguf_names,
    gguf_config=STABLELM.gguf_config,
    gguf_marks=STABLELM.gguf_marks,
)
ARCTIC: Final[Family] = LLAMA._replace(title="Arctic", arch="arctic", gguf="arctic")


def _lookup_first(config: Mapping[str, Any], keys: tuple[str, ...], default: Any = None) -> Any:
    for key in keys:
        if key in config and config[key] is not None:
            return config[key]
    return default


def _require_pos_int(value: Any, name: str, model_type: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        refuse(f"{model_type} requires positive integer {name}, got {value!r}")
    return value


def normalize_classic_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize a classic/code/multilingual HF `config.json` into canonical fields."""
    if not isinstance(config, Mapping):
        raise TypeError(f"config must be a mapping, got {type(config).__name__}")
    model_type = str(config.get("model_type", "")).strip().lower().replace("-", "_")
    if model_type not in CLASSIC_FAMILY_SPECS:
        refuse(f"unknown classic model_type {model_type!r}; expected one of {sorted(CLASSIC_FAMILY_SPECS)}")
    spec = CLASSIC_FAMILY_SPECS[model_type]

    # DBRX nests attention/ffn parameters inside sub-dicts.
    attn_cfg = config.get("attn_config") if isinstance(config.get("attn_config"), Mapping) else {}
    ffn_cfg = config.get("ffn_config") if isinstance(config.get("ffn_config"), Mapping) else {}

    hidden_size = _require_pos_int(
        _lookup_first(config, ("hidden_size", "d_model", "n_embd")),
        "hidden_size",
        model_type,
    )
    n_layers = _require_pos_int(
        _lookup_first(config, ("num_hidden_layers", "n_layers", "n_layer")),
        "num_hidden_layers",
        model_type,
    )
    n_heads = _require_pos_int(
        _lookup_first(config, ("num_attention_heads", "n_heads", "n_head")),
        "num_attention_heads",
        model_type,
    )
    n_kv_raw = _lookup_first(
        config,
        ("num_key_value_heads", "num_kv_heads", "n_head_kv"),
    )
    if n_kv_raw is None and isinstance(attn_cfg, Mapping):
        n_kv_raw = _lookup_first(attn_cfg, ("kv_n_heads", "n_kv_heads"))
    if n_kv_raw is None and config.get("multi_query"):
        n_kv_raw = 1
    n_kv_heads = n_heads if n_kv_raw is None else _require_pos_int(n_kv_raw, "num_key_value_heads", model_type)

    head_dim_raw = _lookup_first(config, ("head_dim",))
    if head_dim_raw is not None:
        head_dim = _require_pos_int(head_dim_raw, "head_dim", model_type)
    else:
        if hidden_size % n_heads != 0:
            refuse(f"{model_type} hidden_size ({hidden_size}) must be divisible by num_attention_heads ({n_heads})")
        head_dim = hidden_size // n_heads

    ffn_raw = _lookup_first(config, ("intermediate_size", "ffn_dim", "d_ff"))
    if ffn_raw is None and isinstance(ffn_cfg, Mapping):
        ffn_raw = _lookup_first(ffn_cfg, ("ffn_hidden_size",))
    if ffn_raw is None and config.get("expansion_ratio") is not None:
        ffn_raw = int(hidden_size * float(config["expansion_ratio"]))
    intermediate_size = (
        4 * hidden_size
        if ffn_raw is None
        else _require_pos_int(ffn_raw, "intermediate_size", model_type)
    )

    max_pos = _lookup_first(config, ("max_position_embeddings", "max_seq_len", "n_positions", "model_max_length"), 2048)
    max_position_embeddings = _require_pos_int(max_pos, "max_position_embeddings", model_type)

    norm_eps = float(
        _lookup_first(
            config,
            ("rms_norm_eps", "layer_norm_epsilon", "layer_norm_eps", "norm_epsilon"),
            spec.default_norm_eps,
        )
    )
    rope_theta = float(_lookup_first(config, ("rope_theta", "rotary_emb_base"), DEFAULT_ROPE_THETA))
    if rope_theta == DEFAULT_ROPE_THETA and isinstance(attn_cfg, Mapping) and attn_cfg.get("rope_theta") is not None:
        rope_theta = float(attn_cfg["rope_theta"])

    hidden_act = str(
        _lookup_first(config, ("hidden_act", "hidden_activation", "activation_function"), spec.activation)
    )
    tie_word_embeddings = bool(config.get("tie_word_embeddings", spec.default_tie_word_embeddings))

    num_experts = _lookup_first(config, ("num_local_experts", "num_experts"))
    if num_experts is None and isinstance(ffn_cfg, Mapping):
        num_experts = ffn_cfg.get("moe_num_experts")
    num_experts_per_tok = _lookup_first(config, ("num_experts_per_tok", "moe_top_k"))
    if num_experts_per_tok is None and isinstance(ffn_cfg, Mapping):
        num_experts_per_tok = ffn_cfg.get("moe_top_k")

    return {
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
        "hidden_act": hidden_act,
        "tie_word_embeddings": tie_word_embeddings,
        "has_bias": bool(_lookup_first(config, ("use_bias", "attention_bias", "bias"), spec.default_bias)),
        "uses_moe": spec.uses_moe,
        "num_experts": int(num_experts) if num_experts is not None else 0,
        "num_experts_per_tok": int(num_experts_per_tok) if num_experts_per_tok is not None else 0,
        "hf_tensors": dict(spec.hf_tensors),
        "gguf_tensors": dict(spec.gguf_tensors),
    }


def classic_tensor_map(model_type: str, layer_idx: int) -> tuple[dict[str, str], dict[str, str]]:
    """Return `(hf_tensors, gguf_tensors)` formatted for layer `layer_idx`."""
    canonical = model_type.strip().lower().replace("-", "_") if isinstance(model_type, str) else model_type
    if canonical not in CLASSIC_FAMILY_SPECS:
        refuse(f"unknown classic model_type {model_type!r}; expected one of {sorted(CLASSIC_FAMILY_SPECS)}")
    model_type = canonical
    if isinstance(layer_idx, bool) or not isinstance(layer_idx, int) or layer_idx < 0:
        raise ValueError(f"layer_idx must be a non-negative integer, got {layer_idx!r}")
    spec = CLASSIC_FAMILY_SPECS[model_type]
    hf = {role: tmpl.format(i=layer_idx) for role, tmpl in spec.hf_tensors.items()}
    gguf = {role: tmpl.format(i=layer_idx) for role, tmpl in spec.gguf_tensors.items()}
    return hf, gguf


__all__ = [
    "APERTUS",
    "ARCEE",
    "ARCTIC",
    "BAICHUAN",
    "BLOOM",
    "CLASSIC_FAMILY_SPECS",
    "ClassicFamilySpec",
    "DBRX",
    "DEFAULT_LAYER_NORM_EPS",
    "DEFAULT_RMS_NORM_EPS",
    "DEFAULT_ROPE_THETA",
    "FALCON",
    "GEMMA",
    "MPT",
    "OPT",
    "STARCODER2",
    "classic_tensor_map",
    "normalize_classic_config",
]
