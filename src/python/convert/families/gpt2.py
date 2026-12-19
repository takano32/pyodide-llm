# A GPT-2 and a GPT-NeoX (T359, from T65 and T72): LayerNorm, a bias after every projection, an FFN of two matrices
# and GELU. A GPT-2 has a learned table of positions and stores its matrices the other way round (Conv1D), q, k and v
# in one; a GPT-NeoX rotates part of each head, holds q, k and v of every head in turn, and may run its two branches
# in parallel.
from __future__ import annotations

import math
from collections.abc import Callable, Container, Mapping
from typing import Any, TypeGuard, cast

from convert.families.family import Family, f32, refuse, rotary_dim

_VALID_GPT2_ACTS: tuple[str, ...] = ("gelu_new", "gelu", "gelu_pytorch_tanh", "gelu_fast")
_VALID_NEOX_ACTS: tuple[str, ...] = ("gelu", "gelu_new", "gelu_fast", "gelu_pytorch_tanh")


def _is_non_negative_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _is_positive_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _is_finite_number(value: object) -> TypeGuard[int | float]:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _require_mapping(value: object, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping, got {type(value).__name__}")
    return cast(Mapping[str, Any], value)


def _require_container(value: object, name: str) -> Container[Any]:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Container):
        raise TypeError(f"{name} must be a non-string container, got {type(value).__name__}")
    return cast(Container[Any], value)


def _layer_norm_eps(config: Mapping[str, Any]) -> float:
    raw = config.get("layer_norm_eps")
    if raw is None:
        raw = config.get("layer_norm_epsilon")
    if raw is None:
        return 1e-5
    if not _is_finite_number(raw) or raw <= 0:
        raise ValueError(f"Invalid LayerNorm epsilon: {raw!r}")
    return float(raw)


def _safe_rotary_dim(config: Mapping[str, Any]) -> int:
    head_dim = config.get("head_dim")
    if head_dim is not None:
        if not _is_positive_int(head_dim):
            raise ValueError(f"Invalid head_dim: {head_dim!r}")
    else:
        hidden = config.get("hidden_size")
        heads = config.get("num_attention_heads")
        if not _is_positive_int(hidden) or not _is_positive_int(heads):
            raise ValueError(
                f"Invalid attention dimensions: hidden_size={hidden!r}, num_attention_heads={heads!r}"
            )
        if hidden // heads <= 0:
            raise ValueError(
                f"Invalid attention dimensions: hidden_size={hidden} < num_attention_heads={heads}"
            )
    pct = config.get("rotary_pct", 1.0)
    if not _is_finite_number(pct) or pct < 0 or pct > 1.0:
        raise ValueError(f"Invalid rotary_pct: {pct!r}")
    return int(rotary_dim(config))


def gpt2_prefix(source: Container[str]) -> str:
    """openai-community/gpt2 publishes its tensors as wte.weight and h.0...., other GPT-2 models put
    transformer. in front of them. Both are the same model."""
    tensors = _require_container(source, "source")
    return "" if "wte.weight" in tensors else "transformer."


def gpt2_sources(d: Any, prefix: str, rotary: int) -> dict[str, tuple[str, tuple[Any, ...] | None]]:
    if not isinstance(cast(object, prefix), str):
        raise TypeError(f"prefix must be a str, got {type(prefix).__name__}")

    def of(name: str, transform: tuple[Any, ...] | None = None) -> tuple[str, tuple[Any, ...] | None]:
        return (prefix + "h.{}." + name, transform)

    return {
        "token_embedding_table": (prefix + "wte.weight", None),
        "positions": (prefix + "wpe.weight", None),
        "rms_att_weight": of("ln_1.weight"),
        "ln_att_bias": of("ln_1.bias"),
        # c_attn holds q, k and v side by side, the other way round (Conv1D)
        "wq": of("attn.c_attn.weight", ("part", 0, 3)),
        "wk": of("attn.c_attn.weight", ("part", 1, 3)),
        "wv": of("attn.c_attn.weight", ("part", 2, 3)),
        "bq": of("attn.c_attn.bias", ("row", 0, 3)),
        "bk": of("attn.c_attn.bias", ("row", 1, 3)),
        "bv": of("attn.c_attn.bias", ("row", 2, 3)),
        "wo": of("attn.c_proj.weight", ("transpose",)),
        "bo": of("attn.c_proj.bias"),
        "rms_ffn_weight": of("ln_2.weight"),
        "ln_ffn_bias": of("ln_2.bias"),
        "w1": of("mlp.c_fc.weight", ("transpose",)),
        "b1": of("mlp.c_fc.bias"),
        "w2": of("mlp.c_proj.weight", ("transpose",)),
        "b2": of("mlp.c_proj.bias"),
        "rms_final_weight": (prefix + "ln_f.weight", None),
        "ln_final_bias": (prefix + "ln_f.bias", None),
        "wcls": ("lm_head.weight", None),
    }


def neox_sources(d: Any, prefix: str, rotary: int) -> dict[str, tuple[str, tuple[Any, ...] | None]]:
    if not isinstance(cast(object, prefix), str):
        raise TypeError(f"prefix must be a str, got {type(prefix).__name__}")
    n_heads = getattr(d, "n_heads", None)
    if not _is_positive_int(n_heads):
        raise ValueError(f"d.n_heads must be a positive integer, got {n_heads!r}")
    if not _is_non_negative_int(rotary):
        raise ValueError(f"rotary must be a non-negative integer, got {rotary!r}")

    def of(name: str, transform: tuple[Any, ...] | None = None) -> tuple[str, tuple[Any, ...] | None]:
        return ("gpt_neox.layers.{}." + name, transform)

    # query_key_value holds q, k and v of every head: only q and k are rotated (rotary of each head, from the config),
    # so only they are interleaved; v is taken as it is
    def fused(what: str, i: int) -> tuple[str, tuple[Any, ...] | None]:
        return of("attention.query_key_value." + what, ("heads", 3, i, n_heads, rotary if i < 2 else 0))

    return {
        "token_embedding_table": ("gpt_neox.embed_in.weight", None),
        "rms_att_weight": of("input_layernorm.weight"),
        "ln_att_bias": of("input_layernorm.bias"),
        "wq": fused("weight", 0),
        "wk": fused("weight", 1),
        "wv": fused("weight", 2),
        "bq": fused("bias", 0),
        "bk": fused("bias", 1),
        "bv": fused("bias", 2),
        "wo": of("attention.dense.weight"),
        "bo": of("attention.dense.bias"),
        "rms_ffn_weight": of("post_attention_layernorm.weight"),
        "ln_ffn_bias": of("post_attention_layernorm.bias"),
        "w1": of("mlp.dense_h_to_4h.weight"),
        "b1": of("mlp.dense_h_to_4h.bias"),
        "w2": of("mlp.dense_4h_to_h.weight"),
        "b2": of("mlp.dense_4h_to_h.bias"),
        "rms_final_weight": ("gpt_neox.final_layer_norm.weight", None),
        "ln_final_bias": ("gpt_neox.final_layer_norm.bias", None),
        "wcls": ("embed_out.weight", None),
    }


def gpt2_names(config: Mapping[str, Any]) -> dict[str, Any]:
    """GPT-2 spells its config.json differently: give it the names the rest of the converter uses."""
    cfg = _require_mapping(config, "config")
    dim = cfg.get("n_embd")
    default_inner = 4 * dim if _is_positive_int(dim) else None
    return {
        **cfg,
        "hidden_size": dim,
        "intermediate_size": cfg.get("n_inner") or default_inner,
        "num_hidden_layers": cfg.get("n_layer"),
        "num_attention_heads": cfg.get("n_head"),
        "max_position_embeddings": cfg.get("n_positions") or cfg.get("n_ctx"),
        "hidden_act": "gelu",
        "tie_word_embeddings": cfg.get("tie_word_embeddings", True),
    }


def neox_names(config: Mapping[str, Any]) -> dict[str, Any]:
    # GPT-NeoX has the Llama names already; only the angles are spelled differently. T589: and a config that says not
    # how much of a head turns turns a quarter, as transformers' GPTNeoXConfig (rotary_dim() reads 1.0 where it is not)
    cfg = _require_mapping(config, "config")
    rope_theta = cfg.get("rotary_emb_base")
    if rope_theta is None:
        rope_theta = cfg.get("rope_theta")
    if rope_theta is None:
        rope_theta = 10000.0
    rotary_pct = cfg.get("rotary_pct")
    if rotary_pct is None:
        rotary_pct = cfg.get("partial_rotary_factor")
    if rotary_pct is None:
        rotary_pct = 0.25
    return {
        **cfg,
        "rope_theta": rope_theta,
        "rotary_pct": rotary_pct,
        "tie_word_embeddings": cfg.get("tie_word_embeddings", False),
    }


def gpt2_check(config: Mapping[str, Any]) -> None:
    # GPT-2 has one kind of everything; only the activation could be something the GELU kernel is not
    # gelu_fast (T126: rinna/japanese-gpt-1b) is gelu_new's tanh approximation written another way
    cfg = _require_mapping(config, "config")
    activation = cfg.get("activation_function", "gelu_new")
    if not isinstance(activation, str) or activation not in _VALID_GPT2_ACTS:
        refuse(f"its activation is {activation}, and only GELU is supported")
    heads = cfg.get("num_attention_heads")
    if not _is_positive_int(heads):
        refuse(f"its num_attention_heads is {heads}, which must be a positive integer")
    kv_heads = cfg.get("num_key_value_heads", heads)
    if isinstance(kv_heads, bool) or kv_heads != heads:
        refuse("it has grouped-query attention, which GPT-2 models do not")


def neox_check(config: Mapping[str, Any]) -> None:
    cfg = _require_mapping(config, "config")
    activation = cfg.get("hidden_act", "gelu")
    if not isinstance(activation, str) or activation not in _VALID_NEOX_ACTS:
        refuse(f"its activation is {activation}, and only GELU is supported")
    heads = cfg.get("num_attention_heads")
    if not _is_positive_int(heads):
        refuse(f"its num_attention_heads is {heads}, which must be a positive integer")
    kv_heads = cfg.get("num_key_value_heads", heads)
    if isinstance(kv_heads, bool) or kv_heads != heads:
        refuse("it has grouped-query attention, which GPT-NeoX models do not")
    try:
        rotated = _safe_rotary_dim(cfg)
    except ValueError as exc:
        refuse(str(exc))
    if rotated < 2:
        refuse("it rotates none of each head")


# ---- their GGUFs (T136's third stage), by the names of their own safetensors (openai-community/gpt2's, without
# "transformer.")
def gpt2_gguf_config(key: Callable[..., Any], tensors: Container[str]) -> dict[str, Any]:
    # config.json's own spelling, which normalize() reads. GPT-2 always shares its classifier with the embedding:
    # llama.cpp writes a copy of it as output.weight, which the conversion leaves unread
    if not callable(key):
        raise TypeError(f"key must be callable, got {type(key).__name__}")
    _require_container(tensors, "tensors")
    return {
        "n_embd": key("embedding_length"),
        "n_inner": key("feed_forward_length"),
        "n_layer": key("block_count"),
        "n_head": key("attention.head_count"),
        "n_positions": key("context_length"),
        "layer_norm_epsilon": key("attention.layer_norm_epsilon"),
        "tie_word_embeddings": True,
    }


def neox_gguf_config(key: Callable[..., Any], tensors: Container[str]) -> dict[str, Any]:
    if not callable(key):
        raise TypeError(f"key must be callable, got {type(key).__name__}")
    tensor_names = _require_container(tensors, "tensors")
    dim, heads = key("embedding_length"), key("attention.head_count")
    raw_freq = key("rope.freq_base", 10000.0)
    if raw_freq is None:
        freq_base = 10000.0
    elif not _is_finite_number(raw_freq) or raw_freq <= 0:
        raise ValueError(f"Invalid GGUF rope.freq_base: {raw_freq!r}")
    else:
        freq_base = float(raw_freq)

    rotary_pct: float | None = None
    if _is_positive_int(dim) and _is_positive_int(heads):
        head_dim = dim // heads
        if head_dim <= 0:
            raise ValueError(f"Invalid GGUF dimensions: embedding_length={dim} < attention.head_count={heads}")
        raw_rotary_count = key("rope.dimension_count", 0)
        if raw_rotary_count is None:
            rotary_count = 0
        elif not _is_non_negative_int(raw_rotary_count):
            raise ValueError(f"Invalid GGUF rope.dimension_count: {raw_rotary_count!r}")
        else:
            rotary_count = raw_rotary_count
        rotary_pct = rotary_count / head_dim

    raw_parallel = key("use_parallel_residual", True)
    parallel = True if raw_parallel is None else bool(raw_parallel)
    return {
        "hidden_size": dim,
        "intermediate_size": key("feed_forward_length"),
        "num_hidden_layers": key("block_count"),
        "num_attention_heads": heads,
        "max_position_embeddings": key("context_length"),
        "rotary_emb_base": freq_base,
        # llama.cpp says the rotated part as a number of values, config.json as a share of the head
        "rotary_pct": rotary_pct,
        "use_parallel_residual": parallel,
        "layer_norm_eps": key("attention.layer_norm_epsilon"),
        "hidden_act": "gelu",
        "tie_word_embeddings": "output.weight" not in tensor_names,
    }


def gpt2_gguf_marks(config: Mapping[str, Any]) -> dict[str, dict[str, bool]]:
    # GPT-2's matrices are Conv1D, (in, out): llama.cpp stores them the other way round, as every other model's. Back
    # to Hugging Face's, so that the plan transposes them once, as it does a safetensors' own
    _require_mapping(config, "config")
    return {f"{name}.weight": {"transposed": True} for name in ("attn_qkv", "attn_output", "ffn_up", "ffn_down")}


def neox_gguf_marks(config: Mapping[str, Any]) -> dict[str, dict[str, int]]:
    # GPT-NeoX's query_key_value holds q, k and v of every head in turn; llama.cpp stores all of q, then k, then v
    # (the matrix and its bias). Back to Hugging Face's order, like the turned q and k of a Llama
    cfg = _require_mapping(config, "config")
    heads = cfg.get("num_attention_heads")
    if not _is_positive_int(heads):
        raise ValueError(f"config['num_attention_heads'] must be a positive integer, got {heads!r}")
    return {f"attn_qkv.{part}": {"split": heads} for part in ("weight", "bias")}


def layer_norm_agrees(own: Mapping[str, Any], config: Mapping[str, Any]) -> list[tuple[str, float, float]]:
    # transformers' default where config.json says none (the engine's LayerNorm takes 1e-5 whatever it says)
    own_cfg = _require_mapping(own, "own")
    other_cfg = _require_mapping(config, "config")
    return [("LayerNorm epsilon", f32(_layer_norm_eps(own_cfg)), f32(_layer_norm_eps(other_cfg)))]


def neox_agrees(own: Mapping[str, Any], config: Mapping[str, Any]) -> list[tuple[str, Any, Any]]:
    # also how much of each head turns and whether the two branches run in parallel, which the options say (no
    # tensor does)
    own_cfg = _require_mapping(own, "own")
    other_cfg = _require_mapping(config, "config")
    return [
        *layer_norm_agrees(own_cfg, other_cfg),
        ("number of rotated values of a head", _safe_rotary_dim(own_cfg), _safe_rotary_dim(other_cfg)),
        ("parallel residual", own_cfg.get("use_parallel_residual", True), other_cfg.get("use_parallel_residual", True)),
    ]


def _neox_options(config: Mapping[str, Any]) -> dict[str, bool]:
    cfg = _require_mapping(config, "config")
    parallel = cfg.get("use_parallel_residual", True)
    return {"parallel_residual": True if parallel is None else bool(parallel)}


GPT2 = Family("GPT-2", "gpt2", gpt2_sources, gpt2_check, after=gpt2_names, prefix=gpt2_prefix,
              gguf="gpt2", gguf_config=gpt2_gguf_config, gguf_marks=gpt2_gguf_marks, agrees=layer_norm_agrees,
              gguf_names=({"token_embd.weight": "wte.weight", "position_embd.weight": "wpe.weight",
                           "output_norm.weight": "ln_f.weight", "output_norm.bias": "ln_f.bias",
                           "output.weight": "lm_head.weight"}, "h.{}.",
                          {"attn_norm": "ln_1", "attn_qkv": "attn.c_attn", "attn_output": "attn.c_proj", "ffn_norm": "ln_2",
                           "ffn_up": "mlp.c_fc", "ffn_down": "mlp.c_proj"}))
NEOX = Family("GPT-NeoX", "neox", neox_sources, neox_check, after=neox_names, classifier="embed_out.weight",
              # GPT-NeoX may run its two branches in parallel: the file does not say
              options=_neox_options,
              gguf="gptneox", gguf_config=neox_gguf_config, gguf_marks=neox_gguf_marks, agrees=neox_agrees,
              gguf_names=({"token_embd.weight": "gpt_neox.embed_in.weight",
                           "output_norm.weight": "gpt_neox.final_layer_norm.weight",
                           "output_norm.bias": "gpt_neox.final_layer_norm.bias", "output.weight": "embed_out.weight"},
                          "gpt_neox.layers.{}.",
                          {"attn_norm": "input_layernorm", "attn_qkv": "attention.query_key_value",
                           "attn_output": "attention.dense", "ffn_norm": "post_attention_layernorm",
                           "ffn_up": "mlp.dense_h_to_4h", "ffn_down": "mlp.dense_4h_to_h"}))
