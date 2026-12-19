# A PLaMo 3 (T649.2 / T1525: Preferred Networks', model_type "plamo3", by the model's own modeling_plamo.py, which
# transformers has no class of): a Gemma 3's layers (a norm in front of the attention and of the FFN and another behind
# each, the norms of the heads of q and k, local layers that attend a window of the last positions and turn by a base of
# their own) with a Llama's SiLU in the gate of the FFN, one key and value head, and yarn in the RoPE of the layers that
# attend all the positions. q, k and v are one matrix, the gate and the up of the FFN another. Every norm multiplies by
# c + weight, and c is not 1 behind the attention (1/5) and the FFN (5^-1.5): what the converter adds to the weight.
from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import Any, Protocol, TypeGuard, cast

from convert.families.family import Family, f32, refuse
from convert.families.llama import gguf_config
from convert.families.local import FULL, SLIDING, local_agrees, local_check, local_options, without_rope

# (what Plamo3Config says where a config.json says nothing)
THETA: float = 150000.0
LOCAL_THETA: float = 10000.0
PATTERN: int = 8
WINDOW: int = 2048
# what each norm adds to its weight (Plamo3DecoderLayer's offsets; the heads' and the last norm's are 1)
BEHIND_ATTENTION: float = 1.0 / 5
BEHIND_FFN: float = 1.0 / 5**1.5
# Plamo3RotaryEmbedding's yarn: the numbers of turns of the two bounds, unrounded
BETA_FAST: float = 32.0
BETA_SLOW: float = 1.0

_ALLOWED_YARN_KEYS: frozenset[str] = frozenset(
    {"type", "factor", "original_max_position_embeddings", "beta_fast", "beta_slow"}
)


class _Plamo3Dimensions(Protocol):
    q_dim: int
    kv_dim: int
    hidden_dim: int
    n_heads: int
    n_kv_heads: int
    vocab_size: int


def _is_pos_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _is_finite_pos_number(value: object) -> TypeGuard[int | float]:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        and float(value) > 0.0
    )


def _require_pos_int(value: object, name: str) -> int:
    if not _is_pos_int(value):
        raise ValueError(f"PLaMo 3 {name} must be a positive integer, got {value!r}")
    return value


def plamo3_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """A PLaMo 3's config.json by the names the rest of the converter reads, as the model's Plamo3Config reads it: the
    kinds of the layers by sliding_window_pattern (every pattern-th layer, counted from 1, a full-attention one), the
    window as window_size, the full-attention layers' base as rope_theta and the others' as rope_local_theta, yarn where
    rope_scaling_factor is not 1 (from initial_context_length positions, the bounds unrounded). The model reads none of
    config.json's layer_types and rope_parameters (its own properties make them of these): nor does this. Twice is
    once: what it writes it reads back as it is."""
    if not isinstance(cast(object, config), Mapping):
        refuse("PLaMo 3 config must be a mapping")
    layers = config.get("num_hidden_layers")
    pattern = config.get("sliding_window_pattern", PATTERN)
    kinds: list[str] | None = (
        [SLIDING if (layer + 1) % pattern else FULL for layer in range(layers)]
        if _is_pos_int(layers) and _is_pos_int(pattern)
        else None
    )
    factor = config.get("rope_scaling_factor", 1)
    if not _is_finite_pos_number(factor):
        refuse(f"its rope_scaling_factor is not a usable positive number: {factor!r}")
    scaling: dict[str, Any] | None = (
        None
        if float(factor) == 1.0
        else {
            "rope_type": "yarn",
            "factor": factor,
            "beta_fast": BETA_FAST,
            "beta_slow": BETA_SLOW,
            "original_max_position_embeddings": config.get("initial_context_length"),
            "truncate": False,
        }
    )
    return {
        **without_rope(config),
        "layer_types": kinds,
        "sliding_window": config.get("window_size", WINDOW),
        **({"rope_scaling": scaling} if scaling else {}),
        "rope_theta": config.get("rope_theta", THETA),
        "rope_local_base_freq": config.get("rope_local_theta", LOCAL_THETA),
        "tie_word_embeddings": config.get("tie_word_embeddings", True),
        "rms_norm_eps": config.get("rms_norm_eps", 1e-6),
        "head_dim": config.get("head_dim", 128),
        "num_key_value_heads": config.get("num_key_value_heads", 4),
    }


def plamo3_check(config: Mapping[str, Any]) -> None:
    """What the model's code computes and the engine has not: an embedding multiplied by the root of the width
    (scale_embedding), weights of another kind than plain matrices (linear_type: its FP8), a config.json that does not
    say its layers."""
    if not isinstance(cast(object, config), Mapping):
        refuse("PLaMo 3 config must be a mapping")
    if config.get("scale_embedding"):
        refuse("it multiplies its embedding by the root of its width")
    if config.get("linear_type", "normal") != "normal":
        refuse(f"its matrices are of the {config['linear_type']} kind, not normal ones")
    if not _is_pos_int(config.get("num_hidden_layers")):
        refuse("its num_hidden_layers is not a positive integer")
    local_check(config)


def padded(vocabulary: int) -> int:
    """the rows of the model's lm_head: its vocabulary rounded up to 16 (Plamo3ForCausalLM), the logits past it cut"""
    vocab = _require_pos_int(vocabulary, "vocabulary")
    return (vocab + 15) // 16 * 16


def plamo3_sources(d: _Plamo3Dimensions, prefix: str, rotary: Any) -> dict[str, tuple[str, Any]]:
    """By the model's names (Plamo3ForCausalLM's: the layers are model.layers.layers). q, k and v are one matrix
    (qkv_proj: q's rows, then k's, then v's), cut; q and k, and the norms of their heads, are turned as a Qwen3's. The
    gate and the up of the FFN are one matrix too (gate_up_proj: the gate's rows, then the up's). Every norm's weight is
    stored around zero: the converter adds what the model adds to it."""
    q_dim = _require_pos_int(getattr(d, "q_dim", None), "q_dim")
    kv_dim = _require_pos_int(getattr(d, "kv_dim", None), "kv_dim")
    ffn = _require_pos_int(getattr(d, "hidden_dim", None), "hidden_dim")
    n_heads = _require_pos_int(getattr(d, "n_heads", None), "n_heads")
    n_kv_heads = _require_pos_int(getattr(d, "n_kv_heads", None), "n_kv_heads")
    vocabulary = _require_pos_int(getattr(d, "vocab_size", None), "vocab_size")

    def _of(name: str, transform: Any = None) -> tuple[str, Any]:
        return ("model.layers.layers.{}." + name + ".weight", transform)

    rows = q_dim + 2 * kv_dim
    keys = q_dim + kv_dim
    head_norm = (("permute", 1), ("one",))
    padded_vocab = padded(vocabulary)
    return {
        "token_embedding_table": ("model.embed_tokens.weight", None),
        "rms_att_weight": _of("pre_mixer_norm", ("one",)),
        "wq": _of("mixer.qkv_proj", (("rows", 0, q_dim, rows), ("permute", n_heads))),
        "wk": _of("mixer.qkv_proj", (("rows", q_dim, keys, rows), ("permute", n_kv_heads))),
        "wv": _of("mixer.qkv_proj", ("rows", keys, rows, rows)),
        "wo": _of("mixer.o_proj"),
        "q_norm": _of("mixer.q_norm", head_norm),
        "k_norm": _of("mixer.k_norm", head_norm),
        "rms_att_post_weight": _of("post_mixer_norm", ("plus", BEHIND_ATTENTION)),
        "rms_ffn_weight": _of("pre_mlp_norm", ("one",)),
        "w1": _of("mlp.gate_up_proj", ("rows", 0, ffn, 2 * ffn)),
        "w2": _of("mlp.down_proj"),
        "w3": _of("mlp.gate_up_proj", ("rows", ffn, 2 * ffn, 2 * ffn)),
        "rms_ffn_post_weight": _of("post_mlp_norm", ("plus", BEHIND_FFN)),
        "rms_final_weight": ("model.norm.weight", ("one",)),
        "wcls": (
            "lm_head.weight",
            None if padded_vocab == vocabulary else ("rows", 0, vocabulary, padded_vocab),
        ),
    }


# ---- a GGUF of a PLaMo 3 (T649.4)
def plamo3_gguf_config(key: Callable[..., Any], tensors: Mapping[str, Any]) -> dict[str, Any]:
    """What llama.cpp says of a PLaMo 3 (conversion/plamo.py's Plamo3Model and src/models/plamo3.cpp at 67107ac3), by
    the flat names of config.json that plamo3_config() reads: the window as attention.sliding_window, every pattern-th
    layer a full-attention one as attention.sliding_window_pattern (a number), the two bases as rope.freq_base and
    rope.freq_base_swa, yarn's factor and original context. llama.cpp writes yarn's bounds as Plamo3Config makes them
    (32 and 1, not truncated); a GGUF that says others, or another kind of scaling, is refused: plamo3_config() would
    make the model's own of it and say nothing."""
    if not callable(key):
        raise TypeError("key must be callable")
    if not isinstance(cast(object, tensors), Mapping):
        raise TypeError("tensors must be a mapping")

    config: dict[str, Any] = gguf_config(key, tensors)
    scaling_raw = config.pop("rope_scaling", None)
    if scaling_raw is not None and not isinstance(scaling_raw, Mapping):
        refuse(f"its GGUF scales its RoPE otherwise than a PLaMo 3: {scaling_raw!r}")
    scaling: dict[str, Any] = dict(cast(Mapping[str, Any], scaling_raw)) if scaling_raw else {}

    if scaling:
        beta_fast_raw = scaling.get("beta_fast", BETA_FAST)
        beta_slow_raw = scaling.get("beta_slow", BETA_SLOW)
        if (
            scaling.get("type") != "yarn"
            or not _is_finite_pos_number(beta_fast_raw)
            or not _is_finite_pos_number(beta_slow_raw)
            or f32(beta_fast_raw) != f32(BETA_FAST)
            or f32(beta_slow_raw) != f32(BETA_SLOW)
            or bool(key("rope.scaling.yarn_truncate", False))
            or set(scaling) - _ALLOWED_YARN_KEYS
        ):
            refuse(f"its GGUF scales its RoPE otherwise than a PLaMo 3: {scaling}")

    raw_local_theta = key("rope.freq_base_swa", LOCAL_THETA)
    if not _is_finite_pos_number(raw_local_theta):
        refuse(f"its GGUF has an unusable rope.freq_base_swa: {raw_local_theta!r}")

    config.update(
        sliding_window_pattern=key("attention.sliding_window_pattern", PATTERN),
        window_size=key("attention.sliding_window", WINDOW),
        rope_local_theta=float(raw_local_theta),
        rope_scaling_factor=scaling.get("factor", 1),
        initial_context_length=scaling.get("original_max_position_embeddings"),
    )
    return config


# T649.4: llama.cpp writes every norm of a PLaMo 3 with what the model adds to it (Plamo3Model.modify_tensors): 1 to
# the norms in front of the attention and the FFN, the heads' and the last one, and 1/5 and 5^-1.5 to the two behind,
# which the plan's own "plus" steps are. The two behind are named without a ".weight" (src/models/plamo3.cpp:
# tn(LLM_TENSOR_ATTN_POST_NORM, i)). q, k and v stay one matrix in Hugging Face's order (attn_qkv: llama.cpp turns a
# PLaMo 3 as NeoX does), and the gate and the up of the FFN one too (ffn_up: its swiglu takes the gate as the first half)
PLAMO3_NORMS: tuple[str, ...] = (
    "output_norm.weight",
    "attn_norm.weight",
    "ffn_norm.weight",
    "attn_q_norm.weight",
    "attn_k_norm.weight",
)


def plamo3_gguf_marks(config: Mapping[str, Any]) -> dict[str, dict[str, str]]:
    if not isinstance(cast(object, config), Mapping):
        raise TypeError("config must be a mapping")
    return {
        **{name: {"done": "one"} for name in PLAMO3_NORMS},
        "post_attention_norm": {"done": "plus"},
        "post_ffw_norm": {"done": "plus"},
    }


def plamo3_agrees(own: Mapping[str, Any], config: Mapping[str, Any]) -> list[Any]:
    if not isinstance(cast(object, own), Mapping) or not isinstance(cast(object, config), Mapping):
        raise TypeError("own and config must be mappings")
    # which layers are local ones, their window and their base, which are no tensor
    return [local_agrees(own, config)]


PLAMO3 = Family(
    "PLaMo 3",
    "plamo3",
    plamo3_sources,
    plamo3_check,
    before=plamo3_config,
    options=local_options,
    free_heads=True,
    scaled=True,
    gguf="plamo3",
    gguf_config=plamo3_gguf_config,
    gguf_marks=plamo3_gguf_marks,
    agrees=plamo3_agrees,
    gguf_names=(
        {
            "token_embd.weight": "model.embed_tokens.weight",
            "output_norm.weight": "model.norm.weight",
            "output.weight": "lm_head.weight",
        },
        "model.layers.layers.{}.",
        {
            "attn_norm": "pre_mixer_norm",
            "attn_qkv": "mixer.qkv_proj",
            "attn_q_norm": "mixer.q_norm",
            "attn_k_norm": "mixer.k_norm",
            "attn_output": "mixer.o_proj",
            "post_attention_norm": "post_mixer_norm.weight",
            "ffn_norm": "pre_mlp_norm",
            "ffn_up": "mlp.gate_up_proj",
            "ffn_down": "mlp.down_proj",
            "post_ffw_norm": "post_mlp_norm.weight",
        },
    ),
)
