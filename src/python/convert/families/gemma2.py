# A Gemma 2 (T612, T1514: Google's, transformers' model_type "gemma2"): a Gemma 3's layers (a norm behind the attention
# and the FFN as well as in front, a GELU in the gate, the embedding multiplied by the root of the width, local layers
# that attend a window of the last positions) without the norms of the heads of q and k, and with what a Gemma 3 has
# not: the attention's scores capped by a tanh (attn_logit_softcapping: cap * tanh(scores / cap)), the logits too
# (final_logit_softcapping), and one local layer of every two (the first, then every other). The local layers turn by
# the same base of RoPE as the others. The scores are divided by the root of query_pre_attn_scalar, where the engine
# divides them by the root of a head's size: the conversion multiplies q by the ratio (the family's scale(), as a
# Granite's, T253): the 2B's is 224 of heads of 256, the 9B's 256, which is 1. llama.cpp divides a 2B's scores by
# 16 all the same (its f_attention_scale), and transformers by the root of 224. The formulas are transformers' (Gemma2Config
# and modeling_gemma2.py at 28034545, the commit engine/layers.py's Gemma 3 is read from) and llama.cpp's (gemma2.cpp).
from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import Any, TypeGuard, cast

from convert.families.family import Family, positive, refuse
from convert.families.gemma3 import GEMMA3, gemma3_prefix, gemma3_sources
from convert.families.llama import gguf_config
from convert.families.local import FULL, SLIDING, local_agrees, local_check, local_options

# (what transformers' Gemma2Config says where a config.json says nothing; llama.cpp's too)
THETA: float = 10000.0
WINDOW: int = 4096
HEAD: int = 256
SCORES_CAP: float = 50.0
LOGITS_CAP: float = 30.0
MAX_LAYERS: int = 4096
# Tanh-approximate GELU spellings that map to engine/layers.py's gelu().
_GELU_TANH_ACTS: tuple[str, ...] = ("gelu_pytorch_tanh", "gelu_new", "gelu_fast")


def _require_mapping(config: Any, label: str = "config.json") -> Mapping[str, Any]:
    if not isinstance(config, Mapping):
        refuse(f"its {label} is not a mapping")
    return cast(Mapping[str, Any], config)


def _is_non_bool_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _cap(config: Mapping[str, Any], key: str) -> Any:
    return config.get(key) or None


def gemma2_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """T612: a Gemma 2's config.json by the names the rest of the converter reads, as transformers' Gemma2Config reads it:
    the kinds of the layers listed (layer_types, or one of every two, from the first, a sliding-attention one, which is
    what a config.json of 2024 leaves unsaid), and what it takes where nothing is said. Its RoPE is one model's
    (normalize() reads a rope_parameters after this). Twice is once."""
    cfg = _require_mapping(config)
    layers, kinds = cfg.get("num_hidden_layers"), cfg.get("layer_types")
    if kinds is None and _is_non_bool_int(layers):
        if layers > MAX_LAYERS:
            refuse(f"its config.json has too many layers ({layers})")
        if layers >= 0:
            kinds = [SLIDING if (layer + 1) % 2 else FULL for layer in range(layers)]
    raw_head = cfg.get("head_dim")
    size: Any = HEAD if raw_head is None else raw_head
    return {
        **cfg,
        "layer_types": kinds,
        "sliding_window": cfg.get("sliding_window", WINDOW),
        "tie_word_embeddings": cfg.get("tie_word_embeddings", True),
        "rms_norm_eps": cfg.get("rms_norm_eps", 1e-6),
        "head_dim": size,
        "query_pre_attn_scalar": cfg.get("query_pre_attn_scalar", HEAD),
        "attn_logit_softcapping": cfg.get("attn_logit_softcapping", SCORES_CAP),
        "final_logit_softcapping": cfg.get("final_logit_softcapping", LOGITS_CAP),
    }


def gemma2_after(config: Mapping[str, Any]) -> dict[str, Any]:
    """the local layers turn by the one base (local.py reads it as rope_local_base_freq)"""
    cfg = _require_mapping(config)
    return {**cfg, "rope_local_base_freq": cfg.get("rope_theta", THETA)}


def gemma2_check(config: Mapping[str, Any]) -> None:
    """T612: what transformers' Gemma2 computes and the engine has not (another activation, biases), caps that are no
    numbers, a scale of the scores that is none, and a config.json that does not say its layers."""
    cfg = _require_mapping(config)
    if "hidden_activation" in cfg:
        activation = cfg["hidden_activation"]
    elif "hidden_act" in cfg:
        activation = cfg["hidden_act"]
    else:
        activation = "gelu_pytorch_tanh"
    if not isinstance(activation, str) or activation not in _GELU_TANH_ACTS:
        refuse(f"its activation is {activation}, not gelu_pytorch_tanh")
    for bias_key in ("attention_bias", "mlp_bias"):
        bias = cfg.get(bias_key)
        if bias is not None and (not isinstance(bias, bool) or bias):
            refuse("its layers have biases")
    head_dim = cfg.get("head_dim")
    if head_dim is not None and (not _is_non_bool_int(head_dim) or head_dim <= 0):
        refuse("its config.json has no usable head_dim")
    rms_norm_eps = cfg.get("rms_norm_eps")
    if rms_norm_eps is not None and not positive(rms_norm_eps):
        refuse("its config.json has no usable rms_norm_eps")
    for key in ("attn_logit_softcapping", "final_logit_softcapping"):
        if cfg.get(key) is not None and not positive(cfg[key]):
            refuse(f"its config.json has no usable {key}")
    if not positive(cfg.get("query_pre_attn_scalar")):
        refuse("its config.json has no usable query_pre_attn_scalar")
    local_check(cfg)


def gemma2_scale(config: Mapping[str, Any]) -> float:
    """what q is multiplied by: the engine divides the scores by the root of a head's size, the model by the root of
    query_pre_attn_scalar (no norm of q's heads to undo it, no bias of q): 1 where the two are one (what Gemma2Config
    takes for either where config.json says nothing)"""
    cfg = _require_mapping(config)
    raw_head = cfg.get("head_dim")
    head: Any = HEAD if raw_head is None else raw_head
    if not positive(head):
        refuse("its config.json has no usable head_dim")
    raw_scalar = cfg.get("query_pre_attn_scalar", HEAD)
    if not positive(raw_scalar):
        refuse("its config.json has no usable query_pre_attn_scalar")
    scale = math.sqrt(float(head) / float(raw_scalar))
    if not math.isfinite(scale) or scale <= 0:
        refuse("its config.json has no usable attention scale")
    return scale


def gemma2_options(config: Mapping[str, Any]) -> dict[str, object]:
    """What the file cannot say: the local layers (a Gemma 3's), and the caps of the scores and of the logits."""
    cfg = _require_mapping(config)
    said: dict[str, object] = dict(local_options(cfg))
    final_cap = cfg.get("final_logit_softcapping")
    if final_cap is not None:
        if not positive(final_cap):
            refuse("its config.json has no usable final_logit_softcapping")
        said["softcap"] = float(final_cap)
    attn_cap = cfg.get("attn_logit_softcapping")
    if attn_cap is not None:
        if not positive(attn_cap):
            refuse("its config.json has no usable attn_logit_softcapping")
        said["score_softcap"] = float(attn_cap)
    return said


def gemma2_sources(d: Any, prefix: str, rotary: int) -> dict[str, Any]:
    """A Gemma 3's names (convert/families/gemma3.py: every norm's 1, q and k turned, the root of the width in the table
    and out of the last norm), without the norms of the heads."""
    if not isinstance(cast(object, prefix), str):
        refuse("its tensor prefix is not a string")
    if not _is_non_bool_int(rotary) or rotary < 0:
        refuse("its rotary dimension is not a non-negative integer")
    sources: dict[str, Any] = gemma3_sources(d, prefix, rotary)
    sources.pop("q_norm", None)
    sources.pop("k_norm", None)
    return sources


# ---- a GGUF of a Gemma 2
def gemma2_gguf_config(key: Callable[..., Any], tensors: Any) -> dict[str, Any]:
    """T612: what llama.cpp says of a Gemma 2 (convert_hf_to_gguf.py's Gemma2Model and src/llama-model.cpp's
    LLM_ARCH_GEMMA2), by config.json's names: the window as attention.sliding_window (4096 where it says none), one layer
    of every two a sliding-attention one (llama.cpp's set_swa_pattern(2): no key says it), the caps (50 and 30 where it
    says none), the one base of RoPE. llama.cpp divides the scores by the root of a head's size, or of dim / heads in a
    model of 46 layers (the 27B, whose query_pre_attn_scalar is that): what it computes is what this says."""
    if not callable(key):
        refuse("its GGUF metadata reader is not callable")
    config: dict[str, Any] = gguf_config(key, tensors)
    raw_layers = key("block_count")
    layers = 0 if raw_layers is None else raw_layers
    if not _is_non_bool_int(layers) or layers < 0 or layers > MAX_LAYERS:
        refuse(f"its GGUF metadata has no usable block_count ({raw_layers!r})")
    window = key("attention.sliding_window", WINDOW)
    raw_head = config.get("head_dim")
    size: Any = HEAD if raw_head is None else raw_head
    if layers == 46:
        hidden_size = config.get("hidden_size")
        num_heads = config.get("num_attention_heads")
        if (
            not _is_non_bool_int(hidden_size)
            or hidden_size <= 0
            or not _is_non_bool_int(num_heads)
            or num_heads <= 0
        ):
            refuse("its GGUF metadata has no usable hidden_size/num_attention_heads for 46-layer query_pre_attn_scalar")
        scalar: Any = hidden_size // num_heads
    else:
        scalar = size
    config.update(
        layer_types=[SLIDING if layer % 2 == 0 else FULL for layer in range(layers)],
        sliding_window=window,
        rope_local_base_freq=config.get("rope_theta", THETA),
        head_dim=size,
        query_pre_attn_scalar=scalar,
        attn_logit_softcapping=key("attn_logit_softcapping", SCORES_CAP),
        final_logit_softcapping=key("final_logit_softcapping", LOGITS_CAP),
        hidden_activation="gelu_pytorch_tanh",
    )
    config.pop("hidden_act", None)
    return config


# llama.cpp writes a Gemma 2's norms with the 1 added (Gemma2Model.modify_tensors: every tensor whose name ends in
# norm.weight), as a Gemma 3's; q and k in Hugging Face's order, the embedding as it is
GEMMA2_NORMS: tuple[str, ...] = (
    "output_norm.weight",
    "attn_norm.weight",
    "post_attention_norm.weight",
    "ffn_norm.weight",
    "post_ffw_norm.weight",
)


def gemma2_gguf_marks(config: Mapping[str, Any]) -> dict[str, dict[str, str]]:
    _require_mapping(config)
    return {name: {"done": "one"} for name in GEMMA2_NORMS}


def gemma2_agrees(own: Mapping[str, Any], config: Mapping[str, Any]) -> list[tuple[str, Any, Any]]:
    # which layers are local ones, their window and their base, which are no tensor; and the two caps
    own_cfg = _require_mapping(own, "GGUF config")
    ref_cfg = _require_mapping(config)
    return [
        local_agrees(own_cfg, ref_cfg),
        ("cap of the scores", _cap(own_cfg, "attn_logit_softcapping"), _cap(ref_cfg, "attn_logit_softcapping")),
        ("cap of the logits", _cap(own_cfg, "final_logit_softcapping"), _cap(ref_cfg, "final_logit_softcapping")),
    ]


GEMMA3_OUTSIDE, GEMMA3_LAYER, GEMMA3_NAMES = GEMMA3.gguf_names
GEMMA2: Family = Family(
    "Gemma 2",
    "gemma2",
    gemma2_sources,
    gemma2_check,
    before=gemma2_config,
    after=gemma2_after,
    options=gemma2_options,
    scale=gemma2_scale,
    prefix=gemma3_prefix,
    free_heads=True,
    gguf="gemma2",
    gguf_config=gemma2_gguf_config,
    gguf_marks=gemma2_gguf_marks,
    agrees=gemma2_agrees,
    gguf_names=(
        GEMMA3_OUTSIDE,
        GEMMA3_LAYER,
        {ours: theirs for ours, theirs in GEMMA3_NAMES.items() if ours not in ("attn_q_norm", "attn_k_norm")},
    ),
)
