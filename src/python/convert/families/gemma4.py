# convert/families/gemma4.py (T331): Google's Gemma 4, the language model of it (config.json's text_config, model_type
# gemma4_text), as engine/layout.py's "gemma4". The formulas are taken from transformers' modeling_gemma4.py and
# configuration_gemma4.py at 2126f65b (Apache-2.0; no line of them): Gemma4TextAttention, Gemma4TextDecoderLayer,
# Gemma4TextModel, Gemma4ForCausalLM, Gemma4RMSNorm, and modeling_rope_utils.py's proportional RoPE.
#
# A Gemma 3's layers (norms behind the attention and the FFN, norms of the heads of q and k, a gated FFN whose
# activation is a GELU, layers that attend a window of the last positions and turn by a base of their own), but: the
# norms are of their weight (x times w, where a Gemma 3's are of 1 + w); v is normalized head by head too, without a
# weight; the scores are not divided by anything (scaling 1.0); every layer ends by multiplying the stream by a number
# of its own (layer_scalar); the full-attention layers have heads of their own size (global_head_dim) and turn the first
# quarter of each by the angles of the whole head (proportional RoPE); the logits are capped by a tanh.
#
# T330: its last num_kv_shared_layers layers read the keys and values of the last layer before them of their kind in
# place of their own (Gemma4TextAttention's store_full_length_kv and shared_kv_states), and where use_double_wide_mlp
# their FFN is twice as wide. T329: every layer takes an input of its own (Gemma4TextModel.get_per_layer_inputs() and
# project_per_layer_inputs(), Gemma4TextDecoderLayer): a row of a table of every layer, and a projection of the
# embedding's row. The page's forward pass reads that from T329.2 (PAGE_READS_EMBEDDINGS: until then a model with it was
# refused here, where a visitor of ?hf= would have fetched and converted gigabytes of it for nothing; a test may say so
# again).
from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal, cast

import numpy as np
from engine.layers import rope_frequencies
from numpy.typing import NDArray

from convert.families.family import Family, positive, refuse
from convert.families.gemma3 import LOCAL_THETA, THETA
from convert.families.local import (
    FULL,
    SLIDING,
    by_kind,
    local_agrees,
    local_check,
    local_options,
    rope_type,
    scaling_of,
    without_rope,
)

# transformers' Gemma4TextConfig, where config.json says nothing (configuration_gemma4.py)
HEAD, WIDE_HEAD, PROPORTION = 256, 512, 0.25
# (T329: True since the page's forward pass reads the embedding of every layer, T329.2.2)
PAGE_READS_EMBEDDINGS = True


def language_model(config: Mapping[str, Any]) -> dict[str, Any]:
    """config.json of the whole model (gemma4: its language model, and its vision and audio towers): the language
    model's alone, which is one level down. A config without a text_config stays what it is, and is refused by its
    name."""
    text = config.get("text_config")
    return {**cast(dict[str, Any], text), "model_type": "gemma4_text"} if isinstance(text, dict) else dict(config)


def _normalize_bidir_raw(value: Any) -> Any:
    """Idempotently normalize ``use_bidirectional_attention`` while leaving invalid values for ``gemma4_check()``."""
    if value is None or value is False:
        return False
    if value is True:
        return "all"
    return value


def normalize_bidirectional_attention(value: Any) -> Literal[False, "vision", "all"]:
    """Normalize and validate Gemma 4's ``use_bidirectional_attention`` flag (T3134).

    - ``None`` / ``False`` -> ``False`` (causal text attention)
    - ``"vision"`` -> ``"vision"`` (bidirectional image-token spans for VLM paths)
    - ``True`` / ``"all"`` -> ``"all"`` (bidirectional span metadata preserved; causal text backbone)
    Any other value (including integers ``0`` / ``1``) is refused.
    """
    normalized = _normalize_bidir_raw(value)
    if normalized is False:
        return False
    if normalized == "vision":
        return "vision"
    if normalized == "all":
        return "all"
    refuse(f"its use_bidirectional_attention value ({value!r}) is invalid")


def bidirectional_attention_span(config: Mapping[str, Any]) -> dict[str, Any] | None:
    """Return bidirectional attention span metadata for VLM paths, or ``None`` for causal-only text."""
    mode = normalize_bidirectional_attention(gemma4_config(config).get("use_bidirectional_attention"))
    if mode is False:
        return None
    return {"mode": mode, "text_backbone": "causal", "image_tokens": True}


def gemma4_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """A Gemma 4's config.json by the names the rest of the converter reads, as transformers' Gemma4TextConfig reads
    it: the kinds of the layers listed (every sixth a full-attention one where none are, and the last one always), the
    two kinds of RoPE out of rope_parameters (normalize() would read it as one model's, and take the quarter the
    full-attention layers turn for every layer's) as rope_theta and the quarter (rope_proportion) of the full-attention
    layers and rope_local_base_freq of the others, the size of the full-attention layers' heads, and what transformers
    takes where config.json says nothing. A kind of RoPE that is neither the plain one nor the proportional one stays
    as rope_scaling, which check_config() refuses. Twice is once."""
    layers, kinds = config.get("num_hidden_layers"), config.get("layer_types")
    if kinds is None and isinstance(layers, int):
        kinds = [SLIDING if (layer + 1) % 6 else FULL for layer in range(layers)]
    if isinstance(kinds, list) and kinds:
        kinds_list = cast(list[Any], kinds)
        kinds = [*kinds_list[:-1], FULL]  # (transformers makes the last layer a full-attention one, whatever it is said to be)
    of = by_kind(config, {SLIDING: {"rope_type": "default", "rope_theta": LOCAL_THETA},
                          FULL: {"rope_type": "proportional", "partial_rotary_factor": PROPORTION, "rope_theta": THETA}})
    full, sliding = of(FULL) or {}, of(SLIDING) or {}
    scaling = scaling_of(config, of, {FULL: ("default", "proportional")})
    proportion = full.get("partial_rotary_factor", PROPORTION) if rope_type(full) == "proportional" else config.get("rope_proportion", 1.0)
    return {**without_rope(config), "layer_types": kinds, **({"rope_scaling": scaling} if scaling else {}),
            "rope_theta": full.get("rope_theta", config.get("rope_theta", THETA)),
            "rope_local_base_freq": sliding.get("rope_theta", config.get("rope_local_base_freq", LOCAL_THETA)),
            "rope_proportion": proportion,
            "tie_word_embeddings": config.get("tie_word_embeddings", True),
            "rms_norm_eps": config.get("rms_norm_eps", 1e-6), "head_dim": config.get("head_dim") or HEAD,
            "global_head_dim": config.get("global_head_dim") or WIDE_HEAD,
            "hidden_size_per_layer_input": config.get("hidden_size_per_layer_input", 256),
            "num_kv_shared_layers": config.get("num_kv_shared_layers") or 0,
            "use_double_wide_mlp": bool(config.get("use_double_wide_mlp")),
            "use_bidirectional_attention": _normalize_bidir_raw(config.get("use_bidirectional_attention"))}


def full_layers(config: Mapping[str, Any]) -> list[int]:
    config = gemma4_config(config)  # (what transformers takes where config.json says nothing: twice is once)
    return [layer for layer, kind in enumerate(config["layer_types"]) if kind == FULL]


def wide(config: Mapping[str, Any]) -> dict[str, Any] | None:
    """FORM's "wide": the full-attention layers, where their heads are of another size, have another number of
    key-value heads (T332: num_global_key_value_heads), or share k as v (T332: attention_k_eq_v)."""
    layers, config = full_layers(config), gemma4_config(config)
    if not layers:
        return None
    global_kv = config.get("num_global_key_value_heads")
    diff_kv = global_kv is not None and global_kv != config["num_key_value_heads"]
    k_eq_v = bool(config.get("attention_k_eq_v"))
    if config["global_head_dim"] == config["head_dim"] and not diff_kv and not k_eq_v:
        return None
    said: dict[str, Any] = {"layers": layers, "head_dim": config["global_head_dim"]}
    if diff_kv:
        if global_kv is None:
            raise RuntimeError("global_kv must not be None when diff_kv is True")
        said["kv_heads"] = int(global_kv)
    if k_eq_v:
        said["k_eq_v"] = True
    return said


def shared_layers(config: Mapping[str, Any]) -> list[int]:
    """The last num_kv_shared_layers layers, which read the keys and values of a layer before them (T330)."""
    config = gemma4_config(config)
    layers = config["num_hidden_layers"]
    return list(range(layers - config["num_kv_shared_layers"], layers)) if config["num_kv_shared_layers"] else []


def shared(config: Mapping[str, Any]) -> dict[str, Any] | None:
    """T330: FORM's "kv_shared": the layers that read another's keys and values, and the one each reads, the last layer of
    its kind (layer_types) before the first of them. None for a model without any."""
    config = gemma4_config(config)
    layers = shared_layers(config)
    if not layers:
        return None
    before = config["layer_types"][:layers[0]]
    def last(kind: Any) -> int | None:
        return max((layer for layer, other in enumerate(before) if other == kind), default=None)
    return {"layers": layers, "from": [last(config["layer_types"][layer]) for layer in layers]}


def per_layer(config: Mapping[str, Any]) -> int:
    """T329: FORM's "per_layer", the width of every layer's input of its own (0: none)."""
    return int(gemma4_config(config)["hidden_size_per_layer_input"] or 0)


def double(config: Mapping[str, Any]) -> list[int] | None:
    """FORM's "double": the layers whose FFN is twice as wide, the ones that read another's keys and values where the
    config says use_double_wide_mlp (Gemma4TextMLP)."""
    return (shared_layers(config) or None) if gemma4_config(config)["use_double_wide_mlp"] else None


def rotary(config: Mapping[str, Any]) -> int:
    """How many values of a full-attention layer's head RoPE turns (an even number): its quarter, of its own size."""
    config = gemma4_config(config)
    size = config["global_head_dim"] if full_layers(config) else config["head_dim"]
    return int(float(config["rope_proportion"]) * size) // 2 * 2


def gemma4_options(config: Mapping[str, Any]) -> dict[str, Any]:
    """What the file cannot say: the local layers (as a Gemma 3's), how much of a full-attention layer's head RoPE turns,
    and the cap of the logits."""
    config = gemma4_config(config)
    said: dict[str, Any] = {"rotary": rotary(config), **local_options(config)}
    if config.get("final_logit_softcapping"):
        said["softcap"] = float(config["final_logit_softcapping"])
    return said


def gemma4_check(config: Mapping[str, Any]) -> None:
    """What transformers' Gemma 4 computes and the engine has not, and a config.json that does not say its layers."""
    if config.get("hidden_activation", "gelu_pytorch_tanh") != "gelu_pytorch_tanh":
        refuse(f"its activation is {config['hidden_activation']}, not gelu_pytorch_tanh")
    if config.get("attention_bias"):
        refuse("its layers have biases")
    # T3134: allow causal text-backbone extraction while preserving bidirectional span metadata for VLM paths.
    normalize_bidirectional_attention(config.get("use_bidirectional_attention"))
    # T3130: generalized validation replaces hardcoded E2B/E4B-only refusals with general shape/consistency checks.
    if config.get("enable_moe_block"):
        num_experts = config.get("num_experts")
        if num_experts is not None and (
            not isinstance(num_experts, int) or isinstance(num_experts, bool) or num_experts <= 0
        ):
            refuse("its MoE configuration is inconsistent")
        top_k = config.get("top_k_experts")
        if top_k is not None and (
            not isinstance(top_k, int)
            or isinstance(top_k, bool)
            or top_k <= 0
            or (num_experts is not None and top_k > num_experts)
        ):
            refuse("its MoE configuration is inconsistent")
        moe_inter = config.get("moe_intermediate_size")
        if moe_inter is not None and (
            not isinstance(moe_inter, int) or isinstance(moe_inter, bool) or moe_inter <= 0
        ):
            refuse("its MoE configuration is inconsistent")
    global_kv = config.get("num_global_key_value_heads")
    if global_kv is not None and (not isinstance(global_kv, int) or isinstance(global_kv, bool) or global_kv <= 0
                                  or config["num_attention_heads"] % global_kv):
        refuse("its attention heads do not divide the hidden size the way llama2.c expects")
    def _check_prop(c: Mapping[str, Any]) -> bool:
        return bool(positive(c.get("rope_proportion")) and c["rope_proportion"] <= 1 and rotary(c) >= 2)
    local_check(config, _check_prop)
    head_size, wide_size = config["head_dim"], config["global_head_dim"]
    for dim in (head_size, wide_size):
        if not isinstance(dim, int) or isinstance(dim, bool) or dim <= 0 or dim % 2:
            refuse("its attention heads do not divide the hidden size the way llama2.c expects")
    layers, full, said = config["num_hidden_layers"], full_layers(config), shared(config)
    kv_shared = config["num_kv_shared_layers"]
    if (not isinstance(kv_shared, int) or isinstance(kv_shared, bool)
            or not 0 <= kv_shared < layers or (said and None in said["from"])):
        refuse("its layers read the keys and values of layers it has not")
    # (a stack of one layer is read as no stack: the converter has no file of it, as no LFM2 of one such layer; T330:
    # the layers that compute their keys and values are stacks of each size too)
    kept = [layer for layer in range(layers) if not said or layer not in said["layers"]]
    if wide(config) and 1 in (len(full), layers - len(full), len(set(full) & set(kept)), len(set(kept) - set(full))):
        refuse("it has fewer than two layers of each size of its heads")
    doubled = double(config)
    if doubled and 1 in (len(doubled), layers - len(doubled)):
        refuse("it has fewer than two layers of each width of its FFN")
    ple = config["hidden_size_per_layer_input"]
    if not isinstance(ple, int) or isinstance(ple, bool) or ple < 0:
        refuse("it has an embedding for every layer")
    if ple and (not PAGE_READS_EMBEDDINGS or config.get(
            "vocab_size_per_layer_input", config["vocab_size"]) != config["vocab_size"]):
        refuse("it has an embedding for every layer")


def gemma4_sources(d: Any, prefix: str, rotary: Any) -> dict[str, tuple[str, Any]]:
    """By transformers' names of a Gemma4ForCausalLM (prefix "model.") or of the whole model ("model.language_model.").
    q and k, and the norms of their heads, are turned as a Qwen3's (heads of their own size in the wide layers).
    The model multiplies the embedding's row by sqrt(dim), which goes into the table, and out of the last norm where the
    table is the classifier too (as a Gemma 3's: families/gemma3.py). It does not divide the scores by the root of a
    head's size, which the engine does: that root goes into the weight of the norm of q's heads, which q is multiplied
    by last before RoPE, a rotation (and 16 of a head of 256 multiplies exactly)."""
    scale = math.sqrt(d.dim)
    def of(name: str, transform: Any = None) -> tuple[str, Any]:
        return (prefix + "layers.{}." + name + ".weight", transform)
    sources: dict[str, tuple[str, Any]] = {"token_embedding_table": (prefix + "embed_tokens.weight", ("scale", scale)),
               "rms_att_weight": of("input_layernorm"),
               "rms_att_post_weight": of("post_attention_layernorm"), "rms_ffn_weight": of("pre_feedforward_layernorm"),
               "rms_ffn_post_weight": of("post_feedforward_layernorm"),
               "layer_scale": (prefix + "layers.{}.layer_scalar", None),
               "rms_final_weight": (prefix + "norm.weight", ("scale", 1.0 / scale) if d.shared else None),
               "wcls": ("lm_head.weight", None),
               # T329: the table's row is multiplied by sqrt(P) and the sum of it and the normalized projection by
               # 1 / sqrt(2): into the table and the norm's weight. The projection of the embedding's row (sqrt(dim)
               # times it, as the table has it) is multiplied by 1 / sqrt(dim) before its norm, whose epsilon would
               # not let a scale through: into the matrix
               "per_layer_table": (prefix + "embed_tokens_per_layer.weight", ("scale", math.sqrt(d.per_layer / 2))),
               "per_layer_projection": (prefix + "per_layer_model_projection.weight", ("scale", 1.0 / scale)),
               "per_layer_norm": (prefix + "per_layer_projection_norm.weight", ("scale", math.sqrt(0.5))),
               "ple_gate": of("per_layer_input_gate"), "ple_proj": of("per_layer_projection"),
               "ple_post": of("post_per_layer_input_norm")}
    for suffix, size, kv_heads in (("", d.head_size, d.n_kv_heads),
                                   ("_wide", d.wide_head or d.head_size, d.wide_kv_heads)):
        head = ("permute", 1, size)
        k_eq_v = bool(suffix and d.wide and d.wide.get("k_eq_v"))
        sources.update({"wq" + suffix: of("self_attn.q_proj", ("permute", d.n_heads, size)),
                        "wk" + suffix: of("self_attn.k_proj", ("permute", kv_heads, size)),
                        "wv" + suffix: of("self_attn.k_proj" if k_eq_v else "self_attn.v_proj"),
                        "wo" + suffix: of("self_attn.o_proj"),
                        "q_norm" + suffix: of("self_attn.q_norm", (head, ("scale", math.sqrt(size)))),
                        "k_norm" + suffix: of("self_attn.k_norm", head)})
    for suffix in ("", "_double"):
        sources.update({"w1" + suffix: of("mlp.gate_proj"), "w2" + suffix: of("mlp.down_proj"),
                        "w3" + suffix: of("mlp.up_proj")})
    return sources


def gemma4_table(config: Mapping[str, Any], header: Sequence[int], which: int) -> NDArray[Any]:
    """The cos (which 0) or sin (1) RoPE table of a float32 or float16 file: of the full-attention layers, whose heads
    are the wide ones where there are such, the first rotary values of a head by the angles of its whole width (the
    rest of the table, which is never read, 0)."""
    size, seq_len = config["global_head_dim"] if full_layers(config) else config["head_dim"], header[6]
    angles = np.arange(seq_len, dtype=np.float64)[:, None] * rope_frequencies(size, config["rope_theta"])[:rotary(config) // 2]
    table = np.zeros((seq_len, size // 2), dtype=np.float64)
    table[:, :rotary(config) // 2] = (np.cos if which == 0 else np.sin)(angles)
    return table


def gemma4_prefix(source: Any) -> str:
    """"model.language_model." (the whole model's checkpoint) or "model." (the language model saved alone)."""
    return "model.language_model." if "model.language_model.embed_tokens.weight" in source else "model."


# ---- a GGUF of a Gemma 4 (T529)
# What llama.cpp writes of one (conversion/gemma.py's Gemma4Model, gguf-py's constants.py and tensor_mapping.py, and
# src/models/gemma4.cpp, at b76b1337; MIT, no line of them): every tensor as Hugging Face has it (its norm_shift is 0:
# a Gemma 4's norms are of their weight, and nothing is folded: the scales of the embeddings and of the projection are
# multiplied at run time), the last norm and the embeddings' outside the layers, and one table of its own besides,
# rope_freqs: a divisor of each pair's angle, 1 for the pairs the full-attention layers turn and 1e30 for the others
# (ggml turns the first pairs of a head only, so the proportional RoPE is written as pairs that never turn).
def gemma4_gguf_config(key: Callable[..., Any], tensors: Mapping[str, Any]) -> dict[str, Any]:
    """config.json of a Gemma 4's language model (by the names gemma4_config() reads) as llama.cpp's metadata says it:
    a Gemma 3's (the layers' kinds as attention.sliding_window_pattern, the window, the two bases, the cap), and the
    size of the full-attention layers' heads as attention.key_length (the others' as key_length_swa), the FFN as a
    width a layer (twice the first in the layers that read another's keys and values, where use_double_wide_mlp), how
    many layers read another's (attention.shared_kv_layers) and the width of every layer's own input
    (embedding_length_per_layer_input). How much of a full-attention layer's head turns it says by the rope_freqs table
    alone (rope.dimension_count is the whole head), which streams past after gigabytes of the file: transformers'
    quarter is taken here, and gemma4_rope_freqs() holds the table to the config.json's as it passes (the original's,
    where there is one)."""
    from convert.families.gemma3 import gemma3_gguf_config

    config = gemma3_gguf_config(key, tensors)
    widths = key("feed_forward_length")
    widths_list: list[Any] = cast(list[Any], widths) if isinstance(widths, list) else [widths]
    config.update(intermediate_size=widths_list[0], use_double_wide_mlp=any(width != widths_list[0] for width in widths_list),
                  head_dim=key("attention.key_length_swa", key("attention.key_length")),
                  global_head_dim=key("attention.key_length"), num_kv_shared_layers=key("attention.shared_kv_layers", 0),
                  hidden_size_per_layer_input=key("embedding_length_per_layer_input", 0),
                  vocab_size_per_layer_input=tensors["per_layer_token_embd.weight"]["shape"][0]
                  if "per_layer_token_embd.weight" in tensors else None,
                  # (transformers' quarter; the table says the GGUF's, and is held to the config.json's as it passes)
                  rope_proportion=PROPORTION)
    if config["vocab_size_per_layer_input"] is None:
        del config["vocab_size_per_layer_input"]
    config.update(gemma4_gguf_heads(key("attention.head_count_kv", config["num_attention_heads"]),
                                    config["layer_types"], tensors))
    return config


def gemma4_gguf_heads(counts: Any, kinds: Sequence[Any], tensors: Mapping[str, Any]) -> dict[str, Any]:
    """T694: the key-value heads by config.json's names, where llama.cpp says them a layer each (attention.head_count_kv
    a list, as of a Gemma 4 31B: 16 in the sliding layers, 4 in the full-attention ones, and those without a v of their
    own): num_key_value_heads of the sliding layers, and as transformers' Gemma4TextConfig says them, the full-attention
    layers' as num_global_key_value_heads where they differ and attention_k_eq_v where they have no attn_v, which
    gemma4_check() refuses by its words as it refuses the original's. A list that is not one number a kind stays a list,
    which check_config() refuses."""
    if not isinstance(counts, list):
        return {"num_key_value_heads": counts}
    counts_list: list[Any] = cast(list[Any], counts)
    def of(kind: Any) -> list[Any]:
        return sorted({count for count, other in zip(counts_list, kinds, strict=False) if other == kind})
    sliding, full = of(SLIDING), of(FULL)
    if len(counts_list) != len(kinds) or len(sliding) > 1 or len(full) > 1 or not (sliding or full):
        return {"num_key_value_heads": counts_list}
    said: dict[str, Any] = {"num_key_value_heads": (sliding or full)[0]}
    if sliding and full and full != sliding:
        said["num_global_key_value_heads"] = full[0]
    layers = [layer for layer, kind in enumerate(kinds) if kind == FULL]
    if any(f"blk.{layer}.attn_k.weight" in tensors and f"blk.{layer}.attn_v.weight" not in tensors for layer in layers):
        said["attention_k_eq_v"] = True
    return said


def gemma4_rope_freqs(config: Mapping[str, Any]) -> NDArray[Any]:
    """What llama.cpp writes as a Gemma 4's rope_freqs table: of the full-attention layers' heads, 1 for each pair
    their RoPE turns and 1e30 for each it does not (Gemma4Model.generate_extra_tensors())."""
    config = gemma4_config(config)
    size = config["global_head_dim"] if full_layers(config) else config["head_dim"]
    turned = rotary(config) // 2
    return np.array([1.0] * turned + [1e30] * (size // 2 - turned))


def gemma4_agrees(own: Mapping[str, Any], config: Mapping[str, Any]) -> list[tuple[str, Any, Any]]:
    """What a GGUF and the original's config.json must agree on that no tensor shows: the local layers (a Gemma 3's),
    the cap of the logits and which layers read another's keys and values (theirs are in the file all the same).
    (The sizes of the wide heads, of the FFNs and of every layer's own input are the tensors' shapes; how much of a
    head turns is the rope_freqs table's.)"""
    own, config = gemma4_config(own), gemma4_config(config)
    return [local_agrees(own, config),
            ("cap of the logits", own.get("final_logit_softcapping") or None, config.get("final_logit_softcapping") or None),
            ("layers that read another's keys and values", shared(own), shared(config))]


GEMMA4 = Family("Gemma 4", "gemma4", gemma4_sources, gemma4_check, before=gemma4_config, options=gemma4_options,
                form={"wide": wide, "double": double, "kv_shared": shared, "per_layer": per_layer}, prefix=gemma4_prefix, table=gemma4_table,
                free_heads=True,
                gguf="gemma4", gguf_config=gemma4_gguf_config, agrees=gemma4_agrees, gguf_rope_freqs=gemma4_rope_freqs,
                # llama.cpp's names by transformers' of the language model saved alone ("model."; the whole model's
                # "model.language_model." is the safetensors', not the GGUF's): a Gemma 3's, the embeddings of every
                # layer, and the number a layer ends with, whose name llama.cpp changes whole
                gguf_names=({"token_embd.weight": "model.embed_tokens.weight", "output_norm.weight": "model.norm.weight",
                             "output.weight": "lm_head.weight",
                             "per_layer_token_embd.weight": "model.embed_tokens_per_layer.weight",
                             "per_layer_model_proj.weight": "model.per_layer_model_projection.weight",
                             "per_layer_proj_norm.weight": "model.per_layer_projection_norm.weight"},
                            "model.layers.{}.",
                            {"attn_norm": "input_layernorm", "post_attention_norm": "post_attention_layernorm",
                             "ffn_norm": "pre_feedforward_layernorm", "post_ffw_norm": "post_feedforward_layernorm",
                             "attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj",
                             "attn_output": "self_attn.o_proj", "attn_q_norm": "self_attn.q_norm",
                             "attn_k_norm": "self_attn.k_norm", "ffn_gate": "mlp.gate_proj", "ffn_up": "mlp.up_proj",
                             "ffn_down": "mlp.down_proj", "inp_gate": "per_layer_input_gate",
                             "proj": "per_layer_projection", "post_norm": "post_per_layer_input_norm",
                             "layer_output_scale.weight": "layer_scalar"}))
# config.json of the whole model as it is published (gemma4: the language model and its towers of sight and sound): its
# text_config is the Gemma 4 above. (Its GGUF says gemma4 too, and is the one above's: the converter's model_type of it
# is gemma4_text)
def _gemma4_whole_before(config: Mapping[str, Any]) -> dict[str, Any]:
    return gemma4_config(language_model(config))


GEMMA4_WHOLE = GEMMA4._replace(renamed=True, before=_gemma4_whole_before, gguf=None)


# T945.1.3: Gemma 4 Audio Tower config extraction and weight conversion helpers.
AUDIO_TOWER_PREFIXES = (
    "model.audio_tower.",
    "audio_tower.",
    "model.embed_audio.",
    "embed_audio.",
    "model.audio_projector.",
    "audio_projector.",
)

AUDIO_TOWER_CANONICAL_MAP = {
    "input_proj.weight": (
        "model.audio_tower.input_proj.weight",
        "audio_tower.input_proj.weight",
        "model.audio_tower.subsample_conv_projection.input_proj.weight",
    ),
    "input_proj.bias": (
        "model.audio_tower.input_proj.bias",
        "audio_tower.input_proj.bias",
        "model.audio_tower.subsample_conv_projection.input_proj.bias",
    ),
    "norm.weight": (
        "model.audio_tower.norm.weight",
        "audio_tower.norm.weight",
        "model.audio_tower.output_norm.weight",
    ),
    "audio_projector.weight": (
        "model.embed_audio.embedding_projection.weight",
        "model.audio_projector.weight",
        "audio_projector.weight",
    ),
    "audio_projector.bias": (
        "model.embed_audio.embedding_projection.bias",
        "model.audio_projector.bias",
        "audio_projector.bias",
    ),
}


def gemma4_audio_config(config: Mapping[str, Any]) -> dict[str, Any] | None:
    """Extract normalized Audio Tower metadata from a whole-model Gemma 4 config.json.

    Returns ``None`` if the config has no ``audio_config`` section.
    """
    raw_audio = config.get("audio_config")
    if not isinstance(raw_audio, dict):
        return None
    audio: dict[str, Any] = cast(dict[str, Any], raw_audio)
    raw_text = config.get("text_config")
    text: Mapping[str, Any] = cast(dict[str, Any], raw_text) if isinstance(raw_text, dict) else config
    return {
        "model_type": audio.get("model_type", "gemma4_audio"),
        "sample_rate": int(audio.get("sample_rate", 16_000)),
        "n_mels": int(audio.get("num_mel_bins", audio.get("n_mels", audio.get("input_feat_size", 128)))),
        "n_fft": int(audio.get("n_fft", 400)),
        "hop_length": int(audio.get("hop_length", 160)),
        "hidden_size": int(audio.get("hidden_size", 1024)),
        "num_hidden_layers": int(audio.get("num_hidden_layers", 12)),
        "subsampling_factor": int(audio.get("subsampling_factor", 4)),
        "text_hidden_size": int(text.get("hidden_size", audio.get("output_proj_dims", 2048))),
        "rms_norm_eps": float(audio.get("rms_norm_eps", 1e-6)),
    }


def extract_gemma4_audio_tower(config: Mapping[str, Any], tensors: Mapping[str, Any]) -> dict[str, Any] | None:
    """T945.1.3: Convert Gemma 4 Audio Tower weights into canonical float32 tensors and metadata.

    Accepts a raw HF tensor mapping (name -> np.ndarray) and returns
    ``{"metadata": <audio_config>, "weights": {canonical_name: float32_ndarray}}``.
    """
    meta = gemma4_audio_config(config)
    if meta is None:
        return None
    weights: dict[str, NDArray[Any]] = {}
    for canonical, candidates in AUDIO_TOWER_CANONICAL_MAP.items():
        for src_name in candidates:
            if src_name in tensors:
                weights[canonical] = np.ascontiguousarray(tensors[src_name], dtype=np.float32)
                break
    # Preserve any additional conformer / encoder layer tensors under normalized short keys
    for name, arr in tensors.items():
        if any(name.startswith(pref) for pref in AUDIO_TOWER_PREFIXES):
            short = name
            for pref in AUDIO_TOWER_PREFIXES:
                if short.startswith(pref):
                    short = short[len(pref):]
                    break
            if short not in weights:
                weights[short] = np.ascontiguousarray(arr, dtype=np.float32)
    meta["tensor_count"] = len(weights)
    meta["tensor_names"] = sorted(weights.keys())
    return {"metadata": meta, "weights": weights}
