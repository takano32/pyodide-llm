# config.json as the converter reads it: the flow every family shares. What a family reads and refuses of its own is
# in convert/families/ (T359), looked up here by the config's model_type.
from __future__ import annotations

import json
import math
import warnings
from collections.abc import Container, Mapping
from typing import Any, cast

from engine.layers import rope_magnitude

from convert._shared_helpers import (
    is_finite_number as _is_finite_number,
)
from convert._shared_helpers import (
    is_positive_int as _is_positive_int,
)
from convert.families import (
    FAMILIES,
    family_of,
    format_unknown_architecture_warning,
    named,
    normalize_model_type,
    unwrap_text_config,
)
from convert.families.family import head_size as head_size
from convert.families.family import positive as positive
from convert.families.family import refuse as refuse
from convert.families.family import rotary_dim as rotary_dim
from convert.families.family import yarn as yarn

ConfigDict = dict[str, Any]

_REQUIRED_INT_KEYS: tuple[str, ...] = (
    "hidden_size",
    "intermediate_size",
    "num_hidden_layers",
    "num_attention_heads",
    "vocab_size",
    "max_position_embeddings",
)


def _require_config_dict(config: Any) -> ConfigDict:
    """Validate that a parsed config.json value is a JSON-object mapping with string keys."""
    if not isinstance(config, Mapping):
        refuse(f"its config.json is not a JSON object (got {type(config).__name__})")
    mapping = cast(Mapping[Any, Any], config)
    if not all(isinstance(key, str) for key in mapping):
        refuse("its config.json contains non-string keys")
    return cast(ConfigDict, mapping) if isinstance(mapping, dict) else dict(cast(Mapping[str, Any], mapping))


def _reject_json_constant(token: str) -> Any:
    refuse(f"its config.json contains non-finite JSON constant {token!r}")


def load_config_json(raw: str | bytes | bytearray) -> ConfigDict:
    """Parse raw config.json text/bytes into a validated JSON-object dict, rejecting malformed JSON or NaN/Inf."""
    if not isinstance(cast(object, raw), (str, bytes, bytearray)):
        refuse(f"its config.json payload must be str or bytes (got {type(raw).__name__})")
    try:
        text = raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else raw
    except UnicodeDecodeError as exc:
        refuse(f"its config.json is not valid UTF-8 ({exc})")
    try:
        parsed = json.loads(text, parse_constant=_reject_json_constant)
    except json.JSONDecodeError as exc:
        refuse(f"its config.json is malformed JSON ({exc.msg} at line {exc.lineno} column {exc.colno})")
    return _require_config_dict(parsed)


def normalize(config: Mapping[str, Any]) -> ConfigDict:
    """config.json by the names the rest of the converter reads, whatever its family calls them (GPT-2 spells its
    config.json differently). Twice is once."""
    config_dict = _require_config_dict(config)
    # T3137.1.1: Canonicalize hyphen/case/alias HF model_type variants (e.g. xlm-roberta, deberta-v2,
    # glm, internvl_chat) before multimodal unwrapping and family hooks.
    raw_type = config_dict.get("model_type")
    canonical_type = normalize_model_type(raw_type)
    if canonical_type is not None and canonical_type != raw_type:
        config_dict = {**config_dict, "model_type": canonical_type}
    # T3058: Unwrap composite multimodal configs whose top-level model_type is absent or not in FAMILIES
    # (families already registered in FAMILIES keep their own before() unwrap hooks intact).
    if canonical_type is None:
        config_dict = unwrap_text_config(config_dict)
        unwrapped_type = config_dict.get("model_type")
        canonical_unwrapped = normalize_model_type(unwrapped_type)
        if canonical_unwrapped is not None and canonical_unwrapped != unwrapped_type:
            config_dict = {**config_dict, "model_type": canonical_unwrapped}
    raw_after_before = family_of(config_dict).before(config_dict)
    if not isinstance(raw_after_before, dict):
        refuse(f"its normalized config is not a JSON object (got {type(raw_after_before).__name__})")
    config_dict = cast(ConfigDict, raw_after_before)
    after_before_type = config_dict.get("model_type")
    canonical_after_before = normalize_model_type(after_before_type)
    if canonical_after_before is not None and canonical_after_before != after_before_type:
        config_dict = {**config_dict, "model_type": canonical_after_before}
    rope = config_dict.get("rope_parameters")
    if isinstance(rope, dict):
        rope_dict = cast(dict[Any, Any], rope)
        if not all(isinstance(key, str) for key in rope_dict):
            refuse("its config.json has non-string keys in rope_parameters")
        rope_str = cast(dict[str, Any], rope_dict)
        # transformers 5 writes rope_theta, rope_scaling and GPT-NeoX's rotary_pct as one rope_parameters. Unread,
        # such a config.json ran at theta 10000, unscaled and rotating whole heads, and wrote nonsense (the review
        # of T106): the old names are what this file reads
        scaling: dict[str, Any] = {
            key: value for key, value in rope_str.items() if key not in ("rope_theta", "partial_rotary_factor")
        }
        raw_theta = rope_str.get("rope_theta")
        if raw_theta is None:
            raw_theta = config_dict.get("rope_theta")
        config_dict = {**config_dict, "rope_theta": 10000.0 if raw_theta is None else raw_theta}
        if scaling.get("rope_type", scaling.get("type", "default")) != "default":
            config_dict["rope_scaling"] = scaling
        if "partial_rotary_factor" in rope_str:
            config_dict["rotary_pct"] = rope_str["partial_rotary_factor"]
    # (the family again: before() may have given the config the model_type of what it holds, a Qwen3.5's text_config)
    result = family_of(config_dict).after(yarn_attention(yarn_contexts(config_dict)))
    return _require_config_dict(result)


def yarn_contexts(config: Mapping[str, Any]) -> ConfigDict:
    """T541: config.json's own yarn RoPE scaling (not one a family makes of names of its own after(): a PLaMo 3's
    model reads its flat keys, not transformers') with its original context and factor as transformers 5.16.1 makes
    them (standardize_rope_params(), _compute_yarn_parameters()): the model's context where the scaling has no
    original context, and a factor of null made the ratio of the model's context to the original one. A factor
    config.json says is the factor, whatever that ratio (transformers warns, and turns by it); a factor left out, or an
    original context of null, is refused (check_config(): transformers' KeyError, or its division by None). An original
    context at the config's top level is not read: transformers puts it over the scaling's own only for a config that
    has it as a field of its own (Phi-3's), which no family here is (LlamaConfig sets it after the standardizing).
    Twice is once."""
    config_dict = _require_config_dict(config)
    raw_scaling = config_dict.get("rope_scaling")
    if not isinstance(raw_scaling, dict):
        return config_dict
    scaling_dict = cast(dict[str, Any], raw_scaling)
    if scaling_dict.get("rope_type", scaling_dict.get("type")) != "yarn":
        return config_dict
    scaling_copy: dict[str, Any] = dict(scaling_dict)
    context = config_dict.get("max_position_embeddings")
    original = scaling_copy.setdefault("original_max_position_embeddings", context)
    if "factor" in scaling_copy and scaling_copy["factor"] is None and positive(original) and positive(context):
        ratio = context / original
        if math.isfinite(ratio) and ratio > 0:
            scaling_copy["factor"] = ratio
    return {**config_dict, "rope_scaling": scaling_copy}


def yarn_attention(config: Mapping[str, Any]) -> ConfigDict:
    """T259: a yarn's attn_factor (DeepSeek-R1-0528-Qwen3-8B's 0.878, which is 1 / (0.1 ln 4 + 1)) as the engines that
    read the name read it, the magnitude cos and sin are multiplied by: vLLM 0.8.5 to 0.9 and SGLang 0.4.6 (the
    model's card runs it as Qwen3-8B, whose card names those) multiply yarn's own 0.1 ln(factor) + 1 by it, and llama.cpp
    its GGUF key rope.scaling.attn_factor (rope_attn_factor). Made transformers' attention_factor, the magnitude itself
    (rope_magnitude()), which the rest reads. transformers drops the name, and so do llama.cpp's GGUFs of the model
    (its converter writes it as yarn_attn_factor, which only Grok reads): 1.1386 there, a perplexity 2% to 5% the higher
    on the page's path (docs/notes/t259-deepseek-yarn-2026-11-20.md). Only alone: with an attention_factor or an mscale
    the engines part ways, and check_config() refuses it by its name as before. Twice is once."""
    config_dict = _require_config_dict(config)
    raw_scaling = config_dict.get("rope_scaling")
    if not isinstance(raw_scaling, dict):
        return config_dict
    scaling_dict = cast(dict[str, Any], raw_scaling)
    if (
        scaling_dict.get("rope_type", scaling_dict.get("type")) != "yarn"
        or not positive(scaling_dict.get("attn_factor"))
        or not positive(scaling_dict.get("factor"))
        or any(scaling_dict.get(key) is not None for key in ("attention_factor", "mscale", "mscale_all_dim"))
    ):
        return config_dict
    rest: dict[str, Any] = {key: value for key, value in scaling_dict.items() if key != "attn_factor"}
    if scaling_dict["attn_factor"] == 1:
        # (the review of T259: it says nothing, and a GGUF of the same yarn that says no attn_factor is the same model)
        return {**config_dict, "rope_scaling": rest}
    magnitude = rope_magnitude(rest) * float(scaling_dict["attn_factor"])
    if not math.isfinite(magnitude) or magnitude <= 0:
        return config_dict
    return {**config_dict, "rope_scaling": {**rest, "attention_factor": magnitude}}


def check_config(config: Mapping[str, Any]) -> None:
    """ValueError, in words for the visitor, unless this config.json describes a model the engine can run."""
    config_dict = _require_config_dict(config)
    model_type = config_dict.get("model_type")
    canonical_type = normalize_model_type(model_type)
    family = FAMILIES.get(canonical_type) if canonical_type is not None else None  # (a list or a dict is no name)
    arch_warning = format_unknown_architecture_warning(config_dict)
    if family is None or family.renamed:
        base = (
            f"it is a {config_dict.get('model_type', 'model of unknown type')}, "
            f"and only {named(FAMILIES.values())} models are supported"
        )
        if arch_warning:
            refuse(f"{base} ({arch_warning})")
        refuse(base)
    if arch_warning:
        warnings.warn(
            f"Proceeding with model_type={model_type!r} despite {arch_warning}.",
            UserWarning,
            stacklevel=2,
        )
    for key in _REQUIRED_INT_KEYS:
        val = config_dict.get(key)
        if not _is_positive_int(val):
            refuse(f"its config.json has no usable {key}")
    dim: int = config_dict["hidden_size"]
    n_heads: int = config_dict["num_attention_heads"]
    n_kv_heads = config_dict.get("num_key_value_heads", n_heads)
    if "head_dim" in config_dict and config_dict["head_dim"] is not None:
        raw_hd = config_dict["head_dim"]
        if not _is_positive_int(raw_hd) or raw_hd % 2:
            refuse(f"its config.json has an invalid head_dim={raw_hd!r} for attention heads")
    for opt_key in ("rope_theta", "rms_norm_eps"):
        if opt_key in config_dict and config_dict[opt_key] is not None:
            opt_val = config_dict[opt_key]
            if not _is_finite_number(opt_val) or float(opt_val) <= 0.0:
                refuse(f"its config.json has an invalid {opt_key}={opt_val!r}")
    if "tie_word_embeddings" in config_dict and config_dict["tie_word_embeddings"] is not None:
        if not isinstance(config_dict["tie_word_embeddings"], bool):
            refuse(f"its config.json has an invalid tie_word_embeddings={config_dict['tie_word_embeddings']!r}")
    raw_rope_params = config_dict.get("rope_parameters")
    if raw_rope_params is not None:
        if not isinstance(raw_rope_params, dict):
            refuse(f"its config.json has a malformed rope_parameters ({type(raw_rope_params).__name__})")
        if not all(isinstance(key, str) for key in cast(dict[Any, Any], raw_rope_params)):
            refuse("its config.json has non-string keys in rope_parameters")
    size = head_size(config_dict)
    # a head of another size than dim / n_heads (T124) only where q and o are matrices of their own: a Llama's.
    # GPT-2's c_attn and GPT-NeoX's query_key_value are cut into heads of dim / n_heads
    if cast(object, family) is None:
        raise ValueError("Model family could not be determined from config.json")
    divides = not dim % n_heads and size == dim // n_heads
    explicit_head_dim = bool(
        config_dict.get("head_dim")
        or (
            config_dict.get("q_lora_rank") is None
            and _is_positive_int(config_dict.get("qk_nope_head_dim"))
            and _is_positive_int(config_dict.get("qk_rope_head_dim"))
        )
    )
    # (T694: a number of key-value heads a layer, a list as a GGUF may say them, is no number the engine reads; a
    # family that reads one a kind has made it its own names before this, families/gemma4.py)
    if (
        not _is_positive_int(size)
        or size % 2
        or not _is_positive_int(n_kv_heads)
        or n_heads % n_kv_heads
        or not (divides or (explicit_head_dim and family.free_heads))
    ):
        refuse("its attention heads do not divide the hidden size the way llama2.c expects")
    raw_scaling = config_dict.get("rope_scaling")
    scaling_map: dict[str, Any] | None = None
    if raw_scaling is not None:
        if not isinstance(raw_scaling, dict):
            refuse(f"its config.json has a malformed rope_scaling ({type(raw_scaling).__name__})")
        if not all(isinstance(key, str) for key in cast(dict[Any, Any], raw_scaling)):
            refuse("its config.json has non-string keys in rope_scaling")
        scaling_map = cast(dict[str, Any], raw_scaling)
    if scaling_map:
        rope_kind = scaling_map.get("rope_type", scaling_map.get("type"))
        if not isinstance(rope_kind, str) or not family.scaled or rope_kind not in family.scalings:
            # Llama 3's, the linear one and yarn are the kinds the RoPE tables know (llm.rope_frequencies), and a
            # Phi-3's longrope (T258: its family's scalings)
            refuse(f"it uses RoPE scaling of the {rope_kind} kind")
    said = yarn(config_dict)
    if said is not None:
        # T235: yarn as Ternary-Bonsai's config.json says it, a factor and the original context; T532: and what else
        # transformers 5.16.1 reads of a yarn (rope_frequencies(), rope_magnitude()). Any other key is refused rather
        # than dropped without a word: a GGUF's own (llama.cpp's names, families/llama.py) mean what llama.cpp makes of
        # them. T259: an attn_factor alone normalize() has made an attention_factor (yarn_attention()); one beside an
        # attention_factor or an mscale is refused here
        for key in sorted(set(said) - set(YARN_KEYS)):
            refuse(f"its yarn RoPE scaling sets {key}, which the engine does not read")
        if not all(positive(said.get(key)) for key in ("factor", "original_max_position_embeddings")):
            refuse("its yarn RoPE scaling names no factor or no original context")
        for key in sorted(set(said) & set(YARN_KEYS) - {"factor", "original_max_position_embeddings"}):
            expected_type = YARN_KEYS[key]
            val = said[key]
            flag = expected_type is bool
            if (
                not isinstance(val, expected_type)
                or isinstance(val, bool) is not flag
                or (not flag and (not math.isfinite(float(val)) or float(val) < 0.0))
            ):
                refuse(f"its yarn RoPE scaling sets {key} to {val!r}, which the engine does not read")
    family.check(config_dict)


# T532: the keys of a yarn RoPE scaling the tables read (llm.rope_frequencies(), rope_magnitude()), and the
# type of each (transformers 5.16.1's _compute_yarn_parameters reads the same ones)
YARN_KEYS: dict[str, type[bool] | tuple[type[int], type[float]]] = {
    "factor": (int, float),
    "original_max_position_embeddings": (int, float),
    "attention_factor": (int, float),
    "mscale": (int, float),
    "mscale_all_dim": (int, float),
    "beta_fast": (int, float),
    "beta_slow": (int, float),
    "truncate": bool,
}


def checkpoint_header(
    config: Mapping[str, Any],
    source: Container[str],
    max_seq_len: int,
) -> tuple[int, int, int, int, int, int, int]:
    """The 7 ints of the legacy header. A negative vocabulary size signals a classifier of its own (llama2.c)."""
    config_dict = normalize(config)
    family = family_of(config_dict)
    for key in _REQUIRED_INT_KEYS:
        if not _is_positive_int(config_dict.get(key)):
            refuse(f"its config.json has no usable {key}")
    n_heads: int = config_dict["num_attention_heads"]
    n_kv_heads = config_dict.get("num_key_value_heads", n_heads)
    if not _is_positive_int(n_kv_heads):
        refuse("its config.json has no usable num_key_value_heads")
    if family.fixed_context:
        # the learned positions are a table of exactly n_positions rows: the context cannot be cut short
        effective_seq_len: int = config_dict["max_position_embeddings"]
    else:
        if not _is_positive_int(max_seq_len):
            refuse(f"max_seq_len must be a positive integer (got {max_seq_len!r})")
        effective_seq_len = min(config_dict["max_position_embeddings"], max_seq_len)
    raw_tie = config_dict.get("tie_word_embeddings", False)
    if raw_tie is not None and not isinstance(raw_tie, bool):
        refuse(f"its config.json has an invalid tie_word_embeddings={raw_tie!r}")
    # (GPT-NeoX calls its classifier embed_out, everyone else lm_head)
    shared_classifier = False if family.arch == "muse_glimmer" else (bool(raw_tie) or family.classifier not in source)
    vocab_size: int = config_dict["vocab_size"]
    # the KV cache grows with seq_len, so a long context can be cut down for the browser
    return (
        config_dict["hidden_size"],
        config_dict["intermediate_size"],
        config_dict["num_hidden_layers"],
        n_heads,
        n_kv_heads,
        vocab_size if shared_classifier else -vocab_size,
        effective_seq_len,
    )


def resolved_config_defaults(config: Mapping[str, Any]) -> dict[str, float | int]:
    """T1137: Return effective `(rope_theta, head_dim, rms_norm_eps)` after normalization and fallback rules."""
    norm = normalize(config)
    check_config(norm)
    raw_theta = norm.get("rope_theta")
    raw_eps = norm.get("rms_norm_eps")
    return {
        "rope_theta": 10000.0 if raw_theta is None else float(raw_theta),
        "head_dim": int(head_size(norm)),
        "rms_norm_eps": 1e-5 if raw_eps is None else float(raw_eps),
    }
