# config.json as the converter reads it: the flow every family shares. What a family reads and refuses of its own is
# in convert/families/ (T359), looked up here by the config's model_type.
import math

from engine.layers import rope_magnitude

from convert.families import FAMILIES, family_of, named
from convert.families.family import head_size, positive, refuse, rotary_dim, yarn  # noqa: F401


def normalize(config):
    """config.json by the names the rest of the converter reads, whatever its family calls them (GPT-2 spells its
    config.json differently). Twice is once."""
    config = family_of(config).before(config)
    rope = config.get("rope_parameters")
    if isinstance(rope, dict):
        # transformers 5 writes rope_theta, rope_scaling and GPT-NeoX's rotary_pct as one rope_parameters. Unread,
        # such a config.json ran at theta 10000, unscaled and rotating whole heads, and wrote nonsense (the review
        # of T106): the old names are what this file reads
        scaling = {key: value for key, value in rope.items() if key not in ("rope_theta", "partial_rotary_factor")}
        raw_theta = rope.get("rope_theta")
        if raw_theta is None:
            raw_theta = config.get("rope_theta")
        config = {**config, "rope_theta": 10000.0 if raw_theta is None else raw_theta}
        if scaling.get("rope_type", scaling.get("type", "default")) != "default":
            config["rope_scaling"] = scaling
        if "partial_rotary_factor" in rope:
            config["rotary_pct"] = rope["partial_rotary_factor"]
    # (the family again: before() may have given the config the model_type of what it holds, a Qwen3.5's text_config)
    return family_of(config).after(yarn_attention(yarn_contexts(config)))


def yarn_contexts(config):
    """T541: config.json's own yarn RoPE scaling (not one a family makes of names of its own after(): a PLaMo 3's
    model reads its flat keys, not transformers') with its original context and factor as transformers 5.16.1 makes
    them (standardize_rope_params(), _compute_yarn_parameters()): the model's context where the scaling has no
    original context, and a factor of null made the ratio of the model's context to the original one. A factor
    config.json says is the factor, whatever that ratio (transformers warns, and turns by it); a factor left out, or an
    original context of null, is refused (check_config(): transformers' KeyError, or its division by None). An original
    context at the config's top level is not read: transformers puts it over the scaling's own only for a config that
    has it as a field of its own (Phi-3's), which no family here is (LlamaConfig sets it after the standardizing).
    Twice is once."""
    scaling = config.get("rope_scaling")
    if not isinstance(scaling, dict) or scaling.get("rope_type", scaling.get("type")) != "yarn":
        return config
    scaling, context = dict(scaling), config.get("max_position_embeddings")
    original = scaling.setdefault("original_max_position_embeddings", context)
    if "factor" in scaling and scaling["factor"] is None and positive(original) and positive(context):
        scaling["factor"] = context / original
    return {**config, "rope_scaling": scaling}


def yarn_attention(config):
    """T259: a yarn's attn_factor (DeepSeek-R1-0528-Qwen3-8B's 0.878, which is 1 / (0.1 ln 4 + 1)) as the engines that
    read the name read it, the magnitude cos and sin are multiplied by: vLLM 0.8.5 to 0.9 and SGLang 0.4.6 (the
    model's card runs it as Qwen3-8B, whose card names those) multiply yarn's own 0.1 ln(factor) + 1 by it, and llama.cpp
    its GGUF key rope.scaling.attn_factor (rope_attn_factor). Made transformers' attention_factor, the magnitude itself
    (rope_magnitude()), which the rest reads. transformers drops the name, and so do llama.cpp's GGUFs of the model
    (its converter writes it as yarn_attn_factor, which only Grok reads): 1.1386 there, a perplexity 2% to 5% the higher
    on the page's path (docs/notes/t259-deepseek-yarn-2026-11-20.md). Only alone: with an attention_factor or an mscale
    the engines part ways, and check_config() refuses it by its name as before. Twice is once."""
    scaling = config.get("rope_scaling")
    if not isinstance(scaling, dict) or scaling.get("rope_type", scaling.get("type")) != "yarn" \
            or not positive(scaling.get("attn_factor")) or not positive(scaling.get("factor")) \
            or any(scaling.get(key) is not None for key in ("attention_factor", "mscale", "mscale_all_dim")):
        return config
    rest = {key: value for key, value in scaling.items() if key != "attn_factor"}
    if scaling["attn_factor"] == 1:
        # (the review of T259: it says nothing, and a GGUF of the same yarn that says no attn_factor is the same model)
        return {**config, "rope_scaling": rest}
    return {**config, "rope_scaling": {**rest, "attention_factor": rope_magnitude(rest) * scaling["attn_factor"]}}


def check_config(config):
    """ValueError, in words for the visitor, unless this config.json describes a model the engine can run."""
    model_type = config.get("model_type")
    family = FAMILIES.get(model_type) if isinstance(model_type, str) else None  # (a list or a dict is no name)
    if family is None or family.renamed:
        refuse(f"it is a {config.get('model_type', 'model of unknown type')}, and only {named(FAMILIES.values())} "
               f"models are supported")
    for key in ("hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads", "vocab_size",
                "max_position_embeddings"):
        val = config.get(key)
        if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
            refuse(f"its config.json has no usable {key}")
    dim, n_heads = config["hidden_size"], config["num_attention_heads"]
    n_kv_heads = config.get("num_key_value_heads", n_heads)
    if "head_dim" in config and config["head_dim"] is not None:
        raw_hd = config["head_dim"]
        if isinstance(raw_hd, bool) or not isinstance(raw_hd, int) or raw_hd <= 0 or raw_hd % 2:
            refuse(f"its config.json has an invalid head_dim={raw_hd!r} for attention heads")
    for opt_key in ("rope_theta", "rms_norm_eps"):
        if opt_key in config and config[opt_key] is not None:
            opt_val = config[opt_key]
            if (
                isinstance(opt_val, bool)
                or not isinstance(opt_val, (int, float))
                or not math.isfinite(float(opt_val))
                or float(opt_val) <= 0.0
            ):
                refuse(f"its config.json has an invalid {opt_key}={opt_val!r}")
    size = head_size(config)
    # a head of another size than dim / n_heads (T124) only where q and o are matrices of their own: a Llama's.
    # GPT-2's c_attn and GPT-NeoX's query_key_value are cut into heads of dim / n_heads
    assert family is not None
    divides = not dim % n_heads and size == dim // n_heads
    # (T694: a number of key-value heads a layer, a list as a GGUF may say them, is no number the engine reads; a
    # family that reads one a kind has made it its own names before this, families/gemma4.py)
    if isinstance(size, bool) or not isinstance(size, int) or size <= 0 or size % 2 or not isinstance(n_kv_heads, int) \
            or isinstance(n_kv_heads, bool) or n_kv_heads <= 0 or n_heads % n_kv_heads \
            or not (divides or (config.get("head_dim") and family.free_heads)):
        refuse("its attention heads do not divide the hidden size the way llama2.c expects")
    scaling = config.get("rope_scaling")
    if scaling and (not family.scaled or scaling.get("rope_type", scaling.get("type")) not in family.scalings):
        # Llama 3's, the linear one and yarn are the kinds the RoPE tables know (llm.rope_frequencies), and a
        # Phi-3's longrope (T258: its family's scalings)
        refuse(f"it uses RoPE scaling of the {scaling.get('rope_type', scaling.get('type'))} kind")
    said = yarn(config)
    if said is not None:
        # T235: yarn as Ternary-Bonsai's config.json says it, a factor and the original context; T532: and what else
        # transformers 5.16.1 reads of a yarn (rope_frequencies(), rope_magnitude()). Any other key is refused rather
        # than dropped without a word: a GGUF's own (llama.cpp's names, families/llama.py) mean what llama.cpp makes of
        # them. T259: an attn_factor alone normalize() has made an attention_factor (yarn_attention()); one beside an
        # attention_factor or an mscale is refused here
        for key in sorted(set(said) - set(YARN_KEYS)):
            refuse(f"its yarn RoPE scaling sets {key}, which the engine does not read")
        if not all(isinstance(said.get(key), (int, float)) and said[key] > 0 for key in ("factor", "original_max_position_embeddings")):
            refuse("its yarn RoPE scaling names no factor or no original context")
        for key in sorted(set(said) & set(YARN_KEYS) - {"factor", "original_max_position_embeddings"}):
            flag = YARN_KEYS[key] is bool
            if not isinstance(said[key], YARN_KEYS[key]) or isinstance(said[key], bool) is not flag \
                    or (not flag and said[key] < 0):
                refuse(f"its yarn RoPE scaling sets {key} to {said[key]!r}, which the engine does not read")
    family.check(config)


# T532: the keys of a yarn RoPE scaling the tables read (llm.rope_frequencies(), rope_magnitude()), and the
# type of each (transformers 5.16.1's _compute_yarn_parameters reads the same ones)
YARN_KEYS = {"factor": (int, float), "original_max_position_embeddings": (int, float), "attention_factor": (int, float),
             "mscale": (int, float), "mscale_all_dim": (int, float), "beta_fast": (int, float), "beta_slow": (int, float),
             "truncate": bool}


def checkpoint_header(config, source, max_seq_len):
    """The 7 ints of the legacy header. A negative vocabulary size signals a classifier of its own (llama2.c)."""
    config = normalize(config)
    family = family_of(config)
    # (GPT-NeoX calls its classifier embed_out, everyone else lm_head)
    shared_classifier = config.get("tie_word_embeddings", False) or family.classifier not in source
    if family.fixed_context:
        # the learned positions are a table of exactly n_positions rows: the context cannot be cut short
        max_seq_len = config["max_position_embeddings"]
    vocab_size = config["vocab_size"]
    # the KV cache grows with seq_len, so a long context can be cut down for the browser
    return (config["hidden_size"], config["intermediate_size"], config["num_hidden_layers"],
            config["num_attention_heads"], config.get("num_key_value_heads", config["num_attention_heads"]),
            vocab_size if shared_classifier else -vocab_size, min(config["max_position_embeddings"], max_seq_len))


def resolved_config_defaults(config: dict) -> dict[str, float | int]:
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
