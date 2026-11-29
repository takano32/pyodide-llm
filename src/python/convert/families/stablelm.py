# A StableLM (T616: Japanese StableLM 3B 4E1T, StableLM 2, transformers' model_type "stablelm"): LayerNorm (weight +
# bias), partial RoPE (default 25% of each head), SwiGLU FFN, optional q/k/v biases (use_qkv_bias) and optional
# parallel residual (use_parallel_residual).
from convert.families.family import Family, f32, nothing, refuse, rotary_dim
from convert.families.gpt2 import layer_norm_agrees
from convert.families.llama import has_bias


def stablelm_sources(d, prefix, rotary):
    layer = "model.layers.{}."
    return {"token_embedding_table": ("model.embed_tokens.weight", None),
            "rms_att_weight": (layer + "input_layernorm.weight", None),
            "ln_att_bias": (layer + "input_layernorm.bias", None),
            "wq": (layer + "self_attn.q_proj.weight", ("heads", 1, 0, d.n_heads, rotary)),
            "wk": (layer + "self_attn.k_proj.weight", ("heads", 1, 0, d.n_kv_heads, rotary)),
            "wv": (layer + "self_attn.v_proj.weight", None),
            "wo": (layer + "self_attn.o_proj.weight", None),
            "bq": (layer + "self_attn.q_proj.bias", ("heads", 1, 0, d.n_heads, rotary)),
            "bk": (layer + "self_attn.k_proj.bias", ("heads", 1, 0, d.n_kv_heads, rotary)),
            "bv": (layer + "self_attn.v_proj.bias", None),
            "rms_ffn_weight": (layer + "post_attention_layernorm.weight", None),
            "ln_ffn_bias": (layer + "post_attention_layernorm.bias", None),
            "w1": (layer + "mlp.gate_proj.weight", None),
            "w2": (layer + "mlp.down_proj.weight", None),
            "w3": (layer + "mlp.up_proj.weight", None),
            "rms_final_weight": ("model.norm.weight", None),
            "ln_final_bias": ("model.norm.bias", None),
            "wcls": ("lm_head.weight", None)}


def stablelm_names(config):
    return {**config,
            "rotary_pct": config.get("rotary_pct", config.get("partial_rotary_factor", 0.25)),
            "rms_norm_eps": config.get("layer_norm_eps", config.get("rms_norm_eps", 1e-5)),
            "tie_word_embeddings": config.get("tie_word_embeddings", False)}


def stablelm_check(config):
    if config.get("hidden_act", "silu") != "silu":
        refuse(f"its activation is {config['hidden_act']}, not silu")
    if config.get("use_qk_norm") or config.get("qk_layernorm"):
        refuse("it has QK LayerNorm, which is not supported")
    if rotary_dim(config) < 2:
        refuse("it rotates none of each head")


def stablelm_gguf_config(key, tensors):
    dim, heads = key("embedding_length"), key("attention.head_count")
    return {"hidden_size": dim, "intermediate_size": key("feed_forward_length"),
            "num_hidden_layers": key("block_count"), "num_attention_heads": heads,
            "num_key_value_heads": key("attention.head_count_kv", heads),
            "max_position_embeddings": key("context_length"),
            "rope_theta": float(key("rope.freq_base", 10000.0)),
            "partial_rotary_factor": key("rope.dimension_count", 0) / (dim // heads) if dim and heads else None,
            "use_parallel_residual": bool(key("use_parallel_residual", False)),
            "layer_norm_eps": key("attention.layer_norm_epsilon", 1e-5),
            "hidden_act": "silu",
            "tie_word_embeddings": "output.weight" not in tensors}


def stablelm_agrees(own, config):
    return [*layer_norm_agrees(own, config),
            ("number of rotated values of a head", rotary_dim(own), rotary_dim(config)),
            ("parallel residual", bool(own.get("use_parallel_residual", False)), bool(config.get("use_parallel_residual", False)))]


STABLELM = Family("StableLM", "stablelm", stablelm_sources, stablelm_check, after=stablelm_names,
                  found=lambda source: {"bias": has_bias(source)},
                  options=lambda config: {"parallel_residual": bool(config.get("use_parallel_residual", False))},
                  gguf="stablelm", gguf_config=stablelm_gguf_config, gguf_marks=nothing, agrees=stablelm_agrees,
                  gguf_names=({"token_embd.weight": "model.embed_tokens.weight",
                               "output_norm.weight": "model.norm.weight", "output_norm.bias": "model.norm.bias",
                               "output.weight": "lm_head.weight"},
                              "model.layers.{}.",
                              {"attn_norm": "input_layernorm", "attn_q": "self_attn.q_proj",
                               "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj",
                               "attn_output": "self_attn.o_proj", "ffn_norm": "post_attention_layernorm",
                               "ffn_gate": "mlp.gate_proj", "ffn_up": "mlp.up_proj", "ffn_down": "mlp.down_proj"}))
