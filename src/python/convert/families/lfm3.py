# convert/families/lfm3.py (T619): Liquid AI's LFM3 (config.json's model_type "lfm3"), as engine/layout.py's "lfm3".
# An LFM2's short-convolution and attention layers, with a per-head sigmoid output gate on attention (gate_proj, as a
# Spark-X2.5's head_gate), sandwich RMSNorms after each operator and FFN (post_operator_norm, post_ffn_norm, as a
# Gemma 3's), sliding-attention local layers (window 256, theta 1e4), and proportional partial RoPE on full-attention
# layers (partial_rotary_factor 0.5, theta 1e6).
import numpy as np
from engine.layers import rope_frequencies

from convert.families.family import Family, head_size, positive, refuse
from convert.families.llama import check
from convert.families.local import FULL, SLIDING, by_kind, local_options, scaling_of, without_rope

THETA, LOCAL_THETA, PART = 1000000.0, 10000.0, 1.0


def lfm3_config(config):
    """T619: an LFM3's config.json by the names the rest of the converter reads (by LiquidAI/LFM3-1.7B's
    configuration_lfm3.py / modeling_lfm3.py): per-layer-type rope_parameters into rope_theta, rope_proportion,
    rope_local_base_freq, and local_rotary_pct; norm_eps into rms_norm_eps. Twice is once."""
    of = by_kind(config)
    full, sliding = of(FULL) or {}, of(SLIDING) or {}
    scaling = scaling_of(config, of)
    return {**without_rope(config), **({"rope_scaling": scaling} if scaling else {}),
            "rope_theta": full.get("rope_theta", config.get("rope_theta", THETA)),
            "rope_proportion": full.get("partial_rotary_factor", config.get("rope_proportion", PART)),
            "rope_local_base_freq": sliding.get("rope_theta", config.get("rope_local_base_freq", LOCAL_THETA)),
            "local_rotary_pct": sliding.get("partial_rotary_factor", config.get("local_rotary_pct", PART)),
            "rms_norm_eps": config.get("norm_eps", config.get("rms_norm_eps", 1e-5)),
            "tie_word_embeddings": config.get("tie_word_embeddings", True)}


def lfm3_convolution(config):
    """FORM's "convolution" from an LFM3's config.json: "c" for conv layers, "a" for full_attention and
    sliding_attention layers, and conv_L_cache taps."""
    kinds = config.get("layer_types")
    if not isinstance(kinds, list) or len(kinds) != config.get("num_hidden_layers") \
            or set(kinds) - {"conv", FULL, SLIDING}:
        raise ValueError("This model cannot be converted: its layers are not convolution, sliding-attention and "
                         "full-attention layers, one kind for every layer.")
    taps = config.get("conv_L_cache", 7)
    if not isinstance(taps, int) or isinstance(taps, bool) or taps < 2:
        raise ValueError("This model cannot be converted: its config.json has no usable conv_L_cache.")
    return {"layers": "".join("c" if kind == "conv" else "a" for kind in kinds), "taps": taps}


def lfm3_rotary(config):
    """How many values of a full-attention layer's head RoPE turns (an even number), proportional to head_dim."""
    size = head_size(config)
    return int(float(config.get("rope_proportion", PART)) * size) // 2 * 2


def lfm3_options(config):
    """What the file cannot say: local sliding-attention layers and how much of a full-attention head RoPE turns."""
    return {"rotary": lfm3_rotary(config), **local_options(config)}


def lfm3_check(config):
    """T619: check LFM3 config constraints supported by the engine."""
    check(config)
    layers = lfm3_convolution(config)["layers"]
    if config.get("conv_bias"):
        refuse("its convolution layers have biases")
    if not config.get("use_sandwich_norm", True):
        refuse("it has no sandwich norms")
    if min(layers.count("c"), layers.count("a")) < 2:
        refuse("it has fewer than two convolution layers or fewer than two attention layers")
    kinds = config["layer_types"]
    if SLIDING in kinds:
        window = config.get("sliding_window")
        if not isinstance(window, int) or isinstance(window, bool) or window <= 0:
            refuse("its config.json has no usable sliding_window")
        if not positive(config.get("rope_local_base_freq")):
            refuse("its config.json has no usable base of RoPE")
        if config.get("local_rotary_pct", 1.0) != 1.0:
            refuse("it turns its local layers' heads by RoPE in a way the engine does not know")
    if not positive(config.get("rope_theta")) or not positive(config.get("rope_proportion")) \
            or float(config["rope_proportion"]) > 1 or lfm3_rotary(config) < 2:
        refuse("it turns its heads by RoPE in a way the engine does not know")


def lfm3_sources(d, prefix, rotary):
    """T619: LiquidAI/LFM3 tensor names. q, k, q_norm, k_norm are permuted across the whole head so proportional RoPE
    rotates the first rotary interleaved pairs with full-head frequencies and leaves the rest unrotated."""
    of = lambda name, transform=None: ("model.layers.{}." + name + ".weight", transform)
    return {"token_embedding_table": ("model.embed_tokens.weight", None),
            "rms_att_weight": of("operator_norm"),
            "wq": of("self_attn.q_proj", ("permute", d.n_heads)),
            "wk": of("self_attn.k_proj", ("permute", d.n_kv_heads)),
            "wv": of("self_attn.v_proj"),
            "wo": of("self_attn.o_proj"),
            "head_gate": of("self_attn.gate_proj"),
            "q_norm": of("self_attn.q_norm", ("permute", 1)),
            "k_norm": of("self_attn.k_norm", ("permute", 1)),
            "win": of("conv.in_proj"),
            "conv": of("conv.conv", ("taps",)),
            "wout": of("conv.out_proj"),
            "rms_att_post_weight": of("post_operator_norm"),
            "rms_ffn_weight": of("ffn_norm"),
            "w1": of("feed_forward.w1"),
            "w2": of("feed_forward.w2"),
            "w3": of("feed_forward.w3"),
            "rms_ffn_post_weight": of("post_ffn_norm"),
            "rms_final_weight": ("model.embedding_norm.weight", None),
            "wcls": ("lm_head.weight", None)}


def lfm3_table(config, header, which):
    """The cos (which 0) or sin (1) RoPE table of a float32/float16 LFM3 file: proportional partial RoPE of the
    full-attention layers (frequencies of head_dim, truncated to rotary // 2)."""
    size, seq_len = head_size(config), header[6]
    rot = lfm3_rotary(config)
    angles = np.arange(seq_len, dtype=np.float64)[:, None] * rope_frequencies(size, config["rope_theta"])[:rot // 2]
    table = np.zeros((seq_len, size // 2), dtype=np.float64)
    table[:, :rot // 2] = (np.cos if which == 0 else np.sin)(angles)
    return table


LFM3 = Family("LFM3", "lfm3", lfm3_sources, lfm3_check, before=lfm3_config,
              form={"convolution": lfm3_convolution}, options=lfm3_options,
              free_heads=True, table=lfm3_table)
