# Made-up models for the tests and their tools, in one place (T357.2). Nothing here reads pytest or conftest.py, so that a
# tool (tests/make_*.py, tests/plan_facts.py) and a Pyodide (tests/gpu/gpu-check.ts, tests/forward-check.ts) import it as
# it is: whoever imports it has put the engine's Python on sys.path first (tests/tree.py's python_folder()).
#
# The file of the engine: one maker, checkpoint(), which lays a model out by the engine's own rows (engine/layout.py)
# and stores each as the engine's registry of dtypes does (engine/dtypes.py): no order and no shape of a tensor is
# written down here, and what a made-up model's values are is a function of the row (named(), uniform(), drawn()).
#
# What Hugging Face would publish, family by family: the tensors by transformers' names and shapes and the config.json,
# written out by hand. These are the converter's input and the tests' own word of what a published model is: they do
# not read the converter's table of sources (convert/families/), or a mistake there would be in the input too.
import json
import struct
from pathlib import Path

import llm
import numpy as np
from engine.layout import VECTOR, tensor_rows


# ------------------------------------------------------------------------------------------- a Llama
def rope_tables(seq_len, head_size, rope_theta=10000.0):
    angles = np.arange(seq_len)[:, None] / rope_theta ** (np.arange(0, head_size, 2) / head_size)
    return np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)



def synthetic_weights(dim=32, hidden_dim=64, n_layers=2, n_heads=4, n_kv_heads=4,
                      vocab_size=320, seq_len=24, shared=True, seed=0, head_size=0):
    """Random weights for a tiny model, plus its configuration. Small enough for a naive reference.
    head_size: where a head is not dim / n_heads (T124), q and the attention's output are n_heads * head_size wide."""
    rng = np.random.default_rng(seed)
    head_size = head_size or dim // n_heads
    q_dim, kv_dim = n_heads * head_size, n_kv_heads * head_size
    normal = lambda *shape: (rng.standard_normal(shape) * 0.3).astype(np.float32)
    cos, sin = rope_tables(seq_len, head_size)
    weights = {
        "token_embedding_table": normal(vocab_size, dim),
        "rms_att_weight": (1.0 + normal(n_layers, dim) * 0.1).astype(np.float32),
        "wq": normal(n_layers, q_dim, dim), "wk": normal(n_layers, kv_dim, dim),
        "wv": normal(n_layers, kv_dim, dim), "wo": normal(n_layers, dim, q_dim),
        "rms_ffn_weight": (1.0 + normal(n_layers, dim) * 0.1).astype(np.float32),
        "w1": normal(n_layers, hidden_dim, dim), "w2": normal(n_layers, dim, hidden_dim),
        "w3": normal(n_layers, hidden_dim, dim),
        "rms_final_weight": (1.0 + normal(dim) * 0.1).astype(np.float32),
        "freq_cis_real": cos, "freq_cis_imag": sin,
    }
    weights["wcls"] = weights["token_embedding_table"] if shared else normal(vocab_size, dim)
    config = {"dim": dim, "hidden_dim": hidden_dim, "n_layers": n_layers, "n_heads": n_heads,
                  "n_kv_heads": n_kv_heads, "vocab_size": vocab_size, "seq_len": seq_len,
                  "head_size": head_size, "q_dim": q_dim, "kv_dim": kv_dim, "shared": shared}
    return config, weights


def hugging_face(config, weights, shared):
    """The tensors and the config.json Hugging Face would publish for these llama2.c weights."""
    dim, n_heads, n_kv_heads = config["dim"], config["n_heads"], config["n_kv_heads"]
    head_size = config["head_size"]

    def permute(w, heads):  # llama2.c's adjacent pairs -> [first halves, second halves]: what convert undoes
        return w.reshape(heads, head_size // 2, 2, w.shape[1]).transpose(0, 2, 1, 3).reshape(w.shape)

    tensors = {"model.embed_tokens.weight": weights["token_embedding_table"], "model.norm.weight": weights["rms_final_weight"]}
    names = {"rms_att_weight": "input_layernorm", "wq": "self_attn.q_proj", "wk": "self_attn.k_proj", "wv": "self_attn.v_proj",
                 "wo": "self_attn.o_proj", "rms_ffn_weight": "post_attention_layernorm", "w1": "mlp.gate_proj", "w2": "mlp.down_proj",
                 "w3": "mlp.up_proj"}
    for ours, theirs in names.items():
        for layer in range(config["n_layers"]):
            tensor = weights[ours][layer]
            if ours in ("wq", "wk"):
                tensor = permute(tensor, n_heads if ours == "wq" else n_kv_heads)
            tensors[f"model.layers.{layer}.{theirs}.weight"] = np.ascontiguousarray(tensor)
    if not shared:
        tensors["lm_head.weight"] = weights["wcls"]
    published = {"model_type": "llama", "hidden_size": dim, "intermediate_size": config["hidden_dim"],
                     "num_hidden_layers": config["n_layers"], "num_attention_heads": n_heads, "num_key_value_heads": n_kv_heads,
                     "vocab_size": config["vocab_size"], "max_position_embeddings": config["seq_len"], "rope_theta": 10000.0,
                     "tie_word_embeddings": shared}
    if head_size != dim // n_heads:
        published["head_dim"] = head_size
    return tensors, published


def safetensors_file(tensors, stored="F32", metadata=None):
    """metadata: more of the header's __metadata__ (T237: a rotated basis, as gguf_model() says one)."""
    here = None
    header, data = {"__metadata__": {"format": "pt", **(metadata or {})}}, b""
    for name, tensor in tensors.items():
        if tensor.dtype == np.uint8:  # T283: bytes, whatever the floats are stored as (a BitNet's packed matrices)
            here, raw = "U8", np.ascontiguousarray(tensor).tobytes()
        elif stored == "BF16":  # the upper half of the float32: what bfloat16 is
            raw = (np.ascontiguousarray(tensor, dtype=np.float32).view(np.uint32) >> 16).astype(np.uint16).tobytes()
        else:
            raw = np.ascontiguousarray(tensor, dtype={"F32": np.float32, "F16": np.float16}[stored]).tobytes()
        header[name] = {"dtype": here if tensor.dtype == np.uint8 else stored, "shape": list(tensor.shape),
                        "data_offsets": [len(data), len(data) + len(raw)]}
        data += raw
    encoded = json.dumps(header).encode()
    return struct.pack("<Q", len(encoded)) + encoded + data


# ------------------------------------------------------------------------------------------- Qwen2, Qwen3
def qwen2(config, weights, shared, seed=7):
    """What Hugging Face would publish for a Qwen2 with these weights: the biases too, permuted like wq and wk."""
    tensors, published = hugging_face(config, weights, shared)
    head_size = config["dim"] // config["n_heads"]
    rng = np.random.default_rng(seed)
    permute = lambda v, heads: v.reshape(heads, head_size // 2, 2).transpose(0, 2, 1).reshape(-1)
    for name, ours, heads in (("q_proj", "bq", config["n_heads"]), ("k_proj", "bk", config["n_kv_heads"]),
                              ("v_proj", "bv", None)):
        rows = config["dim"] if ours == "bq" else config["n_kv_heads"] * head_size
        weights[ours] = (rng.standard_normal((config["n_layers"], rows)) * 0.3).astype(np.float32)
        for layer in range(config["n_layers"]):
            vector = weights[ours][layer]
            tensors[f"model.layers.{layer}.self_attn.{name}.bias"] = \
                np.ascontiguousarray(permute(vector, heads) if heads else vector)
    return tensors, {**published, "model_type": "qwen2"}


def qwen3(config, weights, shared, seed=11):
    """What Hugging Face would publish for a Qwen3 with these weights: the norms of q and k, in Hugging Face's order
    of a head (first halves, then second halves), which the converter interleaves like the rows of wq and wk."""
    tensors, published = hugging_face(config, weights, shared)
    head_size = config["head_size"]
    rng = np.random.default_rng(seed)
    for name in ("q_norm", "k_norm"):
        weights[name] = (1.0 + rng.standard_normal((config["n_layers"], head_size)) * 0.3).astype(np.float32)
        for layer in range(config["n_layers"]):
            ours = weights[name][layer]
            tensors[f"model.layers.{layer}.self_attn.{name}.weight"] = \
                np.ascontiguousarray(ours.reshape(head_size // 2, 2).T.reshape(-1))
    return tensors, {**published, "model_type": "qwen3"}


# ------------------------------------------------------------------------------------- Qwen3.5 (T229)
def qwen35_model(dim=32, hidden_dim=64, n_layers=4, every=2, n_heads=4, n_kv_heads=2, head_dim=16, rotary=0.25,
                 key_heads=2, value_heads=4, key_dim=8, value_dim=6, conv=4, vocab_size=320, seq_len=24, shared=True,
                 prefix="model.language_model.", seed=0, eps=1e-6):
    """Random Hugging Face tensors of a tiny Qwen3.5 (hybrid attention), with the names and shapes of
    Qwen/Qwen3.5-0.8B's model.safetensors, and its config.json (the language model's under text_config, as there)."""
    rng = np.random.default_rng(seed)
    normal = lambda *shape: (rng.standard_normal(shape) * 0.3).astype(np.float32)
    keys, values = key_heads * key_dim, value_heads * value_dim
    kinds = ["linear_attention" if (layer + 1) % every else "full_attention" for layer in range(n_layers)]
    tensors = {prefix + "embed_tokens.weight": normal(vocab_size, dim), prefix + "norm.weight": normal(dim)}
    for layer, kind in enumerate(kinds):
        p = f"{prefix}layers.{layer}."
        tensors[p + "input_layernorm.weight"] = normal(dim)  # around zero: the model multiplies by 1 + weight
        tensors[p + "post_attention_layernorm.weight"] = normal(dim)
        if kind == "full_attention":
            tensors[p + "self_attn.q_proj.weight"] = normal(2 * n_heads * head_dim, dim)
            tensors[p + "self_attn.k_proj.weight"] = normal(n_kv_heads * head_dim, dim)
            tensors[p + "self_attn.v_proj.weight"] = normal(n_kv_heads * head_dim, dim)
            tensors[p + "self_attn.o_proj.weight"] = normal(dim, n_heads * head_dim)
            tensors[p + "self_attn.q_norm.weight"] = normal(head_dim)
            tensors[p + "self_attn.k_norm.weight"] = normal(head_dim)
        else:
            tensors[p + "linear_attn.in_proj_qkv.weight"] = normal(2 * keys + values, dim)
            tensors[p + "linear_attn.in_proj_z.weight"] = normal(values, dim)
            tensors[p + "linear_attn.in_proj_b.weight"] = normal(value_heads, dim)
            tensors[p + "linear_attn.in_proj_a.weight"] = normal(value_heads, dim)
            tensors[p + "linear_attn.conv1d.weight"] = normal(2 * keys + values, 1, conv)
            tensors[p + "linear_attn.dt_bias"] = normal(value_heads)
            tensors[p + "linear_attn.A_log"] = normal(value_heads)
            tensors[p + "linear_attn.norm.weight"] = (1.0 + normal(value_dim)).astype(np.float32)
            tensors[p + "linear_attn.out_proj.weight"] = normal(dim, values)
        tensors[p + "mlp.gate_proj.weight"] = normal(hidden_dim, dim)
        tensors[p + "mlp.up_proj.weight"] = normal(hidden_dim, dim)
        tensors[p + "mlp.down_proj.weight"] = normal(dim, hidden_dim)
    if not shared:
        tensors["lm_head.weight"] = normal(vocab_size, dim)
    # what transformers leaves unread: the vision model and the look-ahead head
    tensors["model.visual.patch_embed.proj.bias"] = normal(8)
    tensors["mtp.norm.weight"] = normal(dim)
    text = {"model_type": "qwen3_5_text", "hidden_size": dim, "intermediate_size": hidden_dim, "num_hidden_layers": n_layers,
                "num_attention_heads": n_heads, "num_key_value_heads": n_kv_heads, "head_dim": head_dim, "hidden_act": "silu",
                "layer_types": kinds, "full_attention_interval": every, "linear_conv_kernel_dim": conv,
                "linear_key_head_dim": key_dim, "linear_value_head_dim": value_dim, "linear_num_key_heads": key_heads,
                "linear_num_value_heads": value_heads, "max_position_embeddings": seq_len, "rms_norm_eps": eps,
                "vocab_size": vocab_size, "tie_word_embeddings": shared, "eos_token_id": 7, "attn_output_gate": True,
                "mlp_only_layers": [],
                "rope_parameters": {"rope_type": "default", "rope_theta": 10000000, "partial_rotary_factor": rotary,
                                 "mrope_interleaved": True, "mrope_section": [11, 11, 10]}}
    return tensors, {"model_type": "qwen3_5", "text_config": text, "tie_word_embeddings": shared}


# T237: a model folded into a rotated basis (tests/unit/test_rotated.py, tests/make/make_qwen35.py)
# the matrices of a Hugging Face checkpoint that the forward pass multiplies an activation by, and the embedding
FOLDED = ("embed_tokens.weight", "lm_head.weight", "self_attn.q_proj.weight", "self_attn.k_proj.weight",
          "self_attn.v_proj.weight", "self_attn.o_proj.weight", "mlp.gate_proj.weight", "mlp.up_proj.weight",
          "mlp.down_proj.weight", "linear_attn.in_proj_qkv.weight", "linear_attn.in_proj_z.weight",
          "linear_attn.out_proj.weight")


def basis(block, widths, seed=5):
    """A rotated basis with random signs for these widths, as the options say one, and the signs."""
    rng = np.random.default_rng(seed)
    signs = {width: rng.choice([-1.0, 1.0], width).astype(np.float32) for width in sorted(set(widths))}
    return {"block": block, "signs": {str(width): llm.sign_bits(values) for width, values in signs.items()}}, signs


def folded(tensors, block, signs):
    """The tensors of a model as a file in the rotated basis holds them: every row of a matrix (and of the embedding)
    is R of the row, with the signs of the row's length."""
    return {name: llm.rotate(tensor, signs[tensor.shape[-1]], block).astype(np.float32) if name.endswith(FOLDED) else tensor
            for name, tensor in tensors.items()}


# ------------------------------------------------------------------------------------- LFM2 (T260)
def lfm2_model(dim=32, block_ff_dim=96, kinds="ccaccaca", n_heads=4, n_kv_heads=2, taps=3, vocab_size=320, seq_len=24,
               shared=True, seed=0, eps=1e-5, adjust=True):
    """Random Hugging Face tensors of a tiny LFM2 (convolution layers among attention layers), with the names and
    shapes of LiquidAI/LFM2.5-350M's model.safetensors, and its config.json. kinds: a letter a layer, c for a
    convolution layer and a for an attention layer. block_ff_dim is what the config says; the FFN's inside is what
    transformers' Lfm2MLP makes of it (two thirds, up to a multiple of block_multiple_of: 96 becomes 64)."""
    rng = np.random.default_rng(seed)
    normal = lambda *shape: (rng.standard_normal(shape) * 0.3).astype(np.float32)
    weight = lambda n: (1.0 + normal(n)).astype(np.float32)  # a norm's, as stored: the model multiplies by it
    multiple = 32
    hidden_dim = multiple * ((int(2 * block_ff_dim / 3) + multiple - 1) // multiple) if adjust else block_ff_dim
    head_dim = dim // n_heads
    tensors = {"model.embed_tokens.weight": normal(vocab_size, dim), "model.embedding_norm.weight": weight(dim)}
    for layer, kind in enumerate(kinds):
        p = f"model.layers.{layer}."
        tensors[p + "operator_norm.weight"] = weight(dim)
        tensors[p + "ffn_norm.weight"] = weight(dim)
        if kind == "a":
            tensors[p + "self_attn.q_proj.weight"] = normal(n_heads * head_dim, dim)
            tensors[p + "self_attn.k_proj.weight"] = normal(n_kv_heads * head_dim, dim)
            tensors[p + "self_attn.v_proj.weight"] = normal(n_kv_heads * head_dim, dim)
            tensors[p + "self_attn.out_proj.weight"] = normal(dim, n_heads * head_dim)
            tensors[p + "self_attn.q_layernorm.weight"] = weight(head_dim)
            tensors[p + "self_attn.k_layernorm.weight"] = weight(head_dim)
        else:
            tensors[p + "conv.in_proj.weight"] = normal(3 * dim, dim)
            tensors[p + "conv.conv.weight"] = normal(dim, 1, taps)
            tensors[p + "conv.out_proj.weight"] = normal(dim, dim)
        tensors[p + "feed_forward.w1.weight"] = normal(hidden_dim, dim)
        tensors[p + "feed_forward.w3.weight"] = normal(hidden_dim, dim)
        tensors[p + "feed_forward.w2.weight"] = normal(dim, hidden_dim)
    if not shared:
        tensors["lm_head.weight"] = normal(vocab_size, dim)
    config = {"model_type": "lfm2", "architectures": ["Lfm2ForCausalLM"], "hidden_size": dim, "block_dim": dim, "conv_dim": dim,
                  "block_ff_dim": block_ff_dim, "intermediate_size": block_ff_dim, "block_auto_adjust_ff_dim": adjust,
                  "block_ffn_dim_multiplier": 1.0, "block_multiple_of": multiple, "num_hidden_layers": len(kinds),
                  "num_attention_heads": n_heads, "num_heads": n_heads, "num_key_value_heads": n_kv_heads,
                  "layer_types": ["conv" if kind == "c" else "full_attention" for kind in kinds], "conv_L_cache": taps,
                  "conv_bias": False, "norm_eps": eps, "block_norm_eps": eps, "max_position_embeddings": seq_len, "vocab_size": vocab_size,
                  "bos_token_id": 1, "eos_token_id": 7, "pad_token_id": 0, "tie_embedding": shared, "use_pos_enc": True,
                  "rope_parameters": {"rope_theta": 1000000.0, "rope_type": "default"}}
    return tensors, config


# ------------------------------------------------------------------------------------- Gemma 3 (T261)
def gemma3_model(dim=32, hidden_dim=64, kinds="sslssl", n_heads=4, n_kv_heads=1, head_dim=16, window=4, vocab_size=320,
                 seq_len=24, shared=True, seed=0, eps=1e-6, theta=1000000.0, local_theta=100.0, listed=True, pattern=None,
                 parameters=False, linear=None, whole=None):
    """Random Hugging Face tensors of a tiny Gemma 3 (the text model), with the names and shapes of
    unsloth/gemma-3-270m-it's model.safetensors, and its config.json. kinds: a letter a layer, s for a
    sliding-attention layer and l for one that attends every position ("full_attention"). listed: the config.json
    lists the kinds (the 270M's); otherwise it says sliding_window_pattern (the 1B's: pattern, which then has to make
    kinds). parameters: the two bases of RoPE as transformers 5 writes them, one rope_parameters.
    T613: linear: the factor of the full-attention layers' linear RoPE scaling (the 4B's 8), none where None. whole:
    the whole model (Gemma3ForConditionalGeneration, the 4B's and up) by the names unsloth/gemma-3-4b-it has
    ("language_model.model.", "old": transformers 4.51's) or transformers 4.52's and later ("model.language_model.",
    "new"), with a few tensors of a tower of sight and of its projector beside the language model's, and the config.json
    of the whole model: the text one as its text_config, the tokens it begins and ends with at its own level. The same
    values whichever names (the tower's of another generator)."""
    rng = np.random.default_rng(seed)
    normal = lambda *shape: (rng.standard_normal(shape) * 0.3).astype(np.float32)
    tensors = {"model.embed_tokens.weight": normal(vocab_size, dim), "model.norm.weight": normal(dim)}
    for layer in range(len(kinds)):
        p = f"model.layers.{layer}."
        for norm in ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"):
            tensors[f"{p}{norm}.weight"] = normal(dim)  # around zero: the model multiplies by 1 + weight
        tensors[p + "self_attn.q_proj.weight"] = normal(n_heads * head_dim, dim)
        tensors[p + "self_attn.k_proj.weight"] = normal(n_kv_heads * head_dim, dim)
        tensors[p + "self_attn.v_proj.weight"] = normal(n_kv_heads * head_dim, dim)
        tensors[p + "self_attn.o_proj.weight"] = normal(dim, n_heads * head_dim)
        tensors[p + "self_attn.q_norm.weight"] = normal(head_dim)
        tensors[p + "self_attn.k_norm.weight"] = normal(head_dim)
        tensors[p + "mlp.gate_proj.weight"] = normal(hidden_dim, dim)
        tensors[p + "mlp.up_proj.weight"] = normal(hidden_dim, dim)
        tensors[p + "mlp.down_proj.weight"] = normal(dim, hidden_dim)
    if not shared:
        tensors["lm_head.weight"] = normal(vocab_size, dim)
    config = {"model_type": "gemma3_text", "architectures": ["Gemma3ForCausalLM"], "hidden_size": dim, "intermediate_size": hidden_dim,
                  "num_hidden_layers": len(kinds), "num_attention_heads": n_heads, "num_key_value_heads": n_kv_heads, "head_dim": head_dim,
                  "hidden_activation": "gelu_pytorch_tanh", "query_pre_attn_scalar": head_dim, "sliding_window": window,
                  "max_position_embeddings": seq_len, "rms_norm_eps": eps, "vocab_size": vocab_size, "attention_bias": False,
                  "attn_logit_softcapping": None, "final_logit_softcapping": None, "use_bidirectional_attention": False,
                  "bos_token_id": 2, "eos_token_id": 7, "pad_token_id": 0, "rope_scaling": None}
    if not shared:
        config["tie_word_embeddings"] = False
    if listed:
        config["layer_types"] = ["sliding_attention" if kind == "s" else "full_attention" for kind in kinds]
    else:
        config["sliding_window_pattern"] = pattern
    scaled = {"rope_type": "linear", "factor": linear} if linear else {"rope_type": "default"}
    if parameters:
        config["rope_parameters"] = {"full_attention": {**scaled, "rope_theta": theta},
                                     "sliding_attention": {"rope_type": "default", "rope_theta": local_theta}}
    else:
        config.update(rope_theta=theta, rope_local_base_freq=local_theta, rope_scaling=scaled if linear else None)
    if whole:
        tensors, config = gemma3_whole(tensors, config, whole)
    return tensors, config


def gemma3_whole(tensors, config, names):
    """T613: a Gemma 3's text model as the whole model's (gemma3_model()'s whole)."""
    prefix = {"old": "language_model.model.", "new": "model.language_model."}[names]
    renamed = {(prefix + name[len("model."):] if name.startswith("model.") else
                ("language_model." if names == "old" else "") + name): tensor for name, tensor in tensors.items()}
    rng = np.random.default_rng(1)
    tower = "vision_tower.vision_model." if names == "old" else "model.vision_tower.vision_model."
    projector = "multi_modal_projector." if names == "old" else "model.multi_modal_projector."
    for name, shape in ((tower + "embeddings.patch_embedding.weight", (8, 3, 2, 2)),
                        (tower + "encoder.layers.0.self_attn.q_proj.weight", (8, 8)),
                        (tower + "post_layernorm.weight", (8,)),
                        (projector + "mm_input_projection_weight", (8, config["hidden_size"])),
                        (projector + "mm_soft_emb_norm.weight", (8,))):
        renamed[name] = rng.standard_normal(shape).astype(np.float32)
    ends = {key: config.pop(key) for key in ("bos_token_id", "eos_token_id", "pad_token_id")}
    return renamed, {"model_type": "gemma3", "architectures": ["Gemma3ForConditionalGeneration"], **ends,
                     "boi_token_index": 255999, "eoi_token_index": 256000, "image_token_index": 262144,
                     "mm_tokens_per_image": 256, "text_config": {**config, "model_type": "gemma3_text"},
                     "vision_config": {"model_type": "siglip_vision_model", "hidden_size": 8, "num_hidden_layers": 1}}


# ------------------------------------------------------------------------------------- Gemma 2 (T612)
def gemma2_model(dim=32, hidden_dim=64, kinds="slslsl", n_heads=4, n_kv_heads=2, head_dim=16, window=4, vocab_size=320,
                 seq_len=24, shared=True, seed=0, eps=1e-6, theta=100.0, scalar=None, scores_cap=2.0, logits_cap=3.0,
                 listed=True, spread=0.3):
    """Random Hugging Face tensors of a tiny Gemma 2, with the names and shapes of google/gemma-2-2b-jpn-it's
    model.safetensors (a Gemma 3's but for the norms of the heads of q and k), and its config.json as Gemma2Config reads
    it. kinds: a letter a layer, s for a sliding-attention layer and l for one that attends every position; listed: the
    config.json lists them (transformers' newer ones), otherwise it says nothing and they are one of every two from the
    first (the real 2024 config.json's). scalar: query_pre_attn_scalar (None: the head's size, the 9B's; the 2B's is 224 of 256). The caps are
    small, so that a score and a logit of these tensors are well into the tanh (the real ones', 50 and 30, are for
    numbers of the real model's sizes); None: no cap."""
    rng = np.random.default_rng(seed)
    normal = lambda *shape: (rng.standard_normal(shape) * spread).astype(np.float32)
    tensors = {"model.embed_tokens.weight": normal(vocab_size, dim), "model.norm.weight": normal(dim)}
    for layer in range(len(kinds)):
        p = f"model.layers.{layer}."
        for norm in ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"):
            tensors[f"{p}{norm}.weight"] = normal(dim)  # around zero: the model multiplies by 1 + weight
        tensors[p + "self_attn.q_proj.weight"] = normal(n_heads * head_dim, dim)
        tensors[p + "self_attn.k_proj.weight"] = normal(n_kv_heads * head_dim, dim)
        tensors[p + "self_attn.v_proj.weight"] = normal(n_kv_heads * head_dim, dim)
        tensors[p + "self_attn.o_proj.weight"] = normal(dim, n_heads * head_dim)
        tensors[p + "mlp.gate_proj.weight"] = normal(hidden_dim, dim)
        tensors[p + "mlp.up_proj.weight"] = normal(hidden_dim, dim)
        tensors[p + "mlp.down_proj.weight"] = normal(dim, hidden_dim)
    if not shared:
        tensors["lm_head.weight"] = normal(vocab_size, dim)
    config = {"model_type": "gemma2", "architectures": ["Gemma2ForCausalLM"], "hidden_size": dim, "intermediate_size": hidden_dim,
                  "num_hidden_layers": len(kinds), "num_attention_heads": n_heads, "num_key_value_heads": n_kv_heads, "head_dim": head_dim,
                  "hidden_act": "gelu_pytorch_tanh", "hidden_activation": "gelu_pytorch_tanh",
                  "query_pre_attn_scalar": scalar or head_dim, "sliding_window": window, "max_position_embeddings": seq_len,
                  "rms_norm_eps": eps, "vocab_size": vocab_size, "attention_bias": False, "attn_logit_softcapping": scores_cap,
                  "final_logit_softcapping": logits_cap, "rope_theta": theta, "bos_token_id": 2, "eos_token_id": 1, "pad_token_id": 0,
                  "cache_implementation": "hybrid", "tie_word_embeddings": shared}
    if listed:
        config["layer_types"] = ["sliding_attention" if kind == "s" else "full_attention" for kind in kinds]
    else:
        assert kinds == "".join("s" if layer % 2 == 0 else "l" for layer in range(len(kinds))), "unlisted kinds are one of every two"
    return tensors, config


# ------------------------------------------------------------------------------------- Spark-X2.5 (T342)
def spark_model(dim=32, hidden_dim=64, kinds="sssl", n_heads=4, n_kv_heads=2, head_dim=16, window=4, vocab_size=320,
                seq_len=24, shared=True, seed=0, eps=1e-6, theta=5000000.0, local_theta=100.0, part=0.25, local_part=1.0,
                spread=0.3):
    """Random Hugging Face tensors of a tiny Spark-X2.5, with the names and shapes of XHToken/Spark-X2.5-1.7B's
    safetensors (q, k and v in one matrix, q_k_v_proj; a value a head of the gate, g_proj), and its config.json (its
    rope_parameters a dict for each kind of layer, as published). kinds: a letter a layer, s for a sliding-attention
    layer and l for one that attends every position. part, local_part: how much of a head RoPE turns in each kind.
    spread: of every value drawn (the norms' weights are 1 and that around it), which a model of many layers, whose stream
    no norm behind its layers holds, wants small."""
    rng = np.random.default_rng(seed)
    normal = lambda *shape: (rng.standard_normal(shape) * spread).astype(np.float32)
    tensors = {"model.embedding.weight": normal(vocab_size, dim), "model.norm.weight": 1.0 + normal(dim)}
    for layer in range(len(kinds)):
        p = f"model.layers.{layer}."
        for norm in ("input_layernorm", "post_attention_layernorm"):
            tensors[f"{p}{norm}.weight"] = 1.0 + normal(dim)  # the weight itself: no 1 is added
        tensors[p + "self_attn.q_k_v_proj.weight"] = normal((n_heads + 2 * n_kv_heads) * head_dim, dim)
        tensors[p + "self_attn.g_proj.weight"] = normal(n_heads, dim)
        tensors[p + "self_attn.out_proj.weight"] = normal(dim, n_heads * head_dim)
        tensors[p + "mlp.gate_proj.weight"] = normal(hidden_dim, dim)
        tensors[p + "mlp.up_proj.weight"] = normal(hidden_dim, dim)
        tensors[p + "mlp.down_proj.weight"] = normal(dim, hidden_dim)
    if not shared:
        tensors["lm_head.weight"] = normal(vocab_size, dim)
    config = {"model_type": "spark2_5", "architectures": ["Spark2_5ForCausalLM"], "hidden_size": dim, "intermediate_size": hidden_dim,
                  "num_hidden_layers": len(kinds), "num_attention_heads": n_heads, "num_key_value_heads": n_kv_heads, "head_dim": head_dim,
                  "hidden_act": "gelu", "headwise_attn_output_gate": True, "gate_attn_act_mode": "sigmoid", "sliding_window": window,
                  "layer_types": ["sliding_attention" if kind == "s" else "full_attention" for kind in kinds],
                  "max_position_embeddings": seq_len, "rms_norm_eps": eps, "vocab_size": vocab_size, "attention_bias": False,
                  "mlp_bias": False, "tie_word_embeddings": shared, "bos_token_id": 0, "eos_token_id": 1, "pad_token_id": 2,
                  "rope_parameters": {"full_attention": {"partial_rotary_factor": part, "rope_theta": theta},
                                   "sliding_attention": {"partial_rotary_factor": local_part, "rope_theta": local_theta}}}
    return tensors, config


# ------------------------------------------------------------------------------------- PLaMo 3 (T649.2)
def plamo3_model(dim=32, hidden_dim=64, layers=4, pattern=4, n_heads=4, n_kv_heads=1, head_dim=32, window=4, vocab_size=320,
                 seq_len=24, shared=False, seed=0, eps=1e-6, theta=10000.0, local_theta=100.0, factor=4.0, original=512,
                 padded=False, spread=0.3):
    """Random Hugging Face tensors of a tiny PLaMo 3, with the names and shapes of pfnet/plamo-3-translate-0.8b's
    model.safetensors (the layers under model.layers.layers; q, k and v in one matrix, qkv_proj; the gate and the up of
    the FFN in one, gate_up_proj), and its config.json as Plamo3Config reads it: every pattern-th layer (counted from 1)
    one that attends every position, the others a window; yarn of factor (1: none) from original positions in those
    layers. Every norm's weight is stored around zero (the model adds 1, or 1/5 and 5^-1.5 behind the attention and the
    FFN). The bounds of yarn's ramp fall inside a head of 32 at the bases said (the model's code asserts it). padded: an
    lm_head of the vocabulary rounded up to 16 rows (the model's own; its logits past the vocabulary are cut)."""
    rng = np.random.default_rng(seed)
    normal = lambda *shape: (rng.standard_normal(shape) * spread).astype(np.float32)
    p = "model.layers.layers.{}."
    tensors = {"model.embed_tokens.weight": normal(vocab_size, dim), "model.norm.weight": normal(dim)}
    for layer in range(layers):
        at = p.format(layer)
        for norm in ("pre_mixer_norm", "post_mixer_norm", "pre_mlp_norm", "post_mlp_norm"):
            tensors[f"{at}{norm}.weight"] = normal(dim)
        tensors[at + "mixer.qkv_proj.weight"] = normal((n_heads + 2 * n_kv_heads) * head_dim, dim)
        tensors[at + "mixer.q_norm.weight"] = normal(head_dim)
        tensors[at + "mixer.k_norm.weight"] = normal(head_dim)
        tensors[at + "mixer.o_proj.weight"] = normal(dim, n_heads * head_dim)
        tensors[at + "mlp.gate_up_proj.weight"] = normal(2 * hidden_dim, dim)
        tensors[at + "mlp.down_proj.weight"] = normal(dim, hidden_dim)
    if not shared:
        rows = (vocab_size + 15) // 16 * 16 if padded else vocab_size
        tensors["lm_head.weight"] = normal(rows, dim)
    config = {"model_type": "plamo3", "architectures": ["Plamo3ForCausalLM"], "hidden_size": dim, "intermediate_size": hidden_dim,
                  "num_hidden_layers": layers, "num_attention_heads": n_heads, "num_key_value_heads": n_kv_heads, "head_dim": head_dim,
                  "window_size": window, "sliding_window_pattern": pattern, "max_position_embeddings": seq_len, "rms_norm_eps": eps,
                  "vocab_size": vocab_size, "tie_word_embeddings": shared, "bos_token_id": 1, "eos_token_id": 1, "pad_token_id": 3,
                  "rope_theta": theta, "rope_local_theta": local_theta, "rope_scaling_factor": factor, "scale_embedding": False,
                  "linear_type": "normal", "image_feature_size": None, "image_token_id": None, "image_proj_type": "linear"}
    if factor != 1:
        config["initial_context_length"] = original
    return tensors, config


# ------------------------------------------------------------------------------------- Phi-3 (T258)
def phi3_model(dim=64, hidden_dim=96, layers=2, n_heads=4, n_kv_heads=2, vocab_size=320, seq_len=24, window=None,
               rotary=1.0, shared=False, seed=0, eps=1e-5, theta=10000.0, scaling=None, original=None, spread=0.3):
    """Random Hugging Face tensors of a tiny Phi-3, with the names and shapes of microsoft/Phi-3-mini-4k-instruct's
    model.safetensors (q, k and v in one matrix, self_attn.qkv_proj: q's rows, then k's, then v's; the gate and the up
    of the FFN in one, mlp.gate_up_proj: the gate's rows first), and its config.json as Phi3Config reads it. window: its
    sliding_window (None: none said). rotary: its partial_rotary_factor (Phi-4 mini's 0.75; the heads are 16 wide, so
    that three quarters of one are whole pairs). scaling: its rope_scaling (T258.2: longrope's), original: its
    original_max_position_embeddings at the top, as Phi-3's and Phi-4 mini's say it."""
    rng = np.random.default_rng(seed)
    normal = lambda *shape: (rng.standard_normal(shape) * spread).astype(np.float32)
    around = lambda *shape: (1.0 + rng.standard_normal(shape) * spread).astype(np.float32)
    head = dim // n_heads
    tensors = {"model.embed_tokens.weight": normal(vocab_size, dim), "model.norm.weight": around(dim)}
    for layer in range(layers):
        p = f"model.layers.{layer}."
        tensors[p + "input_layernorm.weight"] = around(dim)
        tensors[p + "self_attn.qkv_proj.weight"] = normal((n_heads + 2 * n_kv_heads) * head, dim)
        tensors[p + "self_attn.o_proj.weight"] = normal(dim, n_heads * head)
        tensors[p + "post_attention_layernorm.weight"] = around(dim)
        tensors[p + "mlp.gate_up_proj.weight"] = normal(2 * hidden_dim, dim)
        tensors[p + "mlp.down_proj.weight"] = normal(dim, hidden_dim)
    if not shared:
        tensors["lm_head.weight"] = normal(vocab_size, dim)
    config = {"model_type": "phi3", "architectures": ["Phi3ForCausalLM"], "hidden_size": dim, "intermediate_size": hidden_dim,
                  "num_hidden_layers": layers, "num_attention_heads": n_heads, "num_key_value_heads": n_kv_heads,
                  "hidden_act": "silu", "max_position_embeddings": seq_len, "rms_norm_eps": eps, "rope_theta": theta,
                  "rope_scaling": scaling, "sliding_window": window, "vocab_size": vocab_size, "tie_word_embeddings": shared,
                  "attention_bias": False, "bos_token_id": 1, "eos_token_id": 2, "pad_token_id": 2}
    if rotary != 1.0:
        config["partial_rotary_factor"] = rotary
    if original is not None:
        config["original_max_position_embeddings"] = original
    return tensors, config


# ------------------------------------------------------------------------------------- BitNet b1.58 (T283)
# the matrices a BitNet's file holds packed with a scale beside them, by their names
BITNET_MATRICES = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj",
                   "mlp.up_proj", "mlp.down_proj")


def bitnet_pack(codes):
    """A ternary matrix (rows, columns) of -1, 0 and 1 as microsoft/bitnet-b1.58-2B-4T holds it (transformers'
    pack_weights(), written again from its form): (rows / 4, columns) of bytes, the code of row i rows / 4 + r (the
    value + 1) in bits 2 i and 2 i + 1 of byte row r."""
    quarter = codes.shape[0] // 4
    packed = np.zeros((quarter, codes.shape[1]), dtype=np.uint8)
    for i in range(4):
        packed |= (codes[i * quarter:(i + 1) * quarter] + 1).astype(np.uint8) << np.uint8(2 * i)
    return packed


def bitnet_model(dim=128, hidden_dim=256, layers=2, n_heads=4, n_kv_heads=2, head_dim=64, vocab_size=320, seq_len=24,
                 shared=True, seed=0, eps=1e-5, theta=500000.0, zeros=0.3, spread=0.3):
    """Random Hugging Face tensors of a tiny BitNet b1.58, with the names, shapes and types of
    microsoft/bitnet-b1.58-2B-4T's model.safetensors (every matrix packed four values a byte, U8, with its scale beside
    it, weight_scale: a bfloat16 of one value; the norms of what o_proj and down_proj read, attn_sub_norm and
    ffn_sub_norm), and its config.json. Returns (tensors, codes, config): codes, every matrix's ternary values and
    scale by its name (what the file's bytes and scale say). The widths are whole groups of 128 (the ternary dtype's),
    and the heads fill twice the stream. zeros: how many of a matrix's values are 0."""
    rng = np.random.default_rng(seed)
    normal = lambda *shape: (rng.standard_normal(shape) * spread).astype(np.float32)
    around = lambda *shape: (1.0 + rng.standard_normal(shape) * spread).astype(np.float32)
    tensors, codes = {"model.embed_tokens.weight": normal(vocab_size, dim), "model.norm.weight": around(dim)}, {}
    shapes = {"self_attn.q_proj": (n_heads * head_dim, dim), "self_attn.k_proj": (n_kv_heads * head_dim, dim),
              "self_attn.v_proj": (n_kv_heads * head_dim, dim), "self_attn.o_proj": (dim, n_heads * head_dim),
              "mlp.gate_proj": (hidden_dim, dim), "mlp.up_proj": (hidden_dim, dim), "mlp.down_proj": (dim, hidden_dim)}
    for layer in range(layers):
        p = f"model.layers.{layer}."
        tensors[p + "input_layernorm.weight"] = around(dim)
        tensors[p + "post_attention_layernorm.weight"] = around(dim)
        tensors[p + "self_attn.attn_sub_norm.weight"] = around(n_heads * head_dim)
        tensors[p + "mlp.ffn_sub_norm.weight"] = around(hidden_dim)
        for name in BITNET_MATRICES:
            values = rng.choice(np.array([-1, 0, 1], dtype=np.int8), size=shapes[name], p=[(1 - zeros) / 2, zeros, (1 - zeros) / 2])
            # (a number a bfloat16 holds as it is, as the file's are; small, so that what a matrix gives is about 1)
            scale = np.float32(int(rng.integers(2, 9)) / 64)
            codes[p + name] = (values, scale)
            # (the scale first: the published file has every float before every byte)
            tensors[p + name + ".weight_scale"] = np.array([scale], dtype=np.float32)
            tensors[p + name + ".weight"] = bitnet_pack(values)
    if not shared:
        tensors["lm_head.weight"] = normal(vocab_size, dim)
    config = {"model_type": "bitnet", "architectures": ["BitNetForCausalLM"], "hidden_size": dim, "intermediate_size": hidden_dim,
                  "num_hidden_layers": layers, "num_attention_heads": n_heads, "num_key_value_heads": n_kv_heads, "head_dim": head_dim,
                  "hidden_act": "relu2", "max_position_embeddings": seq_len, "rms_norm_eps": eps, "rope_theta": theta,
                  "vocab_size": vocab_size, "tie_word_embeddings": shared, "bos_token_id": 0, "eos_token_id": 1,
                  "quantization_config": {"quant_method": "bitnet", "linear_class": "autobitlinear",
                                       "quantization_mode": "offline"}}
    return tensors, codes, config


# ------------------------------------------------------------------------------------- Gemma 4 (T331)
def gemma4_model(dim=32, hidden_dim=64, kinds="sslssl", n_heads=4, n_kv_heads=1, head_dim=16, wide_head=32, window=4,
                 vocab_size=320, seq_len=24, shared=True, seed=0, eps=1e-6, theta=1000000.0, local_theta=100.0,
                 proportion=0.25, softcap=30.0, whole=False, sharing=0, double=False, per_layer=0):
    """Random Hugging Face tensors of a tiny Gemma 4 (its language model), with the names and shapes of
    google/gemma-4-E2B-it's model.safetensors at 3e22461f (whole: "model.language_model." in front, as there; else
    "model.", the language model saved alone), and its config.json (whole: the whole model's, whose text_config it
    is). kinds: a letter a layer, s for a sliding-attention layer and l for a full-attention one, whose heads are
    wide_head (head_dim the others'). T330: the last sharing layers read another's keys and values (their own k, v and
    norms are in the file all the same, as the published ones' are), and where double their FFN is twice as wide. There
    is an embedding of every layer of per_layer values (T329: hidden_size_per_layer_input; 0, none). The norms are around
    1 (the model multiplies by the weight itself), and every layer's layer_scalar a number of its own."""
    rng = np.random.default_rng(seed)
    normal = lambda *shape: (rng.standard_normal(shape) * 0.3).astype(np.float32)
    around = lambda *shape: (1.0 + rng.standard_normal(shape) * 0.3).astype(np.float32)
    m = "model.language_model." if whole else "model."
    tensors = {m + "embed_tokens.weight": normal(vocab_size, dim), m + "norm.weight": around(dim)}
    if per_layer:
        tensors.update({m + "embed_tokens_per_layer.weight": normal(vocab_size, len(kinds) * per_layer),
                        m + "per_layer_model_projection.weight": normal(len(kinds) * per_layer, dim),
                        m + "per_layer_projection_norm.weight": around(per_layer)})
    for layer, kind in enumerate(kinds):
        p, size = f"{m}layers.{layer}.", wide_head if kind == "l" else head_dim
        for norm in ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"):
            tensors[f"{p}{norm}.weight"] = around(dim)
        tensors[p + "self_attn.q_proj.weight"] = normal(n_heads * size, dim)
        tensors[p + "self_attn.k_proj.weight"] = normal(n_kv_heads * size, dim)
        tensors[p + "self_attn.v_proj.weight"] = normal(n_kv_heads * size, dim)
        tensors[p + "self_attn.o_proj.weight"] = normal(dim, n_heads * size)
        tensors[p + "self_attn.q_norm.weight"] = around(size)
        tensors[p + "self_attn.k_norm.weight"] = around(size)
        hidden = 2 * hidden_dim if double and layer >= len(kinds) - sharing else hidden_dim
        tensors[p + "mlp.gate_proj.weight"] = normal(hidden, dim)
        tensors[p + "mlp.up_proj.weight"] = normal(hidden, dim)
        tensors[p + "mlp.down_proj.weight"] = normal(dim, hidden)
        if per_layer:
            tensors[p + "per_layer_input_gate.weight"] = normal(per_layer, dim)
            tensors[p + "per_layer_projection.weight"] = normal(dim, per_layer)
            tensors[p + "post_per_layer_input_norm.weight"] = around(dim)
        tensors[p + "layer_scalar"] = (0.5 + rng.random(1)).astype(np.float32)
    if not shared:
        tensors["lm_head.weight"] = normal(vocab_size, dim)
    text = {"model_type": "gemma4_text", "hidden_size": dim, "intermediate_size": hidden_dim, "num_hidden_layers": len(kinds),
                "num_attention_heads": n_heads, "num_key_value_heads": n_kv_heads, "head_dim": head_dim, "global_head_dim": wide_head,
                "hidden_activation": "gelu_pytorch_tanh", "sliding_window": window, "max_position_embeddings": seq_len,
                "rms_norm_eps": eps, "vocab_size": vocab_size, "vocab_size_per_layer_input": vocab_size, "attention_bias": False,
                "final_logit_softcapping": softcap, "use_bidirectional_attention": None, "attention_k_eq_v": False,
                "enable_moe_block": False, "num_global_key_value_heads": None, "num_kv_shared_layers": sharing,
                "hidden_size_per_layer_input": per_layer, "use_double_wide_mlp": double, "tie_word_embeddings": shared,
                "bos_token_id": 2, "eos_token_id": 1, "pad_token_id": 0,
                "layer_types": ["sliding_attention" if kind == "s" else "full_attention" for kind in kinds],
                "rope_parameters": {"full_attention": {"rope_type": "proportional", "partial_rotary_factor": proportion,
                                                    "rope_theta": theta},
                                 "sliding_attention": {"rope_type": "default", "rope_theta": local_theta}}}
    config = {"model_type": "gemma4", "architectures": ["Gemma4ForConditionalGeneration"], "text_config": text} if whole else text
    return tensors, config


# ------------------------------------------------------------------------------------------- the engine's file
try:
    from made_up_blocks import (
        BLOCK_SCALES as BLOCK_SCALES,
    )
    from made_up_blocks import (
        VALUED as VALUED,
    )
    from made_up_blocks import (
        checkpoint as checkpoint,
    )
    from made_up_blocks import (
        drawn_blocks as drawn_blocks,
    )
    from made_up_blocks import (
        iq2_blocks as iq2_blocks,
    )
    from made_up_blocks import (
        iq_rest_blocks as iq_rest_blocks,
    )
    from made_up_blocks import (
        nearest as nearest,
    )
    from made_up_blocks import (
        q2k_blocks as q2k_blocks,
    )
    from made_up_blocks import (
        q4k_blocks as q4k_blocks,
    )
    from made_up_blocks import (
        valued_blocks as valued_blocks,
    )
except ImportError:
    from tests.make.made_up_blocks import (
        BLOCK_SCALES as BLOCK_SCALES,
    )
    from tests.make.made_up_blocks import (
        VALUED as VALUED,
    )
    from tests.make.made_up_blocks import (
        checkpoint as checkpoint,
    )
    from tests.make.made_up_blocks import (
        drawn_blocks as drawn_blocks,
    )
    from tests.make.made_up_blocks import (
        iq2_blocks as iq2_blocks,
    )
    from tests.make.made_up_blocks import (
        iq_rest_blocks as iq_rest_blocks,
    )
    from tests.make.made_up_blocks import (
        nearest as nearest,
    )
    from tests.make.made_up_blocks import (
        q2k_blocks as q2k_blocks,
    )
    from tests.make.made_up_blocks import (
        q4k_blocks as q4k_blocks,
    )
    from tests.make.made_up_blocks import (
        valued_blocks as valued_blocks,
    )


def tensors_of(data, form=None):
    """{a row's name: its values} of a float32 checkpoint, read back by the same rows."""
    header, offset, tensors = struct.unpack_from("<7i", data, 0), 28, {}
    for row in tensor_rows(header, form):
        tensors[row.name] = np.frombuffer(data, dtype=np.float32, count=int(np.prod(row.shape)), offset=offset).reshape(row.shape)
        offset += tensors[row.name].nbytes
    assert offset == len(data), "the file is not a float32 checkpoint of this header and form"
    return tensors


# ---- what the values are
def named(weights):
    """The values a dict has under the rows' names."""
    return lambda row: weights[row.name]


def uniform(seed, low=-0.2, high=0.2):
    """Small random numbers for every tensor, of one stream in file order."""
    rng = np.random.default_rng(seed)
    return lambda row: rng.uniform(low, high, row.shape)


# the vectors of a file that are biases, by the rows' names: every other vector is the weight of a norm
BIASES = ("bq", "bk", "bv", "bo", "b1", "b2", "ln_att_bias", "ln_ffn_bias", "ln_final_bias")


def drawn(seed=0, outliers=0, spread=7, calm=False, ternary=False, binary=False):
    """The values of the made-up models the GPU is checked on (tests/gpu/gpu-check.ts), of one stream in file order: a
    matrix is 0.3 N; the weight of a norm is 1 + 0.03 N, a bias 0.3 N (T154, T187: around 0 as the matrices are, or
    the biases of every layer are nearly the same and 8 bits hide a GPU that reads layer 0's in every layer).
    outliers (T226): that many weights of the final norm are 12 (GPT-2's are 12 to 17 times the others, T92), so that
    the engine takes their channels apart in the classifier (llm.outlier_channels), at channels 0, spread,
    2 spread, ... (mod dim: the T232 review's spread of 37 puts some in every group of 128 of a dim of 256).
    calm (T226's review): the layers' matrices at 0.1 and the norms' weights 1 +- 0.3, see the head of gpu-check/models.ts.
    ternary (T232): every group of 128 along a row of a matrix keeps the signs of its larger values (about two thirds)
    times one scale of its own, the rest are 0 (ternarized()'s, below), which the ternary dtype stores as they are.
    binary (T634): every group of 128 along a row of a matrix keeps the signs of all its values times one scale of its
    own, which the binary dtype (and the ternary one) stores as they are."""
    rng = np.random.default_rng(seed)

    def tensor(row):
        values = (rng.standard_normal(row.shape) * 0.3).astype(np.float32)
        if row.role == VECTOR:
            # (T334.2's review: a Gemma 4's number of a layer, 0.25 to about 1.5, where 1 + 0.03 N let a step that left it
            # out of the layers past the block's pass as a near tie: run 44654104559. The same numbers drawn)
            if row.name == "layer_scale":
                return (0.25 + 2 * np.abs(values)).astype(np.float32)
            values = values if row.name in BIASES else 1.0 + values * (1.0 if calm else 0.1)
            if outliers and row.name == "rms_final_weight":
                values[np.arange(outliers) * spread % row.shape[-1]] = 12.0
            # (T271.2: a Qwen3.5's decay is -exp(A_log), below 0: one over 1 grows the state token after token, and
            # 149 tokens make it an infinity. The same numbers, below 0: no other value is drawn otherwise)
            if row.name == "decay":
                values = -values
            return values.astype(np.float32)
        if calm and row.per is not None:
            values = values / 3  # a layer's matrix (the embedding, the positions and the classifier: as they are)
        if ternary:
            groups = values.reshape(-1, 128)
            cut = np.quantile(np.abs(groups), 1 / 3, axis=1, keepdims=True)
            # (T533: a float16, as PQ2_0 holds it: the ternary dtype keeps its scales so)
            d = (np.abs(groups).mean(axis=1, keepdims=True) * rng.uniform(0.5, 1.5, (len(groups), 1))).astype(np.float16).astype(np.float32)
            values = (np.sign(groups) * (np.abs(groups) > cut) * d).astype(np.float32).reshape(row.shape)
        if binary:
            groups = values.reshape(-1, 128)
            d = (np.abs(groups).mean(axis=1, keepdims=True) * rng.uniform(0.5, 1.5, (len(groups), 1))).astype(np.float16).astype(np.float32)
            values = (np.where(groups < 0, -1.0, 1.0) * d).astype(np.float32).reshape(row.shape)
        return values
    return tensor


def quantized(dim=64, hidden=128, layers=2, heads=4, kv_heads=2, vocab=320, seq_len=256, seed=0, dtype="int8", outliers=0,
              calm=False, spread=7, valued=False, **form):
    """A made-up checkpoint of drawn()'s values in a quantized dtype (int8 as quantize.py writes one, int6 of T98,
    ternary of T230, binary of T634: the signs of drawn()'s values) and its tokenizer.bin: grouped-query attention unless kv_heads says otherwise. form:
    llm.FORM's keys (arch, bias, qk_norm, head_dim ...). A negative vocab (the header's own way of saying so):
    a classifier apart from the embedding."""
    tensor = drawn(seed, outliers, spread, calm, ternary=dtype == "ternary", binary=dtype == "binary")
    # (T547.2.3: valued, the form's rows of Q4_K blocks quantized from values: valued_blocks())
    blocks = valued_blocks(seed + 1, 0.1 if calm else 0.3) if valued else None
    return checkpoint((dim, hidden, layers, heads, kv_heads, vocab, seq_len), form, dtype, tensor=tensor, blocks=blocks), numbered(abs(vocab))


# ---- a Llama's, from synthetic_weights()
def header_of(config):
    """The 7 ints of synthetic_weights()'s configuration (a negative vocabulary: a classifier of its own)."""
    return (config["dim"], config["hidden_dim"], config["n_layers"], config["n_heads"], config["n_kv_heads"],
            config["vocab_size"] if config["shared"] else -config["vocab_size"], config["seq_len"])


def settings_of(header):
    """synthetic_weights()'s configuration of a Llama with this header, whose heads fill dim."""
    dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len = header
    head_size = dim // n_heads
    return {"dim": dim, "hidden_dim": hidden_dim, "n_layers": n_layers, "n_heads": n_heads, "n_kv_heads": n_kv_heads,
                "vocab_size": abs(vocab_size), "seq_len": seq_len, "head_size": head_size, "q_dim": n_heads * head_size,
                "kv_dim": n_kv_heads * head_size, "shared": vocab_size > 0}


def pack_checkpoint(config, weights):
    """The float32 checkpoint of synthetic_weights()'s weights: llama2.c's file."""
    return checkpoint(header_of(config), {"head_dim": config["head_size"]}, "float32", tensor=named(weights))


# ------------------------------------------------------------------------------------------- tokenizers
def numbered(count):
    """A tokenizer.bin of count pieces <0>, <1>, ...: for a model nobody reads the text of."""
    return pack_tokenizer([(0.0, f"<{i}>".encode()) for i in range(count)])


def unigram(count):
    """A tokenizer.json of count pieces w0, w1, ..., the same."""
    return json.dumps({"added_tokens": [], "model": {"type": "Unigram", "unk_id": 0,
                       "vocab": [[f"w{i}", -float(i)] for i in range(count)]}}).encode()


def pack_tokenizer(pieces):
    """llama2.c's tokenizer.bin: max piece length, then (score, length, bytes) per piece."""
    out = [struct.pack("<i", max(len(text) for _, text in pieces))]
    out += [struct.pack("<fi", score, len(text)) + text for score, text in pieces]
    return b"".join(out)


def tiny_vocab(vocab_size=320):
    """A vocabulary of that many pieces: <unk>, byte fallbacks, then words and characters.

    Byte and control pieces get the unmatchable score convert_hf.py writes, so they never match text directly.
    """
    pieces = [(-1e9, b"<unk>"), (-1e9, b"<s>"), (-1e9, b"</s>")]
    pieces += [(-1e9, b"<0x%02X>" % byte) for byte in range(256)]
    words = [" ", " the", " cat", " s", "a", "t", "o", "n", "e", "h", "c", " a", " o",
             "流", "行", "、", " 流行り", "Ａ", "!", "?", " \n", "\n", " hello", " world",
             " he", "l", "w", "r", "d", " t", "i", "g", "猫", " 猫", "り"]
    for i, word in enumerate(words):
        pieces.append((-float(i) * 0.5, word.encode("utf-8")))
    assert len(pieces) <= vocab_size, "the vocabulary does not fit"
    while len(pieces) < vocab_size:  # padding rows, never matchable
        pieces.append((-1e9, b"<pad%d>" % len(pieces)))
    return pieces[:vocab_size]


# ------------------------------------------------------------------------------------------- a model as files
def files(out, tensors, config, dtype, seq_len, vocab, metadata=None):
    """<out>.bin, <out>.tokenizer.bin and <out>.json (as tests/perplexity_prepare.py writes them) of the model Hugging
    Face would publish as these tensors and this config.json, converted the way the page converts them
    (llama2_convert.Conversion), for the checks of forward.js that take a model by its files. vocab: the pieces of its
    vocabulary. metadata: more of the safetensors header's __metadata__ (T237: a rotated basis)."""
    import llama2_convert  # (here and not above: everything else of this file needs the engine alone)
    file = safetensors_file(tensors, metadata=metadata)
    size = struct.unpack("<Q", file[:8])[0]
    conversion = llama2_convert.Conversion(file[8:8 + size].decode(), 8 + size, json.dumps(config), unigram(vocab),
                                           "tokenizer.json", dtype=dtype, max_seq_len=seq_len, start=8 + size)
    conversion.feed(file[8 + size:])
    conversion.finish()
    Path(f"{out}.bin").write_bytes(bytes(conversion.checkpoint))
    Path(f"{out}.tokenizer.bin").write_bytes(conversion.tokenizer)
    Path(f"{out}.json").write_text(json.dumps(conversion.options))
    print(f"{out}.bin: {len(conversion.checkpoint)} bytes ({dtype}), {json.dumps(conversion.options)}")
