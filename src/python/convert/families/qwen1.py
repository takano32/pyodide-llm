# convert/families/qwen1.py (T618): Qwen v1 (config.json's model_type "qwen": QWenLMHeadModel, e.g. rinna/nekomata-7b).
# Uses the "llama" layout with bias=True (q/k/v biases from fused attn.c_attn.bias), RMSNorm (ln_1, ln_2, ln_f), and
# SwiGLU where mlp.w2 is the SiLU gate, mlp.w1 is the up projection, and mlp.c_proj is the down projection (each
# intermediate_size // 2 wide in config.json).
from convert.families.family import Family, refuse
from convert.families.llama import check, gguf_config


def qwen1_config(config):
    """T618: normalize Qwen v1 config.json keys to standard Llama converter keys. Twice is once."""
    inter = config.get("intermediate_size")
    if config.get("qwen1_half_ffn", True) and isinstance(inter, int) and not isinstance(inter, bool):
        inter = inter // 2
    n_heads = config.get("num_attention_heads")
    return {
        **config,
        "intermediate_size": inter,
        "qwen1_half_ffn": False,
        "num_key_value_heads": config.get("num_key_value_heads", n_heads),
        "rms_norm_eps": config.get("layer_norm_epsilon", config.get("rms_norm_eps", 1e-6)),
        "rope_theta": float(config.get("rotary_emb_base", config.get("rope_theta", 10000.0))),
        "max_position_embeddings": config.get("seq_length", config.get("max_position_embeddings", 8192)),
        "tie_word_embeddings": config.get("tie_word_embeddings", False),
        "eos_token_id": config.get("eos_token_id", 151643),
    }


def qwen1_check(config):
    """T618: check Qwen v1 config constraints supported by the engine."""
    check(config)
    if not config.get("no_bias", True):
        refuse("its output and MLP projections have biases")
    if float(config.get("rotary_pct", 1.0)) != 1.0:
        refuse("it turns only part of each head by RoPE")


def qwen1_sources(d, prefix, rotary):
    """T618: QWenLMHeadModel tensor names. c_attn is fused [Q, K, V] with bias; mlp.w2 is the SiLU gate and mlp.w1 is up."""
    of = lambda name, transform=None: ("transformer.h.{}." + name, transform)
    rows = d.q_dim + 2 * d.kv_dim
    return {
        "token_embedding_table": ("transformer.wte.weight", None),
        "rms_att_weight": of("ln_1.weight"),
        "wq": of("attn.c_attn.weight", (("rows", 0, d.q_dim, rows), ("permute", d.n_heads))),
        "wk": of("attn.c_attn.weight", (("rows", d.q_dim, d.q_dim + d.kv_dim, rows), ("permute", d.n_kv_heads))),
        "wv": of("attn.c_attn.weight", ("rows", d.q_dim + d.kv_dim, rows, rows)),
        "bq": of("attn.c_attn.bias", (("rows", 0, d.q_dim, rows), ("permute", d.n_heads))),
        "bk": of("attn.c_attn.bias", (("rows", d.q_dim, d.q_dim + d.kv_dim, rows), ("permute", d.n_kv_heads))),
        "bv": of("attn.c_attn.bias", ("rows", d.q_dim + d.kv_dim, rows, rows)),
        "wo": of("attn.c_proj.weight"),
        "rms_ffn_weight": of("ln_2.weight"),
        "w1": of("mlp.w2.weight"),
        "w2": of("mlp.c_proj.weight"),
        "w3": of("mlp.w1.weight"),
        "rms_final_weight": ("transformer.ln_f.weight", None),
        "wcls": ("lm_head.weight", None),
    }


def qwen1_gguf_config(key, tensors):
    """T618: llama.cpp GGUF metadata for Qwen v1 (feed_forward_length is already the halved width)."""
    config = gguf_config(key, tensors)
    config.update(qwen1_half_ffn=False, no_bias=True, rotary_pct=1.0)
    return config


QWEN1 = Family(
    "Qwen", "llama", qwen1_sources, qwen1_check, before=qwen1_config,
    form={"bias": lambda config: True},
    gguf="qwen", gguf_config=qwen1_gguf_config,
    gguf_names=(
        {"token_embd.weight": "transformer.wte.weight",
         "output_norm.weight": "transformer.ln_f.weight",
         "output.weight": "lm_head.weight"},
        "transformer.h.{}.",
        {"attn_norm": "ln_1", "ffn_norm": "ln_2",
         "attn_qkv": "attn.c_attn", "attn_output": "attn.c_proj",
         "ffn_gate": "mlp.w2", "ffn_up": "mlp.w1", "ffn_down": "mlp.c_proj"},
    ),
)
