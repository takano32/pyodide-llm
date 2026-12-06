"""T845.4.1: Amazon Ergo (`ergo`) converter family.

Architectural highlights:
- Hybrid Local/Global Attention: every 4th layer attends globally with NoPE; other layers use 512-token local window + RoPE
- Grouped-Query Attention with QK-Norm
- Sparse MoE (256 routed top-8 + 1 shared, squared ReLU, Sigmoid router + selection bias + routed_scaling_factor,
  per-expert RMSNorm, and layer-0 Dense MLP)
- Double RMSNorm + per-dim learned residual gates in FP32
"""

from convert.families.moe import QWEN3_MOE, moe_from_config, moe_gguf_config


def ergo_moe_from_config(config):
    """Extract Ergo MoE form parameters (sigmoid routing, scaling factor, per-expert norm, dense_layers)."""
    base = moe_from_config(config)
    if base is None:
        return None
    out = dict(base)
    out["router"] = str(config.get("router_type", "sigmoid"))
    out["routed_scaling_factor"] = float(config.get("routed_scaling_factor", 1.0))
    out["expert_norm"] = bool(config.get("expert_norm", True))
    dense = config.get("dense_layers")
    if dense is None:
        first_k = int(config.get("first_k_dense_replace", 1))
        dense = list(range(max(0, first_k)))
    out["dense_layers"] = [int(i) for i in dense]
    return out


def ergo_options(config):
    """Return Ergo layer attention options: every Nth layer is global NoPE, others use local sliding window."""
    n_layers = int(config.get("num_hidden_layers", 0))
    every = int(config.get("global_attention_interval", 4))
    window = int(config.get("sliding_window", 512))
    out = {}
    if n_layers > 0 and every >= 2:
        unturned = [i for i in range(n_layers) if (i + 1) % every == 0]
        local_layers = [i for i in range(n_layers) if (i + 1) % every != 0]
        if unturned:
            out["unturned"] = unturned
        if local_layers and window > 0:
            out["local"] = {"layers": local_layers, "window": window}
    return out


def ergo_gguf_config(key, tensors):
    cfg = moe_gguf_config(key, tensors)
    cfg["router_type"] = str(key("expert_gating_func", "sigmoid"))
    cfg["routed_scaling_factor"] = float(key("expert_weights_scale", 1.0))
    cfg["expert_norm"] = True
    cfg["first_k_dense_replace"] = int(key("leading_dense_block_count", 1))
    cfg["global_attention_interval"] = int(key("global_attention_interval", 4))
    cfg["sliding_window"] = int(key("attention.sliding_window", 512))
    return cfg


ERGO = QWEN3_MOE._replace(
    title="Ergo",
    form={"moe": ergo_moe_from_config},
    options=ergo_options,
    gguf="ergo",
    gguf_config=ergo_gguf_config,
)
