"""T841.1: Qwen4 (`qwen4exp`) converter family and safe Multi-Token Prediction (MTP) tensor filtering."""

from convert.families.moe import QWEN35_MOE, moe_gguf_config, qwen35_moe_language_model
from convert.families.qwen35 import qwen35_gguf_config


def is_mtp_tensor(name: str) -> bool:
    """Return True if `name` is a Multi-Token Prediction (MTP / nextn) tensor that should be skipped by default."""
    if name.startswith(("mtp.", "model.mtp.", "nextn.", "model.nextn.")):
        return True
    parts = name.split(".")
    if len(parts) >= 3 and parts[0] == "blk":
        sub = parts[2]
        if sub == "mtp" or sub.startswith(("mtp_", "nextn_")):
            return True
    return False


def qwen4_gguf_config(key, tensors):
    """Extract Qwen4 (`qwen4exp`) config.json fields from GGUF metadata, reusing Qwen3.5 MoE metadata."""
    cfg = moe_gguf_config(key, tensors, base_fn=qwen35_gguf_config)
    # Optional Qwen4-specific sparse attention / gated residual / n-gram PLE metadata if present
    idx_heads = key("sparse_attn.index_heads", None)
    if idx_heads is not None:
        cfg["sparse_attn"] = {
            "index_heads": int(idx_heads),
            "index_dim": int(key("sparse_attn.index_dim", 128)),
            "block_size": int(key("sparse_attn.block_size", 4)),
            "top_blocks": int(key("sparse_attn.top_blocks", 512)),
        }
    gr_streams = key("gated_residual.streams", None)
    if gr_streams is not None:
        cfg["gated_residual"] = {
            "streams": int(gr_streams),
            "rank": int(key("gated_residual.rank", 256)),
        }
    ple_buckets = key("ngram_ple.buckets", None)
    if ple_buckets is not None:
        cfg["ngram_ple"] = {
            "n": int(key("ngram_ple.n", 3)),
            "buckets": int(ple_buckets),
            "dim": int(key("ngram_ple.dim", cfg["hidden_size"])),
            "target_layer": int(key("ngram_ple.target_layer", 2)),
            "quant": str(key("ngram_ple.quant", "int8")),
        }
    return cfg


QWEN4EXP = QWEN35_MOE._replace(
    title="Qwen4",
    gguf="qwen4exp",
    gguf_config=qwen4_gguf_config,
)

QWEN4EXP_WHOLE = QWEN4EXP._replace(
    renamed=True,
    before=qwen35_moe_language_model,
    gguf=None,
)
