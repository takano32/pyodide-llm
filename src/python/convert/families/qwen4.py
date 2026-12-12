"""T841.1, T1528: Qwen4 (`qwen4exp`) converter family and safe Multi-Token Prediction (MTP) tensor filtering."""

from __future__ import annotations

import operator
from collections.abc import Callable
from typing import Any

from convert.families.family import Family, refuse
from convert.families.moe import QWEN35_MOE, moe_gguf_config, qwen35_moe_language_model
from convert.families.qwen35 import qwen35_gguf_config

VALID_NGRAM_PLE_QUANTS: frozenset[str] = frozenset({"int8", "int4"})
MAX_SPARSE_HEADS: int = 4096
MAX_SPARSE_DIM: int = 65536
MAX_SPARSE_BLOCK_SIZE: int = 65536
MAX_SPARSE_TOP_BLOCKS: int = 1_048_576
MAX_GATED_STREAMS: int = 1024
MAX_GATED_RANK: int = 65536
MAX_NGRAM_N: int = 32
MAX_NGRAM_BUCKETS: int = 100_000_000
MAX_NGRAM_DIM: int = 1_048_576
MAX_NGRAM_TARGET_LAYER: int = 4096

_MTP_PREFIXES: tuple[str, ...] = ("mtp.", "model.mtp.", "nextn.", "model.nextn.")
_MTP_BLK_PREFIXES: tuple[str, ...] = ("mtp_", "nextn_")


def _parse_int(value: Any, field: str, *, min_value: int = 1, max_value: int | None = None) -> int:
    if isinstance(value, bool):
        refuse(f"its GGUF metadata has invalid {field} ({value!r})")
    try:
        parsed = operator.index(value)
    except TypeError:
        refuse(f"its GGUF metadata has invalid {field} ({value!r})")
    if parsed < min_value or (max_value is not None and parsed > max_value):
        refuse(f"its GGUF metadata has out-of-range {field} ({parsed})")
    return parsed


def is_mtp_tensor(name: str) -> bool:
    """Return True if `name` is a Multi-Token Prediction (MTP / nextn) tensor that should be skipped by default."""
    if not isinstance(name, str) or not name:
        return False
    if name.startswith(_MTP_PREFIXES):
        return True
    parts = name.split(".")
    if len(parts) >= 3 and parts[0] == "blk":
        sub = parts[2]
        if sub == "mtp" or sub.startswith(_MTP_BLK_PREFIXES):
            return True
    return False


def qwen4_gguf_config(key: Callable[..., Any], tensors: Any) -> dict[str, Any]:
    """Extract Qwen4 (`qwen4exp`) config.json fields from GGUF metadata, reusing Qwen3.5 MoE metadata."""
    if not callable(key):
        refuse("its GGUF metadata reader is not callable")
    cfg: dict[str, Any] = moe_gguf_config(key, tensors, base_fn=qwen35_gguf_config)
    # Optional Qwen4-specific sparse attention / gated residual / n-gram PLE metadata if present
    idx_heads = key("sparse_attn.index_heads", None)
    if idx_heads is not None:
        cfg["sparse_attn"] = {
            "index_heads": _parse_int(idx_heads, "sparse_attn.index_heads", min_value=1, max_value=MAX_SPARSE_HEADS),
            "index_dim": _parse_int(
                key("sparse_attn.index_dim", 128), "sparse_attn.index_dim", min_value=1, max_value=MAX_SPARSE_DIM
            ),
            "block_size": _parse_int(
                key("sparse_attn.block_size", 4),
                "sparse_attn.block_size",
                min_value=1,
                max_value=MAX_SPARSE_BLOCK_SIZE,
            ),
            "top_blocks": _parse_int(
                key("sparse_attn.top_blocks", 512),
                "sparse_attn.top_blocks",
                min_value=1,
                max_value=MAX_SPARSE_TOP_BLOCKS,
            ),
        }
    gr_streams = key("gated_residual.streams", None)
    if gr_streams is not None:
        cfg["gated_residual"] = {
            "streams": _parse_int(gr_streams, "gated_residual.streams", min_value=2, max_value=MAX_GATED_STREAMS),
            "rank": _parse_int(
                key("gated_residual.rank", 256), "gated_residual.rank", min_value=1, max_value=MAX_GATED_RANK
            ),
        }
    ple_buckets = key("ngram_ple.buckets", None)
    if ple_buckets is not None:
        raw_quant = key("ngram_ple.quant", "int8")
        if not isinstance(raw_quant, str) or raw_quant not in VALID_NGRAM_PLE_QUANTS:
            refuse(f"its GGUF metadata has unsupported ngram_ple.quant ({raw_quant!r})")
        cfg["ngram_ple"] = {
            "n": _parse_int(key("ngram_ple.n", 3), "ngram_ple.n", min_value=1, max_value=MAX_NGRAM_N),
            "buckets": _parse_int(ple_buckets, "ngram_ple.buckets", min_value=1, max_value=MAX_NGRAM_BUCKETS),
            "dim": _parse_int(
                key("ngram_ple.dim", cfg.get("hidden_size")),
                "ngram_ple.dim",
                min_value=1,
                max_value=MAX_NGRAM_DIM,
            ),
            "target_layer": _parse_int(
                key("ngram_ple.target_layer", 2),
                "ngram_ple.target_layer",
                min_value=0,
                max_value=MAX_NGRAM_TARGET_LAYER,
            ),
            "quant": raw_quant,
        }
    return cfg


QWEN4EXP: Family = QWEN35_MOE._replace(
    title="Qwen4",
    gguf="qwen4exp",
    gguf_config=qwen4_gguf_config,
)

QWEN4EXP_WHOLE: Family = QWEN4EXP._replace(
    renamed=True,
    before=qwen35_moe_language_model,
    gguf=None,
)
