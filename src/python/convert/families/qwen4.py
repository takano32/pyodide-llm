"""T841.1, T1528, T3009.1: Qwen4 (`qwen4exp` / `qwen4_moe`) converter family and safe MTP tensor filtering."""

from __future__ import annotations

import operator
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from convert.families.family import Family, refuse, same
from convert.families.moe import QWEN35_MOE, moe_gguf_config
from convert.families.qwen35 import language_model as qwen35_language_model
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
MAX_NEXTN_LAYERS: int = 64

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


def _parse_int_seq(value: Any, field: str, *, min_value: int = 0, max_value: int | None = None) -> list[int]:
    if isinstance(value, (str, bytes, bytearray)):
        refuse(f"its GGUF metadata has invalid {field} ({value!r})")
    raw_seq: Any = value.tolist() if hasattr(value, "tolist") else value
    if not isinstance(raw_seq, Sequence):
        refuse(f"its GGUF metadata has invalid {field} ({value!r})")
    return [_parse_int(item, field, min_value=min_value, max_value=max_value) for item in raw_seq]


def is_mtp_tensor(name: str, *, num_hidden_layers: int | None = None) -> bool:
    """Return True if `name` is a Multi-Token Prediction (MTP / nextn) tensor that should be skipped by default.

    When `num_hidden_layers` is provided, any `blk.<idx>.*` tensor with `idx >= num_hidden_layers`
    (such as `blk.40.*` when `num_hidden_layers == 40` and `nextn_predict_layers == 1`) is also treated as MTP.
    """
    if not isinstance(name, str) or not name:
        return False
    if name.startswith(_MTP_PREFIXES):
        return True
    parts = name.split(".")
    if len(parts) >= 3 and parts[0] == "blk":
        if (
            num_hidden_layers is not None
            and not isinstance(num_hidden_layers, bool)
            and isinstance(num_hidden_layers, int)
            and num_hidden_layers > 0
            and parts[1].isdigit()
            and int(parts[1]) >= num_hidden_layers
        ):
            return True
        sub = parts[2]
        if sub in ("mtp", "nextn") or sub.startswith(_MTP_BLK_PREFIXES):
            return True
    return False


def qwen4_language_model(config: Mapping[str, Any]) -> dict[str, Any]:
    """T3009.1: Unwrap Qwen4 multimodal `text_config` (or `qwen4_moe_text`) to canonical `qwen4exp_text`."""
    if not isinstance(config, Mapping):
        refuse(f"config must be a mapping, got {type(config).__name__}")
    text = config.get("text_config")
    if isinstance(text, Mapping):
        unwrapped = qwen35_language_model(config)
        return {**unwrapped, "model_type": "qwen4exp_text"}
    if config.get("model_type") == "qwen4_moe_text":
        merged: dict[str, Any] = {**config, "model_type": "qwen4exp_text"}
        end = merged.get("eos_token_id")
        end = end[0] if isinstance(end, list) and end else end
        if merged.get("bos_token_id") is None and isinstance(end, int) and not isinstance(end, bool) and end >= 0:
            merged["bos_token_id"] = end
        return merged
    return config if isinstance(config, dict) else dict(config)


def qwen4_gguf_config(key: Callable[..., Any], tensors: Any) -> dict[str, Any]:
    """Extract Qwen4 (`qwen4exp`) config.json fields from GGUF metadata, reusing Qwen3.5 MoE metadata."""
    if not callable(key):
        refuse("its GGUF metadata reader is not callable")
    cfg: dict[str, Any] = moe_gguf_config(key, tensors, base_fn=qwen35_gguf_config)

    # T3009.1: Exclude MTP (nextn) layers from the main layer count (`block_count` includes `nextn_predict_layers`).
    raw_nextn = key("nextn_predict_layers", None)
    if raw_nextn is not None:
        nextn = _parse_int(raw_nextn, "nextn_predict_layers", min_value=0, max_value=MAX_NEXTN_LAYERS)
        cfg["mtp_num_hidden_layers"] = nextn
        if nextn > 0:
            blocks = _parse_int(cfg.get("num_hidden_layers"), "block_count", min_value=1)
            if blocks <= nextn:
                refuse(f"its GGUF metadata has block_count ({blocks}) <= nextn_predict_layers ({nextn})")
            cfg["num_hidden_layers"] = blocks - nextn

    # T3009.1: Real `qwen4exp.attention.indexer.*` schema, with legacy `sparse_attn.*` fallback.
    indexer_heads = key("attention.indexer.head_count", None)
    if indexer_heads is not None:
        compress_ratio = 4
        compress_ratios_raw = key("attention.compress_ratios", None)
        if compress_ratios_raw is not None:
            ratios = _parse_int_seq(
                compress_ratios_raw,
                "attention.compress_ratios",
                min_value=0,
                max_value=MAX_SPARSE_BLOCK_SIZE,
            )
            positive_ratios = [r for r in ratios if r > 0]
            if positive_ratios:
                compress_ratio = positive_ratios[0]
        cfg["sparse_attn"] = {
            "index_heads": _parse_int(
                indexer_heads,
                "attention.indexer.head_count",
                min_value=1,
                max_value=MAX_SPARSE_HEADS,
            ),
            "index_dim": _parse_int(
                key("attention.indexer.key_length", 128),
                "attention.indexer.key_length",
                min_value=1,
                max_value=MAX_SPARSE_DIM,
            ),
            "block_size": compress_ratio,
            "top_blocks": _parse_int(
                key("attention.indexer.top_k", 2048),
                "attention.indexer.top_k",
                min_value=1,
                max_value=MAX_SPARSE_TOP_BLOCKS,
            ),
        }
    else:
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

    # T3009.1: Real `qwen4exp.hyper_connection.*` schema, with legacy `gated_residual.*` fallback.
    hc_count = key("hyper_connection.count", None)
    if hc_count is not None:
        cfg["gated_residual"] = {
            "streams": _parse_int(
                hc_count,
                "hyper_connection.count",
                min_value=2,
                max_value=MAX_GATED_STREAMS,
            ),
            "rank": _parse_int(
                key("hyper_connection.low_rank", 256),
                "hyper_connection.low_rank",
                min_value=1,
                max_value=MAX_GATED_RANK,
            ),
        }
    else:
        gr_streams = key("gated_residual.streams", None)
        if gr_streams is not None:
            cfg["gated_residual"] = {
                "streams": _parse_int(gr_streams, "gated_residual.streams", min_value=2, max_value=MAX_GATED_STREAMS),
                "rank": _parse_int(
                    key("gated_residual.rank", 256), "gated_residual.rank", min_value=1, max_value=MAX_GATED_RANK
                ),
            }

    # T3009.1: Real `qwen4exp.ple.*` schema.
    ple_layers_raw = key("ple.layers", None)
    ple_ngram_raw = key("ple.ngram_size", None)
    ple_vocab_raw = key("ple.head_vocab_sizes", None)
    if ple_layers_raw is not None or ple_ngram_raw is not None or ple_vocab_raw is not None:
        ple_cfg: dict[str, Any] = {
            "ngram_size": _parse_int(
                3 if ple_ngram_raw is None else ple_ngram_raw,
                "ple.ngram_size",
                min_value=1,
                max_value=MAX_NGRAM_N,
            ),
        }
        if ple_layers_raw is not None:
            ple_cfg["layers"] = _parse_int_seq(
                ple_layers_raw, "ple.layers", min_value=0, max_value=MAX_NGRAM_TARGET_LAYER
            )
        ple_conv = key("ple.conv_kernel", None)
        if ple_conv is not None:
            ple_cfg["conv_kernel"] = _parse_int(ple_conv, "ple.conv_kernel", min_value=1, max_value=MAX_NGRAM_N)
        ple_heads = key("ple.heads_per_ngram", None)
        if ple_heads is not None:
            ple_cfg["heads_per_ngram"] = _parse_int(
                ple_heads, "ple.heads_per_ngram", min_value=1, max_value=MAX_SPARSE_HEADS
            )
        ple_dim = key("embedding_length_per_layer_input", None)
        if ple_dim is not None:
            ple_cfg["embed_dim"] = _parse_int(
                ple_dim, "embedding_length_per_layer_input", min_value=1, max_value=MAX_NGRAM_DIM
            )
        if ple_vocab_raw is not None:
            ple_cfg["head_vocab_sizes"] = _parse_int_seq(
                ple_vocab_raw, "ple.head_vocab_sizes", min_value=1, max_value=MAX_NGRAM_BUCKETS
            )
        ple_offsets_raw = key("ple.head_offsets", None)
        if ple_offsets_raw is not None:
            ple_cfg["head_offsets"] = _parse_int_seq(ple_offsets_raw, "ple.head_offsets", min_value=0)
        ple_mults_raw = key("ple.layer_multipliers", None)
        if ple_mults_raw is not None:
            ple_cfg["layer_multipliers"] = _parse_int_seq(ple_mults_raw, "ple.layer_multipliers", min_value=1)
        ple_eos = key("ple.eos_token_id", None)
        if ple_eos is not None:
            ple_cfg["eos_token_id"] = _parse_int(ple_eos, "ple.eos_token_id", min_value=0)
        ple_img = key("ple.image_token_id", None)
        if ple_img is not None:
            ple_cfg["image_token_id"] = _parse_int(ple_img, "ple.image_token_id", min_value=0)
        cfg["ple"] = ple_cfg

    # Legacy `ngram_ple.*` schema (preserved for backwards compatibility).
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
    before=qwen4_language_model,
    after=same,
    gguf=None,
)
