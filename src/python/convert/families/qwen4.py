"""T841.1, T1528, T3009.1: Qwen4 (`qwen4exp` / `qwen4_moe`) converter family and safe MTP tensor filtering."""

from __future__ import annotations

import operator
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from engine.layout import ngram_ple_form, sparse_attn_form

from convert.families.family import Family, refuse, same
from convert.families.llama import GGUF_NAMES
from convert.families.moe import GGUF_MOE_LAYER, QWEN35_MOE, moe_gguf_config, qwen35_moe_sources
from convert.families.qwen35 import QWEN35_GGUF_LAYER, qwen35_gguf_config, qwen35_gguf_marks
from convert.families.qwen35 import language_model as qwen35_language_model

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
    # T3009.3: Enable checkpoint weight slots only when the GGUF actually carries indexer / N-gram PLE tensors.
    if isinstance(tensors, Mapping):
        n_main = cfg.get("num_hidden_layers")
        has_indexer_weights = any(
            name.startswith("blk.")
            and name.endswith(".indexer.q_proj.weight")
            and len(name.split(".")) == 5
            and name.split(".")[1].isdigit()
            and (not isinstance(n_main, int) or int(name.split(".")[1]) < n_main)
            for name in tensors
        )
        if has_indexer_weights and "sparse_attn" in cfg:
            cfg["sparse_attn"] = {**cfg["sparse_attn"], "weights": True}

        if "per_layer_token_embd.weight" in tensors:
            ple_conv_layers = sorted(
                int(name.split(".")[1])
                for name in tensors
                if name.startswith("blk.")
                and name.endswith(".ple_conv1d.weight")
                and len(name.split(".")) == 4
                and name.split(".")[1].isdigit()
                and (not isinstance(n_main, int) or int(name.split(".")[1]) < n_main)
            )
            if ple_conv_layers:
                emb_shape = tensors["per_layer_token_embd.weight"]["shape"]
                buckets = int(emb_shape[0])
                embed_dim = int(emb_shape[1]) if len(emb_shape) >= 2 else int(cfg["hidden_size"])
                conv_shape = tensors[f"blk.{ple_conv_layers[0]}.ple_conv1d.weight"]["shape"]
                inferred_conv_k = int(conv_shape[-1])
                ple_meta = cfg.get("ple", {})
                target_layers = list(ple_meta.get("layers") or ple_conv_layers)
                ngram_cfg: dict[str, Any] = {
                    **(cfg.get("ngram_ple") or {}),
                    "n": int(ple_meta.get("ngram_size", (cfg.get("ngram_ple") or {}).get("n", 3))),
                    "buckets": buckets,
                    "dim": int(cfg["hidden_size"]),
                    "embed_dim": embed_dim,
                    "target_layer": int(target_layers[0]),
                    "layers": target_layers,
                    "conv_kernel": int(ple_meta.get("conv_kernel", inferred_conv_k)),
                    "quant": str((cfg.get("ngram_ple") or {}).get("quant", "int8")),
                    "weights": True,
                }
                for opt_key in ("heads_per_ngram", "head_vocab_sizes", "head_offsets", "layer_multipliers"):
                    if opt_key in ple_meta:
                        ngram_cfg[opt_key] = ple_meta[opt_key]
                cfg["ngram_ple"] = ngram_cfg

    return cfg


# T3009.3: Qwen4 GGUF tensor name mapping extending Qwen3.5 MoE with Sparse Attention Indexer & N-gram PLE tensors.
QWEN4_GGUF_NAMES: dict[str, str] = {
    **GGUF_NAMES,
    "per_layer_token_embd.weight": "model.embed_tokens_per_layer.weight",
}

QWEN4_GGUF_LAYER: dict[str, str] = {
    **{k: v for k, v in QWEN35_GGUF_LAYER.items() if k not in ("ffn_gate", "ffn_up", "ffn_down")},
    **GGUF_MOE_LAYER,
    "indexer.q_proj.weight": "self_attn.indexer.q_proj.weight",
    "indexer.k_proj.weight": "self_attn.indexer.k_proj.weight",
    "indexer.q_norm.weight": "self_attn.indexer.q_norm.weight",
    "indexer.k_norm.weight": "self_attn.indexer.k_norm.weight",
    "ple_conv1d": "ple.conv1d",
    "ple_key": "ple.key",
    "ple_value": "ple.value",
    "ple_norm_conv": "ple.norm_conv",
    "ple_norm_key": "ple.norm_key",
    "ple_norm_query": "ple.norm_query",
}


def qwen4_gguf_marks(config: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """T3009.3: Qwen3.5 GGUF marks plus depthwise axis insertion for `ple_conv1d.weight`."""
    marks = qwen35_gguf_marks(config)
    marks["ple_conv1d.weight"] = {"axis": 1}
    return marks


def qwen4_sparse_attn_form(config: Mapping[str, Any]) -> dict[str, Any] | None:
    raw = config.get("sparse_attn")
    return sparse_attn_form(raw) if raw is not None else None


def qwen4_ngram_ple_form(config: Mapping[str, Any]) -> dict[str, Any] | None:
    raw = config.get("ngram_ple")
    return ngram_ple_form(raw) if raw is not None else None


def qwen4_sources(d: Any, prefix: str, rotary: int) -> dict[str, tuple[str, Any]]:
    """T3009.3: Qwen4 source mapping extending Qwen3.5 MoE with optional Sparse Indexer & N-gram PLE tensors."""
    sources = dict(qwen35_moe_sources(d, prefix, rotary))
    base = prefix[len("split:"):] if prefix.startswith("split:") else prefix
    layer = base + "layers.{}."
    if d.sparse_attn and d.sparse_attn.get("weights"):
        sources.update({
            "indexer_q": (layer + "self_attn.indexer.q_proj.weight", None),
            "indexer_k": (layer + "self_attn.indexer.k_proj.weight", None),
            "indexer_q_norm": (layer + "self_attn.indexer.q_norm.weight", None),
            "indexer_k_norm": (layer + "self_attn.indexer.k_norm.weight", None),
        })
    if d.ngram_ple and d.ngram_ple.get("weights"):
        sources.update({
            "ngram_ple_table": (base + "embed_tokens_per_layer.weight", None),
            "ple_conv1d": (layer + "ple.conv1d.weight", ("taps",)),
            "ple_key": (layer + "ple.key.weight", None),
            "ple_value": (layer + "ple.value.weight", None),
            "ple_norm_conv": (layer + "ple.norm_conv.weight", None),
            "ple_norm_key": (layer + "ple.norm_key.weight", None),
            "ple_norm_query": (layer + "ple.norm_query.weight", None),
        })
    return sources


QWEN4EXP: Family = QWEN35_MOE._replace(
    title="Qwen4",
    sources=qwen4_sources,
    form={**QWEN35_MOE.form, "sparse_attn": qwen4_sparse_attn_form, "ngram_ple": qwen4_ngram_ple_form},
    gguf="qwen4exp",
    gguf_config=qwen4_gguf_config,
    gguf_marks=qwen4_gguf_marks,
    gguf_names=(QWEN4_GGUF_NAMES, "model.layers.{}.", QWEN4_GGUF_LAYER),
)

QWEN4EXP_WHOLE: Family = QWEN4EXP._replace(
    renamed=True,
    before=qwen4_language_model,
    after=same,
    gguf=None,
)
