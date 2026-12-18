"""T841.1, T1528, T3009.1: Qwen4 (`qwen4exp` / `qwen4_moe`) converter family and safe MTP tensor filtering."""

from __future__ import annotations

import operator
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from engine.layout import gated_residual_form, linear_form, moe_form, ngram_ple_form, sparse_attn_form

from convert.families.family import Family, refuse, rotary_dim, same
from convert.families.llama import GGUF_NAMES
from convert.families.llama import check as llama_check
from convert.families.moe import (
    GGUF_MOE_LAYER,
    QWEN35_MOE,
    moe_from_config,
    moe_gguf_config,
    qwen35_moe_defaults,
    qwen35_moe_sources,
)
from convert.families.qwen35 import QWEN35_GGUF_LAYER, qwen35_gguf_config, qwen35_gguf_marks
from convert.families.qwen35 import language_model as qwen35_language_model
from convert.families.qwen35 import linear as qwen35_linear

VALID_NGRAM_PLE_QUANTS: frozenset[str] = frozenset({"int8", "int4"})
NGRAM_PLE_QUANT_MAP: dict[str, str] = {
    "int8": "int8",
    "int4": "int4",
    "f32": "int8",
    "f16": "int8",
    "bf16": "int8",
    "q8_0": "int8",
    "q4_0": "int4",
    "q4_k": "int4",
    "iq4_xs": "int4",
    "tq1_0": "int4",
    "tq2_0": "int4",
}
NGRAM_PLE_GGML_ID_MAP: dict[int, str] = {
    0: "f32",
    1: "f16",
    2: "q4_0",
    8: "q8_0",
    12: "q4_k",
    23: "iq4_xs",
    30: "bf16",
    34: "tq1_0",
    35: "tq2_0",
}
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


def normalize_ngram_ple_quant(raw_quant: Any) -> str:
    """Normalize `ngram_ple.quant` (canonical name, GGML name, or GGML type ID) to `int8` or `int4`."""
    if isinstance(raw_quant, str):
        mapped = NGRAM_PLE_QUANT_MAP.get(raw_quant.strip().lower())
        if mapped is not None:
            return mapped
    elif not isinstance(raw_quant, bool):
        try:
            ggml_id = operator.index(raw_quant)
        except TypeError:
            pass
        else:
            name = NGRAM_PLE_GGML_ID_MAP.get(ggml_id)
            if name is not None:
                return NGRAM_PLE_QUANT_MAP[name]
    supported = ", ".join(sorted(NGRAM_PLE_QUANT_MAP))
    supported_ids = ", ".join(str(k) for k in sorted(NGRAM_PLE_GGML_ID_MAP))
    refuse(
        f"its GGUF metadata has unsupported ngram_ple.quant ({raw_quant!r}); "
        f"expected one of [{supported}] or GGML type IDs [{supported_ids}]"
    )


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
    raw_gate_type = key("ssm.output_gate_type", None)
    cfg["output_gate_type"] = str(raw_gate_type) if raw_gate_type is not None else "sigmoid"

    # T3009.1: Exclude MTP (nextn) layers from the main layer count (`block_count` includes `nextn_predict_layers`).
    raw_nextn = key("nextn_predict_layers", None)
    if raw_nextn is not None and "mtp_num_hidden_layers" not in cfg:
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
        quant = normalize_ngram_ple_quant(key("ngram_ple.quant", "int8"))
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
            "quant": quant,
        }
    # T3009.3, T3009.4, T3014: Enable checkpoint weight slots when the GGUF carries HC / shared_gate / indexer / PLE tensors,
    # inferring shapes cleanly even when metadata keys are omitted (aligned with `qwen4_enrich_form_from_source`).
    if isinstance(tensors, Mapping):
        n_main = cfg.get("num_hidden_layers")

        def _tshape(name: str) -> tuple[int, ...] | None:
            entry = tensors.get(name)
            if isinstance(entry, Mapping) and "shape" in entry:
                return tuple(int(v) for v in entry["shape"])
            return None

        if "output_hc_norm.weight" in tensors or "blk.0.hc_attn_norm.weight" in tensors:
            if "gated_residual" in cfg:
                cfg["gated_residual"] = {**cfg["gated_residual"], "hyper_connections": True}
            else:
                dim = int(cfg.get("hidden_size") or 0)
                norm_s = _tshape("output_hc_norm.weight") or _tshape("blk.0.hc_attn_norm.weight")
                streams = (
                    norm_s[0] // dim
                    if (norm_s and dim > 0 and norm_s[0] % dim == 0 and norm_s[0] // dim >= 2)
                    else 4
                )
                down_s = _tshape("output_hc_down.weight")
                up_s = _tshape("blk.0.hc_attn_up.weight")
                di_s = _tshape("blk.0.hc_attn_down_inject.weight")
                if down_s and len(down_s) >= 1 and down_s[0] >= 1:
                    rank = down_s[0]
                elif up_s and len(up_s) >= 2 and up_s[1] >= 1:
                    rank = up_s[1]
                elif di_s and len(di_s) >= 1 and di_s[0] > streams:
                    rank = di_s[0] - streams
                else:
                    rank = 256
                cfg["gated_residual"] = {"streams": streams, "rank": rank, "hyper_connections": True}

        if "blk.0.ffn_gate_inp_shexp.weight" in tensors:
            cfg["moe_shared_gate"] = True

        idx_layers = sorted(
            int(name.split(".")[1])
            for name in tensors
            if name.startswith("blk.")
            and name.endswith(".indexer.q_proj.weight")
            and len(name.split(".")) == 5
            and name.split(".")[1].isdigit()
            and (not isinstance(n_main, int) or int(name.split(".")[1]) < n_main)
        )
        if idx_layers:
            if "sparse_attn" in cfg:
                cfg["sparse_attn"] = {**cfg["sparse_attn"], "weights": True}
            else:
                first_idx = idx_layers[0]
                k_s = _tshape(f"blk.{first_idx}.indexer.k_proj.weight")
                q_s = _tshape(f"blk.{first_idx}.indexer.q_proj.weight")
                idx_dim = (
                    k_s[0]
                    if (k_s and k_s[0] >= 1)
                    else _parse_int(
                        key("attention.indexer.key_length", 128),
                        "attention.indexer.key_length",
                        min_value=1,
                        max_value=MAX_SPARSE_DIM,
                    )
                )
                idx_heads = (
                    q_s[0] // idx_dim
                    if (q_s and idx_dim > 0 and q_s[0] >= idx_dim and q_s[0] % idx_dim == 0)
                    else 4
                )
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
                top_blocks = _parse_int(
                    key("attention.indexer.top_k", 2048),
                    "attention.indexer.top_k",
                    min_value=1,
                    max_value=MAX_SPARSE_TOP_BLOCKS,
                )
                cfg["sparse_attn"] = {
                    "index_heads": idx_heads,
                    "index_dim": idx_dim,
                    "block_size": compress_ratio,
                    "top_blocks": top_blocks,
                    "weights": True,
                }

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
                key_entry = tensors.get(f"blk.{ple_conv_layers[0]}.ple_key.weight")
                if key_entry is not None and len(key_entry["shape"]) >= 2:
                    proj_dim = int(key_entry["shape"][1])
                    if proj_dim != embed_dim:
                        ngram_cfg["proj_dim"] = proj_dim
                for opt_key in ("heads_per_ngram", "head_vocab_sizes", "head_offsets", "layer_multipliers"):
                    if opt_key in ple_meta:
                        ngram_cfg[opt_key] = ple_meta[opt_key]
                cfg["ngram_ple"] = ngram_cfg

    return cfg


# T3009.3, T3009.4: Qwen4 GGUF tensor name mapping extending Qwen3.5 MoE with HC, shared_gate, Indexer & N-gram PLE.
QWEN4_GGUF_NAMES: dict[str, str] = {
    **GGUF_NAMES,
    "per_layer_token_embd.weight": "model.embed_tokens_per_layer.weight",
    "output_hc_norm.weight": "model.output_hc.norm.weight",
    "output_hc_down.weight": "model.output_hc.down.weight",
    "output_hc_up.weight": "model.output_hc.up.weight",
}

QWEN4_GGUF_LAYER: dict[str, str] = {
    **{k: v for k, v in QWEN35_GGUF_LAYER.items() if k not in ("ffn_gate", "ffn_up", "ffn_down")},
    **GGUF_MOE_LAYER,
    "ffn_gate_inp_shexp": "mlp.shared_expert_gate",
    "hc_attn_norm": "hc_attn.norm",
    "hc_attn_down_inject": "hc_attn.down_inject",
    "hc_attn_up": "hc_attn.up",
    "hc_ffn_norm": "hc_ffn.norm",
    "hc_ffn_down_inject": "hc_ffn.down_inject",
    "hc_ffn_up": "hc_ffn.up",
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


def qwen4_defaults(config: Mapping[str, Any]) -> dict[str, Any]:
    """T3009.4: Qwen4 config defaults (Qwen3.5 MoE defaults + sigmoid linear-attention norm gate + HF Qwen4 fields)."""
    merged: dict[str, Any] = dict(qwen35_moe_defaults(config))
    if merged.get("output_gate_type") is None:
        merged["output_gate_type"] = "sigmoid"
    if merged.get("gated_residual") is None and merged.get("hc_count") is not None:
        merged["gated_residual"] = {
            "streams": int(merged["hc_count"]),
            "rank": int(merged.get("hc_lowrank", 256)),
        }
    if merged.get("sparse_attn") is None and merged.get("indexer_n_heads") is not None:
        merged["sparse_attn"] = {
            "index_heads": int(merged["indexer_n_heads"]),
            "index_dim": int(merged.get("indexer_head_dim", 128)),
            "block_size": int(merged.get("indexer_compress_ratio", 4)),
            "top_blocks": int(merged.get("indexer_budget", 2048)),
        }
    return merged


def qwen4_check(config: Mapping[str, Any]) -> None:
    """T3009.4: Validate Qwen4 MoE config (allows sigmoid linear-attention norm gating alongside silu/swish)."""
    if not isinstance(config, Mapping):
        refuse(f"config must be a mapping, got {type(config).__name__}")
    llama_check(config)
    lin = linear_form(qwen35_linear(config))
    layers = config.get("num_hidden_layers")
    if not isinstance(layers, int) or isinstance(layers, bool) or layers <= 0:
        refuse("it has no usable layers")
    if lin is not None and layers < lin["every"]:
        refuse("it has no full-attention layer")
    if rotary_dim(config) < 2:
        refuse("it rotates none of each head")
    if config.get("mlp_only_layers") or config.get("attn_output_gate") is False:
        refuse("its layers are not the ones of a Qwen4")
    gate_type = config.get("output_gate_type")
    effective_gate = "sigmoid" if gate_type is None else gate_type
    if effective_gate not in ("silu", "swish", "sigmoid"):
        refuse(f"its linear-attention layers gate their norm with {effective_gate}, not silu or sigmoid")
    moe_from_config(config)


def qwen4_gguf_marks(config: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """T3009.3: Qwen3.5 GGUF marks plus depthwise axis insertion for `ple_conv1d.weight`."""
    marks = qwen35_gguf_marks(config)
    marks["ple_conv1d.weight"] = {"axis": 1}
    return marks


def qwen4_moe_form(config: Mapping[str, Any]) -> dict[str, Any]:
    """T3009.4: Qwen4 MoE form with optional shared_gate flag."""
    m = moe_from_config(config)
    assert m is not None
    if config.get("moe_shared_gate") and m["shared"] > 0:
        updated = moe_form({**m, "shared_gate": True})
        assert updated is not None
        return updated
    return m


def qwen4_gated_residual_form(config: Mapping[str, Any]) -> dict[str, Any] | None:
    raw = config.get("gated_residual")
    return gated_residual_form(raw) if raw is not None else None


def qwen4_sparse_attn_form(config: Mapping[str, Any]) -> dict[str, Any] | None:
    raw = config.get("sparse_attn")
    return sparse_attn_form(raw) if raw is not None else None


def qwen4_ngram_ple_form(config: Mapping[str, Any]) -> dict[str, Any] | None:
    raw = config.get("ngram_ple")
    return ngram_ple_form(raw) if raw is not None else None


def qwen4_enrich_form_from_source(config: Mapping[str, Any], source: Any, form: dict[str, Any]) -> None:
    """T3009.4: Detect Qwen4 checkpoint weight slots (HC, shared_gate, sparse indexer, N-gram PLE) from source tensors."""
    tensors = getattr(source, "tensors", source)
    if not isinstance(tensors, Mapping):
        return
    source = tensors
    base = "model.language_model." if "model.language_model.embed_tokens.weight" in source else "model."
    n_layers = int(config["num_hidden_layers"])
    dim = int(config["hidden_size"])

    def _shape(name: str) -> tuple[int, ...] | None:
        entry = source.get(name)
        if isinstance(entry, Mapping) and "shape" in entry:
            return tuple(int(v) for v in entry["shape"])
        return None

    # 1. Hyper-Connections
    if (base + "output_hc.norm.weight") in source or (base + "layers.0.hc_attn.norm.weight") in source:
        gr = dict(form.get("gated_residual") or {})
        if "streams" not in gr:
            norm_s = _shape(base + "output_hc.norm.weight") or _shape(base + "layers.0.hc_attn.norm.weight")
            gr["streams"] = (norm_s[0] // dim) if (norm_s and norm_s[0] % dim == 0) else int(config.get("hc_count", 4))
        if "rank" not in gr:
            down_s = _shape(base + "output_hc.down.weight")
            gr["rank"] = down_s[0] if down_s else int(config.get("hc_lowrank", 256))
        gr["hyper_connections"] = True
        form["gated_residual"] = gated_residual_form(gr)

    # 2. Shared expert scalar sigmoid gate
    if (base + "layers.0.mlp.shared_expert_gate.weight") in source and form.get("moe") and form["moe"]["shared"] > 0:
        form["moe"] = moe_form({**form["moe"], "shared_gate": True})

    # 3. Sparse Attention Indexer weights
    prefix_layers = base + "layers."
    idx_suffix = ".self_attn.indexer.q_proj.weight"
    idx_layers = sorted(
        int(name[len(prefix_layers) : -len(idx_suffix)])
        for name in source
        if name.startswith(prefix_layers)
        and name.endswith(idx_suffix)
        and name[len(prefix_layers) : -len(idx_suffix)].isdigit()
        and int(name[len(prefix_layers) : -len(idx_suffix)]) < n_layers
    )
    if idx_layers:
        sa = dict(form.get("sparse_attn") or {})
        if not sa:
            k_s = _shape(f"{prefix_layers}{idx_layers[0]}.self_attn.indexer.k_proj.weight")
            q_s = _shape(f"{prefix_layers}{idx_layers[0]}.self_attn.indexer.q_proj.weight")
            idx_dim = k_s[0] if k_s else int(config.get("indexer_head_dim", 128))
            idx_heads = (q_s[0] // idx_dim) if (q_s and idx_dim > 0) else int(config.get("indexer_n_heads", 4))
            sa = {
                "index_heads": idx_heads,
                "index_dim": idx_dim,
                "block_size": int(config.get("indexer_compress_ratio", 4)),
                "top_blocks": int(config.get("indexer_budget", 2048)),
            }
        sa["weights"] = True
        form["sparse_attn"] = sparse_attn_form(sa)

    # 4. N-gram PLE weights
    emb_name = base + "embed_tokens_per_layer.weight"
    if emb_name in source:
        conv_suffix = ".ple.conv1d.weight"
        ple_layers = sorted(
            int(name[len(prefix_layers) : -len(conv_suffix)])
            for name in source
            if name.startswith(prefix_layers)
            and name.endswith(conv_suffix)
            and name[len(prefix_layers) : -len(conv_suffix)].isdigit()
            and int(name[len(prefix_layers) : -len(conv_suffix)]) < n_layers
        )
        if ple_layers:
            emb_s = _shape(emb_name)
            conv_s = _shape(f"{prefix_layers}{ple_layers[0]}{conv_suffix}")
            key_s = _shape(f"{prefix_layers}{ple_layers[0]}.ple.key.weight")
            existing = dict(form.get("ngram_ple") or {})
            raw_ple = config.get("ple")
            ple_meta: Mapping[str, Any] = raw_ple if isinstance(raw_ple, Mapping) else {}
            buckets = emb_s[0] if emb_s else int(existing.get("buckets", 1))
            embed_dim = emb_s[1] if (emb_s and len(emb_s) >= 2) else int(existing.get("embed_dim", dim))
            conv_k = conv_s[-1] if conv_s else int(existing.get("conv_kernel", config.get("ple_conv_kernel_size", 4)))
            ngram_cfg: dict[str, Any] = {
                **existing,
                "n": int(existing.get("n", ple_meta.get("ngram_size", config.get("ngram_size", 3)))),
                "buckets": buckets,
                "dim": dim,
                "embed_dim": embed_dim,
                "target_layer": ple_layers[0],
                "layers": ple_layers,
                "conv_kernel": conv_k,
                "quant": str(existing.get("quant", "int8")),
                "weights": True,
            }
            if key_s and len(key_s) >= 2 and key_s[1] != embed_dim:
                ngram_cfg["proj_dim"] = key_s[1]
            for opt_key in ("heads_per_ngram", "head_vocab_sizes", "head_offsets", "layer_multipliers"):
                if opt_key not in ngram_cfg and opt_key in ple_meta:
                    ngram_cfg[opt_key] = ple_meta[opt_key]
            form["ngram_ple"] = ngram_ple_form(ngram_cfg)


def qwen4_sources(d: Any, prefix: str, rotary: int) -> dict[str, tuple[str, Any]]:
    """T3009.3, T3009.4: Qwen4 source mapping extending Qwen3.5 MoE with HC, shared_gate, Indexer & N-gram PLE."""
    sources = dict(qwen35_moe_sources(d, prefix, rotary))
    base = prefix[len("split:"):] if prefix.startswith("split:") else prefix
    layer = base + "layers.{}."
    if d.gated_residual and d.gated_residual.get("hyper_connections"):
        sources.update({
            "hc_attn_norm": (layer + "hc_attn.norm.weight", None),
            "hc_attn_down_inject": (layer + "hc_attn.down_inject.weight", None),
            "hc_attn_up": (layer + "hc_attn.up.weight", None),
            "hc_ffn_norm": (layer + "hc_ffn.norm.weight", None),
            "hc_ffn_down_inject": (layer + "hc_ffn.down_inject.weight", None),
            "hc_ffn_up": (layer + "hc_ffn.up.weight", None),
            "output_hc_norm": (base + "output_hc.norm.weight", None),
            "output_hc_down": (base + "output_hc.down.weight", None),
            "output_hc_up": (base + "output_hc.up.weight", None),
        })
    if d.moe and d.moe.get("shared_gate"):
        sources["moe_shared_gate"] = (layer + "mlp.shared_expert_gate.weight", None)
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
    check=qwen4_check,
    after=qwen4_defaults,
    form={
        **QWEN35_MOE.form,
        "moe": qwen4_moe_form,
        "gated_residual": qwen4_gated_residual_form,
        "sparse_attn": qwen4_sparse_attn_form,
        "ngram_ple": qwen4_ngram_ple_form,
    },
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
