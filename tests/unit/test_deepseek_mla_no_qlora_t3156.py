"""T3156.1.1 & T3156.1.2: DeepSeek-V2-Lite MLA (q_lora_rank=None) q_proj shape and empty UNCONVERTIBLE tests."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from convert.config import check_config, checkpoint_header, normalize
from convert.families.deepseek_mla import convert_mla_weights, extract_mla_config
from convert.families.family import head_size
from convert.plan import checkpoint_form, model_plan, source_shape
from convert.stream import Stream
from engine.layout import Dims, tensor_rows
from engine.mla import MlaCompressedKvCache, MlaConfig, mla_forward_step

ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = ROOT / "tests" / "eval"
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

import format_check


def _deepseek_v2_lite_config(*, num_hidden_layers: int = 1, vocab_size: int = 128) -> dict[str, Any]:
    return {
        "model_type": "deepseek_v2",
        "hidden_size": 2048,
        "intermediate_size": 10944,
        "num_hidden_layers": num_hidden_layers,
        "num_attention_heads": 16,
        "num_key_value_heads": 16,
        "qk_nope_head_dim": 128,
        "qk_rope_head_dim": 64,
        "v_head_dim": 128,
        "kv_lora_rank": 512,
        "q_lora_rank": None,
        "vocab_size": vocab_size,
        "max_position_embeddings": 163840,
        "hidden_act": "silu",
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "tie_word_embeddings": True,
    }


def _synthetic_header_for_plan(
    config: dict[str, Any],
    *,
    max_seq_len: int = 64,
) -> dict[str, dict[str, Any]]:
    norm = normalize(config)
    source_names: set[str] = set()
    header_tuple = checkpoint_header(norm, source_names, max_seq_len)
    form = checkpoint_form(norm, source_names)
    plan, shapes = model_plan(norm, source_names, header_tuple, form)
    layout_rows = tensor_rows(header_tuple, form)
    st_header: dict[str, dict[str, Any]] = {}
    offset = 0
    for parts, shape, row in zip(plan, shapes, layout_rows, strict=True):
        if not isinstance(parts, list):
            continue
        part_shape = shape[1:] if row.per is not None else shape
        for name, transform in parts:
            expected = list(source_shape(part_shape, transform))
            nbytes = 4 * int(np.prod(expected))
            st_header[name] = {
                "dtype": "F32",
                "shape": expected,
                "data_offsets": [offset, offset + nbytes],
            }
            offset += nbytes
    return st_header


def test_deepseek_v2_lite_no_qlora_derives_head_dim_and_q_proj_shape() -> None:
    raw = _deepseek_v2_lite_config(num_hidden_layers=2, vocab_size=256)

    # Unnormalized and normalized head_size both resolve qk_nope_head_dim + qk_rope_head_dim = 192.
    assert head_size(raw) == 192
    check_config(raw)

    norm = normalize(raw)
    assert norm["head_dim"] == 192
    assert normalize(norm)["head_dim"] == 192
    check_config(norm)

    source_names: set[str] = set()
    header = checkpoint_header(norm, source_names, max_seq_len=64)
    form = checkpoint_form(norm, source_names)
    assert form["arch"] == "deepseek_v2"
    assert form["head_dim"] == 192

    dims = Dims(header, form)
    assert dims.head_size == 192
    assert dims.q_dim == 3072

    plan, shapes = model_plan(norm, source_names, header, form)
    rows = tensor_rows(header, form)
    wq_idx = [r.name for r in rows].index("wq")
    assert shapes[wq_idx] == (2, 3072, 2048)
    wq_parts = plan[wq_idx]
    assert isinstance(wq_parts, list)
    assert wq_parts[0][0] == "model.layers.0.self_attn.q_proj.weight"
    assert source_shape(shapes[wq_idx][1:], wq_parts[0][1]) == (3072, 2048)


class _NoopSink:
    def open(self, *_args: object) -> None:
        pass

    def write(self, *_args: object) -> None:
        pass


def test_deepseek_v2_lite_stream_accepts_3072x2048_and_rejects_2048x2048() -> None:
    cfg = _deepseek_v2_lite_config(num_hidden_layers=1, vocab_size=64)
    st_header = _synthetic_header_for_plan(cfg, max_seq_len=32)
    assert st_header["model.layers.0.self_attn.q_proj.weight"]["shape"] == [3072, 2048]

    # Stream builds cleanly when q_proj.weight is (3072, 2048).
    stream = Stream(st_header, 0, cfg, "float32", max_seq_len=32, sink=_NoopSink())
    assert stream.head_size == 192
    assert stream.form["head_dim"] == 192

    # Legacy (2048, 2048) q_proj.weight is now rejected with the exact expected shape (3072, 2048).
    bad_header = {
        **st_header,
        "model.layers.0.self_attn.q_proj.weight": {
            **st_header["model.layers.0.self_attn.q_proj.weight"],
            "shape": [2048, 2048],
        },
    }
    with pytest.raises(ValueError, match=r"q_proj\.weight is \(2048, 2048\), not \(3072, 2048\)"):
        Stream(bad_header, 0, cfg, "float32", max_seq_len=32, sink=_NoopSink())


def test_deepseek_mla_with_qlora_rank_is_not_overridden() -> None:
    for model_type in ("deepseek_v2", "deepseek_v3"):
        cfg = {
            **_deepseek_v2_lite_config(num_hidden_layers=2, vocab_size=256),
            "model_type": model_type,
            "q_lora_rank": 1536,
        }
        assert head_size(cfg) == 128
        norm = normalize(cfg)
        assert "head_dim" not in norm
        check_config(norm)
        form = checkpoint_form(norm, set())
        assert form["head_dim"] == 0


def test_deepseek_mla_no_qlora_weight_convert_and_forward_step() -> None:
    raw_cfg = {
        "model_type": "deepseek_v2",
        "hidden_size": 32,
        "num_attention_heads": 4,
        "kv_lora_rank": 12,
        "q_lora_rank": None,
        "qk_nope_head_dim": 8,
        "qk_rope_head_dim": 4,
        "v_head_dim": 8,
        "rope_theta": 10000.0,
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 32,
    }
    parsed = extract_mla_config(raw_cfg)
    assert parsed["q_lora_rank"] is None
    cfg = MlaConfig(**parsed)
    rng = np.random.default_rng(3156)
    prefix = "model.layers.0.self_attn."
    tensors = {
        f"{prefix}q_proj.weight": rng.normal(0.0, 0.2, size=(4 * 12, 32)).astype(np.float32),
        f"{prefix}kv_a_proj_with_mqa.weight": rng.normal(0.0, 0.2, size=(12 + 4, 32)).astype(np.float32),
        f"{prefix}kv_a_layernorm.weight": np.ones((12,), dtype=np.float32),
        f"{prefix}kv_b_proj.weight": rng.normal(0.0, 0.2, size=(4 * (8 + 8), 12)).astype(np.float32),
        f"{prefix}o_proj.weight": rng.normal(0.0, 0.2, size=(32, 4 * 8)).astype(np.float32),
    }
    weights = convert_mla_weights(tensors, parsed, layer_idx=0)
    assert weights["w_q"].shape == (48, 32)

    cache = MlaCompressedKvCache(1, 16, cfg.kv_lora_rank, cfg.qk_rope_head_dim)
    out = mla_forward_step(rng.normal(0.0, 1.0, size=(32,)).astype(np.float32), 0, 0, cfg, weights, cache)
    assert out.shape == (32,)
    assert np.all(np.isfinite(out))


def test_format_check_unconvertible_is_empty() -> None:
    assert isinstance(format_check.UNCONVERTIBLE, dict)
    assert len(format_check.UNCONVERTIBLE) == 0
    assert "hf-deepseek-coder-v2-lite-base-q4" not in format_check.UNCONVERTIBLE


def test_deepseek_v2_lite_gguf_mla_and_hybrid_moe_stream_t3172() -> None:
    """T3172: Real DeepSeek-V2-Lite GGUF layout (MLA attn_kv_a_mqa/norm/b + layer 0 dense + layer 1+ MoE)."""
    from convert.gguf_mapping import gguf_model

    meta: dict[str, Any] = {
        "general.architecture": "deepseek2",
        "deepseek2.embedding_length": 2048,
        "deepseek2.feed_forward_length": 10944,
        "deepseek2.block_count": 2,
        "deepseek2.leading_dense_block_count": 1,
        "deepseek2.attention.head_count": 16,
        "deepseek2.attention.head_count_kv": 16,
        "deepseek2.attention.key_length": 192,
        "deepseek2.attention.value_length": 128,
        "deepseek2.attention.kv_lora_rank": 512,
        "deepseek2.attention.layer_norm_rms_epsilon": 1e-6,
        "deepseek2.context_length": 4096,
        "deepseek2.rope.dimension_count": 64,
        "deepseek2.rope.freq_base": 10000.0,
        "deepseek2.expert_count": 4,
        "deepseek2.expert_used_count": 2,
        "deepseek2.expert_feed_forward_length": 128,
        "deepseek2.expert_shared_count": 2,
        "deepseek2.expert_weights_scale": 1.0,
    }
    raw_tensors: dict[str, dict[str, Any]] = {}
    offset = 0

    def add(name: str, shape: list[int]) -> None:
        nonlocal offset
        nbytes = 4 * int(np.prod(shape))
        raw_tensors[name] = {"type": 0, "shape": shape, "offset": offset}
        offset += nbytes

    add("token_embd.weight", [64, 2048])
    add("output_norm.weight", [2048])
    add("output.weight", [64, 2048])
    for layer in range(2):
        add(f"blk.{layer}.attn_norm.weight", [2048])
        add(f"blk.{layer}.attn_q.weight", [3072, 2048])
        add(f"blk.{layer}.attn_kv_a_mqa.weight", [576, 2048])
        add(f"blk.{layer}.attn_kv_a_norm.weight", [512])
        add(f"blk.{layer}.attn_kv_b.weight", [4096, 512])
        add(f"blk.{layer}.attn_output.weight", [2048, 2048])
        add(f"blk.{layer}.ffn_norm.weight", [2048])
    # Layer 0: dense FFN
    add("blk.0.ffn_gate.weight", [10944, 2048])
    add("blk.0.ffn_up.weight", [10944, 2048])
    add("blk.0.ffn_down.weight", [2048, 10944])
    # Layer 1: MoE + 2 shared experts
    add("blk.1.ffn_gate_inp.weight", [4, 2048])
    add("blk.1.ffn_gate_exps.weight", [4, 128, 2048])
    add("blk.1.ffn_up_exps.weight", [4, 128, 2048])
    add("blk.1.ffn_down_exps.weight", [4, 2048, 128])
    add("blk.1.ffn_gate_shexp.weight", [256, 2048])
    add("blk.1.ffn_up_shexp.weight", [256, 2048])
    add("blk.1.ffn_down_shexp.weight", [2048, 256])

    header, gguf_cfg = gguf_model(meta, raw_tensors, 0)
    stream = Stream(header, 0, gguf_cfg, "float32", max_seq_len=32, sink=_NoopSink())
    assert stream.form["mla"] == {
        "kv_lora_rank": 512,
        "qk_nope_head_dim": 128,
        "qk_rope_head_dim": 64,
        "v_head_dim": 128,
    }
    assert stream.form["moe"]["dense_layers"] == [0]
    assert stream.form["moe"]["experts"] == 4
    assert stream.form["moe"]["shared"] == 2
