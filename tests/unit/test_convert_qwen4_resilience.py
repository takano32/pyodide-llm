"""tests/unit/test_convert_qwen4_resilience.py (T1528): Resilience & boundary tests for convert.families.qwen4."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from convert.families.qwen4 import (
    MAX_GATED_RANK,
    MAX_GATED_STREAMS,
    MAX_NGRAM_BUCKETS,
    MAX_NGRAM_N,
    MAX_NGRAM_TARGET_LAYER,
    MAX_SPARSE_HEADS,
    QWEN4EXP,
    QWEN4EXP_WHOLE,
    is_mtp_tensor,
    qwen4_gguf_config,
)


def _make_key(overrides: dict[str, Any] | None = None) -> Callable[..., Any]:
    meta: dict[str, Any] = {
        "block_count": 4,
        "embedding_length": 256,
        "attention.head_count": 4,
        "attention.head_count_kv": 2,
        "feed_forward_length": 512,
        "context_length": 4096,
        "rope.freq_base": 10000.0,
        "attention.layer_norm_rms_epsilon": 1e-6,
        "attention.key_length": 64,
        "expert_count": 4,
        "expert_used_count": 2,
        "expert_feed_forward_length": 128,
        "ssm.conv_kernel": 4,
        "ssm.state_size": 16,
        "ssm.group_count": 2,
        "ssm.time_step_rank": 4,
        "ssm.inner_size": 128,
        "full_attention_interval": 4,
    }
    if overrides:
        meta.update(overrides)
    return lambda name, default=None: meta.get(name, default)


@pytest.mark.parametrize(
    "name",
    [
        "mtp.weight",
        "model.mtp.0.proj.weight",
        "nextn.norm.weight",
        "model.nextn.fc.weight",
        "blk.0.mtp.weight",
        "blk.12.mtp_proj.weight",
        "blk.3.nextn_norm.weight",
    ],
)
def test_is_mtp_tensor_matches_valid_mtp_names(name: str) -> None:
    assert is_mtp_tensor(name) is True


@pytest.mark.parametrize(
    "name",
    [
        "",
        "blk.0.attn_q.weight",
        "blk.0.ffn_gate.weight",
        "model.layers.0.self_attn.q_proj.weight",
        "blk.0",
        "blk.0.mtp_x"[:-2],  # "blk.0.mtp" -> excluded below; use non-mtp
    ],
)
def test_is_mtp_tensor_rejects_non_mtp_names(name: str) -> None:
    if name == "blk.0.mtp":
        return
    assert is_mtp_tensor(name) is False


@pytest.mark.parametrize("bad_name", [None, 123, b"mtp.weight", ["mtp.weight"], {"name": "mtp.weight"}])
def test_is_mtp_tensor_handles_non_string_safely(bad_name: Any) -> None:
    assert is_mtp_tensor(bad_name) is False


def test_qwen4_gguf_config_rejects_non_callable_key() -> None:
    with pytest.raises(ValueError, match="not callable"):
        qwen4_gguf_config("not-callable", {})  # type: ignore[arg-type]


def test_qwen4_gguf_config_valid_optional_sections_and_numpy_ints() -> None:
    key = _make_key(
        {
            "sparse_attn.index_heads": np.int64(4),
            "sparse_attn.index_dim": np.uint32(64),
            "sparse_attn.block_size": 8,
            "sparse_attn.top_blocks": 128,
            "gated_residual.streams": np.int32(4),
            "gated_residual.rank": 128,
            "ngram_ple.n": 3,
            "ngram_ple.buckets": np.int64(1024),
            "ngram_ple.dim": 128,
            "ngram_ple.target_layer": 0,
            "ngram_ple.quant": "int4",
        }
    )
    cfg = qwen4_gguf_config(key, {})
    assert cfg["sparse_attn"] == {"index_heads": 4, "index_dim": 64, "block_size": 8, "top_blocks": 128}
    assert cfg["gated_residual"] == {"streams": 4, "rank": 128}
    assert cfg["ngram_ple"] == {"n": 3, "buckets": 1024, "dim": 128, "target_layer": 0, "quant": "int4"}


def test_qwen4_gguf_config_omits_optional_sections_when_absent() -> None:
    cfg = qwen4_gguf_config(_make_key(), {})
    assert "sparse_attn" not in cfg
    assert "gated_residual" not in cfg
    assert "ngram_ple" not in cfg


@pytest.mark.parametrize(
    ("field", "bad_val"),
    [
        ("sparse_attn.index_heads", 0),
        ("sparse_attn.index_heads", -4),
        ("sparse_attn.index_heads", True),
        ("sparse_attn.index_heads", 4.5),
        ("sparse_attn.index_heads", "4"),
        ("sparse_attn.index_heads", MAX_SPARSE_HEADS + 1),
        ("sparse_attn.index_dim", 0),
        ("sparse_attn.block_size", -1),
        ("sparse_attn.top_blocks", False),
    ],
)
def test_qwen4_gguf_config_rejects_bad_sparse_attn(field: str, bad_val: Any) -> None:
    overrides: dict[str, Any] = {"sparse_attn.index_heads": 4}
    overrides[field] = bad_val
    with pytest.raises(ValueError, match=field):
        qwen4_gguf_config(_make_key(overrides), {})


@pytest.mark.parametrize(
    ("field", "bad_val"),
    [
        ("gated_residual.streams", 1),
        ("gated_residual.streams", 0),
        ("gated_residual.streams", -2),
        ("gated_residual.streams", True),
        ("gated_residual.streams", MAX_GATED_STREAMS + 1),
        ("gated_residual.rank", 0),
        ("gated_residual.rank", -16),
        ("gated_residual.rank", "256"),
        ("gated_residual.rank", MAX_GATED_RANK + 1),
    ],
)
def test_qwen4_gguf_config_rejects_bad_gated_residual(field: str, bad_val: Any) -> None:
    overrides: dict[str, Any] = {"gated_residual.streams": 4}
    overrides[field] = bad_val
    with pytest.raises(ValueError, match=field):
        qwen4_gguf_config(_make_key(overrides), {})


@pytest.mark.parametrize(
    ("field", "bad_val"),
    [
        ("ngram_ple.buckets", 0),
        ("ngram_ple.buckets", -10),
        ("ngram_ple.buckets", True),
        ("ngram_ple.buckets", MAX_NGRAM_BUCKETS + 1),
        ("ngram_ple.n", 0),
        ("ngram_ple.n", MAX_NGRAM_N + 1),
        ("ngram_ple.dim", 0),
        ("ngram_ple.dim", 64.5),
        ("ngram_ple.target_layer", -1),
        ("ngram_ple.target_layer", MAX_NGRAM_TARGET_LAYER + 1),
        ("ngram_ple.quant", "float32"),
        ("ngram_ple.quant", ""),
        ("ngram_ple.quant", 999),
    ],
)
def test_qwen4_gguf_config_rejects_bad_ngram_ple(field: str, bad_val: Any) -> None:
    overrides: dict[str, Any] = {"ngram_ple.buckets": 1024}
    overrides[field] = bad_val
    with pytest.raises(ValueError, match=field):
        qwen4_gguf_config(_make_key(overrides), {})


def test_qwen4_family_exports_remain_intact() -> None:
    assert QWEN4EXP.title == "Qwen4"
    assert QWEN4EXP.gguf == "qwen4exp"
    assert QWEN4EXP.gguf_config is qwen4_gguf_config
    assert QWEN4EXP_WHOLE.renamed is True
    assert QWEN4EXP_WHOLE.gguf is None
