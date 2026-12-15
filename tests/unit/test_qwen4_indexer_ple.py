"""T3009.3 unit tests for Qwen4 Sparse Attention Indexer and N-gram PLE GGUF mapping, layout, and CPU runtime."""

from __future__ import annotations

import struct
from typing import Any

import numpy as np
import pytest
from convert.conversion import Conversion
from convert.gguf import gguf_model, gguf_read
from engine.layout import Dims, file_size, form_of
from engine.model import Llama
from engine.ngram_ple import qwen4_ple_embed, qwen4_ple_step
from engine.plan import forward_plan
from engine.sparse_attn import aggregate_key_blocks, project_indexer_qk, select_sparse_blocks, sparse_attention

from tests.unit.test_qwen4 import _pack_gguf_str, _pack_i32_array, _pack_kv, _pack_u64_array


def _build_qwen4_indexer_ple_gguf(
    *,
    include_indexer: bool = True,
    include_ple: bool = True,
    seed: int = 19,
) -> bytes:
    """Build a synthetic `qwen4exp` GGUF carrying optional Sparse Attention Indexer and N-gram PLE tensors."""
    dim = 32
    vocab = 16
    n_layers = 8
    n_heads = 4
    n_kv = 2
    head_dim = 8
    experts = 4
    top_k = 2
    expert_dim = 16
    shared_dim = 16
    conv_k = 4
    key_heads = 2
    val_heads = 2
    key_dim = 8
    val_dim = 8
    kv_dim = n_kv * head_dim
    q_dim = n_heads * head_dim
    qkv_lin = 2 * key_heads * key_dim + val_heads * val_dim
    z_lin = val_heads * val_dim

    idx_heads = 4
    idx_dim = 8
    ple_buckets = 24
    ple_embed_dim = 12
    ple_conv_k = 3
    ple_layers = [1]

    kv_items = [
        _pack_kv("general.architecture", 8, _pack_gguf_str("qwen4exp")),
        _pack_kv("qwen4exp.embedding_length", 4, struct.pack("<I", dim)),
        _pack_kv("qwen4exp.feed_forward_length", 4, struct.pack("<I", expert_dim)),
        _pack_kv("qwen4exp.block_count", 4, struct.pack("<I", n_layers)),
        _pack_kv("qwen4exp.attention.head_count", 4, struct.pack("<I", n_heads)),
        _pack_kv("qwen4exp.attention.head_count_kv", 4, struct.pack("<I", n_kv)),
        _pack_kv("qwen4exp.attention.key_length", 4, struct.pack("<I", head_dim)),
        _pack_kv("qwen4exp.attention.layer_norm_rms_epsilon", 6, struct.pack("<f", 1e-6)),
        _pack_kv("qwen4exp.context_length", 4, struct.pack("<I", 64)),
        _pack_kv("qwen4exp.rope.freq_base", 6, struct.pack("<f", 10000.0)),
        _pack_kv("qwen4exp.rope.dimension_count", 4, struct.pack("<I", head_dim // 2)),
        _pack_kv("qwen4exp.full_attention_interval", 4, struct.pack("<I", 4)),
        _pack_kv("qwen4exp.ssm.conv_kernel", 4, struct.pack("<I", conv_k)),
        _pack_kv("qwen4exp.ssm.state_size", 4, struct.pack("<I", key_dim)),
        _pack_kv("qwen4exp.ssm.group_count", 4, struct.pack("<I", key_heads)),
        _pack_kv("qwen4exp.ssm.time_step_rank", 4, struct.pack("<I", val_heads)),
        _pack_kv("qwen4exp.ssm.inner_size", 4, struct.pack("<I", val_heads * val_dim)),
        _pack_kv("qwen4exp.expert_count", 4, struct.pack("<I", experts)),
        _pack_kv("qwen4exp.expert_used_count", 4, struct.pack("<I", top_k)),
        _pack_kv("qwen4exp.expert_feed_forward_length", 4, struct.pack("<I", expert_dim)),
        _pack_kv("qwen4exp.expert_shared_feed_forward_length", 4, struct.pack("<I", shared_dim)),
        _pack_kv("tokenizer.ggml.model", 8, _pack_gguf_str("gpt2")),
        _pack_kv("tokenizer.ggml.pre", 8, _pack_gguf_str("qwen2")),
        _pack_kv("tokenizer.ggml.tokens", 9, struct.pack("<IQ", 8, vocab) + b"".join(_pack_gguf_str(tok) for tok in (["a", "b", "ab"] + [f"t{i}" for i in range(3, vocab)]))),
        _pack_kv("tokenizer.ggml.merges", 9, struct.pack("<IQ", 8, 1) + _pack_gguf_str("a b")),
        _pack_kv("tokenizer.ggml.bos_token_id", 4, struct.pack("<I", 1)),
        _pack_kv("tokenizer.ggml.eos_token_id", 4, struct.pack("<I", 2)),
    ]

    if include_indexer:
        kv_items.extend([
            _pack_kv("qwen4exp.attention.indexer.head_count", 4, struct.pack("<I", idx_heads)),
            _pack_kv("qwen4exp.attention.indexer.key_length", 4, struct.pack("<I", idx_dim)),
            _pack_kv("qwen4exp.attention.indexer.top_k", 4, struct.pack("<I", 2)),
            _pack_kv("qwen4exp.attention.compress_ratios", 9, _pack_i32_array([0, 0, 0, 2, 0, 0, 0, 2])),
        ])

    if include_ple:
        kv_items.extend([
            _pack_kv("qwen4exp.embedding_length_per_layer_input", 4, struct.pack("<I", ple_embed_dim)),
            _pack_kv("qwen4exp.ple.layers", 9, _pack_i32_array(ple_layers)),
            _pack_kv("qwen4exp.ple.ngram_size", 4, struct.pack("<I", 3)),
            _pack_kv("qwen4exp.ple.conv_kernel", 4, struct.pack("<I", ple_conv_k)),
            _pack_kv("qwen4exp.ple.heads_per_ngram", 4, struct.pack("<I", 2)),
            _pack_kv("qwen4exp.ple.head_vocab_sizes", 9, _pack_i32_array([12, 12])),
            _pack_kv("qwen4exp.ple.head_offsets", 9, _pack_i32_array([0, 12])),
            _pack_kv("qwen4exp.ple.layer_multipliers", 9, _pack_u64_array([131, 257])),
        ])

    rng = np.random.default_rng(seed)
    tensors: list[tuple[str, int, tuple[int, ...], bytes]] = []

    def add_f32(name: str, shape: tuple[int, ...], scale: float = 0.05) -> None:
        arr = (rng.standard_normal(shape, dtype=np.float32) * scale).astype(np.float32)
        tensors.append((name, 0, shape, arr.tobytes()))

    def add_ones(name: str, shape: tuple[int, ...]) -> None:
        arr = np.ones(shape, dtype=np.float32)
        tensors.append((name, 0, shape, arr.tobytes()))

    add_f32("token_embd.weight", (vocab, dim))
    add_ones("output_norm.weight", (dim,))
    add_f32("output.weight", (vocab, dim))
    if include_ple:
        add_f32("per_layer_token_embd.weight", (ple_buckets, ple_embed_dim))

    for i in range(n_layers):
        p = f"blk.{i}."
        add_ones(p + "attn_norm.weight", (dim,))
        add_ones(p + "post_attention_norm.weight", (dim,))
        if (i + 1) % 4 == 0:
            add_f32(p + "attn_q.weight", (2 * q_dim, dim))
            add_f32(p + "attn_k.weight", (kv_dim, dim))
            add_f32(p + "attn_v.weight", (kv_dim, dim))
            add_f32(p + "attn_output.weight", (dim, q_dim))
            add_ones(p + "attn_q_norm.weight", (head_dim,))
            add_ones(p + "attn_k_norm.weight", (head_dim,))
            if include_indexer:
                add_f32(p + "indexer.q_proj.weight", (idx_heads * idx_dim, dim))
                add_f32(p + "indexer.k_proj.weight", (idx_dim, dim))
                add_ones(p + "indexer.q_norm.weight", (idx_dim,))
                add_ones(p + "indexer.k_norm.weight", (idx_dim,))
        else:
            add_f32(p + "attn_qkv.weight", (qkv_lin, dim))
            add_f32(p + "attn_gate.weight", (z_lin, dim))
            add_f32(p + "ssm_beta.weight", (val_heads, dim))
            add_f32(p + "ssm_alpha.weight", (val_heads, dim))
            add_f32(p + "ssm_conv1d.weight", (qkv_lin, conv_k))
            add_f32(p + "ssm_dt.bias", (val_heads,))
            add_f32(p + "ssm_a", (val_heads,))
            add_ones(p + "ssm_norm.weight", (val_dim,))
            add_f32(p + "ssm_out.weight", (dim, val_heads * val_dim))
        if include_ple and i in ple_layers:
            add_f32(p + "ple_conv1d.weight", (dim, ple_conv_k))
            add_f32(p + "ple_key.weight", (dim, ple_embed_dim))
            add_f32(p + "ple_value.weight", (dim, ple_embed_dim))
            add_ones(p + "ple_norm_conv.weight", (dim,))
            add_ones(p + "ple_norm_key.weight", (dim,))
            add_ones(p + "ple_norm_query.weight", (dim,))
        add_f32(p + "ffn_gate_inp.weight", (experts, dim))
        add_f32(p + "ffn_gate_exps.weight", (experts, expert_dim, dim))
        add_f32(p + "ffn_down_exps.weight", (experts, dim, expert_dim))
        add_f32(p + "ffn_up_exps.weight", (experts, expert_dim, dim))
        add_f32(p + "ffn_gate_shexp.weight", (shared_dim, dim))
        add_f32(p + "ffn_down_shexp.weight", (dim, shared_dim))
        add_f32(p + "ffn_up_shexp.weight", (shared_dim, dim))

    header = bytearray(b"GGUF")
    header += struct.pack("<IQQ", 3, len(tensors), len(kv_items))
    for kv in kv_items:
        header += kv
    offset = 0
    for name, gtype, shape, payload in tensors:
        header += _pack_gguf_str(name)
        header += struct.pack("<I", len(shape))
        for d in reversed(shape):
            header += struct.pack("<Q", d)
        header += struct.pack("<IQ", gtype, offset)
        offset += (len(payload) + 31) // 32 * 32
    header += b"\x00" * ((32 - len(header) % 32) % 32)

    body = bytearray()
    for _, _, _, payload in tensors:
        body += payload
        body += b"\x00" * ((32 - len(payload) % 32) % 32)
    return bytes(header + body)


def test_qwen4_gguf_mapping_indexer_and_ngram_ple():
    blob = _build_qwen4_indexer_ple_gguf(include_indexer=True, include_ple=True)
    metadata, tensors, base = gguf_read(blob)
    header, cfg = gguf_model(metadata, tensors, base, file_size=len(blob))

    # Sparse Attention Indexer mappings on attending layers (3, 7)
    for layer_idx in (3, 7):
        assert f"model.layers.{layer_idx}.self_attn.indexer.q_proj.weight" in header
        assert f"model.layers.{layer_idx}.self_attn.indexer.k_proj.weight" in header
        assert f"model.layers.{layer_idx}.self_attn.indexer.q_norm.weight" in header
        assert f"model.layers.{layer_idx}.self_attn.indexer.k_norm.weight" in header
    assert header["model.layers.3.self_attn.indexer.q_proj.weight"]["shape"] == [32, 32]
    assert header["model.layers.3.self_attn.indexer.k_proj.weight"]["shape"] == [8, 32]
    assert cfg["sparse_attn"]["weights"] is True

    # N-gram PLE mappings (top-level table + blk.1.*)
    assert "model.embed_tokens_per_layer.weight" in header
    assert header["model.embed_tokens_per_layer.weight"]["shape"] == [24, 12]
    assert header["model.layers.1.ple.conv1d.weight"]["shape"] == [32, 1, 3]
    for suffix in ("key", "value", "norm_conv", "norm_key", "norm_query"):
        assert f"model.layers.1.ple.{suffix}.weight" in header
    assert cfg["ngram_ple"]["weights"] is True
    assert cfg["ngram_ple"]["layers"] == [1]
    assert cfg["ngram_ple"]["conv_kernel"] == 3
    assert cfg["ngram_ple"]["embed_dim"] == 12


def test_layout_unchanged_without_weights_and_roundtrip_with_weights():
    header7 = (32, 16, 8, 4, 2, -16, 64)
    linear_cfg = {"every": 4, "key_heads": 2, "value_heads": 2, "key_dim": 8, "value_dim": 8, "conv": 4}
    moe_cfg = {"experts": 4, "top_k": 2, "shared": 1, "expert_dim": 16, "shared_dim": 16, "norm_topk": True}

    base_dims = Dims(header7, form_of({"arch": "qwen35", "linear": linear_cfg, "moe": moe_cfg}))
    meta_only_dims = Dims(
        header7,
        form_of({
            "arch": "qwen35",
            "linear": linear_cfg,
            "moe": moe_cfg,
            "sparse_attn": {"index_heads": 4, "index_dim": 8, "block_size": 2, "top_blocks": 2},
            "ngram_ple": {"n": 3, "buckets": 24, "dim": 32, "target_layer": 1, "quant": "int8"},
        }),
    )
    assert base_dims.rows() == meta_only_dims.rows()
    assert file_size(base_dims.rows(), "float32") == file_size(meta_only_dims.rows(), "float32")

    full_dims = Dims(
        header7,
        form_of({
            "arch": "qwen35",
            "linear": linear_cfg,
            "moe": moe_cfg,
            "sparse_attn": {"index_heads": 4, "index_dim": 8, "block_size": 2, "top_blocks": 2, "weights": True},
            "ngram_ple": {
                "n": 3, "buckets": 24, "dim": 32, "embed_dim": 12,
                "target_layer": 1, "layers": [1], "conv_kernel": 3, "quant": "int8", "weights": True,
            },
        }),
    )
    row_names = [r.name for r in full_dims.rows()]
    for expected in (
        "indexer_q", "indexer_k", "indexer_q_norm", "indexer_k_norm",
        "ngram_ple_table", "ple_conv1d", "ple_key", "ple_value",
        "ple_norm_conv", "ple_norm_key", "ple_norm_query",
    ):
        assert expected in row_names
    plan = forward_plan(full_dims, "float32", lambda _off, _n: b"\x00" * _n, int8=False, kv_start=0)
    assert "indexer_q" in plan["tensors"]
    assert "ngram_ple_table" in plan["tensors"]
    assert plan["tensors"]["ple_conv1d"]["shape"] == [1, 3, 32]


def test_qwen4_gguf_conversion_and_python_cpu_forward_roundtrip():
    blob = _build_qwen4_indexer_ple_gguf(include_indexer=True, include_ple=True)
    conv = Conversion.from_gguf(blob, dtype="float32")
    assert conv.stream is not None
    conv.stream.feed(blob[conv.base:])
    assert conv.stream.done == conv.stream.total
    ckpt = bytes(conv.stream.out)

    opts: dict[str, Any] = dict(conv.options)
    model = Llama(ckpt, conv.tokenizer, **opts)
    assert model.indexer_q is not None
    assert model.indexer_k is not None
    assert model.indexer_k_cache is not None
    assert model.ngram_ple_table is not None
    assert model.ple_conv_state is not None
    assert 1 in model._ple_layer_map

    # Run 6 tokens (3 blocks of 2, exceeding top_blocks=2) to exercise both sparse top-k selection and PLE conv state
    logits_seq = []
    for pos, tok in enumerate([1, 3, 5, 7, 9, 11]):
        logits = model.forward(tok, pos)
        assert logits is not None
        assert logits.shape == (16,)
        assert np.all(np.isfinite(logits))
        logits_seq.append(logits.copy())

    # Resetting at pos=0 must reproduce identical logits deterministically
    logits_replay = model.forward(1, 0)
    assert logits_replay is not None
    np.testing.assert_allclose(logits_replay, logits_seq[0], rtol=1e-5, atol=1e-6)


def test_project_indexer_qk_and_sparse_selection_math():
    rng = np.random.default_rng(123)
    dim, heads, idim = 16, 4, 8
    xb = rng.standard_normal(dim).astype(np.float32)
    q_proj = rng.standard_normal((heads * idim, dim)).astype(np.float32) * 0.2
    k_proj = rng.standard_normal((idim, dim)).astype(np.float32) * 0.2
    q_norm = np.ones(idim, dtype=np.float32) * 1.5
    k_norm = np.ones(idim, dtype=np.float32) * 0.75

    q_idx, k_idx = project_indexer_qk(
        xb, q_proj, k_proj, q_norm, k_norm, index_heads=heads, index_dim=idim, eps=1e-6
    )
    assert q_idx.shape == (heads, idim)
    assert k_idx.shape == (idim,)
    assert np.all(np.isfinite(q_idx)) and np.all(np.isfinite(k_idx))

    # Build 6 tokens (3 blocks of 2) where block 0 strongly matches q_idx
    k_cache = np.zeros((6, idim), dtype=np.float32)
    k_cache[0] = q_idx.mean(axis=0) * 5.0
    k_cache[1] = q_idx.mean(axis=0) * 5.0
    k_cache[2] = -q_idx.mean(axis=0) * 5.0
    k_cache[3] = -q_idx.mean(axis=0) * 5.0
    k_cache[4] = k_idx
    k_cache[5] = k_idx
    k_blocks = aggregate_key_blocks(k_cache, pos=5, block_size=2)
    selected = select_sparse_blocks(q_idx, k_blocks, top_blocks=2)
    assert list(selected) == [0, 2]

    q_att = rng.standard_normal((4, 8)).astype(np.float32)
    keys = rng.standard_normal((2, 6, 8)).astype(np.float32)
    vals = rng.standard_normal((2, 6, 8)).astype(np.float32)
    out = sparse_attention(q_att, keys, vals, selected, pos=5, block_size=2)
    assert out.shape == (32,)
    assert np.all(np.isfinite(out))

    with pytest.raises(ValueError, match="q_proj shape"):
        project_indexer_qk(xb, np.zeros((4, dim), dtype=np.float32), k_proj, index_heads=heads, index_dim=idim)


def test_qwen4_ple_embed_and_step_math():
    rng = np.random.default_rng(99)
    buckets, embed_dim, dim, conv_k = 20, 8, 12, 3
    table = rng.standard_normal((buckets, embed_dim)).astype(np.float32)

    emb_single = qwen4_ple_embed([1, 2, 3], table, n=3)
    assert emb_single.shape == (embed_dim,)

    emb_multi = qwen4_ple_embed(
        [1, 2, 3],
        table,
        n=3,
        head_vocab_sizes=[10, 10],
        head_offsets=[0, 10],
        layer_multipliers=[131, 257],
    )
    assert emb_multi.shape == (embed_dim,)
    assert not np.allclose(emb_single, emb_multi)

    x = rng.standard_normal(dim).astype(np.float32)
    state = np.zeros((conv_k - 1, dim), dtype=np.float32)
    ple_key = rng.standard_normal((dim, embed_dim)).astype(np.float32) * 0.2
    ple_val = rng.standard_normal((dim, embed_dim)).astype(np.float32) * 0.2
    ple_conv = rng.standard_normal((conv_k, dim)).astype(np.float32) * 0.2
    ones = np.ones(dim, dtype=np.float32)

    out1, state1 = qwen4_ple_step(
        x, emb_multi, state,
        ple_key=ple_key, ple_value=ple_val, ple_conv1d=ple_conv,
        ple_norm_conv=ones, ple_norm_key=ones, ple_norm_query=ones, eps=1e-6,
    )
    assert out1.shape == (dim,)
    assert state1.shape == (conv_k - 1, dim)
    assert np.all(np.isfinite(out1))
    assert not np.allclose(out1, x)
    # Causal state shifted: last row of state1 is non-zero gated value
    assert np.any(state1[-1] != 0.0)
    assert np.all(state1[0] == 0.0)

    out2, state2 = qwen4_ple_step(
        out1, emb_multi, state1,
        ple_key=ple_key, ple_value=ple_val, ple_conv1d=ple_conv,
        ple_norm_conv=ones, ple_norm_key=ones, ple_norm_query=ones, eps=1e-6,
    )
    assert np.all(np.isfinite(out2))
    assert np.allclose(state2[0], state1[-1])
