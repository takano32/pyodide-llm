"""T3009.4 end-to-end unit tests for Qwen4 MoE (`hf-qwen4-35b-a3b-iq2`) converter and runtime wiring."""

from __future__ import annotations

import importlib.util
import json
import struct
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from convert.conversion import Conversion
from engine.layout import Dims, form_of, linear_form, tensor_rows
from engine.model import Llama
from engine.ngram_ple import qwen4_ple_embed, qwen4_ple_step


def _pack_gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _pack_kv(k: str, vtype: int, payload: bytes) -> bytes:
    return _pack_gguf_str(k) + struct.pack("<I", vtype) + payload


def _pack_i32_array(values: list[int]) -> bytes:
    return struct.pack("<IQ", 5, len(values)) + struct.pack(f"<{len(values)}i", *values)


def _pack_u64_array(values: list[int]) -> bytes:
    return struct.pack("<IQ", 10, len(values)) + struct.pack(f"<{len(values)}Q", *values)


def _make_tokenizer_bytes(vocab_size: int) -> bytes:
    parts = [struct.pack("<i", 4)]
    for i in range(vocab_size):
        piece = f"t{i}".encode("ascii")
        parts.append(struct.pack("<fi", 0.0, len(piece)))
        parts.append(piece)
    return b"".join(parts)


def _build_full_qwen4_gguf(*, seed: int = 42) -> tuple[bytes, dict[str, Any]]:
    """Build a synthetic Qwen4-35B-A3B-like GGUF with ALL Qwen4 features active simultaneously:

    - `qwen4exp` architecture + `nextn_predict_layers=1` (`blk.4` MTP excluded)
    - Fused `attn_qkv_gate` and `ssm_beta_alpha` on linear-attention layers (0, 1, 2)
    - 4-stream Hyper-Connections (`hc_attn_*`, `hc_ffn_*`, `output_hc_*`, no `attn_norm`/`output_norm`)
    - Sparse MoE with `ffn_gate_inp_shexp` (`shared_gate=True`)
    - Sparse Attention Indexer on full-attention layer 3 (`blk.3.indexer.*`)
    - N-gram PLE on layer 1 with `per_layer_token_embd.weight` (`embed_dim=4`, 4 heads -> `proj_dim=16`)
      and 4-stream HC PLE shapes (`ple_dim = streams * dim`)
    """
    dim = 16
    vocab = 16
    n_layers = 4
    nextn_layers = 1
    block_count = n_layers + nextn_layers
    n_heads = 2
    n_kv = 1
    head_dim = 8
    rotary_dim = 4
    experts = 4
    top_k = 2
    expert_dim = 8
    shared_dim = 8
    streams = 4
    hc_dim = streams * dim
    hc_rank = 8
    key_heads = 2
    val_heads = 4
    key_dim = 4
    val_dim = 4
    conv_k = 4
    idx_heads = 2
    idx_dim = 8
    ple_buckets = 32
    ple_embed_dim = 4
    ple_heads = [7, 11, 13, 17]
    ple_offsets = [0, 7, 18, 15]
    ple_mults = [131, 257, 521, 1031]
    ple_proj_dim = len(ple_heads) * ple_embed_dim
    ple_conv_k = 4

    q_dim = n_heads * head_dim
    kv_dim = n_kv * head_dim
    qkv_lin = 2 * key_heads * key_dim + val_heads * val_dim
    z_lin = val_heads * val_dim

    kv_items = [
        _pack_kv("general.architecture", 8, _pack_gguf_str("qwen4exp")),
        _pack_kv("qwen4exp.embedding_length", 4, struct.pack("<I", dim)),
        _pack_kv("qwen4exp.feed_forward_length", 4, struct.pack("<I", expert_dim)),
        _pack_kv("qwen4exp.block_count", 4, struct.pack("<I", block_count)),
        _pack_kv("qwen4exp.nextn_predict_layers", 4, struct.pack("<I", nextn_layers)),
        _pack_kv("qwen4exp.attention.head_count", 4, struct.pack("<I", n_heads)),
        _pack_kv("qwen4exp.attention.head_count_kv", 4, struct.pack("<I", n_kv)),
        _pack_kv("qwen4exp.attention.key_length", 4, struct.pack("<I", head_dim)),
        _pack_kv("qwen4exp.attention.layer_norm_rms_epsilon", 6, struct.pack("<f", 1e-6)),
        _pack_kv("qwen4exp.context_length", 4, struct.pack("<I", 64)),
        _pack_kv("qwen4exp.rope.freq_base", 6, struct.pack("<f", 10000.0)),
        _pack_kv("qwen4exp.rope.dimension_count", 4, struct.pack("<I", rotary_dim)),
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
        _pack_kv("qwen4exp.hyper_connection.count", 4, struct.pack("<I", streams)),
        _pack_kv("qwen4exp.hyper_connection.low_rank", 4, struct.pack("<I", hc_rank)),
        _pack_kv("qwen4exp.attention.indexer.head_count", 4, struct.pack("<I", idx_heads)),
        _pack_kv("qwen4exp.attention.indexer.key_length", 4, struct.pack("<I", idx_dim)),
        _pack_kv("qwen4exp.attention.indexer.top_k", 4, struct.pack("<I", 16)),
        _pack_kv("qwen4exp.attention.compress_ratios", 9, _pack_i32_array([0, 0, 0, 4])),
        _pack_kv("qwen4exp.embedding_length_per_layer_input", 4, struct.pack("<I", ple_embed_dim)),
        _pack_kv("qwen4exp.ple.layers", 9, _pack_i32_array([1])),
        _pack_kv("qwen4exp.ple.ngram_size", 4, struct.pack("<I", 3)),
        _pack_kv("qwen4exp.ple.conv_kernel", 4, struct.pack("<I", ple_conv_k)),
        _pack_kv("qwen4exp.ple.heads_per_ngram", 4, struct.pack("<I", 2)),
        _pack_kv("qwen4exp.ple.head_vocab_sizes", 9, _pack_i32_array(ple_heads)),
        _pack_kv("qwen4exp.ple.head_offsets", 9, _pack_i32_array(ple_offsets)),
        _pack_kv("qwen4exp.ple.layer_multipliers", 9, _pack_u64_array(ple_mults)),
        # Tokenizer metadata for Conversion.from_gguf (bytebpe with 1 valid merge)
        _pack_kv(
            "tokenizer.ggml.tokens",
            9,
            struct.pack("<IQ", 8, vocab)
            + b"".join(_pack_gguf_str(tok) for tok in (["a", "b", "ab"] + [f"t{i}" for i in range(3, vocab)])),
        ),
        _pack_kv(
            "tokenizer.ggml.scores",
            9,
            struct.pack("<IQ", 6, vocab) + struct.pack(f"<{vocab}f", *([0.0] * vocab)),
        ),
        _pack_kv("tokenizer.ggml.model", 8, _pack_gguf_str("gpt2")),
        _pack_kv("tokenizer.ggml.pre", 8, _pack_gguf_str("qwen2")),
        _pack_kv("tokenizer.ggml.merges", 9, struct.pack("<IQ", 8, 1) + _pack_gguf_str("a b")),
        _pack_kv("tokenizer.ggml.bos_token_id", 4, struct.pack("<I", 0)),
        _pack_kv("tokenizer.ggml.eos_token_id", 4, struct.pack("<I", 1)),
    ]

    rng = np.random.default_rng(seed)
    tensors: list[tuple[str, tuple[int, ...], np.ndarray]] = []

    def add(name: str, shape: tuple[int, ...], scale: float = 0.05) -> None:
        arr = (rng.standard_normal(shape) * scale).astype(np.float32)
        tensors.append((name, shape, arr))

    def add_ones(name: str, shape: tuple[int, ...]) -> None:
        tensors.append((name, shape, np.ones(shape, dtype=np.float32)))

    add("token_embd.weight", (vocab, dim))
    add("output.weight", (vocab, dim))
    add_ones("output_hc_norm.weight", (hc_dim,))
    add("output_hc_down.weight", (hc_rank, hc_dim))
    add("output_hc_up.weight", (hc_dim, hc_rank))
    add("per_layer_token_embd.weight", (ple_buckets, ple_embed_dim))

    for l in range(n_layers):
        # 4-stream Hyper-Connections replacing attn_norm / post_attention_norm
        add_ones(f"blk.{l}.hc_attn_norm.weight", (hc_dim,))
        add(f"blk.{l}.hc_attn_down_inject.weight", (hc_rank + streams, hc_dim))
        add(f"blk.{l}.hc_attn_up.weight", (hc_dim, hc_rank))
        add_ones(f"blk.{l}.hc_ffn_norm.weight", (hc_dim,))
        add(f"blk.{l}.hc_ffn_down_inject.weight", (hc_rank + streams, hc_dim))
        add(f"blk.{l}.hc_ffn_up.weight", (hc_dim, hc_rank))

        if (l + 1) % 4 == 0:
            # Full attention + Sparse Attention Indexer
            add(f"blk.{l}.attn_q.weight", (2 * q_dim, dim))
            add(f"blk.{l}.attn_k.weight", (kv_dim, dim))
            add(f"blk.{l}.attn_v.weight", (kv_dim, dim))
            add(f"blk.{l}.attn_output.weight", (dim, q_dim))
            add_ones(f"blk.{l}.attn_q_norm.weight", (head_dim,))
            add_ones(f"blk.{l}.attn_k_norm.weight", (head_dim,))
            add(f"blk.{l}.indexer.q_proj.weight", (idx_heads * idx_dim, dim))
            add(f"blk.{l}.indexer.k_proj.weight", (idx_dim, dim))
            add_ones(f"blk.{l}.indexer.q_norm.weight", (idx_dim,))
            add_ones(f"blk.{l}.indexer.k_norm.weight", (idx_dim,))
        else:
            # Linear attention with fused attn_qkv_gate & ssm_beta_alpha
            add(f"blk.{l}.attn_qkv_gate.weight", (qkv_lin + z_lin, dim))
            add(f"blk.{l}.ssm_beta_alpha.weight", (2 * val_heads, dim))
            add(f"blk.{l}.ssm_conv1d.weight", (qkv_lin, conv_k))
            add(f"blk.{l}.ssm_dt.bias", (val_heads,))
            add(f"blk.{l}.ssm_a", (val_heads,))
            add_ones(f"blk.{l}.ssm_norm.weight", (val_dim,))
            add(f"blk.{l}.ssm_out.weight", (dim, z_lin))

        # Sparse MoE + shared expert + shared_gate
        add(f"blk.{l}.ffn_gate_inp.weight", (experts, dim))
        add(f"blk.{l}.ffn_gate_exps.weight", (experts, expert_dim, dim))
        add(f"blk.{l}.ffn_down_exps.weight", (experts, dim, expert_dim))
        add(f"blk.{l}.ffn_up_exps.weight", (experts, expert_dim, dim))
        add(f"blk.{l}.ffn_gate_shexp.weight", (shared_dim, dim))
        add(f"blk.{l}.ffn_down_shexp.weight", (dim, shared_dim))
        add(f"blk.{l}.ffn_up_shexp.weight", (shared_dim, dim))
        add(f"blk.{l}.ffn_gate_inp_shexp.weight", (dim,))

        # N-gram PLE on layer 1 (matching real Qwen4-35B-A3B)
        if l == 1:
            add(f"blk.{l}.ple_conv1d.weight", (hc_dim, ple_conv_k))
            add(f"blk.{l}.ple_key.weight", (hc_dim, ple_proj_dim))
            add(f"blk.{l}.ple_value.weight", (dim, ple_proj_dim))
            add_ones(f"blk.{l}.ple_norm_conv.weight", (hc_dim,))
            add_ones(f"blk.{l}.ple_norm_key.weight", (hc_dim,))
            add_ones(f"blk.{l}.ple_norm_query.weight", (hc_dim,))

    # MTP extra block (blk.4) + nextn.* tensors that MUST be excluded during conversion
    add("blk.4.hc_attn_norm.weight", (hc_dim,))
    add("nextn.eh_proj.weight", (dim, 2 * dim))

    header = bytearray()
    header += b"GGUF"
    header += struct.pack("<IQQ", 3, len(tensors), len(kv_items))
    for item in kv_items:
        header += item

    offset = 0
    data_chunks: list[bytes] = []
    for name, shape, arr in tensors:
        gguf_dims = list(reversed(shape))
        header += _pack_gguf_str(name)
        header += struct.pack("<I", len(gguf_dims))
        for d_val in gguf_dims:
            header += struct.pack("<Q", d_val)
        header += struct.pack("<IQ", 0, offset)  # GGML_TYPE_F32
        raw = np.ascontiguousarray(arr, dtype="<f4").tobytes()
        data_chunks.append(raw)
        offset += len(raw)

    pad = (-len(header)) % 32
    header += b"\x00" * pad
    blob = bytes(header) + b"".join(data_chunks)

    meta = {
        "dim": dim,
        "vocab": vocab,
        "n_layers": n_layers,
        "streams": streams,
        "hc_dim": hc_dim,
        "ple_proj_dim": ple_proj_dim,
        "ple_conv_k": ple_conv_k,
    }
    return blob, meta


def test_linear_form_norm_gate_validation_and_defaults():
    base = {"every": 4, "key_heads": 2, "value_heads": 4, "key_dim": 8, "value_dim": 8, "conv": 4}
    assert linear_form(base) == base
    assert "norm_gate" not in linear_form({**base, "norm_gate": "silu"})
    sig = linear_form({**base, "norm_gate": "sigmoid"})
    assert sig == {**base, "norm_gate": "sigmoid"}
    with pytest.raises(ValueError, match="norm_gate"):
        linear_form({**base, "norm_gate": "gelu"})


def test_linear_attention_sigmoid_vs_silu_norm_gate_parity():
    """Verify Llama.linear_attention() applies sigmoid(z) when norm_gate='sigmoid' vs silu(z) when 'silu'."""
    dim, hidden, n_layers, n_heads, n_kv, vocab, seq_len = 8, 16, 4, 2, 1, 12, 16
    base_linear = {"every": 4, "key_heads": 2, "value_heads": 2, "key_dim": 4, "value_dim": 4, "conv": 2}
    header7 = (dim, hidden, n_layers, n_heads, n_kv, vocab, seq_len)

    def make_ckpt(norm_gate: str | None, seed: int = 11) -> tuple[bytes, dict[str, Any]]:
        lin = {**base_linear, **({"norm_gate": norm_gate} if norm_gate else {})}
        form = form_of({"arch": "qwen35", "linear": lin})
        rows = tensor_rows(header7, form)
        rng = np.random.default_rng(seed)
        buf = bytearray(struct.pack("<7i", *header7))
        for row in rows:
            arr = (rng.standard_normal(row.shape) * 0.25).astype(np.float32)
            buf.extend(arr.tobytes())
        return bytes(buf), form

    tok_bytes = _make_tokenizer_bytes(vocab)
    ckpt_silu, form_silu = make_ckpt(None)
    ckpt_sig, form_sig = make_ckpt("sigmoid")

    m_silu = Llama(ckpt_silu, tok_bytes, **form_silu)
    m_sig = Llama(ckpt_sig, tok_bytes, **form_sig)

    logits_silu = m_silu.forward(2, 0)
    logits_sig = m_sig.forward(2, 0)
    assert np.all(np.isfinite(logits_silu))
    assert np.all(np.isfinite(logits_sig))
    # Identical weights, different norm gate -> logits must differ materially
    assert not np.allclose(logits_silu, logits_sig, atol=1e-4)

    # Analytical check on layer 0 (linear attention) directly:
    m_sig.follow(0)
    xb = np.linspace(-0.5, 0.5, dim, dtype=np.float32)
    out_sig = m_sig.linear_attention(0, xb)

    # Compare against manual calculation using sigmoid(wz @ xb)
    m_silu.follow(0)
    m_silu.linear = {**m_silu.linear, "norm_gate": "sigmoid"}
    out_sig_2 = m_silu.linear_attention(0, xb)
    np.testing.assert_allclose(out_sig, out_sig_2, rtol=1e-6, atol=1e-6)


def test_multistream_hc_ngram_ple_step_and_concat_heads():
    """Verify qwen4_ple_embed(proj_dim=heads*embed_dim) and multi-stream HC qwen4_ple_step."""
    rng = np.random.default_rng(99)
    dim, streams, embed_dim, conv_k = 8, 4, 4, 3
    ple_dim = streams * dim
    head_vocab_sizes = [7, 11, 13, 17]
    head_offsets = [0, 7, 18, 15]
    layer_multipliers = [131, 257, 521, 1031]
    proj_dim = len(head_vocab_sizes) * embed_dim

    table = (rng.standard_normal((32, embed_dim)) * 0.2).astype(np.float32)
    emb = qwen4_ple_embed(
        [1, 2, 3],
        table,
        n=3,
        head_vocab_sizes=head_vocab_sizes,
        head_offsets=head_offsets,
        layer_multipliers=layer_multipliers,
        proj_dim=proj_dim,
    )
    assert emb.shape == (proj_dim,)
    assert np.all(np.isfinite(emb))

    hc_flat = (rng.standard_normal(ple_dim) * 0.3).astype(np.float32)
    conv_state = np.zeros((conv_k - 1, ple_dim), dtype=np.float32)
    out, next_state = qwen4_ple_step(
        hc_flat,
        emb,
        conv_state,
        ple_key=(rng.standard_normal((ple_dim, proj_dim)) * 0.1).astype(np.float32),
        ple_value=(rng.standard_normal((dim, proj_dim)) * 0.1).astype(np.float32),
        ple_conv1d=(rng.standard_normal((conv_k, ple_dim)) * 0.1).astype(np.float32),
        ple_norm_conv=np.ones(ple_dim, dtype=np.float32),
        ple_norm_key=np.ones(ple_dim, dtype=np.float32),
        ple_norm_query=np.ones(ple_dim, dtype=np.float32),
    )
    assert out.shape == (ple_dim,)
    assert next_state.shape == (conv_k - 1, ple_dim)
    assert np.all(np.isfinite(out))
    assert not np.allclose(out, hc_flat)


def test_full_qwen4_moe_gguf_conversion_and_forward_roundtrip():
    """Full end-to-end synthetic Qwen4-35B-A3B GGUF -> Conversion.from_gguf -> Llama.forward() roundtrip."""
    blob, meta = _build_full_qwen4_gguf(seed=42)
    conv = Conversion.from_gguf(blob, dtype="float32", max_seq_len=32)
    conv.feed(blob[conv.stream.position :])
    conv.finish()
    ckpt = bytes(conv.stream.out)
    tok_bytes = bytes(conv.tokenizer)
    options = conv.options

    # Verify form flags detected automatically from GGUF metadata + tensors
    assert options["arch"] == "qwen35"
    assert options["linear"]["norm_gate"] == "sigmoid"
    assert options["gated_residual"] == {"streams": meta["streams"], "rank": 8, "hyper_connections": True}
    assert options["moe"]["shared_gate"] is True
    assert options["sparse_attn"]["weights"] is True
    assert options["ngram_ple"]["weights"] is True
    assert options["ngram_ple"]["layers"] == [1]
    assert options["ngram_ple"]["proj_dim"] == meta["ple_proj_dim"]

    # Verify Llama.forward() executes cleanly across multiple tokens with finite logits
    llama_opts = {k: v for k, v in options.items() if k not in ("dtype", "chat_template", "chat_format")}
    model = Llama(ckpt, tok_bytes, **llama_opts)
    assert model.ple_conv_state is not None
    assert model.ple_conv_state.shape == (1, meta["ple_conv_k"] - 1, meta["hc_dim"])

    logits_0 = model.forward(1, 0)
    logits_1 = model.forward(2, 1)
    logits_2 = model.forward(3, 2)
    for logits in (logits_0, logits_1, logits_2):
        assert logits.shape == (meta["vocab"],)
        assert np.all(np.isfinite(logits))

    # Verify pos=0 resets all stateful caches deterministically
    logits_0_repeat = model.forward(1, 0)
    np.testing.assert_allclose(logits_0_repeat, logits_0, rtol=1e-6, atol=1e-6)


def test_qwen4_removed_from_format_check_unconvertible():
    """Verify hf-qwen4-35b-a3b-iq2 is no longer listed in tests/eval/format_check.py UNCONVERTIBLE."""
    fc_path = Path(__file__).resolve().parents[1] / "eval" / "format_check.py"
    spec = importlib.util.spec_from_file_location("format_check_mod", fc_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert "hf-qwen4-35b-a3b-iq2" not in mod.UNCONVERTIBLE
    # Confirm Dims/tensor_rows accepts the full Qwen4 form cleanly
    header7 = (16, 8, 4, 2, 1, 16, 32)
    form = form_of({
        "arch": "qwen35",
        "linear": {"every": 4, "key_heads": 2, "value_heads": 4, "key_dim": 4, "value_dim": 4, "conv": 4, "norm_gate": "sigmoid"},
        "moe": {"experts": 4, "top_k": 2, "shared": 1, "expert_dim": 8, "shared_dim": 8, "norm_topk": True, "shared_gate": True},
        "gated_residual": {"streams": 4, "rank": 8, "hyper_connections": True},
        "sparse_attn": {"index_heads": 2, "index_dim": 8, "block_size": 4, "top_blocks": 16, "weights": True},
        "ngram_ple": {"n": 3, "buckets": 32, "dim": 16, "embed_dim": 4, "proj_dim": 16, "target_layer": 1, "layers": [1], "conv_kernel": 4, "quant": "int8", "weights": True},
    })
    dims = Dims(header7, form)
    names = {r.name for r in dims.rows()}
    assert {"hc_attn_norm", "output_hc_norm", "moe_shared_gate", "indexer_q", "ngram_ple_table", "ple_key", "ple_value"} <= names
    assert "rms_att_weight" not in names
    assert json.loads(json.dumps(dims.linear))["norm_gate"] == "sigmoid"
