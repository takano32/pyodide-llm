"""Architecture layout tables and tensor row specifications (split from layout.py for T709)."""

from __future__ import annotations

from typing import Any, NamedTuple

from engine.layout_core import (
    ATTENDING,
    CLASSIFIER,
    DENSE_FFN,
    DOUBLE,
    EMBEDDING,
    EVERY,
    MATRIX,
    MOE_FFN,
    NARROW,
    NARROW_KEPT,
    PLE_LAYERS,
    POSITIONS,
    ROWS,
    SINGLE,
    STATEFUL,
    TABLE,
    VECTOR,
    WIDE,
    WIDE_KEPT,
    linear_widths,
)


class Row(NamedTuple):
    """A tensor of the file. name: the attribute the engine holds it as (and its key in the plan forward.ts gets).
    kind: how it is stored where that is not the file's way with a row of its role (the form's "kinds"), see
    kind_of(): a kind's name, or one for each layer of a stack (a tuple)."""
    name: str
    role: str
    shape: tuple[int, ...]
    per: str | None = None
    kind: str | tuple[str, ...] | None = None


# The parts the layouts are made of. A layout is a function of the Dims that returns the rows in file order, and a
# new one is written from these and from the others (after() puts rows behind a row of another layout).
def embedding(d: Any) -> list[Row]:
    return [Row("token_embedding_table", EMBEDDING, (d.vocab_size, d.dim))]


def _mla_attention(d: Any) -> list[Row]:
    """T3172: DeepSeek Multi-Head Latent Attention (MLA) checkpoint rows."""
    mla = d.mla
    kv_rank = mla["kv_lora_rank"]
    d_nope = mla["qk_nope_head_dim"]
    d_rope = mla["qk_rope_head_dim"]
    d_v = mla["v_head_dim"]
    q_rank = mla.get("q_lora_rank")
    q_out = d.n_heads * (d_nope + d_rope)
    if q_rank is None:
        q_rows = [d.stack("wq", MATRIX, ATTENDING, q_out, d.dim)]
    else:
        q_rows = [
            d.stack("mla_q_a", MATRIX, ATTENDING, q_rank, d.dim),
            d.stack("mla_q_a_norm", VECTOR, ATTENDING, q_rank),
            d.stack("mla_q_b", MATRIX, ATTENDING, q_out, q_rank),
        ]
    return [
        *q_rows,
        d.stack("mla_kv_a_mqa", MATRIX, ATTENDING, kv_rank + d_rope, d.dim),
        d.stack("mla_kv_a_norm", VECTOR, ATTENDING, kv_rank),
        d.stack("mla_kv_b", MATRIX, ATTENDING, d.n_heads * (d_nope + d_v), kv_rank),
        d.stack("wo", MATRIX, ATTENDING, d.dim, d.n_heads * d_v),
    ]


def attention(d: Any, q_dim: int | None = None, kv_dim: int | None = None) -> list[Row]:
    """q, k, v and o of the layers that attend (or DeepSeek MLA rows when d.mla is set)."""
    if getattr(d, "mla", None) is not None:
        return _mla_attention(d)
    q_dim, kv_dim = q_dim or d.q_dim, kv_dim or d.kv_dim
    return [d.stack("wq", MATRIX, ATTENDING, q_dim, d.dim), d.stack("wk", MATRIX, ATTENDING, kv_dim, d.dim),
            d.stack("wv", MATRIX, ATTENDING, kv_dim, d.dim), d.stack("wo", MATRIX, ATTENDING, d.dim, q_dim)]


def head_norms(d: Any) -> list[Row]:
    """The RMSNorm weights of q and k, of a head's size (Qwen3, T124)."""
    return [d.stack("q_norm", VECTOR, ATTENDING, d.head_size), d.stack("k_norm", VECTOR, ATTENDING, d.head_size)]


def full_qk_norms(d: Any) -> list[Row]:
    """Full-width RMSNorm weights of q (q_dim) and k (kv_dim) for OLMo 2 and OLMoE (T3064)."""
    return [d.stack("q_norm", VECTOR, ATTENDING, d.q_dim), d.stack("k_norm", VECTOR, ATTENDING, d.kv_dim)]


def _has_hyper_connections(d: Any) -> bool:
    """T3009.2: True when the checkpoint replaces RMSNorm/output_norm with 4-stream Hyper-Connections."""
    return bool(d.gated_residual and d.gated_residual.get("hyper_connections"))


def attn_norm_rows(d: Any) -> list[Row]:
    """Pre-attention norm: standard RMSNorm or Qwen4 4-stream Hyper-Connections (T3009.2)."""
    if _has_hyper_connections(d):
        streams, rank = d.gated_residual["streams"], d.gated_residual["rank"]
        hc_dim = streams * d.dim
        return [
            d.stack("hc_attn_norm", VECTOR, EVERY, hc_dim),
            d.stack("hc_attn_down_inject", MATRIX, EVERY, rank + streams, hc_dim),
            d.stack("hc_attn_up", MATRIX, EVERY, hc_dim, rank),
        ]
    return [d.stack("rms_att_weight", VECTOR, EVERY, d.dim)]


def ffn_norm_rows(d: Any) -> list[Row]:
    """Pre-FFN norm: standard RMSNorm or Qwen4 4-stream Hyper-Connections (T3009.2)."""
    if _has_hyper_connections(d):
        streams, rank = d.gated_residual["streams"], d.gated_residual["rank"]
        hc_dim = streams * d.dim
        return [
            d.stack("hc_ffn_norm", VECTOR, EVERY, hc_dim),
            d.stack("hc_ffn_down_inject", MATRIX, EVERY, rank + streams, hc_dim),
            d.stack("hc_ffn_up", MATRIX, EVERY, hc_dim, rank),
        ]
    return [d.stack("rms_ffn_weight", VECTOR, EVERY, d.dim)]


def final_norm_rows(d: Any) -> list[Row]:
    """Final output norm: standard RMSNorm or Qwen4 output Hyper-Connections collapse (T3009.2)."""
    if _has_hyper_connections(d):
        streams, rank = d.gated_residual["streams"], d.gated_residual["rank"]
        hc_dim = streams * d.dim
        return [
            Row("output_hc_norm", VECTOR, (hc_dim,)),
            Row("output_hc_down", MATRIX, (rank, hc_dim)),
            Row("output_hc_up", MATRIX, (hc_dim, rank)),
        ]
    return [Row("rms_final_weight", VECTOR, (d.dim,))]


def gated_ffn(d: Any) -> list[Row]:
    """The norm before the FFN and its three matrices (gate, down, up), or Sparse MoE router + experts (T836.1 / T3172)."""
    if d.moe is not None:
        m = d.moe
        has_dense = bool(m.get("dense_layers")) and bool(d.layers(DENSE_FFN))
        moe_per = MOE_FFN if has_dense else EVERY
        rows = [*ffn_norm_rows(d)]
        if has_dense:
            rows.extend([
                d.stack("w1", MATRIX, DENSE_FFN, d.hidden_dim, d.dim),
                d.stack("w2", MATRIX, DENSE_FFN, d.dim, d.hidden_dim),
                d.stack("w3", MATRIX, DENSE_FFN, d.hidden_dim, d.dim),
            ])
        if not d.layers(moe_per):
            return rows
        rows.append(d.stack("moe_router", VECTOR, moe_per, m["experts"], d.dim))
        if m.get("router_bias"):
            rows.append(d.stack("moe_router_bias", VECTOR, moe_per, m["experts"]))
        rows.extend([
            d.stack("moe_w1", MATRIX, moe_per, m["experts"], m["expert_dim"], d.dim),
            d.stack("moe_w2", MATRIX, moe_per, m["experts"], d.dim, m["expert_dim"]),
            d.stack("moe_w3", MATRIX, moe_per, m["experts"], m["expert_dim"], d.dim),
        ])
        if m.get("expert_bias"):
            rows.extend([
                d.stack("moe_b1", VECTOR, moe_per, m["experts"], m["expert_dim"]),
                d.stack("moe_b2", VECTOR, moe_per, m["experts"], d.dim),
                d.stack("moe_b3", VECTOR, moe_per, m["experts"], m["expert_dim"]),
            ])
        if m["shared"] > 0:
            rows.extend([
                d.stack("moe_shared_w1", MATRIX, moe_per, m["shared_dim"], d.dim),
                d.stack("moe_shared_w2", MATRIX, moe_per, d.dim, m["shared_dim"]),
                d.stack("moe_shared_w3", MATRIX, moe_per, m["shared_dim"], d.dim),
            ])
            if m.get("shared_gate"):
                rows.append(d.stack("moe_shared_gate", VECTOR, moe_per, d.dim))
        return rows
    return [*ffn_norm_rows(d), d.stack("w1", MATRIX, EVERY, d.hidden_dim, d.dim),
            d.stack("w2", MATRIX, EVERY, d.dim, d.hidden_dim), d.stack("w3", MATRIX, EVERY, d.hidden_dim, d.dim)]


def rope_tables(d: Any) -> list[Row]:
    if d.layout.rope is None:
        return []
    return [Row("freq_cis_real", TABLE, (d.seq_len, d.head_size // 2)), Row("freq_cis_imag", TABLE, (d.seq_len, d.head_size // 2))]


def classifier(d: Any) -> list[Row]:
    return [] if d.shared else [Row("wcls", CLASSIFIER, (d.vocab_size, d.dim))]


def sparse_indexer_rows(d: Any) -> list[Row]:
    """T3009.3: Optional Qwen4 Sparse Attention Indexer weight stacks for attending layers."""
    if not d.sparse_attn or not d.sparse_attn.get("weights"):
        return []
    sa = d.sparse_attn
    idx_heads, idx_dim = sa["index_heads"], sa["index_dim"]
    return [
        d.stack("indexer_q", VECTOR, ATTENDING, idx_heads * idx_dim, d.dim),
        d.stack("indexer_k", VECTOR, ATTENDING, idx_dim, d.dim),
        d.stack("indexer_q_norm", VECTOR, ATTENDING, idx_dim),
        d.stack("indexer_k_norm", VECTOR, ATTENDING, idx_dim),
    ]


def ngram_ple_rows(d: Any) -> list[Row]:
    """T3009.3, T3009.4: Optional Qwen4 N-gram PLE embedding table and per-target-layer conv/key/value/norm stacks."""
    if not d.ngram_ple or not d.ngram_ple.get("weights"):
        return []
    ple = d.ngram_ple
    buckets = ple["buckets"]
    embed_dim = ple.get("embed_dim", ple["dim"])
    proj_dim = ple.get("proj_dim", embed_dim)
    ple_dim = d.gated_residual["streams"] * d.dim if _has_hyper_connections(d) else d.dim
    conv_k = ple.get("conv_kernel", 4)
    return [
        Row("ngram_ple_table", VECTOR, (buckets, embed_dim)),
        d.stack("ple_conv1d", VECTOR, PLE_LAYERS, conv_k, ple_dim),
        d.stack("ple_key", VECTOR, PLE_LAYERS, ple_dim, proj_dim),
        d.stack("ple_value", VECTOR, PLE_LAYERS, d.dim, proj_dim),
        d.stack("ple_norm_conv", VECTOR, PLE_LAYERS, ple_dim),
        d.stack("ple_norm_key", VECTOR, PLE_LAYERS, ple_dim),
        d.stack("ple_norm_query", VECTOR, PLE_LAYERS, ple_dim),
    ]


def after(rows: list[Row], name: str, *more: Row) -> list[Row]:
    """rows with more put behind the row called name."""
    at = [row.name for row in rows].index(name) + 1
    return [*rows[:at], *more, *rows[at:]]


def llama(d: Any) -> list[Row]:
    """A Llama (llama2.c's file), and what was added behind it so that a checkpoint without is the file it always
    was: the q, k and v biases of a Qwen2, then the norms of the heads of q and k of a Qwen3."""
    rows = [*embedding(d), *attn_norm_rows(d), *attention(d), *gated_ffn(d),
            *final_norm_rows(d), *rope_tables(d), *classifier(d)]
    if d.form["bias"]:
        rows += [d.stack("bq", VECTOR, ATTENDING, d.q_dim), d.stack("bk", VECTOR, ATTENDING, d.kv_dim),
                 d.stack("bv", VECTOR, ATTENDING, d.kv_dim)]
    if d.form["qk_norm"]:
        rows = rows + head_norms(d)
    return [*rows, *sparse_indexer_rows(d), *ngram_ple_rows(d)]


def gpt_oss(d: Any) -> list[Row]:
    """An OpenAI gpt-oss (T3007.4): a Llama's tensors with an output-projection bias (bo) alongside q/k/v biases
    when bias is enabled, MoE router/expert biases + clipped SwiGLU, learned per-head attn_sinks, and alternating
    sliding-window local layers."""
    rows = llama(d)
    if d.form["bias"]:
        rows = after(rows, "bv", d.stack("bo", VECTOR, ATTENDING, d.dim))
    return rows


def glm4(d: Any) -> list[Row]:
    """A GLM-4 / GLM-4.5 / GLM-4 MoE (T3062): a Llama's tensors (partial RoPE, optional Q/K/V biases, optional
    QK-Norm, and optional Sparse MoE + shared expert) with optional Post-Attention and Post-MLP RMSNorms
    (`rms_att_post_weight`, `rms_ffn_post_weight`) when `form['post_norm']` is True."""
    rows = llama(d)
    if d.form["post_norm"]:
        rows = [*rows, d.stack("rms_att_post_weight", VECTOR, EVERY, d.dim),
                d.stack("rms_ffn_post_weight", VECTOR, EVERY, d.dim)]
    return rows


def olmo(d: Any) -> list[Row]:
    """AI2 OLMo 1 (T3064): non-parametric LayerNorm (no norm weight/bias tensors), SwiGLU FFN, RoPE,
    optional q/k/v biases, and optional QKV clipping (clip_qkv option)."""
    rows = [*embedding(d), *attention(d),
            d.stack("w1", MATRIX, EVERY, d.hidden_dim, d.dim),
            d.stack("w2", MATRIX, EVERY, d.dim, d.hidden_dim),
            d.stack("w3", MATRIX, EVERY, d.hidden_dim, d.dim),
            *rope_tables(d), *classifier(d)]
    if d.form["bias"]:
        rows += [d.stack("bq", VECTOR, ATTENDING, d.q_dim), d.stack("bk", VECTOR, ATTENDING, d.kv_dim),
                 d.stack("bv", VECTOR, ATTENDING, d.kv_dim)]
    return rows


def olmo2(d: Any) -> list[Row]:
    """AI2 OLMo 2 / OLMo 3 (T3064): Post-Norm RMSNorm (rms_att_post_weight, rms_ffn_post_weight, no pre-norms),
    full-width QK-Norm (q_dim / kv_dim), SwiGLU FFN, and RoPE."""
    return [*embedding(d), *attention(d), *full_qk_norms(d),
            d.stack("rms_att_post_weight", VECTOR, EVERY, d.dim),
            d.stack("w1", MATRIX, EVERY, d.hidden_dim, d.dim),
            d.stack("w2", MATRIX, EVERY, d.dim, d.hidden_dim),
            d.stack("w3", MATRIX, EVERY, d.hidden_dim, d.dim),
            d.stack("rms_ffn_post_weight", VECTOR, EVERY, d.dim),
            *final_norm_rows(d), *rope_tables(d), *classifier(d)]


def olmoe(d: Any) -> list[Row]:
    """AI2 OLMoE (T3064): Pre-Norm RMSNorm, full-width QK-Norm (q_dim / kv_dim),
    Sparse MoE SwiGLU FFN (64-expert Top-8 default), and RoPE."""
    return [*embedding(d), *attn_norm_rows(d), *attention(d), *full_qk_norms(d),
            *gated_ffn(d), *final_norm_rows(d), *rope_tables(d), *classifier(d)]


def qwen35(d: Any) -> list[Row]:
    """A Qwen3.5 (T229), its tensors stacked by the kind of the layer: those of the full-attention layers (q, its gate,
    k, v, o, the norms of the heads of q and k), those of the linear-attention layers (q, k and v in one matrix, z, the
    two small matrices of the gates, which are never quantized: they feed a sigmoid and an exp; the taps of the
    convolution, dt_bias, the decay, the norm of a value head, the output), and the FFN of every layer."""
    mixed, _, read = linear_widths(d.linear)
    values = d.linear["value_heads"]
    return [*embedding(d), *attn_norm_rows(d),
            *after(attention(d), "wq", d.stack("wg", MATRIX, ATTENDING, d.q_dim, d.dim)), *head_norms(d),
            d.stack("wqkv", MATRIX, STATEFUL, mixed, d.dim), d.stack("wz", MATRIX, STATEFUL, read, d.dim),
            d.stack("wb", VECTOR, STATEFUL, values, d.dim), d.stack("wa", VECTOR, STATEFUL, values, d.dim),
            d.stack("conv", VECTOR, STATEFUL, d.linear["conv"], mixed),
            d.stack("dt_bias", VECTOR, STATEFUL, values), d.stack("decay", VECTOR, STATEFUL, values),
            d.stack("delta_norm", VECTOR, STATEFUL, d.linear["value_dim"]), d.stack("wout", MATRIX, STATEFUL, d.dim, read),
            *gated_ffn(d), *final_norm_rows(d), *rope_tables(d), *classifier(d),
            *sparse_indexer_rows(d), *ngram_ple_rows(d)]


def lfm2(d: Any) -> list[Row]:
    """An LFM2 (T260), stacked by the kind of the layer too: those of the attention layers (q, k, v, o, the norms of the
    heads of q and k), those of the convolution layers (the matrix in, whose 3 dim rows are B, C and what B multiplies;
    the taps, which are never quantized; the matrix out), and the FFN of every layer."""
    return [*embedding(d), d.stack("rms_att_weight", VECTOR, EVERY, d.dim), *attention(d), *head_norms(d),
            d.stack("win", MATRIX, STATEFUL, 3 * d.dim, d.dim), d.stack("conv", VECTOR, STATEFUL, d.convolution["taps"], d.dim),
            d.stack("wout", MATRIX, STATEFUL, d.dim, d.dim),
            *gated_ffn(d), Row("rms_final_weight", VECTOR, (d.dim,)), *rope_tables(d), *classifier(d)]


def lfm3(d: Any) -> list[Row]:
    """An LFM3 (T619: Liquid AI's LFM3-1.7B): an LFM2's convolution and attention layers with a per-head sigmoid
    output gate (head_gate, as a Spark-X2.5's) and sandwich RMSNorms after each operator and FFN
    (rms_att_post_weight, rms_ffn_post_weight, as a Gemma 3's)."""
    return [*embedding(d), d.stack("rms_att_weight", VECTOR, EVERY, d.dim), *attention(d),
            d.stack("head_gate", MATRIX, ATTENDING, d.n_heads, d.dim), *head_norms(d),
            d.stack("win", MATRIX, STATEFUL, 3 * d.dim, d.dim), d.stack("conv", VECTOR, STATEFUL, d.convolution["taps"], d.dim),
            d.stack("wout", MATRIX, STATEFUL, d.dim, d.dim),
            d.stack("rms_att_post_weight", VECTOR, EVERY, d.dim),
            *gated_ffn(d), d.stack("rms_ffn_post_weight", VECTOR, EVERY, d.dim),
            Row("rms_final_weight", VECTOR, (d.dim,)), *rope_tables(d), *classifier(d)]


def gemma3(d: Any) -> list[Row]:
    """A Gemma 3 (T261): a Llama's tensors with the norms of the heads of q and k (a Qwen3's), and a second norm in each
    half of a layer, of what the attention and the FFN give before it joins the stream. One pair of RoPE tables, of the
    layers that attend over all the positions: those of its local layers the engine makes (local_layers())."""
    return [*embedding(d), d.stack("rms_att_weight", VECTOR, EVERY, d.dim), *attention(d), *head_norms(d),
            d.stack("rms_att_post_weight", VECTOR, EVERY, d.dim), *gated_ffn(d),
            d.stack("rms_ffn_post_weight", VECTOR, EVERY, d.dim),
            Row("rms_final_weight", VECTOR, (d.dim,)), *rope_tables(d), *classifier(d)]


def muse_glimmer(d: Any) -> list[Row]:
    """A Meta Muse Glimmer 1.5 (T3166): Gemma 3 sandwich RMSNorms (input, post_attention, pre_feedforward,
    post_feedforward), QK-Norm, per-element sigmoid attention output gate (`wg`), SwiGLU FFN, and hybrid
    sliding-window (RoPE) / global (NoPE) layers."""
    return [*embedding(d), d.stack("rms_att_weight", VECTOR, EVERY, d.dim),
            *after(attention(d), "wq", d.stack("wg", MATRIX, ATTENDING, d.q_dim, d.dim)), *head_norms(d),
            d.stack("rms_att_post_weight", VECTOR, EVERY, d.dim), *gated_ffn(d),
            d.stack("rms_ffn_post_weight", VECTOR, EVERY, d.dim),
            Row("rms_final_weight", VECTOR, (d.dim,)), *rope_tables(d), *classifier(d)]


def gemma2(d: Any) -> list[Row]:
    """A Gemma 2 (T612): a Gemma 3's tensors without the norms of the heads of q and k (its scores are capped by a tanh
    in their place: the plan's score_softcap, which no row says)."""
    return [*embedding(d), d.stack("rms_att_weight", VECTOR, EVERY, d.dim), *attention(d),
            d.stack("rms_att_post_weight", VECTOR, EVERY, d.dim), *gated_ffn(d),
            d.stack("rms_ffn_post_weight", VECTOR, EVERY, d.dim),
            Row("rms_final_weight", VECTOR, (d.dim,)), *rope_tables(d), *classifier(d)]


def exaone4(d: Any) -> list[Row]:
    """An EXAONE 4.0 (T3065): pure Post-Norm RMSNorm (no pre-attention or pre-FFN norms; rms_att_post_weight and
    rms_ffn_post_weight only), QK-Norm on q and k heads, SwiGLU FFN, and optional hybrid sliding-window/global NoPE."""
    return [*embedding(d), *attention(d), *head_norms(d),
            d.stack("rms_att_post_weight", VECTOR, EVERY, d.dim),
            d.stack("w1", MATRIX, EVERY, d.hidden_dim, d.dim),
            d.stack("w2", MATRIX, EVERY, d.dim, d.hidden_dim),
            d.stack("w3", MATRIX, EVERY, d.hidden_dim, d.dim),
            d.stack("rms_ffn_post_weight", VECTOR, EVERY, d.dim),
            Row("rms_final_weight", VECTOR, (d.dim,)), *rope_tables(d), *classifier(d)]


def gemma4(d: Any) -> list[Row]:
    """A Gemma 4 (T331): a Gemma 3's tensors, but stacked by the width of the layer: the attention of the layers whose
    heads are of the form's "wide" size (q, k, v, o and the norms of their heads, each name with "_wide") after the
    others', and the FFN of the layers of the form's "double" (twice hidden_dim: each name with "_double") after the
    others'; and a number every layer multiplies the stream by at its end (layer_scale). Its RoPE tables are of the
    layers that attend over all the positions, which are the wide ones where there are such."""
    rows, head = [*embedding(d)], d.wide_head or d.head_size
    if d.per_layer:
        # T329: the embedding of every layer (a row of it is P values for each layer, P its width), the projection of
        # the embedding's row into the same, and the norm of that projection (of P values, each layer's alike)
        width = d.n_layers * d.per_layer
        rows += [Row("per_layer_table", ROWS, (d.vocab_size, width)), Row("per_layer_projection", MATRIX, (width, d.dim)),
                 Row("per_layer_norm", VECTOR, (d.per_layer,))]
    rows.append(d.stack("rms_att_weight", VECTOR, EVERY, d.dim))
    # (T330: k, v and the norm of k's heads of the layers that compute their own keys and values)
    for per, kept, suffix, size, kv_heads in ((NARROW, NARROW_KEPT, "", d.head_size, d.n_kv_heads),
                                              (WIDE, WIDE_KEPT, "_wide", d.wide_head, d.wide_kv_heads)):
        if d.layers(per):
            q, kv = d.n_heads * size, kv_heads * size
            rows += [d.stack("wq" + suffix, MATRIX, per, q, d.dim), d.stack("wk" + suffix, MATRIX, kept, kv, d.dim),
                     d.stack("wv" + suffix, MATRIX, kept, kv, d.dim), d.stack("wo" + suffix, MATRIX, per, d.dim, q),
                     d.stack("q_norm" + suffix, VECTOR, per, size), d.stack("k_norm" + suffix, VECTOR, kept, size)]
    rows += [d.stack("rms_att_post_weight", VECTOR, EVERY, d.dim), d.stack("rms_ffn_weight", VECTOR, EVERY, d.dim)]
    for per, suffix, hidden in ((SINGLE, "", d.hidden_dim), (DOUBLE, "_double", 2 * d.hidden_dim)):
        if d.layers(per):
            rows += [d.stack("w1" + suffix, MATRIX, per, hidden, d.dim), d.stack("w2" + suffix, MATRIX, per, d.dim, hidden),
                     d.stack("w3" + suffix, MATRIX, per, hidden, d.dim)]
    rows.append(d.stack("rms_ffn_post_weight", VECTOR, EVERY, d.dim))
    if d.per_layer:
        # (T329: what every layer makes of its input: a gate of its own, the projection back, and its norm)
        rows += [d.stack("ple_gate", MATRIX, EVERY, d.per_layer, d.dim), d.stack("ple_proj", MATRIX, EVERY, d.dim, d.per_layer),
                 d.stack("ple_post", VECTOR, EVERY, d.dim)]
    return [*rows, d.stack("layer_scale", VECTOR, EVERY, 1),
            Row("rms_final_weight", VECTOR, (d.dim,)), Row("freq_cis_real", TABLE, (d.seq_len, head // 2)),
            Row("freq_cis_imag", TABLE, (d.seq_len, head // 2)), *classifier(d)]


def spark(d: Any) -> list[Row]:
    """A Spark-X2.5 (T342): a Llama's tensors and a gate of each head of the attention's output (g_proj: a value a head,
    whose sigmoid multiplies that head's output before wo), behind wo. q, k and v are one matrix in the original, which
    the converter cuts. Its RoPE tables are of the layers that attend over all the positions, which turn a part of
    each head; those of its local layers, which turn the whole of it, the engine makes (local_layers())."""
    return after(llama(d), "wo", d.stack("head_gate", MATRIX, ATTENDING, d.n_heads, d.dim))


def stablelm(d: Any) -> list[Row]:
    """A StableLM (T616: Japanese StableLM 3B 4E1T, StableLM 2): a Llama's tensors (SwiGLU, optional q/k/v biases)
    with LayerNorm biases after each norm weight."""
    rows = after(llama(d), "rms_att_weight", d.stack("ln_att_bias", VECTOR, EVERY, d.dim))
    rows = after(rows, "rms_ffn_weight", d.stack("ln_ffn_bias", VECTOR, EVERY, d.dim))
    return after(rows, "rms_final_weight", Row("ln_final_bias", VECTOR, (d.dim,)))


def cohere(d: Any) -> list[Row]:
    """A Cohere / Command-R / Command-A (T3063): parallel Attention+MLP sharing a single bias-free LayerNorm
    (input_layernorm), SwiGLU FFN, optional Q/K/V biases, and optional per-head QK LayerNorm."""
    rows = [
        *embedding(d),
        d.stack("rms_att_weight", VECTOR, EVERY, d.dim),
        *attention(d),
        d.stack("w1", MATRIX, EVERY, d.hidden_dim, d.dim),
        d.stack("w2", MATRIX, EVERY, d.dim, d.hidden_dim),
        d.stack("w3", MATRIX, EVERY, d.hidden_dim, d.dim),
        Row("rms_final_weight", VECTOR, (d.dim,)),
        *rope_tables(d),
        *classifier(d),
    ]
    if d.form["bias"]:
        rows += [
            d.stack("bq", VECTOR, ATTENDING, d.q_dim),
            d.stack("bk", VECTOR, ATTENDING, d.kv_dim),
            d.stack("bv", VECTOR, ATTENDING, d.kv_dim),
        ]
    if d.form["qk_norm"]:
        rows = rows + head_norms(d)
    return rows


def bitnet(d: Any) -> list[Row]:
    """A BitNet b1.58 (T283): a Llama's tensors and two more norms, of what the attention gives before wo (of the
    attention's width) and of what the gate makes before w2 (of hidden_dim), behind the matrices they are in front of."""
    rows = after(llama(d), "wo", d.stack("rms_att_sub_weight", VECTOR, ATTENDING, d.q_dim))
    return after(rows, "w3", d.stack("rms_ffn_sub_weight", VECTOR, EVERY, d.hidden_dim))


def gpt2(d: Any) -> list[Row]:
    """A GPT-2: LayerNorm (a weight and a bias), a bias after every projection, a learned table of positions instead
    of RoPE, and an FFN of two matrices instead of three (no gate). Same attention, of heads that fill dim.
    A GPT-NeoX is the same, except that it rotates part of each head (so it keeps the RoPE tables of the Llama layout
    in place of the table of positions)."""
    def vector(name: str, width: int = d.dim) -> Row:
        return d.stack(name, VECTOR, EVERY, width)
    q, k, v, o = attention(d, d.dim, d.dim)
    return [*embedding(d), *(rope_tables(d) if d.layout.rope else [Row("positions", POSITIONS, (d.seq_len, d.dim))]),
            vector("rms_att_weight"), vector("ln_att_bias"), q, k, v, vector("bq"), vector("bk"), vector("bv"),
            o, vector("bo"),
            vector("rms_ffn_weight"), vector("ln_ffn_bias"),
            d.stack("w1", MATRIX, EVERY, d.hidden_dim, d.dim), vector("b1", d.hidden_dim),
            d.stack("w2", MATRIX, EVERY, d.dim, d.hidden_dim), vector("b2"),
            Row("rms_final_weight", VECTOR, (d.dim,)), Row("ln_final_bias", VECTOR, (d.dim,)), *classifier(d)]


# ---- the architectures
# How much of a head RoPE turns (Layout's rope; None: none of it, the model has a learned table of positions)
# (T331: PROPORTIONAL, a Gemma 4's: the first rotary values of a head, by the angles of the whole head's width where
# PARTLY's are of the width it turns)
WHOLE, PARTLY, PROPORTIONAL = "whole", "partly", "proportional"
# The activation of an FFN (Layout's activation): a SiLU, or a GELU (its tanh form, which GPT-2 calls gelu_new), or
# (T342) a GELU of its exact form, by erf (transformers' "gelu": a Spark-X2.5's), or (T283) the square of a ReLU
# (transformers' "relu2": a BitNet b1.58's)
SILU, GELU, GELU_ERF, RELU2, QUICK_GELU, RELU, XIELU = (
    "silu", "gelu", "gelu_erf", "relu2", "quick_gelu", "relu", "xielu"
)
ACTIVATIONS = (SILU, GELU, GELU_ERF, RELU2, QUICK_GELU, RELU, XIELU)


