"""Architecture layout tables and tensor row specifications (split from layout.py for T709)."""

from typing import NamedTuple

from engine.dtypes import BLOCKS, BYTES, CODEBOOKS
from engine.layout_core import (
    ATTENDING,
    CLASSIFIER,
    CODES,
    DOUBLE,
    EMBEDDING,
    EVERY,
    MATRIX,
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
    double_form,
    form_of,
    gated_residual_form,
    kinds_form,
    kinds_of,
    linear_widths,
    moe_form,
    ngram_ple_form,
    shared_form,
    slots_of,
    sparse_attn_form,
    wide_form,
)


class Row(NamedTuple):
    """A tensor of the file. name: the attribute the engine holds it as (and its key in the plan forward.ts gets).
    kind: how it is stored where that is not the file's way with a row of its role (the form's "kinds"), see
    kind_of(): a kind's name, or one for each layer of a stack (a tuple)."""
    name: str
    role: str
    shape: tuple
    per: str | None = None
    kind: str | None = None


class Dims:
    """The numbers the rows' shapes are made of: the header's 7 ints, and what the form (FORM) adds to them. form: the
    form whole, for what a layout alone reads of it."""

    def __init__(self, header, form=None):
        self.form = form = form_of(form)
        (self.dim, self.hidden_dim, self.n_layers, self.n_heads, self.n_kv_heads, vocab_size,
         self.seq_len) = (int(value) for value in header)
        # (a negative vocabulary in the header: the classifier is a tensor of its own)
        self.vocab_size, self.shared = abs(vocab_size), vocab_size > 0
        from engine.layouts import layout_of, stateful_form, stateful_kinds

        self.arch, self.layout = form["arch"], layout_of(form["arch"])
        # the size of a head where it is not dim / n_heads (T124: Qwen3 0.6B has 16 heads of 128 in a dim of 1024);
        # q and the attention's output are n_heads * head_size wide
        self.head_size = int(form["head_dim"]) or self.dim // self.n_heads
        self.q_dim, self.kv_dim = self.n_heads * self.head_size, self.n_kv_heads * self.head_size
        # the layers that keep a state, where the layout has such: their numbers under the kind's name (linear,
        # convolution: None in a model of another kind, or of none), and the kind's name, None where every layer attends
        kind, numbers = self.layout.stateful, stateful_form(self.arch, form, self.n_layers)
        for name in stateful_kinds():
            setattr(self, name, numbers if kind is not None and name == kind.name else None)
        self.stateful_kind = kind and kind.name
        self.slots = slots_of(kind.layers(numbers, self.n_layers) if kind is not None else [False] * self.n_layers)
        self.kinds = kinds_form(form["kinds"])
        # T331: the layers whose heads are of a size of their own, and those whose FFN is twice as wide (None: none)
        self.wide, self.double = wide_form(form["wide"], self.n_layers), double_form(form["double"], self.n_layers)
        if (self.wide or self.double) and not self.layout.wide:
            raise ValueError(f"The architecture {self.arch!r} has no layers of heads or of an FFN of another width.")
        self.wide_head = self.wide["head_dim"] if self.wide else 0
        self.wide_kv_heads = self.wide.get("kv_heads", self.n_kv_heads) if self.wide else self.n_kv_heads
        if self.n_heads % self.wide_kv_heads:
            raise ValueError(f"{self.wide_kv_heads} wide key-value heads do not divide {self.n_heads} heads.")
        # T329: the width of every layer's input of its own table (0: none)
        self.moe = moe_form(form["moe"])
        self.sparse_attn = sparse_attn_form(form["sparse_attn"])
        self.gated_residual = gated_residual_form(form["gated_residual"])
        self.ngram_ple = ngram_ple_form(form["ngram_ple"])
        if self.ngram_ple and self.ngram_ple.get("weights"):
            ple_layers = self.ngram_ple.get("layers", [self.ngram_ple["target_layer"]])
            for layer in ple_layers:
                if layer < 0 or layer >= self.n_layers:
                    raise ValueError(f"A model of {self.n_layers} layers has no PLE layer {layer}.")
        self.per_layer = int(form["per_layer"] or 0)
        if self.per_layer < 0 or (self.per_layer and not self.layout.wide):
            raise ValueError(f"The architecture {self.arch!r} has no embedding of every layer of {self.per_layer}.")
        # T330: the layers that read another's keys and values (None: none), of that one's size of heads and an attending
        # one
        # (sharing: shared is the classifier's, above)
        self.sharing = shared_form(form["kv_shared"], self.n_layers)
        if self.sharing:
            if not self.layout.wide:
                raise ValueError(f"The architecture {self.arch!r} has no layers that read another's keys and values.")
            attending = self.layers(ATTENDING)
            for layer, source in zip(self.sharing["layers"], self.sharing["from"], strict=False):
                if (layer not in attending or source not in attending or self.head_of(layer) != self.head_of(source)
                        or self.kv_heads_of(layer) != self.kv_heads_of(source)):
                    raise ValueError(f"Layer {layer} cannot read the keys and values of layer {source}.")

    def rows(self):
        """The tensors of the checkpoint, as rows in file order: its architecture's layout, each with the kind the
        form gives it where it gives one."""
        rows = list(self.layout.rows(self))
        if self.form["attn_sinks"]:
            rows.append(self.stack("attn_sinks", VECTOR, ATTENDING, self.n_heads))
        if self.kinds is None:
            return rows
        unknown = sorted(set(self.kinds) - {row.name for row in rows})
        if unknown:
            raise ValueError(f"This model has no tensor called {unknown[0]!r} to store in a kind of its own.")
        rows = [row._replace(kind=self.kinds.get(row.name)) for row in rows]
        for row in rows:
            if isinstance(row.kind, tuple) and (row.per is None or len(row.kind) != row.shape[0]):
                raise ValueError(f"The tensor {row.name!r} is given {len(row.kind)} kinds, one for a layer, and it is "
                                 f"{'no stack of layers' if row.per is None else f'a stack of {row.shape[0]}'}.")
        # (T363) the codebooks of llama.cpp's blocks, last, where a row is of such a kind
        blocks = any(kind in BLOCKS and kind != "MXFP4" for row in rows for kind in kinds_of(row))
        return [*rows, Row("codebooks", CODES, (CODEBOOKS,), kind=BYTES.name)] if blocks else rows

    def layers(self, per):
        """The layers a stack covers, in the order of the stack."""
        if per in (NARROW, WIDE):
            wide = self.wide["layers"] if self.wide else ()
            return [layer for layer in self.layers(ATTENDING) if (layer in wide) == (per == WIDE)]
        if per in (NARROW_KEPT, WIDE_KEPT):
            shared = self.sharing["layers"] if self.sharing else ()
            return [layer for layer in self.layers(NARROW if per == NARROW_KEPT else WIDE) if layer not in shared]
        if per in (SINGLE, DOUBLE):
            return [layer for layer in range(self.n_layers) if (layer in (self.double or ())) == (per == DOUBLE)]
        if per == PLE_LAYERS:
            if not self.ngram_ple or not self.ngram_ple.get("weights"):
                return []
            layers = self.ngram_ple.get("layers")
            return [int(layer) for layer in layers] if layers is not None else [int(self.ngram_ple["target_layer"])]
        return [layer for layer, (stateful, _) in enumerate(self.slots)
                if per == EVERY or stateful == (per == STATEFUL)]

    def head_of(self, layer):
        """T331: the size of a layer's heads: the form's "wide" one where the layer is of those."""
        return self.wide_head if self.wide and layer in self.wide["layers"] else self.head_size

    def kv_heads_of(self, layer):
        """T332: the number of key-value heads of a layer: the form's "wide" one where it differs."""
        return self.wide_kv_heads if self.wide and layer in self.wide["layers"] else self.n_kv_heads

    def stack(self, name, role, per, *shape):
        """A row with one tensor of this shape for each of the layers of per."""
        return Row(name, role, (len(self.layers(per)), *shape), per)


# The parts the layouts are made of. A layout is a function of the Dims that returns the rows in file order, and a
# new one is written from these and from the others (after() puts rows behind a row of another layout).
def embedding(d):
    return [Row("token_embedding_table", EMBEDDING, (d.vocab_size, d.dim))]


def attention(d, q_dim=None, kv_dim=None):
    """q, k, v and o of the layers that attend."""
    q_dim, kv_dim = q_dim or d.q_dim, kv_dim or d.kv_dim
    return [d.stack("wq", MATRIX, ATTENDING, q_dim, d.dim), d.stack("wk", MATRIX, ATTENDING, kv_dim, d.dim),
            d.stack("wv", MATRIX, ATTENDING, kv_dim, d.dim), d.stack("wo", MATRIX, ATTENDING, d.dim, q_dim)]


def head_norms(d):
    """The RMSNorm weights of q and k, of a head's size (Qwen3, T124)."""
    return [d.stack("q_norm", VECTOR, ATTENDING, d.head_size), d.stack("k_norm", VECTOR, ATTENDING, d.head_size)]


def full_qk_norms(d):
    """Full-width RMSNorm weights of q (q_dim) and k (kv_dim) for OLMo 2 and OLMoE (T3064)."""
    return [d.stack("q_norm", VECTOR, ATTENDING, d.q_dim), d.stack("k_norm", VECTOR, ATTENDING, d.kv_dim)]


def _has_hyper_connections(d):
    """T3009.2: True when the checkpoint replaces RMSNorm/output_norm with 4-stream Hyper-Connections."""
    return bool(d.gated_residual and d.gated_residual.get("hyper_connections"))


def attn_norm_rows(d):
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


def ffn_norm_rows(d):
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


def final_norm_rows(d):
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


def gated_ffn(d):
    """The norm before the FFN and its three matrices (gate, down, up), or Sparse MoE router + experts (T836.1)."""
    if d.moe is not None:
        m = d.moe
        rows = [
            *ffn_norm_rows(d),
            d.stack("moe_router", VECTOR, EVERY, m["experts"], d.dim),
        ]
        if m.get("router_bias"):
            rows.append(d.stack("moe_router_bias", VECTOR, EVERY, m["experts"]))
        rows.extend([
            d.stack("moe_w1", MATRIX, EVERY, m["experts"], m["expert_dim"], d.dim),
            d.stack("moe_w2", MATRIX, EVERY, m["experts"], d.dim, m["expert_dim"]),
            d.stack("moe_w3", MATRIX, EVERY, m["experts"], m["expert_dim"], d.dim),
        ])
        if m.get("expert_bias"):
            rows.extend([
                d.stack("moe_b1", VECTOR, EVERY, m["experts"], m["expert_dim"]),
                d.stack("moe_b2", VECTOR, EVERY, m["experts"], d.dim),
                d.stack("moe_b3", VECTOR, EVERY, m["experts"], m["expert_dim"]),
            ])
        if m["shared"] > 0:
            rows.extend([
                d.stack("moe_shared_w1", MATRIX, EVERY, m["shared_dim"], d.dim),
                d.stack("moe_shared_w2", MATRIX, EVERY, d.dim, m["shared_dim"]),
                d.stack("moe_shared_w3", MATRIX, EVERY, m["shared_dim"], d.dim),
            ])
            if m.get("shared_gate"):
                rows.append(d.stack("moe_shared_gate", VECTOR, EVERY, d.dim))
        return rows
    return [*ffn_norm_rows(d), d.stack("w1", MATRIX, EVERY, d.hidden_dim, d.dim),
            d.stack("w2", MATRIX, EVERY, d.dim, d.hidden_dim), d.stack("w3", MATRIX, EVERY, d.hidden_dim, d.dim)]


def rope_tables(d):
    if d.layout.rope is None:
        return []
    return [Row("freq_cis_real", TABLE, (d.seq_len, d.head_size // 2)), Row("freq_cis_imag", TABLE, (d.seq_len, d.head_size // 2))]


def classifier(d):
    return [] if d.shared else [Row("wcls", CLASSIFIER, (d.vocab_size, d.dim))]


def sparse_indexer_rows(d):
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


def ngram_ple_rows(d):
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


def after(rows, name, *more):
    """rows with more put behind the row called name."""
    at = [row.name for row in rows].index(name) + 1
    return [*rows[:at], *more, *rows[at:]]


def llama(d):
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


def gpt_oss(d):
    """An OpenAI gpt-oss (T3007.4): a Llama's tensors with an output-projection bias (bo) alongside q/k/v biases
    when bias is enabled, MoE router/expert biases + clipped SwiGLU, learned per-head attn_sinks, and alternating
    sliding-window local layers."""
    rows = llama(d)
    if d.form["bias"]:
        rows = after(rows, "bv", d.stack("bo", VECTOR, ATTENDING, d.dim))
    return rows


def glm4(d):
    """A GLM-4 / GLM-4.5 / GLM-4 MoE (T3062): a Llama's tensors (partial RoPE, optional Q/K/V biases, optional
    QK-Norm, and optional Sparse MoE + shared expert) with optional Post-Attention and Post-MLP RMSNorms
    (`rms_att_post_weight`, `rms_ffn_post_weight`) when `form['post_norm']` is True."""
    rows = llama(d)
    if d.form["post_norm"]:
        rows = [*rows, d.stack("rms_att_post_weight", VECTOR, EVERY, d.dim),
                d.stack("rms_ffn_post_weight", VECTOR, EVERY, d.dim)]
    return rows


def olmo(d):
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


def olmo2(d):
    """AI2 OLMo 2 / OLMo 3 (T3064): Post-Norm RMSNorm (rms_att_post_weight, rms_ffn_post_weight, no pre-norms),
    full-width QK-Norm (q_dim / kv_dim), SwiGLU FFN, and RoPE."""
    return [*embedding(d), *attention(d), *full_qk_norms(d),
            d.stack("rms_att_post_weight", VECTOR, EVERY, d.dim),
            d.stack("w1", MATRIX, EVERY, d.hidden_dim, d.dim),
            d.stack("w2", MATRIX, EVERY, d.dim, d.hidden_dim),
            d.stack("w3", MATRIX, EVERY, d.hidden_dim, d.dim),
            d.stack("rms_ffn_post_weight", VECTOR, EVERY, d.dim),
            *final_norm_rows(d), *rope_tables(d), *classifier(d)]


def olmoe(d):
    """AI2 OLMoE (T3064): Pre-Norm RMSNorm, full-width QK-Norm (q_dim / kv_dim),
    Sparse MoE SwiGLU FFN (64-expert Top-8 default), and RoPE."""
    return [*embedding(d), *attn_norm_rows(d), *attention(d), *full_qk_norms(d),
            *gated_ffn(d), *final_norm_rows(d), *rope_tables(d), *classifier(d)]


def qwen35(d):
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


def lfm2(d):
    """An LFM2 (T260), stacked by the kind of the layer too: those of the attention layers (q, k, v, o, the norms of the
    heads of q and k), those of the convolution layers (the matrix in, whose 3 dim rows are B, C and what B multiplies;
    the taps, which are never quantized; the matrix out), and the FFN of every layer."""
    return [*embedding(d), d.stack("rms_att_weight", VECTOR, EVERY, d.dim), *attention(d), *head_norms(d),
            d.stack("win", MATRIX, STATEFUL, 3 * d.dim, d.dim), d.stack("conv", VECTOR, STATEFUL, d.convolution["taps"], d.dim),
            d.stack("wout", MATRIX, STATEFUL, d.dim, d.dim),
            *gated_ffn(d), Row("rms_final_weight", VECTOR, (d.dim,)), *rope_tables(d), *classifier(d)]


def lfm3(d):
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


def gemma3(d):
    """A Gemma 3 (T261): a Llama's tensors with the norms of the heads of q and k (a Qwen3's), and a second norm in each
    half of a layer, of what the attention and the FFN give before it joins the stream. One pair of RoPE tables, of the
    layers that attend over all the positions: those of its local layers the engine makes (local_layers())."""
    return [*embedding(d), d.stack("rms_att_weight", VECTOR, EVERY, d.dim), *attention(d), *head_norms(d),
            d.stack("rms_att_post_weight", VECTOR, EVERY, d.dim), *gated_ffn(d),
            d.stack("rms_ffn_post_weight", VECTOR, EVERY, d.dim),
            Row("rms_final_weight", VECTOR, (d.dim,)), *rope_tables(d), *classifier(d)]


def gemma2(d):
    """A Gemma 2 (T612): a Gemma 3's tensors without the norms of the heads of q and k (its scores are capped by a tanh
    in their place: the plan's score_softcap, which no row says)."""
    return [*embedding(d), d.stack("rms_att_weight", VECTOR, EVERY, d.dim), *attention(d),
            d.stack("rms_att_post_weight", VECTOR, EVERY, d.dim), *gated_ffn(d),
            d.stack("rms_ffn_post_weight", VECTOR, EVERY, d.dim),
            Row("rms_final_weight", VECTOR, (d.dim,)), *rope_tables(d), *classifier(d)]


def exaone4(d):
    """An EXAONE 4.0 (T3065): pure Post-Norm RMSNorm (no pre-attention or pre-FFN norms; rms_att_post_weight and
    rms_ffn_post_weight only), QK-Norm on q and k heads, SwiGLU FFN, and optional hybrid sliding-window/global NoPE."""
    return [*embedding(d), *attention(d), *head_norms(d),
            d.stack("rms_att_post_weight", VECTOR, EVERY, d.dim),
            d.stack("w1", MATRIX, EVERY, d.hidden_dim, d.dim),
            d.stack("w2", MATRIX, EVERY, d.dim, d.hidden_dim),
            d.stack("w3", MATRIX, EVERY, d.hidden_dim, d.dim),
            d.stack("rms_ffn_post_weight", VECTOR, EVERY, d.dim),
            Row("rms_final_weight", VECTOR, (d.dim,)), *rope_tables(d), *classifier(d)]


def gemma4(d):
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


def spark(d):
    """A Spark-X2.5 (T342): a Llama's tensors and a gate of each head of the attention's output (g_proj: a value a head,
    whose sigmoid multiplies that head's output before wo), behind wo. q, k and v are one matrix in the original, which
    the converter cuts. Its RoPE tables are of the layers that attend over all the positions, which turn a part of
    each head; those of its local layers, which turn the whole of it, the engine makes (local_layers())."""
    return after(llama(d), "wo", d.stack("head_gate", MATRIX, ATTENDING, d.n_heads, d.dim))


def stablelm(d):
    """A StableLM (T616: Japanese StableLM 3B 4E1T, StableLM 2): a Llama's tensors (SwiGLU, optional q/k/v biases)
    with LayerNorm biases after each norm weight."""
    rows = after(llama(d), "rms_att_weight", d.stack("ln_att_bias", VECTOR, EVERY, d.dim))
    rows = after(rows, "rms_ffn_weight", d.stack("ln_ffn_bias", VECTOR, EVERY, d.dim))
    return after(rows, "rms_final_weight", Row("ln_final_bias", VECTOR, (d.dim,)))


def cohere(d):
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


def bitnet(d):
    """A BitNet b1.58 (T283): a Llama's tensors and two more norms, of what the attention gives before wo (of the
    attention's width) and of what the gate makes before w2 (of hidden_dim), behind the matrices they are in front of."""
    rows = after(llama(d), "wo", d.stack("rms_att_sub_weight", VECTOR, ATTENDING, d.q_dim))
    return after(rows, "w3", d.stack("rms_ffn_sub_weight", VECTOR, EVERY, d.hidden_dim))


def gpt2(d):
    """A GPT-2: LayerNorm (a weight and a bias), a bias after every projection, a learned table of positions instead
    of RoPE, and an FFN of two matrices instead of three (no gate). Same attention, of heads that fill dim.
    A GPT-NeoX is the same, except that it rotates part of each head (so it keeps the RoPE tables of the Llama layout
    in place of the table of positions)."""
    vector = lambda name, width=d.dim: d.stack(name, VECTOR, EVERY, width)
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


