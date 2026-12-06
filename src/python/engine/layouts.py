"""Architecture layout tables and tensor row specifications (split from layout.py for T709)."""

import math
from collections.abc import Callable
from typing import NamedTuple

from engine.dtypes import BLOCKS, BYTES, CODEBOOKS
from engine.layout import (
    ATTENDING,
    CLASSIFIER,
    CODES,
    DOUBLE,
    EMBEDDING,
    EVERY,
    GATED_DELTA,
    MATRIX,
    NARROW,
    NARROW_KEPT,
    POSITIONS,
    ROWS,
    SHORT_CONVOLUTION,
    SINGLE,
    STATEFUL,
    TABLE,
    VECTOR,
    WIDE,
    WIDE_KEPT,
    Stateful,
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
from engine.proxy import plain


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
        rows = self.layout.rows(self)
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
        blocks = any(kind in BLOCKS for row in rows for kind in kinds_of(row))
        return rows + [Row("codebooks", CODES, (CODEBOOKS,), kind=BYTES.name)] if blocks else rows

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


def gated_ffn(d):
    """The norm before the FFN and its three matrices (gate, down, up), or Sparse MoE router + experts (T836.1)."""
    if d.moe is not None:
        m = d.moe
        rows = [
            d.stack("rms_ffn_weight", VECTOR, EVERY, d.dim),
            d.stack("moe_router", VECTOR, EVERY, m["experts"], d.dim),
            d.stack("moe_w1", MATRIX, EVERY, m["experts"], m["expert_dim"], d.dim),
            d.stack("moe_w2", MATRIX, EVERY, m["experts"], d.dim, m["expert_dim"]),
            d.stack("moe_w3", MATRIX, EVERY, m["experts"], m["expert_dim"], d.dim),
        ]
        if m["shared"] > 0:
            rows.extend([
                d.stack("moe_shared_w1", MATRIX, EVERY, m["shared_dim"], d.dim),
                d.stack("moe_shared_w2", MATRIX, EVERY, d.dim, m["shared_dim"]),
                d.stack("moe_shared_w3", MATRIX, EVERY, m["shared_dim"], d.dim),
            ])
        return rows
    return [d.stack("rms_ffn_weight", VECTOR, EVERY, d.dim), d.stack("w1", MATRIX, EVERY, d.hidden_dim, d.dim),
            d.stack("w2", MATRIX, EVERY, d.dim, d.hidden_dim), d.stack("w3", MATRIX, EVERY, d.hidden_dim, d.dim)]


def rope_tables(d):
    return [Row("freq_cis_real", TABLE, (d.seq_len, d.head_size // 2)), Row("freq_cis_imag", TABLE, (d.seq_len, d.head_size // 2))]


def classifier(d):
    return [] if d.shared else [Row("wcls", CLASSIFIER, (d.vocab_size, d.dim))]


def after(rows, name, *more):
    """rows with more put behind the row called name."""
    at = [row.name for row in rows].index(name) + 1
    return [*rows[:at], *more, *rows[at:]]


def llama(d):
    """A Llama (llama2.c's file), and what was added behind it so that a checkpoint without is the file it always
    was: the q, k and v biases of a Qwen2, then the norms of the heads of q and k of a Qwen3."""
    rows = [*embedding(d), d.stack("rms_att_weight", VECTOR, EVERY, d.dim), *attention(d), *gated_ffn(d),
            Row("rms_final_weight", VECTOR, (d.dim,)), *rope_tables(d), *classifier(d)]
    if d.form["bias"]:
        rows += [d.stack("bq", VECTOR, ATTENDING, d.q_dim), d.stack("bk", VECTOR, ATTENDING, d.kv_dim),
                 d.stack("bv", VECTOR, ATTENDING, d.kv_dim)]
    return rows + head_norms(d) if d.form["qk_norm"] else rows


def qwen35(d):
    """A Qwen3.5 (T229), its tensors stacked by the kind of the layer: those of the full-attention layers (q, its gate,
    k, v, o, the norms of the heads of q and k), those of the linear-attention layers (q, k and v in one matrix, z, the
    two small matrices of the gates, which are never quantized: they feed a sigmoid and an exp; the taps of the
    convolution, dt_bias, the decay, the norm of a value head, the output), and the FFN of every layer."""
    mixed, _, read = linear_widths(d.linear)
    values = d.linear["value_heads"]
    return [*embedding(d), d.stack("rms_att_weight", VECTOR, EVERY, d.dim),
            *after(attention(d), "wq", d.stack("wg", MATRIX, ATTENDING, d.q_dim, d.dim)), *head_norms(d),
            d.stack("wqkv", MATRIX, STATEFUL, mixed, d.dim), d.stack("wz", MATRIX, STATEFUL, read, d.dim),
            d.stack("wb", VECTOR, STATEFUL, values, d.dim), d.stack("wa", VECTOR, STATEFUL, values, d.dim),
            d.stack("conv", VECTOR, STATEFUL, d.linear["conv"], mixed),
            d.stack("dt_bias", VECTOR, STATEFUL, values), d.stack("decay", VECTOR, STATEFUL, values),
            d.stack("delta_norm", VECTOR, STATEFUL, d.linear["value_dim"]), d.stack("wout", MATRIX, STATEFUL, d.dim, read),
            *gated_ffn(d), Row("rms_final_weight", VECTOR, (d.dim,)), *rope_tables(d), *classifier(d)]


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
    return rows + [d.stack("layer_scale", VECTOR, EVERY, 1),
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
SILU, GELU, GELU_ERF, RELU2 = "silu", "gelu", "gelu_erf", "relu2"


class Layout(NamedTuple):
    """An architecture: the layout of its file, and what of its forward pass is not the same in all of them, as
    facts. Whatever in the engine differs by the architecture reads one of these, and nothing compares the name: a
    new architecture is a record of LAYOUTS, the function of its rows where no other's are its own, and, where its
    layers are of a new kind, that kind (a Stateful, and its steps in the forward passes). One that is another but
    for a fact is that one's record with the fact replaced (LAYOUTS["llama"]._replace(...)).
    What the rows already say is no fact here: a bias is added where the file has one (bq, bo), the heads of q and k
    are normalized where it has those norms, a position's row is added where it has the table, and what the attention
    and the FFN give is normalized where it has the norms for that (rms_att_post_weight, rms_ffn_post_weight), and what
    wo and w2 read where it has those (T283: rms_att_sub_weight, rms_ffn_sub_weight)."""
    # (the Dims) -> the tensors of the file as rows, in file order
    rows: Callable
    # the kind of its layers that keep a state in place of keys and values, where it has such layers
    stateful: Stateful | None = None
    # how much of each head of q and k RoPE turns: WHOLE, PARTLY or PROPORTIONAL (the options say how many values:
    # "rotary"; T331: a local layer turns its whole head all the same), or None
    rope: str | None = WHOLE
    # yarn's magnitude is in the RoPE tables the engine makes for a file that has none (rope_magnitude(); T258: and
    # longrope's attention factor, of the same place)
    yarn_magnitude: bool = False
    # its norms are LayerNorms, of a weight and a bias (RMSNorms, of a weight, otherwise)
    layer_norm: bool = False
    # its FFN is gated: three matrices, w2(act(w1 x) * w3 x) (otherwise GPT-2's: two and their biases, w2 act(w1 x + b1) + b2)
    gated_ffn: bool = True
    # its matrices may be in a rotated basis (T237)
    rotatable: bool = False
    # some of its layers may be ones RoPE leaves alone (T255)
    unturned: bool = False
    # the activation of its FFN, SILU, GELU, GELU_ERF or RELU2: of the gate of a gated one (a Llama's is a SiLU, T261: a
    # Gemma's a GELU, T342: a Spark-X2.5's the exact GELU, T283: a BitNet's the ReLU's square), of the one matrix's
    # output of GPT-2's. Another fact than
    # gated_ffn: a Gemma's FFN is gated as a Llama's is
    activation: str = SILU
    # some of its layers may be local ones (T261): they attend a window of the last positions, and RoPE turns their q
    # and k by a base of their own (local_layers())
    local: bool = False
    # T331: what its attention reads of v is normalized head by head (an RMSNorm without a weight)
    value_norm: bool = False
    # T331: some of its layers may have heads of another size, or an FFN twice as wide (the form's "wide", "double")
    wide: bool = False


# by the architecture's name (FORM's "arch")
LAYOUTS = {
    "llama": Layout(llama, yarn_magnitude=True, rotatable=True, unturned=True),
    "gpt2": Layout(gpt2, rope=None, layer_norm=True, gated_ffn=False, activation=GELU),
    "neox": Layout(gpt2, rope=PARTLY, layer_norm=True, gated_ffn=False, activation=GELU),
    "qwen35": Layout(qwen35, stateful=GATED_DELTA, rope=PARTLY, rotatable=True),
    "lfm2": Layout(lfm2, stateful=SHORT_CONVOLUTION),
    "gemma3": Layout(gemma3, activation=GELU, local=True),
    "gemma4": Layout(gemma4, rope=PROPORTIONAL, activation=GELU, local=True, value_norm=True, wide=True),
    # T342: local layers that turn their whole heads, and the others a quarter of theirs (a Gemma 3's local layers and a
    # GPT-NeoX's RoPE), a gate of each head's output and the exact GELU
    "spark": Layout(spark, rope=PARTLY, activation=GELU_ERF, local=True),
}
# T649.2: PLaMo 3, a Gemma 3's layers (a norm behind the attention and the FFN as well as in front, the norms of the
# heads, local layers) with a Llama's SiLU in the gate, and yarn's magnitude in the tables of the layers that attend
# all the positions
LAYOUTS["plamo3"] = LAYOUTS["gemma3"]._replace(activation=SILU, yarn_magnitude=True)
# T612: Gemma 2, a Gemma 3's layers without the norms of the heads of q and k (its caps of the scores and of the logits,
# and its one local layer of every two, are the options': no fact of the layout)
LAYOUTS["gemma2"] = LAYOUTS["gemma3"]._replace(rows=gemma2)
# T283: BitNet b1.58, a Llama's layers with a norm in front of wo and one in front of w2 (rows of its file) and the
# square of a ReLU in the gate of its FFN
LAYOUTS["bitnet"] = LAYOUTS["llama"]._replace(rows=bitnet, activation=RELU2)
# T258: Phi-3 and Phi-4 mini (Microsoft's, model_type "phi3"), a Llama's layers whose RoPE may turn the first values of
# each head only (Phi-4 mini's partial_rotary_factor 0.75; a Phi-3 mini's turns all of them). Its tables carry the
# magnitude of the RoPE scaling (longrope's attention factor) as a Llama's do yarn's
LAYOUTS["phi3"] = LAYOUTS["llama"]._replace(rope=PARTLY)
# T616: StableLM (LayerNorm, partial RoPE, SwiGLU, optional q/k/v biases and parallel residual)
LAYOUTS["stablelm"] = Layout(stablelm, rope=PARTLY, layer_norm=True, gated_ffn=True, activation=SILU)
# T619: LFM3 (short convolutions + sliding/full attention + per-head sigmoid output gate + sandwich norms + proportional RoPE)
LAYOUTS["lfm3"] = Layout(lfm3, stateful=SHORT_CONVOLUTION, rope=PROPORTIONAL, local=True)


def layout_of(arch):
    """The architecture of this name (FORM's "arch"), and a ValueError for a name that is none's: a mistyped one was
    read as a Llama until T359.6, and ran as another model without a word."""
    layout = LAYOUTS.get(arch) if isinstance(arch, str) else None
    if layout is None:
        raise ValueError(f"There is no architecture called {arch!r}: {', '.join(LAYOUTS)}.")
    return layout


def unturned_layers(arch, n_layers, layers):
    """The layers RoPE leaves alone (T255) of a model of this architecture with n_layers layers, in order, from what
    its options say of them (a list of Python's or of JavaScript's, or nothing): a ValueError for an architecture
    that has no such layers, or for a layer the model has not."""
    layers = plain(layers)
    layers = tuple(sorted({int(layer) for layer in layers or ()}))
    if layers and (not layout_of(arch).unturned or not 0 <= layers[0] <= layers[-1] < n_layers):
        raise ValueError("The layers RoPE leaves alone are layers of a Llama, and none of another architecture.")
    return layers


# (the keys of a model's local layers, as its options say them)
LOCAL = ("layers", "window", "rope_theta")


def local_layers(arch, n_layers, local):
    """The local layers (T261) of a model of this architecture with n_layers layers, from what its options say of them
    (a dict of Python's or of JavaScript's, or nothing): {"layers": which they are, in order, "window": how many of the
    last positions each attends, its own among them, "rope_theta": the base RoPE turns their q and k by}; None for a
    model without any. A Gemma 3's "sliding_attention" layers: five of every six, a window of 512 and a base of 1e4
    where the others' is 1e6. The file is the same whichever layers they are, so the options say it, as they say the
    layers RoPE leaves alone. A ValueError for an architecture that has no such layers, for a layer the model has not,
    and for what is no window or no base."""
    local = plain(local)
    if not local:
        return None
    layers = tuple(sorted({int(layer) for layer in local["layers"]}))
    window, theta = int(local["window"]), float(local["rope_theta"])
    if not layout_of(arch).local or (layers and not 0 <= layers[0] <= layers[-1] < n_layers) or window < 1 \
            or not (math.isfinite(theta) and theta > 0):
        raise ValueError("The local layers are layers of a Gemma 3 with a window and a base of RoPE, and none of "
                         "another architecture.")
    return {"layers": layers, "window": window, "rope_theta": theta} if layers else None


def stateful_kinds():
    """The kinds of layers that keep a state, of all the architectures, by name."""
    return {layout.stateful.name: layout.stateful for layout in LAYOUTS.values() if layout.stateful is not None}


def stateful_form(arch, form, n_layers):
    """The numbers of the layers that keep a state of a model of this architecture and form (FORM, as form_of() gives
    it) with n_layers layers, as the kind's parse() reads them; None for an architecture whose layers all attend.
    The one place that holds a form to its architecture: a ValueError where the form does not say the layers the
    architecture has, says layers of a kind it has not, or says what are no numbers of them."""
    kind = layout_of(arch).stateful
    said = [name for name in stateful_kinds() if form[name] is not None]
    if said != ([kind.name] if kind is not None else []):
        raise ValueError(f"The architecture {arch!r} and the layers of its form go together: it has "
                         f"{kind.name if kind is not None else 'none'} that keep a state, and the form says "
                         f"{', '.join(said) or 'none'}.")
    return kind.parse(form[kind.name], n_layers) if kind is not None else None


def tensor_rows(header, form=None):
    """The tensors of a checkpoint with this header (7 ints) and form (FORM), as rows in file order."""
    return Dims(header, form).rows()


# ---- how a row is stored, and where
