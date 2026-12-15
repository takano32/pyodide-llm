"""Architecture layout registry and layer fact helpers (re-exports Row, Dims, and row builders)."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import NamedTuple

from engine.layout_core import GATED_DELTA, SHORT_CONVOLUTION, Stateful
from engine.layout_defs import (
    GELU,
    GELU_ERF,
    PARTLY,
    PROPORTIONAL,
    RELU2,
    SILU,
    WHOLE,
    Dims,
    Row,
    after,
    attention,
    bitnet,
    classifier,
    embedding,
    gated_ffn,
    gemma2,
    gemma3,
    gemma4,
    gpt2,
    gpt_oss,
    head_norms,
    lfm2,
    lfm3,
    llama,
    qwen35,
    rope_tables,
    spark,
    stablelm,
)
from engine.proxy import plain

__all__ = [
    "Dims",
    "GELU",
    "GELU_ERF",
    "LAYOUTS",
    "LOCAL",
    "Layout",
    "PARTLY",
    "PROPORTIONAL",
    "RELU2",
    "Row",
    "SILU",
    "WHOLE",
    "layout_of",
    "local_layers",
    "stateful_form",
    "stateful_kinds",
    "tensor_rows",
    "after",
    "attention",
    "bitnet",
    "classifier",
    "embedding",
    "gated_ffn",
    "gemma2",
    "gemma3",
    "gemma4",
    "gpt2",
    "gpt_oss",
    "head_norms",
    "lfm2",
    "lfm3",
    "llama",
    "qwen35",
    "rope_tables",
    "spark",
    "stablelm",
    "unturned_layers",
]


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
# T3007.4: OpenAI gpt-oss (Llama + output projection bias bo, alternating sliding-window local layers, YaRN RoPE,
# learned per-head attn_sinks, and Sparse MoE with router/expert biases + clipped SwiGLU).
LAYOUTS["gpt_oss"] = LAYOUTS["llama"]._replace(rows=gpt_oss, local=True)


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
