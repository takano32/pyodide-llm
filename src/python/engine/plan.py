# The plan Python hands src/runtime/forward.ts (T93, T359.5): what a model is to an engine outside Python, as one dict
# made in one place from the facts of the file (its header and form: engine/layout.py's Dims and rows), its dtype and how
# it is to be run. No model is needed to make one, and nothing here reads one: Llama gathers what it has and calls
# forward_plan(), and ExternalForward (engine/external.py) is handed the result.
#
# This file is under the Mozilla Public License 2.0 (the LICENSE file at the top of the repository), and it is
# derived from two works under the MIT License, whose notice follows: tairov/llama2.py
# (https://github.com/tairov/llama2.py; its LICENSE names no copyright holder) and karpathy/llama2.c
# (https://github.com/karpathy/llama2.c), Copyright (c) 2023 Andrej.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any, NamedTuple

import numpy as np

from engine.checkpoint import OUTLIER_CHANNELS, outlier_channels, outside
from engine.dtypes import DTYPES, QUANTIZED
from engine.layers import RMS_EPS, rotated_widths
from engine.layout import (
    ATTENDING,
    DOUBLE,
    NARROW,
    NARROW_KEPT,
    SINGLE,
    TABLE,
    WIDE,
    WIDE_KEPT,
    Dims,
    check_shared_windows,
    linear_widths,
    local_layers,
    stateful_kinds,
    unturned_layers,
)
from engine.proxy import plain

# the kind of a layer that attends over all the positions (and keeps keys and values); a layer that keeps a state in
# their place is of the kind its architecture has (engine/layout.py's Stateful, by its name: "linear", "convolution")
ATTENTION = "attention"
# T292: activation rounding modes for int8/int6 matrices under relaxed SIMD
ACTIVATIONS = ("7", "7-out", "7-down", "8")


class Settings(NamedTuple):
    """What a plan is made of besides the file (forward_plan()), as one value: a setting that is added is a field
    here and a line where it is read, and no argument of the functions in between.
    How the model is run: int8 (the matrices stay int8: the kernels compute on them), kv_start (the positions the keys
    and values begin with room for) and disable (T52's switches, of which "relaxed" and "kv16" are the plan's).
    What the file cannot say, the model's options: rotary (how many values of a head RoPE turns; 0: all),
    parallel_residual, rms_norm_eps, unturned (T255: the layers RoPE leaves alone), rotated (T237: rotated_form()'s
    {"block", "signs"}, None for a model in its own basis) and tables (the RoPE tables (cos, sin) of a file that has
    none of its own: rope_tables()'s; None where the file has them) and tiled (T363: FORM's, a linear-attention layer's
    output matrix reads its value heads in llama.cpp's order); local (T261: the model's local layers, local_layers()'s,
    None for a model without) and local_tables (their RoPE tables (cos, sin), which no file has); softcap (T331: the
    logits are softcap * tanh(logits / softcap); 0, as they are); score_softcap (T612: so are the attention's scores,
    after they are divided by the root of a head's size, a Gemma 2's; 0, as they are)."""
    int8: bool
    kv_start: int
    disable: tuple[str, ...] = ()
    rotary: int = 0
    parallel_residual: bool = False
    rms_norm_eps: float = RMS_EPS
    unturned: tuple[int, ...] = ()
    rotated: Any = None
    tables: Any = None
    tiled: bool = False
    local: Any = None
    local_tables: Any = None
    softcap: float = 0.0
    score_softcap: float = 0.0
    logit_scale: float | None = 1.0
    clip_qkv: float = 0.0
    activations: str = "7"


def layer_facts(dims: Dims, settings: Settings) -> list[dict[str, Any]]:
    """For every layer, what an engine has to know of it: {"kind": ATTENTION, or the layout's kind of a layer that
    keeps a state, "place": its place among the layers of its kind, which is where its tensors are in the file's stacks
    and its keys and values or its state in the engine, "rope": whether RoPE turns its q and k, "window": how many of
    the last positions it attends, its own among them (0: all of them), "local": whether RoPE turns it by the tables of
    the local layers (T261: two facts, which a model's local layers have together)}. All of it is the
    layout's: the slots and the kind are the Dims', a model has RoPE where its file has (or leaves out) the tables,
    and only a layer that attends is turned, but the layers the settings say RoPE leaves alone (T255: the Dims refuses
    those that are none of this model's).
    T331: and, of every layer, "head": the size of its heads; "rotary": how many values of a head RoPE turns (a local
    layer the whole head, the others the plan's "rotary"); "wide": its attention's tensors are the stacks of the form's
    "wide" (q, k, v, o and the norms of the heads, each name with "_wide"); "stack": its place in its attention's
    stacks; "double": its FFN's are the form's "double" (each name with "_double"); "ffn": its place in its FFN's
    stacks. Every layer of a model without wide heads or a wide FFN has its own head_size, its place and its number.
    T330: and "kept": its place in the stacks of k, v and the norm of k's heads (-1: it computes no keys and values of
    its own, and reads those of another), "reads": the place, among the layers of its kind, of the layer whose keys and
    values it attends over (its own place where it keeps its own).
    A fact of a layer that an engine needs goes here, as another key of every layer's dict (and where it is a model's
    option, as another field of Settings)."""
    unturned = unturned_layers(dims.arch, dims.n_layers, settings.unturned)
    local = local_layers(dims.arch, dims.n_layers, settings.local) or {"layers": (), "window": 0}
    check_shared_windows(dims.sharing, local)
    turning = any(row.role == TABLE for row in dims.rows())
    wide, double = dims.layers(WIDE), dims.layers(DOUBLE)
    narrow, single = dims.layers(NARROW), dims.layers(SINGLE)
    kept = {per: dims.layers(per) for per in (NARROW_KEPT, WIDE_KEPT)}
    attending = dims.layers(ATTENDING)
    sources: dict[int, int] = dict(zip(*dims.sharing.values(), strict=False)) if dims.sharing else {}
    facts: list[dict[str, Any]] = []
    for layer, (state, place) in enumerate(dims.slots):
        here, head = not state and layer in local["layers"], dims.head_of(layer)
        facts.append({
            "kind": dims.stateful_kind if state else ATTENTION,
            "place": place,
            "rope": turning and not state and layer not in unturned,
            "window": local["window"] if here else 0,
            "local": here,
            "head": head,
            "kv_heads": dims.kv_heads_of(layer),
            "rotary": head if here else (int(settings.rotary) or head),
            "wide": layer in wide,
            "stack": wide.index(layer) if layer in wide else (narrow.index(layer) if layer in narrow else place),
            "double": layer in double,
            "ffn": double.index(layer) if layer in double else single.index(layer),
            **sharing(layer, place, state, kept[WIDE_KEPT if layer in wide else NARROW_KEPT], attending, sources),
        })
    return facts


def sharing(
    layer: int,
    place: int,
    state: bool,
    kept: Sequence[int],
    attending: Sequence[int],
    sources: Mapping[int, int],
) -> dict[str, int]:
    """T330: a layer's "kept" and "reads" (layer_facts())"""
    if state:
        return {"kept": place, "reads": place}
    return {"kept": kept.index(layer) if layer in kept else -1, "reads": attending.index(sources.get(layer, layer))}


def plan_widths(dims: Dims) -> dict[str, Any]:
    """The widths an engine sizes its buffers by, which are not in the header: "q" (q and the attention's output: the
    heads together), "kv" (k and v), "linear" (of a linear-attention layer: "mixed", what the convolution runs over;
    "keys", q or k; "read", v, which the output matrix reads; None where there are no such layers) and "rotated" (the
    widths of what the model's matrices read, each of which a rotated basis has its signs for, T237)."""
    linear_cfg: Any = getattr(dims, "linear", None)
    linear = dict(zip(("mixed", "keys", "read"), linear_widths(linear_cfg), strict=False)) if linear_cfg else None
    # (T331: of the widest heads, where a model's layers differ in theirs)
    # (T331: of the widest heads and the widest FFN, where a model's layers differ in theirs)
    head, hidden = max(dims.head_size, dims.wide_head), 2 * dims.hidden_dim if dims.double else dims.hidden_dim
    if dims.moe is not None:
        hidden = max(hidden, dims.moe["expert_dim"], dims.moe["shared_dim"])
    kv = (
        max(dims.n_kv_heads * dims.head_size, dims.wide_kv_heads * dims.wide_head)
        if dims.wide
        else dims.n_kv_heads * dims.head_size
    )
    return {
        "q": dims.n_heads * head,
        "kv": kv,
        "linear": linear,
        "rotated": rotated_widths(dims.dim, dims.n_heads * head, hidden, linear_cfg),
    }


def forward_plan(
    dims: Dims,
    dtype: str,
    read: Callable[[int, int], Any],
    settings: Settings | None = None,
    **said: Any,
) -> dict[str, Any]:
    """The plan of a model for an engine outside Python (forward.ts's createForward()), a dict.

    What the file is: dims (engine/layout.py's Dims: the header and the form), dtype (a name of DTYPES), and read(offset,
    length), the bytes of the file, of which the final norm's weight is looked at for its outlier channels (T92).
    Everything else, the model's options and how it is run: settings (a Settings), or its fields by their names.

    The keys: the header's numbers; "tensors", where every row of the file is ({name: Tensor.plan()}, the classifier of
    a model without one of its own under both names); "derived", the bytes of the few arrays Python computes (the RoPE
    tables, those of the local layers, the signs of a rotated basis); "outliers"; the form's "linear" and "convolution"; and, from T359.5,
    "tiled" and "own_kinds" (T363.5: the form's "tiled", and whether it has "kinds"); "layers" (layer_facts()) and "widths" (plan_widths()), so that an engine need not work out again which layer is of
    which kind; and, from T375.2, the facts of the architecture an engine's layers differ by, under the names its
    record has them by (engine/layout.py's Layout): "layer_norm", "gated_ffn" and (T261) "activation". forward.ts reads these and no name
    of an architecture ("arch" is there for a person who looks at a plan). What the rows say is no key here, as it is
    no field there: a bias, the norms of a head, the table of positions are read where the plan has their tensors."""
    resolved_settings = Settings(**said) if settings is None else settings
    int8, disable, rotated, tables = (
        resolved_settings.int8,
        resolved_settings.disable,
        resolved_settings.rotated,
        resolved_settings.tables,
    )
    layers = layer_facts(dims, resolved_settings)
    if resolved_settings.local_tables is None and any(layer["local"] for layer in layers):
        # (T510: a plan of local layers without their tables, which no file has, would have the engine turn them by
        # none; Llama always hands them in, so this is a caller's mistake, never a visitor's)
        raise ValueError("A plan of a model with local layers needs their RoPE tables: local_tables=.")
    held = outside(dims.rows(), dtype)
    # (the classifier of a model that has no other is its embedding, under both names)
    held.setdefault("wcls", held["token_embedding_table"])
    tensors = {name: tensor.plan() for name, tensor in held.items()}
    derived: dict[str, bytes] = {}
    if tables is not None:
        derived = {
            name: np.ascontiguousarray(table, dtype=np.float32).tobytes()
            for name, table in zip(("freq_cis_real", "freq_cis_imag"), tables, strict=False)
        }
    if resolved_settings.local_tables is not None:
        # T261: the tables of the local layers, at every dtype (no file has them)
        derived.update({
            name: np.ascontiguousarray(table, dtype=np.float32).tobytes()
            for name, table in zip(("local_cis_real", "local_cis_imag"), resolved_settings.local_tables, strict=False)
        })
    if rotated is not None:
        # T237: the signs of every width, with the transform's 1 / sqrt(block) in them (what the kernel multiplies by)
        scale = np.float32(1.0 / math.sqrt(rotated["block"]))
        derived.update({f"signs.{width}": (signs * scale).tobytes() for width, signs in rotated["signs"].items()})
    channels: list[int] = []
    # (T237: not in a rotated basis, where the classifier reads R of its input: the rotation spreads a channel
    # over its block, and a column of the stored matrix is no channel's)
    # (T363.5: nor of a classifier the form gave a kind that is no dtype's packing: llama.cpp's blocks are multiplied
    # as they are, their activations in all 8 bits, and no weight of them is read alone)
    classifier = held["wcls"]
    if int8 and rotated is None and "rms_final_weight" in held and classifier.kind in {DTYPES[name].short for name in QUANTIZED}:
        raw = read(held["rms_final_weight"].offset, dims.dim * 4)
        weight = np.frombuffer(bytes(plain(raw)), dtype=np.float32)
        channels = [int(c) for c in outlier_channels(weight, min(OUTLIER_CHANNELS, dims.dim))]
    activations = str(resolved_settings.activations or "7")
    if activations not in ACTIVATIONS:
        raise ValueError(f"Unsupported activations: {activations!r} (expected one of {', '.join(ACTIVATIONS)})")
    return {
        "arch": dims.arch,
        "dim": dims.dim,
        "hidden_dim": dims.hidden_dim,
        "n_layers": dims.n_layers,
        "n_heads": dims.n_heads,
        "n_kv_heads": dims.n_kv_heads,
        "head_size": dims.head_size,
        "vocab_size": dims.vocab_size,
        "seq_len": dims.seq_len,
        "rotary": int(resolved_settings.rotary) or dims.head_size,
        "parallel_residual": bool(resolved_settings.parallel_residual),
        "kv_start": resolved_settings.kv_start,
        "rms_norm_eps": resolved_settings.rms_norm_eps,
        "shared_classifier": dims.shared,
        "int8": bool(int8),
        "relaxed": "relaxed" not in disable,
        "activations": activations,
        "tensors": tensors,
        "derived": derived,
        "outliers": channels,
        # T229, T260: the layers that keep a state, under their kind's name (a Qwen3.5's "linear", an LFM2's
        # "convolution"): every kind of the table, None where the model has none of it (T639.6: from the table)
        **{name: getattr(dims, name) for name in stateful_kinds()},
        # T255: the layers RoPE leaves alone
        "unturned": list(unturned_layers(dims.arch, dims.n_layers, resolved_settings.unturned)),
        # T237: the block of a rotated basis (0: the model's own basis); its signs are in derived
        "rotated": rotated["block"] if rotated else 0,
        # T110: the keys and values of an int8 model may be float16 (forward.ts uses that on a shared memory)
        "half_kv": bool(int8) and "kv16" not in disable,
        # T363.5: a linear-attention layer's output matrix has its columns in llama.cpp's order of the value heads
        "tiled": bool(resolved_settings.tiled),
        # T363.5: some rows are stored in kinds of their own (the form's "kinds")
        "own_kinds": dims.kinds is not None,
        # T359.5: every layer's kind, its place among its kind and whether RoPE turns it; and the widths
        "layers": layers,
        "widths": plan_widths(dims),
        # T375.2: the kind of the norms (LayerNorms, of a weight and a bias; else RMSNorms) and of the FFN (gated:
        # three matrices and a SiLU; else GPT-2's two, their biases and a GELU), which are two facts
        "layer_norm": bool(dims.layout.layer_norm),
        "gated_ffn": bool(dims.layout.gated_ffn),
        # T261: the FFN's activation, "silu" or "gelu" (a third fact: a Gemma's gated FFN has GPT-2's GELU)
        "activation": dims.layout.activation,
        # T331: a fourth, the heads of v are normalized (a Gemma 4's, without a weight); and the logits are capped
        # (softcap * tanh(logits / softcap); 0: as they are)
        "value_norm": bool(dims.layout.value_norm),
        "softcap": float(resolved_settings.softcap or 0.0),
        # T612: the attention's scores are capped too (score_softcap * tanh(scores / score_softcap), after the root
        # of a head's size; 0: as they are)
        "score_softcap": float(resolved_settings.score_softcap or 0.0),
        "logit_scale": float(1.0 if resolved_settings.logit_scale is None else resolved_settings.logit_scale),
        # T3064: OLMo 1 / OLMoE optional QKV clamping [-clip_qkv, clip_qkv] (0: disabled)
        "clip_qkv": float(resolved_settings.clip_qkv or 0.0),
        "moe": dims.moe,
        "sparse_attn": dims.sparse_attn,
        "gated_residual": dims.gated_residual,
        "ngram_ple": dims.ngram_ple,
    }
