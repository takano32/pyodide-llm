# What a model's file holds: the tensors of a checkpoint as rows (name, role, shape, which layers a stack covers), for
# each of the layouts, in the order of the file; the form a file does not say (FORM); how each row is stored in a file
# of a dtype, and where. Everything that needs the order of the tensors reads it here (T359): the converter's Writer
# (and scripts/quantize.py through it, T640.8), checkpoint_dtype(), the engine's attributes, external_tensors(), and
# conversion_plan() by the rows' names.
# What a kind of storage is (its bytes, its groups) is engine/dtypes.py's, which this file reads, and nothing else of
# the engine or of the converter: both read it.
# The architectures are one table here too (LAYOUTS, T359.6): what the file of each holds and what its forward pass is,
# as facts that every part of the engine reads in place of comparing the architecture's name.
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
from collections.abc import Callable, Iterable, Mapping
from typing import Any, NamedTuple, cast

from engine.dtypes import BLOCKS, DTYPES
from engine.proxy import plain

# ---- the form
# The form of a checkpoint: what sets its tensors and sizes its forward pass besides the 7 ints of the header, which
# the legacy file cannot say (see Llama.__init__), with the value of a file that says nothing. The converter writes
# them into the options, and one dict of these names goes to everything that lays the file out or sizes it
# (tensor_rows() below and what reads it, forward.ts's footprint()), so that another one is added where it is used,
# not along the way (T144).
# arch: the architecture, a name of LAYOUTS (below).
# linear (T229): the linear-attention layers of arch "qwen35", see linear_form(); None where there are none.
# rotated (T237): a rotated basis, which moves no tensor: the same ones are stored in another basis.
# convolution (T260): the convolution layers of arch "lfm2", see convolution_form(); None where there are none.
# (linear and convolution are the kinds of layers that keep a state: each such kind has its numbers under its own
# name here, Stateful below, and stateful_form() holds them to the architecture)
# kinds (T359): the rows that are not stored the way the file's dtype stores a row of their role, see kinds_form();
# None where every row is, which is every file a conversion writes unless it is asked to keep a GGUF's blocks (T363).
# tiled (T363): a linear-attention layer's output matrix has its columns in llama.cpp's order of the value heads (every
# key head's first one, then every key head's second, ...), which moves no tensor: its input is put in that order.
# wide (T331): the layers whose heads are of a size of their own (a Gemma 4's full-attention layers: 512 where the
# others' are 256), see wide_form(): their q, k, v, o and the norms of their heads are stacks of their own. None: none.
# double (T331): the layers whose FFN is twice as wide (a Gemma 4 E2B's last 20), see double_form(): its three
# matrices are stacks of their own. None: none.
# kv_shared (T330): the layers that read the keys and values of a layer before them in place of their own, see
# shared_form(): they have no k, v and norm of k's heads. None: none.
# per_layer (T329): the width of the input every layer takes of its own table (a Gemma 4's per-layer embedding:
# hidden_size_per_layer_input, 256); 0: none.
FORM: dict[str, Any] = {"bias": False, "arch": "llama", "qk_norm": False, "head_dim": 0, "linear": None, "rotated": None,
        "convolution": None, "kinds": None, "tiled": None, "wide": None, "double": None, "kv_shared": None,
        "per_layer": 0, "moe": None, "mla": None, "sparse_attn": None, "gated_residual": None, "ngram_ple": None,
        "attn_sinks": False, "post_norm": False}


def form_of(options: Any = None) -> dict[str, Any]:
    """The form (FORM's keys, each with its default where options has none) out of options, a dict with those and
    any others (the options of a model, a manifest's). Dicts from JavaScript are read too (a JsProxy). A key given as
    None (a JSON null, or JavaScript's undefined) says nothing, as head_size() reads "head_dim": null: it had
    checkpoint_dtype() fail on int(None) while footprint() counted dim / heads (the review of T144)."""
    options = plain(options) or {}
    return {key: default if options.get(key) is None else options[key] for key, default in FORM.items()}


# (what a Gated DeltaNet layer computes with these numbers: the comment on Qwen3.5 in engine/layers.py)
LINEAR = ("every", "key_heads", "value_heads", "key_dim", "value_dim", "conv")


def linear_form(linear: Any, n_layers: int | None = None) -> dict[str, Any] | None:
    """The numbers of a hybrid model's linear-attention layers, FORM's "linear", as a dict of ints (LINEAR's keys:
    every "every"-th layer is a full-attention one, the heads and their sizes, the taps of the convolution), from a
    dict of Python or of JavaScript. None for a model without such layers. n_layers: the header's, which have to be
    enough for one full-attention layer."""
    if linear is None:
        return None
    linear = plain(linear)
    numbers = {key: int(linear[key]) for key in LINEAR}
    if min(numbers.values()) < 1 or numbers["every"] < 2 or numbers["value_heads"] % numbers["key_heads"]:
        raise ValueError(f"These are not the numbers of linear-attention layers: {numbers}.")
    if n_layers is not None and n_layers < numbers["every"]:
        raise ValueError(f"A model of {n_layers} layers has no full-attention layer where every {numbers['every']}th is one.")
    out: dict[str, Any] = dict(numbers)
    if linear.get("norm_gate") is not None:
        norm_gate = str(linear["norm_gate"])
        if norm_gate not in ("silu", "sigmoid"):
            raise ValueError(f"Invalid linear norm_gate: {linear['norm_gate']!r}.")
        if norm_gate != "silu":
            out["norm_gate"] = norm_gate
    return out


def linear_widths(linear: Mapping[str, Any]) -> tuple[int, int, int]:
    """(the values the convolution runs over: q, k and v; those of q or of k; those of v) of a linear-attention layer."""
    keys, values = linear["key_heads"] * linear["key_dim"], linear["value_heads"] * linear["value_dim"]
    return 2 * keys + values, keys, values




# T836.1: Sparse MoE parameters: experts (routed), top_k active, shared experts count, expert_dim, shared_dim, norm_topk
MOE = ("experts", "top_k", "shared", "expert_dim", "shared_dim", "norm_topk")


def moe_form(moe: Any) -> dict[str, Any] | None:
    """T836.1: Sparse MoE form parameters as a validated dict, or None for dense FFN models."""
    if moe is None:
        return None
    moe = plain(moe)
    experts = int(moe["experts"])
    top_k = int(moe["top_k"])
    shared = int(moe.get("shared", 0))
    expert_dim = int(moe["expert_dim"])
    shared_dim = int(moe.get("shared_dim", 0))
    norm_topk = bool(moe.get("norm_topk", True))
    if experts < 2 or top_k < 1 or top_k > experts or shared < 0 or expert_dim < 1 or shared_dim < 0:
        raise ValueError(f"Invalid MoE form parameters: {moe!r}.")
    if (shared > 0) != (shared_dim > 0):
        raise ValueError(f"MoE shared ({shared}) and shared_dim ({shared_dim}) must both be zero or both positive.")
    out: dict[str, Any] = {"experts": experts, "top_k": top_k, "shared": shared, "expert_dim": expert_dim,
           "shared_dim": shared_dim, "norm_topk": norm_topk}
    if "router" in moe and moe["router"] is not None:
        router = str(moe["router"])
        if router not in ("softmax", "sigmoid"):
            raise ValueError(f"Invalid MoE router: {router!r}.")
        out["router"] = router
    if "routed_scaling_factor" in moe and moe["routed_scaling_factor"] is not None:
        scale = float(moe["routed_scaling_factor"])
        if scale <= 0.0:
            raise ValueError(f"Invalid MoE routed_scaling_factor: {scale!r}.")
        out["routed_scaling_factor"] = scale
    if "expert_norm" in moe and moe["expert_norm"] is not None:
        out["expert_norm"] = bool(moe["expert_norm"])
    if "dense_layers" in moe and moe["dense_layers"] is not None:
        out["dense_layers"] = [int(i) for i in moe["dense_layers"]]
    if "router_bias" in moe and moe["router_bias"] is not None:
        out["router_bias"] = bool(moe["router_bias"])
    if "expert_bias" in moe and moe["expert_bias"] is not None:
        out["expert_bias"] = bool(moe["expert_bias"])
    if "swiglu_limit" in moe and moe["swiglu_limit"] is not None:
        raw_limit = moe["swiglu_limit"]
        if isinstance(raw_limit, bool):
            raise ValueError(f"Invalid MoE swiglu_limit: {raw_limit!r}.")
        limit = float(raw_limit)
        if not math.isfinite(limit) or limit <= 0.0:
            raise ValueError(f"Invalid MoE swiglu_limit: {raw_limit!r}.")
        out["swiglu_limit"] = limit
    if "swiglu_alpha" in moe and moe["swiglu_alpha"] is not None:
        raw_alpha = moe["swiglu_alpha"]
        if isinstance(raw_alpha, bool):
            raise ValueError(f"Invalid MoE swiglu_alpha: {raw_alpha!r}.")
        alpha = float(raw_alpha)
        if not math.isfinite(alpha) or alpha <= 0.0:
            raise ValueError(f"Invalid MoE swiglu_alpha: {raw_alpha!r}.")
        out["swiglu_alpha"] = alpha
    if "shared_gate" in moe and moe["shared_gate"] is not None:
        shared_gate = bool(moe["shared_gate"])
        if shared_gate and shared <= 0:
            raise ValueError("MoE shared_gate requires shared > 0 and shared_dim > 0.")
        out["shared_gate"] = shared_gate
    if "n_group" in moe and moe["n_group"] is not None:
        raw_ng = moe["n_group"]
        if isinstance(raw_ng, bool) or not isinstance(raw_ng, int) or raw_ng < 1 or experts % raw_ng != 0:
            raise ValueError(f"Invalid MoE n_group: {raw_ng!r} for {experts} experts.")
        out["n_group"] = raw_ng
    if "topk_group" in moe and moe["topk_group"] is not None:
        raw_tkg = moe["topk_group"]
        if isinstance(raw_tkg, bool) or not isinstance(raw_tkg, int) or raw_tkg < 1:
            raise ValueError(f"Invalid MoE topk_group: {raw_tkg!r}.")
        if "n_group" in out and raw_tkg > out["n_group"]:
            raise ValueError(f"MoE topk_group ({raw_tkg}) exceeds n_group ({out['n_group']}).")
        out["topk_group"] = raw_tkg
    if "selection_bias" in moe and moe["selection_bias"] is not None:
        out["selection_bias"] = bool(moe["selection_bias"])
    return out


# T3172: DeepSeek Multi-Head Latent Attention (MLA) parameters
MLA = ("kv_lora_rank", "qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim")


def mla_form(mla: Any) -> dict[str, Any] | None:
    """T3172: DeepSeek MLA form parameters as a validated dict, or None for standard GQA/MHA models."""
    if mla is None:
        return None
    mla = plain(mla)
    kv_lora_rank = int(mla["kv_lora_rank"])
    qk_nope_head_dim = int(mla["qk_nope_head_dim"])
    qk_rope_head_dim = int(mla["qk_rope_head_dim"])
    v_head_dim = int(mla["v_head_dim"])
    if kv_lora_rank < 1 or qk_nope_head_dim < 1 or qk_rope_head_dim < 2 or qk_rope_head_dim % 2 != 0 or v_head_dim < 1:
        raise ValueError(f"Invalid MLA form parameters: {mla!r}.")
    out: dict[str, Any] = {
        "kv_lora_rank": kv_lora_rank,
        "qk_nope_head_dim": qk_nope_head_dim,
        "qk_rope_head_dim": qk_rope_head_dim,
        "v_head_dim": v_head_dim,
    }
    raw_q_lora = mla.get("q_lora_rank")
    if raw_q_lora is not None:
        q_lora_rank = int(raw_q_lora)
        if q_lora_rank < 1:
            raise ValueError(f"Invalid MLA q_lora_rank: {raw_q_lora!r}.")
        out["q_lora_rank"] = q_lora_rank
    return out


# T837.1.1: Qwen Sparse Attention block Indexer parameters
SPARSE_ATTN = ("index_heads", "index_dim", "block_size", "top_blocks")


def sparse_attn_form(sparse_attn: Any) -> dict[str, Any] | None:
    """T837.1.1, T3009.3: Qwen Sparse Attention Indexer parameters as a validated dict, or None for dense attention."""
    if sparse_attn is None:
        return None
    sparse_attn = plain(sparse_attn)
    index_heads = int(sparse_attn.get("index_heads", 4))
    index_dim = int(sparse_attn.get("index_dim", 128))
    block_size = int(sparse_attn.get("block_size", 4))
    top_blocks = int(sparse_attn.get("top_blocks", 512))
    if index_heads < 1 or index_dim < 1 or block_size < 1 or top_blocks < 1:
        raise ValueError(f"Invalid sparse_attn form parameters: {sparse_attn!r}.")
    out: dict[str, Any] = {"index_heads": index_heads, "index_dim": index_dim,
                 "block_size": block_size, "top_blocks": top_blocks}
    if sparse_attn.get("weights"):
        out["weights"] = True
    return out


# T838.1: Gated Residuals multi-stream parameters
GATED_RESIDUAL = ("streams", "rank")


def gated_residual_form(gated_residual: Any) -> dict[str, int | bool] | None:
    """T838.1, T3009.2: Gated Residuals / Hyper-Connections parameters as a validated dict, or None."""
    if gated_residual is None:
        return None
    gated_residual = plain(gated_residual)
    streams = int(gated_residual.get("streams", 4))
    rank = int(gated_residual.get("rank", 256))
    if streams < 2 or rank < 1:
        raise ValueError(f"Invalid gated_residual form parameters: {gated_residual!r}.")
    out: dict[str, int | bool] = {"streams": streams, "rank": rank}
    if "hyper_connections" in gated_residual and gated_residual["hyper_connections"] is not None:
        raw_hc = gated_residual["hyper_connections"]
        if not isinstance(raw_hc, bool):
            raise ValueError(f"Invalid gated_residual hyper_connections: {raw_hc!r}.")
        if raw_hc:
            out["hyper_connections"] = True
    return out


# T839.1: N-gram Embedding (PLE) OPFS on-demand table parameters
NGRAM_PLE = ("n", "buckets", "dim", "target_layer", "quant")


def ngram_ple_form(ngram_ple: Any) -> dict[str, Any] | None:
    """T839.1, T3009.3: N-gram PLE parameters as a validated dict, or None where absent."""
    if ngram_ple is None:
        return None
    ngram_ple = plain(ngram_ple)
    n = int(ngram_ple.get("n", 3))
    buckets = int(ngram_ple["buckets"])
    dim = int(ngram_ple["dim"])
    target_layer = int(ngram_ple.get("target_layer", 2))
    quant = str(ngram_ple.get("quant", "int8"))
    if n < 1 or buckets < 1 or dim < 1 or target_layer < 0 or quant not in ("int8", "int4"):
        raise ValueError(f"Invalid ngram_ple form parameters: {ngram_ple!r}.")
    out: dict[str, Any] = {"n": n, "buckets": buckets, "dim": dim, "target_layer": target_layer, "quant": quant}
    if ngram_ple.get("weights"):
        out["weights"] = True
    if ngram_ple.get("layers") is not None:
        layers = sorted({int(layer) for layer in plain(ngram_ple["layers"])})
        if not layers or layers[0] < 0:
            raise ValueError(f"Invalid ngram_ple layers: {ngram_ple['layers']!r}.")
        out["layers"] = layers
    if ngram_ple.get("conv_kernel") is not None:
        conv_kernel = int(ngram_ple["conv_kernel"])
        if conv_kernel < 1:
            raise ValueError(f"Invalid ngram_ple conv_kernel: {conv_kernel!r}.")
        out["conv_kernel"] = conv_kernel
    if ngram_ple.get("embed_dim") is not None:
        embed_dim = int(ngram_ple["embed_dim"])
        if embed_dim < 1:
            raise ValueError(f"Invalid ngram_ple embed_dim: {embed_dim!r}.")
        out["embed_dim"] = embed_dim
    if ngram_ple.get("proj_dim") is not None:
        proj_dim = int(ngram_ple["proj_dim"])
        if proj_dim < 1:
            raise ValueError(f"Invalid ngram_ple proj_dim: {proj_dim!r}.")
        out["proj_dim"] = proj_dim
    if ngram_ple.get("heads_per_ngram") is not None:
        heads_per_ngram = int(ngram_ple["heads_per_ngram"])
        if heads_per_ngram < 1:
            raise ValueError(f"Invalid ngram_ple heads_per_ngram: {heads_per_ngram!r}.")
        out["heads_per_ngram"] = heads_per_ngram
    if ngram_ple.get("head_vocab_sizes") is not None:
        sizes = [int(v) for v in plain(ngram_ple["head_vocab_sizes"])]
        if not sizes or any(v < 1 for v in sizes):
            raise ValueError(f"Invalid ngram_ple head_vocab_sizes: {ngram_ple['head_vocab_sizes']!r}.")
        out["head_vocab_sizes"] = sizes
    if ngram_ple.get("head_offsets") is not None:
        offsets = [int(v) for v in plain(ngram_ple["head_offsets"])]
        if any(v < 0 for v in offsets):
            raise ValueError(f"Invalid ngram_ple head_offsets: {ngram_ple['head_offsets']!r}.")
        out["head_offsets"] = offsets
    if ngram_ple.get("layer_multipliers") is not None:
        mults = [int(v) for v in plain(ngram_ple["layer_multipliers"])]
        if any(v < 1 for v in mults):
            raise ValueError(f"Invalid ngram_ple layer_multipliers: {ngram_ple['layer_multipliers']!r}.")
        out["layer_multipliers"] = mults
    return out


# (what a convolution layer computes: the comment on LFM2 in engine/layers.py)
CONVOLUTION = ("layers", "taps")


def convolution_form(convolution: Any, n_layers: int | None = None) -> dict[str, Any] | None:
    """The convolution layers of an LFM2, FORM's "convolution", as {"layers": a letter for every layer, "c" for a
    convolution layer and "a" for one that attends, "taps": how many tokens the convolution reads}, from a dict of
    Python or of JavaScript. None for a model without such layers. n_layers: the header's, which the letters have to be
    as many as."""
    if convolution is None:
        return None
    convolution = plain(convolution)
    layers, taps = str(convolution["layers"]), int(convolution["taps"])
    if not layers or set(layers) - set("ac") or taps < 2 or (n_layers is not None and len(layers) != n_layers):
        raise ValueError(f"These are not the convolution layers of a model: {layers!r} with {taps} taps.")
    return {"layers": layers, "taps": taps}


def row_kind(row: str, kind: Any) -> str:
    """T502.4: a row's own kind in FORM's "kinds" (a block's or a dtype's), naming the row and blocks on refusal."""
    name = str(kind)
    if name in BLOCKS or name in DTYPES:
        return name
    raise ValueError(f"The form gives {row} the kind {name}: a row of a kind of its own is one of llama.cpp's blocks, int8, int6, ternary, binary, float16 or float32.")


def kinds_form(kinds: Any) -> dict[str, str | tuple[str, ...]] | None:
    """The rows of a file that are stored in a kind of their own, FORM's "kinds", as {the row's name: the kind's (a
    dtype's or a block's), or a tuple of them, one for each layer of its stack}, from a dict of Python or of
    JavaScript (a list for the tuple): a file whose tensors are of several kinds (T363) says here which, since its
    size cannot. None where there are none."""
    kinds = plain(kinds)
    def named(row: str, kind: Any) -> str | tuple[str, ...]:
        return row_kind(row, kind) if isinstance(kind, str) else tuple(row_kind(row, one) for one in kind)
    return {str(name): named(str(name), kind) for name, kind in kinds.items()} if kinds else None


def layer_list(layers: Any, n_layers: int | None) -> tuple[int, ...]:
    """Layers by their numbers, sorted and each once, from a list of Python's or of JavaScript's; a ValueError for one
    that a model of n_layers layers has not (n_layers None: any)."""
    layers = plain(layers)
    layers = tuple(sorted({int(layer) for layer in layers or ()}))
    if layers and (layers[0] < 0 or (n_layers is not None and layers[-1] >= n_layers)):
        raise ValueError(f"A model of {n_layers} layers has no layer {layers[0] if layers[0] < 0 else layers[-1]}.")
    return layers


def wide_form(wide: Any, n_layers: int | None = None) -> dict[str, Any] | None:
    """T331: the layers whose heads are of a size of their own, FORM's "wide", as {"layers": which they are, in order,
    "head_dim": the size of their heads} (and T332 optionally "kv_heads", the key-value heads of those layers where they
    differ, and "k_eq_v", True where they have no v_proj of their own), from a dict of Python or of JavaScript. None for
    a model without any (a Gemma 4's full-attention layers: transformers' global_head_dim)."""
    wide = plain(wide)
    if not wide:
        return None
    layers, head = layer_list(wide["layers"], n_layers), int(wide["head_dim"])
    if head < 2 or head % 2:
        raise ValueError(f"A head of {head} values is no head that RoPE can turn.")
    if not layers:
        return None
    said: dict[str, Any] = {"layers": layers, "head_dim": head}
    if wide.get("kv_heads") is not None:
        kv_heads = int(wide["kv_heads"])
        if kv_heads < 1:
            raise ValueError(f"Wide layers must have at least one key-value head, not {kv_heads}.")
        said["kv_heads"] = kv_heads
    if wide.get("k_eq_v"):
        said["k_eq_v"] = True
    return said


def double_form(double: Any, n_layers: int | None = None) -> tuple[int, ...] | None:
    """T331: the layers whose FFN is twice as wide as hidden_dim, FORM's "double", in order, from a list of Python or
    of JavaScript. None for a model without any (transformers' use_double_wide_mlp: a Gemma 4 E2B's layers that read
    the keys and values of another)."""
    return layer_list(double, n_layers) or None


def shared_form(shared: Any, n_layers: int | None = None) -> dict[str, tuple[int, ...]] | None:
    """T330: the layers that read another's keys and values, FORM's "kv_shared", as {"layers": which they are, in order,
    "from": the layer each reads, in the same order}, from a dict of Python or of JavaScript. None for a model without
    any (a Gemma 4's last num_kv_shared_layers). A layer is read from that comes before it and reads its own: what the
    shapes of the two have to agree on is the Dims' to see."""
    shared = plain(shared)
    if not shared:
        return None
    pairs = sorted({int(layer): int(source) for layer, source in zip(shared["layers"], shared["from"], strict=False)}.items())
    if len(pairs) != len(shared["layers"]) or len(shared["layers"]) != len(shared["from"]):
        raise ValueError("The layers that read another's keys and values are each said once, with the layer each reads.")
    layers = layer_list([layer for layer, _ in pairs], n_layers)
    if any(not 0 <= source < layer or source in layers for layer, source in pairs):
        raise ValueError("A layer reads the keys and values of a layer before it that has its own.")
    return {"layers": layers, "from": tuple(source for _, source in pairs)} if layers else None


def check_shared_windows(sharing: Mapping[str, Any] | None, local: Mapping[str, Any] | None) -> None:
    """T518: a layer that reads another's keys and values attends what that one does: both a window (local, the
    model's local layers) or neither (the CPU's cache keeps a window's in a ring of its own, which the reader takes
    as the layer it reads keeps it: forward/cache.ts). sharing: Dims.sharing; local: local_layers()'s, or None"""
    windowed: set[int] = set(local["layers"]) if local else set()
    for layer, source in zip(*sharing.values(), strict=False) if sharing else ():
        if (layer in windowed) != (source in windowed):
            raise ValueError(f"Layer {layer} cannot read the keys and values of layer {source}: one of them attends a window and the other does not.")


class Stateful(NamedTuple):
    """A kind of layer that keeps a state in place of keys and values, as a layout has it (Layout's stateful): the
    rows of STATEFUL are its tensors. What such a layer computes is the forward pass's own (engine/model.py has
    NumPy's, by this name)."""
    # what a plan calls a layer of this kind (engine/plan.py's layer_facts()), and the key of its numbers in the form
    # (FORM's), which the Dims of a layout that has it holds under this name too
    name: str
    # (the form's value, the header's layers) -> the numbers as the layouts read them, None for None, and a ValueError
    # for what are no numbers of such layers, or of none a model of that many layers can have
    parse: Callable[..., Any]
    # (the numbers, the header's layers) -> for every layer, whether it is of this kind
    layers: Callable[[Any, int], list[bool]]


def _gated_delta_layers(linear: Mapping[str, Any], n_layers: int) -> list[bool]:
    return [(l + 1) % int(linear["every"]) != 0 for l in range(n_layers)]


def _short_conv_layers(convolution: Mapping[str, Any], _n_layers: int) -> list[bool]:
    return [kind == "c" for kind in convolution["layers"]]


GATED_DELTA = Stateful("linear", linear_form, _gated_delta_layers)
SHORT_CONVOLUTION = Stateful("convolution", convolution_form, _short_conv_layers)


def slots_of(stateful: Iterable[bool]) -> list[tuple[bool, int]]:
    """For every layer: (whether it keeps a state in place of keys and values, its place among the layers of its
    kind), which is where its tensors are in the file's stacks, from whether each layer keeps a state: a model whose
    layers all attend has (False, l) for layer l."""
    slots: list[tuple[bool, int]] = []
    counts = [0, 0]
    for kind in stateful:
        slots.append((kind, counts[kind]))
        counts[kind] += 1
    return slots


# ---- the rows
# What a row is to the engine and to a quantized file (kind_of() below):
#   MATRIX      what an activation is multiplied by; a quantized file holds it quantized
#   EMBEDDING   the table of the tokens' rows, a matrix to the file (and the classifier, where the model has no other)
#   CLASSIFIER  the classifier of a model whose embedding is not it (a negative vocabulary in the header)
#   POSITIONS   GPT-2's learned table of positions, a matrix to the file
#   VECTOR      the weights of a norm, a bias, and whatever else is small and never quantized (the two small matrices of
#               a linear-attention layer's gates, the taps of a convolution): float32 in a quantized file
#   TABLE       a RoPE table: left out of a quantized file (the engine computes it)
#   CODES       the codebooks of llama.cpp's blocks (T363), bytes: of a file with rows of such kinds alone
#   ROWS        a table that is only ever read a row at a time and multiplies nothing (T329: a Gemma 4's embedding of
#               every layer), a matrix to the file, which the NumPy forward keeps as it is stored
MATRIX, EMBEDDING, CLASSIFIER, POSITIONS, VECTOR, TABLE = "matrix", "embedding", "classifier", "positions", "vector", "table"
CODES, ROWS = "codes", "rows"
# Which layers the first axis of a row's shape stacks, in their order (None: one tensor for the model):
#   EVERY       every layer
#   ATTENDING   the layers that keep keys and values (all of them, but in a hybrid model)
#   STATEFUL    the layers that keep a state in their place: a Qwen3.5's linear-attention layers, an LFM2's convolutions
EVERY, ATTENDING, STATEFUL = "every", "attending", "stateful"
# T331: of the layers that attend, those whose heads are of the size of the form's "wide" (WIDE) and the others
# (NARROW, every one that attends where the form says none); of every layer, those whose FFN is of the form's
# "double" (DOUBLE) and the others (SINGLE)
NARROW, WIDE, SINGLE, DOUBLE = "narrow", "wide", "single", "double"
# T330: of NARROW and WIDE, the layers that compute their own keys and values (every one where the form's "kv_shared"
# says none): the stacks of k, v and the norm of k's heads
NARROW_KEPT, WIDE_KEPT = "narrow kept", "wide kept"
# T3009.3: the target layers that carry Qwen4 N-gram PLE projections/conv/norms
PLE_LAYERS = "ple_layers"
# T3172: hybrid dense/MoE FFN layer selectors (when moe.dense_layers is non-empty)
DENSE_FFN, MOE_FFN = "dense_ffn", "moe_ffn"



def kinds_of(row: Any) -> tuple[str, ...]:
    """The kinds a form gave a row, as a tuple: none, the one, or its layers'."""
    kind: Any = row.kind
    return cast(tuple[str, ...], kind) if isinstance(kind, tuple) else () if kind is None else (str(kind),)


