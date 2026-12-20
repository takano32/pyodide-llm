# The plan of a conversion: which tensor of the source goes where in the checkpoint, and what is done to it on the way.
from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any, NamedTuple, cast

import numpy as np
from engine.layers import rope_frequencies, rope_magnitude, rotated_form, rotated_widths
from engine.layout import CODES, TABLE, Dims, form_of, linear_form
from numpy.typing import NDArray

from convert.config import head_size, normalize, rotary_dim
from convert.families import family_of, of_layout

Header7 = tuple[int, int, int, int, int, int, int]


def _to_native_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"Expected integer for {label}, got {value!r}")
    return int(cast(Any, value))


def _validate_header(header: Sequence[Any]) -> Header7:
    """Validate and coerce a 7-int checkpoint header into native arbitrary-precision Python ints (T1588)."""
    if not isinstance(header, (tuple, list)) or len(header) != 7:
        got = len(header) if isinstance(header, (tuple, list)) else type(header).__name__
        raise ValueError(f"Expected 7-int checkpoint header, got {got} elements")
    dim = _to_native_int(header[0], "hidden_size")
    hidden = _to_native_int(header[1], "intermediate_size")
    n_layers = _to_native_int(header[2], "num_hidden_layers")
    n_heads = _to_native_int(header[3], "num_attention_heads")
    n_kv_heads = _to_native_int(header[4], "num_key_value_heads")
    vocab = _to_native_int(header[5], "vocab_size")
    seq_len = _to_native_int(header[6], "max_seq_len")
    clean: Header7 = (dim, hidden, n_layers, n_heads, n_kv_heads, vocab, seq_len)
    if dim <= 0 or hidden <= 0 or n_layers <= 0 or n_heads <= 0 or n_kv_heads <= 0 or vocab == 0 or seq_len <= 0:
        raise ValueError(f"Non-positive dimension in header: {clean}")
    return clean


class Transform(NamedTuple):
    """One of the transforms a step of the plan names (TRANSFORMS): apply(values, step, head_size) is what it makes
    of a tensor, source(shape, step) the shape it must be given to make one of shape. moves_rows: it moves whole rows
    and changes no value, what a row kept in a GGUF's blocks may come by (T363, convert/stream.py's stays()).
    turns_back: it turns back, alone, a tensor the reader hands on transposed (T636). piecewise: every row is the same
    whatever piece of the tensor it comes in, so the tensor goes piece by piece, as it comes (T261)."""
    apply: Callable[[NDArray[Any], tuple[Any, ...], int], NDArray[Any]]
    source: Callable[[tuple[int, ...], tuple[Any, ...]], tuple[int, ...]]
    moves_rows: bool = False
    turns_back: bool = False
    piecewise: bool = False


def heads_of(values: NDArray[Any], step: tuple[Any, ...], head_size: int) -> NDArray[Any]:
    # GPT-NeoX's query_key_value holds (heads, 3, head_size, dim) or (heads, 3, head_size): take one of the
    # three, and interleave the halves of the part that RoPE rotates (Hugging Face stores it as rotate_half does)
    parts, index, heads, rot = step[1:]
    if values.shape[0] % (heads * parts) or rot > values.shape[0] // heads // parts:
        raise ValueError(f"{values.shape[0]} rows are not {heads} heads of {parts} parts that turn {rot} rows.")
    taken = values.reshape(heads, parts, values.shape[0] // heads // parts, -1)[:, index]
    if rot:
        rotated = taken[:, :rot].reshape(heads, 2, rot // 2, -1).transpose(0, 2, 1, 3).reshape(heads, rot, -1)
        taken = np.concatenate([rotated, taken[:, rot:]], axis=1)
    return taken.reshape(-1, values.shape[-1]) if values.ndim > 1 else taken.reshape(-1)


def part_of(values: NDArray[Any], step: tuple[Any, ...], head_size: int) -> NDArray[Any]:
    index, parts = step[1], step[2]
    width = values.shape[1] // parts
    return values[:, index * width:(index + 1) * width].T


def row_of(values: NDArray[Any], step: tuple[Any, ...], head_size: int) -> NDArray[Any]:
    index, parts = step[1], step[2]
    length = values.shape[0] // parts
    return values[index * length:(index + 1) * length]


def rows_of(values: NDArray[Any], step: tuple[Any, ...], head_size: int) -> NDArray[Any]:
    start, stop, total = step[1:]
    if values.shape[0] != total:
        raise ValueError(f"{values.shape[0]} rows are not the {total} that rows {start} to {stop} are taken of.")
    return values[start:stop]


def group_qkv_of(values: NDArray[Any], step: tuple[Any, ...], head_size: int) -> NDArray[Any]:
    """InternLM2's grouped interleaved wqkv holds [n_kv_heads, n_rep + 2, head_dim, hidden] (or 1D bias
    [n_kv_heads, n_rep + 2, head_dim]). Extract q (slots :n_rep), k (slot n_rep), or v (slot n_rep + 1)."""
    kind, n_heads, n_kv_heads = step[1], int(step[2]), int(step[3])
    if n_heads <= 0 or n_kv_heads <= 0 or n_heads % n_kv_heads != 0:
        raise ValueError(f"Invalid grouped QKV head counts: n_heads={n_heads}, n_kv_heads={n_kv_heads}.")
    n_rep = n_heads // n_kv_heads
    group = n_rep + 2
    if values.shape[0] % (n_kv_heads * group) != 0:
        raise ValueError(f"{values.shape[0]} rows are not {n_kv_heads} KV groups of ({n_rep} + 2) heads.")
    hd = values.shape[0] // (n_kv_heads * group)
    reshaped = values.reshape(n_kv_heads, group, hd, *values.shape[1:])
    if kind == "q":
        return reshaped[:, :n_rep].reshape(n_heads * hd, *values.shape[1:])
    if kind == "k":
        return reshaped[:, n_rep].reshape(n_kv_heads * hd, *values.shape[1:])
    if kind == "v":
        return reshaped[:, n_rep + 1].reshape(n_kv_heads * hd, *values.shape[1:])
    raise ValueError(f"Unknown grouped QKV part {kind!r}; expected 'q', 'k', or 'v'.")


def group_qkv_source_shape(shape: tuple[int, ...], step: tuple[Any, ...]) -> tuple[int, ...]:
    kind, n_heads, n_kv_heads = step[1], int(step[2]), int(step[3])
    n_rep = n_heads // n_kv_heads
    group = n_rep + 2
    out_heads = n_heads if kind == "q" else n_kv_heads
    hd = int(shape[0]) // out_heads
    return (n_kv_heads * group * hd, *shape[1:])


def same_shape(shape: tuple[int, ...], step: tuple[Any, ...]) -> tuple[int, ...]:
    return tuple(shape)


def planes_of(values: NDArray[Any], step: tuple[Any, ...], head_size: int) -> NDArray[Any]:
    """T283: a BitNet's packed matrix, four values a byte, back to its rows: (rows / 4, columns) of bytes -> (rows,
    columns). Bits 2 i and 2 i + 1 of byte row r are a code of row i rows / 4 + r (the quarters of the rows one after the
    other), the value the code - 1: transformers' unpack_weights() (integrations/bitnet.py of transformers 5.16.1, the
    form; no line of it)."""
    packed = np.asarray(values).astype(np.uint8)
    return np.concatenate([((packed >> np.uint8(2 * i)) & np.uint8(3)).astype(np.float32) - np.float32(1.0)
                           for i in range(4)])


def by_factor(values: NDArray[Any], step: tuple[Any, ...], head_size: int) -> NDArray[Any]:
    """T283: every value times a number another tensor of the file holds (("by", its name, the number): resolved()
    puts the number in, as the tensor is read)."""
    if len(step) < 3:
        target = step[1] if len(step) > 1 else ""
        raise ValueError(f"The conversion multiplies by {target}, which it has not read.")
    return np.asarray(values, dtype=np.float32) * np.float32(step[2])


# The transforms by the name a step of the plan begins with (see transformed()). A new one is a line here; whoever
# reads a step (transformed(), source_shape(), convert/stream.py's piecewise() and stays()) looks it up.
def _apply_permute(values: NDArray[Any], step: tuple[Any, ...], head_size: int) -> NDArray[Any]:
    return permute_heads(values, step[1], step[2] if len(step) > 2 else head_size)


def _apply_transpose(values: NDArray[Any], step: tuple[Any, ...], head_size: int) -> NDArray[Any]:
    return values.T


def _src_transpose(shape: tuple[int, ...], step: tuple[Any, ...]) -> tuple[int, ...]:
    return tuple(reversed(shape))


def _src_heads(shape: tuple[int, ...], step: tuple[Any, ...]) -> tuple[int, ...]:
    return (int(shape[0]) * int(step[1]), *shape[1:])


def _src_part(shape: tuple[int, ...], step: tuple[Any, ...]) -> tuple[int, ...]:
    return (shape[1], int(shape[0]) * int(step[2]))


def _src_row(shape: tuple[int, ...], step: tuple[Any, ...]) -> tuple[int, ...]:
    return (int(shape[0]) * int(step[2]),)


def _src_rows(shape: tuple[int, ...], step: tuple[Any, ...]) -> tuple[int, ...]:
    return (int(step[3]), *shape[1:])


def _apply_scale(values: NDArray[Any], step: tuple[Any, ...], head_size: int) -> NDArray[Any]:
    return np.asarray(values, dtype=np.float32) * np.float32(step[1])


def _apply_row_rmsnorm(values: NDArray[Any], step: tuple[Any, ...], head_size: int) -> NDArray[Any]:
    """T3166: Row-wise weightless RMSNorm (Muse Glimmer's MuseGlimmerTextNormedEmbedding)."""
    arr = np.asarray(values, dtype=np.float32)
    eps = np.float32(step[1])
    mean_sq = np.mean(arr * arr, axis=-1, keepdims=True, dtype=np.float32) + eps
    return (arr / np.sqrt(mean_sq)).astype(np.float32, copy=False)


def _apply_one(values: NDArray[Any], step: tuple[Any, ...], head_size: int) -> NDArray[Any]:
    return np.asarray(values, dtype=np.float32) + np.float32(1.0)


def _apply_plus(values: NDArray[Any], step: tuple[Any, ...], head_size: int) -> NDArray[Any]:
    return np.asarray(values, dtype=np.float32) + np.float32(step[1])


def _apply_decay(values: NDArray[Any], step: tuple[Any, ...], head_size: int) -> NDArray[Any]:
    return -np.exp(np.asarray(values, dtype=np.float32))


def _apply_taps(values: NDArray[Any], step: tuple[Any, ...], head_size: int) -> NDArray[Any]:
    return np.asarray(values).reshape(values.shape[0], -1).T


def _src_taps(shape: tuple[int, ...], step: tuple[Any, ...]) -> tuple[int, ...]:
    return (shape[1], 1, shape[0])


def _src_planes(shape: tuple[int, ...], step: tuple[Any, ...]) -> tuple[int, ...]:
    return (int(shape[0]) // 4, *shape[1:])


TRANSFORMS: dict[str, Transform] = {
    # (T331: ("permute", heads, size) of heads of their own size, a Gemma 4's wide layers')
    "permute": Transform(_apply_permute, same_shape, moves_rows=True),
    "transpose": Transform(_apply_transpose, _src_transpose, turns_back=True),
    # (one of the stacked parts, and the rows of all of them are one tensor)
    "heads": Transform(heads_of, _src_heads, moves_rows=True),
    "part": Transform(part_of, _src_part, turns_back=True),
    "row": Transform(row_of, _src_row),
    # (T649.4: a run of whole rows, the values as they are: a PLaMo 3's q, k and v of its qkv_proj, or the gate and the
    # up of its gate_up_proj, stay in a GGUF's blocks)
    "rows": Transform(rows_of, _src_rows, moves_rows=True),
    # T3066: InternLM2's grouped interleaved wqkv [n_kv_heads, n_rep + 2, head_dim, hidden]
    "group_qkv": Transform(group_qkv_of, group_qkv_source_shape, moves_rows=True),
    # T253: a Granite's q by its family's scale(), in float32 whatever the tensor was stored as
    "scale": Transform(_apply_scale, same_shape, piecewise=True),
    # T3166: Muse Glimmer's row-wise weightless RMSNorm on token embeddings (independent per row -> piecewise)
    "row_rmsnorm": Transform(_apply_row_rmsnorm, same_shape, piecewise=True),
    # Qwen3.5's RMSNorm multiplies by 1 + weight: the file holds what the engine's rmsnorm multiplies by
    "one": Transform(_apply_one, same_shape),
    # T649.2: PLaMo 3's RMSNorms multiply by c + weight, and c is 1/5 or 5^-1.5 behind the attention and the FFN
    "plus": Transform(_apply_plus, same_shape),
    # g = -exp(A_log) * softplus(...): the factor, as llama.cpp's GGUF holds it too (ssm_a)
    "decay": Transform(_apply_decay, same_shape),
    # conv1d.weight is (channels, 1, taps): a row of all the channels for each tap, the oldest token's first
    "taps": Transform(_apply_taps, _src_taps),
    # T283: a BitNet's packed matrix unpacked, and multiplied by its scale, a tensor of its own (a number)
    "planes": Transform(planes_of, _src_planes),
    "by": Transform(by_factor, same_shape, piecewise=True),
}


def transform_of(step: tuple[Any, ...]) -> Transform:
    """The Transform a step names: a name nobody wrote must not quietly take a slice of rows (T77)."""
    if step[0] not in TRANSFORMS:
        raise ValueError(f"there is no transform called {step[0]!r}")
    return TRANSFORMS[step[0]]


def steps_of(transform: Any) -> tuple[tuple[Any, ...], ...]:
    """The steps of a transform, one after the other: none for None, the one a step alone is, or a tuple's."""
    return () if transform is None else transform if isinstance(transform[0], tuple) else (transform,)


def transformed(values: NDArray[Any], transform: Any, head_size: int) -> NDArray[Any]:
    """What a tensor of the Hugging Face checkpoint becomes in the checkpoint this engine reads.

    None: nothing (the rows go straight through, as they arrive). ("permute", heads): the head interleaving of
    wq and wk (("permute", heads, size): of heads of that size, T331). ("transpose",): GPT-2 stores its matrices the other way round (Conv1D). ("part", i, n): one of
    the n stacked matrices of GPT-2's c_attn, transposed with it; ("row", i, n) the same for its bias.
    ("heads", parts, i, heads, rot): the i-th of the parts each head's rows are stacked in, with the halves of its
    first rot rows interleaved (GPT-NeoX's query_key_value: 3 parts; Qwen3.5's q_proj: q and its gate; 1 part: a k
    or a norm of which RoPE turns part). ("scale", c): every value times c (T253: a Granite's q). T229, Qwen3.5: ("one",) is a norm's weight stored around zero, ("decay",)
    A_log as the engine multiplies it, ("taps",) the convolution's taps, a row for each. ("plus", c): every value plus
    c (T649.2: a PLaMo 3's norms, stored around zero, whose c is not always 1). A tuple of transforms is
    one after the other. ("permute" and "heads" move whole rows and change no value: what a row kept in a GGUF's blocks
    may come by, T363.) ("rows", start, stop, total): rows start to stop of a tensor of total rows (T342: a Spark-X2.5's
    q_k_v_proj, q, k and v one after the other, which are not of one size). ("planes",): a BitNet's matrix of bytes
    unpacked, ("by", name, number): every value times a number another tensor holds (T283: resolved() puts it in).
    Each is a line of TRANSFORMS (T640.2).
    """
    for step in steps_of(transform):
        values = transform_of(step).apply(values, step, head_size)
    return values


def factors(transform: Any) -> list[str]:
    """T283: the tensors of the file a transform multiplies by, by their names (its "by" steps)."""
    return [step[1] for step in steps_of(transform) if step[0] == "by"]


def resolved(transform: Any, factor: Callable[[str], Any]) -> Any:
    """transform with the number of every tensor it multiplies by, factor(its name), in its "by" steps (T283)."""
    if not factors(transform):
        return transform
    def put(step: tuple[Any, ...]) -> tuple[Any, ...]:
        return ("by", step[1], factor(step[1])) if step[0] == "by" else step
    return put(transform) if not isinstance(transform[0], tuple) else tuple(put(step) for step in transform)


def source_shape(shape: Sequence[int], transform: Any) -> tuple[int, ...]:
    """The shape the Hugging Face tensor must have to become a tensor of this shape."""
    out_shape = tuple(int(dim) for dim in shape)
    for step in reversed(steps_of(transform)):
        out_shape = tuple(int(dim) for dim in transform_of(step).source(out_shape, step))
    return out_shape


def permute_heads(w: NDArray[Any], heads: int, head_size: int) -> NDArray[Any]:
    # Hugging Face stores each head of wq/wk as [first halves, second halves] (rotate_half);
    # llama2.c rotates adjacent pairs, so interleave the two halves again. A bias is a vector of the same rows,
    # and -1 as the last dimension lets one line do both.
    if w.shape[0] != int(heads) * int(head_size):
        # a head of another size reshapes without complaint and turns rows across heads (the review of T124 found
        # half the rows of a Qwen3 0.6B's wq moved so)
        raise ValueError(f"{w.shape[0]} rows are not {heads} heads of {head_size}.")
    return w.reshape(heads, 2, head_size // 2, -1).transpose(0, 2, 1, 3).reshape(w.shape)


def name_prefix(source: Any, arch: str) -> str:
    """What stands in front of the tensors' names in this source, for the layouts whose sources ask (their family's
    prefix()): a GPT-2's "transformer." or nothing, and a Qwen3.5's (T229) "model.language_model." or "model."."""
    return of_layout(arch).prefix(source)


def checkpoint_form(config: Mapping[str, Any], source: Any) -> dict[str, Any]:
    """The form of the checkpoint converted from this config.json and source (llm.FORM): what its file will
    not say. head_dim is 0 where the heads fill dim exactly, the way the engine reads a form without one (T144: not
    where dim // heads is the head's size, which a dim that heads do not divide would pass with narrower heads)."""
    config = normalize(config)
    family, size = family_of(config), head_size(config)
    form = {"bias": False, "arch": family.arch, "qk_norm": False,
            "head_dim": 0 if int(size) * int(config["num_attention_heads"]) == int(config["hidden_size"]) else int(size),
            "linear": None, "rotated": getattr(source, "rotated", None), "convolution": None}
    # what its tensors say (a Llama's biases and norms of its heads), and what its config.json says
    form.update(family.found(source))
    form.update({key: make(config) for key, make in family.form.items()})
    if family.title == "Qwen4":
        import convert.families.qwen4 as _qwen4_mod

        _qwen4: Any = _qwen4_mod
        _qwen4.qwen4_enrich_form_from_source(config, source, form)
    if form["rotated"] is not None:
        # T237: a rotated basis is no tensor and no number of config.json: the source says it (a GGUF's metadata).
        # Held to the model here: signs for every width its matrices read, in whole blocks, and no GPT-2's
        if not family.rotatable:
            raise ValueError("This model cannot be converted: a GPT-2, a GPT-NeoX or an LFM2 in a rotated basis.")
        rotated_form(form["rotated"], rotated_widths(config["hidden_size"], int(size) * int(config["num_attention_heads"]),
                                                     config["intermediate_size"], linear_form(form["linear"])))
    return form


def conversion_plan(header: Sequence[Any], form: Mapping[str, Any] | None, prefix: str, rotary: Any = 0, scale: float = 1.0, family: Any = None) -> tuple[list[Any], list[tuple[int, ...]]]:
    """For every row of the checkpoint (engine/layout.py's tensor_rows()), in file order: the tensors of the Hugging
    Face checkpoint it is made of, in order, as (name, transform); None instead of a list stands for a RoPE table,
    and CODES for the codebooks of llama.cpp's blocks (T363: made(), below, has the values of both).
    And the shapes of the rows. The sources are the layout's family's, by the row's name (convert/families/). prefix:
    what stands in front of the source's names (name_prefix(): no default, a GPT-2's "transformer." is no other's). scale:
    what q is multiplied by (the family's scale(), T253), for a layout without biases and without norms of its heads."""
    clean_header = _validate_header(header)
    form = form_of(form)
    arch, d = form["arch"], Dims(clean_header, form)
    rows = d.rows()
    sources = (family or of_layout(arch)).sources(d, prefix, rotary)
    if scale != 1.0:
        row_names = {row.name for row in rows}
        if arch == "gemma3" and "q_norm" in row_names:
            # T3008: Gemma 3 applies q_norm (f32 vector) after RMSNorm and before linear RoPE, so folding
            # sqrt(head_dim / query_pre_attn_scalar) into q_norm scales attention scores identically to
            # 1 / sqrt(query_pre_attn_scalar) across Python, TS, WASM, and WebGPU runtimes.
            name, turn = sources["q_norm"]
            sources["q_norm"] = (name, (*steps_of(turn), ("scale", scale)))
        elif {"bq", "q_norm"} & row_names:
            # a norm of q's heads undoes whatever q was multiplied by, and a bias of q would have to be multiplied too:
            # no Granite has either, and one that had would go through as another model without a word
            raise ValueError("This model cannot be converted: it scales its attention's scores, and has a bias or a "
                             "norm on its queries.")
        else:
            name, turn = sources["wq"]
            sources["wq"] = (name, (*steps_of(turn), ("scale", scale)))
    plan: list[Any] = []
    for row in rows:
        if row.role in (TABLE, CODES):
            plan.append(None if row.role == TABLE else CODES)
            continue
        # {} in a name: the layer, for a row that stacks the tensors of the layers its "per" says. T341: a transform
        # may be a function of the layer, for a stack whose layers are made otherwise (a Spark-X2.5's q and k: RoPE
        # turns the whole head of a sliding-attention layer and a quarter of a full-attention one's, and each is
        # interleaved over that width)
        if row.name not in sources:
            raise ValueError(f"The converter has no source for the row {row.name} of a {arch}'s checkpoint.")
        name, transform = sources[row.name]
        of: Callable[[int], Any] = cast(Callable[[int], Any], transform) if callable(transform) else (lambda _layer, _t=transform: _t)
        if row.per and name.count("{}") == 2 and d.moe is not None:
            plan.append([(name.format(layer, e), of(layer)) for layer in d.layers(row.per) for e in range(d.moe["experts"])])
        else:
            plan.append([(name.format(layer), of(layer)) for layer in d.layers(row.per)] if row.per else [(name, transform)])
    return plan, [tuple(int(dim) for dim in row.shape) for row in rows]


def model_plan(config: Mapping[str, Any], source: Any, header: Sequence[Any], form: Mapping[str, Any] | None) -> tuple[list[Any], list[tuple[int, ...]]]:
    """conversion_plan() of a model: what stands in front of its source's names, how much of a head RoPE turns (T341:
    of each layer's, where the family's layers differ in it) and what q is multiplied by are its family's to say."""
    family = family_of(config)
    prefix = family.prefix(source)
    rotary = family.turns(config) if family.turns else rotary_dim(config) if family.partly else 0
    plan, shapes = conversion_plan(header, form, prefix, rotary, family.scale(config), family=family)
    if family.arch == "muse_glimmer":
        # T3166: Apply exact rms_norm_eps & output_multiplier, synthesize weightless QK-norm rows when absent
        # (safetensors checkpoints), and route tied checkpoints' un-normed wcls to embed_tokens.weight.
        clean_header = _validate_header(header)
        rows = Dims(clean_header, form_of(form)).rows()
        eps = float(config.get("rms_norm_eps", 1e-5))
        out_mult = float(config.get("output_multiplier", 1.0))
        qk_scale = float(config.get("qk_scale_factor", 3.87))
        for idx, (row, parts_obj) in enumerate(zip(rows, plan, strict=False)):
            if not isinstance(parts_obj, list):
                continue
            parts = cast(list[tuple[str, Any]], parts_obj)
            if row.name == "token_embedding_table" and len(parts) == 1:
                plan[idx] = [(parts[0][0], ("row_rmsnorm", eps))]
            elif row.name == "rms_final_weight" and out_mult != 1.0 and len(parts) == 1:
                name, turn = parts[0]
                plan[idx] = [(name, (*steps_of(turn), ("scale", out_mult)))]
            elif row.name == "q_norm" and parts and parts[0][0] not in source:
                plan[idx] = ("__const__", shapes[idx], qk_scale)
            elif row.name == "k_norm" and parts and parts[0][0] not in source:
                plan[idx] = ("__const__", shapes[idx], 1.0)
            elif row.name == "wcls" and len(parts) == 1 and parts[0][0] not in source:
                emb_name = prefix + "embed_tokens.weight"
                if emb_name in source:
                    plan[idx] = [(emb_name, None)]
    return plan, shapes


def made(config: Mapping[str, Any], header: Sequence[Any], plan: Sequence[Any], index: int) -> NDArray[Any]:
    """The values of row number index of a plan that no tensor of the source is: a RoPE table (cos, then sin),
    a constant synthesized row (`("__const__", shape, fill)`, T3166), or the codebooks a checkpoint with rows of
    llama.cpp's blocks carries (T363: convert/grids.py's, as bytes)."""
    entry = plan[index]
    if entry is None:
        return rope_table(config, header, plan[:index].count(None))
    if isinstance(entry, tuple) and entry and entry[0] == "__const__":
        _, shape, fill = cast(tuple[str, tuple[int, ...], float], entry)
        return np.full(shape, np.float32(fill), dtype=np.float32)
    from convert.grids import codebooks
    return np.frombuffer(codebooks()[0], dtype=np.uint8)


def rope_table(config: Mapping[str, Any], header: Sequence[Any], which: int) -> NDArray[Any]:
    """The cos (which = 0) or sin (1) table of the legacy format, for float32 and float16 checkpoints.

    GPT-NeoX rotates only rotary_pct of each head (and Qwen3.5), and the angles follow that width. The table keeps the shape
    the layout gives it (head_size // 2 columns); the columns past the rotated part are never read.
    """
    table_fn = family_of(config).table
    if table_fn is not None:
        return table_fn(config, header, which)  # (T331: a Gemma 4's)
    size, seq_len = int(head_size(config)), int(header[6])
    width = int(rotary_dim(config)) if family_of(config).partly else size
    positions = np.arange(seq_len, dtype=np.float64)[:, None]
    frequencies = rope_frequencies(width, config.get("rope_theta", 10000.0), config.get("rope_scaling"))
    table = (np.cos if which == 0 else np.sin)(positions * frequencies) * rope_magnitude(config.get("rope_scaling"))
    if width == size:
        return table
    full = np.zeros((seq_len, size // 2), dtype=np.float64)
    full[:, :width // 2] = table
    return full


def plan_layout_summary(
    header: Sequence[Any],
    dtype: str,
    form: dict[str, Any] | None = None,
    *,
    shard_bytes: int | None = None,
) -> dict[str, Any]:
    """T1588: Dry-run 64-bit layout summary (parameter count, monotonic tensor offsets, and optional shard ranges).

    Uses arbitrary-precision Python ints throughout so 70B+ checkpoints (> 2^31 / 2^32 bytes, > 100 GiB) never suffer
    32-bit integer overflow.
    """
    from engine.dtypes import dtype_of
    from engine.layout import file_size, placed, tensor_rows

    clean_header = _validate_header(header)
    if shard_bytes is not None:
        shard_limit = _to_native_int(shard_bytes, "shard_bytes")
        if shard_limit <= 0:
            raise ValueError(f"shard_bytes must be a positive integer, got {shard_bytes!r}")
    else:
        shard_limit = None

    resolved_dtype = dtype_of(dtype)
    resolved_form = form_of(form)
    rows = tensor_rows(clean_header, resolved_form)
    places = placed(rows, resolved_dtype)

    total_parameters = 0
    for row in rows:
        shape = tuple(_to_native_int(d, f"row.{row.name}.shape") for d in row.shape)
        if any(d <= 0 for d in shape):
            raise ValueError(f"Non-positive tensor dimension in row {row.name!r}: {shape}")
        if row.role not in (TABLE, CODES):
            total_parameters += math.prod(shape)

    running_offset = 28
    tensor_offsets: list[tuple[str, int, int]] = []
    for place in places:
        row_name = place.row.name
        offset = _to_native_int(place.offset, f"place.{row_name}.offset")
        size = _to_native_int(place.size, f"place.{row_name}.size")
        if size < 0 or offset != running_offset:
            raise ValueError(
                f"Non-monotonic or negative tensor placement for {row_name!r}: "
                f"offset={offset}, expected={running_offset}, size={size}"
            )
        tensor_offsets.append((row_name, offset, size))
        running_offset += size

    checkpoint_bytes = int(file_size(rows, resolved_dtype))
    if checkpoint_bytes != running_offset or checkpoint_bytes < 28:
        raise ValueError(
            f"Checkpoint byte total mismatch: file_size={checkpoint_bytes}, placed_end={running_offset}"
        )

    shard_ranges: list[tuple[int, int]] = []
    if shard_limit is not None:
        pos = 0
        while pos < checkpoint_bytes:
            length = min(shard_limit, checkpoint_bytes - pos)
            shard_ranges.append((pos, length))
            pos += length

    return {
        "header": clean_header,
        "dtype": resolved_dtype,
        "total_parameters": total_parameters,
        "checkpoint_bytes": checkpoint_bytes,
        "tensor_count": len(rows),
        "tensor_offsets": tensor_offsets,
        "shard_ranges": shard_ranges,
    }


def estimate_conversion_footprint(
    header: tuple[int, int, int, int, int, int, int],
    dtype: str,
    form: dict[str, Any] | None = None,
    *,
    stream_chunk_bytes: int = 8 * 1024 * 1024,
    manifest_overhead_bytes: int = 4096,
) -> dict[str, int]:
    """T1138, T1588: Estimate exact 64-bit checkpoint output bytes, storage bytes, and peak conversion memory."""
    from engine.dtypes import dtype_of
    from engine.layout import file_size, placed, tensor_rows

    clean_header = _validate_header(header)
    dim, _hidden, n_layers, n_heads, n_kv_heads, _vocab, seq_len = clean_header

    chunk_bytes = _to_native_int(stream_chunk_bytes, "stream_chunk_bytes")
    overhead_bytes = _to_native_int(manifest_overhead_bytes, "manifest_overhead_bytes")

    resolved_dtype = dtype_of(dtype)
    resolved_form = form_of(form)
    rows = tensor_rows(clean_header, resolved_form)
    places = placed(rows, resolved_dtype)

    running_offset = 28
    for place in places:
        row_name = place.row.name
        offset = _to_native_int(place.offset, f"place.{row_name}.offset")
        size = _to_native_int(place.size, f"place.{row_name}.size")
        if size < 0 or offset != running_offset:
            raise ValueError(f"Non-monotonic placement in checkpoint footprint for {row_name!r}")
        running_offset += size

    checkpoint_bytes = int(file_size(rows, resolved_dtype))
    if checkpoint_bytes != running_offset:
        raise ValueError(f"Checkpoint byte total mismatch: file_size={checkpoint_bytes}, placed_end={running_offset}")

    largest_tensor_f32_bytes = 0
    for row in rows:
        shape = tuple(_to_native_int(d, f"row.{row.name}.shape") for d in row.shape)
        if any(d <= 0 for d in shape):
            raise ValueError(f"Non-positive tensor dimension in row {row.name!r}: {shape}")
        # Per-layer stacked tensors are converted one layer slice at a time
        slice_elems = math.prod(shape[1:]) if row.per and len(shape) > 1 else math.prod(shape)
        largest_tensor_f32_bytes = max(largest_tensor_f32_bytes, slice_elems * 4)

    raw_hd = resolved_form.get("head_dim")
    eff_head_dim = _to_native_int(raw_hd, "head_dim") if raw_hd else (dim // n_heads)
    if eff_head_dim <= 0:
        raise ValueError(f"Non-positive effective head_dim={eff_head_dim} for header {clean_header}")

    kv_cache_f16_bytes = 2 * n_layers * seq_len * n_kv_heads * eff_head_dim * 2
    working_buffer_bytes = max(largest_tensor_f32_bytes, max(chunk_bytes, 0))
    storage_bytes = checkpoint_bytes + max(overhead_bytes, 0)
    peak_memory_bytes = checkpoint_bytes + working_buffer_bytes + kv_cache_f16_bytes

    return {
        "checkpoint_bytes": checkpoint_bytes,
        "storage_bytes": storage_bytes,
        "largest_tensor_f32_bytes": largest_tensor_f32_bytes,
        "kv_cache_f16_bytes": kv_cache_f16_bytes,
        "working_buffer_bytes": working_buffer_bytes,
        "peak_memory_bytes": peak_memory_bytes,
        "tensor_count": len(rows),
    }
