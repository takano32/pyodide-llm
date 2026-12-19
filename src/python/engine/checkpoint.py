# A checkpoint's tensors where the weights live outside Python (Tensor, outside(), external_tensors()), the dtype read
# from its size, and the outlier channels of the final norm. What the file holds is engine/layout.py's.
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
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from engine.dtypes import DTYPES, KINDS, PACKED, dtype_of
from engine.layout import (
    CLASSIFIER,
    EMBEDDING,
    MATRIX,
    TABLE,
    Dims,
    Place,
    Row,
    check_suited,
    file_size,
    form_of,
    layout_of,
    placed,
    stateful_form,
    suited,
    tensor_rows,
)
from engine.pretokenize import charsmap_after, pieces_of

# The classifier's input has a few channels that the final norm's weight blows up (openai-community/gpt2: 12 to 17
# times, 316 against a median of 0.3). With the int8 kernels the activations are quantized in groups of 32, so one
# such channel sets the scale of its group and the other 31 round to nothing: GPT-2 lost 17% of perplexity to
# that (T92). These many channels, the largest of the norm's weight, are taken out of the vector before it is
# quantized and multiplied in float32 by their own columns of the classifier (vocab_size * 8 multiply-adds next to
# vocab_size * dim). With them GPT-2 is back to +0.35%. Only a norm whose largest weight is OUTLIER_RATIO times
# its median gets this (GPT-2: 13.9; tiny-lm 1.1, llm-jp-3 150M 1.3, Pythia 160M 1.3, rinna GPT-2 1.4, SmolLM2 135M
# 1.9): the others gain nothing from it (tiny-lm stays at +0.31%) and would pay about 3% of speed.
OUTLIER_CHANNELS = 8
OUTLIER_RATIO = 4.0


class Tensor:
    """Where a tensor of the checkpoint is, when the weights live outside Python (T93: the forward pass runs in
    src/runtime/forward.ts on its own WebAssembly memory). kind: "int8" (values, then one float32 scale per group of
    the last dimension at scales), "int6" (the same with the values packed, see pack6), "ternary" (T230: two bits a
    value and a scale per group of 128, see pack_ternary), "f32" or "f16", one of llama.cpp's blocks by its name (T363:
    256 values a group, the scales inside) or "u8" (the codebooks). Offsets count from the start of the checkpoint file.
    layers (T363.5): of a stack whose layers are each of a kind of their own (kind is then LAYERS), every layer's
    Tensor, one after the other: forward.ts chooses its kernels by the layer."""

    __slots__ = ("kind", "offset", "shape", "group", "scales", "layers")

    kind: str
    offset: int
    shape: tuple[int, ...]
    group: int
    scales: int
    layers: tuple[Tensor, ...]

    def __init__(
        self,
        kind: str,
        offset: int,
        shape: Iterable[int],
        group: int = 0,
        scales: int = 0,
        layers: Iterable[Tensor] = (),
    ) -> None:
        self.kind, self.offset, self.shape, self.group, self.scales = kind, offset, tuple(shape), group, scales
        self.layers = tuple(layers)

    def plan(self) -> dict[str, Any]:
        said: dict[str, Any] = {
            "kind": self.kind,
            "offset": self.offset,
            "shape": list(self.shape),
            "group": self.group,
            "scales": self.scales,
        }
        # (a key of such a stack alone: the plan of every other tensor is what it was)
        if self.layers:
            said["layers"] = [
                {"kind": layer.kind, "offset": layer.offset, "group": layer.group, "scales": layer.scales}
                for layer in self.layers
            ]
        return said


# what a stack with a kind for each layer says in place of one kind
LAYERS = "layers"


def held(place: Place) -> Tensor:
    """The Tensor of a row's Place: of a stack with a kind for each layer, with its layers'."""
    if place.layers:
        return Tensor(LAYERS, place.offset, place.row.shape, layers=[held(layer) for layer in place.layers])
    if not isinstance(place.kind, str):
        raise ValueError(f"Place {place.row.name!r} has no storage kind")
    return Tensor(KINDS[place.kind].short, place.offset, place.row.shape, place.group, place.scales)


def outside(rows: Sequence[Row], dtype: str) -> dict[str, Tensor]:
    """{name: Tensor} of the rows of a checkpoint of this dtype (by name) that the engine reads from the file: where
    Llama(external=) says they are. The RoPE tables are the file's in float32 alone (half precision is too coarse for
    the angles, and a quantized file leaves them out): the engine computes the others. ValueError where no file of
    this dtype can hold these rows."""
    check_suited(rows, dtype)
    return {
        place.row.name: held(place)
        for place in placed(rows, dtype)
        if place.kind is not None and (place.row.role != TABLE or dtype == "float32")
    }


def external_tensors(
    header: Sequence[int],
    dtype: str,
    form: Mapping[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Where every tensor of a checkpoint with this header, dtype and form (FORM) is, {name: Tensor.plan()}, as
    Llama(external=) hands them to src/runtime/forward.ts, before any of its bytes are there (T156: the worker sends the
    layers' matrices to the GPU as they come, and keeps the rest). A model whose embedding is its classifier has it
    under both names. T363.5: of a file whose rows have kinds of their own too (a stack with a kind for each layer
    says its layers)."""
    tensors = outside(tensor_rows(header, form), dtype_of(dtype))
    tensors.setdefault("wcls", tensors["token_embedding_table"])
    return {name: tensor.plan() for name, tensor in tensors.items()}


def dtype_weights(
    header: Sequence[int],
    dtype: str,
    form: Mapping[str, Any] | None = None,
) -> int:
    """How many weights of the matrices an engine multiplies by (every matrix, and the classifier or the embedding that
    is it) a checkpoint of this header, dtype and form stores in the dtype itself: all of them, but for the rows and
    layers its form gives kinds of their own (T363.5). forward.ts's footprint() counts what the dtype's kernels put
    beside them (relaxed SIMD's corrections) by this, where there is a form with kinds: it has no rows to ask."""
    dims, resolved_dtype = Dims(header, form), dtype_of(dtype)
    multiplied = (MATRIX, CLASSIFIER, *((EMBEDDING,) if dims.shared else ()))
    return sum(
        math.prod(part.row.shape)
        for place in placed(dims.rows(), resolved_dtype)
        if place.row.role in multiplied
        for part in place.parts
        if part.kind == resolved_dtype
    )


def outlier_channels(
    weight: ArrayLike,
    count: int = OUTLIER_CHANNELS,
    ratio: float = OUTLIER_RATIO,
) -> NDArray[np.intp]:
    """The count channels with the largest final-norm weight, in order, or none when the weight has no outliers
    (its largest is less than ratio times its median)."""
    size = np.abs(np.asarray(weight, dtype=np.float32))
    if size.max() < ratio * np.median(size):
        return np.zeros(0, dtype=np.intp)
    return np.sort(np.argsort(-size)[:count])


def outlier_columns(
    classifier: tuple[NDArray[Any], NDArray[Any]],
    channels: Iterable[int],
) -> NDArray[np.float32]:
    """The columns of the int8 classifier for these channels, as float32, one column per row (len(channels),
    vocab_size): what the add_columns kernel multiplies (see OUTLIER_CHANNELS)."""
    values, scales = classifier  # (vocab_size, dim / group, group) int8 and (vocab_size, dim / group, 1) float32
    group = int(values.shape[-1])
    columns = np.stack([values[:, c // group, c % group].astype(np.float32) * scales[:, c // group, 0] for c in channels])
    return np.ascontiguousarray(columns, dtype=np.float32)


def checkpoint_dtype(
    header: Iterable[int],
    size: int,
    form: Mapping[str, Any] | None = None,
) -> str:
    """"float32", "float16", "int8", "int6", "ternary" or "binary": what a checkpoint file of size bytes with this header (7
    ints) holds.

    The legacy format does not say, but the header fixes the size of each variant. Anything else is no checkpoint
    this engine can read, and the ValueError says so before hundreds of megabytes are read for nothing.
    form: what the file cannot say either (FORM, taken out of a model's options): the tensors differ with it.
    T363: one of the five whatever kinds the form gives the rows: how the others are stored. Where every matrix has
    a kind of its own, int8, int6, ternary and binary are one size (float32 vectors, no tables), and the answer is "int8".
    """
    resolved_form = form_of(form)
    header_tuple = tuple(int(value) for value in header)
    dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len = header_tuple
    head_size = int(resolved_form["head_dim"]) or (dim // n_heads if n_heads and dim % n_heads == 0 else 0)
    limit = 1 << 24
    if not (
        0 < dim < limit
        and 0 < hidden_dim < limit
        and 0 < n_layers < 4096
        and 0 < n_kv_heads <= n_heads <= dim
        and 0 < abs(vocab_size) < limit
        and 0 < seq_len < limit
        and 0 < head_size < limit
        and n_heads % n_kv_heads == 0
    ):
        raise ValueError("This is not a llama2.c checkpoint: the header makes no sense.")
    layout_of(resolved_form["arch"])  # (a name that is no architecture's is refused as everywhere)
    try:
        # (the layers that keep a state, which the form has to say as its architecture has them: the rows' own
        # check, with what this function says of a file that is none of the engine's in front)
        stateful_form(resolved_form["arch"], resolved_form, n_layers)
    except ValueError as refusal:
        raise ValueError(f"This is not a llama2.c checkpoint: {refusal}") from None
    rows = tensor_rows(header_tuple, resolved_form)
    # scripts/quantize.py: int8 values and a float32 scale per group; the vectors stay float32, the RoPE tables are left out
    sizes = {file_size(rows, name): name for name in DTYPES if name not in PACKED}
    for name in PACKED:
        # T98: 24 bytes and a float32 scale per group of 32 (only rows of whole groups can be int6).
        # T230: 32 bytes and a scale per group of 128 (only rows of whole groups can be ternary; T533: the scale a
        # float16, PQ2_0's). T634: binary, 16 bytes and a float16 scale per group of 128 (Q1_0's 18). No other dtype of
        # the same header has this size: with M values in the matrices and V in the vectors it is 0.265625 M + 4 V
        # (binary 0.140625 M + 4 V), int6 0.875 M + 4 V, int8 1.125 M + 4 V, float32 more than 4 M + 4 V, and
        # float16 (2 M + 2 V and the RoPE tables) would need 2 V > 1.7 M, vectors as large as the matrices
        # (tests/unit/test_ternary.py tries shapes)
        if suited(rows, name):
            sizes.setdefault(file_size(rows, name), name)
    if size not in sizes:
        raise ValueError(
            f"This is not a llama2.c checkpoint: its header asks for {file_size(rows, 'float32')} bytes as "
            f"float32, {file_size(rows, 'float16')} as float16 or {file_size(rows, 'int8')} as int8, and "
            f"the file has {size}."
        )
    return sizes[size]


def check_tokenizer(tokenizer: bytes | bytearray | memoryview, header: Iterable[int]) -> None:
    """ValueError unless tokenizer (a tokenizer.bin) holds exactly the vocabulary of the checkpoint with this header.

    The engine would read the first pieces of a larger vocabulary without complaint, and write nonsense.
    """
    vocab_size = abs(int(list(header)[5]))
    offset, pieces = 4, 0
    for _, _, end in pieces_of(tokenizer):
        offset, pieces = end, pieces + 1
        if pieces == vocab_size and charsmap_after(tokenizer, offset)[0] is not None:
            break
    if pieces == vocab_size:
        offset = charsmap_after(tokenizer, offset)[1]  # T216: a sentencepiece model's normalizer after the pieces, to the end
    if offset != len(tokenizer) or pieces == 0:
        raise ValueError("The smaller file is not a llama2.c tokenizer.bin.")
    if pieces != vocab_size:
        raise ValueError(
            f"This tokenizer.bin holds {pieces} pieces, but the checkpoint has a vocabulary of "
            f"{vocab_size}: they do not belong together."
        )
