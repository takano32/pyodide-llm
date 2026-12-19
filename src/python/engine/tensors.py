# The tensors of a model as the engine holds them: each row of the file (engine/layout.py) read into an array, or
# placed where it is outside Python, and the RoPE tables a file leaves out.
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
from typing import Any

import numpy as np
from numpy.typing import NDArray

from engine.checkpoint import outside
from engine.dtypes import KINDS, QUANTIZED
from engine.layers import rope_frequencies, rope_magnitude
from engine.layout import (
    CODES,
    EMBEDDING,
    PARTLY,
    PROPORTIONAL,
    ROWS,
    TABLE,
    Place,
    Row,
    check_suited,
    layout_of,
    placed,
)


def read_tensor(
    checkpoint: bytes | bytearray | memoryview,
    place: Place,
    whole: bool = True,
    copy: bool = False,
) -> Any:
    """A row of the file as the NumPy forward pass holds it: float32, whatever the file's kind. whole=False: as it is
    stored (a quantized row as (values in groups, a scale for each), a float16 one as float16), for a table that is
    only ever read a row at a time: a quarter or half of the memory, and whoever reads a row widens it.
    A float32 row is a view into the checkpoint buffer unless copy says otherwise (the float32 vectors of a quantized
    file: everything else of such a file is a copy already, and the buffer can then be freed).
    A stack with a kind for each layer is its layers, read one by one."""
    if place.layers:
        stacked: list[Any] = [read_tensor(checkpoint, layer, whole, copy) for layer in place.layers]
        return np.stack(stacked)
    if not isinstance(place.kind, str):
        raise ValueError(f"Place {place.row.name!r} has no storage kind")
    shape, count, kind = place.row.shape, math.prod(place.row.shape), KINDS[place.kind]
    if kind.group:
        # scripts/quantize.py: int8 values (or their packing), then one scale per group (a float32; T533: ternary's a
        # float16); or blocks, the scales inside
        raw = np.frombuffer(checkpoint, dtype=np.uint8, count=place.scales - place.offset, offset=place.offset)
        scales = np.frombuffer(
            checkpoint,
            dtype=kind.scale_type,
            count=(place.offset + place.size - place.scales) // (kind.scale or 4),
            offset=place.scales,
        )
        if not whole:
            return kind.stored(raw, scales, shape, place.group)
        return kind.floats(raw, scales, place.group).reshape(shape)
    array = np.frombuffer(checkpoint, dtype=kind.name, count=count, offset=place.offset)
    if kind.name != "float32" and not whole:
        return array.reshape(shape).copy()
    return array.astype(np.float32, copy=copy).reshape(shape)


def read_rows(
    checkpoint: bytes | bytearray | memoryview,
    rows: Sequence[Row],
    dtype: str,
    shared_weights: bool,
    external: bool,
) -> dict[str, Any]:
    """Every row of a file of this dtype, by its name: where it is (a Tensor) when the weights are outside Python
    (external), an array read from checkpoint otherwise. The classifier of a model that has no other is its
    embedding, under both names."""
    held: dict[str, Any]
    if external:
        held = dict(outside(rows, dtype))
    else:
        check_suited(rows, dtype)
        # the RoPE tables are the file's in float32 alone (rope_tables() makes the others, and a float32 file's too
        # where the options say a scaling: T454).
        # With a separate classifier the embedding table is only ever read one row at a time, so an int8
        # or float16 table stays as it is and Llama.embedding() widens the row it needs. (Codebooks stay bytes.)
        # (T329: and a table every layer reads a row of, which multiplies nothing)
        as_stored = (CODES, ROWS) if shared_weights else (CODES, ROWS, EMBEDDING)
        held = {
            place.row.name: read_tensor(checkpoint, place, place.row.role not in as_stored, copy=dtype in QUANTIZED)
            for place in placed(rows, dtype)
            if place.kind is not None and (place.row.role != TABLE or dtype == "float32")
        }
    if shared_weights:
        held["wcls"] = held["token_embedding_table"]
    return held


def rope_tables(
    arch: str,
    seq_len: int,
    head_size: int,
    rotary: int,
    dtype: str,
    theta: float = 10000.0,
    scaling: Mapping[str, Any] | None = None,
) -> tuple[NDArray[np.float32], NDArray[np.float32]] | list[NDArray[np.float32]] | None:
    """The RoPE tables (cos, sin) of a model as its options say them, or None where they are the file's rows
    (freq_cis_real, freq_cis_imag): the one place that says where a model's tables come from (T454). The options'
    are made of theta (rope_theta) and scaling (rope_scaling: rope_frequencies() and rope_magnitude()). Only a float32
    file has rows of its own to read (half precision is too coarse for the rotation angles, and a quantized file leaves
    the tables out), and they are read only where the options say no scaling (None): wherever the options say one,
    {} too (a plain RoPE), the tables are the options', over the file's. The file's are the converter's copy of
    config.json's rope_scaling, which its options carry as well (convert/beginning.py), the same to the bit; where the
    two differ, an entry's options laid over the conversion's (src/models/: the Ternary Bonsai's {}), the options say
    what the model is turned by, as they do of every other dtype. rotary: how many values of a head are turned. arch:
    the architecture's name, whose facts (engine/layout.py's Layout) say which tables these are."""
    layout = layout_of(arch)
    if layout.rope is None:
        # no rotation: the position is a row of a learned table, added to the embedding
        zeros = np.zeros((seq_len, head_size // 2), dtype=np.float32)
        return zeros, zeros
    if dtype == "float32" and scaling is None:
        return None

    def frequencies(width: int) -> NDArray[Any]:
        return rope_frequencies(width, theta, scaling)

    if layout.rope == PROPORTIONAL:
        # T331: the first rotary values, by the first angles of the whole head (transformers' proportional RoPE: the
        # pairs past them turn by an angle of 0, which is none)
        return partial_tables(seq_len, head_size, rotary, lambda width: frequencies(head_size)[:width // 2])
    # (yarn's magnitude is in a Llama's tables alone, as it always was; T258: and a Phi-3's, which turns part of a head)
    magnitude = rope_magnitude(scaling) if layout.yarn_magnitude else 1.0
    if layout.rope == PARTLY:
        return partial_tables(seq_len, head_size, rotary, frequencies, magnitude)
    angles = np.arange(seq_len)[:, None] * frequencies(head_size)
    return (
        np.asarray(np.cos(angles) * magnitude, dtype=np.float32),
        np.asarray(np.sin(angles) * magnitude, dtype=np.float32),
    )


def local_tables(
    seq_len: int,
    head_size: int,
    theta: float,
    frequencies: Callable[[int, float], NDArray[Any]],
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """The RoPE tables (cos, sin) of a model's local layers (T261: engine/layout.py's local_layers()), which no file
    has: whole heads turned by the base theta. frequencies(width, theta): the angle per position of each pair."""
    angles = np.arange(seq_len)[:, None] * frequencies(head_size, theta)
    return (
        np.asarray(np.cos(angles), dtype=np.float32),
        np.asarray(np.sin(angles), dtype=np.float32),
    )


def partial_tables(
    seq_len: int,
    head_size: int,
    rotary: int,
    frequencies: Callable[[int], NDArray[Any]],
    magnitude: float = 1.0,
) -> list[NDArray[np.float32]]:
    """The RoPE tables of a model that turns the first rotary values of a head only: the angles of that part, in
    tables of the shape the file has (the rest is never read). magnitude: what cos and sin are multiplied by (T258: a
    Phi-4 mini's longrope attention factor; 1 for the others)."""
    angles = np.arange(seq_len)[:, None] * frequencies(rotary)
    tables = [np.zeros((seq_len, head_size // 2), dtype=np.float32) for _ in range(2)]
    for table, values in zip(tables, (np.cos(angles), np.sin(angles)), strict=False):
        table[:, :rotary // 2] = values * magnitude if magnitude != 1.0 else values
    return tables
