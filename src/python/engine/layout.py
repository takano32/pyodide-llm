"""T1201: Acyclic layout facade re-exporting `engine.layout_core` primitives and `engine.layouts` tables."""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import NamedTuple

from engine.dtypes import BLOCKS as BLOCKS
from engine.dtypes import DTYPES as DTYPES
from engine.dtypes import KINDS as KINDS
from engine.dtypes import QUANTIZED as QUANTIZED
from engine.layout_core import ATTENDING as ATTENDING
from engine.layout_core import CLASSIFIER as CLASSIFIER
from engine.layout_core import CODES as CODES
from engine.layout_core import CONVOLUTION as CONVOLUTION
from engine.layout_core import DENSE_FFN as DENSE_FFN
from engine.layout_core import DOUBLE as DOUBLE
from engine.layout_core import EMBEDDING as EMBEDDING
from engine.layout_core import EVERY as EVERY
from engine.layout_core import FORM as FORM
from engine.layout_core import GATED_DELTA as GATED_DELTA
from engine.layout_core import GATED_RESIDUAL as GATED_RESIDUAL
from engine.layout_core import LINEAR as LINEAR
from engine.layout_core import MATRIX as MATRIX
from engine.layout_core import MLA as MLA
from engine.layout_core import MOE as MOE
from engine.layout_core import MOE_FFN as MOE_FFN
from engine.layout_core import NARROW as NARROW
from engine.layout_core import NARROW_KEPT as NARROW_KEPT
from engine.layout_core import NGRAM_PLE as NGRAM_PLE
from engine.layout_core import PLE_LAYERS as PLE_LAYERS
from engine.layout_core import POSITIONS as POSITIONS
from engine.layout_core import ROWS as ROWS
from engine.layout_core import SHORT_CONVOLUTION as SHORT_CONVOLUTION
from engine.layout_core import SINGLE as SINGLE
from engine.layout_core import SPARSE_ATTN as SPARSE_ATTN
from engine.layout_core import STATEFUL as STATEFUL
from engine.layout_core import TABLE as TABLE
from engine.layout_core import VECTOR as VECTOR
from engine.layout_core import WIDE as WIDE
from engine.layout_core import WIDE_KEPT as WIDE_KEPT
from engine.layout_core import Stateful as Stateful
from engine.layout_core import check_shared_windows as check_shared_windows
from engine.layout_core import convolution_form as convolution_form
from engine.layout_core import double_form as double_form
from engine.layout_core import form_of as form_of
from engine.layout_core import gated_residual_form as gated_residual_form
from engine.layout_core import kinds_form as kinds_form
from engine.layout_core import kinds_of as kinds_of
from engine.layout_core import layer_list as layer_list
from engine.layout_core import linear_form as linear_form
from engine.layout_core import linear_widths as linear_widths
from engine.layout_core import mla_form as mla_form
from engine.layout_core import moe_form as moe_form
from engine.layout_core import ngram_ple_form as ngram_ple_form
from engine.layout_core import plain as plain
from engine.layout_core import row_kind as row_kind
from engine.layout_core import shared_form as shared_form
from engine.layout_core import slots_of as slots_of
from engine.layout_core import sparse_attn_form as sparse_attn_form
from engine.layout_core import wide_form as wide_form
from engine.layouts import (
    ACTIVATIONS as ACTIVATIONS,
)
from engine.layouts import (
    GELU as GELU,
)
from engine.layouts import (
    GELU_ERF as GELU_ERF,
)
from engine.layouts import (
    LAYOUTS as LAYOUTS,
)
from engine.layouts import (
    LOCAL as LOCAL,
)
from engine.layouts import (
    PARTLY as PARTLY,
)
from engine.layouts import (
    PROPORTIONAL as PROPORTIONAL,
)
from engine.layouts import (
    QUICK_GELU as QUICK_GELU,
)
from engine.layouts import (
    RELU as RELU,
)
from engine.layouts import (
    RELU2 as RELU2,
)
from engine.layouts import (
    SILU as SILU,
)
from engine.layouts import (
    WHOLE as WHOLE,
)
from engine.layouts import (
    XIELU as XIELU,
)
from engine.layouts import (
    Dims as Dims,
)
from engine.layouts import (
    Layout as Layout,
)
from engine.layouts import (
    Row as Row,
)
from engine.layouts import (
    after as after,
)
from engine.layouts import (
    attention as attention,
)
from engine.layouts import (
    bitnet as bitnet,
)
from engine.layouts import (
    classifier as classifier,
)
from engine.layouts import (
    cohere as cohere,
)
from engine.layouts import (
    embedding as embedding,
)
from engine.layouts import (
    exaone4 as exaone4,
)
from engine.layouts import (
    full_qk_norms as full_qk_norms,
)
from engine.layouts import (
    gated_ffn as gated_ffn,
)
from engine.layouts import (
    gemma2 as gemma2,
)
from engine.layouts import (
    gemma3 as gemma3,
)
from engine.layouts import (
    gemma4 as gemma4,
)
from engine.layouts import (
    gpt2 as gpt2,
)
from engine.layouts import (
    head_norms as head_norms,
)
from engine.layouts import (
    layout_of as layout_of,
)
from engine.layouts import (
    lfm2 as lfm2,
)
from engine.layouts import (
    lfm3 as lfm3,
)
from engine.layouts import (
    llama as llama,
)
from engine.layouts import (
    local_layers as local_layers,
)
from engine.layouts import (
    muse_glimmer as muse_glimmer,
)
from engine.layouts import (
    olmo as olmo,
)
from engine.layouts import (
    olmo2 as olmo2,
)
from engine.layouts import (
    olmoe as olmoe,
)
from engine.layouts import (
    qwen35 as qwen35,
)
from engine.layouts import (
    rope_tables as rope_tables,
)
from engine.layouts import (
    spark as spark,
)
from engine.layouts import (
    stablelm as stablelm,
)
from engine.layouts import (
    stateful_form as stateful_form,
)
from engine.layouts import (
    stateful_kinds as stateful_kinds,
)
from engine.layouts import (
    tensor_rows as tensor_rows,
)
from engine.layouts import (
    unturned_layers as unturned_layers,
)


def kind_of(row: Row, dtype: str) -> str | tuple[str, ...] | None:
    """How a row is stored in a file of this dtype, by a name of KINDS; None: it is left out. The row's own kind
    where the form gave it one (FORM's "kinds"; a tuple, one for each layer of a stack). Otherwise it follows the file's dtype by its role: every matrix is
    the file's, the vectors of a quantized file are float32 and it has no RoPE tables. This is the one place that
    chooses: whatever writes, reads or sizes a row asks for its kind here and goes by that, not by the file's dtype, so
    that a file whose tensors are of several kinds (T363) is the form's to say and nobody else's to know."""
    if row.kind is not None:
        return row.kind
    if dtype not in QUANTIZED:
        return dtype
    return "float32" if row.role == VECTOR else None if row.role == TABLE else dtype


class Place(NamedTuple):
    """Where a row is in the file: its kind (kind_of(); None: nowhere, and size is 0), the offset of its values and
    all its bytes, and of a kind in groups the values of a group and the offset of the scales (0 and 0 otherwise).
    layers: of a stack with a kind for each layer (kind is the tuple), each layer's Place, one after the other.
    parts: the places of one kind each, where bytes are read and written: the layers', or this one."""
    row: Row
    kind: str | tuple[str, ...] | None
    offset: int
    size: int
    group: int = 0
    scales: int = 0
    layers: tuple[Place, ...] = ()

    @property
    def parts(self) -> tuple[Place, ...]:
        return self.layers or (self,)


def placed(rows: Sequence[Row], dtype: str, offset: int = 28) -> list[Place]:
    """A Place for every row, in file order: the header's 28 bytes, then one tensor after the other."""
    if offset < 0:
        raise ValueError(f"layout offset must be non-negative, got {offset}")
    places: list[Place] = []
    for row in rows:
        kind, count = kind_of(row, dtype), math.prod(row.shape)
        if kind is None:
            place = Place(row, None, offset, 0)
        elif isinstance(kind, tuple):
            layers = tuple(placed([Row(row.name, row.role, row.shape[1:], kind=one) for one in kind], dtype, offset))
            place = Place(row, kind, offset, sum(layer.size for layer in layers), layers=layers)
        elif kind not in KINDS:
            raise ValueError(f"Unknown storage kind: {kind!r}")
        elif (group_fn := KINDS[kind].group) is not None:
            group = group_fn(row.shape[-1])
            values, scales = KINDS[kind].stored_bytes(count, group)
            place = Place(row, kind, offset, values + scales, group, offset + values)
        else:
            place = Place(row, kind, offset, count * KINDS[kind].itemsize)
        places.append(place)
        offset += place.size
    return places


def file_size(rows: Sequence[Row], dtype: str) -> int:
    """The bytes of a checkpoint of these rows and this dtype."""
    return 28 + sum(place.size for place in placed(rows, dtype))


def unsuited(rows: Sequence[Row], dtype: str) -> list[str]:
    """The kinds of a file of this dtype that cannot hold their rows: a packed kind needs rows of whole groups (T542: and
    a tensor that ends on 4 bytes, where the next one begins)."""
    return [part.kind for place in placed(rows, dtype) if place.kind for part in place.parts
            if isinstance(part.kind, str) and (not KINDS[part.kind].suits(part.row.shape[-1])
            or not KINDS[part.kind].ends_aligned(math.prod(part.row.shape), part.row.shape[-1]))]


def suited(rows: Sequence[Row], dtype: str) -> bool:
    """Whether a file of this dtype can hold these rows."""
    return not unsuited(rows, dtype)


def check_suited(rows: Sequence[Row], dtype: str) -> None:
    for kind in unsuited(rows, dtype):
        raise ValueError(KINDS[kind].unsuited)

