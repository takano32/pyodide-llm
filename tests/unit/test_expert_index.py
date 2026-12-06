"""Unit tests for T840.1.1 expert-level OPFS offset index table."""

from __future__ import annotations

import pytest
from engine.expert_index import (
    build_expert_index,
    deserialize_expert_index,
    serialize_expert_index,
)
from engine.layout import form_of
from engine.layouts import Dims


@pytest.mark.parametrize("dtype", ["float32", "int8", "int6", "ternary"])
def test_build_and_roundtrip_expert_index(dtype):
    moe = {
        "experts": 4,
        "top_k": 2,
        "shared": 1,
        "expert_dim": 128,
        "shared_dim": 128,
        "norm_topk": True,
    }
    header = [128, 128, 2, 4, 2, -256, 32]
    dims = Dims(header, form_of({"moe": moe}))
    index = build_expert_index(dims.rows(), dtype)

    assert index.n_layers == 2
    assert index.experts == 4
    assert len(index.slots) == 8
    assert index.resident_bytes > 0
    assert index.expert_bytes > 0
    assert index.resident_bytes + index.expert_bytes == index.total_bytes
    assert index.slot_bytes % 64 == 0 and index.slot_bytes > 0

    # Verify non-overlapping spans for w1 across all (layer, expert) slots
    w1_spans = [(s.w1.offset, s.w1.offset + s.w1.bytes) for s in index.slots]
    for i in range(len(w1_spans) - 1):
        assert w1_spans[i][1] <= w1_spans[i + 1][0]

    raw = serialize_expert_index(index)
    restored = deserialize_expert_index(raw)
    assert restored == index
