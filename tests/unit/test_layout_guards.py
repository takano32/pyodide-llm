"""tests/unit/test_layout_guards.py (T1638):
Unit test coverage, byte-offset invariants, mixed-kind layer placement, suitability checks,
and error guards for `src/python/engine/layout.py`.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src/python"))

from engine.layout import (
    MATRIX,
    TABLE,
    VECTOR,
    Row,
    check_suited,
    file_size,
    kind_of,
    placed,
    suited,
    unsuited,
)


def test_kind_of_dispatch_and_override():
    mat = Row("w", MATRIX, (64, 64))
    vec = Row("norm", VECTOR, (64,))
    tbl = Row("rope", TABLE, (128, 32))
    override = Row("w_fp32", MATRIX, (64, 64), kind="float32")

    assert kind_of(mat, "int8") == "int8"
    assert kind_of(vec, "int8") == "float32"
    assert kind_of(tbl, "int8") is None
    assert kind_of(tbl, "float32") == "float32"
    assert kind_of(override, "int8") == "float32"


def test_placed_contiguous_offsets_mixed_layers_and_file_size():
    rows = [
        Row("emb", MATRIX, (32, 64)),
        Row("norm", VECTOR, (64,)),
        Row("rope", TABLE, (16, 32)),  # omitted in int8
        Row("layers", MATRIX, (2, 16, 64), kind=("int8", "float32")),
    ]
    places = placed(rows, "int8", offset=28)
    assert len(places) == 4
    # Contiguous non-overlapping offsets
    cursor = 28
    for p in places:
        assert p.offset == cursor
        cursor += p.size
    assert cursor == file_size(rows, "int8")

    # Table omitted in quantized layout
    assert places[2].kind is None and places[2].size == 0

    # Mixed-kind stack expands into 2 layer parts with exact total size
    stack_place = places[3]
    assert len(stack_place.parts) == 2
    assert stack_place.parts[0].kind == "int8"
    assert stack_place.parts[1].kind == "float32"
    assert stack_place.size == stack_place.parts[0].size + stack_place.parts[1].size


def test_suited_unsuited_and_error_guards():
    # Q4_K requires rows of multiple of 256; width=64 is unsuited
    bad_rows = [Row("w", MATRIX, (16, 64), kind="Q4_K")]
    assert suited(bad_rows, "int8") is False
    assert unsuited(bad_rows, "int8") == ["Q4_K"]
    with pytest.raises(ValueError):
        check_suited(bad_rows, "int8")

    # Width=256 is suited for Q4_K
    good_rows = [Row("w", MATRIX, (16, 256), kind="Q4_K")]
    assert suited(good_rows, "int8") is True
    check_suited(good_rows, "int8")

    # Negative offset & unknown storage kind raise ValueError
    with pytest.raises(ValueError, match="non-negative"):
        placed(good_rows, "float32", offset=-1)
    with pytest.raises(ValueError, match="Unknown storage kind"):
        placed([Row("w", MATRIX, (4, 4), kind="bogus_dtype")], "float32")
