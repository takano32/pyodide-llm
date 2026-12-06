"""Unit tests for T836.1 Sparse MoE form, layout, placement, and forward_plan."""

import pytest
from engine.layout import FORM, file_size, form_of, moe_form, placed
from engine.layouts import Dims
from engine.plan import forward_plan


def test_moe_form_validation():
    assert "moe" in FORM
    assert FORM["moe"] is None
    assert moe_form(None) is None

    valid = moe_form({"experts": 8, "top_k": 2, "shared": 1, "expert_dim": 128, "shared_dim": 256, "norm_topk": True})
    assert valid == {
        "experts": 8,
        "top_k": 2,
        "shared": 1,
        "expert_dim": 128,
        "shared_dim": 256,
        "norm_topk": True,
    }

    no_shared = moe_form({"experts": 4, "top_k": 2, "expert_dim": 64})
    assert no_shared == {
        "experts": 4,
        "top_k": 2,
        "shared": 0,
        "expert_dim": 64,
        "shared_dim": 0,
        "norm_topk": True,
    }

    with pytest.raises(ValueError):
        moe_form({"experts": 1, "top_k": 1, "expert_dim": 64})
    with pytest.raises(ValueError):
        moe_form({"experts": 4, "top_k": 5, "expert_dim": 64})
    with pytest.raises(ValueError):
        moe_form({"experts": 4, "top_k": 2, "shared": 1, "expert_dim": 64, "shared_dim": 0})
    with pytest.raises(ValueError):
        moe_form({"experts": 4, "top_k": 2, "shared": 0, "expert_dim": 64, "shared_dim": 64})


def test_moe_dims_rows_and_plan_with_shared():
    header = [128, 256, 2, 4, 2, -512, 64]
    moe = {"experts": 4, "top_k": 2, "shared": 1, "expert_dim": 64, "shared_dim": 128, "norm_topk": True}
    dims = Dims(header, form_of({"moe": moe}))
    assert dims.moe == moe

    rows = dims.rows()
    names = [row.name for row in rows]
    for expected in ("moe_router", "moe_w1", "moe_w2", "moe_w3", "moe_shared_w1", "moe_shared_w2", "moe_shared_w3"):
        assert expected in names
    for dense_ffn in ("w1", "w2", "w3"):
        assert dense_ffn not in names

    by_name = {row.name: row for row in rows}
    assert by_name["moe_router"].shape == (2, 4, 128)
    assert by_name["moe_w1"].shape == (2, 4, 64, 128)
    assert by_name["moe_w2"].shape == (2, 4, 128, 64)
    assert by_name["moe_w3"].shape == (2, 4, 64, 128)
    assert by_name["moe_shared_w1"].shape == (2, 128, 128)

    total = file_size(rows, "int8")
    assert total > 28
    places = placed(rows, "int8")
    assert places[-1].offset + places[-1].size == total

    plan = forward_plan(dims, "int8", lambda _o, n: b"\x00" * n, int8=True, kv_start=16)
    assert plan["moe"] == moe
    assert "moe_router" in plan["tensors"]
    assert "moe_shared_w2" in plan["tensors"]


def test_moe_dims_without_shared():
    header = [128, 256, 2, 4, 2, 512, 64]
    moe = {"experts": 8, "top_k": 2, "shared": 0, "expert_dim": 64, "shared_dim": 0, "norm_topk": False}
    dims = Dims(header, form_of({"moe": moe}))
    names = {row.name for row in dims.rows()}
    assert {"moe_router", "moe_w1", "moe_w2", "moe_w3"}.issubset(names)
    assert not ({"moe_shared_w1", "moe_shared_w2", "moe_shared_w3"} & names)
