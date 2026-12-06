"""T839.1 unit tests for N-gram Embedding (PLE) contract, hashing, Q4/Q8 packing, and NumPy reference."""

import numpy as np
import pytest
from engine.layout import FORM, form_of, ngram_ple_form
from engine.layouts import Dims
from engine.ngram_ple import (
    apply_ngram_ple,
    dequantize_ple_row,
    ngram_bucket,
    ple_row_stride,
    quantize_ple_table,
)
from engine.plan import forward_plan


def test_ngram_ple_form_validation():
    assert "ngram_ple" in FORM
    assert FORM["ngram_ple"] is None
    cfg = ngram_ple_form({"n": 3, "buckets": 1024, "dim": 64, "target_layer": 2, "quant": "int4"})
    assert cfg == {"n": 3, "buckets": 1024, "dim": 64, "target_layer": 2, "quant": "int4"}
    assert ngram_ple_form(None) is None
    with pytest.raises(ValueError):
        ngram_ple_form({"n": 0, "buckets": 1024, "dim": 64, "target_layer": 2, "quant": "int8"})
    with pytest.raises(ValueError):
        ngram_ple_form({"n": 3, "buckets": 1024, "dim": 64, "target_layer": 2, "quant": "float32"})


def test_ngram_ple_plan_propagation():
    header = (32, 64, 4, 4, 2, 64, 32)
    cfg = {"n": 3, "buckets": 128, "dim": 32, "target_layer": 2, "quant": "int8"}
    dims = Dims(header, form_of({"ngram_ple": cfg}))
    assert dims.ngram_ple == cfg
    plan = forward_plan(dims, "float32", lambda _off, n: b"\x00" * n, int8=False, kv_start=32)
    assert plan["ngram_ple"] == cfg


@pytest.mark.parametrize("quant,atol", [("int8", 0.02), ("int4", 0.35)])
def test_ngram_ple_quant_roundtrip_and_apply(quant: str, atol: float):
    rng = np.random.default_rng(123)
    buckets, dim = 32, 24
    table = rng.standard_normal((buckets, dim), dtype=np.float32)
    packed, stride = quantize_ple_table(table, quant=quant)
    assert stride == ple_row_stride(dim, quant)
    assert len(packed) == buckets * stride

    tokens = [10, 42, 7]
    b = ngram_bucket(tokens, n=3, buckets=buckets)
    assert 0 <= b < buckets
    decoded = dequantize_ple_row(packed[b * stride : (b + 1) * stride], dim=dim, quant=quant)
    assert np.allclose(decoded, table[b], atol=atol)

    hidden = rng.standard_normal((dim,), dtype=np.float32)
    out = apply_ngram_ple(hidden, tokens, packed, stride, n=3, buckets=buckets, dim=dim, quant=quant)
    assert np.allclose(out, hidden + decoded, atol=1e-6)
