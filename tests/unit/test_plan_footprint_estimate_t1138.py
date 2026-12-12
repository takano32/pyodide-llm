"""T1138: Pre-conversion memory & storage footprint estimation accuracy (within 5% of actual output)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "python"))

from convert.checkpoint import Writer, checkpoint_size
from convert.plan import estimate_conversion_footprint


@pytest.mark.parametrize("dtype", ["float32", "float16", "int8", "int6", "ternary", "binary"])
@pytest.mark.parametrize(
    ("header", "form"),
    [
        # Standard Llama GQA (shared classifier)
        ((128, 256, 2, 4, 2, 512, 128), None),
        # Unshared classifier + QK-norm + explicit head_dim (Qwen3-like)
        ((256, 512, 2, 4, 2, -512, 128), {"head_dim": 64, "qk_norm": True, "bias": True}),
    ],
)
def test_footprint_estimate_matches_actual_writer_output_within_5_percent(
    dtype: str,
    header: tuple[int, int, int, int, int, int, int],
    form: dict | None,
) -> None:
    est = estimate_conversion_footprint(header, dtype, form, manifest_overhead_bytes=2048)

    actual_bytes = checkpoint_size(header, dtype, form)
    buf = bytearray(actual_bytes)
    Writer(buf, header, dtype, form=form)

    # Checkpoint bytes estimate is exact (0% error)
    assert est["checkpoint_bytes"] == actual_bytes

    # Storage bytes (checkpoint + manifest) is within 5% of actual output for realistic checkpoints
    rel_err = abs(est["storage_bytes"] - actual_bytes) / actual_bytes
    assert rel_err < 0.05, f"dtype={dtype}: rel_err={rel_err:.4%}"

    # Peak memory includes checkpoint + working buffer + KV cache
    assert est["peak_memory_bytes"] > est["checkpoint_bytes"]
    assert est["kv_cache_f16_bytes"] > 0
    assert est["largest_tensor_f32_bytes"] > 0
    assert est["tensor_count"] > 0


def test_footprint_monotonicity_across_dtypes_and_seq_len() -> None:
    h_short = (256, 512, 4, 4, 2, -1024, 128)
    h_long = (256, 512, 4, 4, 2, -1024, 2048)

    e_f32 = estimate_conversion_footprint(h_short, "float32")
    e_f16 = estimate_conversion_footprint(h_short, "float16")
    e_i8 = estimate_conversion_footprint(h_short, "int8")
    e_i6 = estimate_conversion_footprint(h_short, "int6")
    e_t2 = estimate_conversion_footprint(h_short, "ternary")
    e_b1 = estimate_conversion_footprint(h_short, "binary")

    assert e_f32["checkpoint_bytes"] > e_f16["checkpoint_bytes"] > e_i8["checkpoint_bytes"] > e_i6["checkpoint_bytes"]
    assert e_i6["checkpoint_bytes"] > e_t2["checkpoint_bytes"] > e_b1["checkpoint_bytes"]

    e_long = estimate_conversion_footprint(h_long, "int8")
    assert e_long["kv_cache_f16_bytes"] == 16 * e_i8["kv_cache_f16_bytes"]
    assert e_long["peak_memory_bytes"] > e_i8["peak_memory_bytes"]


def test_footprint_rejects_invalid_header_or_dtype() -> None:
    with pytest.raises(ValueError, match="7-int"):
        estimate_conversion_footprint((128, 256, 2), "int8")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Non-positive"):
        estimate_conversion_footprint((0, 256, 2, 4, 2, 512, 128), "int8")
    with pytest.raises(ValueError):
        estimate_conversion_footprint((128, 256, 2, 4, 2, 512, 128), "bogus_dtype")
