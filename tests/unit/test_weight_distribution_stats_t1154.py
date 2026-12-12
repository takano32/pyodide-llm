"""tests/unit/test_weight_distribution_stats_t1154.py (T1154): Unit tests for binary (Bonsai 1-bit)
and ternary (BitNet 1.58-bit) weight distribution diagnostics (-1/0/+1 ratios & scale health).
"""

from __future__ import annotations

import numpy as np
from convert.checkpoint import Writer, checkpoint_size
from convert.weight_stats import (
    WeightDistributionStats,
    analyze_packed_binary,
    analyze_packed_ternary,
    format_weight_distribution_log,
)
from engine.packing import BINARY_GROUP, TERNARY_GROUP, binary, pack_binary, pack_ternary, ternary


def test_analyze_packed_ternary_healthy_distribution_and_log() -> None:
    rng = np.random.default_rng(1154)
    # Balanced -1, 0, +1 across 4 groups of 128
    signs = rng.choice(np.array([-1, 0, 1], dtype=np.int8), size=(4, TERNARY_GROUP))
    scales = np.array([0.0625, 0.125, 0.25, 0.5], dtype=np.float16).astype(np.float32)
    packed, half_scales = ternary((signs * scales[:, None]).astype(np.float32))

    stats = analyze_packed_ternary(packed, half_scales, tensor_name="layers.0.wq")
    assert stats.kind == "ternary"
    assert stats.total_weights == 4 * TERNARY_GROUP
    assert stats.neg_count + stats.zero_count + stats.pos_count == stats.total_weights
    assert stats.invalid_count == 0
    assert stats.healthy is True
    assert stats.warnings == ()

    line = format_weight_distribution_log(stats)
    assert "[weight-stats] ternary tensor=layers.0.wq" in line
    assert "status=OK" in line
    payload = stats.to_dict()
    assert payload["healthy"] is True
    assert abs(sum(payload["ratios"].values()) - 1.0) < 1e-4


def test_analyze_packed_binary_healthy_distribution() -> None:
    rng = np.random.default_rng(1154)
    signs = rng.choice(np.array([-1, 1], dtype=np.int8), size=(4, BINARY_GROUP))
    scales = np.array([0.125, 0.25, 0.5, 0.0625], dtype=np.float16).astype(np.float32)
    packed, half_scales = binary((signs * scales[:, None]).astype(np.float32))

    stats = analyze_packed_binary(packed, half_scales, tensor_name="layers.0.wk")
    assert stats.kind == "binary"
    assert stats.zero_count == 0
    assert stats.neg_count + stats.pos_count == 4 * BINARY_GROUP
    assert stats.healthy is True
    assert "status=OK" in format_weight_distribution_log(stats)


def test_analyze_detects_collapsed_signs_invalid_codes_and_bad_scales() -> None:
    # 1. Ternary with all-zero weights + NaN scale
    all_zero = np.zeros((2, TERNARY_GROUP), dtype=np.int8)
    packed_zero = pack_ternary(all_zero)
    bad_scales = np.array([np.nan, 0.0], dtype=np.float16)
    st_zero = analyze_packed_ternary(packed_zero, bad_scales, tensor_name="bad.ternary")
    assert st_zero.healthy is False
    assert any("non_finite_scales=1" in w for w in st_zero.warnings)
    assert "collapsed_zero_distribution" in st_zero.warnings
    assert "status=WARN(" in format_weight_distribution_log(st_zero)

    # 2. Ternary with corrupted code 3 (0b11 in every 2-bit slot -> 0xFF)
    corrupt_packed = np.full((1, TERNARY_GROUP // 4), 0xFF, dtype=np.uint8)
    st_corrupt = analyze_packed_ternary(corrupt_packed, np.array([0.1], dtype=np.float16))
    assert st_corrupt.invalid_count == TERNARY_GROUP
    assert any("invalid_codes=" in w for w in st_corrupt.warnings)

    # 3. Binary collapsed to all +1 with extreme scale
    all_pos = np.ones((1, BINARY_GROUP), dtype=np.int8)
    packed_pos = pack_binary(all_pos)
    st_pos = analyze_packed_binary(packed_pos, np.array([2048.0], dtype=np.float16))
    assert "collapsed_sign_distribution" in st_pos.warnings
    assert any("extreme_scale_max=" in w for w in st_pos.warnings)


def test_writer_emits_weight_stats_callback_for_ternary_tensors() -> None:
    dim, hidden, vocab = 128, 128, 32
    header = (dim, hidden, 1, 4, 4, vocab, 64)
    form = {"kinds": {"wq": "ternary"}}
    size = checkpoint_size(header, "int8", form)
    buf = bytearray(size)
    collected: list[WeightDistributionStats] = []
    writer = Writer(buf, header, "int8", form=form, on_weight_stats=collected.append)

    # Find wq tensor index
    wq_index = next(i for i, place in enumerate(writer.places) if place.row.name == "wq")
    rng = np.random.default_rng(7)
    signs = rng.choice(np.array([-1, 0, 1], dtype=np.int8), size=(dim, dim))
    wq_vals = (signs * np.float32(0.25)).astype(np.float32)
    writer.write(wq_index, 0, wq_vals)

    assert len(collected) == 1
    assert collected[0].kind == "ternary"
    assert collected[0].tensor_name == "wq"
    assert collected[0].total_weights == dim * dim
    assert collected[0].healthy is True
