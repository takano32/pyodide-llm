"""T1624: Resilience, boundary, and malformed-input unit tests for engine/gated_residual.py."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from engine import gated_residual as gr_mod
from engine.gated_residual import (
    MAX_DIM,
    MAX_RANK,
    MAX_STREAMS,
    compute_residual_gates,
    gated_residual_read,
    gated_residual_write,
)


def _make_valid_inputs(
    *,
    s_cnt: int = 4,
    dim: int = 16,
    rank: int = 8,
    seed: int = 1624,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    streams = rng.standard_normal((s_cnt, dim), dtype=np.float32)
    sub_out = rng.standard_normal((dim,), dtype=np.float32)
    w_down = rng.standard_normal((rank, dim), dtype=np.float32) * 0.1
    w_read = rng.standard_normal((s_cnt, rank), dtype=np.float32) * 0.1
    w_write = rng.standard_normal((s_cnt, rank), dtype=np.float32) * 0.1
    w_mix = rng.standard_normal((s_cnt * s_cnt, rank), dtype=np.float32) * 0.1
    return streams, sub_out, w_down, w_read, w_write, w_mix


class TestNormalAndEdgePaths:
    def test_minimal_1x1_stream_and_zero_weights(self) -> None:
        streams = np.array([[2.5]], dtype=np.float32)
        w_down = np.zeros((1, 1), dtype=np.float32)
        w_read = np.zeros((1, 1), dtype=np.float32)
        w_write = np.zeros((1, 1), dtype=np.float32)
        w_mix = np.zeros((1, 1), dtype=np.float32)

        alpha, beta, mix = compute_residual_gates(streams, w_down, w_read, w_write, w_mix)
        assert alpha.shape == (1,) and alpha.dtype == np.float32
        assert np.allclose(alpha, 0.5)
        assert np.allclose(beta, 0.5)
        assert np.allclose(mix, [[1.0]])

        x_in = gated_residual_read(streams, alpha)
        assert np.allclose(x_in, [1.25])
        out = gated_residual_write(streams, np.array([4.0], dtype=np.float32), beta, mix)
        assert np.allclose(out, [[4.5]])

    def test_accepts_float64_and_int_array_like_inputs(self) -> None:
        streams = [[1, 2, 3, 4], [5, 6, 7, 8]]
        w_down = np.ones((2, 4), dtype=np.float64) * 0.1
        w_read = np.ones((2, 2), dtype=np.float64) * 0.1
        w_write = np.ones((2, 2), dtype=np.float64) * 0.1
        w_mix = np.ones((4, 2), dtype=np.float64) * 0.1

        alpha, beta, mix = compute_residual_gates(streams, w_down, w_read, w_write, w_mix)
        assert alpha.dtype == np.float32 and beta.dtype == np.float32 and mix.dtype == np.float32
        assert np.allclose(mix.sum(axis=1), 1.0, atol=1e-6)

        x_in = gated_residual_read(streams, [0.25, 0.75])
        assert x_in.dtype == np.float32
        assert np.allclose(x_in, [4.0, 5.0, 6.0, 7.0])

    def test_sigmoid_clipping_stability_at_large_magnitudes(self) -> None:
        streams = np.full((2, 4), 100.0, dtype=np.float32)
        w_down = np.ones((2, 4), dtype=np.float32)
        w_read = np.full((2, 2), 100.0, dtype=np.float32)
        w_write = np.full((2, 2), -100.0, dtype=np.float32)
        w_mix = np.zeros((4, 2), dtype=np.float32)

        alpha, beta, mix = compute_residual_gates(streams, w_down, w_read, w_write, w_mix)
        assert np.all(np.isfinite(alpha)) and np.allclose(alpha, 1.0)
        assert np.all(np.isfinite(beta)) and np.allclose(beta, 0.0, atol=1e-6)
        assert np.allclose(mix, 0.5)

    def test_public_all_exports(self) -> None:
        for name in gr_mod.__all__:
            assert hasattr(gr_mod, name)


class TestMalformedAndNonFiniteGuards:
    @pytest.mark.parametrize("bad", [None, "bad", b"bad", {"a": 1}, np.array([True, False]), np.array(["x", "y"])])
    def test_rejects_non_numeric_inputs(self, bad: Any) -> None:
        streams, sub_out, w_down, w_read, w_write, w_mix = _make_valid_inputs()
        with pytest.raises(TypeError):
            compute_residual_gates(bad, w_down, w_read, w_write, w_mix)
        with pytest.raises(TypeError):
            gated_residual_read(streams, bad)
        with pytest.raises(TypeError):
            gated_residual_write(streams, bad, np.ones((4,), dtype=np.float32), np.eye(4, dtype=np.float32))

    @pytest.mark.parametrize("bad_val", [np.nan, np.inf, -np.inf])
    def test_rejects_nan_and_inf_in_all_functions(self, bad_val: float) -> None:
        streams, sub_out, w_down, w_read, w_write, w_mix = _make_valid_inputs()
        bad_streams = streams.copy()
        bad_streams[0, 0] = bad_val
        with pytest.raises(ValueError, match="non-finite"):
            compute_residual_gates(bad_streams, w_down, w_read, w_write, w_mix)

        bad_w_mix = w_mix.copy()
        bad_w_mix[0, 0] = bad_val
        with pytest.raises(ValueError, match="non-finite"):
            compute_residual_gates(streams, w_down, w_read, w_write, bad_w_mix)

        alpha = np.full((4,), 0.25, dtype=np.float32)
        bad_alpha = alpha.copy()
        bad_alpha[1] = bad_val
        with pytest.raises(ValueError, match="non-finite"):
            gated_residual_read(streams, bad_alpha)

        mix = np.eye(4, dtype=np.float32)
        bad_sub = sub_out.copy()
        bad_sub[0] = bad_val
        with pytest.raises(ValueError, match="non-finite"):
            gated_residual_write(streams, bad_sub, alpha, mix)

    def test_rejects_empty_and_wrong_rank_arrays(self) -> None:
        streams, sub_out, w_down, w_read, w_write, w_mix = _make_valid_inputs()
        with pytest.raises(ValueError, match="non-empty"):
            compute_residual_gates(np.zeros((0, 16), dtype=np.float32), w_down, w_read, w_write, w_mix)
        with pytest.raises(ValueError, match="must be 2D"):
            compute_residual_gates(streams.reshape(-1), w_down, w_read, w_write, w_mix)
        with pytest.raises(ValueError, match="must be 1D"):
            gated_residual_read(streams, np.ones((4, 1), dtype=np.float32))
        with pytest.raises(ValueError, match="must be 2D"):
            gated_residual_write(streams, sub_out, np.ones((4,), dtype=np.float32), np.ones((16,), dtype=np.float32))

    def test_rejects_shape_mismatches_without_silent_broadcasting(self) -> None:
        streams, sub_out, w_down, w_read, w_write, w_mix = _make_valid_inputs(s_cnt=4, dim=16, rank=8)

        with pytest.raises(ValueError, match="w_down shape"):
            compute_residual_gates(streams, np.zeros((8, 12), dtype=np.float32), w_read, w_write, w_mix)
        with pytest.raises(ValueError, match="w_read shape"):
            compute_residual_gates(streams, w_down, np.zeros((3, 8), dtype=np.float32), w_write, w_mix)
        with pytest.raises(ValueError, match="w_write shape"):
            compute_residual_gates(streams, w_down, w_read, np.zeros((4, 6), dtype=np.float32), w_mix)
        with pytest.raises(ValueError, match="w_mix shape"):
            compute_residual_gates(streams, w_down, w_read, w_write, np.zeros((12, 8), dtype=np.float32))

        # Prevent silent broadcasting of length-1 alpha / beta / sublayer_out
        with pytest.raises(ValueError, match="alpha shape"):
            gated_residual_read(streams, np.ones((1,), dtype=np.float32))
        with pytest.raises(ValueError, match="sublayer_out shape"):
            gated_residual_write(streams, np.ones((1,), dtype=np.float32), np.ones((4,), dtype=np.float32), np.eye(4, dtype=np.float32))
        with pytest.raises(ValueError, match="beta shape"):
            gated_residual_write(streams, sub_out, np.ones((1,), dtype=np.float32), np.eye(4, dtype=np.float32))
        with pytest.raises(ValueError, match="mix shape"):
            gated_residual_write(streams, sub_out, np.ones((4,), dtype=np.float32), np.eye(3, dtype=np.float32))


class TestMemoryAndOverflowBoundaries:
    def test_rejects_excessive_streams_dim_and_rank(self) -> None:
        too_many_streams = np.zeros((MAX_STREAMS + 1, 4), dtype=np.float32)
        with pytest.raises(ValueError, match="stream count"):
            gated_residual_read(too_many_streams, np.ones((MAX_STREAMS + 1,), dtype=np.float32))

        too_wide_dim = np.zeros((1, MAX_DIM + 1), dtype=np.float32)
        with pytest.raises(ValueError, match="hidden dim"):
            gated_residual_read(too_wide_dim, np.ones((1,), dtype=np.float32))

        streams = np.zeros((2, 4), dtype=np.float32)
        huge_rank = MAX_RANK + 1
        with pytest.raises(ValueError, match="gate rank"):
            compute_residual_gates(
                streams,
                np.zeros((huge_rank, 4), dtype=np.float32),
                np.zeros((2, huge_rank), dtype=np.float32),
                np.zeros((2, huge_rank), dtype=np.float32),
                np.zeros((4, huge_rank), dtype=np.float32),
            )

    def test_rejects_float32_overflow_during_projection(self) -> None:
        streams = np.full((2, 4), 1e25, dtype=np.float32)
        w_down = np.full((2, 4), 1e25, dtype=np.float32)
        w_read = np.ones((2, 2), dtype=np.float32)
        w_write = np.ones((2, 2), dtype=np.float32)
        w_mix = np.ones((4, 2), dtype=np.float32)
        with pytest.raises(ValueError, match="overflowed"):
            compute_residual_gates(streams, w_down, w_read, w_write, w_mix)
