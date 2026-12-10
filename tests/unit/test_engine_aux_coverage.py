"""tests/unit/test_engine_aux_coverage.py (T946.2.3):
Unit tests for engine/ auxiliary modules (tts.py, packing.py).
"""

from __future__ import annotations

import numpy as np
import pytest
from engine.packing import binary, halves_of, pack_binary, ternary, unpack_binary
from engine.tts import (
    ConvNeXtBlock1D,
    conv1d_im2col,
    gelu,
    hann_window_periodic,
    istft,
    layer_norm_1d,
)


class TestTtsPrimitives:
    def test_gelu_layernorm_and_conv1d_modes(self) -> None:
        x = np.linspace(-1.0, 1.0, 24, dtype=np.float32).reshape(4, 6)
        g = gelu(x)
        assert g.shape == x.shape

        ln = layer_norm_1d(x, np.ones(4, dtype=np.float32), np.zeros(4, dtype=np.float32))
        assert ln.shape == x.shape

        # Standard conv1d (groups=1)
        w_std = np.ones((2, 4, 3), dtype=np.float32) * 0.1
        y_std = conv1d_im2col(x, w_std, bias=np.zeros(2, dtype=np.float32), padding=1)
        assert y_std.shape == (2, 6)

        # Depthwise conv1d (groups == c_in == c_out)
        w_dw = np.ones((4, 1, 3), dtype=np.float32) * 0.2
        y_dw = conv1d_im2col(x, w_dw, padding=1, groups=4)
        assert y_dw.shape == (4, 6)

        # Grouped conv1d (groups=2)
        w_grp = np.ones((4, 2, 3), dtype=np.float32) * 0.1
        y_grp = conv1d_im2col(x, w_grp, padding=1, groups=2)
        assert y_grp.shape == (4, 6)

        with pytest.raises(ValueError, match="Incompatible conv1d"):
            conv1d_im2col(x, np.ones((2, 3, 3), dtype=np.float32))
        with pytest.raises(ValueError, match="Non-positive output length"):
            conv1d_im2col(np.ones((4, 1), dtype=np.float32), w_std, padding=0)

    def test_hann_istft_and_convnext_block(self) -> None:
        win = hann_window_periodic(16)
        assert win.shape == (16,)

        n_fft = 16
        mag = np.ones((n_fft // 2 + 1, 4), dtype=np.float32)
        phase = np.zeros_like(mag)
        audio = istft(mag, phase, n_fft=n_fft, hop_length=4, win_length=8, center=True)
        assert audio.ndim == 1 and len(audio) > 0

        with pytest.raises(ValueError, match="frequency bins"):
            istft(np.ones((3, 4), dtype=np.float32), np.zeros((3, 4), dtype=np.float32), n_fft=16, hop_length=4)

        blk = ConvNeXtBlock1D(
            dwconv_weight=np.zeros((4, 1, 3), dtype=np.float32),
            dwconv_bias=np.zeros(4, dtype=np.float32),
            norm_weight=np.ones(4, dtype=np.float32),
            norm_bias=np.zeros(4, dtype=np.float32),
            pwconv1_weight=np.zeros((8, 4), dtype=np.float32),
            pwconv1_bias=np.zeros(8, dtype=np.float32),
            pwconv2_weight=np.zeros((4, 8), dtype=np.float32),
            pwconv2_bias=np.zeros(4, dtype=np.float32),
            gamma=np.ones(4, dtype=np.float32),
        )
        inp = np.ones((4, 6), dtype=np.float32)
        out = blk(inp)
        np.testing.assert_allclose(out, inp)


class TestPackingEdgeCases:
    def test_binary_roundtrip_and_invalid_inputs(self) -> None:
        signs = np.where(np.arange(128) % 2 == 0, 1, -1).astype(np.int8)
        packed = pack_binary(signs)
        np.testing.assert_array_equal(unpack_binary(packed), signs)

        vals = signs.astype(np.float32) * np.float32(0.5)
        b_packed, b_scales = binary(vals)
        assert b_packed.shape == (1, 16)
        assert float(b_scales[0]) == pytest.approx(0.5)

        bad_bin = vals.copy()
        bad_bin[0] = 0.25
        with pytest.raises(ValueError, match="not binary"):
            binary(bad_bin)

        overflow_bin = signs.astype(np.float32) * np.float32(1e10)
        with pytest.raises(ValueError, match="not binary"):
            binary(overflow_bin)

        bad_tern = np.linspace(0.0, 1.0, 128, dtype=np.float32)
        with pytest.raises(ValueError, match="ternary"):
            ternary(bad_tern)

        with pytest.raises(ValueError):
            halves_of(np.array([1e10], dtype=np.float32))
