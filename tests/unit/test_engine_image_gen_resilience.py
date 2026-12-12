"""Resilience, numerical-stability, abnormal-input, and memory-boundary tests for src/python/engine/image_gen.py (T1633)."""

from __future__ import annotations

import math
import warnings
from typing import Any

import numpy as np
import pytest
from engine import image_gen as mod
from engine.image_gen import (
    MAX_DECODE_PIXELS,
    MAX_IM2COL_ELEMENTS,
    VQ16Decoder,
    cfg_logits,
    conv2d_im2col,
    generate_image_tokens,
    group_norm,
    silu,
    upsample_2x,
)


def _make_minimal_decoder(
    *,
    vocab: int = 8,
    n_embed: int = 4,
    stages: list[dict[str, Any]] | None = None,
    num_groups: int = 2,
    max_output_pixels: int = MAX_DECODE_PIXELS,
) -> VQ16Decoder:
    codebook = np.linspace(-0.5, 0.5, vocab * n_embed, dtype=np.float32).reshape(vocab, n_embed)
    out_norm = (np.ones(n_embed, dtype=np.float32), np.zeros(n_embed, dtype=np.float32))
    out_conv = (np.ones((3, n_embed, 1, 1), dtype=np.float32) * 0.1, np.zeros(3, dtype=np.float32))
    return VQ16Decoder(
        codebook=codebook,
        stages=[] if stages is None else stages,
        out_norm=out_norm,
        out_conv=out_conv,
        num_groups=num_groups,
        max_output_pixels=max_output_pixels,
    )


class TestPublicAPIContract:
    def test_dunder_all_exports_resolve_without_private_leaks(self) -> None:
        assert isinstance(mod.__all__, list)
        assert len(mod.__all__) == len(set(mod.__all__))
        for name in mod.__all__:
            assert not name.startswith("_")
            assert hasattr(mod, name)
        assert MAX_DECODE_PIXELS > 0
        assert MAX_IM2COL_ELEMENTS > 0


class TestCfgLogitsGuards:
    def test_scale_identities_and_float32_dtype(self) -> None:
        c = np.array([1.0, 2.0, -3.0], dtype=np.float32)
        u = np.array([0.5, -1.0, 4.0], dtype=np.float32)
        np.testing.assert_allclose(cfg_logits(c, u, scale=0.0), u)
        np.testing.assert_allclose(cfg_logits(c, u, scale=1.0), c)
        out = cfg_logits(c, u, scale=2.5)
        assert out.dtype == np.float32

    def test_rejects_shape_mismatch_empty_non_finite_and_bad_scale(self) -> None:
        c = np.array([1.0, 2.0], dtype=np.float32)
        u = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        with pytest.raises(ValueError, match="Shape mismatch"):
            cfg_logits(c, u)
        with pytest.raises(ValueError, match="must not be empty"):
            cfg_logits(np.array([], dtype=np.float32), np.array([], dtype=np.float32))
        with pytest.raises(ValueError, match="non-finite"):
            cfg_logits(np.array([np.nan, 1.0], dtype=np.float32), np.zeros(2, dtype=np.float32))
        with pytest.raises(ValueError, match="non-finite"):
            cfg_logits(np.zeros(2, dtype=np.float32), np.array([np.inf, 0.0], dtype=np.float32))
        with pytest.raises(TypeError, match="numeric array"):
            cfg_logits(np.array([True, False]), np.zeros(2, dtype=np.float32))
        with pytest.raises(ValueError, match="finite"):
            cfg_logits(c, c, scale=math.nan)
        with pytest.raises(ValueError, match="finite"):
            cfg_logits(c, c, scale=math.inf)
        with pytest.raises(TypeError, match="real number"):
            cfg_logits(c, c, scale=True)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="overflowed"):
            cfg_logits(np.array([1e38], dtype=np.float32), np.array([0.0], dtype=np.float32), scale=1e10)


class TestSiluStabilityAndGuards:
    def test_extreme_negative_and_positive_values_have_no_overflow_warning(self) -> None:
        x = np.array([-1e5, -1000.0, -88.0, 0.0, 88.0, 1000.0], dtype=np.float32)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            out = silu(x)
        assert out.dtype == np.float32
        assert np.all(np.isfinite(out))
        assert out[0] == 0.0
        assert out[1] == 0.0
        assert out[3] == 0.0
        assert out[-1] == pytest.approx(1000.0)

    def test_empty_and_invalid_inputs(self) -> None:
        empty = silu(np.array([], dtype=np.float32))
        assert empty.shape == (0,) and empty.dtype == np.float32
        with pytest.raises(ValueError, match="non-finite"):
            silu(np.array([1.0, np.nan], dtype=np.float32))
        with pytest.raises(ValueError, match="non-finite"):
            silu(np.array([-np.inf], dtype=np.float32))
        with pytest.raises(TypeError, match="numeric array"):
            silu(np.array([True, False]))


class TestGroupNormGuards:
    def test_zero_variance_constant_tensor_produces_bias_without_nan(self) -> None:
        x = np.full((4, 3, 3), 5.0, dtype=np.float32)
        w = np.ones(4, dtype=np.float32) * 2.0
        b = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32)
        out = group_norm(x, w, b, num_groups=32, eps=1e-6)
        assert np.all(np.isfinite(out))
        for ch in range(4):
            np.testing.assert_allclose(out[ch], b[ch], atol=1e-6)

    def test_rejects_bad_ranks_shapes_groups_eps_and_nan(self) -> None:
        x = np.ones((4, 2, 2), dtype=np.float32)
        w = np.ones(4, dtype=np.float32)
        b = np.zeros(4, dtype=np.float32)

        with pytest.raises(ValueError, match="3D tensor"):
            group_norm(np.ones((4, 2), dtype=np.float32), w, b)
        with pytest.raises(ValueError, match="weight shape"):
            group_norm(x, np.ones(3, dtype=np.float32), b)
        with pytest.raises(ValueError, match="bias shape"):
            group_norm(x, w, np.zeros(5, dtype=np.float32))
        with pytest.raises(ValueError, match="num_groups"):
            group_norm(x, w, b, num_groups=0)
        with pytest.raises(TypeError, match="num_groups"):
            group_norm(x, w, b, num_groups=True)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="eps"):
            group_norm(x, w, b, eps=0.0)
        with pytest.raises(ValueError, match="eps"):
            group_norm(x, w, b, eps=-1e-5)
        with pytest.raises(ValueError, match="finite"):
            group_norm(x, w, b, eps=math.nan)
        with pytest.raises(ValueError, match="non-finite"):
            bad = x.copy()
            bad[0, 0, 0] = np.nan
            group_norm(bad, w, b)


class TestUpsampleAndConv2dGuards:
    def test_upsample_2x_guards_and_memory_boundary(self, monkeypatch: pytest.MonkeyPatch) -> None:
        with pytest.raises(ValueError, match="3D tensor"):
            upsample_2x(np.ones((4, 4), dtype=np.float32))
        with pytest.raises(ValueError, match="3D tensor"):
            upsample_2x(np.zeros((4, 0, 4), dtype=np.float32))

        monkeypatch.setattr(mod, "MAX_DECODE_PIXELS", 16)
        assert upsample_2x(np.ones((2, 2, 2), dtype=np.float32)).shape == (2, 4, 4)
        with pytest.raises(ValueError, match="MAX_DECODE_PIXELS"):
            upsample_2x(np.ones((2, 3, 3), dtype=np.float32))

    def test_conv2d_im2col_normal_stride_no_bias_and_guards(self, monkeypatch: pytest.MonkeyPatch) -> None:
        x = np.ones((2, 4, 4), dtype=np.float32)
        w = np.ones((3, 2, 2, 2), dtype=np.float32)
        out = conv2d_im2col(x, w, bias=None, stride=2, padding=0)
        assert out.shape == (3, 2, 2)
        np.testing.assert_allclose(out, 8.0)

        with pytest.raises(ValueError, match="3D input"):
            conv2d_im2col(np.ones((2, 4), dtype=np.float32), w)
        with pytest.raises(ValueError, match="4D weight"):
            conv2d_im2col(x, np.ones((3, 2, 2), dtype=np.float32))
        with pytest.raises(ValueError, match="Channel mismatch"):
            conv2d_im2col(x, np.ones((3, 5, 1, 1), dtype=np.float32))
        with pytest.raises(ValueError, match="bias shape"):
            conv2d_im2col(x, w, bias=np.zeros(2, dtype=np.float32))
        with pytest.raises(ValueError, match="stride"):
            conv2d_im2col(x, w, stride=0)
        with pytest.raises(ValueError, match="padding"):
            conv2d_im2col(x, w, padding=-1)
        with pytest.raises(ValueError, match="exceeds padded input"):
            conv2d_im2col(np.ones((2, 2, 2), dtype=np.float32), np.ones((3, 2, 5, 5), dtype=np.float32), padding=0)
        with pytest.raises(ValueError, match="non-finite"):
            conv2d_im2col(np.full((2, 2, 2), np.nan, dtype=np.float32), np.ones((3, 2, 1, 1), dtype=np.float32))

        monkeypatch.setattr(mod, "MAX_IM2COL_ELEMENTS", 16)
        with pytest.raises(ValueError, match="MAX_IM2COL_ELEMENTS"):
            conv2d_im2col(x, w, stride=1, padding=0)


class TestVQ16DecoderResilience:
    def test_decode_minimal_1x1_and_skip_projection_block(self) -> None:
        dec = _make_minimal_decoder()
        rgba = dec.decode([0], grid_h=1, grid_w=1)
        assert rgba.shape == (1, 1, 4)
        assert rgba.dtype == np.uint8
        assert rgba[0, 0, 3] == 255

        # ResBlock with channel-changing skip projection (4 -> 8)
        block = {
            "norm1": (np.ones(4, dtype=np.float32), np.zeros(4, dtype=np.float32)),
            "conv1": (np.ones((8, 4, 3, 3), dtype=np.float32) * 0.05, np.zeros(8, dtype=np.float32)),
            "norm2": (np.ones(8, dtype=np.float32), np.zeros(8, dtype=np.float32)),
            "conv2": (np.ones((8, 8, 3, 3), dtype=np.float32) * 0.05, np.zeros(8, dtype=np.float32)),
            "skip": (np.ones((8, 4, 1, 1), dtype=np.float32) * 0.1, np.zeros(8, dtype=np.float32)),
        }
        dec_skip = VQ16Decoder(
            codebook=np.zeros((8, 4), dtype=np.float32),
            stages=[{"blocks": [block]}],
            out_norm=(np.ones(8, dtype=np.float32), np.zeros(8, dtype=np.float32)),
            out_conv=(np.zeros((3, 8, 1, 1), dtype=np.float32), np.zeros(3, dtype=np.float32)),
            num_groups=4,
        )
        rgba_skip = dec_skip.decode([0, 1, 2, 3], grid_h=2, grid_w=2)
        assert rgba_skip.shape == (2, 2, 4)

    def test_init_guards_reject_corrupted_weights_and_config(self) -> None:
        cb = np.zeros((4, 4), dtype=np.float32)
        on = (np.ones(4, dtype=np.float32), np.zeros(4, dtype=np.float32))
        oc = (np.zeros((3, 4, 1, 1), dtype=np.float32), np.zeros(3, dtype=np.float32))

        with pytest.raises(ValueError, match="2D"):
            VQ16Decoder(np.zeros((4,), dtype=np.float32), [], on, oc)
        with pytest.raises(TypeError, match="stages must be a sequence"):
            VQ16Decoder(cb, "invalid", on, oc)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="mapping"):
            VQ16Decoder(cb, [123], on, oc)  # type: ignore[list-item]
        with pytest.raises(ValueError, match="out_conv weight"):
            VQ16Decoder(cb, [], on, (np.zeros((4, 4, 1, 1), dtype=np.float32), np.zeros(4, dtype=np.float32)))
        with pytest.raises(ValueError, match="num_groups"):
            VQ16Decoder(cb, [], on, oc, num_groups=0)
        with pytest.raises(ValueError, match="max_output_pixels"):
            VQ16Decoder(cb, [], on, oc, max_output_pixels=0)

    def test_decode_guards_reject_oob_ids_bad_grid_and_memory_limit(self) -> None:
        dec = _make_minimal_decoder(vocab=8, stages=[{"upsample": True}, {"upsample": True}], max_output_pixels=64)

        # 2x2 * 4x = 8x8 = 64 pixels (exact boundary succeeds)
        assert dec.decode([0, 1, 2, 3], grid_h=2, grid_w=2).shape == (8, 8, 4)

        # 3x2 * 4x = 12x8 = 96 > 64 pixels (rejected BEFORE allocation)
        with pytest.raises(ValueError, match="exceeds max_output_pixels"):
            dec.decode([0, 1, 2, 3, 4, 5], grid_h=3, grid_w=2)

        with pytest.raises(ValueError, match="grid_h"):
            dec.decode([0], grid_h=0, grid_w=1)
        with pytest.raises(ValueError, match="grid_w"):
            dec.decode([0], grid_h=1, grid_w=-1)
        with pytest.raises(TypeError, match="integer IDs"):
            dec.decode([0.5, 1.5, 2.5, 3.5], grid_h=2, grid_w=2)  # type: ignore[list-item]
        with pytest.raises(TypeError, match="integer IDs"):
            dec.decode([True, False, True, False], grid_h=2, grid_w=2)
        with pytest.raises(ValueError, match="Expected 4 token IDs"):
            dec.decode([0, 1, 2], grid_h=2, grid_w=2)
        with pytest.raises(ValueError, match="out of codebook range"):
            dec.decode([-1, 0, 1, 2], grid_h=2, grid_w=2)
        with pytest.raises(ValueError, match="out of codebook range"):
            dec.decode([0, 1, 2, 8], grid_h=2, grid_w=2)

    def test_decode_rejects_malformed_resblock(self) -> None:
        dec = _make_minimal_decoder(stages=[{"blocks": [{"norm1": (np.ones(4), np.zeros(4))}]}])
        with pytest.raises(ValueError, match="missing required key"):
            dec.decode([0], grid_h=1, grid_w=1)


class TestGenerateImageTokensResilience:
    def test_zero_tokens_seeded_reproducibility_and_top_k_1_greedy(self) -> None:
        def step_fn(_prev: int, idx: int) -> tuple[np.ndarray, np.ndarray]:
            c = np.array([0.1, 0.2, 5.0, 0.3], dtype=np.float32) if idx % 2 == 0 else np.array([4.0, 0.1, 0.2, 0.3], dtype=np.float32)
            return c, np.zeros(4, dtype=np.float32)

        assert generate_image_tokens(step_fn, num_tokens=0) == []
        assert generate_image_tokens(step_fn, num_tokens=4, temperature=1.0, top_k=1, seed=42) == [2, 0, 2, 0]

        run_a = generate_image_tokens(step_fn, num_tokens=6, temperature=1.2, top_k=3, seed=99)
        run_b = generate_image_tokens(step_fn, num_tokens=6, temperature=1.2, top_k=3, seed=99)
        assert run_a == run_b

        # top_k larger than vocab falls back to full vocab cleanly
        run_c = generate_image_tokens(step_fn, num_tokens=4, temperature=0.5, top_k=100, seed=7)
        assert len(run_c) == 4

    def test_rejects_invalid_arguments_and_corrupted_step_outputs(self) -> None:
        def ok_step(_prev: int, _idx: int) -> tuple[np.ndarray, np.ndarray]:
            return np.array([1.0, 2.0], dtype=np.float32), np.zeros(2, dtype=np.float32)

        with pytest.raises(TypeError, match="callable"):
            generate_image_tokens(None, 2)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="num_tokens"):
            generate_image_tokens(ok_step, -1)
        with pytest.raises(TypeError, match="num_tokens"):
            generate_image_tokens(ok_step, True)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="cfg_scale"):
            generate_image_tokens(ok_step, 1, cfg_scale=math.nan)
        with pytest.raises(ValueError, match="temperature"):
            generate_image_tokens(ok_step, 1, temperature=-0.1)
        with pytest.raises(ValueError, match="temperature"):
            generate_image_tokens(ok_step, 1, temperature=math.inf)
        with pytest.raises(ValueError, match="top_k"):
            generate_image_tokens(ok_step, 1, top_k=-2)
        with pytest.raises(TypeError, match="seed"):
            generate_image_tokens(ok_step, 1, seed=True)  # type: ignore[arg-type]

        with pytest.raises(ValueError, match="2-element"):
            generate_image_tokens(lambda _p, _i: np.zeros(2, dtype=np.float32), 1)  # type: ignore[arg-type, return-value]

        with pytest.raises(ValueError, match="1D non-empty"):
            generate_image_tokens(
                lambda _p, _i: (np.zeros((2, 2), dtype=np.float32), np.zeros((2, 2), dtype=np.float32)),
                1,
            )

        with pytest.raises(ValueError, match="non-finite"):
            generate_image_tokens(
                lambda _p, _i: (np.array([np.nan, 1.0], dtype=np.float32), np.zeros(2, dtype=np.float32)),
                1,
            )

        with pytest.raises(ValueError, match="overflowed"):
            generate_image_tokens(
                lambda _p, _i: (np.array([1e30, 0.0], dtype=np.float32), np.zeros(2, dtype=np.float32)),
                1,
                cfg_scale=1.0,
                temperature=1e-300,
            )
