"""Unit tests for pure-NumPy VLM dynamic image tiling (T3105)."""

from __future__ import annotations

import numpy as np
import pytest
from engine.image_tiling import (
    DEFAULT_LLAVA_NEXT_GRIDS,
    TiledImage,
    bilinear_resize,
    gemma3_pan_and_scan_grid,
    internvl_best_grid,
    llava_next_best_grid,
    phi4_multimodal_hd_grid,
    qwen2_vl_smart_resize,
    smart_resize_qwen2_vl,
    tile_gemma3_pan_and_scan,
    tile_image_for_projector,
    tile_internvl,
    tile_llava_next,
    tile_phi4_multimodal,
)


def _gradient_image(h: int, w: int, c: int = 3) -> np.ndarray:
    """Create a deterministic float32 gradient image of shape (h, w, c)."""
    y = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
    x = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :, None]
    ch = np.arange(c, dtype=np.float32)[None, None, :] * 0.1
    return np.broadcast_to(0.5 * x + 0.5 * y + ch, (h, w, c)).copy()


class TestBilinearResize:
    def test_identity_returns_float32_same_values(self) -> None:
        img = np.arange(2 * 3 * 3, dtype=np.uint8).reshape(2, 3, 3)
        out = bilinear_resize(img, 2, 3)
        assert out.shape == (2, 3, 3)
        assert out.dtype == np.float32
        np.testing.assert_allclose(out, img.astype(np.float32))

    def test_constant_image_preserved(self) -> None:
        img = np.full((5, 7, 3), 0.75, dtype=np.float32)
        out = bilinear_resize(img, 12, 9)
        assert out.shape == (12, 9, 3)
        assert out.dtype == np.float32
        np.testing.assert_allclose(out, 0.75, atol=1e-6)

    def test_upsample_midpoint_accuracy(self) -> None:
        img = np.array([[[0.0], [1.0]], [[0.0], [1.0]]], dtype=np.float32)
        out = bilinear_resize(img, 3, 3)
        assert out.shape == (3, 3, 1)
        np.testing.assert_allclose(out[:, 0, 0], 0.0, atol=1e-6)
        np.testing.assert_allclose(out[:, 1, 0], 0.5, atol=1e-6)
        np.testing.assert_allclose(out[:, 2, 0], 1.0, atol=1e-6)

    def test_downsample_to_1x1(self) -> None:
        img = _gradient_image(4, 6, 3)
        out = bilinear_resize(img, 1, 1)
        assert out.shape == (1, 1, 3)
        assert out.dtype == np.float32
        np.testing.assert_allclose(out[0, 0], img[0, 0], atol=1e-6)

    @pytest.mark.parametrize(
        "bad_img",
        [
            np.zeros((4, 4), dtype=np.float32),
            np.zeros((1, 4, 4, 3), dtype=np.float32),
            np.zeros((0, 4, 3), dtype=np.float32),
            np.zeros((4, 4, 0), dtype=np.float32),
        ],
    )
    def test_invalid_image_shapes(self, bad_img: np.ndarray) -> None:
        with pytest.raises(ValueError):
            bilinear_resize(bad_img, 4, 4)

    def test_invalid_dtype_and_non_finite(self) -> None:
        with pytest.raises(TypeError):
            bilinear_resize(np.zeros((2, 2, 3), dtype=bool), 4, 4)
        nan_img = np.zeros((2, 2, 3), dtype=np.float32)
        nan_img[0, 0, 0] = np.nan
        with pytest.raises(ValueError, match="non-finite"):
            bilinear_resize(nan_img, 4, 4)

    @pytest.mark.parametrize("bad_size", [0, -1])
    def test_invalid_target_size_value(self, bad_size: int) -> None:
        img = _gradient_image(4, 4)
        with pytest.raises(ValueError):
            bilinear_resize(img, bad_size, 4)
        with pytest.raises(ValueError):
            bilinear_resize(img, 4, bad_size)

    def test_invalid_target_size_type(self) -> None:
        img = _gradient_image(4, 4)
        with pytest.raises(TypeError):
            bilinear_resize(img, True, 4)
        with pytest.raises(TypeError):
            bilinear_resize(img, 4, 4.5)  # type: ignore[arg-type]


class TestInternVLTiling:
    def test_grid_selection_aspect_ratios(self) -> None:
        assert internvl_best_grid(448, 448, min_num=1, max_num=12, tile_size=448) == (1, 1)
        assert internvl_best_grid(800, 800, min_num=1, max_num=12, tile_size=448) == (2, 2)
        assert internvl_best_grid(1000, 1000, min_num=1, max_num=12, tile_size=448) == (3, 3)
        assert internvl_best_grid(448, 896, min_num=1, max_num=12, tile_size=448) == (1, 2)
        assert internvl_best_grid(896, 448, min_num=1, max_num=12, tile_size=448) == (2, 1)
        gh, gw = internvl_best_grid(100, 4000, min_num=1, max_num=12, tile_size=448)
        assert gh == 1
        assert gw == 12
        assert 1 <= gh * gw <= 12

    def test_tile_shapes_and_thumbnail_flag(self) -> None:
        img = _gradient_image(40, 80, 3)
        res_thumb = tile_internvl(img, tile_size=16, min_num=1, max_num=6, use_thumbnail=True)
        assert isinstance(res_thumb, TiledImage)
        gh, gw = res_thumb.grid
        assert (gh, gw) == (1, 2)
        assert res_thumb.has_global is True
        assert res_thumb.tiles.shape == (gh * gw + 1, 16, 16, 3)
        assert res_thumb.tiles.dtype == np.float32
        np.testing.assert_allclose(res_thumb.tiles[-1], bilinear_resize(img, 16, 16), atol=1e-6)

        res_no_thumb = tile_internvl(img, tile_size=16, min_num=1, max_num=6, use_thumbnail=False)
        assert res_no_thumb.has_global is False
        assert res_no_thumb.tiles.shape == (gh * gw, 16, 16, 3)

    def test_single_tile_skips_thumbnail(self) -> None:
        img = _gradient_image(16, 16, 3)
        res = tile_internvl(img, tile_size=16, min_num=1, max_num=12, use_thumbnail=True)
        assert res.grid == (1, 1)
        assert res.has_global is False
        assert res.tiles.shape == (1, 16, 16, 3)

    def test_invalid_inputs(self) -> None:
        with pytest.raises(ValueError):
            internvl_best_grid(0, 100)
        with pytest.raises(ValueError):
            internvl_best_grid(100, 100, min_num=4, max_num=2)
        with pytest.raises(TypeError):
            tile_internvl(_gradient_image(16, 16), use_thumbnail=1)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            tile_internvl(np.zeros((16, 16, 5), dtype=np.float32), tile_size=8)


class TestLlavaNextTiling:
    def test_grid_selection_aspect_ratios(self) -> None:
        assert llava_next_best_grid(336, 672, tile_size=336) == (1, 2)
        assert llava_next_best_grid(672, 336, tile_size=336) == (2, 1)
        assert llava_next_best_grid(672, 672, tile_size=336) == (2, 2)
        assert llava_next_best_grid(336, 1008, tile_size=336) == (1, 3)
        assert llava_next_best_grid(1008, 336, tile_size=336) == (3, 1)
        # Extreme aspect ratio still selects a valid candidate from DEFAULT_LLAVA_NEXT_GRIDS.
        extreme = llava_next_best_grid(100, 5000, tile_size=336)
        assert extreme in DEFAULT_LLAVA_NEXT_GRIDS
        assert extreme == (1, 3)

    def test_tile_shapes_base_tile_and_padding(self) -> None:
        img = np.ones((20, 80, 3), dtype=np.float32)
        res = tile_llava_next(
            img,
            tile_size=16,
            candidate_grids=((1, 2), (2, 1), (2, 2)),
            include_base=True,
            pad_value=-1.0,
        )
        gh, gw = res.grid
        assert (gh, gw) == (1, 2)
        assert res.has_global is True
        assert res.tiles.shape == (1 + gh * gw, 16, 16, 3)
        np.testing.assert_allclose(res.tiles[0], 1.0, atol=1e-6)
        # Aspect ratio 4:1 inside 2:1 canvas leaves padded bands with pad_value=-1.0.
        assert float(res.tiles[1, 0, 0, 0]) == pytest.approx(-1.0)

        res_no_base = tile_llava_next(img, tile_size=16, candidate_grids=((1, 2),), include_base=False)
        assert res_no_base.has_global is False
        assert res_no_base.tiles.shape == (2, 16, 16, 3)

    def test_invalid_inputs(self) -> None:
        with pytest.raises(ValueError, match="non-empty"):
            llava_next_best_grid(100, 100, candidate_grids=())
        with pytest.raises(TypeError):
            llava_next_best_grid(100, 100, candidate_grids="12")  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            llava_next_best_grid(100, 100, candidate_grids=((1, 2, 3),))  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            tile_llava_next(_gradient_image(16, 16), tile_size=8, pad_value=float("nan"))


class TestGemma3PanAndScan:
    def test_grid_selection_aspect_ratios(self) -> None:
        assert gemma3_pan_and_scan_grid(896, 896) == (1, 1)
        assert gemma3_pan_and_scan_grid(512, 1024, min_crop_size=256, max_num_crops=4) == (1, 2)
        assert gemma3_pan_and_scan_grid(1024, 512, min_crop_size=256, max_num_crops=4) == (2, 1)
        assert gemma3_pan_and_scan_grid(256, 4096, min_crop_size=256, max_num_crops=4) == (1, 4)
        assert gemma3_pan_and_scan_grid(4096, 256, min_crop_size=256, max_num_crops=4) == (4, 1)
        # Small image below min_crop_size stays uncropped.
        assert gemma3_pan_and_scan_grid(64, 200, min_crop_size=256, max_num_crops=4) == (1, 1)
        # max_num_crops=1 disables cropping.
        assert gemma3_pan_and_scan_grid(512, 2048, min_crop_size=256, max_num_crops=1) == (1, 1)

    def test_tile_shapes_global_and_crop_order(self) -> None:
        # Left half = 0.0, right half = 1.0
        img = np.zeros((32, 64, 3), dtype=np.float32)
        img[:, 32:, :] = 1.0
        res = tile_gemma3_pan_and_scan(
            img,
            tile_size=16,
            min_crop_size=16,
            max_num_crops=4,
            include_global=True,
        )
        assert res.grid == (1, 2)
        assert res.has_global is True
        assert res.tiles.shape == (3, 16, 16, 3)
        np.testing.assert_allclose(res.tiles[1], 0.0, atol=1e-6)
        np.testing.assert_allclose(res.tiles[2], 1.0, atol=1e-6)

        res_no_global = tile_gemma3_pan_and_scan(
            img,
            tile_size=16,
            min_crop_size=16,
            max_num_crops=4,
            include_global=False,
        )
        assert res_no_global.has_global is False
        assert res_no_global.tiles.shape == (2, 16, 16, 3)

    def test_square_image_single_tile(self) -> None:
        img = _gradient_image(64, 64, 4)
        res = tile_gemma3_pan_and_scan(img, tile_size=16, min_crop_size=16, include_global=True)
        assert res.grid == (1, 1)
        assert res.has_global is True
        assert res.tiles.shape == (1, 16, 16, 4)

    def test_invalid_inputs(self) -> None:
        with pytest.raises(ValueError):
            gemma3_pan_and_scan_grid(100, 200, min_ratio_to_crop=0.5)
        with pytest.raises(ValueError):
            gemma3_pan_and_scan_grid(100, 200, max_num_crops=0)
        with pytest.raises(TypeError):
            tile_gemma3_pan_and_scan(_gradient_image(32, 32), include_global="yes")  # type: ignore[arg-type]


class TestPhi4MultimodalHDTransform:
    def test_grid_selection_aspect_ratios(self) -> None:
        assert phi4_multimodal_hd_grid(448, 448, dynamic_hd=36) == (6, 6)
        gh_l, gw_l = phi4_multimodal_hd_grid(448, 1344, dynamic_hd=36)
        assert gw_l > gh_l
        assert gh_l * gw_l <= 36

        gh_p, gw_p = phi4_multimodal_hd_grid(1344, 448, dynamic_hd=36)
        assert gh_p > gw_p
        assert (gh_p, gw_p) == (gw_l, gh_l)

        # Extreme aspect ratio caps along the long axis.
        gh_e, gw_e = phi4_multimodal_hd_grid(100, 10000, dynamic_hd=12)
        assert (gh_e, gw_e) == (1, 12)
        gh_ep, gw_ep = phi4_multimodal_hd_grid(10000, 100, dynamic_hd=12)
        assert (gh_ep, gw_ep) == (12, 1)

    def test_tile_shapes_global_and_padding(self) -> None:
        img = _gradient_image(30, 90, 3)
        res = tile_phi4_multimodal(img, tile_size=16, dynamic_hd=4, include_global=True, pad_value=0.0)
        gh, gw = res.grid
        assert gh * gw <= 4
        assert gw > gh
        assert res.has_global is True
        assert res.tiles.shape == (1 + gh * gw, 16, 16, 3)
        assert res.tiles.dtype == np.float32
        np.testing.assert_allclose(res.tiles[0], bilinear_resize(img, 16, 16), atol=1e-6)

        res_no_global = tile_phi4_multimodal(img, tile_size=16, dynamic_hd=4, include_global=False)
        assert res_no_global.has_global is False
        assert res_no_global.tiles.shape == (gh * gw, 16, 16, 3)

    def test_invalid_inputs(self) -> None:
        with pytest.raises(ValueError):
            phi4_multimodal_hd_grid(448, 448, dynamic_hd=0)
        with pytest.raises(TypeError):
            phi4_multimodal_hd_grid(448, 448, tile_size=True)
        with pytest.raises(ValueError):
            tile_phi4_multimodal(np.zeros((32, 32), dtype=np.float32), tile_size=16)


class TestQwen2VLSmartResize:
    def test_exact_multiple_within_bounds_unchanged(self) -> None:
        assert qwen2_vl_smart_resize(280, 560, factor=28, min_pixels=56 * 56, max_pixels=1000 * 28 * 28) == (280, 560)

    def test_downscales_above_max_pixels(self) -> None:
        h, w = qwen2_vl_smart_resize(2000, 1000, factor=28, min_pixels=28 * 28, max_pixels=256 * 28 * 28)
        assert h % 28 == 0 and w % 28 == 0
        assert h * w <= 256 * 28 * 28
        assert h > w

    def test_upscales_below_min_pixels(self) -> None:
        h, w = qwen2_vl_smart_resize(20, 40, factor=28, min_pixels=16 * 28 * 28, max_pixels=256 * 28 * 28)
        assert h % 28 == 0 and w % 28 == 0
        assert h * w >= 16 * 28 * 28
        assert w >= h

    def test_smart_resize_image_output_shape_and_dtype(self) -> None:
        img = _gradient_image(64, 32, 3)
        out = smart_resize_qwen2_vl(img, factor=8, min_pixels=8 * 8, max_pixels=32 * 32)
        assert out.shape == (40, 24, 3) or (out.shape[0] % 8 == 0 and out.shape[1] % 8 == 0 and out.shape[0] * out.shape[1] <= 32 * 32)
        assert out.dtype == np.float32
        assert np.all(np.isfinite(out))

    def test_rejects_extreme_aspect_ratio_and_bad_bounds(self) -> None:
        with pytest.raises(ValueError, match="max_ratio"):
            qwen2_vl_smart_resize(10, 5000, factor=28, max_ratio=200.0)
        with pytest.raises(ValueError):
            qwen2_vl_smart_resize(100, 100, factor=28, min_pixels=1000, max_pixels=500)


class TestTileImageForProjector:
    @pytest.mark.parametrize(
        ("strategy", "img_shape", "tile_size"),
        [
            ("internvl", (32, 64, 3), 16),
            ("llava_next", (32, 64, 3), 16),
            ("mlp", (32, 64, 3), 16),
            ("gemma3", (32, 96, 3), 16),
            ("gemma4", (32, 96, 3), 16),
            ("phi4", (32, 64, 3), 16),
            ("phi4_multimodal", (32, 64, 3), 16),
        ],
    )
    def test_dispatches_all_supported_strategies(
        self, strategy: str, img_shape: tuple[int, int, int], tile_size: int
    ) -> None:
        img = _gradient_image(*img_shape)
        res = tile_image_for_projector(img, strategy, tile_size=tile_size)
        assert isinstance(res, TiledImage)
        assert res.tiles.ndim == 4
        assert res.tiles.shape[1:] == (tile_size, tile_size, 3)
        assert res.tiles.dtype == np.float32

    def test_rejects_unknown_strategy(self) -> None:
        with pytest.raises(ValueError, match="Unsupported tiling strategy"):
            tile_image_for_projector(_gradient_image(16, 16, 3), "unknown_strategy", tile_size=16)
