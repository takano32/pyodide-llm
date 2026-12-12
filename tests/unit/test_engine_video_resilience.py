"""Resilience, boundary, and abnormal-input unit tests for src/python/engine/video.py (T1684)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from engine import video as mod
from engine.video import (
    MAX_MROPE_TOKENS,
    MAX_VIDEO_FRAMES,
    encode_video,
    mrope_positions,
    sample_video_frames,
)


def _rgb_frame(val: int = 0, h: int = 4, w: int = 4, c: int = 3) -> np.ndarray:
    return np.full((h, w, c), val, dtype=np.uint8)


class _ValidVision:
    merge_size = 2

    def __init__(self, *, gh: int = 4, gw: int = 4, dim: int = 8, accept_cancel: bool = False) -> None:
        self._gh = gh
        self._gw = gw
        self._dim = dim
        self._accept_cancel = accept_cancel
        self.encode_calls = 0

    def preprocess(self, img: np.ndarray, max_size: int | None = None) -> tuple[np.ndarray, int, int]:
        return img, self._gh, self._gw

    def encode(self, img: np.ndarray, max_size: int | None = None, **kwargs: Any) -> np.ndarray:
        if not self._accept_cancel and "should_cancel" in kwargs:
            raise TypeError("unexpected keyword argument 'should_cancel'")
        self.encode_calls += 1
        n_tok = (self._gh // self.merge_size) * (self._gw // self.merge_size)
        return np.full((n_tok, self._dim), float(self.encode_calls), dtype=np.float32)


class TestPublicAPIContract:
    def test_dunder_all_exports_resolve_without_private_leaks(self) -> None:
        assert isinstance(mod.__all__, list)
        assert len(mod.__all__) == len(set(mod.__all__))
        for name in mod.__all__:
            assert not name.startswith("_")
            assert hasattr(mod, name)
        assert MAX_VIDEO_FRAMES >= 8
        assert MAX_MROPE_TOKENS >= 1024


class TestSampleVideoFramesResilience:
    def test_single_odd_even_rgba_and_subsampling_boundaries(self) -> None:
        # Single frame pads to 2
        single = sample_video_frames([_rgb_frame(7)], max_frames=8)
        assert len(single) == 2
        np.testing.assert_array_equal(single[0], single[1])

        # RGBA 4-channel and float32 finite frames accepted
        rgba = sample_video_frames([_rgb_frame(1, c=4), _rgb_frame(2, c=4)], max_frames=4)
        assert len(rgba) == 2 and rgba[0].shape == (4, 4, 4)

        f32 = sample_video_frames([np.ones((4, 4, 3), dtype=np.float32)], max_frames=2)
        assert len(f32) == 2

        # Odd max_frames subsamples then pads to even
        many = [_rgb_frame(i) for i in range(10)]
        sub_odd = sample_video_frames(many, max_frames=3)
        assert len(sub_odd) == 4
        assert int(sub_odd[0][0, 0, 0]) == 0
        assert int(sub_odd[2][0, 0, 0]) == 9
        assert int(sub_odd[3][0, 0, 0]) == 9

    def test_rejects_empty_non_sequence_bad_max_frames_and_corrupted_frames(self) -> None:
        with pytest.raises(ValueError, match="at least one"):
            sample_video_frames([])
        with pytest.raises(TypeError, match="frames must be a sequence"):
            sample_video_frames(None)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="frames must be a sequence"):
            sample_video_frames("frames")  # type: ignore[arg-type]

        ok = [_rgb_frame(0)]
        with pytest.raises(ValueError, match="max_frames"):
            sample_video_frames(ok, max_frames=0)
        with pytest.raises(ValueError, match="max_frames"):
            sample_video_frames(ok, max_frames=-2)
        with pytest.raises(ValueError, match="max_frames"):
            sample_video_frames(ok, max_frames=MAX_VIDEO_FRAMES + 1)
        with pytest.raises(TypeError, match="max_frames"):
            sample_video_frames(ok, max_frames=True)

        # Corrupted frames: wrong ndim, wrong channel count, zero spatial dim, bool dtype, NaN/Inf
        with pytest.raises(ValueError, match=r"frames\[0\]"):
            sample_video_frames([np.zeros((4, 4), dtype=np.uint8)])
        with pytest.raises(ValueError, match=r"frames\[0\]"):
            sample_video_frames([np.zeros((4, 4, 1), dtype=np.uint8)])
        with pytest.raises(ValueError, match=r"frames\[0\]"):
            sample_video_frames([np.zeros((0, 4, 3), dtype=np.uint8)])
        with pytest.raises(TypeError, match="numeric array"):
            sample_video_frames([np.ones((4, 4, 3), dtype=bool)])
        with pytest.raises(ValueError, match="non-finite"):
            bad = np.zeros((4, 4, 3), dtype=np.float32)
            bad[0, 0, 0] = np.nan
            sample_video_frames([bad])
        with pytest.raises(ValueError, match="non-finite"):
            bad_inf = np.zeros((4, 4, 3), dtype=np.float32)
            bad_inf[0, 0, 0] = np.inf
            sample_video_frames([bad_inf])


class TestMRoPEPositionsResilience:
    def test_minimal_and_non_square_grids_exact_values(self) -> None:
        p1 = mrope_positions(1, 1, 1, merge_size=1, start_pos=0)
        assert p1.shape == (3, 1) and p1.dtype == np.int64
        np.testing.assert_array_equal(p1, np.array([[0], [0], [0]], dtype=np.int64))

        p2 = mrope_positions(2, 6, 4, merge_size=2, start_pos=5)
        # mh=3, mw=2 -> 6 tokens per t -> 12 total
        assert p2.shape == (3, 12) and p2.dtype == np.int64
        assert list(p2[0]) == [5] * 6 + [6] * 6
        assert list(p2[1]) == [5, 5, 6, 6, 7, 7] * 2
        assert list(p2[2]) == [5, 6] * 6

    def test_rejects_invalid_bounds_non_divisible_and_memory_ceiling(self, monkeypatch: pytest.MonkeyPatch) -> None:
        with pytest.raises(ValueError, match="grid_t"):
            mrope_positions(0, 4, 4)
        with pytest.raises(ValueError, match="grid_h"):
            mrope_positions(1, 0, 4)
        with pytest.raises(ValueError, match="grid_w"):
            mrope_positions(1, 4, -2)
        with pytest.raises(ValueError, match="merge_size"):
            mrope_positions(1, 4, 4, merge_size=0)
        with pytest.raises(ValueError, match="start_pos"):
            mrope_positions(1, 4, 4, start_pos=-1)
        with pytest.raises(TypeError, match="grid_t"):
            mrope_positions(True, 4, 4)
        with pytest.raises(ValueError, match="divisible"):
            mrope_positions(1, 5, 4, merge_size=2)
        with pytest.raises(ValueError, match="divisible"):
            mrope_positions(1, 4, 1, merge_size=2)

        monkeypatch.setattr(mod, "MAX_MROPE_TOKENS", 8)
        assert mrope_positions(2, 4, 4, merge_size=2).shape == (3, 8)
        with pytest.raises(ValueError, match="MAX_MROPE_TOKENS"):
            mrope_positions(3, 4, 4, merge_size=2)


class TestEncodeVideoResilience:
    def test_encode_video_cancel_mid_loop_and_accept_cancel_signature(self) -> None:
        frames = [_rgb_frame(i) for i in range(4)]

        # Vision tower accepting should_cancel keyword directly
        v_direct = _ValidVision(accept_cancel=True)
        embs, pos = encode_video(v_direct, frames, should_cancel=lambda: False)
        assert embs.shape == (8, 8)
        assert pos.shape == (3, 8)
        assert v_direct.encode_calls == 2

        # Mid-loop cancellation after first pair
        calls = 0

        def cancel_on_second_pair() -> bool:
            nonlocal calls
            calls += 1
            return calls >= 3  # 1: pre-check, 2: pair 0, 3: pair 1

        v_mid = _ValidVision()
        with pytest.raises(InterruptedError, match="cancelled"):
            encode_video(v_mid, frames, should_cancel=cancel_on_second_pair)
        assert v_mid.encode_calls == 1

    def test_rejects_bad_vision_callbacks_mismatched_frames_and_corrupted_outputs(self) -> None:
        frames = [_rgb_frame(0), _rgb_frame(1)]

        with pytest.raises(TypeError, match="preprocess"):
            encode_video(object(), frames)

        class _BadMergeVision(_ValidVision):
            merge_size = 0

        with pytest.raises(ValueError, match="merge_size"):
            encode_video(_BadMergeVision(), frames)

        v = _ValidVision()
        with pytest.raises(ValueError, match="max_size"):
            encode_video(v, frames, max_size=0)
        with pytest.raises(TypeError, match="on_progress"):
            encode_video(v, frames, on_progress=123)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="should_cancel"):
            encode_video(v, frames, should_cancel=123)  # type: ignore[arg-type]

        # Mismatched frame shapes in a pair
        with pytest.raises(ValueError, match="shape mismatch"):
            encode_video(v, [_rgb_frame(0, h=4, w=4), _rgb_frame(1, h=6, w=4)])

        # Inconsistent spatial grid across pairs
        class _DriftingGridVision(_ValidVision):
            def __init__(self) -> None:
                super().__init__()
                self._n = 0

            def preprocess(self, img: np.ndarray, max_size: int | None = None) -> tuple[np.ndarray, int, int]:
                self._n += 1
                return img, 4 if self._n == 1 else 6, 4

        with pytest.raises(ValueError, match="Inconsistent spatial grid"):
            encode_video(_DriftingGridVision(), [_rgb_frame(i) for i in range(4)])

        # Non-finite embeddings from vision.encode()
        class _NanVision(_ValidVision):
            def encode(self, img: np.ndarray, max_size: int | None = None, **kwargs: Any) -> np.ndarray:
                arr = np.ones((4, 8), dtype=np.float32)
                arr[0, 0] = np.nan
                return arr

        with pytest.raises(ValueError, match="non-finite embeddings"):
            encode_video(_NanVision(), frames)

        # Token count mismatch between vision.encode() and mrope_positions()
        class _WrongCountVision(_ValidVision):
            def encode(self, img: np.ndarray, max_size: int | None = None, **kwargs: Any) -> np.ndarray:
                return np.ones((3, 8), dtype=np.float32)  # expects 4 tokens for 4x4 / merge=2

        with pytest.raises(ValueError, match="does not match mRoPE positions"):
            encode_video(_WrongCountVision(), frames)
