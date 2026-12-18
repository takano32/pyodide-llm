"""T3122: Unit tests for multi-image batch formatting, variable-FPS video sampling, and mRoPE TS contract."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pytest
from engine.mmproj_vision import encode_multi_image_batch, format_multi_image_batch
from engine.video import (
    MAX_MROPE_TOKENS,
    MAX_VIDEO_FRAMES,
    build_mrope_contract,
    concat_mrope_positions,
    mrope_positions,
    sample_video_frames_by_fps,
    validate_mrope_pos_ids,
)


def _img(val: int = 0, h: int = 8, w: int = 8, c: int = 3) -> np.ndarray:
    return np.full((h, w, c), val, dtype=np.uint8)


class _FakeVision:
    def __init__(self, *, dim: int = 16, tokens_per_image: list[int] | None = None) -> None:
        self.dim = dim
        self.tokens_per_image = tokens_per_image
        self.calls = 0

    def encode(self, rgb: np.ndarray, max_size: int | None = None, **kwargs: Any) -> np.ndarray:
        idx = self.calls
        self.calls += 1
        n_tok = self.tokens_per_image[idx] if self.tokens_per_image is not None else 4
        return np.full((n_tok, self.dim), float(idx + 1), dtype=np.float32)


class TestMultiImageBatch:
    def test_format_multi_image_batch_rgb_and_rgba(self) -> None:
        batch = format_multi_image_batch(
            [_img(1, h=4, w=6, c=3), _img(2, h=8, w=4, c=4)],
            max_images=4,
            allow_rgba=True,
        )
        assert len(batch) == 2
        assert batch[0].shape == (4, 6, 3) and batch[0].dtype == np.float32
        assert batch[1].shape == (8, 4, 3) and batch[1].dtype == np.float32
        assert batch[0].flags["C_CONTIGUOUS"]
        assert batch[1].flags["C_CONTIGUOUS"]

    def test_format_multi_image_batch_rejects_invalid_inputs(self) -> None:
        with pytest.raises(TypeError, match="sequence"):
            format_multi_image_batch("not-images")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="at least one"):
            format_multi_image_batch([])
        with pytest.raises(ValueError, match="max_images"):
            format_multi_image_batch([_img()], max_images=0)
        with pytest.raises(ValueError, match="max_images"):
            format_multi_image_batch([_img()], max_images=True)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="exceeds max_images"):
            format_multi_image_batch([_img(0), _img(1), _img(2)], max_images=2)
        with pytest.raises(ValueError, match=r"images\[0\]"):
            format_multi_image_batch([_img(c=4)], allow_rgba=False)
        with pytest.raises(TypeError, match="numeric"):
            format_multi_image_batch([np.ones((4, 4, 3), dtype=bool)])
        with pytest.raises(ValueError, match=r"images\[0\]"):
            format_multi_image_batch([np.zeros((0, 4, 3), dtype=np.uint8)])
        with pytest.raises(ValueError, match="non-finite"):
            bad = np.zeros((4, 4, 3), dtype=np.float32)
            bad[0, 0, 0] = np.nan
            format_multi_image_batch([bad])

    def test_encode_multi_image_batch_offsets_progress_and_cancel(self) -> None:
        vision = _FakeVision(dim=12, tokens_per_image=[3, 5, 2])
        progress: list[tuple[int, int]] = []
        result = encode_multi_image_batch(
            vision,
            [_img(0), _img(1, c=4), _img(2)],
            max_images=4,
            on_progress=lambda done, total: progress.append((done, total)),
            should_cancel=lambda: False,
        )
        assert result["image_count"] == 3
        assert result["projection_dim"] == 12
        assert result["token_counts"] == [3, 5, 2]
        assert result["offsets"] == [0, 3, 8]
        assert result["embeddings"].shape == (10, 12)
        assert result["embeddings"].dtype == np.float32
        assert progress == [(1, 3), (2, 3), (3, 3)]
        assert float(result["embeddings"][0, 0]) == 1.0
        assert float(result["embeddings"][3, 0]) == 2.0
        assert float(result["embeddings"][8, 0]) == 3.0

        # Mid-batch cancellation
        seen = 0

        def cancel_second() -> bool:
            nonlocal seen
            seen += 1
            return seen >= 3  # pre-check, img 0, img 1

        with pytest.raises(InterruptedError, match="cancelled"):
            encode_multi_image_batch(_FakeVision(), [_img(0), _img(1)], should_cancel=cancel_second)

    def test_encode_multi_image_batch_rejects_bad_vision_and_outputs(self) -> None:
        with pytest.raises(TypeError, match="encode"):
            encode_multi_image_batch(object(), [_img()])
        with pytest.raises(ValueError, match="max_size"):
            encode_multi_image_batch(_FakeVision(), [_img()], max_size=0)
        with pytest.raises(TypeError, match="on_progress"):
            encode_multi_image_batch(_FakeVision(), [_img()], on_progress=123)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="should_cancel"):
            encode_multi_image_batch(_FakeVision(), [_img()], should_cancel=123)  # type: ignore[arg-type]

        class _MismatchDimVision:
            def __init__(self) -> None:
                self.n = 0

            def encode(self, rgb: np.ndarray, max_size: int | None = None) -> np.ndarray:
                self.n += 1
                return np.ones((2, 8 if self.n == 1 else 16), dtype=np.float32)

        with pytest.raises(ValueError, match="Inconsistent projection_dim"):
            encode_multi_image_batch(_MismatchDimVision(), [_img(0), _img(1)])

        class _NanVision:
            def encode(self, rgb: np.ndarray, max_size: int | None = None) -> np.ndarray:
                arr = np.ones((2, 8), dtype=np.float32)
                arr[0, 0] = np.inf
                return arr

        with pytest.raises(ValueError, match="non-finite"):
            encode_multi_image_batch(_NanVision(), [_img(0)])


class TestVariableFpsSampling:
    def test_variable_fps_downsampling_and_max_frames_cap(self) -> None:
        # 31 frames at 30 fps = 1.0s duration; at target_fps=5 -> ~6 frames
        frames = [_img(i) for i in range(31)]
        sampled_5fps = sample_video_frames_by_fps(
            frames, source_fps=30.0, target_fps=5.0, max_frames=16, pad_even=True
        )
        assert len(sampled_5fps) == 6
        assert int(sampled_5fps[0][0, 0, 0]) == 0
        assert int(sampled_5fps[-1][0, 0, 0]) == 30

        # Cap kicks in when target_fps requests more than max_frames
        capped = sample_video_frames_by_fps(
            frames, source_fps=30.0, target_fps=30.0, max_frames=6, pad_even=False
        )
        assert len(capped) == 6
        assert int(capped[0][0, 0, 0]) == 0
        assert int(capped[-1][0, 0, 0]) == 30

        # pad_even=False preserves odd count within cap
        odd_unpadded = sample_video_frames_by_fps(
            frames, source_fps=30.0, target_fps=4.0, max_frames=5, pad_even=False
        )
        assert len(odd_unpadded) == 5

        # Single frame pads to 2 when pad_even=True, stays 1 when pad_even=False
        single_even = sample_video_frames_by_fps([_img(9)], source_fps=24.0, target_fps=2.0, pad_even=True)
        assert len(single_even) == 2
        single_raw = sample_video_frames_by_fps([_img(9)], source_fps=24.0, target_fps=2.0, pad_even=False)
        assert len(single_raw) == 1

    def test_variable_fps_rejects_invalid_params(self) -> None:
        ok = [_img(0), _img(1)]
        with pytest.raises(TypeError, match="sequence"):
            sample_video_frames_by_fps("bad", source_fps=30.0, target_fps=2.0)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="at least one"):
            sample_video_frames_by_fps([], source_fps=30.0, target_fps=2.0)
        with pytest.raises(ValueError, match="source_fps"):
            sample_video_frames_by_fps(ok, source_fps=0.0, target_fps=2.0)
        with pytest.raises(ValueError, match="target_fps"):
            sample_video_frames_by_fps(ok, source_fps=30.0, target_fps=float("nan"))
        with pytest.raises(TypeError, match="source_fps"):
            sample_video_frames_by_fps(ok, source_fps=True, target_fps=2.0)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="max_frames"):
            sample_video_frames_by_fps(ok, source_fps=30.0, target_fps=2.0, max_frames=MAX_VIDEO_FRAMES + 1)
        with pytest.raises(TypeError, match="pad_even"):
            sample_video_frames_by_fps(ok, source_fps=30.0, target_fps=2.0, pad_even=1)  # type: ignore[arg-type]


class TestMRoPEValidationAndContract:
    def test_validate_concat_and_build_contract_shapes_and_monotonicity(self) -> None:
        seg1 = mrope_positions(2, 4, 4, merge_size=2, start_pos=0)  # 8 tokens, max=3
        seg2 = mrope_positions(1, 4, 6, merge_size=2, start_pos=0)  # 6 tokens
        valid1 = validate_mrope_pos_ids(seg1, expected_tokens=8)
        assert valid1.shape == (3, 8) and valid1.dtype == np.int64
        assert np.all(np.diff(valid1[0]) >= 0)

        combined = concat_mrope_positions([seg1, seg2], start_pos=10)
        assert combined.shape == (3, 14) and combined.dtype == np.int64
        assert int(combined[0, 0]) == 10
        assert int(combined[0, 8]) == int(combined[:, :8].max()) + 1
        assert np.all(np.diff(combined[0]) >= 0)

        contract = build_mrope_contract(combined, expected_tokens=14, start_pos=2)
        assert contract["schema_version"] == 1
        assert contract["shape"] == [3, 14]
        assert contract["dtype"] == "int64"
        assert contract["num_tokens"] == 14
        assert contract["start_pos"] == 12
        assert contract["max_pos"] == int(combined.max()) + 2
        assert len(contract["t"]) == 14
        assert len(contract["h"]) == 14
        assert len(contract["w"]) == 14
        assert all(contract["t"][i] <= contract["t"][i + 1] for i in range(13))
        # Must round-trip cleanly as strict JSON for TS consumption
        encoded = json.dumps(contract)
        assert json.loads(encoded)["shape"] == [3, 14]

    def test_mrope_validators_reject_invalid_inputs(self, monkeypatch: pytest.MonkeyPatch) -> None:
        with pytest.raises(TypeError, match="integer dtype"):
            validate_mrope_pos_ids(np.zeros((3, 4), dtype=np.float32))
        with pytest.raises(TypeError, match="integer dtype"):
            validate_mrope_pos_ids(np.zeros((3, 4), dtype=bool))
        with pytest.raises(ValueError, match=r"shape \(3, N\)"):
            validate_mrope_pos_ids(np.zeros((2, 4), dtype=np.int64))
        with pytest.raises(ValueError, match=r"shape \(3, N\)"):
            validate_mrope_pos_ids(np.zeros((3, 0), dtype=np.int64))
        with pytest.raises(ValueError, match="expected_tokens"):
            validate_mrope_pos_ids(np.zeros((3, 4), dtype=np.int64), expected_tokens=5)
        with pytest.raises(ValueError, match=">= 0"):
            bad_neg = np.array([[0, -1], [0, 0], [0, 0]], dtype=np.int64)
            validate_mrope_pos_ids(bad_neg)
        with pytest.raises(ValueError, match="non-decreasing"):
            bad_t = np.array([[2, 1], [0, 0], [0, 0]], dtype=np.int64)
            validate_mrope_pos_ids(bad_t, require_monotonic_t=True)

        with pytest.raises(ValueError, match="at least one"):
            concat_mrope_positions([])
        with pytest.raises(TypeError, match="sequence"):
            concat_mrope_positions("bad")  # type: ignore[arg-type]

        import engine.video as video_mod

        monkeypatch.setattr(video_mod, "MAX_MROPE_TOKENS", 6)
        assert MAX_MROPE_TOKENS > 6
        with pytest.raises(ValueError, match="MAX_MROPE_TOKENS"):
            concat_mrope_positions([np.zeros((3, 4), dtype=np.int64), np.zeros((3, 4), dtype=np.int64)])
        with pytest.raises(ValueError, match="start_pos"):
            build_mrope_contract(np.zeros((3, 2), dtype=np.int64), start_pos=-1)
