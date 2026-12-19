"""T324: Video frame sampling and 3D multimodal RoPE (mRoPE) positions for Clef-Flash / Qwen3-VL."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, Final, cast

import numpy as np
from numpy.typing import NDArray

MAX_VIDEO_FRAMES: Final[int] = 256
MAX_MROPE_TOKENS: Final[int] = 1_048_576

__all__ = [
    "MAX_MROPE_TOKENS",
    "MAX_VIDEO_FRAMES",
    "build_mrope_contract",
    "concat_mrope_positions",
    "encode_video",
    "mrope_positions",
    "sample_video_frames",
    "sample_video_frames_by_fps",
    "validate_mrope_pos_ids",
]


def _require_int(
    value: Any,
    name: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be int, got {type(value).__name__}")
    if min_value is not None and value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value}")
    if max_value is not None and value > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {value}")
    return value


def _validate_frame(frame: Any, index: int) -> NDArray[Any]:
    arr = np.asarray(frame)
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.number):
        raise TypeError(f"frames[{index}] must be a numeric array, got dtype {arr.dtype}")
    if arr.ndim != 3 or arr.shape[0] <= 0 or arr.shape[1] <= 0 or arr.shape[2] not in (3, 4):
        raise ValueError(
            f"frames[{index}] must have shape (H, W, 3|4) with positive H, W; got {arr.shape}"
        )
    if np.issubdtype(arr.dtype, np.floating) and not np.all(np.isfinite(arr)):
        raise ValueError(f"frames[{index}] contains non-finite values (NaN or Inf)")
    return arr


def sample_video_frames(frames: Sequence[NDArray[Any]], max_frames: int = 8) -> list[NDArray[Any]]:
    """Uniformly sample up to max_frames RGB/RGBA frames, padding to an even count for temporal_patch_size=2."""
    raw_frames: object = cast(object, frames)
    if isinstance(raw_frames, (str, bytes, bytearray)) or not isinstance(raw_frames, Sequence):
        raise TypeError(f"frames must be a sequence of image arrays, got {type(frames).__name__}")
    if not frames:
        raise ValueError("Expected at least one video frame")
    limit = _require_int(max_frames, "max_frames", min_value=1, max_value=MAX_VIDEO_FRAMES)

    validated = [_validate_frame(frame, idx) for idx, frame in enumerate(frames)]
    if len(validated) > limit:
        indices = np.linspace(0, len(validated) - 1, limit, dtype=np.int64)
        sampled = [validated[int(i)] for i in indices]
    else:
        sampled = validated
    if len(sampled) % 2 == 1:
        sampled.append(sampled[-1])
    return sampled


def mrope_positions(
    grid_t: int,
    grid_h: int,
    grid_w: int,
    *,
    merge_size: int = 2,
    start_pos: int = 0,
) -> NDArray[Any]:
    """Compute 3D mRoPE position IDs of shape (3, num_merged_tokens) for (temporal, height, width) axes.

    For text-only tokens, all 3 axes share the same 1D position ID; for vision/video tokens,
    each merged spatial-temporal token carries its (t, h, w) grid coordinate shifted by start_pos.
    """
    gt = _require_int(grid_t, "grid_t", min_value=1)
    gh = _require_int(grid_h, "grid_h", min_value=1)
    gw = _require_int(grid_w, "grid_w", min_value=1)
    ms = _require_int(merge_size, "merge_size", min_value=1)
    sp = _require_int(start_pos, "start_pos", min_value=0)

    if gh % ms != 0 or gw % ms != 0:
        raise ValueError(
            f"grid_h ({gh}) and grid_w ({gw}) must be divisible by merge_size ({ms})"
        )

    mh, mw = gh // ms, gw // ms
    total_tokens = gt * mh * mw
    if total_tokens > MAX_MROPE_TOKENS:
        raise ValueError(
            f"mRoPE token count {total_tokens} ({gt}x{mh}x{mw}) exceeds MAX_MROPE_TOKENS ({MAX_MROPE_TOKENS})"
        )

    t_axis = np.repeat(np.arange(sp, sp + gt, dtype=np.int64), mh * mw)
    h_axis = np.tile(np.repeat(np.arange(sp, sp + mh, dtype=np.int64), mw), gt)
    w_axis = np.tile(np.arange(sp, sp + mw, dtype=np.int64), gt * mh)
    return np.stack([t_axis, h_axis, w_axis], axis=0)


def encode_video(
    vision: Any,
    frames: Sequence[NDArray[Any]],
    *,
    max_frames: int = 8,
    max_size: int | None = None,
    on_progress: Callable[[int, int], Any] | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> tuple[NDArray[Any], NDArray[Any]]:
    """Encode a sequence of RGB/RGBA frames with a Qwen3VLVision tower into (embeddings, mrope_pos_ids)."""
    if not callable(getattr(vision, "preprocess", None)) or not callable(getattr(vision, "encode", None)):
        raise TypeError("vision must provide callable preprocess() and encode() methods")
    merge_size = _require_int(getattr(vision, "merge_size", None), "vision.merge_size", min_value=1)

    if max_size is not None:
        _require_int(max_size, "max_size", min_value=1)
    if on_progress is not None and not callable(on_progress):
        raise TypeError(f"on_progress must be callable or None, got {type(on_progress).__name__}")
    if should_cancel is not None and not callable(should_cancel):
        raise TypeError(f"should_cancel must be callable or None, got {type(should_cancel).__name__}")

    if should_cancel is not None and should_cancel():
        raise InterruptedError("Video encoding cancelled.")

    sampled = sample_video_frames(frames, max_frames=max_frames)
    total_pairs = len(sampled) // 2
    pair_embs: list[NDArray[Any]] = []
    expected_grid: tuple[int, int] | None = None

    for pair_idx, i in enumerate(range(0, len(sampled), 2)):
        if should_cancel is not None and should_cancel():
            raise InterruptedError("Video encoding cancelled.")
        f0, f1 = sampled[i], sampled[i + 1]
        if f0.shape != f1.shape:
            raise ValueError(f"Frame pair {pair_idx} shape mismatch: {f0.shape} vs {f1.shape}")

        # Average consecutive frame pair for temporal_patch_size=2 projection compatibility
        blended = (f0.astype(np.float32) + f1.astype(np.float32)) * np.float32(0.5)
        pre_out = vision.preprocess(blended, max_size=max_size)
        if not isinstance(pre_out, tuple):
            raise ValueError("vision.preprocess() must return a 3-tuple (image, grid_h, grid_w)")
        pre_tuple = cast(tuple[Any, ...], pre_out)
        if len(pre_tuple) != 3:
            raise ValueError("vision.preprocess() must return a 3-tuple (image, grid_h, grid_w)")
        _, raw_gh, raw_gw = pre_tuple
        gh = _require_int(raw_gh, "grid_h", min_value=1)
        gw = _require_int(raw_gw, "grid_w", min_value=1)
        if expected_grid is None:
            expected_grid = (gh, gw)
        elif expected_grid != (gh, gw):
            raise ValueError(
                f"Inconsistent spatial grid across frame pairs: expected {expected_grid}, got {(gh, gw)}"
            )

        if should_cancel is not None:
            try:
                emb = vision.encode(blended, max_size=max_size, should_cancel=should_cancel)
            except TypeError:
                emb = vision.encode(blended, max_size=max_size)
        else:
            emb = vision.encode(blended, max_size=max_size)

        emb_arr = np.asarray(emb, dtype=np.float32)
        if emb_arr.ndim != 2 or emb_arr.shape[0] == 0 or emb_arr.shape[1] == 0:
            raise ValueError(f"vision.encode() must return non-empty 2D embeddings, got shape {emb_arr.shape}")
        if not np.all(np.isfinite(emb_arr)):
            raise ValueError(f"vision.encode() returned non-finite embeddings for pair {pair_idx}")
        pair_embs.append(emb_arr)

        if on_progress is not None:
            on_progress(pair_idx + 1, total_pairs)

    if expected_grid is None:
        raise RuntimeError("Video frame grid dimensions were not determined")
    embeddings = np.concatenate(pair_embs, axis=0)
    pos_ids = mrope_positions(len(pair_embs), expected_grid[0], expected_grid[1], merge_size=merge_size)
    if embeddings.shape[0] != pos_ids.shape[1]:
        raise ValueError(
            f"Encoded token count ({embeddings.shape[0]}) does not match mRoPE positions ({pos_ids.shape[1]})"
        )
    return embeddings, pos_ids


def _require_positive_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a positive number, got {type(value).__name__}")
    val = float(value)
    if not np.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")
    return val


def sample_video_frames_by_fps(
    frames: Sequence[NDArray[Any]],
    *,
    source_fps: float,
    target_fps: float,
    max_frames: int = 8,
    pad_even: bool = True,
) -> list[NDArray[Any]]:
    """Sample frames from a sequence at ``target_fps`` (from ``source_fps``) capped at ``max_frames``."""
    raw_frames: object = cast(object, frames)
    if isinstance(raw_frames, (str, bytes, bytearray)) or not isinstance(raw_frames, Sequence):
        raise TypeError(f"frames must be a sequence of image arrays, got {type(frames).__name__}")
    if not frames:
        raise ValueError("Expected at least one video frame")
    src_fps = _require_positive_float(source_fps, "source_fps")
    tgt_fps = _require_positive_float(target_fps, "target_fps")
    limit = _require_int(max_frames, "max_frames", min_value=1, max_value=MAX_VIDEO_FRAMES)
    raw_pad_even: object = cast(object, pad_even)
    if not isinstance(raw_pad_even, bool):
        raise TypeError(f"pad_even must be bool, got {type(pad_even).__name__}")

    validated = [_validate_frame(frame, idx) for idx, frame in enumerate(frames)]
    n = len(validated)
    if n == 1:
        desired = 1
    else:
        duration_sec = (n - 1) / src_fps
        desired = max(1, min(n, int(round(duration_sec * tgt_fps)) + 1))
    capped = min(desired, limit)

    if n > capped:
        indices = np.linspace(0, n - 1, capped, dtype=np.int64)
        sampled = [validated[int(i)] for i in indices]
    else:
        sampled = validated
    if pad_even and len(sampled) % 2 == 1:
        sampled.append(sampled[-1])
    return sampled


def validate_mrope_pos_ids(
    pos_ids: Any,
    *,
    expected_tokens: int | None = None,
    require_monotonic_t: bool = True,
) -> NDArray[Any]:
    """Validate 3D mRoPE position IDs of shape (3, N) and return contiguous int64 array."""
    arr = np.asarray(pos_ids)
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
        raise TypeError(f"mrope_pos_ids must have integer dtype, got {arr.dtype}")
    if arr.ndim != 2 or arr.shape[0] != 3 or arr.shape[1] == 0:
        raise ValueError(f"mrope_pos_ids must have shape (3, N) with N >= 1, got {arr.shape}")
    if arr.shape[1] > MAX_MROPE_TOKENS:
        raise ValueError(
            f"mrope_pos_ids token count {arr.shape[1]} exceeds MAX_MROPE_TOKENS ({MAX_MROPE_TOKENS})"
        )
    if expected_tokens is not None:
        exp = _require_int(expected_tokens, "expected_tokens", min_value=1)
        if arr.shape[1] != exp:
            raise ValueError(
                f"mrope_pos_ids token count {arr.shape[1]} does not match expected_tokens ({exp})"
            )
    out = np.ascontiguousarray(arr, dtype=np.int64)
    if int(out.min()) < 0:
        raise ValueError(f"mrope_pos_ids values must be >= 0, got min={int(out.min())}")
    if require_monotonic_t and out.shape[1] > 1 and not bool(np.all(np.diff(out[0]) >= 0)):
        raise ValueError("mrope_pos_ids temporal axis (row 0) must be non-decreasing")
    return out


def concat_mrope_positions(
    segments: Sequence[NDArray[Any]],
    *,
    start_pos: int = 0,
) -> NDArray[Any]:
    """Concatenate multiple (3, N_i) mRoPE arrays with sequential non-overlapping position offsets."""
    raw_segments: object = cast(object, segments)
    if isinstance(raw_segments, (str, bytes, bytearray)) or not isinstance(raw_segments, Sequence):
        raise TypeError(f"segments must be a sequence of (3, N) arrays, got {type(segments).__name__}")
    if not segments:
        raise ValueError("Expected at least one mRoPE segment")
    cursor = _require_int(start_pos, "start_pos", min_value=0)

    shifted_segments: list[NDArray[Any]] = []
    total_tokens = 0
    for idx, seg in enumerate(segments):
        validated = validate_mrope_pos_ids(seg, require_monotonic_t=True)
        total_tokens += int(validated.shape[1])
        if total_tokens > MAX_MROPE_TOKENS:
            raise ValueError(
                f"Concatenated mRoPE token count {total_tokens} exceeds MAX_MROPE_TOKENS ({MAX_MROPE_TOKENS}) at segment {idx}"
            )
        base = int(validated.min())
        shifted = (validated - base) + cursor
        shifted_segments.append(shifted)
        cursor = int(shifted.max()) + 1
    return np.ascontiguousarray(np.concatenate(shifted_segments, axis=1), dtype=np.int64)


def build_mrope_contract(
    pos_ids: Any,
    *,
    expected_tokens: int | None = None,
    start_pos: int = 0,
) -> dict[str, Any]:
    """Validate and serialize mRoPE position IDs into a JSON/TS-ready contract payload."""
    sp = _require_int(start_pos, "start_pos", min_value=0)
    validated = validate_mrope_pos_ids(pos_ids, expected_tokens=expected_tokens, require_monotonic_t=True)
    shifted = validated + sp if sp > 0 else validated
    n_tokens = int(shifted.shape[1])
    return {
        "schema_version": 1,
        "shape": [3, n_tokens],
        "dtype": "int64",
        "num_tokens": n_tokens,
        "start_pos": int(shifted[0, 0]),
        "max_pos": int(shifted.max()),
        "t": shifted[0].tolist(),
        "h": shifted[1].tolist(),
        "w": shifted[2].tolist(),
    }
