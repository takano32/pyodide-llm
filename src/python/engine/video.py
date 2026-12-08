"""T324: Video frame sampling and 3D multimodal RoPE (mRoPE) positions for Clef-Flash / Qwen3-VL."""
from __future__ import annotations

import numpy as np


def sample_video_frames(frames: list[np.ndarray], max_frames: int = 8) -> list[np.ndarray]:
    """Uniformly sample up to max_frames RGB frames, padding to an even count for temporal_patch_size=2."""
    if not frames:
        raise ValueError("Expected at least one video frame")
    if len(frames) > max_frames:
        indices = np.linspace(0, len(frames) - 1, max_frames, dtype=np.int64)
        sampled = [frames[int(i)] for i in indices]
    else:
        sampled = list(frames)
    if len(sampled) % 2 == 1:
        sampled.append(sampled[-1])
    return sampled


def mrope_positions(grid_t: int, grid_h: int, grid_w: int, *, merge_size: int = 2, start_pos: int = 0) -> np.ndarray:
    """Compute 3D mRoPE position IDs of shape (3, num_merged_tokens) for (temporal, height, width) axes.

    For text-only tokens, all 3 axes share the same 1D position ID; for vision/video tokens,
    each merged spatial-temporal token carries its (t, h, w) grid coordinate shifted by start_pos.
    """
    mh, mw = grid_h // merge_size, grid_w // merge_size
    t_ids, h_ids, w_ids = [], [], []
    for t in range(grid_t):
        for r in range(mh):
            for c in range(mw):
                t_ids.append(start_pos + t)
                h_ids.append(start_pos + r)
                w_ids.append(start_pos + c)
    return np.asarray([t_ids, h_ids, w_ids], dtype=np.int64)


def encode_video(
    vision,
    frames: list[np.ndarray],
    *,
    max_frames: int = 8,
    max_size: int | None = None,
    on_progress=None,
    should_cancel=None,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode a list of RGB frames with a Qwen3VLVision tower into (embeddings, mrope_pos_ids)."""
    if should_cancel is not None and should_cancel():
        raise InterruptedError("Video encoding cancelled.")
    sampled = sample_video_frames(frames, max_frames=max_frames)
    total_pairs = len(sampled) // 2
    pair_embs = []
    gh = gw = 0
    for pair_idx, i in enumerate(range(0, len(sampled), 2)):
        if should_cancel is not None and should_cancel():
            raise InterruptedError("Video encoding cancelled.")
        # Average consecutive frame pair for temporal_patch_size=2 projection compatibility
        blended = ((sampled[i].astype(np.float32) + sampled[i + 1].astype(np.float32)) * np.float32(0.5))
        _, gh, gw = vision.preprocess(blended, max_size=max_size)
        if should_cancel is not None:
            try:
                emb = vision.encode(blended, max_size=max_size, should_cancel=should_cancel)
            except TypeError:
                emb = vision.encode(blended, max_size=max_size)
        else:
            emb = vision.encode(blended, max_size=max_size)
        pair_embs.append(emb)
        if on_progress is not None:
            on_progress(pair_idx + 1, total_pairs)
    embeddings = np.concatenate(pair_embs, axis=0)
    pos_ids = mrope_positions(len(pair_embs), gh, gw, merge_size=vision.merge_size)
    return embeddings, pos_ids
