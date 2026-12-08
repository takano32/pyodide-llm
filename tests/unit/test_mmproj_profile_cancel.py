"""T879.1/T879.2/T879.3: Stage profiling, weight-transpose caching, progress callbacks, and cancellation for engine/mmproj.py."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src/python"))

from engine.mmproj import Qwen3VLVision


def _make_synthetic_vision(n_layers: int = 3, embed_dim: int = 32, n_heads: int = 4, proj_dim: int = 48):
    rng = np.random.default_rng(42)
    patch_size = 8
    merge_size = 2
    meta = {
        "clip.projector_type": "qwen3vl_merger",
        "clip.vision.block_count": n_layers,
        "clip.vision.embedding_length": embed_dim,
        "clip.vision.attention.head_count": n_heads,
        "clip.vision.attention.layer_norm_epsilon": 1e-6,
        "clip.vision.patch_size": patch_size,
        "clip.vision.spatial_merge_size": merge_size,
        "clip.vision.projection_dim": proj_dim,
        "clip.vision.image_size": 64,
    }
    w = lambda *shape: (rng.standard_normal(shape).astype(np.float32) * 0.05)
    b = lambda *shape: np.zeros(shape, dtype=np.float32)
    ones = lambda *shape: np.ones(shape, dtype=np.float32)
    tensors: dict[str, np.ndarray] = {
        "v.patch_embd.weight": w(embed_dim, 3, patch_size, patch_size),
        "v.patch_embd.bias": b(embed_dim),
        "v.position_embd.weight": w(16, embed_dim),
        "v.post_ln.weight": ones(embed_dim),
        "v.post_ln.bias": b(embed_dim),
        "mm.0.weight": w(embed_dim * 4, embed_dim * merge_size * merge_size),
        "mm.0.bias": b(embed_dim * 4),
        "mm.2.weight": w(proj_dim, embed_dim * 4),
        "mm.2.bias": b(proj_dim),
    }
    for i in range(n_layers):
        p = f"v.blk.{i}"
        tensors[f"{p}.ln1.weight"] = ones(embed_dim)
        tensors[f"{p}.ln1.bias"] = b(embed_dim)
        tensors[f"{p}.attn_qkv.weight"] = w(3 * embed_dim, embed_dim)
        tensors[f"{p}.attn_qkv.bias"] = b(3 * embed_dim)
        tensors[f"{p}.attn_out.weight"] = w(embed_dim, embed_dim)
        tensors[f"{p}.attn_out.bias"] = b(embed_dim)
        tensors[f"{p}.ln2.weight"] = ones(embed_dim)
        tensors[f"{p}.ln2.bias"] = b(embed_dim)
        tensors[f"{p}.ffn_up.weight"] = w(embed_dim * 4, embed_dim)
        tensors[f"{p}.ffn_up.bias"] = b(embed_dim * 4)
        tensors[f"{p}.ffn_down.weight"] = w(embed_dim, embed_dim * 4)
        tensors[f"{p}.ffn_down.bias"] = b(embed_dim)
    return Qwen3VLVision(meta, tensors)


def test_mmproj_stage_profile_and_progress():
    vision = _make_synthetic_vision(n_layers=3)
    rgb = np.full((32, 32, 3), 128, dtype=np.uint8)
    progress: list[tuple[int, int]] = []
    out1 = vision.encode(rgb, on_progress=lambda done, total: progress.append((done, total)))
    assert out1.shape == (4, 48)
    assert np.all(np.isfinite(out1))
    assert progress == [(1, 3), (2, 3), (3, 3)]
    prof = vision.last_profile
    for key in ("preprocess_ms", "patch_embed_ms", "rope_ms", "attention_ms", "ffn_ms", "merger_ms", "total_ms"):
        assert key in prof and prof[key] >= 0.0
    assert prof["total_ms"] >= prof["attention_ms"] + prof["ffn_ms"]

    # Second encode uses cached contiguous transposed weights and matches bit-for-bit
    out2 = vision.encode(rgb)
    np.testing.assert_allclose(out2, out1, atol=1e-6)


def test_mmproj_cancel_mid_encode():
    vision = _make_synthetic_vision(n_layers=4)
    rgb = np.full((32, 32, 3), 64, dtype=np.uint8)
    seen = []

    def cancel_after_layer_1() -> bool:
        return len(seen) >= 1

    with pytest.raises(InterruptedError, match="cancelled"):
        vision.encode(
            rgb,
            on_progress=lambda done, total: seen.append((done, total)),
            should_cancel=cancel_after_layer_1,
        )
    assert seen == [(1, 4)]
