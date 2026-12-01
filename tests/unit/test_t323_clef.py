"""T323 & T324: End-to-end verification of Clef-Flash MLX 4-bit parity, 3D mRoPE video encoding, and PointerHead."""
import numpy as np
from convert.mlx import dequantize_mlx_affine, quantize_mlx_affine
from engine.mmproj import load_mmproj
from engine.pointer_head import PointerHead
from engine.video import encode_video, mrope_positions, sample_video_frames

from tests.unit.test_t284 import _make_mmproj_gguf


def test_video_sampling_and_mrope_3d():
    frames = [np.full((16, 16, 3), i * 20, dtype=np.uint8) for i in range(5)]
    sampled = sample_video_frames(frames, max_frames=4)
    assert len(sampled) == 4

    odd_sampled = sample_video_frames(frames[:3], max_frames=8)
    assert len(odd_sampled) == 4  # padded to even for temporal_patch_size=2

    pos = mrope_positions(grid_t=2, grid_h=4, grid_w=4, merge_size=2, start_pos=10)
    assert pos.shape == (3, 8)
    assert list(pos[0]) == [10, 10, 10, 10, 11, 11, 11, 11]
    assert list(pos[1]) == [10, 10, 11, 11, 10, 10, 11, 11]
    assert list(pos[2]) == [10, 11, 10, 11, 10, 11, 10, 11]

    vision = load_mmproj(_make_mmproj_gguf(proj_dim=16))
    embs, pos_ids = encode_video(vision, frames[:4], max_frames=4)
    assert embs.shape == (8, 16)
    assert pos_ids.shape == (3, 8)
    assert np.all(np.isfinite(embs))


def test_clef_mlx4_vs_fp32_probability_parity():
    rng = np.random.default_rng(323)
    dim = 64
    # Simulate backbone projection + PointerHead probability comparison (FP32 reference vs MLX 4-bit)
    w_fp32 = rng.standard_normal((dim, dim), dtype=np.float32) * 0.2
    w_u32, scales, biases = quantize_mlx_affine(w_fp32, group_size=64, bits=4)
    w_mlx4 = dequantize_mlx_affine(w_u32, scales, biases, group_size=64, bits=4)

    hidden_in = rng.standard_normal((6, dim), dtype=np.float32)
    h_ref = hidden_in @ w_fp32.T
    h_mlx = hidden_in @ w_mlx4.T

    head = PointerHead({
        "q.weight": rng.standard_normal((dim, dim), dtype=np.float32) * 0.1,
        "k.weight": rng.standard_normal((dim, dim), dtype=np.float32) * 0.1,
    })
    p_ref = head.probs(h_ref[1], h_ref[2:6])
    p_mlx = head.probs(h_mlx[1], h_mlx[2:6])
    assert int(np.argmax(p_ref)) == int(np.argmax(p_mlx))
    assert float(np.max(np.abs(p_ref - p_mlx))) < 0.05
