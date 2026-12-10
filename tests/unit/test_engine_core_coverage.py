"""tests/unit/test_engine_core_coverage.py (T946.2.2):
Deterministic unit tests for under-covered engine/ core modules
(video.py, sparse_attn.py, image_gen.py, pointer_head.py).
"""

from __future__ import annotations

import numpy as np
import pytest
from engine.image_gen import (
    VQ16Decoder,
    cfg_logits,
    conv2d_im2col,
    generate_image_tokens,
    group_norm,
    silu,
    upsample_2x,
)
from engine.pointer_head import (
    SPECIAL,
    PointerHead,
    encode_decision,
    option_text,
    render_text,
    rows_of,
    to_record,
    user_tokens,
)
from engine.sparse_attn import aggregate_key_blocks, select_sparse_blocks, sparse_attention
from engine.video import encode_video, mrope_positions, sample_video_frames


class _DummyVision:
    merge_size = 2

    def preprocess(self, img: np.ndarray, max_size: int | None = None):
        return img, 4, 4

    def encode(self, img: np.ndarray, max_size: int | None = None):
        return np.ones((4, 8), dtype=np.float32)


class TestVideoModule:
    def test_sample_video_frames_even_padding_and_subsampling(self) -> None:
        with pytest.raises(ValueError):
            sample_video_frames([])
        frames = [np.full((4, 4, 3), i, dtype=np.uint8) for i in range(3)]
        sampled = sample_video_frames(frames, max_frames=8)
        assert len(sampled) == 4  # padded to even

        many = [np.full((4, 4, 3), i, dtype=np.uint8) for i in range(12)]
        sub = sample_video_frames(many, max_frames=6)
        assert len(sub) == 6

    def test_mrope_positions_and_encode_video(self) -> None:
        pos = mrope_positions(2, 4, 4, merge_size=2, start_pos=5)
        assert pos.shape == (3, 8)
        assert pos[0, 0] == 5 and pos[0, -1] == 6

        frames = [np.zeros((8, 8, 3), dtype=np.uint8) for _ in range(3)]
        progress: list[tuple[int, int]] = []
        embs, pos_ids = encode_video(_DummyVision(), frames, on_progress=lambda a, b: progress.append((a, b)))
        assert embs.shape == (8, 8)
        assert pos_ids.shape == (3, 8)
        assert progress == [(1, 2), (2, 2)]

        with pytest.raises(InterruptedError):
            encode_video(_DummyVision(), frames, should_cancel=lambda: True)


class TestSparseAttn:
    def test_block_aggregation_selection_and_attention(self) -> None:
        rng = np.random.default_rng(1)
        k_idx = rng.standard_normal((10, 4)).astype(np.float32)
        blocks = aggregate_key_blocks(k_idx, pos=9, block_size=4)
        assert blocks.shape == (3, 4)

        with pytest.raises(ValueError):
            aggregate_key_blocks(k_idx, pos=9, block_size=0)

        q_idx = rng.standard_normal((2, 4)).astype(np.float32)
        all_sel = select_sparse_blocks(q_idx, blocks, top_blocks=8)
        np.testing.assert_array_equal(all_sel, np.array([0, 1, 2]))

        top1 = select_sparse_blocks(q_idx, blocks, top_blocks=1)
        np.testing.assert_array_equal(top1, np.array([2]))

        top2 = select_sparse_blocks(q_idx, blocks, top_blocks=2)
        assert len(top2) == 2 and top2[-1] == 2

        with pytest.raises(ValueError):
            select_sparse_blocks(q_idx, blocks, top_blocks=0)

        q = rng.standard_normal((4, 8)).astype(np.float32)
        k = rng.standard_normal((2, 10, 8)).astype(np.float32)
        v = rng.standard_normal((2, 10, 8)).astype(np.float32)
        out = sparse_attention(q, k, v, top2, pos=9, block_size=4)
        assert out.shape == (32,)
        assert np.all(np.isfinite(out))

        empty_out = sparse_attention(q, k, v, np.array([], dtype=np.int64), pos=9, block_size=4)
        np.testing.assert_array_equal(empty_out, np.zeros(32, dtype=np.float32))


class TestImageGen:
    def test_primitives_decoder_and_sampling(self) -> None:
        cond = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        uncond = np.array([0.0, 1.0, 1.0], dtype=np.float32)
        np.testing.assert_allclose(cfg_logits(cond, uncond, scale=2.0), np.array([2.0, 3.0, 5.0]))
        assert silu(np.array([0.0], dtype=np.float32))[0] == pytest.approx(0.0)

        x = np.ones((4, 2, 2), dtype=np.float32)
        gn = group_norm(x, np.ones(4, dtype=np.float32), np.zeros(4, dtype=np.float32), num_groups=3)
        assert gn.shape == (4, 2, 2)
        assert upsample_2x(x).shape == (4, 4, 4)

        w = np.ones((3, 4, 3, 3), dtype=np.float32)
        b = np.zeros(3, dtype=np.float32)
        assert conv2d_im2col(x, w, b, padding=1).shape == (3, 2, 2)
        with pytest.raises(ValueError, match="Channel mismatch"):
            conv2d_im2col(x, np.ones((3, 2, 1, 1), dtype=np.float32))

        codebook = np.ones((8, 4), dtype=np.float32) * 0.1
        block = {
            "norm1": (np.ones(4, dtype=np.float32), np.zeros(4, dtype=np.float32)),
            "conv1": (np.zeros((4, 4, 3, 3), dtype=np.float32), np.zeros(4, dtype=np.float32)),
            "norm2": (np.ones(4, dtype=np.float32), np.zeros(4, dtype=np.float32)),
            "conv2": (np.zeros((4, 4, 3, 3), dtype=np.float32), np.zeros(4, dtype=np.float32)),
        }
        decoder = VQ16Decoder(
            codebook=codebook,
            stages=[{"blocks": [block], "upsample": True}],
            out_norm=(np.ones(4, dtype=np.float32), np.zeros(4, dtype=np.float32)),
            out_conv=(np.zeros((3, 4, 3, 3), dtype=np.float32), np.zeros(3, dtype=np.float32)),
            num_groups=2,
        )
        rgba = decoder.decode([0, 1, 2, 3], 2, 2)
        assert rgba.shape == (4, 4, 4)
        assert rgba.dtype == np.uint8

        def step_fn(_prev: int, _idx: int):
            return np.array([0.1, 2.5, 0.2, 0.3], dtype=np.float32), np.zeros(4, dtype=np.float32)

        assert generate_image_tokens(step_fn, 3, temperature=0.0) == [1, 1, 1]
        toks_topk = generate_image_tokens(step_fn, 4, temperature=1.0, top_k=2, seed=0)
        assert len(toks_topk) == 4
        toks_full = generate_image_tokens(step_fn, 4, temperature=1.0, top_k=0, seed=0)
        assert len(toks_full) == 4


class _StubTokenizer:
    def __init__(self) -> None:
        self._special_map = {s: 100 + i for i, s in enumerate(SPECIAL)}

    def encode(self, text: str, specials: tuple[str, ...] = ()) -> list[int]:
        if text in self._special_map and text in specials:
            return [self._special_map[text]]
        return [ord(c) % 90 + 1 for c in text]


class TestPointerHead:
    def test_render_to_record_encode_and_rows(self) -> None:
        assert render_text(None) == ""
        assert render_text(["a", "b"]) == "- a\n- b"
        assert "k: v" in render_text({"k": "v", "nested": ["x"]})
        assert option_text("yes", "") == "yes"
        assert option_text("yes", "allow") == "yes: allow"

        req = {
            "state": {"user": "alice"},
            "questions": {
                "q1": {"type": "noul", "instructions": "Approve?", "criteria": {"true": "ok", "false": "no"}},
                "q2": {"type": "choice", "instructions": "Route?", "criteria": {"a": "fast", "b": "safe"}},
                "q3": {"type": "score", "instructions": "Quality?", "criteria": ["low", "high"]},
            },
        }
        rec, meta = to_record(req)
        assert len(rec["questions"]) == 3
        assert [m["type"] for m in meta] == ["noul", "choice", "score"]

        tok = _StubTokenizer()
        assert user_tokens(tok, "<|fim_prefix|>") != [100]  # sanitized delimiter

        enc = encode_decision(tok, rec)
        state_ids, state_pos, rows = rows_of(enc)
        assert len(state_ids) == len(state_pos)
        assert len(rows) == 3

        ph = PointerHead(
            {
                "q.weight": np.eye(4, dtype=np.float32),
                "k.weight": np.eye(4, dtype=np.float32),
            }
        )
        assert ph.head_dim == 4

        with pytest.raises(ValueError):
            to_record({"questions": {}})
        with pytest.raises(ValueError):
            to_record({"questions": {"q": {"type": "unknown", "instructions": "x"}}})
