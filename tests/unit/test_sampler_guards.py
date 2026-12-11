# T1667: Unit regression tests for engine/sampler.py edge cases, guards, and memory boundaries.
from __future__ import annotations

import numpy as np
import pytest
from engine.sampler import NOT_FINITE, KernelSampler, NumpySampler, Sampling


class TestNumpySamplerGuards:
    def test_empty_and_multidim_logits_rejected(self):
        draw = NumpySampler().drawing(Sampling(temperature=0.0), np.random.default_rng(0))
        with pytest.raises(ValueError, match="non-empty 1-D"):
            draw(np.empty(0, dtype=np.float32), [], [])
        with pytest.raises(ValueError, match="non-empty 1-D"):
            draw(np.zeros((2, 4), dtype=np.float32), [], [])

    def test_repetition_penalty_with_empty_history(self):
        draw = NumpySampler().drawing(
            Sampling(temperature=0.0, repetition_penalty=1.5),
            np.random.default_rng(0),
        )
        logits = np.array([0.1, 2.5, -1.0], dtype=np.float32)
        assert draw(logits, [], []) == 1

    def test_non_finite_logits_refused_in_greedy_and_stochastic(self):
        rng = np.random.default_rng(42)
        for temp in (0.0, 0.8):
            draw = NumpySampler().drawing(Sampling(temperature=temp), rng)
            with pytest.raises(ValueError, match="not finite"):
                draw(np.array([1.0, np.nan, 0.0], dtype=np.float32), [0], [])
            with pytest.raises(ValueError, match="not finite"):
                draw(np.array([1.0, np.inf, 0.0], dtype=np.float32), [0], [])
            with pytest.raises(ValueError, match="not finite"):
                draw(np.array([-np.inf, -np.inf], dtype=np.float32), [0], [])

    def test_deterministic_seed_reproducibility(self):
        cfg = Sampling(temperature=0.9, topp=0.85, top_k=4, min_p=0.05)
        base = np.array([0.2, 1.5, 1.4, 0.9, -0.5, 1.1], dtype=np.float32)
        seq1 = [NumpySampler().drawing(cfg, np.random.default_rng(123))(base.copy(), [0], []) for _ in range(5)]
        seq2 = [NumpySampler().drawing(cfg, np.random.default_rng(123))(base.copy(), [0], []) for _ in range(5)]
        assert seq1 == seq2

    def test_all_disallowed_logit_mask_rejected(self):
        draw = NumpySampler().drawing(
            Sampling(temperature=0.5),
            np.random.default_rng(1),
            logit_mask=lambda _h, _w: np.array([False, False, False], dtype=np.bool_),
        )
        with pytest.raises(ValueError):
            draw(np.array([1.0, 2.0, 3.0], dtype=np.float32), [0], [])


class TestKernelSamplerGuards:
    @staticmethod
    def _dummy_kernels(ret_token: int = 0):
        calls = []

        def penalize(*args):
            calls.append(("penalize", args))

        def sample(*args):
            calls.append(("sample", args))
            return ret_token

        return {"penalize": penalize, "sample": sample}, calls

    @pytest.mark.parametrize("bad_vocab", [0, -1, True, False, 3.5, "10"])
    def test_invalid_vocab_size_rejected(self, bad_vocab):
        kernels, _ = self._dummy_kernels()
        with pytest.raises(ValueError, match="vocab_size"):
            KernelSampler(kernels, bad_vocab)

    def test_oversized_or_empty_logits_blocked_before_kernel(self):
        kernels, calls = self._dummy_kernels(ret_token=1)
        ks = KernelSampler(kernels, vocab_size=4)
        draw = ks.drawing(Sampling(temperature=0.7), np.random.default_rng(0))
        with pytest.raises(ValueError, match="vocab_size"):
            draw(np.zeros(5, dtype=np.float32), [0], [])
        with pytest.raises(ValueError, match="vocab_size"):
            draw(np.empty(0, dtype=np.float32), [0], [])
        with pytest.raises(ValueError, match="vocab_size"):
            draw(np.zeros((2, 2), dtype=np.float32), [0], [])
        assert calls == []

    def test_non_contiguous_or_wrong_dtype_rejected(self):
        kernels, _ = self._dummy_kernels(ret_token=0)
        ks = KernelSampler(kernels, vocab_size=4)
        draw = ks.drawing(Sampling(temperature=0.7), np.random.default_rng(0))
        with pytest.raises(TypeError, match="contiguous float32"):
            draw(np.zeros(4, dtype=np.float64), [0], [])
        non_contig = np.zeros(8, dtype=np.float32)[::2]
        with pytest.raises(TypeError, match="contiguous float32"):
            draw(non_contig, [0], [])

    def test_negative_kernel_return_raises_not_finite(self):
        kernels, _ = self._dummy_kernels(ret_token=-1)
        ks = KernelSampler(kernels, vocab_size=4)
        draw = ks.drawing(Sampling(temperature=0.7), np.random.default_rng(0))
        with pytest.raises(ValueError, match=NOT_FINITE[:20]):
            draw(np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32), [0], [])
