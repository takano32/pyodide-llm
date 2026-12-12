"""T1621: Resilience, boundary, memory-limit, and malformed-input unit tests for engine.external."""

from __future__ import annotations

import random
import types
from typing import Any

import numpy as np
import pytest
from engine.external import (
    MAX_GPU_STEPS,
    MAX_HIDDEN_DIM,
    MAX_VOCAB_SIZE,
    ON_GPU,
    STEPS,
    ExternalForward,
)
from engine.sampler import Sampling


class _FullMockEngine:
    backend = "webgpu"
    promptBlock: Any = 8.0
    tokenBlock: Any = 4.0

    def __init__(self) -> None:
        self.bound: np.ndarray[Any, np.dtype[np.float32]] | None = None
        self.released = 0
        self.hidden_payload: Any = None
        self.gpu_answer: Any = [1, 2]
        self.forward_calls: list[tuple[int, int, bool]] = []
        self.many_calls: list[tuple[list[int], int]] = []
        self.embed_calls: list[tuple[int, int, bool]] = []

    def bind(self, arr: np.ndarray[Any, np.dtype[np.float32]]) -> None:
        self.bound = arr

    def forward(self, token: int, pos: int, need_logits: bool) -> Any:
        self.forward_calls.append((token, pos, need_logits))
        if self.bound is not None:
            self.bound[:] = 0.5
        return 4

    def forwardMany(self, tokens: list[int], pos: int) -> int:
        self.many_calls.append((tokens, pos))
        return len(tokens)

    def forwardHidden(self, tokens: list[int], pos: int) -> Any:
        if self.hidden_payload is not None:
            return self.hidden_payload
        return np.ones(len(tokens) * 4, dtype=np.float32)

    def forwardEmbeddings(self, flat: np.ndarray[Any, Any], pos: int, need_logits: bool) -> None:
        self.embed_calls.append((flat.size, pos, need_logits))

    def logits(self) -> np.ndarray[Any, np.dtype[np.float32]]:
        assert self.bound is not None
        return self.bound

    def generateMany(self, *args: Any) -> Any:
        return self.gpu_answer

    def release(self) -> str:
        self.released += 1
        return f"released-{self.released}"


def _make_external(engine: _FullMockEngine | None = None) -> tuple[ExternalForward, _FullMockEngine]:
    eng = engine or _FullMockEngine()
    ef = ExternalForward({"vocab_size": 16, "dim": 4}, types.SimpleNamespace(start=lambda _p: eng))
    return ef, eng


class TestInitAndBoundsValidation:
    def test_constants_preserved(self) -> None:
        assert "forward" in STEPS
        assert "temperature" in ON_GPU

    def test_rejects_non_mapping_plan_and_invalid_external(self) -> None:
        eng = _FullMockEngine()
        valid_ext = types.SimpleNamespace(start=lambda _p: eng)
        with pytest.raises(TypeError, match="plan must be a mapping"):
            ExternalForward("bad-plan", valid_ext)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="callable start"):
            ExternalForward({"vocab_size": 8}, None)
        with pytest.raises(TypeError, match="callable start"):
            ExternalForward({"vocab_size": 8}, types.SimpleNamespace(start="not-callable"))

    def test_missing_vocab_size_preserves_key_error(self) -> None:
        eng = _FullMockEngine()
        with pytest.raises(KeyError):
            ExternalForward({}, types.SimpleNamespace(start=lambda _p: eng))

    @pytest.mark.parametrize(
        "bad_vocab",
        [0, -1, True, False, 1.5, float("nan"), float("inf"), "16", MAX_VOCAB_SIZE + 1],
    )
    def test_rejects_invalid_or_oversized_vocab_size_before_start(self, bad_vocab: Any) -> None:
        started = False

        def start(_plan: Any) -> _FullMockEngine:
            nonlocal started
            started = True
            return _FullMockEngine()

        with pytest.raises(ValueError, match="vocab_size"):
            ExternalForward({"vocab_size": bad_vocab}, types.SimpleNamespace(start=start))
        assert started is False

    @pytest.mark.parametrize("bad_dim", [0, -4, True, 2.5, float("nan"), MAX_HIDDEN_DIM + 1])
    def test_rejects_invalid_or_oversized_dim(self, bad_dim: Any) -> None:
        eng = _FullMockEngine()
        with pytest.raises(ValueError, match="dim"):
            ExternalForward({"vocab_size": 16, "dim": bad_dim}, types.SimpleNamespace(start=lambda _p: eng))


class TestForwardAndTokenValidation:
    def test_normal_paths_and_js_float_block_sizes(self) -> None:
        ef, eng = _make_external()
        logits = ef.forward(2, 0, need_logits=True)
        assert logits is not None and logits.shape == (16,)
        assert ef.forward(3, 1, need_logits=False) is None
        assert ef.forward_many([1, 2, 3], 2) == 3
        assert ef.prompt_block() == 8
        assert ef.token_block() == 4
        assert eng.forward_calls == [(2, 0, True), (3, 1, False)]
        assert eng.many_calls == [([1, 2, 3], 2)]

    @pytest.mark.parametrize(("token", "pos"), [(-1, 0), (True, 0), (0, -1), (0, False), (1.5, 0)])
    def test_forward_rejects_invalid_token_or_pos(self, token: Any, pos: Any) -> None:
        ef, _ = _make_external()
        with pytest.raises(ValueError):
            ef.forward(token, pos)

    def test_forward_many_rejects_string_and_invalid_tokens(self) -> None:
        ef, _ = _make_external()
        with pytest.raises(TypeError, match="iterable of token IDs"):
            ef.forward_many("abc", 0)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="tokens\\[1\\]"):
            ef.forward_many([1, -2], 0)
        with pytest.raises(ValueError, match="pos"):
            ef.forward_many([1, 2], -1)


class TestHiddenStatesAndEmbeddingsResilience:
    def test_hidden_states_empty_normal_and_corrupted_length(self) -> None:
        ef, eng = _make_external()
        empty = ef.hidden_states([], pos=0)
        assert empty.shape == (0, 4) and empty.dtype == np.float32

        valid = ef.hidden_states([1, 2, 3], pos=0)
        assert valid.shape == (3, 4)

        eng.hidden_payload = np.ones(5, dtype=np.float32)  # expected 3 * 4 = 12
        with pytest.raises(ValueError, match="hidden_states returned 5 elements"):
            ef.hidden_states([1, 2, 3], pos=0)

    def test_forward_embeddings_valid_and_malformed_inputs(self) -> None:
        ef, eng = _make_external()
        valid = np.ones((2, 4), dtype=np.float32)
        assert ef.forward_embeddings(valid, pos=0, need_logits=False) is None
        out = ef.forward_embeddings(valid, pos=2, need_logits=True)
        assert out is not None and out.shape == (16,)
        assert eng.embed_calls == [(8, 0, False), (8, 2, True)]

        with pytest.raises(ValueError, match="Expected embeddings of shape"):
            ef.forward_embeddings(np.ones((4,), dtype=np.float32))
        with pytest.raises(ValueError, match="Expected embeddings of shape"):
            ef.forward_embeddings(np.ones((2, 3), dtype=np.float32))
        with pytest.raises(ValueError, match="non-empty embeddings"):
            ef.forward_embeddings(np.zeros((0, 4), dtype=np.float32))

        nan_emb = np.ones((2, 4), dtype=np.float32)
        nan_emb[1, 2] = np.nan
        with pytest.raises(ValueError, match="finite values"):
            ef.forward_embeddings(nan_emb)

        inf_emb = np.ones((2, 4), dtype=np.float32)
        inf_emb[0, 0] = np.inf
        with pytest.raises(ValueError, match="finite values"):
            ef.forward_embeddings(inf_emb)


class TestGpuStepsAndReleaseLifecycle:
    def test_gpu_steps_zero_count_and_bounds(self) -> None:
        ef, _ = _make_external()
        sampling = Sampling(temperature=0.7, topp=0.9)
        many = ef.gpu_steps(sampling, random.Random(0))
        assert many is not None
        assert many(1, 0, [1], 0, [2]) == []
        assert many(1, 0, [1], 2, [2]) == [1, 2]

        with pytest.raises(ValueError, match="count"):
            many(1, 0, [1], -1, [2])
        with pytest.raises(ValueError, match="count"):
            many(1, 0, [1], MAX_GPU_STEPS + 1, [2])

    @pytest.mark.parametrize(
        "field_overrides",
        [
            {"temperature": float("nan")},
            {"topp": float("inf")},
            {"repetition_penalty": float("-inf")},
            {"min_p": float("nan")},
            {"presence_penalty": float("inf")},
            {"top_k": -1},
        ],
    )
    def test_gpu_steps_rejects_non_finite_or_invalid_sampling_params(self, field_overrides: dict[str, Any]) -> None:
        ef, _ = _make_external()
        base = types.SimpleNamespace(
            beyond=lambda _allowed: False,
            temperature=0.7,
            topp=0.9,
            repetition_penalty=1.0,
            top_k=40,
            min_p=0.0,
            presence_penalty=0.0,
        )
        for k, v in field_overrides.items():
            setattr(base, k, v)
        with pytest.raises(ValueError):
            ef.gpu_steps(base, random.Random(0))

    def test_use_after_release_raises_and_double_release_is_noop(self) -> None:
        ef, eng = _make_external()
        many = ef.gpu_steps(Sampling(), random.Random(0))
        assert many is not None

        assert ef.release() == "released-1"
        assert ef.release() is None
        assert eng.released == 1

        with pytest.raises(RuntimeError, match="already been released"):
            ef.forward(1, 0)
        with pytest.raises(RuntimeError, match="already been released"):
            ef.forward_many([1], 0)
        with pytest.raises(RuntimeError, match="already been released"):
            ef.hidden_states([1], 0)
        with pytest.raises(RuntimeError, match="already been released"):
            ef.forward_embeddings(np.ones((1, 4), dtype=np.float32))
        with pytest.raises(RuntimeError, match="already been released"):
            many(1, 0, [1], 1, [])
        with pytest.raises(RuntimeError, match="already been released"):
            ef.prompt_block()
        with pytest.raises(RuntimeError, match="already been released"):
            ef.token_block()
