# T1694: Responsiveness and cleanup tests for KeyboardInterrupt, cooperative cancel, and GeneratorExit in engine/generation.py.
from __future__ import annotations

import numpy as np
import pytest
from engine.generation import generate
from engine.sampler import NumpySampler


class _FakeTokenizer:
    replaced: tuple[tuple[str, str], ...] = ()

    def encode(self, text: str, _specials=(), _bos=None):
        if text.startswith("<"):
            return [2, 3]
        return [2 + (i % 4) for i in range(max(1, len(text.split())))]

    def decode(self, _prev: int, token: int, _bos: int) -> bytes:
        return f"tok{token} ".encode()

    def containing(self, _chars):
        return frozenset()


class _FakeModel:
    def __init__(self, *, interrupt_at_call: int | None = None, interrupt_in_prefill: bool = False) -> None:
        self.tokenizer = _FakeTokenizer()
        self.specials: dict[str, int] = {}
        self.bos = 1
        self.stop_tokens = {0}
        self.vocab_size = 16
        self.seq_len = 64
        self.add_bos = True
        self.sampler = NumpySampler()
        self.gpu_steps = None
        self.forward_many = self._forward_many if interrupt_in_prefill else None
        self._run = 0
        self.stats: dict[str, object] = {}
        self._kv_tokens: list[int] = []
        self.forward_calls = 0
        self.prefill_calls = 0
        self._interrupt_at_call = interrupt_at_call
        self._interrupt_in_prefill = interrupt_in_prefill
        self.should_cancel = None

    def prompt_block(self) -> int:
        return 2

    def _forward_many(self, tokens, _pos: int):
        self.prefill_calls += 1
        if self._interrupt_in_prefill:
            raise KeyboardInterrupt("prefill cancelled")

    def forward(self, _token: int, _pos: int, *, need_logits: bool = True):
        self.forward_calls += 1
        if self._interrupt_at_call is not None and self.forward_calls == self._interrupt_at_call:
            raise KeyboardInterrupt("decode cancelled")
        logits = np.full(self.vocab_size, -5.0, dtype=np.float32)
        logits[3] = 5.0
        return logits if need_logits else None


class TestGenerationCancellation:
    def test_keyboard_interrupt_mid_decode_stops_immediately_and_records_stats(self):
        model = _FakeModel(interrupt_at_call=4)
        emitted: list[str] = []
        with pytest.raises(KeyboardInterrupt, match="decode cancelled"):
            for piece in generate(model, "hello", steps=20, echo=False):
                emitted.append(piece)
        # Prompt token (call 1) + 2 decoded tokens (calls 2, 3) + interrupted call 4 -> no further calls
        assert model.forward_calls == 4
        assert len(emitted) == 2
        assert model.stats["sampled"] == 2

    def test_keyboard_interrupt_mid_prefill_stops_without_decode(self):
        model = _FakeModel(interrupt_in_prefill=True)
        with pytest.raises(KeyboardInterrupt, match="prefill cancelled"):
            list(generate(model, "one two three", steps=20, echo=False))
        assert model.prefill_calls == 1
        assert model.forward_calls == 0
        assert model.stats["sampled"] == 0

    def test_cooperative_should_cancel_flag_prevents_extra_forward_pass(self):
        model = _FakeModel()
        cancelled = False
        model.should_cancel = lambda: cancelled
        emitted: list[str] = []
        for piece in generate(model, "hello", steps=30, echo=False):
            emitted.append(piece)
            if len(emitted) == 3:
                cancelled = True
        assert len(emitted) == 3
        # 1 prompt forward + 3 sampled forwards = 4 total; zero residual forwards after cancel
        assert model.forward_calls == 4
        assert model.stats["sampled"] == 3

    def test_generator_close_and_abandoned_generator_does_not_clobber_newer_run(self):
        model = _FakeModel()
        gen1 = generate(model, "hello", steps=20, echo=False)
        first_piece = next(gen1)
        assert first_piece.strip() == "tok3"
        calls_after_one = model.forward_calls

        # Start a newer run before closing gen1
        out2 = list(generate(model, "hello", steps=5, echo=False))
        newer_stats = dict(model.stats)
        assert len(out2) == 4

        # Closing abandoned gen1 must not overwrite newer run's stats or run more forwards
        calls_before_close = model.forward_calls
        gen1.close()
        assert model.forward_calls == calls_before_close
        assert calls_after_one < calls_before_close
        assert model.stats == newer_stats
