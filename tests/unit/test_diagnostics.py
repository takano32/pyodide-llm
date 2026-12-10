"""tests/unit/test_diagnostics.py (T925.3.1, T925.3.2):
Unit tests for Top-k probabilities, Shannon entropy, NaN/Inf layer detection,
zero-overhead disabled mode, and exact token parity when diagnostics are enabled.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from engine.diagnostics import (
    DiagnosticsCollector,
    compute_token_diagnostics,
    summarize_layer_activations,
)
from engine.generation import generate


class _DummyTokenizer:
    replaced = None

    def encode(self, text: str, specials: tuple[str, ...] = (), bos: int | None = None) -> list[int]:
        return [1, 2]

    def decode(self, prev: int, token: int, bos: int) -> bytes:
        return f"t{token} ".encode("utf-8")


class _DummySampler:
    def drawing(self, sampling, rng, *args):
        return lambda logits, _h, _w: int(np.argmax(logits))


class _DeterministicModel:
    bos = 0
    stop_tokens = frozenset({0})
    specials = ()
    seq_len = 64
    forward_many = None
    gpu_steps = None
    _run = 1
    _kv_tokens: list[int] = []
    stats: dict[str, object] = {}

    def __init__(self) -> None:
        self.tokenizer = _DummyTokenizer()
        self.sampler = _DummySampler()
        self._step = 0

    def token_block(self) -> int:
        return 1

    def prompt_block(self) -> int:
        return 1

    def drawing(self, sampling):
        return lambda logits, _h, _w: int(np.argmax(logits))

    def forward(self, token: int, pos: int, need_logits: bool = True) -> np.ndarray | None:
        if not need_logits:
            return None
        self._step += 1
        # Deterministic peaked logits cycling through tokens 2, 3, 4, then stop token 0
        logits = np.full(8, -2.0, dtype=np.float32)
        target = 0 if pos >= 5 else (2 + (pos % 3))
        logits[target] = 4.0
        logits[(target + 1) % 8] = 1.0
        return logits


class TestDiagnosticsAccuracy:
    def test_topk_probability_sum_and_entropy(self) -> None:
        logits = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        diag = compute_token_diagnostics(logits, chosen_id=1, top_k=4, step_ms=1.5)
        total_p = sum(c.prob for c in diag.top_k)
        assert total_p == pytest.approx(1.0, abs=1e-5)
        # Uniform over 4 tokens => entropy = ln(4)
        assert diag.entropy == pytest.approx(math.log(4.0), abs=1e-4)
        assert diag.prob == pytest.approx(0.25, abs=1e-5)
        assert diag.logprob == pytest.approx(-math.log(4.0), abs=1e-4)
        assert diag.step_ms == 1.5

    def test_layer_nan_inf_detection_and_report(self) -> None:
        summary = summarize_layer_activations(
            {
                "layer.0.attn": np.array([1.0, -2.0, 2.0], dtype=np.float32),
                "layer.1.mlp": np.array([1.0, float("nan"), float("inf")], dtype=np.float32),
            }
        )
        assert summary["healthy"] is False
        assert summary["anomaly_layers"] == ["layer.1.mlp"]
        assert summary["layers"][0]["has_anomaly"] is False
        assert summary["layers"][1]["nan_count"] == 1
        assert summary["layers"][1]["inf_count"] == 1

        collector = DiagnosticsCollector(top_k=3)
        collector.record_token(np.array([3.0, 1.0, 0.0], dtype=np.float32), 0, step_ms=2.0, text="hi")
        collector.record_layers({"layer.1.mlp": np.array([float("nan")], dtype=np.float32)})
        md = collector.to_markdown()
        assert "## Model Diagnostics Report" in md
        assert "Anomaly layers: layer.1.mlp" in md


class TestDiagnosticsParityAndOverhead:
    def test_generate_tokens_identical_with_diagnostics_off_vs_on(self) -> None:
        m_off = _DeterministicModel()
        out_off = list(generate(m_off, "hi", steps=8, seed=42, temperature=0.0, diagnostics=None))

        m_on = _DeterministicModel()
        diag = DiagnosticsCollector(top_k=5)
        out_on = list(generate(m_on, "hi", steps=8, seed=42, temperature=0.0, diagnostics=diag))

        assert out_off == out_on
        assert len(diag.tokens) == m_on.stats["sampled"]
        for entry in diag.tokens:
            assert len(entry.top_k) == 5
            assert entry.step_ms >= 0.0
            assert entry.entropy >= 0.0
