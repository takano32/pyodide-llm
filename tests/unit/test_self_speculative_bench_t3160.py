"""T3160.2.3: Draftless multi-token self-speculative benchmark & BW efficiency tests."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest
from engine.joint_head import JointHeadMultiTokenStats, JointSchemaHead
from engine.speculative import (
    BandwidthModelConfig,
    EagleDraftHead,
    MedusaDraftHead,
    benchmark_self_speculative,
    compare_self_speculative_modes,
    evaluate_self_speculative_bandwidth,
    expected_tokens_per_round,
    format_self_speculative_report,
    run_autoregressive_greedy,
)
from numpy.typing import NDArray


class _ToySelfSpecTarget:
    """Deterministic toy target model with KV rewind support and hidden-state access."""

    def __init__(self, vocab: int = 8, dim: int = 8, seed: int = 42) -> None:
        rng = np.random.default_rng(seed)
        self.vocab = vocab
        self.dim = dim
        self.emb = (rng.standard_normal((vocab, dim)) * 0.6).astype(np.float32)
        self.wcls = (rng.standard_normal((vocab, dim)) * 0.8).astype(np.float32)
        self._state: list[NDArray[np.float32]] = []
        self.kv_cache: dict[str, Any] = {"len": 0}

    def truncate_kv_cache(self, pos: int) -> None:
        del self._state[pos:]
        self.kv_cache["len"] = len(self._state)

    def _next_hidden(self, token: int, pos: int) -> NDArray[np.float32]:
        del self._state[pos:]
        prev = self._state[-1] if self._state else np.zeros(self.dim, dtype=np.float32)
        h = np.tanh(self.emb[int(token)] + 0.35 * prev).astype(np.float32)
        self._state.append(h)
        self.kv_cache["len"] = len(self._state)
        return h

    def hidden_state(self, token: int, pos: int) -> NDArray[np.float32]:
        saved = list(self._state)
        h = self._next_hidden(token, pos)
        self._state = saved
        self.kv_cache["len"] = len(self._state)
        return h

    def forward(self, token: int, pos: int) -> NDArray[np.float32]:
        h = self._next_hidden(token, pos)
        return (self.wcls @ h).astype(np.float32)

    def forward_many_logits(self, tokens: list[int], start_pos: int) -> list[NDArray[np.float32]]:
        return [self.forward(tok, start_pos + i) for i, tok in enumerate(tokens)]


@dataclass(frozen=True)
class _FakeQuestion:
    question_id: str
    question_type: int
    question_span: tuple[int, int]
    option_spans: tuple[tuple[int, int], ...]
    option_ids: tuple[str, ...]


@dataclass(frozen=True)
class _FakeRecord:
    questions: tuple[_FakeQuestion, ...]


def _make_joint_head(
    *,
    hidden_size: int = 8,
    width: int = 8,
    heads: int = 2,
    feedforward: int = 16,
    routing_layers: int = 1,
    layers: int = 1,
    num_types: int = 2,
    seed: int = 7,
) -> tuple[JointSchemaHead, dict[str, int]]:
    rng = np.random.default_rng(seed)

    def randn(shape: tuple[int, ...], scale: float = 0.2) -> NDArray[np.float32]:
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    weights: dict[str, NDArray[np.float32]] = {
        "hidden_norm.weight": np.ones(hidden_size, dtype=np.float32),
        "hidden_norm.bias": np.zeros(hidden_size, dtype=np.float32),
        "memory_projection.weight": randn((width, hidden_size)),
        "option_question_projection.weight": randn((width, hidden_size)),
        "option_context_projection.weight": randn((width, hidden_size)),
        "option_lexical_projection.weight": randn((width, hidden_size)),
        "question_projection.weight": randn((width, hidden_size)),
        "option_summary_norm.weight": np.ones(width, dtype=np.float32),
        "option_summary_norm.bias": np.zeros(width, dtype=np.float32),
        "global_projection.weight": randn((width, hidden_size)),
        "type_embedding.weight": randn((num_types, width)),
        "field_norm.weight": np.ones(width, dtype=np.float32),
        "field_norm.bias": np.zeros(width, dtype=np.float32),
        "option_norm.weight": np.ones(width, dtype=np.float32),
        "option_norm.bias": np.zeros(width, dtype=np.float32),
        "prior_logit_scale": np.array(0.0, dtype=np.float32),
        "joint_logit_scale": np.array(0.0, dtype=np.float32),
        "residual_gate": np.array(0.0, dtype=np.float32),
        "residual_scorer.0.weight": randn((feedforward, 4 * width)),
        "residual_scorer.0.bias": np.zeros(feedforward, dtype=np.float32),
        "residual_scorer.3.weight": randn((1, feedforward)),
        "residual_scorer.3.bias": np.zeros(1, dtype=np.float32),
    }

    for i in range(routing_layers):
        p = f"evidence_layers.{i}."
        weights[p + "query_norm.weight"] = np.ones(width, dtype=np.float32)
        weights[p + "query_norm.bias"] = np.zeros(width, dtype=np.float32)
        weights[p + "memory_norm.weight"] = np.ones(width, dtype=np.float32)
        weights[p + "memory_norm.bias"] = np.zeros(width, dtype=np.float32)
        weights[p + "attention.in_proj_weight"] = randn((3 * width, width))
        weights[p + "attention.in_proj_bias"] = np.zeros(3 * width, dtype=np.float32)
        weights[p + "attention.out_proj.weight"] = randn((width, width))
        weights[p + "attention.out_proj.bias"] = np.zeros(width, dtype=np.float32)
        weights[p + "feedforward_norm.weight"] = np.ones(width, dtype=np.float32)
        weights[p + "feedforward_norm.bias"] = np.zeros(width, dtype=np.float32)
        weights[p + "feedforward.0.weight"] = randn((feedforward, width))
        weights[p + "feedforward.0.bias"] = np.zeros(feedforward, dtype=np.float32)
        weights[p + "feedforward.3.weight"] = randn((width, feedforward))
        weights[p + "feedforward.3.bias"] = np.zeros(width, dtype=np.float32)

    for i in range(layers):
        p = f"layers.{i}."
        for norm in ("norm1", "norm2", "norm3"):
            weights[p + f"{norm}.weight"] = np.ones(width, dtype=np.float32)
            weights[p + f"{norm}.bias"] = np.zeros(width, dtype=np.float32)
        for attn in ("self_attn", "multihead_attn"):
            weights[p + f"{attn}.in_proj_weight"] = randn((3 * width, width))
            weights[p + f"{attn}.in_proj_bias"] = np.zeros(3 * width, dtype=np.float32)
            weights[p + f"{attn}.out_proj.weight"] = randn((width, width))
            weights[p + f"{attn}.out_proj.bias"] = np.zeros(width, dtype=np.float32)
        weights[p + "linear1.weight"] = randn((feedforward, width))
        weights[p + "linear1.bias"] = np.zeros(feedforward, dtype=np.float32)
        weights[p + "linear2.weight"] = randn((width, feedforward))
        weights[p + "linear2.bias"] = np.zeros(width, dtype=np.float32)

    cfg = {
        "hidden_size": hidden_size,
        "width": width,
        "routing_layers": routing_layers,
        "layers": layers,
        "heads": heads,
        "feedforward": feedforward,
    }
    return JointSchemaHead(weights, cfg), cfg


def test_bandwidth_model_exact_analytical_values() -> None:
    cfg = BandwidthModelConfig(
        model_weight_bytes=2_000_000_000,
        draft_head_bytes=50_000_000,
        kv_bytes_per_token=100_000,
        prompt_len=128,
        batch_verify_read_factor=1.0,
    )
    metrics = evaluate_self_speculative_bandwidth(
        emitted_tokens=16,
        rounds=4,
        acceptance_rate=0.75,
        draft_width=3,
        config=cfg,
    )
    assert metrics.baseline_passes == 16
    assert metrics.speculative_rounds == 4
    assert metrics.theoretical_tokens_per_round == pytest.approx(expected_tokens_per_round(0.75, k=3))
    assert metrics.measured_bw_amplification > 3.5
    assert metrics.theoretical_bw_amplification > 2.5
    assert 0.7 < metrics.weight_bytes_saved_ratio < 0.8
    assert metrics.bytes_per_emitted_token_speculative < metrics.bytes_per_emitted_token_baseline


def test_bandwidth_validation_errors() -> None:
    with pytest.raises(ValueError, match="model_weight_bytes"):
        BandwidthModelConfig(model_weight_bytes=0)
    with pytest.raises(ValueError, match="draft_head_bytes"):
        BandwidthModelConfig(model_weight_bytes=100, draft_head_bytes=-1)
    with pytest.raises(ValueError, match="batch_verify_read_factor"):
        BandwidthModelConfig(model_weight_bytes=100, batch_verify_read_factor=0.0)

    cfg = BandwidthModelConfig(model_weight_bytes=100)
    with pytest.raises(ValueError, match="emitted_tokens"):
        evaluate_self_speculative_bandwidth(
            emitted_tokens=-1, rounds=1, acceptance_rate=0.5, draft_width=2, config=cfg
        )
    with pytest.raises(ValueError, match="draft_width"):
        evaluate_self_speculative_bandwidth(
            emitted_tokens=4, rounds=2, acceptance_rate=0.5, draft_width=0, config=cfg
        )


def test_self_speculative_medusa_benchmark_and_mode_comparison() -> None:
    ref = _ToySelfSpecTarget()
    # Head 0 aligns with target lm_head; head 1 is slightly perturbed -> partial acceptance.
    medusa = MedusaDraftHead([ref.wcls, np.roll(ref.wcls, 1, axis=0)])
    prompt = [1, 3, 2]
    max_new = 10
    bw_cfg = BandwidthModelConfig(
        model_weight_bytes=1_000_000_000,
        draft_head_bytes=16_000_000,
        kv_bytes_per_token=64_000,
        prompt_len=len(prompt),
    )

    base_tokens, base_ms = run_autoregressive_greedy(_ToySelfSpecTarget(), prompt, max_new)
    assert len(base_tokens) == max_new
    assert base_ms >= 0.0

    results = compare_self_speculative_modes(
        _ToySelfSpecTarget,
        medusa,
        prompt,
        max_new,
        bandwidth_config=bw_cfg,
        modes=("chain", "tree"),
        top_k=2,
        max_tree_nodes=12,
        label_prefix="medusa",
    )
    assert len(results) == 2
    chain_res, tree_res = results

    for res in results:
        assert res.greedy_exact_match is True
        assert list(res.emitted_tokens) == base_tokens
        assert res.emitted == max_new
        assert res.accepted >= 1
        assert res.acceptance_rate > 0.0
        assert res.mean_accepted_tokens_per_step > 0.0
        assert res.mean_emitted_tokens_per_round > 1.0
        assert res.bandwidth.measured_bw_amplification > 1.0
        assert res.bandwidth.theoretical_bw_amplification > 1.0

    assert tree_res.accepted >= chain_res.accepted
    assert tree_res.tree_nodes_verified > 0

    # Determinism check
    repeat = benchmark_self_speculative(
        _ToySelfSpecTarget,
        medusa,
        prompt,
        max_new,
        bandwidth_config=bw_cfg,
        mode="tree",
        top_k=2,
        max_tree_nodes=12,
        label="medusa:tree",
    )
    assert repeat.emitted_tokens == tree_res.emitted_tokens
    assert repeat.accepted == tree_res.accepted
    assert repeat.rounds == tree_res.rounds
    assert repeat.bandwidth.measured_bw_amplification == pytest.approx(
        tree_res.bandwidth.measured_bw_amplification
    )

    report = format_self_speculative_report(results)
    assert "medusa:chain" in report
    assert "medusa:tree" in report
    assert "OK" in report


def test_self_speculative_eagle_benchmark_matches_greedy() -> None:
    ref = _ToySelfSpecTarget()
    rng = np.random.default_rng(19)
    fc = (rng.standard_normal((ref.dim, 2 * ref.dim)) * 0.25).astype(np.float32)
    eagle = EagleDraftHead(fc, ref.wcls, ref.emb, default_depth=3)
    bw_cfg = BandwidthModelConfig(model_weight_bytes=500_000_000, draft_head_bytes=20_000_000)

    res = benchmark_self_speculative(
        _ToySelfSpecTarget,
        eagle,
        [2, 0, 1],
        8,
        bandwidth_config=bw_cfg,
        mode="tree",
        top_k=2,
        max_tree_nodes=10,
        draft_depth=3,
        label="eagle:tree",
    )
    assert res.greedy_exact_match is True
    assert res.emitted == 8
    assert res.draft_width == 3
    assert res.rounds >= 1
    assert res.tokens_per_verify_pass >= 1.0


def test_joint_head_multi_token_benchmark_bw_efficiency() -> None:
    head, _ = _make_joint_head(hidden_size=8, width=8, heads=2, feedforward=16)
    rng = np.random.default_rng(5)
    hidden_states = rng.standard_normal((12, 8)).astype(np.float32)
    record = _FakeRecord(
        questions=(
            _FakeQuestion("q0", 0, (0, 2), ((2, 3), (3, 4)), ("a", "b")),
            _FakeQuestion("q1", 1, (4, 6), ((6, 7), (7, 8), (8, 9)), ("x", "y", "z")),
            _FakeQuestion("q2", 0, (9, 10), ((10, 11), (11, 12)), ("yes", "no")),
        )
    )
    lexical = [
        rng.standard_normal((2, 8)).astype(np.float32),
        rng.standard_normal((3, 8)).astype(np.float32),
        rng.standard_normal((2, 8)).astype(np.float32),
    ]

    assert head.param_count() > 0
    assert head.weight_bytes() == head.param_count() * 4

    logits, stats = head.benchmark_multi_token(
        hidden_states,
        record,
        lexical,
        backbone_weight_bytes=50_000_000,
        repeats=3,
    )
    assert isinstance(stats, JointHeadMultiTokenStats)
    assert len(logits) == 3
    assert stats.num_questions == 3
    assert stats.total_options == 7
    assert stats.backbone_passes == 1
    assert stats.autoregressive_equivalent_passes == 3
    assert stats.bw_amplification > 2.5
    assert 0.0 <= stats.mean_top1_confidence <= 1.0
    assert stats.mean_entropy >= 0.0
    assert stats.elapsed_ms >= 0.0

    with pytest.raises(ValueError, match="backbone_weight_bytes"):
        head.benchmark_multi_token(hidden_states, record, lexical, backbone_weight_bytes=-1)
    with pytest.raises(ValueError, match="repeats"):
        head.benchmark_multi_token(hidden_states, record, lexical, repeats=0)
