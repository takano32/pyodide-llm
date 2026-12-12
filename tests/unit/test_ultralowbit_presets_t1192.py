"""T1192: Quality evaluation and unit tests for 1-bit / 1.58-bit / 2-bit sampling presets."""
from __future__ import annotations

import numpy as np
import pytest
from engine.presets import (
    ULTRA_LOW_BIT_SAMPLING,
    PresetError,
    classify_quantization_tier,
    decode_preset_query,
    encode_preset_query,
    recommended_preset_for_quantization,
)
from engine.sampler import NumpySampler, Sampling


def _ngram_repetition_rate(tokens: list[int], n: int = 3) -> float:
    if len(tokens) < n:
        return 0.0
    grams = [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
    return 1.0 - (len(set(grams)) / len(grams))


def _simulate_loop_prone_generation(
    *,
    temperature: float,
    top_p: float,
    top_k: int,
    repeat_penalty: float,
    steps: int = 80,
    vocab: int = 128,
    seed: int = 2026,
) -> list[int]:
    """Simulate autoregressive generation with a loop-prone ultra-low-bit logit attractor."""
    rng = np.random.default_rng(seed)
    sampling = Sampling(
        temperature=temperature,
        topp=top_p,
        top_k=top_k,
        repetition_penalty=repeat_penalty,
    )
    draw = NumpySampler().drawing(sampling, rng)
    history: list[int] = [1, 2, 3]
    generated: list[int] = []
    # Base logits with a narrow 4-token high-probability attractor (classic ultra-low-bit loop):
    # Unpenalized attractor logit (5.9) edges out the valid contextual token (5.3),
    # while repeat_penalty >= 1.15 pushes visited attractor tokens below 5.3 (5.9 / 1.15 = 5.13).
    base = np.full(vocab, -2.0, dtype=np.float32)
    attractor = [10, 11, 12, 13]
    for step in range(steps):
        logits = base.copy()
        nxt = attractor[step % len(attractor)]
        logits[nxt] = 5.9
        # Valid contextual continuation tokens outside the attractor
        logits[20 + (step % 80)] = 5.3
        logits[21 + (step % 80)] = 4.9
        tok = int(draw(logits, history, generated))
        history.append(tok)
        generated.append(tok)
    return generated


@pytest.mark.parametrize(
    ("label", "expected_tier"),
    [
        ("IQ1_S", "1bit"),
        ("iq1_m", "1bit"),
        ("1-bit-model", "1bit"),
        ("BitNet-b1.58-2B", "1.58bit"),
        ("i2_s", "1.58bit"),
        ("TQ1_0", "1.58bit"),
        ("TQ2_0", "1.58bit"),
        ("ternary", "1.58bit"),
        ("Q2_K", "2bit"),
        ("IQ2_XXS", "2bit"),
        ("2-bit", "2bit"),
        ("Q4_K_M", "standard"),
        ("Q8_0", "standard"),
        ("int8", "standard"),
        ("", "standard"),
        (None, "standard"),
    ],
)
def test_classify_quantization_tier(label: str | None, expected_tier: str) -> None:
    assert classify_quantization_tier(label) == expected_tier


def test_ultra_low_bit_presets_monotonic_and_roundtrip() -> None:
    p1 = recommended_preset_for_quantization("IQ1_S", model="demo-iq1s", seed=7)
    p158 = recommended_preset_for_quantization("i2_s", model="demo-bitnet", seed=7)
    p2 = recommended_preset_for_quantization("Q2_K", model="demo-q2k", seed=7)
    pstd = recommended_preset_for_quantization("Q4_K_M", model="demo-q4", seed=7)

    # Lower bit-width => stricter repeat_penalty and more conservative temperature / top_k
    assert p1.repeat_penalty > p158.repeat_penalty > p2.repeat_penalty > pstd.repeat_penalty
    assert p1.temperature < p158.temperature < p2.temperature < pstd.temperature
    assert p1.top_k < p158.top_k < p2.top_k < pstd.top_k

    for preset in (p1, p158, p2, pstd):
        token = encode_preset_query(preset)
        assert decode_preset_query(token) == preset

    assert set(ULTRA_LOW_BIT_SAMPLING.keys()) == {"1bit", "1.58bit", "2bit", "standard"}


@pytest.mark.parametrize("quant", ["IQ1_S", "i2_s", "Q2_K"])
def test_ultra_low_bit_presets_reduce_loop_repetition_deterministically(quant: str) -> None:
    baseline = _simulate_loop_prone_generation(
        temperature=0.8,
        top_p=0.95,
        top_k=64,
        repeat_penalty=1.0,
        seed=2026,
    )
    preset = recommended_preset_for_quantization(quant, model=f"model-{quant}")
    tuned_a = _simulate_loop_prone_generation(
        temperature=preset.temperature,
        top_p=preset.top_p,
        top_k=preset.top_k,
        repeat_penalty=preset.repeat_penalty,
        seed=2026,
    )
    tuned_b = _simulate_loop_prone_generation(
        temperature=preset.temperature,
        top_p=preset.top_p,
        top_k=preset.top_k,
        repeat_penalty=preset.repeat_penalty,
        seed=2026,
    )
    assert tuned_a == tuned_b, "Sampling evaluation must be deterministic under fixed seed"

    base_rep = _ngram_repetition_rate(baseline, n=3)
    tuned_rep = _ngram_repetition_rate(tuned_a, n=3)
    assert tuned_rep < base_rep, f"{quant} preset failed to reduce 3-gram repetition ({tuned_rep:.3f} vs {base_rep:.3f})"
    assert len(set(tuned_a)) > len(set(baseline)), f"{quant} preset should avoid collapsing into narrow attractor loop"


def test_recommended_preset_rejects_invalid_model_name() -> None:
    with pytest.raises(PresetError):
        recommended_preset_for_quantization("i2_s", model="   ")
