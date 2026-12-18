"""Unit tests for src/python/engine/sampler_processors.py (T3135.3.2)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from engine.sampler_processors import (
    CAPPED_BASE,
    F32_MAX_LOG,
    MAX_STOP_STRING_CHARS,
    MAX_STOP_STRINGS,
    NOT_FINITE,
    REPETITION_WINDOW,
    StopStringMatcher,
    apply_frequency_penalty,
    apply_logit_bias,
    apply_logit_mask,
    apply_xtc,
    dry_cap,
    dry_penalties,
    dry_window,
    greedy,
    normalize_sampling_params,
    sample_mirostat_v2,
)


class _FixedRng:
    """Deterministic RNG stub returning a controlled sequence of floats in [0, 1)."""

    def __init__(self, values: list[float]) -> None:
        self._values = list(values)
        self._idx = 0

    def random(self) -> float:
        val = self._values[self._idx % len(self._values)]
        self._idx += 1
        return val


class TestDryHelpers:
    def test_dry_cap_below_or_equal_threshold_returns_zero(self) -> None:
        assert dry_cap(1.0) == 0
        assert dry_cap(0.5) == 0
        assert dry_cap(CAPPED_BASE) == 0

    def test_dry_cap_above_threshold_matches_float32_ratio(self) -> None:
        for base in (1.1, 1.75, 2.0, 10.0):
            expected = int(np.float32(F32_MAX_LOG) / np.float32(math.log(base)))
            assert dry_cap(base) == expected
            assert dry_cap(base) > 0

    def test_dry_window_modes(self) -> None:
        seq = [10, 20, 30, 40, 50]
        assert dry_window(seq, -1) == seq
        assert dry_window(seq, -5) == seq
        assert dry_window(seq, 0) == []
        assert dry_window(seq, 3) == [30, 40, 50]
        assert dry_window(seq, 10) == seq

    def test_dry_penalties_short_window_or_recent_breaker_returns_empty(self) -> None:
        assert dry_penalties([1, 2], set(), 0.8, 1.75, allowed=2) == {}
        assert dry_penalties([1, 2, 1, 2, 99, 1], {99}, 0.8, 1.75, allowed=2) == {}

    def test_dry_penalties_detects_longest_repeat_and_skips_breakers(self) -> None:
        # Window ends with [1, 2, 3]. Earlier occurrences:
        # - [1, 2, 3] followed by 4 (run=3)
        # - [2, 3] followed by 4 (run=2) -> longest for token 4 is 3
        # - [2, 3] followed by 99 (breaker) -> excluded
        window = [1, 2, 3, 4, 2, 3, 4, 2, 3, 99, 1, 2, 3]
        penalties = dry_penalties(window, {99}, multiplier=0.8, base=1.75, allowed=2)
        assert 99 not in penalties
        assert 4 in penalties
        assert penalties[4] == np.float32(0.8 * (1.75**1))

    def test_dry_penalties_z_algorithm_all_branches_and_cap(self) -> None:
        # Repeating pattern triggers Z-box reuse and extension branches
        window = [5] * 20
        penalties = dry_penalties(window, set(), multiplier=1.0, base=2.0, allowed=2)
        # Longest proper suffix matching prefix of reversed window has length 19; exponent = 19 - 2 = 17
        assert penalties[5] == np.float32(1.0 * (2.0**17))

        # Very large base triggers exponent cap (dry_cap(1e20) == 1)
        capped = dry_penalties([7] * 10, set(), multiplier=0.5, base=1e20, allowed=2)
        cap = dry_cap(1e20)
        assert cap == 1
        assert capped[7] == np.float32(0.5 * (1e20**cap))

        # Base == 1.0 (uncapped, most == 0) yields multiplier * 1.0
        flat = dry_penalties([3, 4, 5, 3, 4], set(), multiplier=0.75, base=1.0, allowed=2)
        assert flat[5] == np.float32(0.75)


class TestGreedyAndLogitModifiers:
    def test_greedy_returns_argmax_and_rejects_non_finite(self) -> None:
        logits = np.array([-1.5, 0.25, 3.5, 1.0], dtype=np.float32)
        assert greedy(logits) == 2

        with pytest.raises(ValueError, match="not finite"):
            greedy(np.array([1.0, np.nan, 2.0], dtype=np.float32))
        with pytest.raises(ValueError, match="not finite"):
            greedy(np.array([1.0, np.inf, 2.0], dtype=np.float32))
        with pytest.raises(ValueError, match="not finite"):
            greedy(np.array([-np.inf, -np.inf], dtype=np.float32))

    def test_apply_logit_mask_bool_and_float_and_errors(self) -> None:
        logits = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
        out = apply_logit_mask(logits, np.array([True, False, True, False]))
        assert out is logits
        assert np.array_equal(out, np.array([1.0, -np.inf, 3.0, -np.inf], dtype=np.float32))

        logits2 = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        add_mask = np.array([0.0, -np.inf, -0.5], dtype=np.float32)
        apply_logit_mask(logits2, add_mask)
        assert np.array_equal(logits2, np.array([1.0, -np.inf, 2.5], dtype=np.float32))

        with pytest.raises(ValueError, match="does not match"):
            apply_logit_mask(logits2, np.array([True, False]))
        with pytest.raises(ValueError, match="disallowed all tokens"):
            apply_logit_mask(logits2, np.array([False, False, False]))
        with pytest.raises(ValueError, match="disallowed all tokens"):
            apply_logit_mask(logits2, np.array([-np.inf, np.nan, np.inf], dtype=np.float32))

    def test_apply_frequency_penalty_window_and_noop(self) -> None:
        logits = np.array([5.0, 5.0, 5.0, 5.0], dtype=np.float32)
        assert apply_frequency_penalty(logits, [0, 1], 0.0) is logits
        assert np.all(logits == 5.0)
        assert apply_frequency_penalty(logits, [], 0.5) is logits
        assert np.all(logits == 5.0)

        # Put token 3 before the repetition window so it must be ignored
        written = [3] * 10 + [1] * (REPETITION_WINDOW - 2) + [2, 2]
        apply_frequency_penalty(logits, written, 0.25)
        assert logits[3] == np.float32(5.0)
        assert logits[1] == pytest.approx(5.0 - 0.25 * (REPETITION_WINDOW - 2))
        assert logits[2] == pytest.approx(5.0 - 0.5)
        assert logits[0] == np.float32(5.0)

    def test_apply_logit_bias_in_bounds_and_ignores_oob(self) -> None:
        logits = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        assert apply_logit_bias(logits, ()) is logits
        apply_logit_bias(logits, [(-1, 10.0), (0, 1.5), (2, -0.5), (3, 99.0)])
        assert np.allclose(logits, np.array([2.5, 2.0, 2.5], dtype=np.float32))


class TestXtcAndMirostat:
    def test_apply_xtc_noop_paths(self) -> None:
        cands = np.array([0, 1, 2], dtype=np.int64)
        probs = np.array([0.5, 0.3, 0.2], dtype=np.float64)

        # probability <= 0
        c, p = apply_xtc(cands, probs, 0.0, 0.1, _FixedRng([0.0]))
        assert np.array_equal(c, cands) and np.array_equal(p, probs)

        # single candidate
        c1, p1 = apply_xtc(np.array([0]), np.array([1.0]), 1.0, 0.1, _FixedRng([0.0]))
        assert np.array_equal(c1, np.array([0])) and np.array_equal(p1, np.array([1.0]))

        # rng >= xtc_probability
        c2, p2 = apply_xtc(cands, probs, 0.5, 0.1, _FixedRng([0.5]))
        assert np.array_equal(c2, cands) and np.array_equal(p2, probs)

        # fewer than 2 candidates >= threshold
        c3, p3 = apply_xtc(cands, probs, 1.0, 0.4, _FixedRng([0.0]))
        assert np.array_equal(c3, cands) and np.array_equal(p3, probs)

    def test_apply_xtc_excludes_top_keeps_lowest_above_threshold_and_renormalizes(self) -> None:
        cands = np.array([10, 20, 30, 40], dtype=np.int64)
        probs = np.array([0.45, 0.30, 0.20, 0.05], dtype=np.float64)
        kept_c, kept_p = apply_xtc(cands, probs, 1.0, 0.2, _FixedRng([0.0]))
        # Above threshold: 10 (0.45), 20 (0.30), 30 (0.20) -> keep 30 and below-threshold 40
        assert np.array_equal(kept_c, np.array([30, 40]))
        assert np.allclose(kept_p, np.array([0.20 / 0.25, 0.05 / 0.25]))
        assert kept_p.sum() == pytest.approx(1.0)

    def test_apply_xtc_tie_keeps_last_among_min_above_threshold(self) -> None:
        cands = np.array([1, 2, 3, 4], dtype=np.int64)
        probs = np.array([0.5, 0.2, 0.2, 0.1], dtype=np.float64)
        kept_c, kept_p = apply_xtc(cands, probs, 1.0, 0.2, _FixedRng([0.0]))
        assert np.array_equal(kept_c, np.array([3, 4]))
        assert np.allclose(kept_p, np.array([0.2 / 0.3, 0.1 / 0.3]))

    def test_sample_mirostat_v2_updates_mu_and_rejects_non_finite(self) -> None:
        with pytest.raises(ValueError, match="not finite"):
            sample_mirostat_v2(np.array([np.nan, 1.0], dtype=np.float32), 1.0, 5.0, 0.1, [10.0], _FixedRng([0.0]))
        assert "not finite" in NOT_FINITE

        # Uniform logits over 4 tokens: surprisal of each is 2.0 bits
        logits = np.zeros(4, dtype=np.float32)
        mu_state = [10.0]
        tok = sample_mirostat_v2(logits, temperature=1.0, tau=5.0, eta=0.1, mu_state=mu_state, rng=_FixedRng([0.3]))
        assert tok == 1
        # observed = -log2(0.25) = 2.0; mu_new = 10.0 - 0.1 * (2.0 - 5.0) = 10.3
        assert mu_state[0] == pytest.approx(10.3)

        # Very small mu_state keeps at least 1 token (the argmax) and clamps mu >= 0.0
        peaked = np.array([0.0, 5.0, 0.0], dtype=np.float32)
        mu_low = [0.0]
        tok_low = sample_mirostat_v2(peaked, temperature=1.0, tau=0.0, eta=1.0, mu_state=mu_low, rng=_FixedRng([0.5]))
        assert tok_low == 1
        assert mu_low[0] == 0.0


class TestStopStringMatcher:
    def test_inactive_and_sanitization(self) -> None:
        m = StopStringMatcher(None)
        assert not m.active
        assert m.feed("hello") == ("hello", False)
        assert m.flush() == ""

        # Deduplicates, ignores empty/non-str, truncates, and caps at MAX_STOP_STRINGS
        long_stop = "x" * (MAX_STOP_STRING_CHARS + 50)
        stops = ["", 123, "END", "END", long_stop] + [f"S{i}" for i in range(MAX_STOP_STRINGS + 5)]
        m2 = StopStringMatcher(stops)
        assert m2.active
        assert len(m2.stops) == MAX_STOP_STRINGS
        assert m2.stops[0] == "END"
        assert len(m2.stops[1]) == MAX_STOP_STRING_CHARS

    def test_streaming_holdback_false_prefix_and_flush(self) -> None:
        m = StopStringMatcher("STOP")
        assert m.feed("hello S") == ("hello ", False)
        assert m.feed("T") == ("", False)
        # 'X' breaks the partial prefix "ST" -> emits "STX"
        assert m.feed("X") == ("STX", False)
        # Trailing partial prefix held until flush
        assert m.feed("ok ST") == ("ok ", False)
        assert m.flush() == "ST"
        assert m.flush() == ""
        assert m.matched is None

    def test_earliest_match_across_chunks_and_multiple_stops(self) -> None:
        m = StopStringMatcher(["END", "FIN"])
        out1, hit1 = m.feed("abc E")
        assert (out1, hit1) == ("abc ", False)
        out2, hit2 = m.feed("ND and FIN")
        assert (out2, hit2) == ("", True)
        assert m.matched == "END"
        assert m.flush() == ""

        # Multiple stops in one piece: earliest index wins regardless of stop order
        m2 = StopStringMatcher(["LATER", "FIRST"])
        out, hit = m2.feed("prefix FIRST then LATER")
        assert (out, hit) == ("prefix ", True)
        assert m2.matched == "FIRST"


class TestNormalizeSamplingParams:
    def test_non_dict_returns_empty(self) -> None:
        assert normalize_sampling_params("invalid") == {}  # type: ignore[arg-type]
        assert normalize_sampling_params([]) == {}  # type: ignore[arg-type]

    def test_clamping_and_invalid_fallbacks(self) -> None:
        raw = {
            "temperature": 5.0,
            "topp": -0.5,
            "repetition_penalty": 50.0,
            "top_k": -7,
            "min_p": 2.0,
            "presence_penalty": 3.0,
            "frequency_penalty": -1.0,
            "mirostat_mode": 2,
            "mirostat_tau": 100.0,
            "mirostat_eta": 0.0,
            "xtc_probability": 1.5,
            "xtc_threshold": 0.9,
        }
        out = normalize_sampling_params(raw)
        assert out == {
            "temperature": 2.0,
            "topp": 0.0,
            "repetition_penalty": 10.0,
            "top_k": 0,
            "min_p": 1.0,
            "presence_penalty": 2.0,
            "frequency_penalty": 0.0,
            "mirostat_mode": 2,
            "mirostat_tau": 20.0,
            "mirostat_eta": 0.001,
            "xtc_probability": 1.0,
            "xtc_threshold": 0.5,
        }

        bad = {
            "temperature": True,
            "topp": "not-a-number",
            "repetition_penalty": False,
            "top_k": float("inf"),
            "min_p": float("nan"),
            "mirostat_mode": 1,
            "mirostat_tau": None,
            "mirostat_eta": True,
            "xtc_probability": "nan",
            "xtc_threshold": False,
        }
        out_bad = normalize_sampling_params(bad)
        assert out_bad == {
            "temperature": 0.0,
            "topp": 0.9,
            "repetition_penalty": 1.0,
            "top_k": 0,
            "min_p": 0.0,
            "mirostat_mode": 0,
            "mirostat_tau": 5.0,
            "mirostat_eta": 0.1,
            "xtc_probability": 0.0,
            "xtc_threshold": 0.1,
        }

    def test_logit_bias_and_stop_sanitization(self) -> None:
        raw = {
            "logit_bias": {
                " 2 ": 200.0,
                "0": -150.0,
                "-1": 1.0,
                "10": 5.0,
                "bad": 1.0,
                "3": float("nan"),
                "4": True,
            },
            "stop": ["\nUser:", "\nUser:", "", "x" * (MAX_STOP_STRING_CHARS + 10)],
        }
        out = normalize_sampling_params(raw, vocab_size=10)
        assert out["logit_bias"] == ((0, -100.0), (2, 100.0))
        assert out["stop"] == ["\nUser:", "x" * MAX_STOP_STRING_CHARS]

        # List-of-pairs logit_bias, single-string stop, and non-container fallbacks
        out2 = normalize_sampling_params(
            {"logit_bias": [(1, 2.5), (True, 1.0), ("only-one",)], "stop": "DONE"},
            vocab_size=5,
        )
        assert out2["logit_bias"] == ((1, 2.5),)
        assert out2["stop"] == ["DONE"]

        out3 = normalize_sampling_params({"logit_bias": 42, "stop": 99})
        assert out3["logit_bias"] == ()
        assert out3["stop"] == []
