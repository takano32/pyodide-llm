"""T959.3: Deterministic unit tests for extended Python sampling controls.

Covers:
- T959.3.1: logit_bias and frequency_penalty on fixed logits (NumpySampler & KernelSampler)
- T959.3.2: Mirostat v2 and XTC distribution behavior & deterministic reproducibility
- T959.3.3: Streaming multi-token stop string matching across token boundaries with zero false positives
- T959.2.3: Safe normalization of out-of-range / invalid sampling parameters
"""
import numpy as np
import pytest
from engine.external import ON_GPU
from engine.generation import generate
from engine.sampler import (
    EXTRA_REFUSAL,
    KernelSampler,
    NumpySampler,
    Sampling,
    StopStringMatcher,
    apply_xtc,
    normalize_sampling_params,
)
from test_parts import kernels_in_numpy


# ------------------------------------------------------------------ T959.3.1: logit_bias & frequency_penalty
def test_logit_bias_shifts_fixed_logits_and_ignores_out_of_vocab():
    base = np.array([1.0, 2.0, 1.5, 0.5], dtype=np.float32)
    sampling = Sampling(temperature=0.0, logit_bias={"0": 5.0, 999: 100.0})
    assert sampling.logit_bias == ((0, 5.0), (999, 100.0))
    assert "logit_bias" in sampling.beyond(ON_GPU)

    for sampler in (NumpySampler(), KernelSampler(kernels_in_numpy(), base.size)):
        logits = base.copy()
        draw = sampler.drawing(sampling, np.random.default_rng(0))
        token = draw(logits, [0], [])
        assert token == 0
        assert np.isclose(logits[0], 6.0)
        assert np.isclose(logits[1], 2.0)


def test_logit_bias_can_suppress_top_token():
    base = np.array([5.0, 2.0, 1.0], dtype=np.float32)
    sampling = Sampling(temperature=0.0, logit_bias={0: -10.0})
    draw = NumpySampler().drawing(sampling, np.random.default_rng(0))
    assert draw(base.copy(), [0], []) == 1


def test_frequency_penalty_scales_with_written_count_not_prompt():
    base = np.array([3.0, 2.5, 1.0, 0.0], dtype=np.float32)
    sampling = Sampling(temperature=0.0, frequency_penalty=0.5)
    assert "frequency_penalty" in sampling.beyond(ON_GPU)

    for sampler in (NumpySampler(), KernelSampler(kernels_in_numpy(), base.size)):
        draw = sampler.drawing(sampling, np.random.default_rng(0))
        # Token 0 appeared 3 times in written -> -1.5 (3.0 -> 1.5)
        # Token 1 appeared 1 time in written -> -0.5 (2.5 -> 2.0) -> becomes argmax
        # Prompt-only history [2, 2, 2] must NOT be penalized
        logits = base.copy()
        token = draw(logits, [2, 2, 2, 0, 0, 0, 1], [0, 0, 0, 1])
        assert token == 1
        assert np.isclose(logits[0], 1.5)
        assert np.isclose(logits[1], 2.0)
        assert np.isclose(logits[2], 1.0)


# ------------------------------------------------------------------ T959.3.2: Mirostat v2 & XTC
def test_mirostat_v2_is_deterministic_and_adapts_entropy():
    logits = np.array([4.0, 3.8, 3.5, 3.0, 2.0, 1.0, 0.5, 0.0], dtype=np.float32)
    sampling_low_tau = Sampling(temperature=1.0, mirostat_mode=2, mirostat_tau=0.5, mirostat_eta=0.2)
    sampling_high_tau = Sampling(temperature=1.0, mirostat_mode=2, mirostat_tau=6.0, mirostat_eta=0.2)
    assert "mirostat_mode" in sampling_low_tau.beyond(ON_GPU)
    # Idle when temperature == 0.0 (greedy)
    assert Sampling(temperature=0.0, mirostat_mode=2).beyond(ON_GPU) == []

    # Determinism: same seed produces identical trajectory on both NumpySampler and KernelSampler
    def run_seq(sampler, sampling, seed=42, steps=16):
        draw = sampler.drawing(sampling, np.random.default_rng(seed))
        return [draw(logits.copy(), [0], []) for _ in range(steps)]

    seq_a = run_seq(NumpySampler(), sampling_low_tau, seed=123)
    seq_b = run_seq(NumpySampler(), sampling_low_tau, seed=123)
    seq_k = run_seq(KernelSampler(kernels_in_numpy(), logits.size), sampling_low_tau, seed=123)
    assert seq_a == seq_b == seq_k

    # Higher tau permits a wider variety of distinct tokens than very low tau
    low_unique = len(set(run_seq(NumpySampler(), sampling_low_tau, seed=7, steps=40)))
    high_unique = len(set(run_seq(NumpySampler(), sampling_high_tau, seed=7, steps=40)))
    assert high_unique >= low_unique


def test_xtc_excludes_top_choices_except_lowest_above_threshold():
    candidates = np.array([0, 1, 2, 3], dtype=np.int64)
    probs = np.array([0.45, 0.35, 0.15, 0.05], dtype=np.float64)
    # With threshold=0.10, tokens 0, 1, 2 are >= 0.10.
    # XTC (prob=1.0) must exclude 0 and 1, keeping 2 (lowest among >= threshold) and 3 (< threshold).
    kept_c, kept_p = apply_xtc(candidates, probs, 1.0, 0.10, np.random.default_rng(0))
    assert list(kept_c) == [2, 3]
    assert np.isclose(kept_p.sum(), 1.0)
    assert np.isclose(kept_p[0], 0.15 / 0.20)
    assert np.isclose(kept_p[1], 0.05 / 0.20)

    # Fewer than 2 tokens above threshold -> unchanged
    kept_c2, kept_p2 = apply_xtc(candidates, probs, 1.0, 0.40, np.random.default_rng(0))
    assert list(kept_c2) == [0, 1, 2, 3]
    assert np.allclose(kept_p2, probs)


def test_xtc_sampler_is_deterministic_and_excludes_top_tokens():
    # Tokens 0 and 1 have high probability (~0.45 each), token 2 (~0.09), token 3 (~0.01)
    logits = np.log(np.array([0.45, 0.45, 0.09, 0.01], dtype=np.float32))
    sampling = Sampling(temperature=1.0, topp=1.0, xtc_probability=1.0, xtc_threshold=0.2)
    assert "xtc_probability" in sampling.beyond(ON_GPU)

    draw_a = NumpySampler().drawing(sampling, np.random.default_rng(99))
    draw_b = NumpySampler().drawing(sampling, np.random.default_rng(99))
    draw_k = KernelSampler(kernels_in_numpy(), logits.size).drawing(sampling, np.random.default_rng(99))
    seq_a = [draw_a(logits.copy(), [0], []) for _ in range(20)]
    seq_b = [draw_b(logits.copy(), [0], []) for _ in range(20)]
    seq_k = [draw_k(logits.copy(), [0], []) for _ in range(20)]
    assert seq_a == seq_b == seq_k
    # Token 0 (highest above threshold alongside token 1) must be excluded when xtc_probability=1.0
    assert 0 not in seq_a


# ------------------------------------------------------------------ T959.3.3: Streaming stop strings
def test_stop_string_matcher_split_across_token_boundaries():
    matcher = StopStringMatcher(["END", "###"])
    out = []
    stopped = False
    for piece in ["Hello ", "wor", "ld E", "N", "D trailing", " never"]:
        emit, hit = matcher.feed(piece)
        if emit:
            out.append(emit)
        if hit:
            stopped = True
            break
    assert stopped is True
    assert matcher.matched == "END"
    assert "".join(out) == "Hello world "


def test_stop_string_matcher_false_alarm_and_flush():
    matcher = StopStringMatcher(["STOP"])
    out = []
    for piece in ["Hi ", "ST", "O", "X", " end", " ST"]:
        emit, hit = matcher.feed(piece)
        assert hit is False
        if emit:
            out.append(emit)
    out.append(matcher.flush())
    assert matcher.matched is None
    assert "".join(out) == "Hi STOX end ST"


def test_stop_string_matcher_picks_earliest_match():
    matcher = StopStringMatcher(["BBB", "AAA"])
    emit, hit = matcher.feed("prefix AAA middle BBB suffix")
    assert hit is True
    assert matcher.matched == "AAA"
    assert emit == "prefix "


def test_generate_respects_multi_token_stop_string():
    pieces = {0: b"", 1: b"Hello ", 2: b"E", 3: b"N", 4: b"D", 5: b" extra"}

    class FakeTokenizer:
        replaced = {}

        def encode(self, text, specials=(), bos=None):
            return []

        def decode(self, prev, tok, bos):
            return pieces[tok]

    class FakeModel:
        vocab_size = 6
        seq_len = 32
        bos = 0
        add_bos = True
        stop_tokens = frozenset()
        specials = {}
        tokenizer = FakeTokenizer()
        forward_many = None
        gpu_steps = None
        sampler = NumpySampler()
        _run = 0
        stats = {}
        _step = 0

        def forward(self, token, pos, need_logits=True):
            self._step += 1
            logits = np.full(self.vocab_size, -10.0, dtype=np.float32)
            nxt = min(self._step, 5)
            logits[nxt] = 10.0
            return logits

    model = FakeModel()
    out = "".join(generate(model, prompt="", steps=10, temperature=0.0, stop=["END"]))
    assert out == "Hello "
    # Stopped right when "D" completed "END", before generating token 5 (" extra")
    assert model._step == 4


# ------------------------------------------------------------------ T959.2.3: Validation & safe normalization
@pytest.mark.parametrize(
    "bad",
    [
        {"frequency_penalty": -0.1},
        {"frequency_penalty": float("nan")},
        {"mirostat_mode": 1},
        {"mirostat_tau": 0.0},
        {"mirostat_eta": -0.1},
        {"xtc_probability": 1.5},
        {"xtc_threshold": 0.0},
        {"xtc_threshold": 0.6},
        {"logit_bias": {-1: 1.0}},
        {"logit_bias": {0: float("inf")}},
        {"logit_bias": {"not_an_int": 1.0}},
    ],
)
def test_sampling_refuses_invalid_extended_params(bad):
    with pytest.raises(ValueError) as exc:
        Sampling(**bad)
    assert str(exc.value) == EXTRA_REFUSAL


def test_normalize_sampling_params_clamps_and_sanitizes():
    cleaned = normalize_sampling_params(
        {
            "temperature": -5.0,
            "topp": 2.5,
            "repetition_penalty": -1.0,
            "top_k": -10,
            "min_p": float("nan"),
            "presence_penalty": -2.0,
            "frequency_penalty": 9.0,
            "mirostat_mode": 1,
            "mirostat_tau": -3.0,
            "mirostat_eta": 5.0,
            "xtc_probability": 2.0,
            "xtc_threshold": 0.9,
            "logit_bias": {"-1": 5.0, "2": 200.0, "99": 1.0, "bad": 1.0, "1": float("nan")},
            "stop": ["", "END", "END", 123, "###"],
        },
        vocab_size=10,
    )
    assert cleaned["temperature"] == 0.0
    assert cleaned["topp"] == 1.0
    assert cleaned["repetition_penalty"] == 0.1
    assert cleaned["top_k"] == 0
    assert cleaned["min_p"] == 0.0
    assert cleaned["presence_penalty"] == 0.0
    assert cleaned["frequency_penalty"] == 2.0
    assert cleaned["mirostat_mode"] == 0
    assert cleaned["mirostat_tau"] == 0.1
    assert cleaned["mirostat_eta"] == 1.0
    assert cleaned["xtc_probability"] == 1.0
    assert cleaned["xtc_threshold"] == 0.5
    assert cleaned["logit_bias"] == ((2, 100.0),)
    assert cleaned["stop"] == ["END", "###"]
    # Normalized params (minus stop) must always construct a valid Sampling
    sampling_kwargs = {k: v for k, v in cleaned.items() if k != "stop"}
    Sampling(**sampling_kwargs)
