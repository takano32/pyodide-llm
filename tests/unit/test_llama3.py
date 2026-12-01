# Llama 3 (T106): the llama3 kind of RoPE scaling, its pre-tokenizer (digits up to three at a time), ignore_merges,
# the BOS its chat template writes, and the special tokens of a chat template read from tokenizer.json.
# T532: the yarn frequencies TRANSFORMERS_YARN and TRANSFORMERS_YARN_KEYS are from ssig33/pyodide-llm's bddde105
# (MPL-2.0, ssig33 <mail@ssig33.com>), which took them from transformers 5.16.1.
import json
import math
import struct

import numpy as np
import pytest
from conftest import CORPUS, TEXTS, synthetic_weights
from llama2_convert import (
    Arrays,
    Conversion,
    check_config,
    gguf_model,
    gguf_read,
    normalize,
    rope_table,
    tokenizer_json_options,
)
from llm import Llama, Tokenizer, pretokenize, rope_frequencies, rope_magnitude
from made_up import unigram
from test_convert import converted, hugging_face, safetensors_file
from test_gguf import gguf_file

LLAMA3_PATTERN = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*"
                  r"|\s*[\r\n]+|\s+(?!\S)|\s+")
# config.json of Llama 3.2 1B Instruct (unsloth/Llama-3.2-1B-Instruct@5a8abab4)
SCALING = {"factor": 32.0, "high_freq_factor": 4.0, "low_freq_factor": 1.0, "original_max_position_embeddings": 8192,
           "rope_type": "llama3"}
# what llama.cpp's convert wrote as rope_freqs into bartowski/Llama-3.2-1B-Instruct-GGUF@067b946c (Q8_0): for
# head_size 64 and rope_theta 500000, the plain frequency over the scaled one, pair by pair. An implementation of
# the same formula independent of this one (transformers needs PyTorch, which this machine has not).
# config.json of deepseek-ai/deepseek-coder-1.3b-instruct@e063262d (T126)
LINEAR = {"factor": 4.0, "type": "linear"}
# config.json of prism-ml/Ternary-Bonsai-1.7B-unpacked@3aca8400 (T235)
YARN = {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 8192}
LLAMA_CPP_DIVISORS = [1.0] * 15 + [1.6513293, 3.2922628, 9.666731] + [32.0] * 14


def test_the_llama3_frequencies_are_llama_cpps():
    divisors = rope_frequencies(64, 500000.0) / rope_frequencies(64, 500000.0, SCALING)
    assert np.allclose(divisors, LLAMA_CPP_DIVISORS, rtol=1e-6)


def test_without_scaling_the_frequencies_are_what_they_were():
    assert np.array_equal(rope_frequencies(64, 10000.0), 1.0 / 10000.0 ** (np.arange(0, 64, 2) / 64))
    with pytest.raises(ValueError, match="dynamic"):
        rope_frequencies(64, 10000.0, {"rope_type": "dynamic", "factor": 4.0})


def test_the_linear_frequencies_are_the_plain_ones_over_the_factor():
    """T126 (deepseek-coder): positions divided by factor, which is every frequency divided by it"""
    assert np.allclose(rope_frequencies(64, 100000.0) / rope_frequencies(64, 100000.0, LINEAR), 4.0, rtol=1e-12)


def test_the_yarn_frequencies_are_transformers_and_llama_cpps():
    """T235, for Ternary-Bonsai 1.7B's heads of 128 and theta of 1e6. By hand, the pair that makes 32 turns in the
    original 8192 positions is 128 ln(8192 / (32 * 2 pi)) / (2 ln 1e6) = 17.17, rounded down, and the one that makes one
    turn 33.23, rounded up: the pairs up to 17 turn as before, from 34 on four times slower. Between them llama.cpp's
    rope_yarn() mixes the plain angle and the slowed one by 1 - (pair - 17) / (34 - 17), which is transformers'
    _compute_yarn_parameters with the two named the other way round. And the cos and sin are 0.1 ln 4 + 1 times
    longer (transformers' attention_factor; llama.cpp's mscale comes to the same), which nothing else scales."""
    divisors = rope_frequencies(128, 1e6) / rope_frequencies(128, 1e6, YARN)
    assert np.array_equal(divisors[:18], np.ones(18)) and np.allclose(divisors[34:], 4.0, rtol=1e-12)
    for pair in range(18, 34):
        plain = 1 - (pair - 17) / 17
        assert divisors[pair] == pytest.approx(1 / (0.25 * (1 - plain) + plain), rel=1e-12)
    assert rope_magnitude(YARN) == pytest.approx(1.1386294361, rel=1e-9)
    assert rope_magnitude(None) == rope_magnitude(SCALING) == rope_magnitude(LINEAR) == 1.0
    # a head so small that no pair makes 32 turns: the ramp begins at the first pair and ends at the last
    small = rope_frequencies(8, 10000.0) / rope_frequencies(8, 10000.0, {**YARN, "original_max_position_embeddings": 64})
    assert np.allclose(small, [1.0, 1 / (0.25 * 0.5 + 0.5), 4.0, 4.0], rtol=1e-12)


def transformers_yarn(head_dim, base, factor, original, attention_factor=None, mscale=None, mscale_all_dim=None,
                      beta_fast=None, beta_slow=None, truncate=True):
    """_compute_yarn_parameters of transformers 4.57.6 (modeling_rope_utils.py), transcribed line by line in float64:
    the inverse frequencies and the attention factor. Written for the review of T235, from the file, not from
    rope_frequencies(). T532: and the keys a config.json may add, as transformers 5.16.1 reads them (the same lines,
    which 5.16.1 keeps; its one change, a factor of None made of max_position_embeddings, check_config() refuses)."""
    dim = head_dim

    def get_mscale(scale, mscale=1):
        return 1.0 if scale <= 1 else 0.1 * mscale * math.log(scale) + 1.0

    def find_correction_dim(num_rotations, dim, base, max_position_embeddings):
        return (dim * math.log(max_position_embeddings / (num_rotations * 2 * math.pi))) / (2 * math.log(base))

    def find_correction_range(low_rot, high_rot, dim, base, max_position_embeddings, truncate):
        low = find_correction_dim(low_rot, dim, base, max_position_embeddings)
        high = find_correction_dim(high_rot, dim, base, max_position_embeddings)
        if truncate:
            low, high = math.floor(low), math.ceil(high)
        return max(low, 0), min(high, dim - 1)

    def linear_ramp_factor(low, high, dim):
        if low == high:
            high += 0.001
        return np.clip((np.arange(dim, dtype=np.float64) - low) / (high - low), 0, 1)

    if attention_factor is None:
        if mscale and mscale_all_dim:
            attention_factor = float(get_mscale(factor, mscale) / get_mscale(factor, mscale_all_dim))
        else:
            attention_factor = get_mscale(factor)
    beta_fast, beta_slow = beta_fast or 32, beta_slow or 1
    pos_freqs = base ** (np.arange(0, dim, 2, dtype=np.float64) / dim)
    low, high = find_correction_range(beta_fast, beta_slow, dim, base, original, truncate)
    extrapolation = 1 - linear_ramp_factor(low, high, dim // 2)
    return (1.0 / (factor * pos_freqs)) * (1 - extrapolation) + (1.0 / pos_freqs) * extrapolation, attention_factor, (low, high)


def llama_cpp_yarn(n_dims, base, factor, n_ctx_orig):
    """The same by the fork of llama.cpp that Ternary-Bonsai's GGUFs come with (88c4bc60), at position 1: ggml.c's
    ggml_rope_yarn_corr_dims(), ggml-cpu/ops.cpp's rope_yarn_ramp() and rope_yarn(), and the factor llama-context.cpp
    hands them (get_mscale(factor), taken out again by 1 / (1 + 0.1 ln factor) because rope_yarn() puts it in itself)."""
    freq_scale = 1.0 / factor
    corr_dim = lambda n_rot: n_dims * math.log(n_ctx_orig / (n_rot * 2 * math.pi)) / (2 * math.log(base))
    dims = (max(0, math.floor(corr_dim(32.0))), min(n_dims - 1, math.ceil(corr_dim(1.0))))
    angles, theta = [], 1.0
    for i0 in range(0, n_dims, 2):
        ramp = 1 - min(1, max(0, (i0 // 2 - dims[0]) / max(0.001, dims[1] - dims[0])))
        angles.append(freq_scale * theta * (1 - ramp) + theta * ramp)
        theta *= base ** (-2.0 / n_dims)
    attn_factor = (0.1 * math.log(factor) + 1.0) * (1.0 / (1.0 + 0.1 * math.log(factor)))
    return np.array(angles), attn_factor * (1.0 + 0.1 * math.log(1.0 / freq_scale)), dims


def test_the_yarn_frequencies_and_magnitude_are_those_of_transformers_and_llama_cpp_on_a_grid():
    """The review of T235: not one head of 128 and one of 8 (the test above) but 600 combinations of head size, theta,
    factor and original context, against the two code bases' own formulas: the same range of pairs (low, high), the
    same angle of every pair to 1e-12 (float64 against float64), and the same magnitude. (T246's review: 5e6 too, the
    Ternary Bonsai 4B's theta; its 8B's 1e6 with 16384 was in the grid.)"""
    for head, base, factor, original in ((h, b, f, o) for h in (8, 64, 96, 128, 256) for b in (1e4, 5e5, 1e6, 5e6, 1e7)
                                         for f in (1.5, 2.0, 4.0, 8.0, 32.0) for o in (64, 2048, 8192, 16384, 32768, 131072)):
        scaling = {"rope_type": "yarn", "factor": factor, "original_max_position_embeddings": original}
        from_transformers, magnitude, dims = transformers_yarn(head, base, factor, original)
        from_llama_cpp, scale, same_dims = llama_cpp_yarn(head, base, factor, original)
        assert dims == same_dims, (head, base, factor, original)
        assert np.allclose(rope_frequencies(head, base, scaling), from_transformers, rtol=1e-12, atol=0), (head, base, factor, original)
        assert np.allclose(rope_frequencies(head, base, scaling), from_llama_cpp, rtol=1e-12, atol=0), (head, base, factor, original)
        assert rope_magnitude(scaling) == pytest.approx(magnitude, rel=1e-14)
        assert rope_magnitude(scaling) == pytest.approx(scale, rel=1e-14)


# T532: what else a yarn may say, each on a grid against the transcription of transformers (float64 against float64)
YARN_SETTINGS = {"attention_factor": {"attention_factor": 1.2}, "mscale": {"mscale": 0.707, "mscale_all_dim": 1.0},
                 "mscale_all_dim": {"mscale": 1.0, "mscale_all_dim": 0.707}, "both mscales of 1": {"mscale": 1.0, "mscale_all_dim": 1.0},
                 "mscale alone": {"mscale": 0.707}, "beta_fast": {"beta_fast": 16}, "beta_slow": {"beta_slow": 2},
                 "both betas": {"beta_fast": 64, "beta_slow": 0.5}, "truncate off": {"truncate": False},
                 "truncate off, betas": {"truncate": False, "beta_fast": 16, "beta_slow": 2},
                 # gpt-oss's (beta 32 and 1 said, truncate off) and Olmo 3's (its attention_factor): families this
                 # converter does not read, but the numbers a config.json writes
                 "gpt-oss": {"beta_fast": 32.0, "beta_slow": 1.0, "truncate": False},
                 "olmo 3": {"attention_factor": 1.2079441541679836, "beta_fast": 32.0, "beta_slow": 1.0}}


@pytest.mark.parametrize("settings", YARN_SETTINGS)
def test_the_yarn_settings_are_those_of_transformers_on_a_grid(settings):
    """T532: the bounds by beta_fast and beta_slow (where they are not 32 and 1), unrounded where truncate is false,
    and the magnitude by attention_factor, or by the ratio of the two mscales where both are said."""
    said = YARN_SETTINGS[settings]
    for head, base, factor, original in ((h, b, f, o) for h in (8, 64, 128, 256) for b in (1e4, 1e6, 5e6)
                                         for f in (1.0, 1.5, 4.0, 32.0) for o in (64, 4096, 8192, 32768)):
        scaling = {"rope_type": "yarn", "factor": factor, "original_max_position_embeddings": original, **said}
        expected, magnitude, _ = transformers_yarn(head, base, factor, original, **said)
        assert np.allclose(rope_frequencies(head, base, scaling), expected, rtol=1e-12, atol=0), (head, base, factor, original)
        assert rope_magnitude(scaling) == pytest.approx(magnitude, rel=1e-14)


# T532: the values ssig33/pyodide-llm's bddde105 took from transformers 5.16.1's _compute_yarn_parameters (PyTorch 2.14,
# float32) for Ternary-Bonsai 1.7B's heads (128, theta 1e6): its own config.json, and the same with the other keys.
# Another implementation's numbers than the transcription above, which a misreading of the file could share
YARN_KEYS = {**YARN, "original_max_position_embeddings": 16384, "beta_fast": 16, "beta_slow": 2, "truncate": False}
FAST = [1.0, 0.805842221, 0.649381638, 0.523299158, 0.421696514, 0.339820832, 0.273841977, 0.220673397, 0.177827939,
        0.143301263, 0.115478203, 0.0930572003, 0.0749894157, 0.0604296438, 0.0486967526, 0.0392418988, 0.0316227786,
        0.0254829675]
SLOW = [0.000162345415, 0.000130824774, 0.000105424122, 8.49552089e-05, 6.84604893e-05, 5.51683552e-05, 4.44569851e-05,
        3.58253164e-05, 2.88695483e-05, 2.32643015e-05, 1.87473561e-05, 1.51074091e-05, 1.21741887e-05, 9.81047469e-06,
        7.90569356e-06, 6.37074163e-06, 5.13381246e-06, 4.13704265e-06, 3.33380353e-06, 2.68651957e-06, 2.16491094e-06,
        1.74457659e-06, 1.40585337e-06, 1.13289593e-06, 9.1293532e-07, 7.35681795e-07, 5.92843435e-07, 4.7773824e-07,
        3.84981632e-07, 3.10234441e-07]
TRANSFORMERS_YARN = FAST + [0.0196292847, 0.0150880395, 0.0115702599, 0.00884971209, 0.00674942741, 0.00513110729,
                            0.00388677069, 0.00293220137, 0.0022017851, 0.00164446514, 0.00122056005, 0.000899271923,
                            0.000656733348, 0.000474476255, 0.000338235288, 0.000237012428] + SLOW
TRANSFORMERS_YARN_KEYS = FAST + [0.0205352511, 0.0165481716, 0.0133352149, 0.0107460786, 0.00865964312, 0.00697830599,
                                 0.00544650853, 0.00403620768, 0.00296823028, 0.00216281135, 0.00155825494, 0.00110692508,
                                 0.000772111875, 0.000525583862, 0.000345679902, 0.000215822452] + SLOW


@pytest.mark.parametrize("scaling, expected", [(YARN, TRANSFORMERS_YARN), (YARN_KEYS, TRANSFORMERS_YARN_KEYS)],
                         ids=["bonsai", "keys"])
def test_the_yarn_frequencies_are_what_transformers_printed(scaling, expected):
    """T532: float32 against float64, so to 3e-7; and the magnitude 0.1 ln 4 + 1 for both, attention_factor where said."""
    assert np.allclose(rope_frequencies(128, 1e6, scaling), expected, rtol=3e-7, atol=0)
    assert rope_magnitude(scaling) == pytest.approx(1.138629436111989, rel=1e-15)
    assert rope_magnitude({**scaling, "attention_factor": 1.5}) == 1.5


def test_a_yarns_attn_factor_multiplies_its_magnitude():
    """T259: DeepSeek-R1-0528-Qwen3-8B's attn_factor, 1 / (0.1 ln 4 + 1), is read as vLLM 0.9 and SGLang read it: cos
    and sin times (0.1 ln(factor) + 1) times it, 1 for that model (transformers drops it: 1.1386). As the
    attention_factor the tables read, and the angles are yarn's as before. Twice is once."""
    config, weights = synthetic_weights()
    _, published = hugging_face(config, weights, True)
    said = normalize({**published, "rope_scaling": {**YARN, "attn_factor": 0.8782488562869419}})
    assert said["rope_scaling"] == {**YARN, "attention_factor": pytest.approx(1.0, abs=1e-15)}
    assert normalize(said) == said
    assert rope_magnitude(said["rope_scaling"]) == pytest.approx(1.0, abs=1e-15)
    half = normalize({**published, "rope_scaling": {**YARN, "attn_factor": 0.5}})["rope_scaling"]
    assert rope_magnitude(half) == pytest.approx(0.5 * rope_magnitude(YARN), abs=1e-15)
    head = config["dim"] // config["n_heads"]
    assert np.array_equal(rope_frequencies(head, 10000.0, half), rope_frequencies(head, 10000.0, YARN))


def test_only_the_kinds_of_scaling_the_tables_know_are_let_through():
    config, weights = synthetic_weights()
    _, published = hugging_face(config, weights, True)
    check_config({**published, "rope_scaling": SCALING})
    check_config({**published, "rope_scaling": LINEAR})
    check_config({**published, "rope_scaling": YARN})
    for kind in ("dynamic", "longrope"):
        with pytest.raises(ValueError, match="RoPE scaling"):
            check_config({**published, "rope_scaling": {"rope_type": kind, "factor": 2.0}})
    # T532: what else transformers reads of a yarn goes through; T235: the rest is refused rather than dropped without
    # a word (attn_factor: DeepSeek-R1-0528-Qwen3-8B's, which transformers drops and vLLM and llama.cpp multiply by;
    # finetuned: NousResearch's Yarn-Llama-2's), and so is a setting of the wrong type
    for key, value in (("attention_factor", 1.2), ("mscale", 1.0), ("mscale_all_dim", 0.707), ("beta_fast", 16),
                       ("beta_slow", 2), ("truncate", False)):
        check_config({**published, "rope_scaling": {**YARN, key: value}})
    for key, value in (("attn_factor", 0.8782488562869419), ("finetuned", True), ("extrapolation_factor", 1.0)):
        with pytest.raises(ValueError, match=f"yarn RoPE scaling sets {key}, which"):
            check_config({**published, "rope_scaling": {**YARN, key: value}})
    # T259: attn_factor alone is read (normalize(): the magnitude times it, as vLLM, SGLang and llama.cpp read it); with
    # an attention_factor or an mscale, where those engines part ways, it is refused as before
    check_config(normalize({**published, "rope_scaling": {**YARN, "attn_factor": 0.8782488562869419}}))
    for also in ({"attention_factor": 1.2}, {"mscale": 1.0, "mscale_all_dim": 0.707}, {"mscale": 0.707}):
        with pytest.raises(ValueError, match="yarn RoPE scaling sets attn_factor, which"):
            check_config(normalize({**published, "rope_scaling": {**YARN, "attn_factor": 0.5, **also}}))
    for key, value in (("truncate", 0), ("beta_fast", "16"), ("attention_factor", -1.0), ("mscale", True)):
        with pytest.raises(ValueError, match=f"yarn RoPE scaling sets {key} to"):
            check_config({**published, "rope_scaling": {**YARN, key: value}})
    # a factor left out is refused (transformers' KeyError), and so is an original context of null; T541: an original
    # context left out is the model's (normalize(): transformers' standardize_rope_params())
    for scaling in ({key: value for key, value in YARN.items() if key != "factor"},
                    {**YARN, "original_max_position_embeddings": None}):
        with pytest.raises(ValueError, match="names no factor or no original context"):
            check_config(normalize({**published, "rope_scaling": scaling}))
    without = {key: value for key, value in YARN.items() if key != "original_max_position_embeddings"}
    check_config(normalize({**published, "rope_scaling": without}))


# T541: what transformers 5.16.1 makes of a yarn's factor and original context (standardize_rope_params() and
# _compute_yarn_parameters()), written out: (what config.json says, besides max_position_embeddings 32768) -> (the
# factor, the original context) the tables are made of
YARN_CONTEXTS = [
    ({"rope_scaling": YARN}, (4.0, 8192)),  # as said
    ({"rope_scaling": {**YARN, "factor": 2.0}}, (2.0, 8192)),  # the factor said wins over 32768 / 8192 (a warning)
    ({"rope_scaling": {**YARN, "factor": None}}, (4.0, 8192)),  # a factor of null: 32768 / 8192
    ({"rope_scaling": {**YARN, "factor": None, "original_max_position_embeddings": 4096}}, (8.0, 4096)),
    # an original context at the top level is not read (LlamaConfig sets it after the standardizing; only Phi-3's
    # config, which no family here is, puts it over the scaling's own)
    ({"rope_scaling": {**YARN, "factor": None}, "original_max_position_embeddings": 2048}, (4.0, 8192)),
    ({"rope_scaling": YARN, "original_max_position_embeddings": 2048}, (4.0, 8192)),
    # no original context: the model's, which makes a factor of null 1
    ({"rope_scaling": {"rope_type": "yarn", "factor": 4.0}}, (4.0, 32768)),
    ({"rope_scaling": {"type": "yarn", "factor": None}}, (1.0, 32768)),
    # transformers 5's rope_parameters
    ({"rope_parameters": {"rope_type": "yarn", "rope_theta": 1e6, "factor": None, "original_max_position_embeddings": 8192}},
     (4.0, 8192)),
]


@pytest.mark.parametrize("said, made", YARN_CONTEXTS)
def test_a_yarns_factor_and_original_context_are_those_transformers_makes(said, made):
    config, weights = synthetic_weights()
    _, published = hugging_face(config, weights, True)
    published = {**published, "max_position_embeddings": 32768, **said}
    normalized = normalize(published)
    scaling = normalized["rope_scaling"]
    assert (scaling["factor"], scaling["original_max_position_embeddings"]) == made
    assert normalize(normalized) == normalized  # twice is once
    check_config(normalized)
    # the tables are those of the factor and the original context written out
    written = {"rope_type": "yarn", "factor": made[0], "original_max_position_embeddings": made[1]}
    assert np.array_equal(rope_frequencies(64, 1e4, scaling), rope_frequencies(64, 1e4, written))
    assert rope_magnitude(scaling) == rope_magnitude(written)


def test_a_yarn_a_family_makes_of_its_own_names_is_left_as_it_makes_it():
    """T541: a PLaMo 3's model reads its own flat keys, not transformers' rope_parameters: no original context is
    put in where its initial_context_length is null (tests/unit/test_plamo3.py's REFUSED refuses it)."""
    from test_plamo3 import plamo3_model
    _, config = plamo3_model()
    scaling = normalize({**config, "rope_scaling_factor": 4.0, "initial_context_length": None})["rope_scaling"]
    assert scaling["original_max_position_embeddings"] is None and scaling["factor"] == 4.0


def llama3(max_seq_len=64, scaling=None):
    """A small Llama with Llama 3's scaling (a short original context, so that all three bands are there)."""
    config, weights = synthetic_weights(n_kv_heads=2)
    tensors, published = hugging_face(config, weights, True)
    published = {**published, "rope_theta": 500000.0,
                 "rope_scaling": scaling or {**SCALING, "original_max_position_embeddings": 32}}
    return config, tensors, published


@pytest.mark.parametrize("scaling", [None, LINEAR, {**YARN, "original_max_position_embeddings": 32},
                                     {**YARN, "original_max_position_embeddings": 32, "attention_factor": 1.2,
                                      "beta_fast": 16, "beta_slow": 2, "truncate": False}],
                         ids=["llama3", "linear", "yarn", "yarn-settings"])
def test_the_file_and_the_engine_make_the_same_scaled_tables(scaling):
    """float32 files hold the tables (the converter makes them), int8 files do not (the engine does): the two must
    agree, and the engine needs rope_scaling from the options for that (T72's lesson: test the options' path).
    yarn's tables are also longer by its magnitude (T235), in both: the cos of position 0 says it, and every row's cos
    and sin together (the review of T235: the cos at 0 does not see a sin that was left out, in the file and in the engine
    alike, as one shared helper written wrong would)."""
    config, tensors, published = llama3(scaling=scaling)
    file = safetensors_file(tensors)
    size = struct.unpack("<Q", file[:8])[0]
    vocabulary = unigram(config["vocab_size"])
    tables = {}
    for dtype in ("float32", "int8"):
        conversion = Conversion(file[8:8 + size].decode(), 8 + size, json.dumps(published), vocabulary, "tokenizer.json",
                                dtype=dtype, max_seq_len=config["seq_len"])
        conversion.feed(file)
        conversion.finish()
        options = conversion.options
        assert options["rope_scaling"] == published["rope_scaling"]
        llama = Llama(bytes(conversion.checkpoint), bytes(conversion.tokenizer), dtype=options["dtype"],
                      rope_theta=options["rope_theta"], rope_scaling=options["rope_scaling"], tokenizer_kind="unigram")
        tables[dtype] = llama.freq_cis_real, llama.freq_cis_imag
    header = struct.unpack_from("<7i", converted(Arrays(tensors), published, "float32"), 0)
    plain = rope_table({**published, "rope_scaling": None}, header, 0)
    assert not np.allclose(tables["float32"][0], plain), "the scaling changes the table"
    for which in (0, 1):
        assert np.allclose(tables["int8"][which], tables["float32"][which], atol=1e-6)
    magnitude = rope_magnitude(published["rope_scaling"])
    assert (magnitude > 1.13) is (published["rope_scaling"].get("rope_type") == "yarn")
    for dtype in ("float32", "int8"):
        assert np.all(tables[dtype][0][0] == np.float32(magnitude))
        # every pair of every position is turned and scaled: cos^2 + sin^2 is the magnitude squared, in both tables
        assert np.allclose(np.hypot(tables[dtype][0], tables[dtype][1]), magnitude, atol=1e-6, rtol=0)


def test_llama3_pretokenizer_follows_the_pattern():
    regex = pytest.importorskip("regex", reason="pip install regex to check the pattern itself")
    for text in TEXTS + ["12345678", " 1234 ", "x9999y", "٣٤٥٦"]:
        assert pretokenize(text, "llama3") == regex.findall(LLAMA3_PATTERN, text)


def real_bpe(ignore_merges):
    """A byte-level BPE with Llama 3's pattern, trained here, with ignore_merges on or off."""
    tokenizers = pytest.importorskip("tokenizers", reason="pip install tokenizers to check against the real one")
    from tokenizers import Tokenizer as Real
    from tokenizers import decoders, models, pre_tokenizers, trainers
    real = Real(models.BPE(ignore_merges=ignore_merges))
    real.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(tokenizers.Regex(LLAMA3_PATTERN), behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
    real.decoder = decoders.ByteLevel()
    real.train_from_iterator([CORPUS] * 8, trainers.BpeTrainer(
        vocab_size=900, special_tokens=["<|begin_of_text|>"], initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    spec = json.loads(real.to_str())
    # a word the merges cannot make: in the vocabulary, but its merge is gone (588 of Llama 3's words are so)
    word = "".join(llama2_convert_chars("Pyodide"))
    spec["model"]["merges"] = [merge for merge in spec["model"]["merges"]
                               if (merge if isinstance(merge, str) else " ".join(merge)).replace(" ", "") != word]
    spec["model"]["ignore_merges"] = ignore_merges
    return Real.from_str(json.dumps(spec)), spec


def llama2_convert_chars(text):
    from llm import BYTE_CHARS
    return [BYTE_CHARS[byte] for byte in text.encode("utf-8")]


@pytest.mark.parametrize("ignore_merges", [False, True])
@pytest.mark.parametrize("text", TEXTS + ["Pyodide", " Pyodide", "12345"])
def test_matches_the_real_tokenizer(ignore_merges, text):
    real, spec = real_bpe(ignore_merges)
    options = tokenizer_json_options(spec)
    assert options["pretokenizer"] == "llama3" and options["ignore_merges"] is ignore_merges
    vocab_size = real.get_vocab_size()
    from llama2_convert import tokenizer_bin, tokenizer_json_pieces
    mine = Tokenizer(tokenizer_bin(list(tokenizer_json_pieces(spec)), vocab_size), vocab_size, kind="bytebpe",
                     pretokenizer="llama3", ignore_merges=ignore_merges)
    assert mine.encode(text) == real.encode(text, add_special_tokens=False).ids


def test_ignore_merges_makes_a_difference_here():
    """So that the test above tests something: the word the merges cannot make is one token only with the flag."""
    assert len(real_bpe(False)[0].encode("Pyodide", add_special_tokens=False).ids) > 1
    assert len(real_bpe(True)[0].encode("Pyodide", add_special_tokens=False).ids) == 1


CHATML = ("{% for message in messages %}{{ '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>' + '\\n' }}"
          "{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}")


def test_the_special_tokens_of_the_template_go_to_the_engine():
    """T73's leftover: with ?hf= the template's <|im_start|> was spelled out letter by letter."""
    config, weights = synthetic_weights(vocab_size=300)
    tensors, published = hugging_face(config, weights, True)
    file = safetensors_file(tensors)
    size = struct.unpack("<Q", file[:8])[0]
    vocab = {"w": 0, "x": 1, "wx": 2, **{f"w{i}": i + 2 for i in range(1, 295)}}
    specials = {"<|im_start|>": 297, "<|im_end|>": 298, "<|unused|>": 299}
    vocabulary = json.dumps({"added_tokens": [{"id": id, "content": text, "special": True} for text, id in specials.items()],
                             "model": {"type": "BPE", "vocab": {**vocab, **specials}, "merges": ["w x"]},
                             "pre_tokenizer": {"type": "ByteLevel"}}).encode()
    conversion = Conversion(file[8:8 + size].decode(), 8 + size, json.dumps(published), vocabulary, "tokenizer.json",
                            dtype="int8", max_seq_len=config["seq_len"],
                            tokenizer_config=json.dumps({"chat_template": CHATML, "bos_token": "<|im_start|>"}))
    assert conversion.options["specials"] == ["<|im_start|>", "<|im_end|>"]
    tokenizer = Tokenizer(bytes(conversion.tokenizer), config["vocab_size"], kind="bytebpe")
    assert tokenizer.encode("<|im_start|>wx<|im_end|>", conversion.options["specials"]) == [297, 2, 298]


def test_a_llama3_gguf_splits_like_llama3_and_refuses_the_rope_freqs_table():
    config, weights = synthetic_weights()
    tensors, published = hugging_face(config, weights, True)
    file, _ = gguf_file(tensors, published, config["vocab_size"], pre="llama-bpe")
    conversion = Conversion.from_gguf(file, dtype="int8", max_seq_len=1 << 20)
    assert conversion.options["pretokenizer"] == "llama3" and conversion.options["ignore_merges"] is True
    metadata, found, base = gguf_read(file)
    with pytest.raises(ValueError, match="rope_freqs"):
        gguf_model(metadata, {**found, "rope_freqs.weight": {"type": 0, "shape": [4], "offset": 0}}, base)


def transformers5(published):
    """The same config.json as transformers 5 saves it: rope_theta, rope_scaling and GPT-NeoX's rotary_pct and
    rotary_emb_base go into one rope_parameters (seen with transformers 5.12.1's LlamaConfig, Qwen2Config and
    GPTNeoXConfig)."""
    old = dict(published)
    theta, base = old.pop("rope_theta", None), old.pop("rotary_emb_base", None)
    rope = {"rope_theta": theta or base or 10000.0, "rope_type": "default", **(old.pop("rope_scaling", None) or {})}
    if "rotary_pct" in old:
        rope["partial_rotary_factor"] = old.pop("rotary_pct")
    return {**old, "rope_parameters": rope}


def options_of(tensors, published, dtype, max_seq_len):
    file = safetensors_file(tensors)
    size = struct.unpack("<Q", file[:8])[0]
    vocabulary = unigram(published["vocab_size"])
    conversion = Conversion(file[8:8 + size].decode(), 8 + size, json.dumps(published), vocabulary, "tokenizer.json",
                            dtype=dtype, max_seq_len=max_seq_len)
    conversion.feed(file)
    conversion.finish()
    return bytes(conversion.checkpoint), conversion.options


@pytest.mark.parametrize("family", ["llama3", "theta", "neox"])
def test_a_config_of_transformers_5_converts_as_the_old_one(family):
    """The float32 file holds the RoPE tables (theta, the scaling, the rotated width): the same bytes and the same
    options from either spelling, for the float32 and the int8 files."""
    from test_neox import POSITIONS, neox_model
    if family == "neox":
        tensors, published = neox_model(0.25, True)
        max_seq_len = POSITIONS
    else:
        config, tensors, published = llama3()
        max_seq_len = config["seq_len"]
        if family == "theta":
            published = {**published, "rope_theta": 1000000.0}
            del published["rope_scaling"]
    for dtype in ("float32", "int8"):
        assert options_of(tensors, transformers5(published), dtype, max_seq_len) == options_of(tensors, published, dtype, max_seq_len)
    if family != "neox":
        # and the tables do differ from the ones of theta 10000 unscaled, which is what an unread one got
        plain = {key: value for key, value in published.items() if key not in ("rope_theta", "rope_scaling")}
        assert options_of(tensors, plain, "float32", max_seq_len)[0] != options_of(tensors, published, "float32", max_seq_len)[0]
