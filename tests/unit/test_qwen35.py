"""Qwen3.5's hybrid attention (T229): a Qwen3 most of whose layers are Gated DeltaNet ("linear attention") layers,
which keep a state of a fixed size where the others keep keys and values, and whose full-attention layers gate
their output.

The reference (conftest.naive_qwen35_logits) is written from the Hugging Face tensors the way transformers computes
them, so it checks the converter (q and its gate in one matrix, RoPE over the first part of a head, norms stored
around zero, the taps of the convolution, A_log) and the engine together. tests/reference/reference_qwen35.py holds that
reference, and the engine, to transformers itself (CI: PyTorch is not on the development machine)."""
import hashlib
import json
import struct
from pathlib import Path

import llama2_convert
import numpy as np
import pytest
from conftest import naive_qwen35_logits, pack_tokenizer, qwen35_model, tiny_vocab
from engine.layout import GATED_DELTA
from llama2_convert import (
    Safetensors,
    check_config,
    checkpoint_form,
    checkpoint_size,
    family_of,
    head_size,
    normalize,
    rotary_dim,
    transformed,
)
from llm import FORM, Llama, checkpoint_dtype, form_of, linear_form, slots_of
from made_up import unigram
from test_convert import converted, reader, safetensors_file, streamed

TOKENS = [1, 5, 7, 9, 11, 5, 5, 300, 2]  # more than the taps of the convolution, and a token that comes again
# value heads on their own key heads and three to a key head, heads that fill dim and heads that do not, a classifier
# of its own, the language model saved alone, every second, third and fourth layer a full-attention one, and a head
# that turns whole
MODELS = {
    "small": {},
    "one value head a key head": {"value_heads": 2, "value_dim": 8},
    "three value heads a key head": {"key_heads": 1, "value_heads": 3, "key_dim": 4, "value_dim": 10, "shared": False},
    "every third": {"n_layers": 7, "every": 3, "prefix": "model."},
    "every fourth": {"n_layers": 8, "every": 4, "n_kv_heads": 4, "head_dim": 8, "rotary": 0.5},
    "whole heads turn": {"rotary": 1.0, "conv": 2, "n_kv_heads": 1},
    # (the review) heads of 256 with a quarter of them turned, as every real Qwen3.5 has: 64 of 256, and q's matrix of
    # 1024 rows in a dim of 32
    "heads of 256": {"n_heads": 2, "n_kv_heads": 1, "head_dim": 256, "rotary": 0.25, "key_heads": 2, "value_heads": 4, "key_dim": 32, "value_dim": 32},
}


def options_of(config):
    """What the caller passes to Llama() for a file of this config.json (the converter's options say the same)."""
    config = normalize(config)
    form = checkpoint_form(config, {})
    return {"arch": "qwen35", "linear": form["linear"], "head_dim": form["head_dim"], "rotary": rotary_dim(config),
            "rope_theta": config["rope_theta"], "rms_norm_eps": config["rms_norm_eps"]}


def engine(tensors, config, dtype="float32"):
    checkpoint = converted(Safetensors(reader(safetensors_file(tensors))), config, dtype)
    vocab_size = config["text_config"]["vocab_size"]
    return Llama(checkpoint, pack_tokenizer(tiny_vocab(vocab_size)), dtype=dtype, **options_of(config)), checkpoint


def conversion(tensors, config, dtype="float32"):
    """The page's way: the file in its own order, with a tokenizer.json, and the options that come out."""
    file = safetensors_file(tensors)
    size = struct.unpack("<Q", file[:8])[0]
    text = config["text_config"]
    vocabulary = unigram(text["vocab_size"])
    made = llama2_convert.Conversion(file[8:8 + size].decode(), 8 + size, json.dumps(config), vocabulary,
                                     "tokenizer.json", dtype=dtype, max_seq_len=text["max_position_embeddings"], start=8 + size)
    made.stream.feed(file[8 + size:])
    made.stream.finish()
    return made


@pytest.mark.parametrize("model", MODELS)
def test_a_qwen35_converts_and_runs_like_transformers(model):
    tensors, config = qwen35_model(**MODELS[model])
    llama, checkpoint = engine(tensors, config)
    text = config["text_config"]
    assert struct.unpack_from("<7i", checkpoint, 0)[:5] == (
        text["hidden_size"], text["intermediate_size"], text["num_hidden_layers"], text["num_attention_heads"],
        text["num_key_value_heads"])
    assert checkpoint_dtype(struct.unpack_from("<7i", checkpoint, 0), len(checkpoint), options_of(config)) == "float32"
    want = naive_qwen35_logits(tensors, config, TOKENS)
    for pos, token in enumerate(TOKENS):
        assert np.allclose(llama.forward(token, pos), want[pos], rtol=2e-4, atol=2e-4), pos


# T534 (the form of ssig33/pyodide-llm's 3a038d25): transformers' own logits of two of these made-up models, written
# once in CI (tests/reference/reference_qwen35.py --only=fixture). naive_qwen35_logits is transformers' formulas written again
# by the hand that wrote the engine's, and the two could share a misreading; the fixture cannot. It holds the settings
# and the tokens, and a hash of the tensors it was made of: a change of tests/make/made_up.py's values says so here, and
# the fixture is to be written again (and tests/fixtures/qwen35-logits.json read) rather than the line moved.
FIXTURE = json.loads((Path(__file__).parent.parent / "fixtures" / "qwen35-logits.json").read_text())
# float32 against float32, over FIXTURE's tokens, of the largest logit: the engine was within 7.9e-6 and 1.2e-6 of it on
# CI's x86-64 (run 38816554062) and 3.1e-6 and 2.0e-6 on the development machine's arm64, where transformers' own two
# computations (at once and token by token) are 2.0e-6 and 2.4e-6 apart; the l2norm of the delta rule with an epsilon
# of 1e-5 for 1e-6 (one weak misreading) is 6.8e-5 and 2.7e-5 away
FIXTURE_LINE = 1.5e-5


def fixture_hash(tensors):
    """reference_qwen35.fixture_hash(), written again here (it imports what needs PyTorch)"""
    digest = hashlib.sha256()
    for key in sorted(tensors):
        digest.update(key.encode() + np.ascontiguousarray(np.asarray(tensors[key], dtype=np.float32)).tobytes())
    return digest.hexdigest()


@pytest.mark.parametrize("model", FIXTURE["models"])
def test_a_qwen35_computes_what_transformers_computed(model):
    said = FIXTURE["models"][model]
    tensors, config = qwen35_model(**said["settings"], prefix="model.")
    read = {key: value for key, value in tensors.items() if key.startswith(("model.layers.", "model.embed_tokens.",
                                                                            "model.norm.", "lm_head."))}
    assert fixture_hash(read) == said["tensors"], "tests/make/made_up.py makes other tensors than the fixture's: write it again"
    made = conversion(tensors, config)
    llama = Llama(bytes(made.checkpoint), made.tokenizer, **{key: value for key, value in made.options.items() if key != "template"})
    ours = np.stack([llama.forward(token, pos).copy() for pos, token in enumerate(FIXTURE["tokens"])])
    theirs = np.array(said["logits"], dtype=np.float32)
    assert ours.shape == theirs.shape
    worst = float(np.abs(ours - theirs).max() / np.abs(theirs).max())
    assert worst < FIXTURE_LINE, worst
    assert (ours.argmax(axis=1) == theirs.argmax(axis=1)).all()


# every tensor of the file that is not a Llama's too, and the norms (stored around zero): changed in one layer, the
# engine must follow the reference to other numbers, or the tensor is not read where transformers reads it
KINDS = ["self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.o_proj.weight",
         "self_attn.q_norm.weight", "self_attn.k_norm.weight", "linear_attn.in_proj_qkv.weight",
         "linear_attn.in_proj_z.weight", "linear_attn.in_proj_b.weight", "linear_attn.in_proj_a.weight",
         "linear_attn.conv1d.weight", "linear_attn.dt_bias", "linear_attn.A_log", "linear_attn.norm.weight",
         "linear_attn.out_proj.weight", "input_layernorm.weight", "post_attention_layernorm.weight"]


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("which", [0, -1])
def test_every_tensor_is_read_where_transformers_reads_it(kind, which):
    tensors, config = qwen35_model(n_layers=6, every=3)
    names = sorted((name for name in tensors if name.endswith(kind) and "layers." in name),
                   key=lambda name: int(name.split("layers.")[1].split(".")[0]))
    name = names[which]  # the first and the last layer of its kind
    changed = dict(tensors)
    rng = np.random.default_rng(7)
    changed[name] = (tensors[name] + rng.standard_normal(tensors[name].shape) * 0.3).astype(np.float32)
    before, after = engine(tensors, config)[0], engine(changed, config)[0]
    want = naive_qwen35_logits(changed, config, TOKENS)
    moved = False
    for pos, token in enumerate(TOKENS):
        was, got = before.forward(token, pos).copy(), after.forward(token, pos)
        assert np.allclose(got, want[pos], rtol=2e-4, atol=2e-4), pos
        moved |= not np.allclose(got, was, rtol=1e-3, atol=1e-3)
    assert moved, name


def test_a_part_of_one_tensor_that_is_changed_shows():
    """The reference is not blind to where a value sits in its tensor: one row of q's gate, one tap of one channel of
    the convolution, the decay of one head."""
    tensors, config = qwen35_model()
    text = config["text_config"]
    want = naive_qwen35_logits(tensors, config, TOKENS)
    spots = [("model.language_model.layers.1.self_attn.q_proj.weight", (2 * text["head_dim"] - 1, slice(None))),
             ("model.language_model.layers.0.linear_attn.conv1d.weight", (5, 0, 0)),
             ("model.language_model.layers.2.linear_attn.A_log", (3,)),
             ("model.language_model.layers.2.linear_attn.in_proj_qkv.weight", (-1, slice(None)))]
    for name, spot in spots:
        changed = {**tensors, name: tensors[name].copy()}
        changed[name][spot] += 2.0
        other = naive_qwen35_logits(changed, config, TOKENS)
        assert not np.allclose(other[-1], want[-1], rtol=1e-3, atol=1e-3), name
        llama = engine(changed, config)[0]
        for pos, token in enumerate(TOKENS):
            assert np.allclose(llama.forward(token, pos), other[pos], rtol=2e-4, atol=2e-4), (name, pos)


def test_a_run_begins_at_position_0_and_goes_on_in_order():
    """The linear-attention layers keep a state where the others keep keys and values: position 0 clears it, and a
    position out of turn is refused (keys and values would simply be written again)."""
    tensors, config = qwen35_model()
    llama = engine(tensors, config)[0]
    want = naive_qwen35_logits(tensors, config, TOKENS)
    for _ in range(2):  # the second run begins with the state the first one left, and clears it
        for pos, token in enumerate(TOKENS[:6]):
            assert np.allclose(llama.forward(token, pos), want[pos], rtol=2e-4, atol=2e-4)
    assert np.any(llama.delta_state) and np.any(llama.conv_state)
    for pos in (3, 5, 7, 1):
        with pytest.raises(ValueError, match="position 6 comes next"):
            llama.forward(5, pos)
    assert np.allclose(llama.forward(TOKENS[6], 6), want[6], rtol=2e-4, atol=2e-4)  # a refusal changed nothing
    # the prompt's tokens, which make no logits, move the state on as the others do
    for pos, token in enumerate(TOKENS[:-1]):
        assert llama.forward(token, pos, need_logits=False) is None
    assert np.allclose(llama.forward(TOKENS[-1], len(TOKENS) - 1), want[-1], rtol=2e-4, atol=2e-4)


def test_the_state_has_a_size_the_context_does_not_change():
    """Keys and values only for the full-attention layers; for the others a matrix a value head and the last
    conv - 1 tokens, whatever the position."""
    tensors, config = qwen35_model(n_layers=6, every=3, seq_len=600)
    llama = engine(tensors, config)[0]
    text = config["text_config"]
    assert llama.key_cache.shape[0] == 2 and llama.delta_state.shape == (4, 4, 8, 6)
    assert llama.conv_state.shape == (4, text["linear_conv_kernel_dim"] - 1, 2 * 16 + 24)
    for pos in range(300):  # past KV_START: the caches grow, the state does not
        llama.forward(5 + pos % 7, pos, need_logits=False)
    assert llama.key_cache.shape[2] > 256 and llama.delta_state.shape == (4, 4, 8, 6)
    assert np.isfinite(llama.forward(3, 300)).all()


@pytest.mark.parametrize("dtype", ["float32", "float16", "int8", "int6"])
def test_the_file_in_its_own_order_gives_the_same_checkpoint(dtype):
    # int6 needs rows of whole groups of 32: value heads that make 32 values
    tensors, config = qwen35_model(value_dim=8, shared=False)
    file = safetensors_file(tensors)
    expected = converted(Safetensors(reader(file)), config, dtype, piece=700)
    got, progress = streamed(file, config, dtype, 4096, piece=700)
    assert got == expected and progress[-1][0] == progress[-1][1]
    assert checkpoint_dtype(struct.unpack_from("<7i", got, 0), len(got), options_of(config)) == dtype
    # and the engine reads exactly that many bytes, and something like the float32 model's numbers
    llama = Llama(got, pack_tokenizer(tiny_vocab(320)), dtype=dtype, **options_of(config))
    want = naive_qwen35_logits(tensors, config, TOKENS)
    got = [llama.forward(token, pos).copy() for pos, token in enumerate(TOKENS)]
    if dtype == "float32":
        assert np.allclose(got, want, rtol=2e-4, atol=2e-4)
    else:
        assert np.corrcoef(np.ravel(got), np.ravel(want))[0, 1] > (0.999 if dtype == "float16" else 0.9)


def test_bfloat16_is_read_as_the_real_file_stores_it():
    """Qwen/Qwen3.5-0.8B stores everything in bfloat16 but A_log and the norm of the value heads."""
    tensors, config = qwen35_model()
    truncated = {name: (np.ascontiguousarray(tensor).view(np.uint32) >> 16 << 16).view(np.float32) for name, tensor in tensors.items()}
    file = safetensors_file(tensors, "BF16")
    assert streamed(file, config, "float32", 4096)[0] == converted(llama2_convert.Arrays(truncated), config, "float32")


def test_the_gates_of_a_linear_layer_are_never_quantized():
    """wb and wa feed a sigmoid and an exp that scale a whole head's state: float32 in an int8 file, like the norms."""
    tensors, config = qwen35_model()
    llama, _ = engine(tensors, config, "int8")
    for ours, theirs in (("wb", "in_proj_b"), ("wa", "in_proj_a")):
        for a, layer in enumerate((0, 2)):
            assert np.array_equal(getattr(llama, ours)[a], tensors[f"model.language_model.layers.{layer}.linear_attn.{theirs}.weight"])
    assert not np.array_equal(llama.wz[0], tensors["model.language_model.layers.0.linear_attn.in_proj_z.weight"])


@pytest.mark.parametrize("model", ["small", "three value heads a key head", "every fourth"])
def test_the_conversion_tells_the_engine_what_the_file_cannot(model):
    """The lesson of T72: the engine built from exactly the options the conversion gives runs like the reference."""
    tensors, config = qwen35_model(**MODELS[model])
    made = conversion(tensors, config)
    text = config["text_config"]
    assert made.options["arch"] == "qwen35" and made.options["bias"] is False
    assert made.options["linear"] == {"every": text["full_attention_interval"], "key_heads": text["linear_num_key_heads"],
                                      "value_heads": text["linear_num_value_heads"], "key_dim": text["linear_key_head_dim"],
                                      "value_dim": text["linear_value_head_dim"], "conv": text["linear_conv_kernel_dim"]}
    assert made.options["rotary"] == int(text["head_dim"] * text["rope_parameters"]["partial_rotary_factor"])
    assert made.options["rope_theta"] == 1e7 and made.options["rms_norm_eps"] == 1e-6
    assert made.options.get("head_dim") == (None if text["head_dim"] * text["num_attention_heads"] == text["hidden_size"] else text["head_dim"])
    assert "qk_norm" not in made.options  # the architecture has them: nothing to say
    # the BOS the file does not name is the end-of-text token (normalize())
    assert made.options["bos"] == 7 and set(made.options["stop_tokens"]) == {7}
    passed = {key: value for key, value in made.options.items()
              if key in ("dtype", "arch", "bias", "linear", "head_dim", "rotary", "rope_theta", "rms_norm_eps")}
    llama = Llama(bytes(made.stream.out), pack_tokenizer(tiny_vocab(text["vocab_size"])), **passed)
    want = naive_qwen35_logits(tensors, config, TOKENS)
    for pos, token in enumerate(TOKENS):
        assert np.allclose(llama.forward(token, pos), want[pos], rtol=2e-4, atol=2e-4), pos
    # and the form that sizes the file is what the options say
    assert checkpoint_size(made.stream.header, "float32", made.options) == len(made.stream.out)
    assert form_of(made.options) == {**FORM, "arch": "qwen35", "linear": made.options["linear"],
                                     "head_dim": made.options.get("head_dim", 0)}


def test_the_other_models_keep_the_options_they_always_had():
    """No "linear" where there are no such layers: a saved conversion is used again only while its options are what the
    converter gives (convert/version.py's CONVERTER)."""
    from conftest import synthetic_weights
    from test_convert import hugging_face
    from test_qwen3 import conversion as plain
    settings, weights = synthetic_weights()
    tensors, published = hugging_face(settings, weights, True)
    assert set(plain(tensors, published, settings).options) == {"tokenizer_kind", "nfkc", "dtype", "rope_theta", "bos",
                                                               "stop_tokens", "bias", "arch"}


def test_the_config_is_the_language_models():
    tensors, config = qwen35_model()
    lifted = normalize(config)
    assert lifted["model_type"] == "qwen3_5_text" and lifted["hidden_size"] == 32
    assert lifted["rope_theta"] == 10000000 and lifted["rotary_pct"] == 0.25 and "rope_scaling" not in lifted
    assert lifted["bos_token_id"] == 7  # none named: the end-of-text token
    assert normalize(lifted) == lifted  # and the text model's own config.json reads the same
    assert normalize({**config, "text_config": {**config["text_config"], "bos_token_id": 3}})["bos_token_id"] == 3
    assert normalize({**config, "text_config": {**config["text_config"], "eos_token_id": [9, 7]}})["bos_token_id"] == 9
    check_config(lifted)


@pytest.mark.parametrize("change, reason", [
    ({"layer_types": ["linear_attention", "full_attention", "full_attention", "linear_attention"]}, "not every 2th"),
    ({"layer_types": ["linear_attention"] * 4, "full_attention_interval": None}, "no usable linear-attention layers|not every"),
    ({"full_attention_interval": 5, "layer_types": None}, "no full-attention layer"),
    ({"linear_num_value_heads": 3}, "numbers of linear-attention layers"),
    ({"linear_conv_kernel_dim": 0}, "no usable linear-attention layers"),
    ({"mlp_only_layers": [1]}, "not the ones of a Qwen3.5"),
    ({"attn_output_gate": False}, "not the ones of a Qwen3.5"),
    ({"output_gate_type": "sigmoid"}, "gate their norm with sigmoid"),
    ({"hidden_act": "gelu"}, "activation"),
    ({"attention_bias": True}, "biases"),
    ({"rope_parameters": {"rope_theta": 1e7, "partial_rotary_factor": 0.01}}, "rotates none"),
    ({"rope_parameters": {"rope_type": "yarn", "factor": 2.0, "rope_theta": 1e7}}, "RoPE scaling"),
])
def test_a_qwen35_the_engine_cannot_run_is_refused(change, reason):
    _, config = qwen35_model()
    text = {key: value for key, value in {**config["text_config"], **change}.items() if value is not None}
    with pytest.raises(ValueError, match=reason):
        check_config(normalize({**config, "text_config": text}))


def test_the_rotation_and_the_heads_follow_transformers_where_the_config_leaves_them_out():
    """Qwen3_5TextConfig: partial_rotary_factor 0.25 (at the top of a config that has no rope_parameters, or left out) and
    heads of 256. The published ones say both; one that did not must not turn whole heads."""
    _, config = qwen35_model()
    text = {key: value for key, value in config["text_config"].items() if key not in ("head_dim", "rope_parameters")}
    text["rope_theta"] = 10000000
    for extra, rotary in (({}, 0.25), ({"partial_rotary_factor": 0.5}, 0.5)):
        lifted = normalize({**config, "text_config": {**text, **extra}})
        assert lifted["rotary_pct"] == rotary and lifted["head_dim"] == 256 and lifted["rope_theta"] == 10000000
        assert rotary_dim(lifted) == int(256 * rotary)
    # a config that says it keeps what it says
    said = normalize(config)
    assert said["rotary_pct"] == 0.25 and said["head_dim"] == 16


# Qwen/Qwen3.8-27B's config.json (revision 1d4bf0f2, the text model's part; layer_types are the interval's): what T233 and T237
# will read. It says output_gate_type "swish" (the activation of the gate that a Gated DeltaNet layer's norm multiplies by:
# silu, as vLLM and Modular read it; Qwen3.5-27B's says nothing), the bos and the partial_rotary_factor at the top of the
# text model as well as in rope_parameters, and a classifier of its own.
QWEN38_27B = {
    "attention_bias": False, "attn_output_gate": True, "bos_token_id": 248044, "eos_token_id": 248044, "full_attention_interval": 4,
    "head_dim": 256, "hidden_act": "silu", "hidden_size": 5120, "intermediate_size": 17408, "linear_conv_kernel_dim": 4,
    "linear_key_head_dim": 128, "linear_num_key_heads": 16, "linear_num_value_heads": 48, "linear_value_head_dim": 128,
    "max_position_embeddings": 262144, "model_type": "qwen3_5_text", "num_attention_heads": 24, "num_hidden_layers": 64,
    "num_key_value_heads": 4, "output_gate_type": "swish", "partial_rotary_factor": 0.25, "rms_norm_eps": 1e-06,
    "rope_parameters": {"mrope_interleaved": True, "mrope_section": [11, 11, 10], "partial_rotary_factor": 0.25,
                        "rope_theta": 10000000, "rope_type": "default"},
    "tie_word_embeddings": False, "vocab_size": 248320,
    "layer_types": ["linear_attention" if (layer + 1) % 4 else "full_attention" for layer in range(64)],
}


def test_the_published_27b_reads_as_the_shape_that_was_planned_for_it():
    config = normalize({"model_type": "qwen3_5", "tie_word_embeddings": False, "text_config": QWEN38_27B})
    check_config(config)  # "swish" is silu: not refused
    assert family_of(config).arch == "qwen35"
    assert (config["num_hidden_layers"], config["hidden_size"], config["intermediate_size"], config["vocab_size"]) == (64, 5120, 17408, 248320)
    assert (config["num_attention_heads"], config["num_key_value_heads"], head_size(config)) == (24, 4, 256)
    assert rotary_dim(config) == 64 and config["rope_theta"] == 10000000
    assert config["bos_token_id"] == 248044
    assert family_of(config).form["linear"](config) == {"every": 4, "key_heads": 16, "value_heads": 48, "key_dim": 128, "value_dim": 128, "conv": 4}


def test_the_layers_follow_transformers_where_the_config_leaves_them_out():
    """transformers makes layer_types from full_attention_interval (4 where there is none), and has its own numbers
    for the linear layers."""
    _, config = qwen35_model(n_layers=8, every=4)
    text = {key: value for key, value in config["text_config"].items()
            if not key.startswith("linear_") and key not in ("layer_types", "full_attention_interval")}
    assert checkpoint_form(normalize({**config, "text_config": text}), {})["linear"] == {
        "every": 4, "key_heads": 16, "value_heads": 32, "key_dim": 128, "value_dim": 128, "conv": 4}
    text["layer_types"] = ["linear_attention", "linear_attention", "full_attention"] * 2 + ["linear_attention"] * 2
    assert checkpoint_form(normalize({**config, "text_config": text}), {})["linear"]["every"] == 3


def test_the_layers_slots():
    assert slots_of([False] * 3) == [(False, 0), (False, 1), (False, 2)]
    linear = linear_form({"every": 3, "key_heads": 1, "value_heads": 2, "key_dim": 4, "value_dim": 4, "conv": 4})
    assert slots_of(GATED_DELTA.layers(linear, 7)) == [(True, 0), (True, 1), (False, 0), (True, 2), (True, 3), (False, 1), (True, 4)]
    assert linear_form(None) is None
    for wrong in ({"every": 1}, {"value_heads": 3, "key_heads": 2}, {"conv": 0}):
        with pytest.raises(ValueError, match="numbers of linear-attention layers"):
            linear_form({**linear, **wrong})


def test_an_engine_that_is_told_half_of_it_refuses():
    tensors, config = qwen35_model()
    checkpoint = converted(Safetensors(reader(safetensors_file(tensors))), config, "float32")
    options = options_of(config)
    tokenizer = pack_tokenizer(tiny_vocab(320))
    with pytest.raises(ValueError, match="go together"):
        Llama(checkpoint, tokenizer, **{**options, "linear": None})
    with pytest.raises(ValueError, match="go together"):
        Llama(checkpoint, tokenizer, **{**options, "arch": "llama"})
    header = struct.unpack_from("<7i", checkpoint, 0)
    with pytest.raises(ValueError, match="not a llama2.c checkpoint"):
        checkpoint_dtype(header, len(checkpoint), {**options, "linear": None})
    with pytest.raises(ValueError, match="not a llama2.c checkpoint"):
        checkpoint_dtype(header, len(checkpoint), {**options, "linear": {**options["linear"], "conv": 3}})


def test_the_transforms_of_a_qwen35():
    """What the converter does to the tensors that are not stored as the engine reads them."""
    rows = np.arange(16 * 3, dtype=np.float32).reshape(16, 3)
    # two heads of (q: 4 rows, gate: 4 rows); RoPE turns q's first 2 rows, which are already a pair
    q = transformed(rows, ("heads", 2, 0, 2, 2), 0)
    assert q[:, 0].tolist() == [0, 3, 6, 9, 24, 27, 30, 33]
    assert transformed(rows, ("heads", 2, 1, 2, 0), 0)[:, 0].tolist() == [12, 15, 18, 21, 36, 39, 42, 45]
    # a head of 8 whose first 4 rows turn: [first halves, second halves] of those become adjacent pairs
    k = transformed(rows, ("heads", 1, 0, 2, 4), 0)
    assert (k[:, 0] / 3).tolist() == [0, 2, 1, 3, 4, 5, 6, 7, 8, 10, 9, 11, 12, 13, 14, 15]
    norm = transformed(np.arange(8, dtype=np.float32), (("heads", 1, 0, 1, 4), ("one",)), 0)
    assert norm.tolist() == [1, 3, 2, 4, 5, 6, 7, 8]
    taps = transformed(np.arange(6, dtype=np.float32).reshape(3, 1, 2), ("taps",), 0)
    assert taps.tolist() == [[0, 2, 4], [1, 3, 5]]
    assert np.allclose(transformed(np.array([0.0, 1.0], dtype=np.float32), ("decay",), 0), [-1.0, -np.e])
    for wrong in (("heads", 3, 0, 2, 0), ("heads", 2, 0, 2, 6)):
        with pytest.raises(ValueError, match="rows are not"):
            transformed(rows, wrong, 0)


def test_qwen35_hybrid_multiturn_edit_branch_and_regenerate_state_restore() -> None:
    """T1165: Verify hybrid Gated DeltaNet + full-attention snapshot/restore across Edit & branch and Regenerate."""
    tensors, config = qwen35_model(n_layers=4, every=2)
    llama = engine(tensors, config)[0]
    assert llama.non_rewindable_reason() is not None

    turn1 = TOKENS[:3]
    turn2 = TOKENS[3:6]
    turn3 = TOKENS[6:9]
    branch_a = [4, 11, 2, 7]
    branch_b = [9, 3, 12]

    # Turn 1 -> snapshot S1
    for pos, tok in enumerate(turn1):
        llama.forward(tok, pos)
    snap1 = llama.snapshot_state()
    assert snap1["state_at"] == len(turn1)

    # Turn 2 -> snapshot S2
    for offset, tok in enumerate(turn2):
        llama.forward(tok, len(turn1) + offset)
    snap2 = llama.snapshot_state()
    assert snap2["state_at"] == len(turn1) + len(turn2)

    # Turn 3
    orig_turn3 = [llama.forward(tok, len(turn1) + len(turn2) + i).copy() for i, tok in enumerate(turn3)]

    # Regenerate Turn 3 from S2 -> bit-exact match
    assert llama.restore_state(snap2) == len(turn1) + len(turn2)
    regen_turn3 = [llama.forward(tok, len(turn1) + len(turn2) + i).copy() for i, tok in enumerate(turn3)]
    for exp, got in zip(orig_turn3, regen_turn3, strict=True):
        np.testing.assert_array_equal(got, exp)

    # Edit & branch A from S1 -> exact match vs fresh reference [turn1 + branch_a]
    assert llama.restore_state(snap1) == len(turn1)
    branch_a_got = [llama.forward(tok, len(turn1) + i).copy() for i, tok in enumerate(branch_a)]
    branch_a_want = naive_qwen35_logits(tensors, config, turn1 + branch_a)[len(turn1):]
    for exp, got in zip(branch_a_want, branch_a_got, strict=True):
        assert np.allclose(got, exp, rtol=2e-4, atol=2e-4)

    # Restore S1 a second time (snapshot isolation) -> branch B matches fresh reference
    assert llama.restore_state(snap1) == len(turn1)
    branch_b_got = [llama.forward(tok, len(turn1) + i).copy() for i, tok in enumerate(branch_b)]
    branch_b_want = naive_qwen35_logits(tensors, config, turn1 + branch_b)[len(turn1):]
    for exp, got in zip(branch_b_want, branch_b_got, strict=True):
        assert np.allclose(got, exp, rtol=2e-4, atol=2e-4)

    # Mismatched snapshot must raise ValueError without corrupting state_at
    prev_at = llama.state_at
    with pytest.raises(ValueError, match="mismatch"):
        llama.restore_state({"state_at": 0, "recurrent": {}, "key_cache": None, "value_cache": None})
    assert llama.state_at == prev_at
