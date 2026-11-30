"""Continuation of test_gguf.py (split for T712)."""
import json
import math
import struct
import numpy as np
import pytest
from conftest import synthetic_weights
from made_up import unigram  # noqa: F401 (the other tests take it from here)
from test_bias import qwen2
from test_convert import converted, hugging_face, reader, safetensors_file
import llama2_convert
from llama2_convert import Conversion, Incomplete, Safetensors, gguf_read
from llm import Llama, rope_frequencies

from test_gguf import (
    NAMES,
    LAYER,
    TURNED,
    q8_0_blocks,
    pq2_0_blocks,
    metadata_value,
    turn,
    gguf_name,
    gguf_file,
    fed,
    with_original,
    sentencepiece,
    EPS,
    LLAMA3,
    llama3_table,
    qwen3_gguf,
    YARN,
    bonsai_gguf,
    BONSAI_SIZES,
    BONSAI_ENTRIES,
    listed_options,
    file_without_it,
    GPT2_NAMES,
    NEOX_NAMES,
    CONV1D,
    other_gguf,
    the_other,
    QWEN35_NAMES,
    QWEN35_LAYER,
    QWEN35_WHOLE,
    QWEN35_VALUE_HEADS,
    QWEN35,
    tiled_places,
    qwen35_gguf,
    safetensors_conversion,
    QWEN35_SHAPES,
    TILED_SHAPES,
)

@pytest.mark.parametrize("theirs", [None, {**YARN, "factor": 2.0}, {**YARN, "original_max_position_embeddings": 4096},
                                    {"rope_type": "linear", "factor": 4.0}])
def test_a_gguf_whose_yarn_is_not_the_originals_is_refused(theirs):
    """yarn changes every angle and is no tensor: a GGUF and a config.json that differ in it are not one model. Either
    way round: a GGUF without yarn against a config.json with it too."""
    config, published, file, _ = bonsai_gguf()
    llama2_convert.gguf_weights(file, json.dumps(published))  # its own config goes through
    other = {key: value for key, value in published.items() if key != "rope_scaling"} | ({"rope_scaling": theirs} if theirs else {})
    with pytest.raises(ValueError, match="yarn RoPE scaling"):
        llama2_convert.gguf_weights(file, json.dumps(other))
    if theirs is None:
        plain = bonsai_gguf(yarn=None)[2]
        with pytest.raises(ValueError, match="yarn RoPE scaling"):
            llama2_convert.gguf_weights(plain, json.dumps(published))


@pytest.mark.parametrize("key", ["yarn_attn_factor", "yarn_log_multiplier", "yarn_ext_factor"])
def test_a_gguf_whose_yarn_says_more_than_the_tables_know_is_refused(key):
    """llama.cpp scales the turned values by a GGUF's attn_factor, or by its yarn_log_multiplier's: neither is
    transformers' attention_factor or mscale_all_dim (T532: llama.cpp multiplies by the one, and makes a ratio of the
    other with an mscale of 1 it assumes), so each is kept by its own name and refused, not dropped without a word,
    alone or with an original that does not say it. The keys are spelled as the fork's src/llama-arch.cpp spells them
    (the review of T235: the first version of this test and of the converter said yarn_log_mul, which no GGUF has, and
    so tested nothing real)."""
    config, published, file, _ = bonsai_gguf(also=[(f"qwen3.rope.scaling.{key}", 6, 0.5)])
    with pytest.raises(ValueError, match=f"yarn RoPE scaling sets {key}"):
        fed(file, "int8")
    with pytest.raises(ValueError, match="yarn RoPE scaling"):
        llama2_convert.gguf_weights(file, json.dumps(published))


def test_a_gguf_reads_its_attn_factor_as_llama_cpp_does():
    """T259: llama.cpp multiplies the magnitude of a yarn (0.1 ln(factor) + 1) by a GGUF's rope.scaling.attn_factor
    (rope_attn_factor, llama-context.cpp), as vLLM and SGLang do a config.json's attn_factor: a GGUF alone that says it
    makes the attention_factor of their product (normalize()), and the original's config.json that says the same
    attn_factor agrees with it. An original that says none is another model (T683: a GGUF that says none takes the
    original's, below)."""
    config, published, file, _ = bonsai_gguf(also=[("qwen3.rope.scaling.attn_factor", 6, 0.5)])
    magnitude = 0.5 * (0.1 * math.log(YARN["factor"]) + 1)
    scaling = fed(file, "int8").options["rope_scaling"]
    assert scaling["attention_factor"] == pytest.approx(magnitude) and "attn_factor" not in scaling
    llama2_convert.gguf_weights(file, json.dumps({**published, "rope_scaling": {**YARN, "attn_factor": 0.5}}))
    with pytest.raises(ValueError, match="yarn RoPE scaling"):
        llama2_convert.gguf_weights(file, json.dumps(published))
    # an attn_factor of 1 changes nothing: the original that says it agrees with a GGUF that says none
    llama2_convert.gguf_weights(file_without_it(), json.dumps({**published, "rope_scaling": {**YARN, "attn_factor": 1.0}}))


def test_a_gguf_that_says_no_attn_factor_takes_the_originals():
    """T683: llama.cpp's GGUFs of DeepSeek-R1-0528-Qwen3-8B say no attn_factor (its converter writes a config.json's
    as yarn_attn_factor, or not at all), and the original's config.json says 0.878: the GGUF has said no other one, so
    it goes with the original's, as config.json or transformers 5's rope_parameters spell it. A GGUF that says one of
    its own is held to the original's as before, and so is the rest of the yarn."""
    _, published, file, _ = bonsai_gguf()
    llama2_convert.gguf_weights(file, json.dumps({**published, "rope_scaling": {**YARN, "attn_factor": 0.5}}))
    lifted = {key: value for key, value in published.items() if key not in ("rope_scaling", "rope_theta")}
    llama2_convert.gguf_weights(file, json.dumps({**lifted, "rope_parameters": {**YARN, "attn_factor": 0.5,
                                                                               "rope_theta": published["rope_theta"]}}))
    with pytest.raises(ValueError, match="yarn RoPE scaling"):
        llama2_convert.gguf_weights(file, json.dumps({**published, "rope_scaling": {**YARN, "factor": 8.0, "attn_factor": 0.5}}))
    said = bonsai_gguf(also=[("qwen3.rope.scaling.attn_factor", 6, 0.25)])[2]
    with pytest.raises(ValueError, match="yarn RoPE scaling"):
        llama2_convert.gguf_weights(said, json.dumps({**published, "rope_scaling": {**YARN, "attn_factor": 0.5}}))


def test_a_gguf_reads_yarns_bounds_by_transformers_names():
    """T532: llama.cpp's yarn_beta_fast and yarn_beta_slow are transformers' beta_fast and beta_slow (llama.cpp rounds
    the bounds outward, as transformers does by default): a GGUF alone that says them makes the table of a config.json
    that says them, and against an original whose config.json does not, it is another model."""
    theirs = {**YARN, "beta_fast": 16.0, "beta_slow": 2.0}
    config, published, file, _ = bonsai_gguf(yarn=theirs, also=[("qwen3.rope.scaling.yarn_beta_fast", 6, 16.0),
                                                                ("qwen3.rope.scaling.yarn_beta_slow", 6, 2.0)])
    llama2_convert.gguf_weights(file, json.dumps(published))  # its own config goes through
    assert fed(file, "int8").options["rope_scaling"] == {"type": "yarn", **{k: v for k, v in theirs.items() if k != "rope_type"}}
    plain = {**published, "rope_scaling": YARN}
    with pytest.raises(ValueError, match="yarn RoPE scaling"):
        llama2_convert.gguf_weights(file, json.dumps(plain))


def test_a_pq2_0_tensor_whose_rows_are_not_blocks_of_128_is_refused():
    """As a Q8_0's of 32: rows of 96 would be read at the wrong offsets and write nonsense instead of failing."""
    config, weights = synthetic_weights(dim=96, hidden_dim=128, n_heads=2, n_kv_heads=2)
    tensors, published = hugging_face(config, weights, True)
    file, _ = gguf_file(tensors, published, config["vocab_size"])
    wrong = bytearray(file)
    at = file.index(b"token_embd.weight") + len(b"token_embd.weight") + 4 + 16
    wrong[at:at + 4] = struct.pack("<I", 142)
    with pytest.raises(ValueError, match="PQ2_0 with rows of 96, which is not a multiple of 128"):
        Conversion.from_gguf(bytes(wrong))


@pytest.mark.parametrize("dtype", ["int8", "float32"])
@pytest.mark.parametrize("model", ["gpt2", "neox", "neox-serial"])
def test_a_gpt2_or_neox_gguf_with_the_originals_files_is_the_safetensors_conversion(model, dtype):
    """T136's third stage: GPT-2's matrices turned back to Conv1D and GPT-NeoX's q, k and v put back per head give
    the checkpoint, tokenizer.bin and options of the safetensors of the same values. Leaving either out of the reader
    (the transposed entries, llama2_convert.unsplit) makes the checkpoint differ."""
    tensors, config = the_other(model)
    file, same = other_gguf(tensors, config)
    vocabulary = unigram(config["vocab_size"])
    got = with_original(file, config, vocabulary, "tokenizer.json", dtype)
    safetensors = safetensors_file(same)
    size = struct.unpack("<Q", safetensors[:8])[0]
    expected = Conversion(safetensors[8:8 + size].decode(), 8 + size, json.dumps(config), vocabulary, "tokenizer.json",
                          dtype=dtype, max_seq_len=1 << 20)
    expected.feed(safetensors)
    expected.finish()
    assert bytes(got.checkpoint) == bytes(expected.checkpoint)
    assert bytes(got.tokenizer) == bytes(expected.tokenizer)
    assert got.options == expected.options
    assert got.options["arch"] == ("gpt2" if model == "gpt2" else "neox")


@pytest.mark.parametrize("model, change, what", [
    ("neox", dict(rotary_pct=0.5), "rotated values"),
    ("neox", dict(use_parallel_residual=False), "parallel residual"),
    ("neox", dict(layer_norm_eps=1e-6), "LayerNorm epsilon"),
    ("neox", dict(num_hidden_layers=1), "number of layers"),
    ("neox", dict(num_attention_heads=2), "number of heads"),
    ("neox", dict(model_type="llama"), "architecture"),
    ("gpt2", dict(n_head=2), "number of heads"),
    ("gpt2", dict(n_layer=1), "number of layers"),
])
def test_a_gpt2_or_neox_gguf_that_is_not_the_originals_is_refused(model, change, what):
    """What the tensors do not say: GPT-NeoX's rotated part and parallel branches (the options carry them, and the
    wrong ones write nonsense without a word, T72), heads of the same product, the layers."""
    tensors, config = the_other(model)
    file, _ = other_gguf(tensors, config)
    llama2_convert.gguf_weights(file, json.dumps(config))  # its own config goes through
    with pytest.raises(ValueError, match=what):
        llama2_convert.gguf_weights(file, json.dumps({**config, **change}))


def test_the_padding_of_a_gguf_vocabulary_is_empty_as_the_safetensors_path_pads():
    """T143 (T136's review): llama.cpp pads a vocabulary up to its size with unused pieces ([PAD151665] ..., type 5),
    which the safetensors path writes as empty text: the same tokenizer.bin now, which was spelling them out when
    chosen. Its control tokens (type 3) are the special ones, its user-defined ones (type 4) the added ones."""
    from llm import Tokenizer
    # nine tenths of the vocabulary or more, or the converter takes it for another model's
    tokens = ["a", "b", "ab", *(f"w{i}" for i in range(15)), "<|endoftext|>", "<think>", "[PAD20]", "[PAD21]"]
    kinds = [1] * 18 + [3, 4, 5, 5]
    metadata = lambda count: {"tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "gpt-2",
                              "tokenizer.ggml.tokens": tokens[:count], "tokenizer.ggml.token_type": kinds[:count],
                              "tokenizer.ggml.merges": ["a b"]}
    data, _, _, controls, added = llama2_convert.gguf_tokenizer(metadata(22), 22)
    assert controls == ["<|endoftext|>"] and added == ["<think>"]
    assert data == llama2_convert.gguf_tokenizer(metadata(20), 22)[0]
    vocabulary = Tokenizer(data, 22, kind="bytebpe")
    assert vocabulary.vocab[20:] == [b"", b""] and vocabulary.vocab[19] == b"<think>"


@pytest.mark.parametrize("dtype", ["int8", "float32", "float16", "int6"])
@pytest.mark.parametrize("shape", QWEN35_SHAPES)
def test_a_qwen35_gguf_with_the_originals_files_is_the_safetensors_conversion(shape, dtype):
    """The list's way in: the checkpoint, tokenizer.bin and options of the safetensors of the same values, to the byte.
    The norms come with their 1 and A_log as -exp(A_log), which the conversion must not do to them again (and could not
    undo to the bit), the convolution comes without its axis of one, and two tensors under names of their own. T245:
    and the value heads tiled where a key head has two or three, put back whole. Fed 4096 bytes at a time, in pieces
    of a few rows (a matrix whose heads are to be put back must not go piece by piece)."""
    config, file, same = qwen35_gguf(**QWEN35_SHAPES[shape])
    vocabulary = unigram(config["text_config"]["vocab_size"])
    got = with_original(file, config, vocabulary, "tokenizer.json", dtype, piece=700)
    expected = safetensors_conversion(same, config, vocabulary, dtype, piece=700)
    assert bytes(got.checkpoint) == bytes(expected.checkpoint)
    assert bytes(got.tokenizer) == bytes(expected.tokenizer)
    assert got.options == expected.options
    assert got.options["arch"] == "qwen35" and got.options["linear"]["every"] == config["text_config"]["full_attention_interval"]


def test_a_qwen35_gguf_alone_converts_to_the_checkpoint_of_the_same_values():
    """Such a GGUF alone, were it to name a BOS (unsloth's names none and is refused, as T203 has it): the layers, the
    heads and the turned part of a head come from its own metadata, by config.json's names, and its pre-tokenizer is
    the one of a Qwen3.5's tokenizer.json, which normalizes to NFC."""
    config, file, same = qwen35_gguf()
    conversion = fed(file, "int8")
    expected = safetensors_conversion(same, config, unigram(config["text_config"]["vocab_size"]), "int8")
    assert bytes(conversion.checkpoint) == bytes(expected.checkpoint)
    for key in ("arch", "linear", "head_dim", "rotary", "rms_norm_eps", "rope_theta"):
        assert conversion.options[key] == expected.options[key], key
    assert conversion.options["pretokenizer"] == "qwen35" and conversion.options["nfc"] is True
    with pytest.raises(ValueError, match="names no BOS token"):
        fed(qwen35_gguf(bos=None)[1], "int8")


@pytest.mark.parametrize("change, what", [
    (dict(full_attention_interval=4, layer_types=None), "linear-attention layers"),
    (dict(linear_num_key_heads=1, linear_num_value_heads=1, linear_key_head_dim=32, linear_value_head_dim=32), "linear-attention layers"),
    (dict(linear_num_key_heads=1, linear_key_head_dim=32), "linear-attention layers"),
    (dict(rope_parameters={"rope_type": "default", "rope_theta": 10000000, "partial_rotary_factor": 0.5}), "rotated values"),
    (dict(rope_parameters={"rope_type": "default", "rope_theta": 10000, "partial_rotary_factor": 0.25}), "RoPE theta"),
    (dict(head_dim=16, num_attention_heads=8, num_key_value_heads=4), "number of heads"),
    (dict(rms_norm_eps=1e-5), "RMSNorm epsilon"),
    (dict(model_type="qwen3"), "architecture"),
])
def test_a_qwen35_gguf_that_is_not_the_originals_is_refused(change, what):
    """What the tensors do not say: which layers attend over all positions, heads of the same product, how much of a
    head turns."""
    config, file, _ = qwen35_gguf(n_layers=8)
    llama2_convert.gguf_weights(file, json.dumps(config))  # its own config goes through
    text = {**config["text_config"], **change}
    # another model's config.json has no text_config
    other = text if change.get("model_type") else {**config, "text_config": text}
    with pytest.raises(ValueError, match=what):
        llama2_convert.gguf_weights(file, json.dumps(other))


@pytest.mark.parametrize("dtype", ["float32", "float16"])
def test_value_heads_that_split_a_q8_0_block_come_back_to_their_places(dtype):
    """T245: value heads of 16, two to a Q8_0 block of the output's matrix, whose columns llama.cpp tiles before it
    quantizes: the values are the same as the safetensors', at Hugging Face's places (an int8 made of them has other
    groups of 32 than the GGUF's blocks, and is not asked to be the same)."""
    config, file, same = qwen35_gguf(value_heads=6, value_dim=16, key_dim=8)
    vocabulary = unigram(config["text_config"]["vocab_size"])
    got = with_original(file, config, vocabulary, "tokenizer.json", dtype)
    expected = safetensors_conversion(same, config, vocabulary, dtype)
    assert bytes(got.checkpoint) == bytes(expected.checkpoint) and got.options == expected.options


@pytest.mark.parametrize("shape", TILED_SHAPES)
def test_value_heads_left_as_hugging_face_has_them_are_not_the_same_model(shape):
    """llama.cpp tiles the value heads, so the reader puts them back: a GGUF that has them in Hugging Face's order (no
    llama.cpp writes one, and none would run it right) converts to another checkpoint. What tells such a file apart
    is tests/gguf_check.py, before it is listed."""
    config, file, same = qwen35_gguf(tile=False, **QWEN35_SHAPES[shape])
    vocabulary = unigram(config["text_config"]["vocab_size"])
    got = with_original(file, config, vocabulary, "tokenizer.json", "float32")
    expected = safetensors_conversion(same, config, vocabulary, "float32")
    assert len(got.checkpoint) == len(expected.checkpoint) and bytes(got.checkpoint) != bytes(expected.checkpoint)


def test_value_heads_that_are_not_as_many_to_each_key_head_are_refused():
    """3 value heads to 2 key heads: no order of llama.cpp's stands for that."""
    config, file, _ = qwen35_gguf(value_heads=3, value_dim=32, tile=False)
    with pytest.raises(ValueError, match="not as many to each"):
        llama2_convert.gguf_weights(file, json.dumps(config))


def test_untiled_is_the_inverse_of_llama_cpps_order():
    """The value head at place j * key_heads + h of a GGUF is Hugging Face's h * per + j, along either axis, after
    what stands before the heads; and a tensor of another size is refused."""
    rows = np.arange(4 + 6 * 2)  # 4 of q and k, then 2 key heads of 3 value heads of 2
    tiled = np.concatenate([rows[:4], 4 + np.array([0, 1, 6, 7, 2, 3, 8, 9, 4, 5, 10, 11])])
    assert llama2_convert.untiled(tiled, 4, 2, 3, 2).tolist() == rows.tolist()
    matrix = np.arange(5)[:, None] * 100 + tiled[None, :]
    assert (llama2_convert.untiled(matrix, 4, 2, 3, 2, axis=1) == np.arange(5)[:, None] * 100 + rows[None, :]).all()
    for shape in TILED_SHAPES:
        text = qwen35_gguf(**QWEN35_SHAPES[shape])[0]["text_config"]
        keys, values = text["linear_num_key_heads"], text["linear_num_value_heads"]
        axis, places = tiled_places("linear_attn.in_proj_qkv.weight", text)
        # the entry Hugging Face has at place i is at the GGUF's place where places says i
        first = 2 * keys * text["linear_key_head_dim"]
        gguf = np.empty(len(places), dtype=np.int64)
        gguf[np.arange(len(places))] = places
        back = llama2_convert.untiled(gguf, first, keys, values // keys, text["linear_value_head_dim"])
        assert back.tolist() == list(range(len(places)))
    with pytest.raises(ValueError, match="value heads"):
        llama2_convert.untiled(rows[:-1], 4, 2, 3, 2)


def test_a_step_done_that_the_plan_has_not_is_refused():
    """A GGUF's tensor that comes with a step of the plan done (T236) is taken without it, and one said to come with a
    step its plan has not is refused: the 1 would be added to, or left off, a tensor the name table got wrong."""
    assert llama2_convert.left_to_do(("one",), None) == ("one",) and llama2_convert.left_to_do(None, None) is None
    assert llama2_convert.left_to_do(("one",), "one") is None
    assert llama2_convert.left_to_do((("heads", 1, 0, 1, 8), ("one",)), "one") == (("heads", 1, 0, 1, 8),)
    for transform in (None, ("decay",), (("heads", 1, 0, 1, 8),)):
        with pytest.raises(ValueError, match="comes with the step 'one' done"):
            llama2_convert.left_to_do(transform, "one")


def test_t510_agreed_words_formats_values():
    from convert.gguf import _agreed_words
    assert _agreed_words(None) == "none"
    assert _agreed_words(("linear", 8.0)) == "linear by 8"
    assert _agreed_words({"layers": [0, 1, 2, 3, 4, 6, 7, 8, 9, 10], "window": 512, "rope_theta": 10000.0}) == (
        "layers 0 to 4, 6 to 10 with a window of 512 and a RoPE base of 10000"
    )
    assert _agreed_words({"layers": [2], "window": 128, "rope_theta": 10000.5}) == (
        "layers 2 with a window of 128 and a RoPE base of 10000.5"
    )


def test_t306_gguf_v2_neox_reads_hf_interleaved_qkv():
    """T306: 2023 GGUF v2 GPT-NeoX files keep attn_qkv in Hugging Face's interleaved head order (split=False) and
    convert to the exact same checkpoint as safetensors."""
    from test_neox import neox_model
    tensors, config = neox_model()
    v3_unsplit, same = other_gguf(tensors, config, split=False)
    v2_unsplit = b"GGUF" + struct.pack("<I", 2) + v3_unsplit[8:]
    vocab = unigram(config["vocab_size"])
    got = with_original(v2_unsplit, config, vocab, "tokenizer.json", "float32")
    want = safetensors_conversion(same, config, vocab, "float32")
    assert bytes(got.checkpoint) == bytes(want.checkpoint) and got.options == want.options

