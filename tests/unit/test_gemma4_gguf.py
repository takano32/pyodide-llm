# tests/unit/test_gemma4_gguf.py (T775): Gemma 4 GGUF tests split from test_gemma4.py.
"""T331: Gemma 4's layers (Google's gemma-4-E2B-it and E4B-it, their language model), through the converter and the
engine's NumPy forward pass, against a reference written from the Hugging Face tensors the way transformers computes
(conftest.naive_gemma4_logits): heads of their own size in the full-attention layers, the proportional RoPE of those,
v normalized without a weight, the scores not scaled, every layer's number it multiplies the stream by, the norms of
their weight, the cap of the logits. Layers that read another's keys and values (T330) and an embedding of every layer
(T329) are not yet: the converter refuses a model that has them, which every published Gemma 4 has."""
import json
import struct

import llama2_convert
import numpy as np
import pytest
from conftest import naive_gemma4_logits, pack_tokenizer, tiny_vocab
from llama2_convert import check_config, normalize
from llm import Llama
from made_up import gemma4_model
from test_gemma3 import TOKENS, close
from test_gemma3_gguf import safetensors_conversion
from test_gemma4 import (
    E2B,
    GGUF_E2B,
    GGUF_LAYER,
    GGUF_NAMES,
    PASSED,
    refusal,
    text,
)
from test_gguf import metadata_value, q8_0_blocks, unigram, with_original


def bfloat16(values):
    """llama.cpp's BF16 (round to nearest even, as torch's): the bytes, and the values they hold."""
    bits = values.astype(np.float32).view(np.uint32).astype(np.uint64)
    kept = ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16)
    return kept.tobytes(), (kept.astype(np.uint32) << 16).view(np.float32).reshape(values.shape)


def gemma4_gguf(table_proportion=None, more=(), leave=(), **shape):
    """A GGUF v3 of a small Gemma 4 the way llama.cpp writes one (as ggml-org's gemma-4-E2B-it Q8_0 is): Q8_0 matrices
    (F32 where a row is not of whole groups of 32), the projection of every layer's embedding as BF16, the norms and
    every layer's number F32 and as they are (llama.cpp adds nothing to a Gemma 4's), q and k as Hugging Face holds
    them, rope_freqs after the table of every layer (1 for the pairs that turn, 1e30 for the others; table_proportion:
    of another part than the model's), the FFN a width a layer where use_double_wide_mlp. Returns the config.json, the
    file, and under the Hugging Face names the values it stands for."""
    tensors, config = gemma4_model(**shape)
    model = text(config)
    prefix = "model.language_model." if "text_config" in config else "model."
    stored, same = {}, {}
    for name, tensor in tensors.items():
        short = name[len(prefix):]
        if short in GGUF_NAMES:
            gguf = GGUF_NAMES[short]
        elif name == "lm_head.weight":
            gguf = "output.weight"
        else:
            _, layer, rest = short.split(".", 2)
            gguf = f"blk.{layer}.{GGUF_LAYER[rest]}"
        if short == "per_layer_model_projection.weight":
            blob, held = bfloat16(tensor)
            stored[gguf], same[name] = [blob, 30, tensor.shape], held
        elif tensor.ndim == 2 and tensor.shape[-1] % 32 == 0:
            blob, held = q8_0_blocks(tensor)
            stored[gguf], same[name] = [blob, 8, tensor.shape], held
        else:
            stored[gguf], same[name] = [tensor.astype(np.float32).tobytes(), 0, tensor.shape], tensor
        if short == "embed_tokens_per_layer.weight":
            wide = model["global_head_dim"]
            turned = int(wide * (table_proportion or model["rope_parameters"]["full_attention"]["partial_rotary_factor"]) / 2)
            table = np.array([1.0] * turned + [1e30] * (wide // 2 - turned), dtype=np.float32)
            stored["rope_freqs.weight"] = [table.tobytes(), 0, table.shape]
    layers, sharing = model["num_hidden_layers"], model["num_kv_shared_layers"]
    widths = [model["intermediate_size"] * (2 if model["use_double_wide_mlp"] and layer >= layers - sharing else 1)
              for layer in range(layers)]
    arch = "gemma4"
    metadata = [("general.architecture", 8, arch), (f"{arch}.block_count", 4, layers),
                (f"{arch}.context_length", 4, model["max_position_embeddings"]),
                (f"{arch}.embedding_length", 4, model["hidden_size"]),
                (f"{arch}.feed_forward_length", *((9, (4, widths)) if model["use_double_wide_mlp"] else (4, widths[0]))),
                (f"{arch}.attention.head_count", 4, model["num_attention_heads"]),
                (f"{arch}.attention.head_count_kv", 4, model["num_key_value_heads"]),
                (f"{arch}.rope.freq_base", 6, model["rope_parameters"]["full_attention"]["rope_theta"]),
                (f"{arch}.rope.freq_base_swa", 6, model["rope_parameters"]["sliding_attention"]["rope_theta"]),
                (f"{arch}.attention.layer_norm_rms_epsilon", 6, model["rms_norm_eps"]),
                (f"{arch}.attention.key_length", 4, model["global_head_dim"]),
                (f"{arch}.attention.value_length", 4, model["global_head_dim"]),
                (f"{arch}.attention.sliding_window", 4, model["sliding_window"]),
                (f"{arch}.attention.shared_kv_layers", 4, sharing),
                (f"{arch}.embedding_length_per_layer_input", 4, model["hidden_size_per_layer_input"]),
                (f"{arch}.attention.sliding_window_pattern", 9, (7, [kind == "sliding_attention" for kind in model["layer_types"]])),
                (f"{arch}.attention.key_length_swa", 4, model["head_dim"]),
                (f"{arch}.attention.value_length_swa", 4, model["head_dim"]),
                (f"{arch}.rope.dimension_count", 4, model["global_head_dim"]),
                (f"{arch}.rope.dimension_count_swa", 4, model["head_dim"]),
                ("tokenizer.ggml.model", 8, "gemma4"), ("tokenizer.ggml.bos_token_id", 4, 2),
                ("tokenizer.ggml.eos_token_id", 4, 1)]
    if model["final_logit_softcapping"]:
        metadata.append((f"{arch}.final_logit_softcapping", 6, model["final_logit_softcapping"]))
    metadata = [entry for entry in metadata if entry[0] not in leave] + list(more)
    string = lambda text: struct.pack("<Q", len(text.encode())) + text.encode()
    out = [b"GGUF", struct.pack("<IQQ", 3, len(stored), len(metadata))]
    for key, kind, value in metadata:
        out.append(string(key) + struct.pack("<I", kind) + metadata_value(kind, value))
    blobs, offset = [], 0
    for gguf, (blob, type_, tensor_shape) in stored.items():
        out.append(string(gguf) + struct.pack("<I", len(tensor_shape)) + struct.pack(f"<{len(tensor_shape)}Q", *reversed(tensor_shape))
                   + struct.pack("<IQ", type_, offset))
        blobs.append(blob + b"\0" * (-len(blob) % 32))
        offset += len(blobs[-1])
    head = b"".join(out)
    head += b"\0" * (-len(head) % 32)
    return config, head + b"".join(blobs), same


GGUF_SHAPES = {"as E2B is": GGUF_E2B,
               "as E4B is: a classifier of its own, one width of FFN": {"kinds": "sslsslsslssl", "sharing": 5, "per_layer": 32,
                                                                           "n_kv_heads": 2, "shared": False},
               "the language model saved alone, no cap, half of a head turns": dict(GGUF_E2B, whole=False, softcap=None,
                                                                                   proportion=0.5)}


@pytest.mark.parametrize("dtype", ["int8", "float32", "int6"])
@pytest.mark.parametrize("shape", GGUF_SHAPES)
def test_a_gemma4_gguf_with_the_originals_files_is_the_safetensors_conversion(shape, dtype):
    """The list's way in (T529): the checkpoint, tokenizer.bin and options of the safetensors of the same values, to the
    byte, the table of every layer among them (the row the page reads from the keeper, T329.2.2's tableHole()). The
    rope_freqs table passes as it streams by, held to the original's quarter."""
    config, file, same = gemma4_gguf(**GGUF_SHAPES[shape])
    vocabulary = unigram(text(config)["vocab_size"])
    got = with_original(file, config, vocabulary, "tokenizer.json", dtype, piece=700)
    expected = safetensors_conversion(same, config, vocabulary, dtype, piece=700)
    assert bytes(got.checkpoint) == bytes(expected.checkpoint)
    assert bytes(got.tokenizer) == bytes(expected.tokenizer)
    assert got.options == expected.options and got.options["arch"] == "gemma4" and got.options["per_layer"] == 32
    if dtype == "float32":
        passed = {key: value for key, value in got.options.items() if key in PASSED}
        llama = Llama(bytes(got.checkpoint), pack_tokenizer(tiny_vocab(text(config)["vocab_size"])), **passed)
        want = naive_gemma4_logits(same, text(config), TOKENS)
        for pos, token in enumerate(TOKENS):
            assert close(llama.forward(token, pos), want[pos]), pos


@pytest.mark.parametrize("change, what", [
    ({"num_kv_shared_layers": 4}, "layers that read another's keys and values"),
    ({"sliding_window": 6}, "sliding-attention layers"),
    ({"layer_types": ["sliding_attention"] * 2 + ["full_attention"] * 10}, "sliding-attention layers"),
    ({"final_logit_softcapping": None}, "cap of the logits"),
    ({"rms_norm_eps": 1e-5}, "RMSNorm epsilon"),
    ({"head_dim": 32}, "size of a head"),
    ({"num_key_value_heads": 2}, "number of key-value heads"),
])
def test_a_gemma4_gguf_that_is_not_the_originals_is_refused(change, what):
    """What no tensor shows: which layers read another's keys and values, which are local, their window, the cap."""
    config, file, _ = gemma4_gguf(**GGUF_E2B)
    llama2_convert.gguf_weights(file, json.dumps(config))  # its own config goes through
    changed = {**config, "text_config": {**config["text_config"], **change}}
    with pytest.raises(ValueError, match=f"its {what} is "):
        llama2_convert.gguf_weights(file, json.dumps(changed))


def test_a_gemma4_gguf_that_turns_another_part_of_a_head_is_refused_as_it_streams_past():
    """How much of a head turns is the rope_freqs table's alone (rope.dimension_count is the whole head): held to the
    original's as it passes, the header being no different."""
    config, file, _ = gemma4_gguf(table_proportion=0.5, **GGUF_E2B)
    with pytest.raises(ValueError, match="scales its RoPE otherwise than the original"):
        with_original(file, config, unigram(text(config)["vocab_size"]), "tokenizer.json", "int8")


def test_a_gemma4_gguf_alone_is_refused_by_its_vocabulary():
    """Its vocabulary is llama.cpp's gemma4 one, which the engine does not read: refused by that, and not by the table
    (which is not the first tensor, and is no scaling)."""
    _, file, _ = gemma4_gguf(**GGUF_E2B)
    with pytest.raises(ValueError, match="This GGUF has a gemma4 vocabulary"):
        llama2_convert.Conversion.from_gguf(file, dtype="int8")


E4B_GGUF = GGUF_SHAPES["as E4B is: a classifier of its own, one width of FFN"]


def heads_a_layer(counts):
    """A GGUF of the E4B shape above whose attention.head_count_kv is a list, a number a layer (T694: as unsloth's
    Gemma 4 31B says it)."""
    key = "gemma4.attention.head_count_kv"
    return gemma4_gguf(leave=(key,), more=((key, 9, (4, counts)),), **E4B_GGUF)


def test_a_gemma4_gguf_of_one_number_of_key_value_heads_a_layer_is_the_one_of_one_number():
    """T694: a list of the same number for every layer is that number: the conversion of the same file, to the byte."""
    config, file, _ = gemma4_gguf(**E4B_GGUF)
    _, listed, _ = heads_a_layer([2] * 12)
    vocabulary = unigram(text(config)["vocab_size"])
    got, expected = (with_original(gguf, config, vocabulary, "tokenizer.json", "int8") for gguf in (listed, file))
    assert bytes(got.checkpoint) == bytes(expected.checkpoint) and got.options == expected.options


def test_a_gemma4_gguf_whose_full_attention_layers_have_other_key_value_heads():
    """T694 / T332: a Gemma 4 12B/31B GGUF says different key-value heads for sliding vs full-attention layers
    (num_global_key_value_heads); T332 supports it, while an inconsistent list is still refused."""
    _, file, _ = heads_a_layer([2] * 11 + [1])
    with pytest.raises(ValueError, match="its attention heads do not divide the hidden size"):
        llama2_convert.Conversion.from_gguf(file, dtype="int8")


def test_the_full_attention_layers_without_a_v_of_their_own_are_said_as_the_config_json_says_them():
    """T694: as transformers' Gemma4TextConfig names them: attention_k_eq_v where a full-attention layer has a k and no
    v (a 31B's), num_global_key_value_heads where its heads are another number than the sliding layers'."""
    from convert.families.gemma4 import gemma4_gguf_heads

    kinds = ["sliding_attention", "full_attention"] * 2
    tensors = {f"blk.{layer}.attn_{part}.weight": {} for layer in range(4) for part in "kv" if not (layer % 2 and part == "v")}
    assert gemma4_gguf_heads([16, 4, 16, 4], kinds, tensors) == {
        "num_key_value_heads": 16, "num_global_key_value_heads": 4, "attention_k_eq_v": True}
    every = {f"blk.{layer}.attn_{part}.weight": {} for layer in range(4) for part in "kv"}
    assert gemma4_gguf_heads([4, 4, 4, 4], kinds, every) == {"num_key_value_heads": 4}
    assert gemma4_gguf_heads(4, kinds, every) == {"num_key_value_heads": 4}
    assert gemma4_gguf_heads([4, 4, 2, 4], kinds, every) == {"num_key_value_heads": [4, 4, 2, 4]}


def test_a_part_of_a_head_that_turns_no_pair_or_more_than_the_head_is_refused():
    """The quarter of a full-attention layer's head that RoPE turns (partial_rotary_factor) must be a number above 0, at
    most 1 and turn a pair at least, or it is no usable base of RoPE (T640.4: asked after the two bases)."""
    full = E2B["rope_parameters"]["full_attention"]
    for part in (0, 1.5, 1e-3, True):
        config = {**E2B, "rope_parameters": {**E2B["rope_parameters"], "full_attention": {**full, "partial_rotary_factor": part}}}
        assert refusal(config) == "This model cannot be converted: its config.json has no usable base of RoPE.", part
    check_config(normalize({**E2B, "rope_parameters": {**E2B["rope_parameters"], "full_attention": {**full, "partial_rotary_factor": 1.0}}}))
