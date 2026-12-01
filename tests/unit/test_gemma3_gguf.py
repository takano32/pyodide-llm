# tests/unit/test_gemma3_gguf.py (T775): Gemma 3 GGUF tests split from test_gemma3.py.
"""Google's Gemma 3, the text model (T261): a Qwen3's attention and a gated FFN, with a norm behind each as well as in
front, a GELU in the FFN's gate, an embedding multiplied by the root of its width, and layers of two kinds: most attend
a window of the last positions and turn their q and k by a base of RoPE of their own.

The reference (conftest.naive_gemma3_logits) is written from the Hugging Face tensors the way transformers computes
them, so it checks the converter (the 1 of every norm, q and k turned, the root folded into the table and out of the
last norm, which layers are local ones) and the engine together. tests/reference/reference_gemma3.py holds that reference, and
the engine, to transformers itself (CI: PyTorch is not on the development machine)."""
import json
import struct

import llama2_convert
import numpy as np
import pytest
from conftest import gemma3_model, naive_gemma3_logits, pack_tokenizer, tiny_vocab
from llm import Llama
from test_convert import safetensors_file
from test_gguf import metadata_value, q8_0_blocks, unigram, with_original

# more than the window (4), and a token that comes again
TOKENS = [1, 5, 7, 9, 11, 5, 5, 300, 2, 17, 4]
from test_gemma3 import GEMMA, GGUF_LAYER, GGUF_NAMES, close, options_of, read


def gemma3_gguf(more=(), leave=(), change=None, **shape):
    """A GGUF v3 of a small Gemma 3 the way llama.cpp writes one (as unsloth's gemma-3-270m-it Q8_0 is): Q8_0 matrices,
    F32 norms with the 1 added, q and k as Hugging Face holds them, the embedding as it is, the norm behind the
    attention as post_attention_norm and the one behind the FFN as post_ffw_norm, the window and the full-attention
    layers' base in the metadata and neither the pattern nor the other base (llama.cpp has 6 and 1e4 for those: the
    made-up model's are given in more where they are others). The last norm first, as the real file has it.
    Returns the config.json, the file, and under the Hugging Face names the values it stands for."""
    tensors, config = gemma3_model(**{**GEMMA, **shape})
    stored, same = {}, {}
    for name in sorted(tensors, key=lambda name: name != "model.norm.weight"):
        tensor = tensors[name]
        if name in GGUF_NAMES:
            gguf = GGUF_NAMES[name]
        else:
            _, _, layer, *rest = name.split(".")
            gguf = f"blk.{layer}.{GGUF_LAYER['.'.join(rest[:-1])]}.{rest[-1]}"
        if tensor.ndim == 2:
            blob, held = q8_0_blocks(tensor)
            stored[gguf], same[name] = [blob, 8, tensor.shape], held
        else:
            stored[gguf], same[name] = [(tensor + np.float32(1.0)).astype(np.float32).tobytes(), 0, tensor.shape], tensor
    if change:
        change(stored)
    arch = "gemma3"
    metadata = [("general.architecture", 8, arch), (f"{arch}.block_count", 4, config["num_hidden_layers"]),
                (f"{arch}.context_length", 4, config["max_position_embeddings"]),
                (f"{arch}.embedding_length", 4, config["hidden_size"]),
                (f"{arch}.feed_forward_length", 4, config["intermediate_size"]),
                (f"{arch}.attention.head_count", 4, config["num_attention_heads"]),
                (f"{arch}.attention.head_count_kv", 4, config["num_key_value_heads"]),
                (f"{arch}.attention.layer_norm_rms_epsilon", 6, config["rms_norm_eps"]),
                (f"{arch}.attention.key_length", 4, config["head_dim"]),
                (f"{arch}.attention.value_length", 4, config["head_dim"]),
                (f"{arch}.rope.freq_base", 6, float(config["rope_theta"])),
                (f"{arch}.attention.sliding_window", 4, config["sliding_window"]),
                ("tokenizer.ggml.model", 8, "llama"), ("tokenizer.ggml.pre", 8, "default"),
                ("tokenizer.ggml.bos_token_id", 4, 2), ("tokenizer.ggml.eos_token_id", 4, 7)]
    metadata = [entry for entry in metadata if entry[0] not in leave] + list(more)
    string = lambda text: struct.pack("<Q", len(text.encode())) + text.encode()
    tokens = [f"w{i}" for i in range(config["vocab_size"])]
    out = [b"GGUF", struct.pack("<IQQ", 3, len(stored), len(metadata) + 3)]
    for key, kind, value in metadata:
        out.append(string(key) + struct.pack("<I", kind))
        out.append(metadata_value(kind, value))
    out.append(string("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, len(tokens)) + b"".join(map(string, tokens)))
    out.append(string("tokenizer.ggml.token_type") + struct.pack("<IIQ", 9, 5, len(tokens)) + struct.pack(f"<{len(tokens)}i", *[1] * len(tokens)))
    out.append(string("tokenizer.ggml.merges") + struct.pack("<IIQ", 9, 8, 0))
    blobs, offset = [], 0
    for gguf, (blob, type_, shape) in stored.items():
        out.append(string(gguf) + struct.pack("<I", len(shape)) + struct.pack(f"<{len(shape)}Q", *reversed(shape))
                   + struct.pack("<IQ", type_, offset))
        blobs.append(blob + b"\0" * (-len(blob) % 32))
        offset += len(blobs[-1])
    head = b"".join(out)
    head += b"\0" * (-len(head) % 32)
    return config, head + b"".join(blobs), same


def safetensors_conversion(same, config, vocabulary, dtype, **more):
    safetensors = safetensors_file(same)
    size = struct.unpack("<Q", safetensors[:8])[0]
    expected = llama2_convert.Conversion(safetensors[8:8 + size].decode(), 8 + size, json.dumps(config), vocabulary,
                                         "tokenizer.json", dtype=dtype, max_seq_len=1 << 20, **more)
    expected.feed(safetensors)
    expected.finish()
    return expected


# llama.cpp's metadata of the 4B's linear RoPE scaling (unsloth's gemma-3-4b-it-GGUF)
SCALED = (("gemma3.rope.scaling.type", 8, "linear"), ("gemma3.rope.scaling.factor", 6, 8.0))
# the real file's metadata: a window, llama.cpp's own pattern (6) and its own base of the local layers (1e4)
AS_PUBLISHED = {"kinds": "ssssslssss", "local_theta": 10000.0, "window": 5}
GGUF_SHAPES = {"as the published one says it": (AS_PUBLISHED, ()),
               "a classifier of its own": ({**AS_PUBLISHED, "shared": False}, ()),
               "a pattern and a base of its own": ({"kinds": "sslssl", "local_theta": 100.0},
                                                   (("gemma3.attention.sliding_window_pattern", 4, 3), ("gemma3.rope.freq_base_swa", 6, 100.0))),
               "the layers one by one": ({"kinds": "slsslsl", "local_theta": 10000.0},
                                         (("gemma3.attention.sliding_window_pattern", 9, (7, [True, False, True, True, False, True, False])),)),
               # T613: the 4B's: its full-attention layers' RoPE scaled linearly
               "the full layers' RoPE scaled": ({**AS_PUBLISHED, "linear": 8.0}, SCALED)}


@pytest.mark.parametrize("dtype", ["int8", "float32", "float16", "int6"])
@pytest.mark.parametrize("shape", GGUF_SHAPES)
def test_a_gemma3_gguf_with_the_originals_files_is_the_safetensors_conversion(shape, dtype):
    """The list's way in: the checkpoint, tokenizer.bin and options of the safetensors of the same values, to the byte.
    The norms come with their 1 added and are not given another; the last norm comes before the table."""
    model, more = GGUF_SHAPES[shape]
    config, file, same = gemma3_gguf(more=more, **model)
    vocabulary = unigram(config["vocab_size"])
    got = with_original(file, config, vocabulary, "tokenizer.json", dtype, piece=700)
    expected = safetensors_conversion(same, config, vocabulary, dtype, piece=700)
    assert bytes(got.checkpoint) == bytes(expected.checkpoint)
    assert bytes(got.tokenizer) == bytes(expected.tokenizer)
    assert got.options == expected.options
    assert got.options["arch"] == "gemma3" and got.options["local"]["layers"] == [l for l, kind in enumerate(model["kinds"]) if kind == "s"]
    if dtype == "float32":
        llama = Llama(bytes(got.checkpoint), pack_tokenizer(tiny_vocab(config["vocab_size"])), **options_of(config))
        want = naive_gemma3_logits(same, read(config), TOKENS)
        for pos, token in enumerate(TOKENS):
            assert close(llama.forward(token, pos), want[pos]), pos


def test_a_gguf_without_a_window_is_a_model_whose_layers_all_attend_everything():
    config, file, _ = gemma3_gguf(leave=("gemma3.attention.sliding_window",), kinds="lll")
    header, base = llama2_convert.gguf_weights(file, json.dumps({**config, "sliding_window": None}))
    assert "model.layers.2.post_feedforward_layernorm.weight" in json.loads(header)


@pytest.mark.parametrize("change, what", [
    ({"layer_types": ["sliding_attention"] * 10}, "sliding-attention layers"),
    ({"sliding_window": 6}, "sliding-attention layers"),
    ({"rope_local_base_freq": 100.0}, "sliding-attention layers"),
    ({"rope_theta": 10000.0}, "RoPE theta"),
    ({"num_key_value_heads": 2, "num_attention_heads": 2}, "number of heads"),
    ({"rms_norm_eps": 1e-5}, "RMSNorm epsilon"),
    ({"head_dim": 16}, "size of a head"),
    ({"model_type": "llama"}, "architecture"),
])
def test_a_gemma3_gguf_that_is_not_the_originals_is_refused(change, what):
    """What no tensor shows: which layers are local, their window, the two bases."""
    config, file, _ = gemma3_gguf(**AS_PUBLISHED)
    llama2_convert.gguf_weights(file, json.dumps(config))  # its own config goes through
    with pytest.raises(ValueError, match=f"its {what} is "):
        llama2_convert.gguf_weights(file, json.dumps({**config, **change}))


@pytest.mark.parametrize("gguf, original", [(8.0, None), (None, 8.0), (8.0, 4.0)])
def test_a_gguf_whose_rope_scaling_is_not_the_originals_is_refused(gguf, original):
    """T613: the full-attention layers' linear scaling is no tensor: a GGUF that says another than the original's is
    another model."""
    config, file, _ = gemma3_gguf(more=(("gemma3.rope.scaling.type", 8, "linear"), ("gemma3.rope.scaling.factor", 6, gguf))
                                  if gguf else (), **AS_PUBLISHED)
    scaled = {**config, "rope_scaling": {"rope_type": "linear", "factor": original} if original else None}
    with pytest.raises(ValueError, match="its RoPE scaling is "):
        llama2_convert.gguf_weights(file, json.dumps(scaled))


def test_a_gguf_that_caps_its_logits_is_refused():
    """A cap is no tensor either: a GGUF that has one where the original has none is another model."""
    config, file, _ = gemma3_gguf(more=[("gemma3.final_logit_softcapping", 6, 30.0)], **AS_PUBLISHED)
    with pytest.raises(ValueError, match="its cap of the logits is 30.0 here and none there"):
        with_original(file, config, unigram(config["vocab_size"]), "tokenizer.json", "int8")
