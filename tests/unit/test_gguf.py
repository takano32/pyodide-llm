# GGUF as a source (T74): a GGUF written here the way llama.cpp writes one (Q8_0 matrices, F32 vectors, q and k of
# a Llama turned into llama2.c's order, a Qwen2's left alone) must give the very checkpoint that the safetensors of
# the same values gives. The real file is checked by tests/gguf_check.py.
import json
import math
import struct

import llama2_convert
import numpy as np
import pytest
from conftest import synthetic_weights
from gguf_helpers import (
    BONSAI_ENTRIES as BONSAI_ENTRIES,
)
from gguf_helpers import (
    BONSAI_SIZES as BONSAI_SIZES,
)
from gguf_helpers import (
    CONV1D as CONV1D,
)
from gguf_helpers import (
    EPS as EPS,
)
from gguf_helpers import (
    GPT2_NAMES as GPT2_NAMES,
)
from gguf_helpers import (
    LAYER as LAYER,
)
from gguf_helpers import (
    LLAMA3 as LLAMA3,
)
from gguf_helpers import (
    NAMES as NAMES,
)
from gguf_helpers import (
    NEOX_NAMES as NEOX_NAMES,
)
from gguf_helpers import (
    QWEN35 as QWEN35,
)
from gguf_helpers import (
    QWEN35_LAYER as QWEN35_LAYER,
)
from gguf_helpers import (
    QWEN35_NAMES as QWEN35_NAMES,
)
from gguf_helpers import (
    QWEN35_SHAPES as QWEN35_SHAPES,
)
from gguf_helpers import (
    QWEN35_VALUE_HEADS as QWEN35_VALUE_HEADS,
)
from gguf_helpers import (
    QWEN35_WHOLE as QWEN35_WHOLE,
)
from gguf_helpers import (
    TILED_SHAPES as TILED_SHAPES,
)
from gguf_helpers import (
    TURNED as TURNED,
)
from gguf_helpers import (
    YARN as YARN,
)
from gguf_helpers import (
    bonsai_gguf as bonsai_gguf,
)
from gguf_helpers import (
    fed as fed,
)
from gguf_helpers import (
    file_without_it as file_without_it,
)
from gguf_helpers import (
    gguf_file as gguf_file,
)
from gguf_helpers import (
    gguf_name as gguf_name,
)
from gguf_helpers import (
    listed_options as listed_options,
)
from gguf_helpers import (
    llama3_table as llama3_table,
)
from gguf_helpers import (
    metadata_value as metadata_value,
)
from gguf_helpers import (
    other_gguf as other_gguf,
)
from gguf_helpers import (
    pq2_0_blocks as pq2_0_blocks,
)
from gguf_helpers import (
    q8_0_blocks as q8_0_blocks,
)
from gguf_helpers import (
    qwen3_gguf as qwen3_gguf,
)
from gguf_helpers import (
    qwen35_gguf as qwen35_gguf,
)
from gguf_helpers import (
    safetensors_conversion as safetensors_conversion,
)
from gguf_helpers import (
    sentencepiece as sentencepiece,
)
from gguf_helpers import (
    the_other as the_other,
)
from gguf_helpers import (
    tiled_places as tiled_places,
)
from gguf_helpers import (
    turn as turn,
)
from gguf_helpers import (
    with_original as with_original,
)
from llama2_convert import Conversion, Incomplete, Safetensors, gguf_read
from llm import Llama, rope_frequencies
from made_up import unigram
from test_bias import qwen2
from test_convert import converted, hugging_face, reader, safetensors_file


@pytest.mark.parametrize("dtype", ["int8", "float32"])
@pytest.mark.parametrize("model", ["llama", "llama-own-classifier", "qwen2"])
def test_a_gguf_converts_to_the_checkpoint_of_the_same_values(model, dtype):
    config, weights = synthetic_weights(n_kv_heads=2, shared=model != "llama-own-classifier")
    tensors, published = (qwen2 if model == "qwen2" else hugging_face)(config, weights, model != "llama-own-classifier")
    file, same = gguf_file(tensors, published, config["vocab_size"], "qwen2" if model == "qwen2" else "llama")
    conversion = fed(file, dtype)
    expected = converted(Safetensors(reader(safetensors_file(same))), published, dtype)
    assert bytes(conversion.checkpoint) == expected
    assert conversion.options["arch"] == "llama" and conversion.options["bias"] is (model == "qwen2")
    assert conversion.options["tokenizer_kind"] == "bytebpe" and conversion.options["pretokenizer"] == "gpt2"


@pytest.mark.parametrize("head_size", [0, 16])
def test_a_gguf_says_the_epsilon_and_the_size_of_a_head(head_size):
    """T144 (the review of T124): llama.cpp writes rms_norm_eps as attention.layer_norm_rms_epsilon and head_dim as
    attention.key_length. Unread, the GGUFs of the list (Qwen2.5, TinySwallow: 1e-6) would go back to 1e-5 without a
    word, and heads of another size than dim / heads would be laid out as dim / heads. A key_length of dim / heads
    (every GGUF of the list) is no head_dim in the options: they stay what they were."""
    config, weights = synthetic_weights(n_kv_heads=2, head_size=head_size)
    tensors, published = hugging_face(config, weights, True)
    extra = [("llama.attention.layer_norm_rms_epsilon", 6, 1e-6), ("llama.attention.key_length", 4, config["head_size"])]
    file, same = gguf_file(tensors, published, config["vocab_size"], more=extra)
    conversion = fed(file, "float32")
    assert conversion.options["rms_norm_eps"] == 1e-6
    assert conversion.options.get("head_dim") == (head_size or None)
    assert bytes(conversion.checkpoint) == converted(Safetensors(reader(safetensors_file(same))), published, "float32")


def test_q8_0_comes_back_as_the_same_int8():
    values = (np.random.default_rng(3).standard_normal((4, 64)) * 0.2).astype(np.float32)
    blob, rounded = q8_0_blocks(values)
    back = llama2_convert.q8_0(blob).reshape(values.shape)
    assert np.array_equal(back, rounded)
    ints, scales = llama2_convert.quantize(back)
    assert np.array_equal(ints.astype(np.float32) * scales[:, None], rounded.reshape(-1, 32)), "lossless"


def test_a_short_head_asks_for_more_and_other_files_are_refused():
    config, weights = synthetic_weights()
    tensors, published = hugging_face(config, weights, True)
    file, _ = gguf_file(tensors, published, config["vocab_size"])
    with pytest.raises(Incomplete):
        gguf_read(file[:200])
    with pytest.raises(ValueError, match="not a GGUF"):
        gguf_read(b"PK\x03\x04" + file[4:])
    metadata, found, base = gguf_read(file)
    # make the first matrix a TQ1_0 (type 34, llama.cpp's own ternary type, which is not read: T505.1 reads the K types
    # and the older ones of blocks of 32), or a
    # type 42 (the Q2_0 of Prism's earlier Bonsai files: 2 bits, 64 or 128 to a block): the type is the u32 before its
    # u64 offset in the tensor infos. T230's review: a type 42 file must be refused (T501: as a type that is not read),
    # not read as a type 8 or 142 of the same block size
    at = file.index(b"token_embd.weight") + len(b"token_embd.weight") + 4 + 16
    for kind in (24, 42):
        other = bytearray(file)
        other[at:at + 4] = struct.pack("<I", kind)
        with pytest.raises(ValueError, match=rf"^token_embd\.weight is stored as ggml type {kind}, which is not read\.$"):
            Conversion.from_gguf(bytes(other))


def test_a_q8_0_tensor_whose_rows_are_not_groups_of_32_is_refused():
    """Fable's review of T74: the Q8_0 reader counts 34 bytes per 32 values, so a row that is not a multiple of 32
    would be read at the wrong offsets and write nonsense instead of failing."""
    config, weights = synthetic_weights(dim=48, hidden_dim=64, n_heads=2, n_kv_heads=2)
    tensors, published = hugging_face(config, weights, True)
    file, _ = gguf_file(tensors, published, config["vocab_size"])
    with pytest.raises(ValueError, match="multiple of 32"):
        Conversion.from_gguf(file)


# ---- T136's second stage: the weights of a GGUF with the vocabulary and config.json of the original repository








@pytest.mark.parametrize("dtype", ["int8", "float32"])
@pytest.mark.parametrize("model", ["sentencepiece", "llama3"])
def test_a_gguf_with_the_originals_vocabulary_is_the_safetensors_conversion(model, dtype):
    """The same checkpoint, tokenizer.bin and options as the safetensors of the same values with the same files:
    the GGUF's own vocabulary and settings play no part, and a rope_freqs table is checked and dropped."""
    config, weights = synthetic_weights(n_kv_heads=2, shared=False)
    tensors, published = hugging_face(config, weights, False)
    published["rms_norm_eps"] = 1e-5
    table = None
    if model == "llama3":
        published["rope_scaling"] = LLAMA3
        table = llama3_table(published)
    file, same = gguf_file(tensors, published, config["vocab_size"], extra=None if table is None else {"rope_freqs.weight": table}, more=[EPS])
    vocabulary, name = (sentencepiece(config["vocab_size"]), "tokenizer.model") if model == "sentencepiece" else \
        (unigram(config["vocab_size"]), "tokenizer.json")
    got = with_original(file, published, vocabulary, name, dtype)
    safetensors = safetensors_file(same)
    size = struct.unpack("<Q", safetensors[:8])[0]
    expected = Conversion(safetensors[8:8 + size].decode(), 8 + size, json.dumps(published), vocabulary, name,
                          dtype=dtype, max_seq_len=1 << 20)
    expected.feed(safetensors)
    expected.finish()
    assert bytes(got.checkpoint) == bytes(expected.checkpoint)
    assert bytes(got.tokenizer) == bytes(expected.tokenizer)
    assert got.options == expected.options
    assert (got.options.get("rope_scaling") == LLAMA3) is (model == "llama3")


@pytest.mark.parametrize("change, what", [
    ({"num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 16}, "number of heads"),
    ({"num_key_value_heads": 4}, "number of key-value heads"),
    ({"rope_theta": 500000.0}, "RoPE theta"),
    ({"rms_norm_eps": 1e-6}, "RMSNorm epsilon"),
    ({"model_type": "qwen2"}, "architecture"),
    ({"tie_word_embeddings": False}, "classifier of its own"),
    ({"num_hidden_layers": 1}, "number of layers"),
])
def test_a_gguf_that_is_not_the_originals_is_refused(change, what):
    """What the sizes of the tensors do not show (T136's review, point 5): heads and key-value heads of the same
    product, fewer layers than the GGUF has (it went through, cut to them), a classifier that would silently be the
    embedding, and the numbers that are no tensor."""
    config, weights = synthetic_weights(n_kv_heads=2)
    tensors, published = hugging_face(config, weights, True)
    published["rms_norm_eps"] = 1e-5
    file, _ = gguf_file(tensors, published, config["vocab_size"], more=[EPS])
    llama2_convert.gguf_weights(file, json.dumps(published))  # its own config goes through
    with pytest.raises(ValueError, match=what):
        llama2_convert.gguf_weights(file, json.dumps({**published, **change}))


def test_a_rope_freqs_table_that_is_not_the_originals_scaling_is_refused():
    """A GGUF's rope_freqs is dropped for the engine's own tables (rope_frequencies of rope_scaling): only where the
    two agree. Here it comes after every other tensor, as in Swallow 8B's GGUF, and is refused before finish()."""
    config, weights = synthetic_weights(n_kv_heads=2)
    tensors, published = hugging_face(config, weights, True)
    published["rope_scaling"] = LLAMA3
    table = llama3_table(published)
    table[-1] *= 1.01
    file, _ = gguf_file(tensors, published, config["vocab_size"], extra={"rope_freqs.weight": table})
    vocabulary = sentencepiece(config["vocab_size"])
    with pytest.raises(ValueError, match="scales its RoPE otherwise"):
        with_original(file, published, vocabulary, "tokenizer.model", "int8")
    # without the original's config.json (?hf= of a GGUF) the table is refused as before
    with pytest.raises(ValueError, match="rope_freqs table"):
        Conversion.from_gguf(file)


# ---- T203 (T136's fourth stage): a Qwen3, whose GGUF holds q, k and the norms of their heads in Hugging Face's order


@pytest.mark.parametrize("dtype", ["int8", "float32"])
@pytest.mark.parametrize("head_size", [0, 16])
def test_a_qwen3_gguf_with_the_originals_files_is_the_safetensors_conversion(head_size, dtype):
    """The checkpoint, tokenizer.bin and options of the safetensors of the same values, the norms of q and k with them
    (qk_norm), and heads of another size than dim / heads (head_dim). Unread, the norms would leave a Qwen3 that runs
    as a Llama and writes nonsense without a word."""
    config, published, file, same = qwen3_gguf(head_size)
    vocabulary = unigram(config["vocab_size"])
    got = with_original(file, published, vocabulary, "tokenizer.json", dtype)
    safetensors = safetensors_file(same)
    size = struct.unpack("<Q", safetensors[:8])[0]
    expected = Conversion(safetensors[8:8 + size].decode(), 8 + size, json.dumps(published), vocabulary,
                          "tokenizer.json", dtype=dtype, max_seq_len=1 << 20)
    expected.feed(safetensors)
    expected.finish()
    assert bytes(got.checkpoint) == bytes(expected.checkpoint)
    assert bytes(got.tokenizer) == bytes(expected.tokenizer)
    assert got.options == expected.options
    assert got.options["qk_norm"] is True and got.options.get("head_dim") == (head_size or None)


@pytest.mark.parametrize("head_size", [0, 16])
def test_a_qwen3_gguf_alone_converts_to_the_checkpoint_of_the_same_values(head_size):
    """?hf= of a Qwen3's GGUF alone (its own vocabulary and settings): the same checkpoint, and the options say the
    norms and the size of a head."""
    config, published, file, same = qwen3_gguf(head_size)
    conversion = fed(file, "int8")
    assert bytes(conversion.checkpoint) == converted(Safetensors(reader(safetensors_file(same))), published, "int8")
    assert conversion.options["qk_norm"] is True and conversion.options.get("head_dim") == (head_size or None)
    assert conversion.options["rms_norm_eps"] == pytest.approx(1e-6)


@pytest.mark.parametrize("token", ["bos", "eos"])
def test_a_gguf_alone_that_names_no_bos_or_eos_is_refused(token):
    """The review of T203: unsloth's Qwen3 GGUFs name no BOS (add_bos_token false, no bos_token_id). Alone, the
    conversion took token 1 for it and stopped at it: '"' of a byte-level BPE vocabulary, every answer cut at its first
    lone one. The list takes them with their original's config.json, whose BOS and EOS it has, as before."""
    config, published, file, same = qwen3_gguf(16, **{token: None})
    with pytest.raises(ValueError, match=f"names no {token.upper()} token"):
        fed(file, "int8")
    published = {**published, "bos_token_id": 5, "eos_token_id": 6}
    got = with_original(file, published, unigram(config["vocab_size"]), "tokenizer.json", "int8")
    assert got.options["bos"] == 5 and got.options["stop_tokens"] == [5, 6]


@pytest.mark.parametrize("change, what", [
    ({"model_type": "qwen2"}, "architecture"),
    ({"head_dim": 8}, "size of a head"),
    ({"rms_norm_eps": 1e-5}, "RMSNorm epsilon"),
])
def test_a_qwen3_gguf_that_is_not_the_originals_is_refused(change, what):
    config, published, file, _ = qwen3_gguf(16)
    llama2_convert.gguf_weights(file, json.dumps(published))  # its own config goes through
    with pytest.raises(ValueError, match=what):
        llama2_convert.gguf_weights(file, json.dumps({**published, **change}))


# ---- T235: Prism ML's PQ2_0 (Ternary-Bonsai), ternary blocks of 128 that the engine's int8 holds as they are, and yarn


def test_pq2_0_reads_as_the_fork_does():
    """Every code (3, the +2 d no ternary file has, too) at every place of a byte, under several scales, against the
    fork's dequantize_row_pq2_0 written out value by value."""
    rng = np.random.default_rng(5)
    scales = np.array([0.0, 1.0, -0.5, 0.0123, 6e-8, 65504.0, 3.1e-5], dtype=np.float16)
    codes = rng.integers(0, 4, (len(scales), 128))
    codes[:, :16] = np.tile(np.arange(4), 4)  # each code at each of a byte's four places
    packed = np.zeros((len(scales), 32), dtype=np.uint8)
    for j in range(128):
        packed[:, j // 4] |= (codes[:, j] << (j % 4 * 2)).astype(np.uint8)
    raw = np.concatenate([scales.view(np.uint8).reshape(-1, 2), packed], axis=1).tobytes()
    expected = np.array([[(int(q) - 1) * np.float32(d) for q in row] for row, d in zip(codes, scales, strict=False)], dtype=np.float32)
    assert np.array_equal(llama2_convert.pq2_0(raw).view(np.uint32), expected.reshape(-1).view(np.uint32))
    # and what the test's own writer makes of ternary values comes back as them
    values = rng.integers(-1, 2, (4, 256)).astype(np.float32) * np.float32(0.0625)
    blob, held = pq2_0_blocks(values)
    assert np.array_equal(held, values) and np.array_equal(llama2_convert.pq2_0(blob).reshape(values.shape), values)


def test_int8_holds_a_ternary_block_under_every_scale():
    """What "without loss" is, for all 63488 finite float16 scales (the subnormal ones and the negative ones too): the
    int8 values are exactly 127 times the ternary ones, in every group of 32, and the scale of a group is float32(d) /
    127 rounded to float32. So the engine multiplies 127 * float32(d / 127) where the file says d: not d to the bit,
    but within 6e-8 of it (float32's rounding of the quotient). A scale of 0 is a block of zeros."""
    d = np.arange(1 << 16, dtype=np.uint16).view(np.float16)
    d = d[np.isfinite(d)]
    assert d.size == 63488
    ternary = np.tile(np.array([-1, 0, 1, 1, 0, -1, 0, 1], dtype=np.int64), 16)  # all three in every group of 32
    packed = ((ternary + 1).reshape(32, 4) << (0, 2, 4, 6)).sum(axis=1).astype(np.uint8)
    raw = np.concatenate([d.view(np.uint8).reshape(-1, 2), np.tile(packed, (d.size, 1))], axis=1).tobytes()
    values = llama2_convert.pq2_0(raw).reshape(-1, 128)
    wide = d.astype(np.float32)
    assert np.array_equal(values, ternary.astype(np.float32) * wide[:, None])
    ints, scales = llama2_convert.quantize(values)
    sign = np.sign(wide).astype(np.int64)[:, None]
    assert np.array_equal(ints.reshape(-1, 128), 127 * ternary * sign)
    assert np.array_equal(scales.reshape(-1, 4), np.repeat((np.abs(wide) / np.float32(127.0))[:, None], 4, axis=1))
    some = wide != 0
    stands_for = 127.0 * scales.reshape(-1, 4)[some].astype(np.float64)
    worst = np.max(np.abs(stands_for - np.abs(wide[some]).astype(np.float64)[:, None]) / np.abs(wide[some])[:, None])
    assert 0 < worst < 6e-8, worst
    # six bits (T98, where int8 does not fit): the same, 31 times the ternary values (held as multiples of 4)
    sixes, _ = llama2_convert.quantize6(values[some])
    assert np.array_equal(sixes.reshape(-1, 128), 4 * 31 * ternary * sign[some])




# the three sizes of the list, by what differs between them (the review of T246: only the 1.7B's shape was tried; the 4B's
# heads are wider than dim / heads and its theta is 5e6, the 8B has a classifier of its own and a yarn from 16384)


@pytest.mark.parametrize("dtype", ["int8", "float32", "int6"])
@pytest.mark.parametrize("shape", BONSAI_SIZES)
def test_a_pq2_0_gguf_with_the_originals_files_is_the_safetensors_conversion(dtype, shape):
    """The list's way in (the GGUF's weights, the original's config.json and vocabulary): the checkpoint, tokenizer.bin
    and options of a safetensors file of the values the blocks stand for, yarn in the options for the engine's tables.
    Fed 4096 bytes at a time: a chunk ends within a block and within a row."""
    config, published, file, same = bonsai_gguf(**BONSAI_SIZES[shape])
    metadata, found, _ = gguf_read(file)
    assert {info["type"] for name, info in found.items() if len(info["shape"]) == 2} == {142}
    assert ("output.weight" in found) == ("lm_head.weight" in same) == (not config["shared"])
    vocabulary = unigram(config["vocab_size"])
    got = with_original(file, published, vocabulary, "tokenizer.json", dtype)
    safetensors = safetensors_file(same)
    size = struct.unpack("<Q", safetensors[:8])[0]
    expected = Conversion(safetensors[8:8 + size].decode(), 8 + size, json.dumps(published), vocabulary,
                          "tokenizer.json", dtype=dtype, max_seq_len=1 << 20)
    expected.feed(safetensors)
    expected.finish()
    assert bytes(got.checkpoint) == bytes(expected.checkpoint)
    assert bytes(got.tokenizer) == bytes(expected.tokenizer)
    assert got.options == expected.options
    assert got.options["qk_norm"] is True and got.options["rope_scaling"] == published["rope_scaling"]
    assert got.options["rope_theta"] == published["rope_theta"] and got.options.get("head_dim") == (64 if "heads wider" in shape else None)


# T235 (the owner, 2026-10-11): the list's three Ternary Bonsai turn by a plain RoPE, which their entries say
# (src/models/formats.ts's PLAIN_ROPE); the converter, config.json and the GGUF go on saying yarn




def test_only_the_three_ternary_bonsai_of_the_list_name_a_rope():
    """The entries that say a RoPE of their own are those three (and T286.2's 1-bit 1.7B) and no other: not Ternary Bonsai 2 27B (another model,
    in a rotated basis, which the choice did not cover), nor any other entry whose config.json scales its RoPE."""
    options = listed_options()
    # (T286.2: and the 1-bit Bonsai 1.7B, the same family, the choice carried to it by the maintainer: TASKS.md)
    plain = {*BONSAI_ENTRIES.values(), "hf-bonsai-1.7b", "hf-bonsai-4b", "hf-bonsai-8b"}
    assert {name for name, said in options.items() if "rope_scaling" in said} == plain
    assert all(options[name]["rope_scaling"] == {} for name in plain)
    larger = [name for name in options if name.startswith("hf-ternary-bonsai-2-27b")]
    assert len(larger) == 2 and all(set(options[name]) == {"bos", "stop_tokens", "specials"} for name in larger)


@pytest.mark.parametrize("dtype", ["ternary", "int8", "int6", "float16"])
@pytest.mark.parametrize("shape", BONSAI_SIZES)
def test_the_lists_ternary_bonsai_turn_by_a_plain_rope(dtype, shape):
    """What the page's engine is given for one of the three: the conversion's options (kept ones as well: a manifest's
    JSON), which say config.json's yarn, under the entry's, which say rope_scaling: {} (the worker's merge). The tables
    the engine then makes are the plain ones to the bit (rope_theta's angles, cos and sin times 1), as if the model had
    no scaling, and not yarn's, whose angles and magnitude both differ; what the model computes differs with them."""
    said = {key: value for key, value in listed_options()[BONSAI_ENTRIES[shape]].items() if key not in ("bos", "stop_tokens")}
    assert said == {"rope_scaling": {}}, "besides its tokens, the entry says the RoPE and nothing else"
    config, published, file, same = bonsai_gguf(**BONSAI_SIZES[shape])
    got = with_original(file, published, unigram(config["vocab_size"]), "tokenizer.json", dtype)
    kept = json.loads(json.dumps({key: value for key, value in got.options.items() if key != "template"}))
    assert kept["rope_scaling"] == published["rope_scaling"], "the conversion says the original's yarn, as before"
    make = lambda options: Llama(bytes(got.checkpoint), bytes(got.tokenizer), kernels=None, **options)
    page, yarn = make({**kept, **said}), make(kept)
    unscaled = make({key: value for key, value in kept.items() if key != "rope_scaling"})
    head = page.head_size
    angles = np.arange(page.seq_len)[:, None] * (1.0 / published["rope_theta"] ** (np.arange(0, head, 2, dtype=np.float64) / head))
    assert page.rope_magnitude == 1.0 and yarn.rope_magnitude == pytest.approx(0.1 * math.log(4.0) + 1.0)
    for table, trig, theirs, other in ((page.freq_cis_real, np.cos, unscaled.freq_cis_real, yarn.freq_cis_real),
                                       (page.freq_cis_imag, np.sin, unscaled.freq_cis_imag, yarn.freq_cis_imag)):
        assert table.dtype == np.float32 and np.array_equal(table, trig(angles).astype(np.float32))
        assert np.array_equal(table, theirs)
        assert not np.allclose(table[:64], other[:64], atol=1e-3)
    assert np.all(np.hypot(page.freq_cis_real, page.freq_cis_imag) < 1.0001), "yarn's magnitude (1.1386) is in no value"
    # yarn's angles alone (magnitude 1) are not the plain ones either: the entry takes both of yarn's parts off
    slowed = np.arange(page.seq_len)[:, None] * rope_frequencies(head, published["rope_theta"], published["rope_scaling"])
    assert not np.allclose(page.freq_cis_real[:64], np.cos(slowed)[:64], atol=1e-3)
    ours, theirs = [[np.array(model.forward(token, pos)) for pos, token in enumerate((3, 7, 9, 11))] for model in (page, yarn)]
    assert np.isfinite(ours[3]).all() and not np.allclose(ours[3], theirs[3], atol=1e-4)
    assert all(np.array_equal(a, b) for a, b in zip(ours, [np.array(unscaled.forward(token, pos)) for pos, token in enumerate((3, 7, 9, 11))], strict=False))


@pytest.mark.parametrize("shape", BONSAI_SIZES)
def test_a_float32_engine_turns_by_the_rope_its_options_say(shape):
    """T454: a float32 file holds the tables the converter made of config.json's yarn, and the engine makes its own of
    the options wherever they say a scaling (engine/tensors.py's rope_tables()): the entry's {} are the plain tables
    of the float16 engine to the bit (tests/lib/fixed_outputs.py writes float32, and needs nothing of its own for it), and
    the conversion's own yarn are the file's to the bit. Only options that say no scaling read the file's."""
    page = None
    said = listed_options()[BONSAI_ENTRIES[shape]]
    config, published, file, same = bonsai_gguf(**BONSAI_SIZES[shape])
    made = {}
    for dtype in ("float32", "float16"):
        got = with_original(file, published, unigram(config["vocab_size"]), "tokenizer.json", dtype)
        kept = {key: value for key, value in got.options.items() if key != "template"}
        made[dtype] = got, kept
        if dtype == "float16":
            page = Llama(bytes(got.checkpoint), bytes(got.tokenizer), kernels=None, **{**kept, "rope_scaling": said["rope_scaling"]})
    (got, kept), make = made["float32"], lambda **options: Llama(bytes(got.checkpoint), bytes(got.tokenizer), kernels=None, **options)
    whole = make(**{**kept, "rope_scaling": said["rope_scaling"]})
    assert whole.rope_magnitude == 1.0 and whole.freq_cis_real.dtype == page.freq_cis_real.dtype == np.float32
    assert np.array_equal(whole.freq_cis_real, page.freq_cis_real) and np.array_equal(whole.freq_cis_imag, page.freq_cis_imag)
    # the conversion's own options, yarn: the tables made of them are the file's, magnitude and all
    yarn, unread = make(**kept), make(**{key: value for key, value in kept.items() if key != "rope_scaling"})
    assert kept["rope_scaling"] == published["rope_scaling"] and yarn.rope_magnitude == pytest.approx(0.1 * math.log(4.0) + 1.0)
    assert unread.freq_cis_real[0, 0] == np.float32(0.1 * math.log(4.0) + 1.0), "options that say no scaling read the file's"
    assert np.array_equal(yarn.freq_cis_real, unread.freq_cis_real) and np.array_equal(yarn.freq_cis_imag, unread.freq_cis_imag)
    assert not np.allclose(whole.freq_cis_real[:64], yarn.freq_cis_real[:64], atol=1e-3)


def test_a_pq2_0_gguf_alone_converts_to_the_checkpoint_of_the_same_values():
    """?hf= of such a GGUF alone, were it to name a BOS (Ternary-Bonsai's names none and is refused, as T203 has it):
    yarn's numbers come from the GGUF's own metadata, by config.json's names."""
    config, published, file, same = bonsai_gguf(head_size=64)  # heads of another size than dim / heads: o's rows are 256
    conversion = fed(file, "int8")
    assert bytes(conversion.checkpoint) == converted(Safetensors(reader(safetensors_file(same))), published, "int8")
    assert conversion.options["rope_scaling"] == {"type": "yarn", "factor": 4.0, "original_max_position_embeddings": 8192}
    with pytest.raises(ValueError, match="names no BOS token"):
        fed(bonsai_gguf(bos=None)[2], "int8")
















# ---- T136's third stage: GPT-2 and GPT-NeoX, as llama.cpp's convert_hf_to_gguf.py writes them












# ---- T236: a Qwen3.5 (T229's hybrid attention), as llama.cpp's conversion/qwen.py writes one
# T245: where the value heads of a linear-attention layer stand in a tensor, as (after q and k, entries to a head: all
# of value_dim or one, the axis): what llama.cpp's _LinearAttentionVReorderBase.modify_tensors reorders
# rows of whole groups of 32 (Q8_0), a value head to each key head (the real 0.8B and 2B), heads that do not fill dim




























