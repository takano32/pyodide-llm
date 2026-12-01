"""Continuation of test_gguf_check.py (split for T712)."""
import json
import math

import gguf_check
import numpy as np
import pytest
from conftest import synthetic_weights
from llm import rope_frequencies
from make_hf_fixture import field
from test_convert import hugging_face, safetensors_file
from test_gguf import gguf_file, other_gguf, the_other
from test_gguf_check import (
    EPS,
    LFM2,
    LFM2_WRONG,
    LLAMA3,
    QWEN35,
    QWEN35_WRONG,
    SPARK_WRONG,
    TILED_MODELS,
    TILED_TENSORS,
    TILED_WRONG,
    llama_cpp_q8_0,
    model,
    ordinary_model,
    other_model,
    qwen35_directory,
    sentencepiece,
    summary,
    wider_model,
)


@pytest.mark.parametrize("norm", [None, "model.layers.1.self_attn.q_norm.weight", "model.layers.0.self_attn.k_norm.weight"])
def test_a_qwen3_gguf_is_held_to_its_norms_of_q_and_k(tmp_path, capsys, norm):
    """T203: a Qwen3's GGUF (llama.cpp's attn_q_norm and attn_k_norm, heads of another size than dim / heads) passes
    against its original, and a norm of other values does not (unread, the norms went unchecked: no counterpart)."""
    from test_gguf import qwen3_gguf
    config, published, file, same = qwen3_gguf(16)
    original = {name: tensor.copy() for name, tensor in same.items()}
    if norm:
        original[norm] = original[norm][::-1].copy()  # the GGUF now holds another norm than the original's
    (tmp_path / "model.gguf").write_bytes(file)
    (tmp_path / "model.safetensors").write_bytes(safetensors_file(original))
    (tmp_path / "config.json").write_text(json.dumps(published))
    assert gguf_check.check_tensors(tmp_path / "model.gguf", tmp_path) is (norm is None)
    result = summary(capsys)
    assert (result["mismatches"] == 0) is (norm is None)


@pytest.mark.parametrize("wrong", [None, "a value", "the factor", "no yarn"])
def test_a_pq2_0_gguf_is_held_to_its_ternary_original_and_its_yarn(tmp_path, capsys, wrong):
    """T235: Ternary-Bonsai's PQ2_0 blocks against the safetensors of the same ternary weights (0 off: a block holds
    them as they are), read by this file's own reader. One value that is another of the three is past the line (a
    reader that took the bits in another order would move them all), and so is a yarn that is not config.json's."""
    from test_gguf import bonsai_gguf
    config, published, file, same = bonsai_gguf()
    original = {name: tensor.copy() for name, tensor in same.items()}
    if wrong == "a value":
        row = original["model.layers.1.self_attn.v_proj.weight"][3]
        step = np.abs(row[:128]).max()
        row[5] += -step if row[5] > 0 else step
    if wrong == "the factor":
        published = {**published, "rope_scaling": {**published["rope_scaling"], "factor": 2.0}}
    if wrong == "no yarn":
        published = {key: value for key, value in published.items() if key != "rope_scaling"}
    (tmp_path / "model.gguf").write_bytes(file)
    (tmp_path / "model.safetensors").write_bytes(safetensors_file(original))
    (tmp_path / "config.json").write_text(json.dumps(published))
    assert gguf_check.check_tensors(tmp_path / "model.gguf", tmp_path) is (wrong is None)
    result = summary(capsys)
    assert result["mismatches"] == (0 if wrong is None else 1)
    if wrong is None:
        assert result["worst"] == 0 and result["nearest"] == 0
    assert list(result["past_tight"]) == (["blk.1.attn_v.weight"] if wrong == "a value" else [])


@pytest.mark.parametrize("wrong", [None, *QWEN35_WRONG, "another interval"])
def test_a_qwen35_gguf_is_held_to_what_llama_cpp_makes_of_its_original(tmp_path, capsys, wrong):
    """T236: a Qwen3.5's GGUF as llama.cpp writes one (test_gguf.qwen35_gguf) passes against its original, 0 off: the
    norms with their 1, -exp(A_log), the convolution without its axis of one, dt_bias and A_log under their other
    names, the original's names with "model.language_model." in front. An original that is not what the GGUF was made
    of is past the line at that tensor, and a config.json of another interval a mismatch."""
    from test_gguf import qwen35_gguf
    config, file, same = qwen35_gguf(n_layers=4)
    original = {name: tensor.copy() for name, tensor in same.items()}
    if wrong == "the 1 not added to a norm":
        original[QWEN35 + "0.input_layernorm.weight"] += 1  # the GGUF's is then the original's without its 1
    if wrong == "the 1 not added to a head's norm":
        original[QWEN35 + "1.self_attn.q_norm.weight"] += 1
    if wrong == "the 1 added to a linear layer's norm":
        original[QWEN35 + "0.linear_attn.norm.weight"] -= 1
    if wrong == "A_log as it is":
        original[QWEN35 + "2.linear_attn.A_log"] = -np.exp(original[QWEN35 + "2.linear_attn.A_log"])
    if wrong == "another dt_bias":
        original[QWEN35 + "0.linear_attn.dt_bias"] = original[QWEN35 + "2.linear_attn.dt_bias"].copy()
    if wrong == "the gates before q":
        q = original[QWEN35 + "1.self_attn.q_proj.weight"]
        heads = config["text_config"]["num_attention_heads"]
        original[QWEN35 + "1.self_attn.q_proj.weight"] = q.reshape(heads, 2, -1, q.shape[1])[:, ::-1].reshape(q.shape).copy()
    if wrong == "k before q in a linear layer":
        qkv = original[QWEN35 + "2.linear_attn.in_proj_qkv.weight"]
        keys = config["text_config"]["linear_num_key_heads"] * config["text_config"]["linear_key_head_dim"]
        original[QWEN35 + "2.linear_attn.in_proj_qkv.weight"] = np.concatenate([qkv[keys:2 * keys], qkv[:keys], qkv[2 * keys:]])
    if wrong == "the taps the other way round":
        original[QWEN35 + "0.linear_attn.conv1d.weight"] = original[QWEN35 + "0.linear_attn.conv1d.weight"][:, :, ::-1].copy()
    if wrong == "alpha and beta swapped":
        a, b = QWEN35 + "0.linear_attn.in_proj_a.weight", QWEN35 + "0.linear_attn.in_proj_b.weight"
        original[a], original[b] = original[b], original[a]
    if wrong == "another interval":
        config = {**config, "text_config": {**config["text_config"], "full_attention_interval": 4}}
    (tmp_path / "model.gguf").write_bytes(file)
    (tmp_path / "model.safetensors").write_bytes(safetensors_file(original))
    (tmp_path / "config.json").write_text(json.dumps(config))
    assert gguf_check.check_tensors(tmp_path / "model.gguf", tmp_path) is (wrong is None)
    result = summary(capsys)
    if wrong is None:
        assert result["mismatches"] == 0 and result["nearest"] == 0 and result["orders"] == ["as Hugging Face"]
    elif wrong in QWEN35_WRONG:
        past = [QWEN35_WRONG[wrong]] + (["blk.0.ssm_beta.weight"] if wrong.startswith("alpha") else [])
        assert sorted(result["past_tight"]) == sorted(past) and result["mismatches"] == len(past)
    else:
        assert result["mismatches"] >= 1 and result["past_tight"] == {}


@pytest.mark.parametrize("block", [gguf_check.BLOCK, 512])  # the whole tensor at once, and a block of rows at a time
@pytest.mark.parametrize("shape", TILED_MODELS)
def test_a_qwen35_gguf_of_more_value_heads_than_key_heads_passes_tiled(tmp_path, capsys, monkeypatch, block, shape):
    """T245: llama.cpp writes the value heads of such a model tiled (every key head's first value head, then every key
    head's second), in the rows, entries or columns of eight tensors of each linear-attention layer. As it writes
    them, the GGUF is 0 off its original, and the order is said. In blocks of rows too (the real 4B's matrices are
    past BLOCK)."""
    from test_gguf import qwen35_gguf
    monkeypatch.setattr(gguf_check, "BLOCK", block)
    config, file, same = qwen35_gguf(n_layers=4, **TILED_MODELS[shape])
    assert gguf_check.check_tensors(*qwen35_directory(tmp_path, config, file, same))
    out = capsys.readouterr().out
    result = json.loads(out.strip().splitlines()[-1])
    assert result["mismatches"] == 0 and result["nearest"] == 0
    assert result["orders"] == ["as Hugging Face", gguf_check.TILED]
    said = [line.split(" | ")[0][2:] for line in out.splitlines() if line.startswith("| blk.") and gguf_check.TILED in line]
    # whole: every one of the eight in each of the two linear-attention layers. In blocks: the matrices that went by
    # blocks say it too (the small ones still go whole)
    assert sorted(said) == sorted(f"blk.{layer}.{name}" for layer in (0, 2) for name in TILED_TENSORS)


@pytest.mark.parametrize("block", [gguf_check.BLOCK, 512])
@pytest.mark.parametrize("shape", TILED_MODELS)
def test_value_heads_as_hugging_face_has_them_are_not_passed(tmp_path, capsys, monkeypatch, block, shape):
    """A GGUF with the value heads in Hugging Face's order is 0 off its original too, and is not what the page reads
    (nor what llama.cpp runs): every tensor found so is a mismatch."""
    from test_gguf import qwen35_gguf
    monkeypatch.setattr(gguf_check, "BLOCK", block)
    config, file, same = qwen35_gguf(n_layers=4, tile=False, **TILED_MODELS[shape])
    assert not gguf_check.check_tensors(*qwen35_directory(tmp_path, config, file, same))
    result = summary(capsys)
    assert result["orders"] == ["as Hugging Face", gguf_check.UNTILED]
    assert result["nearest"] == 0 and result["past_tight"] == {}
    assert result["mismatches"] == 2 * len(TILED_TENSORS)


def test_value_heads_alike_in_either_order_are_no_mismatch(tmp_path, capsys):
    """T286.5: where every value head has the same value (the 1-bit Bonsai 27B's dt_bias in some layers), tiling
    changes nothing: the order is said as either, and is no mismatch (it was taken for Hugging Face's before)."""
    from test_gguf import qwen35_gguf

    def alike(tensors):
        name = QWEN35 + "0.linear_attn.dt_bias"
        return {**tensors, name: np.full_like(tensors[name], tensors[name][0])}

    config, file, same = qwen35_gguf(n_layers=4, fold=alike, **TILED_MODELS["three to one (the 27B)"])
    assert gguf_check.check_tensors(*qwen35_directory(tmp_path, config, file, same))
    out = capsys.readouterr().out
    result = json.loads(out.strip().splitlines()[-1])
    assert result["mismatches"] == 0 and gguf_check.EITHER in result["orders"]
    said = [line.split(" | ")[0][2:] for line in out.splitlines() if line.startswith("| blk.") and gguf_check.EITHER in line]
    assert said == ["blk.0.ssm_dt.bias"]


def test_value_heads_alike_in_some_key_heads_alone_have_an_order(tmp_path, capsys):
    """T286.5's review: where only some value heads are alike (those of the first key head), tiling moves the rest: the
    order is the file's (tiled), not either."""
    from test_gguf import qwen35_gguf

    def some(tensors):
        name = QWEN35 + "0.linear_attn.dt_bias"
        w = tensors[name].copy()
        w[:3] = w[0]
        return {**tensors, name: w}

    config, file, same = qwen35_gguf(n_layers=4, fold=some, **TILED_MODELS["three to one (the 27B)"])
    assert gguf_check.check_tensors(*qwen35_directory(tmp_path, config, file, same))
    out = capsys.readouterr().out
    result = json.loads(out.strip().splitlines()[-1])
    assert result["mismatches"] == 0 and gguf_check.EITHER not in result["orders"]
    said = [line.split(" | ")[0][2:] for line in out.splitlines() if line.startswith("| blk.0.ssm_dt.bias ")]
    assert said == ["blk.0.ssm_dt.bias"] and gguf_check.TILED in next(
        line for line in out.splitlines() if line.startswith("| blk.0.ssm_dt.bias "))


def test_value_heads_as_hugging_face_has_them_are_counted_beside_heads_alike(tmp_path, capsys):
    """T286.5's review: a GGUF in Hugging Face's order of value heads with one tensor whose heads are all alike: that
    one is either, and every other is still a mismatch."""
    from test_gguf import qwen35_gguf

    def alike(tensors):
        name = QWEN35 + "0.linear_attn.dt_bias"
        return {**tensors, name: np.full_like(tensors[name], tensors[name][0])}

    config, file, same = qwen35_gguf(n_layers=4, tile=False, fold=alike, **TILED_MODELS["three to one (the 27B)"])
    assert not gguf_check.check_tensors(*qwen35_directory(tmp_path, config, file, same))
    result = summary(capsys)
    assert set(result["orders"]) == {"as Hugging Face", gguf_check.UNTILED, gguf_check.EITHER}
    assert result["mismatches"] == 2 * len(TILED_TENSORS) - 1


@pytest.mark.parametrize("block", [gguf_check.BLOCK, 512])
@pytest.mark.parametrize("wrong", TILED_WRONG)
def test_a_tiled_gguf_with_two_value_heads_of_its_original_swapped_is_caught(tmp_path, capsys, monkeypatch, block, wrong):
    """The second and the third value head of one tensor of the original change places (in a model of three to a key
    head they are tiled apart): that tensor is past the line, and no other."""
    from test_gguf import qwen35_gguf
    monkeypatch.setattr(gguf_check, "BLOCK", block)
    config, file, same = qwen35_gguf(n_layers=4, **TILED_MODELS["three to one (the 27B)"])
    text = config["text_config"]
    name, past, kind = TILED_WRONG[wrong]
    original = {key: tensor.copy() for key, tensor in same.items()}
    w = original[QWEN35 + name]
    size = 1 if kind == "entries" else text["linear_value_head_dim"]
    first = 2 * text["linear_num_key_heads"] * text["linear_key_head_dim"] if kind == "v" else 0
    moved = np.moveaxis(w, 1 if kind == "columns" else 0, 0).copy()
    a, b = slice(first + size, first + 2 * size), slice(first + 2 * size, first + 3 * size)
    moved[a], moved[b] = moved[b].copy(), moved[a].copy()
    original[QWEN35 + name] = np.ascontiguousarray(np.moveaxis(moved, 0, 1 if kind == "columns" else 0))
    assert not gguf_check.check_tensors(*qwen35_directory(tmp_path, config, file, original))
    result = summary(capsys)
    assert list(result["past_tight"]) == [past]


def test_the_three_tables_of_the_eight_tensors_say_the_same():
    """Which tensors of a linear-attention layer llama.cpp reorders, how much of an axis stands before the heads, how wide
    a head is there and along which axis are written in three places (T245: apart, so that each holds the others): the
    converter's, in Hugging Face's names; this check's, in llama.cpp's; and test_gguf's, which writes the GGUFs. One that
    differs is a mistake in it."""
    import llama2_convert
    import test_gguf

    names = {"in_proj_qkv.weight": "attn_qkv.weight", "in_proj_z.weight": "attn_gate.weight", "in_proj_a.weight": "ssm_alpha.weight",
             "in_proj_b.weight": "ssm_beta.weight", "dt_bias": "ssm_dt.bias", "A_log": "ssm_a", "conv1d.weight": "ssm_conv1d.weight",
             "out_proj.weight": "ssm_out.weight"}
    converters = {names[name]: value for name, value in llama2_convert.QWEN35_TILED.items()}
    assert converters == gguf_check.VALUE_HEADS
    assert set(converters) == set(TILED_TENSORS)
    writers = {names[name.rsplit("linear_attn.", 1)[-1]]: value for name, value in test_gguf.QWEN35_VALUE_HEADS.items()}
    assert writers == converters


def test_tiled_is_llama_cpps_order():
    """Hugging Face's value head h * per + j is at place j * keys + h of the GGUF, after what stands before the heads."""
    rows = np.arange(4 + 6 * 2)  # 4 of q and k, then 2 key heads of 3 value heads of 2
    assert gguf_check.tiled(rows, 4, 2, 3, 2, 0).tolist() == [0, 1, 2, 3, 4, 5, 10, 11, 6, 7, 12, 13, 8, 9, 14, 15]
    matrix = np.arange(3)[:, None] * 100 + rows[None, :]
    assert gguf_check.tiled(matrix, 4, 2, 3, 2, 1)[2].tolist() == [200 + i for i in gguf_check.tiled(rows, 4, 2, 3, 2, 0)]
    text = {"linear_num_key_heads": 16, "linear_num_value_heads": 48, "linear_key_head_dim": 128, "linear_value_head_dim": 128}
    assert gguf_check.value_heads("blk.0.attn_qkv.weight", text) == (4096, 16, 3, 128, 0)
    assert gguf_check.value_heads("blk.0.ssm_out.weight", text) == (0, 16, 3, 128, 1)
    assert gguf_check.value_heads("blk.0.ssm_a", text) == (0, 16, 3, 1, 0)
    assert gguf_check.value_heads("blk.0.ssm_norm.weight", text) is None  # one norm for all the heads
    assert gguf_check.value_heads("blk.0.attn_qkv.weight", {**text, "linear_num_value_heads": 16}) is None


@pytest.mark.parametrize("block", [gguf_check.BLOCK, 512])  # the whole tensor at once, and a block of rows at a time
@pytest.mark.parametrize("wrong", [None, *LFM2_WRONG, "other layers", "other taps", "another FFN", "q turned"])
def test_an_lfm2_gguf_is_held_to_what_llama_cpp_makes_of_its_original(tmp_path, capsys, monkeypatch, block, wrong):
    """T260: an LFM2's GGUF as llama.cpp writes one (test_lfm2.lfm2_gguf) passes against its original, 0 off: the
    convolution without its axis of one, the last norm as token_embd_norm, the convolution layer's tensors as
    shortconv.*, the FFN's w1, w3 and w2 as gate, up and down, q and k as Hugging Face has them, the key-value heads a
    number a layer. An original that is not what the GGUF was made of is past the line at that tensor; a config.json of
    other layers, other taps or another size of the FFN is a mismatch; q and k turned as a Llama's are an order the
    page's reader does not read."""
    from test_lfm2 import lfm2_gguf
    monkeypatch.setattr(gguf_check, "BLOCK", block)
    config, file, same = lfm2_gguf()
    original = {name: tensor.copy() for name, tensor in same.items()}
    dim = config["hidden_size"]

    def swap(a, b):
        original[LFM2 + a], original[LFM2 + b] = original[LFM2 + b], original[LFM2 + a]
    if wrong == "the taps the other way round":
        original[LFM2 + "0.conv.conv.weight"] = original[LFM2 + "0.conv.conv.weight"][:, :, ::-1].copy()
    if wrong == "B and C swapped in the matrix in":
        w = original[LFM2 + "1.conv.in_proj.weight"]
        original[LFM2 + "1.conv.in_proj.weight"] = np.concatenate([w[dim:2 * dim], w[:dim], w[2 * dim:]])
    if wrong == "the matrix out of another layer":
        original[LFM2 + "0.conv.out_proj.weight"] = original[LFM2 + "1.conv.out_proj.weight"].copy()
    if wrong == "w1 and w3 swapped":
        swap("2.feed_forward.w1.weight", "2.feed_forward.w3.weight")
    if wrong == "another last norm":
        original["model.embedding_norm.weight"] = original[LFM2 + "0.ffn_norm.weight"].copy()
    if wrong == "the norms of q's and k's heads swapped":
        swap("2.self_attn.q_layernorm.weight", "2.self_attn.k_layernorm.weight")
    if wrong == "the operator's norm and the FFN's swapped":
        swap("3.operator_norm.weight", "3.ffn_norm.weight")
    if wrong == "other layers":
        config = {**config, "layer_types": ["conv", "full_attention"] * 4}
    if wrong == "other taps":
        config = {**config, "conv_L_cache": 4}
    if wrong == "another FFN":
        config = {**config, "block_auto_adjust_ff_dim": False}
    if wrong == "q turned":
        # the GGUF's q as Hugging Face has it is this original's q turned as llama.cpp turns a Llama's
        name, heads = LFM2 + "2.self_attn.q_proj.weight", config["num_attention_heads"]
        q = original[name]
        original[name] = q.reshape(heads, -1, 2, q.shape[1]).swapaxes(1, 2).reshape(q.shape).copy()
    (tmp_path / "model.gguf").write_bytes(file)
    (tmp_path / "model.safetensors").write_bytes(safetensors_file(original))
    (tmp_path / "config.json").write_text(json.dumps(config))
    assert gguf_check.check_tensors(tmp_path / "model.gguf", tmp_path) is (wrong is None)
    result = summary(capsys)
    if wrong is None:
        assert result["mismatches"] == 0 and result["nearest"] == 0 and result["orders"] == ["as Hugging Face"]
    elif wrong in LFM2_WRONG:
        assert sorted(result["past_tight"]) == sorted(LFM2_WRONG[wrong]) and result["mismatches"] == len(LFM2_WRONG[wrong])
    elif wrong == "q turned":
        assert result["unread_orders"] == {"blk.2.attn_q.weight": "turned (llama2.c order)"} and result["past_tight"] == {}
    else:
        assert result["mismatches"] >= 1 and result["past_tight"] == {}


@pytest.mark.parametrize("block", [None, 1024])
def test_a_gguf_of_wider_weights_than_the_bfloat16_original_passes(tmp_path, capsys, monkeypatch, block):
    """Its Q8_0 matrices are past TIGHT against the Q8_0 of the original (they were rounded from other values), its
    float32 tensors are not the original's: both are what wider weights give, and none of their values is outside.
    (block: the matrices a block of rows at a time, as the real ones are)"""
    if block:
        monkeypatch.setattr(gguf_check, "BLOCK", block)
    assert gguf_check.check_tensors(*wider_model(tmp_path))
    result = summary(capsys)
    assert result["mismatches"] == 0 and result["from_wider"] > 10, result
    assert len(result["past_tight"]) == 0


def test_a_wider_gguf_shows_its_distance_and_keeps_it_out_of_the_worst(tmp_path, capsys):
    """The line of TIGHT is not moved: the distance of each tensor is still printed (it is what the table is read
    for), a tensor let through by the reading is marked, and the worst distance is of the tensors that were not"""
    assert gguf_check.check_tensors(*wider_model(tmp_path))
    out = capsys.readouterr().out
    result = json.loads(out.strip().splitlines()[-1])
    distances = [float(line.split("|")[5].split()[0]) for line in out.splitlines() if "(wider than its bfloat16 original)" in line]
    assert len(distances) == result["from_wider"] > 10 and max(distances) > gguf_check.TIGHT
    assert result["nearest"] <= gguf_check.TIGHT


def test_an_ordinary_gguf_of_a_bfloat16_original_is_not_from_wider(tmp_path, capsys):
    """Q8_0 of the bfloat16 values themselves: within TIGHT of a reference as always, and nothing is counted"""
    shape, weights = synthetic_weights(dim=32, hidden_dim=64, vocab_size=320, seq_len=128, n_kv_heads=4, shared=True)
    tensors, published = hugging_face(shape, weights, True)
    published = {**published, "rms_norm_eps": 1e-5, "rope_theta": 10000.0}
    original = {name: gguf_check.bfloat16_of(tensor) for name, tensor in tensors.items()}
    file, _ = gguf_file(original, published, 320, theta=10000.0, more=[EPS])
    (tmp_path / "model.gguf").write_bytes(file)
    (tmp_path / "model.safetensors").write_bytes(safetensors_file(original, stored="BF16"))
    (tmp_path / "config.json").write_text(json.dumps(published))
    assert gguf_check.check_tensors(tmp_path / "model.gguf", tmp_path)
    result = summary(capsys)
    assert result["from_wider"] == 0 and result["mismatches"] == 0 and result["nearest"] <= gguf_check.TIGHT


def test_a_wider_gguf_in_an_order_the_reader_does_not_read_is_still_unread(tmp_path, capsys):
    """q and k left as Hugging Face has them are not what the page reads of a Llama, however near their values are:
    the reading that lets wider values through must not let their order through"""
    assert not gguf_check.check_tensors(*wider_model(tmp_path, turned=False))
    result = summary(capsys)
    assert sorted(result["unread_orders"]) == sorted(name for name in result["unread_orders"] if name.endswith(("attn_q.weight", "attn_k.weight")))
    assert len(result["unread_orders"]) == 4 and result["past_tight"] == {}


def test_the_same_gguf_against_a_float32_original_does_not(tmp_path, capsys):
    """Only a bfloat16 original has the rounding to allow for: stored as float32, the same values are the model's own"""
    gguf, directory = wider_model(tmp_path)
    from llama2_convert import Safetensors
    data = (directory / "model.safetensors").read_bytes()
    held = Safetensors(lambda offset, length: data[offset:offset + length])
    tensors = {name: held.rows(name, 0, held.shape(name)[0]).reshape(held.shape(name)).astype(np.float32) for name in held.tensors}
    (directory / "model.safetensors").write_bytes(safetensors_file(tensors))
    assert not gguf_check.check_tensors(gguf, directory)
    result = summary(capsys)
    assert result["from_wider"] == 0 and len(result["past_tight"]) > 10


@pytest.mark.parametrize("block", [None, 1024])
@pytest.mark.parametrize("tensor", ["model.layers.1.post_attention_layernorm.weight", "model.layers.0.mlp.up_proj.weight"])
@pytest.mark.parametrize("fault", ["scaled", "noise", "one"])
def test_other_weights_are_outside_what_wider_weights_give(tmp_path, capsys, monkeypatch, tensor, fault, block):
    """A float32 norm and a Q8_0 matrix: 0.4% larger, with 0.5% of noise (a fine-tune), and with one value moved by a
    quarter of the tensor's largest (a few of Q8_0's steps)"""
    def change(tensors):
        values = tensors[tensor]
        if fault == "scaled":
            values = values * np.float32(1.004)
        elif fault == "noise":
            values = values * (1 + 0.005 * np.random.default_rng(7).standard_normal(values.shape)).astype(np.float32)
        else:
            values = values.copy()
            values.reshape(-1)[5] += np.float32(0.25) * np.abs(values).max()
        tensors[tensor] = values

    if block:
        monkeypatch.setattr(gguf_check, "BLOCK", block)
    assert not gguf_check.check_tensors(*wider_model(tmp_path, change=change))
    result = summary(capsys)
    assert len(result["past_tight"]) == 1 and result["mismatches"] == 1, result
    assert next(iter(result["past_tight"])).endswith(("ffn_up.weight", "ffn_norm.weight"))


def test_what_is_outside_a_bfloat16s_rounding():
    """outside_bfloat16() on values it can be reckoned for by hand"""
    wide = np.float32([1.0 + 2 ** -9, 1.0 + 2 ** -8 + 2 ** -20, -3.0, 0.0] * 8)  # half a step under, just over half, exact
    original = gguf_check.bfloat16_of(wide)
    assert original[:4].tolist() == [1.0, 1.0 + 2 ** -7, -3.0, 0.0]
    assert gguf_check.outside_bfloat16(wide, original, None) == 0
    moved = wide.copy()
    moved[0] = np.float32(1.0 + 2 ** -8 + 2 ** -20)  # rounds up now: no longer the original's 1.0
    assert gguf_check.outside_bfloat16(moved, original, None) == 1
    # Q8_0: a block's scale d and its values; half a step and bfloat16's half step are the room
    d = np.float16(3.0 / 127)
    codes = np.rint(wide / np.float32(d)).astype(np.int8).reshape(1, 32)
    values = (codes * np.float32(d)).reshape(-1)
    assert gguf_check.outside_bfloat16(values, original, (codes, np.array([d]))) == 0
    off = values.copy()
    off[1] += np.float32(d)  # one step more: 1.5 steps from where it was rounded
    assert gguf_check.outside_bfloat16(off, original, (codes, np.array([d]))) == 1
    assert gguf_check.outside_bfloat16(np.full(32, np.nan, np.float32), original, (codes, np.array([d]))) == 32


@pytest.mark.parametrize("width", [0.03, 0.001, 0.0001])
def test_wider_weights_of_any_width_are_not_outside(width):
    """llama.cpp's Q8_0 of float32 weights against the bfloat16 original, with a scale under float16's normal range
    for the narrow ones (T307's review: a matrix 0.001 wide had values outside from float16's smallest step alone)"""
    wide = (np.random.default_rng(3).standard_normal((64, 128)) * width).astype(np.float32)
    groups = wide.reshape(-1, 32)
    d = np.abs(groups).max(axis=1) / 127
    scaled = groups / d[:, None]
    codes = (np.sign(scaled) * np.floor(np.abs(scaled) + 0.5)).astype(np.int8)
    scales = d.astype(np.float16)
    values = (codes * scales.astype(np.float32)[:, None]).reshape(wide.shape)
    assert gguf_check.outside_bfloat16(values, gguf_check.bfloat16_of(wide), (codes, scales)) == 0


@pytest.mark.parametrize("scale", [1.002, 1.003])
def test_an_ordinary_gguf_is_held_to_tight_alone(tmp_path, capsys, scale):
    """The per-value reading is for a GGUF that shows it was made of wider weights (made_from_wider()): a Q8_0 matrix
    of an ordinary one that is 0.2% too large is 2e-3 off, past TIGHT, and every one of its values is within the
    room that reading leaves (the review: a scale up to 1.003 and a bias of a tenth of a step went through it)"""
    def change(tensors):
        tensors["model.layers.0.mlp.up_proj.weight"] = tensors["model.layers.0.mlp.up_proj.weight"] * np.float32(scale)

    assert not gguf_check.check_tensors(*ordinary_model(tmp_path, change))
    result = summary(capsys)
    assert result["wider_source"] is False and result["from_wider"] == 0
    assert list(result["past_tight"]) == ["blk.0.ffn_up.weight"]


def test_what_shows_a_gguf_was_made_from_wider_weights(tmp_path, capsys):
    """A tensor kept whole that is not the original's but rounds to it. The wider model has them; an ordinary one's
    are the original's; a norm 0.4% off is not the bfloat16 of anything near the original's"""
    (tmp_path / "wider").mkdir()
    assert gguf_check.check_tensors(*wider_model(tmp_path / "wider"))
    assert summary(capsys)["wider_source"] is True
    (tmp_path / "ordinary").mkdir()
    assert gguf_check.check_tensors(*ordinary_model(tmp_path / "ordinary"))
    assert summary(capsys)["wider_source"] is False
    (tmp_path / "off").mkdir()
    def change(tensors):
        for name, values in tensors.items():
            if name.endswith("norm.weight"):
                tensors[name] = values * np.float32(1.004)
    assert not gguf_check.check_tensors(*wider_model(tmp_path / "off", change=change))
    assert summary(capsys)["wider_source"] is False


@pytest.mark.parametrize("wrong", [None, *SPARK_WRONG])
def test_a_spark_gguf_is_held_to_its_original(tmp_path, capsys, wrong):
    """T343: a Spark-X2.5's GGUF as XHToken's are (test_spark.spark_gguf: q, k and v one matrix in Hugging Face's
    order, the gate of the heads, the embedding under the model's own name) passes against its original, 0 off; an
    original that is not what the GGUF was made of is past the line at that tensor. Before T343 every attn_qkv,
    attn_gate and attn_output and the embedding were mismatches here (no names of the family)."""
    from test_spark import spark_gguf
    config, file, same = spark_gguf()
    original = {name: tensor.copy() for name, tensor in same.items()}
    layer = "model.layers.{}.self_attn."
    q, keys = config["num_attention_heads"] * config["head_dim"], config["num_key_value_heads"] * config["head_dim"]
    if wrong == "the gates of two layers swapped":
        a, b = layer.format(0) + "g_proj.weight", layer.format(1) + "g_proj.weight"
        original[a], original[b] = original[b], original[a]
    if wrong == "k before q":
        qkv = original[layer.format(2) + "q_k_v_proj.weight"]
        original[layer.format(2) + "q_k_v_proj.weight"] = np.concatenate([qkv[q:q + keys], qkv[:q], qkv[q + keys:]])
    if wrong == "q turned as a Llama's GGUF has it":
        qkv = original[layer.format(3) + "q_k_v_proj.weight"]
        turned = qkv[:q].reshape(config["num_attention_heads"], config["head_dim"] // 2, 2, -1).swapaxes(1, 2)
        original[layer.format(3) + "q_k_v_proj.weight"] = np.concatenate([turned.reshape(q, -1), qkv[q:]])
    (tmp_path / "model.gguf").write_bytes(file)
    (tmp_path / "model.safetensors").write_bytes(safetensors_file(original))
    (tmp_path / "config.json").write_text(json.dumps(config))
    assert gguf_check.check_tensors(tmp_path / "model.gguf", tmp_path) is (wrong is None)
    result = summary(capsys)
    if wrong is None:
        assert result["mismatches"] == 0 and result["nearest"] == 0
    else:
        assert sorted(result["past_tight"]) == SPARK_WRONG[wrong] and result["mismatches"] == len(SPARK_WRONG[wrong])

