"""T3056: LFM3 GGUF converter support, tensor mapping, metadata validation, and forward-pass parity."""
from __future__ import annotations

import json
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

_TESTS_DIR = Path(__file__).resolve().parent
for _sub in (_TESTS_DIR, _TESTS_DIR / "unit"):
    if str(_sub) not in sys.path:
        sys.path.insert(0, str(_sub))

import llama2_convert
from conftest import pack_tokenizer, tiny_vocab
from convert.config import check_config, normalize
from convert.families import GGUF, resolve_gguf_arch
from convert.families.lfm3 import (
    LFM3,
    lfm3_agrees,
    lfm3_gguf_config,
    lfm3_gguf_marks,
    lfm3_options,
    lfm3_rope_freqs,
)
from convert.gguf import gguf_model, gguf_read, gguf_tokenizer, gguf_weights
from convert.plan import checkpoint_form
from llm import Llama
from test_convert import safetensors_file
from test_gguf import metadata_value, q8_0_blocks, with_original
from test_lfm3 import _lfm3_reference, _make_lfm3_weights, _tiny_lfm3_config

_GGUF_TOP_NAMES: dict[str, str] = {
    "model.embed_tokens.weight": "token_embd.weight",
    "model.embedding_norm.weight": "output_norm.weight",
    "lm_head.weight": "output.weight",
}

_GGUF_LAYER_NAMES: dict[str, str] = {
    "operator_norm.weight": "attn_norm.weight",
    "post_operator_norm.weight": "post_attention_norm.weight",
    "ffn_norm.weight": "ffn_norm.weight",
    "post_ffn_norm.weight": "post_ffw_norm.weight",
    "self_attn.q_proj.weight": "attn_q.weight",
    "self_attn.k_proj.weight": "attn_k.weight",
    "self_attn.v_proj.weight": "attn_v.weight",
    "self_attn.o_proj.weight": "attn_output.weight",
    "self_attn.gate_proj.weight": "attn_gate.weight",
    "self_attn.q_norm.weight": "attn_q_norm.weight",
    "self_attn.k_norm.weight": "attn_k_norm.weight",
    "feed_forward.w1.weight": "ffn_gate.weight",
    "feed_forward.w2.weight": "ffn_down.weight",
    "feed_forward.w3.weight": "ffn_up.weight",
    "conv.in_proj.weight": "shortconv.in_proj.weight",
    "conv.conv.weight": "shortconv.conv.weight",
    "conv.out_proj.weight": "shortconv.out_proj.weight",
}


def _byte_level_bpe_vocab(vocab_size: int) -> tuple[list[str], bytes]:
    """Minimal byte-level BPE tokens + matching tokenizer.json string."""
    tokens = [f"w{i}" for i in range(vocab_size)]
    tokens[1] = "<|startoftext|>"
    tokens[2] = "<|im_end|>"
    tok_json = json.dumps(
        {
            "version": "1.0",
            "model": {"type": "BPE", "vocab": {tok: i for i, tok in enumerate(tokens)}, "merges": []},
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": True},
            "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": True},
            "added_tokens": [
                {"id": 1, "content": "<|startoftext|>", "special": True},
                {"id": 2, "content": "<|im_end|>", "special": True},
            ],
        }
    )
    return tokens, tok_json.encode()


def build_lfm3_gguf(
    cfg: dict[str, Any] | None = None,
    *,
    arch: str = "lfm3",
    seed: int = 42,
    untied: bool = False,
    table_proportion: float | None = None,
    include_rope_freqs: bool = True,
    final_norm_name: str = "output_norm.weight",
    pre_tokenizer: str = "lfm2",
    more: tuple[tuple[str, int, Any], ...] = (),
    leave: tuple[str, ...] = (),
) -> tuple[dict[str, Any], bytes, dict[str, np.ndarray]]:
    """Build a synthetic GGUF v3 file matching LiquidAI/LFM3-1.7B-GGUF layout."""
    cfg = dict(cfg or _tiny_lfm3_config())
    if untied:
        cfg["tie_word_embeddings"] = False
    weights = _make_lfm3_weights(cfg, seed=seed)
    if untied:
        rng = np.random.default_rng(seed + 100)
        weights["lm_head.weight"] = rng.normal(0, 0.2, (cfg["vocab_size"], cfg["hidden_size"])).astype(np.float32)

    stored: dict[str, tuple[bytes, int, tuple[int, ...]]] = {}
    same: dict[str, np.ndarray] = {}

    for name, tensor in weights.items():
        if name in _GGUF_TOP_NAMES:
            gguf_name = final_norm_name if name == "model.embedding_norm.weight" else _GGUF_TOP_NAMES[name]
        else:
            _, _, layer, rest = name.split(".", 3)
            gguf_name = f"blk.{layer}.{_GGUF_LAYER_NAMES[rest]}"

        if name.endswith("conv.conv.weight"):
            # GGUF stores (channels, taps) without the singleton axis 1
            squeezed = tensor[:, 0, :].astype(np.float32)
            stored[gguf_name] = (squeezed.tobytes(), 0, squeezed.shape)
            same[name] = tensor.astype(np.float32)
        elif tensor.ndim == 2 and tensor.shape[-1] % 32 == 0:
            blob, held = q8_0_blocks(tensor)
            stored[gguf_name] = (blob, 8, tensor.shape)
            same[name] = held
        else:
            arr = tensor.astype(np.float32)
            stored[gguf_name] = (arr.tobytes(), 0, arr.shape)
            same[name] = arr

    rp = cfg["rope_parameters"]
    full_theta = float(rp["full_attention"]["rope_theta"])
    full_part = float(rp["full_attention"]["partial_rotary_factor"])
    local_theta = float(rp["sliding_attention"]["rope_theta"])
    head_dim = int(cfg["head_dim"])

    if include_rope_freqs:
        prop = full_part if table_proportion is None else float(table_proportion)
        turned = int(head_dim * prop) // 2
        rf = np.array([1.0] * turned + [1e30] * (head_dim // 2 - turned), dtype=np.float32)
        stored["rope_freqs.weight"] = (rf.tobytes(), 0, rf.shape)

    layer_types = cfg["layer_types"]
    kv_counts = [0 if kind == "conv" else int(cfg["num_key_value_heads"]) for kind in layer_types]
    swa_pattern = [kind == "sliding_attention" for kind in layer_types]

    metadata: list[tuple[str, int, Any]] = [
        ("general.architecture", 8, arch),
        (f"{arch}.block_count", 4, int(cfg["num_hidden_layers"])),
        (f"{arch}.context_length", 4, int(cfg["max_position_embeddings"])),
        (f"{arch}.embedding_length", 4, int(cfg["hidden_size"])),
        (f"{arch}.feed_forward_length", 4, int(cfg["intermediate_size"])),
        (f"{arch}.attention.head_count", 4, int(cfg["num_attention_heads"])),
        (f"{arch}.attention.head_count_kv", 9, (4, kv_counts)),
        (f"{arch}.attention.key_length", 4, head_dim),
        (f"{arch}.attention.value_length", 4, head_dim),
        (f"{arch}.attention.layer_norm_rms_epsilon", 6, float(cfg["norm_eps"])),
        (f"{arch}.attention.sliding_window", 4, int(cfg["sliding_window"])),
        (f"{arch}.attention.sliding_window_pattern", 9, (7, swa_pattern)),
        (f"{arch}.rope.dimension_count", 4, head_dim),
        (f"{arch}.rope.freq_base", 6, full_theta),
        (f"{arch}.rope.freq_base_swa", 6, local_theta),
        (f"{arch}.shortconv.l_cache", 4, int(cfg["conv_L_cache"])),
        ("tokenizer.ggml.model", 8, "gpt2"),
        ("tokenizer.ggml.pre", 8, pre_tokenizer),
        ("tokenizer.ggml.bos_token_id", 4, 1),
        ("tokenizer.ggml.eos_token_id", 4, 2),
        ("tokenizer.chat_template", 8, "{{ bos_token }}{% for m in messages %}{{ m.content }}{% endfor %}"),
    ]
    metadata = [entry for entry in metadata if entry[0] not in leave] + list(more)

    def _string(text: str) -> bytes:
        raw = text.encode()
        return struct.pack("<Q", len(raw)) + raw

    tokens, _ = _byte_level_bpe_vocab(int(cfg["vocab_size"]))
    token_types = [1] * len(tokens)
    token_types[1] = 3
    token_types[2] = 3

    out: list[bytes] = [b"GGUF", struct.pack("<IQQ", 3, len(stored), len(metadata) + 3)]
    for key, kind, value in metadata:
        out.append(_string(key) + struct.pack("<I", kind))
        out.append(metadata_value(kind, value))
    out.append(_string("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, len(tokens)) + b"".join(map(_string, tokens)))
    out.append(
        _string("tokenizer.ggml.token_type")
        + struct.pack("<IIQ", 9, 5, len(tokens))
        + struct.pack(f"<{len(tokens)}i", *token_types)
    )
    out.append(_string("tokenizer.ggml.merges") + struct.pack("<IIQ", 9, 8, 0))

    blobs: list[bytes] = []
    offset = 0
    for gguf_name, (blob, ggml_type, shape) in stored.items():
        out.append(
            _string(gguf_name)
            + struct.pack("<I", len(shape))
            + struct.pack(f"<{len(shape)}Q", *reversed(shape))
            + struct.pack("<IQ", ggml_type, offset)
        )
        padded = blob + b"\0" * (-len(blob) % 32)
        blobs.append(padded)
        offset += len(padded)
    head = b"".join(out)
    head += b"\0" * (-len(head) % 32)
    return cfg, head + b"".join(blobs), same


def _safetensors_conversion(same: dict[str, np.ndarray], cfg: dict[str, Any], vocab: bytes, dtype: str):
    blob = safetensors_file(same)
    size = struct.unpack("<Q", blob[:8])[0]
    conv = llama2_convert.Conversion(
        blob[8 : 8 + size].decode(),
        8 + size,
        json.dumps(cfg),
        vocab,
        "tokenizer.json",
        dtype=dtype,
        max_seq_len=1 << 20,
        piece=700,
    )
    conv.feed(blob)
    conv.finish()
    return conv


def test_lfm3_gguf_registry_and_aliases():
    assert "lfm3" in GGUF
    assert GGUF["lfm3"] == ("lfm3", LFM3)
    assert resolve_gguf_arch("lfm3") == "lfm3"
    assert resolve_gguf_arch("LFM3") == "lfm3"
    assert resolve_gguf_arch("lfm-3") == "lfm3"


def test_lfm3_gguf_tensor_mapping_and_metadata():
    cfg, blob, _ = build_lfm3_gguf()
    meta, tensors, base = gguf_read(blob)
    header, own = gguf_model(meta, tensors, base, rope_freqs=True, file_size=len(blob))

    assert own["model_type"] == "lfm3"
    assert own["layer_types"] == cfg["layer_types"]
    assert own["num_key_value_heads"] == cfg["num_key_value_heads"]
    assert own["conv_L_cache"] == cfg["conv_L_cache"]
    assert own["sliding_window"] == cfg["sliding_window"]
    assert own["rope_theta"] == pytest.approx(1000000.0)
    assert own["rope_local_base_freq"] == pytest.approx(10000.0)
    assert own["rope_proportion"] == pytest.approx(0.5)
    assert own["tie_word_embeddings"] is True

    # Key tensor mappings & shapes
    assert "model.embed_tokens.weight" in header
    assert "model.embedding_norm.weight" in header
    assert header["rope_freqs.weight"]["rope_freqs"] is True
    assert header["model.layers.0.conv.conv.weight"]["shape"] == [cfg["hidden_size"], 1, cfg["conv_L_cache"]]
    assert "model.layers.0.post_operator_norm.weight" in header
    assert "model.layers.0.post_ffn_norm.weight" in header
    assert "model.layers.1.self_attn.o_proj.weight" in header
    assert "model.layers.1.self_attn.gate_proj.weight" in header
    assert "model.layers.1.self_attn.q_norm.weight" in header
    assert "model.layers.1.self_attn.k_norm.weight" in header

    normed = normalize(own)
    check_config(normed)
    form = checkpoint_form(normed, header)
    assert form["arch"] == "lfm3"
    assert form["convolution"] == {"layers": "cacaca", "taps": 5}
    assert lfm3_options(normed) == {"rotary": 4, "local": {"layers": [3], "window": 3, "rope_theta": 10000.0}}


def test_lfm3_gguf_tokenizer_integration():
    pre_tokenizer = "lfm2"
    cfg, blob, _ = build_lfm3_gguf(pre_tokenizer=pre_tokenizer)
    meta, _, _ = gguf_read(blob)
    tok_bin, opts, tok_cfg, specials, _ = gguf_tokenizer(meta, cfg["vocab_size"])
    assert len(tok_bin) > 0
    assert opts.get("pretokenizer") == "llama3"
    assert tok_cfg["bos_token"] == "<|startoftext|>"
    assert tok_cfg["eos_token"] == "<|im_end|>"
    assert tok_cfg["chat_template"] is not None
    assert "<|startoftext|>" in specials


def test_lfm3_gguf_token_embd_norm_fallback_and_untied():
    cfg, blob, _ = build_lfm3_gguf(untied=True, final_norm_name="token_embd_norm.weight")
    meta, tensors, base = gguf_read(blob)
    header, own = gguf_model(meta, tensors, base, rope_freqs=True, file_size=len(blob))
    assert own["tie_word_embeddings"] is False
    assert "model.embedding_norm.weight" in header
    assert "lm_head.weight" in header


@pytest.mark.parametrize("dtype", ["float32", "int8"])
def test_lfm3_gguf_with_original_matches_safetensors_byte_for_byte(dtype: str):
    cfg, blob, same = build_lfm3_gguf()
    _, vocab = _byte_level_bpe_vocab(cfg["vocab_size"])
    got = with_original(blob, cfg, vocab, "tokenizer.json", dtype, piece=700)
    expected = _safetensors_conversion(same, cfg, vocab, dtype)
    assert bytes(got.checkpoint) == bytes(expected.checkpoint)
    assert bytes(got.tokenizer) == bytes(expected.tokenizer)
    assert got.options == expected.options


def test_lfm3_gguf_custom_partial_rotary_with_original():
    cfg = _tiny_lfm3_config()
    cfg["rope_parameters"]["full_attention"]["partial_rotary_factor"] = 0.25
    cfg, blob, same = build_lfm3_gguf(cfg)
    _, vocab = _byte_level_bpe_vocab(cfg["vocab_size"])
    got = with_original(blob, cfg, vocab, "tokenizer.json", "float32", piece=700)
    expected = _safetensors_conversion(same, cfg, vocab, "float32")
    assert bytes(got.checkpoint) == bytes(expected.checkpoint)
    assert got.options["rotary"] == 2


def test_lfm3_gguf_standalone_conversion_and_forward_matches_reference():
    """End-to-end standalone GGUF conversion -> Llama forward pass parity against float64 reference."""
    cfg, blob, same = build_lfm3_gguf()
    conv = llama2_convert.Conversion.from_gguf(blob, dtype="float32", max_seq_len=16)
    conv.feed(blob[conv.base:])
    conv.finish()

    opts = conv.options
    assert opts["arch"] == "lfm3"
    assert opts["convolution"] == {"layers": "cacaca", "taps": 5}
    assert opts["rotary"] == 4
    assert opts["local"] == {"layers": [3], "window": 3, "rope_theta": 10000.0}

    model = Llama(
        bytes(conv.checkpoint),
        pack_tokenizer(tiny_vocab(cfg["vocab_size"])),
        dtype="float32",
        arch=opts["arch"],
        convolution=opts["convolution"],
        rotary=opts["rotary"],
        local=opts["local"],
        rms_norm_eps=opts.get("rms_norm_eps", 1e-5),
        rope_theta=opts.get("rope_theta", 10000.0),
    )
    tokens = [1, 7, 15, 3, 22, 9]  # > sliding_window (3) and > conv_L_cache (5)
    ref = _lfm3_reference(same, cfg, tokens)
    for pos, tok in enumerate(tokens):
        got = model.forward(tok, pos)
        max_diff = float(np.max(np.abs(got - ref[pos])))
        assert max_diff < 1e-4, f"pos={pos} max_diff={max_diff}"
        assert int(np.argmax(got)) == int(np.argmax(ref[pos]))


def test_lfm3_gguf_rope_freqs_mismatch_refused():
    cfg, blob, _ = build_lfm3_gguf(table_proportion=0.25)
    _, vocab = _byte_level_bpe_vocab(cfg["vocab_size"])
    with pytest.raises(ValueError, match="scales its RoPE otherwise"):
        with_original(blob, cfg, vocab, "tokenizer.json", "float32", piece=700)


def test_lfm3_gguf_agrees_rejects_mismatched_config():
    cfg, blob, _ = build_lfm3_gguf()
    # Different conv_L_cache
    with pytest.raises(ValueError, match="convolution layers"):
        gguf_weights(blob, json.dumps({**cfg, "conv_L_cache": 7}))
    # Different sliding_window
    with pytest.raises(ValueError, match="sliding-attention layers"):
        gguf_weights(blob, json.dumps({**cfg, "sliding_window": 128}))
    # Different intermediate_size
    with pytest.raises(ValueError, match="intermediate size|size of the FFN"):
        gguf_weights(blob, json.dumps({**cfg, "intermediate_size": 128}))
    # Different tie_word_embeddings (GGUF tied, original untied)
    with pytest.raises(ValueError, match="classifier"):
        gguf_weights(blob, json.dumps({**cfg, "tie_word_embeddings": False}))


def test_lfm3_gguf_without_rope_freqs_uses_dimension_count():
    cfg, blob, _ = build_lfm3_gguf(
        include_rope_freqs=False,
        leave=("lfm3.rope.dimension_count",),
        more=(("lfm3.rope.dimension_count", 4, 4),),
    )
    meta, tensors, base = gguf_read(blob)
    _, own = gguf_model(meta, tensors, base, rope_freqs=True)
    assert own["rope_proportion"] == pytest.approx(0.5)


def test_lfm3_gguf_config_validation_errors():
    with pytest.raises(TypeError, match="callable"):
        lfm3_gguf_config("not_callable", {})  # type: ignore[arg-type]

    base_meta = {
        "block_count": 4,
        "context_length": 32,
        "embedding_length": 32,
        "feed_forward_length": 64,
        "attention.head_count": 4,
        "attention.head_count_kv": [0, 2, 0, 2],
        "attention.key_length": 8,
        "attention.layer_norm_rms_epsilon": 1e-5,
        "attention.sliding_window": 3,
        "attention.sliding_window_pattern": [False, False, False, True],
        "rope.freq_base": 1000000.0,
        "rope.freq_base_swa": 10000.0,
        "shortconv.l_cache": 5,
    }

    def _key(overrides: dict[str, Any]):
        m = {**base_meta, **overrides}
        return lambda name, default=None: m.get(name, default)

    # Length mismatch in head_count_kv
    with pytest.raises(ValueError, match="attention.head_count_kv entries"):
        lfm3_gguf_config(_key({"attention.head_count_kv": [0, 2]}), {})

    # Heterogeneous positive KV head counts
    with pytest.raises(ValueError, match="not one number for all of them"):
        lfm3_gguf_config(_key({"attention.head_count_kv": [0, 2, 0, 4]}), {})

    # Sliding window pattern marks conv layer as sliding
    with pytest.raises(ValueError, match="convolution layer 0 is marked as sliding-window"):
        lfm3_gguf_config(_key({"attention.sliding_window_pattern": [True, False, False, True]}), {})

    # Sliding window pattern length mismatch
    with pytest.raises(ValueError, match="attention.sliding_window_pattern entries"):
        lfm3_gguf_config(_key({"attention.sliding_window_pattern": [False, True]}), {})

    # Invalid shortconv.l_cache
    with pytest.raises(ValueError, match="shortconv.l_cache"):
        lfm3_gguf_config(_key({"shortconv.l_cache": 1}), {})

    # Invalid rope.freq_base_swa
    with pytest.raises(ValueError, match="rope.freq_base_swa"):
        lfm3_gguf_config(_key({"rope.freq_base_swa": -1.0}), {})

    # Conv bias tensor triggers conv_bias=True -> refused by check_config
    cfg = lfm3_gguf_config(_key({}), {"blk.0.shortconv.conv.bias": {"shape": [32]}})
    assert cfg["conv_bias"] is True
    with pytest.raises(ValueError, match="biases"):
        check_config(normalize({**cfg, "model_type": "lfm3", "vocab_size": 320}))

    # Helpers smoke check
    assert lfm3_gguf_marks({}) == {"shortconv.conv.weight": {"axis": 1}}
    rf = lfm3_rope_freqs(_tiny_lfm3_config())
    assert list(rf) == [1.0, 1.0, 1e30, 1e30]
    assert len(lfm3_agrees(_tiny_lfm3_config(), _tiny_lfm3_config())) == 3
