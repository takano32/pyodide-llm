"""T3168: Unit and round-trip parity tests for 4D-padded GGML GGUF tensor shapes (Unsloth / CHiPS Muse Glimmer 1.5)."""
from __future__ import annotations

import struct
from typing import Any

import numpy as np
import pytest
from convert.conversion import Conversion
from convert.gguf_header import gguf_read
from convert.gguf_mapping import _normalize_gguf_tensor_shape, gguf_model
from engine.model import Llama


def _pack_gguf_string(value: str) -> bytes:
    raw = value.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _pack_gguf_kv(key: str, kind: int, value: Any) -> bytes:
    out = _pack_gguf_string(key) + struct.pack("<I", kind)
    if kind == 4:
        return out + struct.pack("<I", int(value))
    if kind == 6:
        return out + struct.pack("<f", float(value))
    if kind == 7:
        return out + struct.pack("<?", bool(value))
    if kind == 8:
        return out + _pack_gguf_string(str(value))
    if kind == 9:
        item_kind, items = value
        body = bytearray(struct.pack("<IQ", item_kind, len(items)))
        for item in items:
            if item_kind == 4:
                body += struct.pack("<I", int(item))
            elif item_kind == 6:
                body += struct.pack("<f", float(item))
            elif item_kind == 8:
                body += _pack_gguf_string(str(item))
            else:
                raise ValueError(f"unsupported array item kind {item_kind}")
        return out + bytes(body)
    raise ValueError(f"unsupported kv kind {kind}")


def _build_muse_glimmer_gguf(*, pad_4d: bool) -> bytes:
    """Build a tiny synthetic `muse-glimmer` GGUF, optionally padding every tensor to GGML ndim=4."""
    rng = np.random.default_rng(3168)
    vocab = 32
    dim = 32
    ffn = 64
    n_heads = 4
    n_kv = 2
    head_dim = 8
    n_layers = 4

    tokens = [chr(ord("a") + (i % 26)) if i < 28 else f"<t{i}>" for i in range(vocab)]
    tokens[0] = "<|begin_of_text|>"
    tokens[1] = "<|end_of_text|>"
    tokens[2] = "a"
    tokens[3] = "b"
    tokens[4] = "ab"
    tok_types = [3, 3] + [1] * (vocab - 2)
    merges: list[str] = ["a b"]

    kv_pairs: list[tuple[str, int, Any]] = [
        ("general.architecture", 8, "muse-glimmer"),
        ("general.alignment", 4, 32),
        ("muse-glimmer.context_length", 4, 128),
        ("muse-glimmer.embedding_length", 4, dim),
        ("muse-glimmer.block_count", 4, n_layers),
        ("muse-glimmer.feed_forward_length", 4, ffn),
        ("muse-glimmer.attention.head_count", 4, n_heads),
        ("muse-glimmer.attention.head_count_kv", 4, n_kv),
        ("muse-glimmer.attention.key_length", 4, head_dim),
        ("muse-glimmer.attention.value_length", 4, head_dim),
        ("muse-glimmer.attention.layer_norm_rms_epsilon", 6, 1e-5),
        ("muse-glimmer.attention.sliding_window", 4, 64),
        ("muse-glimmer.attention.sliding_window_pattern", 4, 4),
        ("muse-glimmer.rope.freq_base", 6, 500000.0),
        ("muse-glimmer.output_multiplier", 6, 0.25),
        ("muse-glimmer.final_logit_softcapping", 6, 20.0),
        ("tokenizer.ggml.model", 8, "gpt2"),
        ("tokenizer.ggml.pre", 8, "inkling2"),
        ("tokenizer.ggml.tokens", 9, (8, tokens)),
        ("tokenizer.ggml.token_type", 9, (4, tok_types)),
        ("tokenizer.ggml.merges", 9, (8, merges)),
        ("tokenizer.ggml.bos_token_id", 4, 0),
        ("tokenizer.ggml.eos_token_id", 4, 1),
    ]

    def f32(shape: tuple[int, ...], scale: float = 0.05) -> np.ndarray:
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    tensors_list: list[tuple[str, np.ndarray]] = [
        ("token_embd.weight", f32((vocab, dim))),
        ("output.weight", f32((vocab, dim))),
        ("output_norm.weight", f32((dim,), 0.02)),
    ]
    for i in range(n_layers):
        tensors_list.extend(
            [
                (f"blk.{i}.attn_norm.weight", f32((dim,), 0.02)),
                (f"blk.{i}.post_attention_norm.weight", f32((dim,), 0.02)),
                (f"blk.{i}.attn_q.weight", f32((n_heads * head_dim, dim))),
                (f"blk.{i}.attn_k.weight", f32((n_kv * head_dim, dim))),
                (f"blk.{i}.attn_v.weight", f32((n_kv * head_dim, dim))),
                (f"blk.{i}.attn_gate.weight", f32((n_heads * head_dim, dim))),
                (f"blk.{i}.attn_output.weight", f32((dim, n_heads * head_dim))),
                (f"blk.{i}.attn_q_norm.weight", f32((head_dim,), 0.02)),
                (f"blk.{i}.attn_k_norm.weight", f32((head_dim,), 0.02)),
                (f"blk.{i}.ffn_norm.weight", f32((dim,), 0.02)),
                (f"blk.{i}.post_ffw_norm.weight", f32((dim,), 0.02)),
                (f"blk.{i}.ffn_gate.weight", f32((ffn, dim))),
                (f"blk.{i}.ffn_up.weight", f32((ffn, dim))),
                (f"blk.{i}.ffn_down.weight", f32((dim, ffn))),
            ]
        )

    header = bytearray(b"GGUF")
    header += struct.pack("<IQQ", 3, len(tensors_list), len(kv_pairs))
    for k, kind, val in kv_pairs:
        header += _pack_gguf_kv(k, kind, val)

    data = bytearray()
    for name, arr in tensors_list:
        raw = arr.tobytes()
        offset = len(data)
        data += raw
        pad = (-len(data)) % 32
        if pad:
            data += b"\x00" * pad

        # GGUF stores dimensions innermost-first (ne[0], ne[1], ...).
        gguf_dims = list(reversed(arr.shape))
        if pad_4d:
            while len(gguf_dims) < 4:
                gguf_dims.append(1)

        header += _pack_gguf_string(name)
        header += struct.pack("<I", len(gguf_dims))
        for d in gguf_dims:
            header += struct.pack("<Q", d)
        header += struct.pack("<IQ", 0, offset)  # GGML_TYPE_F32 = 0

    align_pad = (-len(header)) % 32
    if align_pad:
        header += b"\x00" * align_pad
    return bytes(header) + bytes(data)


def test_normalize_gguf_tensor_shape_rules() -> None:
    # 4D-padded 2D matrix and 1D norm vector (Unsloth / CHiPS GGUF layout)
    assert _normalize_gguf_tensor_shape([1, 1, 202048, 6656]) == [202048, 6656]
    assert _normalize_gguf_tensor_shape([1, 1, 1, 6656]) == [6656]
    assert _normalize_gguf_tensor_shape([1, 4096, 6656]) == [4096, 6656]
    # Preserve genuine 1D and 2D tensors (including 1-row 2D `[1, N]`)
    assert _normalize_gguf_tensor_shape([6656]) == [6656]
    assert _normalize_gguf_tensor_shape([1, 6656]) == [1, 6656]
    assert _normalize_gguf_tensor_shape([202048, 6656]) == [202048, 6656]
    # Preserve genuine 3D MoE and 4D Conv2D tensors whose leading dim > 1
    assert _normalize_gguf_tensor_shape([8, 128, 64]) == [8, 128, 64]
    assert _normalize_gguf_tensor_shape([1536, 3, 14, 14]) == [1536, 3, 14, 14]


def test_gguf_4d_padded_muse_glimmer_matches_standard_bit_for_bit() -> None:
    std_bytes = _build_muse_glimmer_gguf(pad_4d=False)
    pad_bytes = _build_muse_glimmer_gguf(pad_4d=True)

    meta_pad, tensors_pad, base_pad = gguf_read(pad_bytes)
    assert all(len(t["shape"]) == 4 for t in tensors_pad.values())

    header_pad, cfg_pad = gguf_model(meta_pad, tensors_pad, base_pad, file_size=len(pad_bytes))
    assert cfg_pad["vocab_size"] == 32
    assert header_pad["model.embed_tokens.weight"]["shape"] == [32, 32]
    assert header_pad["model.norm.weight"]["shape"] == [32]
    assert header_pad["model.layers.0.self_attn.q_proj.weight"]["shape"] == [32, 32]

    conv_std = Conversion.from_gguf(std_bytes, dtype="float32")
    conv_std.feed(std_bytes[conv_std.base :])
    conv_std.finish()

    conv_pad = Conversion.from_gguf(pad_bytes, dtype="float32")
    conv_pad.feed(pad_bytes[conv_pad.base :])
    conv_pad.finish()

    assert bytes(conv_std.checkpoint) == bytes(conv_pad.checkpoint)

    opts_std = {k: v for k, v in conv_std.options.items() if k != "template"}
    opts_pad = {k: v for k, v in conv_pad.options.items() if k != "template"}
    model_std = Llama(bytes(conv_std.checkpoint), bytes(conv_std.tokenizer), kernels=None, **opts_std)
    model_pad = Llama(bytes(conv_pad.checkpoint), bytes(conv_pad.tokenizer), kernels=None, **opts_pad)
    for pos, tok in enumerate([0, 3, 7, 12]):
        logits_std = model_std.forward(tok, pos)
        logits_pad = model_pad.forward(tok, pos)
        assert np.array_equal(logits_std, logits_pad)


@pytest.mark.parametrize("shape,expected", [([1, 1, 1, 1], [1]), ([1, 1, 128], [128])])
def test_normalize_gguf_tensor_shape_edge_cases(shape: list[int], expected: list[int]) -> None:
    assert _normalize_gguf_tensor_shape(shape) == expected
