"""Unit tests for T841.2 split GGUF shard auto-concatenation (*-00001-of-0000N.gguf)."""

from __future__ import annotations

import struct

import numpy as np
from convert.conduct import conduct, split_gguf_names
from convert.conversion import Conversion
from gguf_helpers import metadata_value, q8_0_blocks
from llm import Llama


def _pack_gguf(metadata: list[tuple[str, int, object]], tensors: list[tuple[str, tuple[int, ...], int, bytes]]) -> bytes:
    s = lambda text: struct.pack("<Q", len(text.encode())) + text.encode()
    out = [b"GGUF", struct.pack("<IQQ", 3, len(tensors), len(metadata))]
    for key, kind, value in metadata:
        out.append(s(key) + struct.pack("<I", kind) + metadata_value(kind, value))
    offset = 0
    payloads: list[bytes] = []
    for name, shape, gtype, raw in tensors:
        dims_rev = list(reversed(shape))
        out.append(s(name) + struct.pack("<I", len(dims_rev)) + b"".join(struct.pack("<Q", d) for d in dims_rev))
        out.append(struct.pack("<IQ", gtype, offset))
        pad = (-len(raw)) % 32
        payloads.append(raw + b"\x00" * pad)
        offset += len(raw) + pad
    head = b"".join(out)
    head_pad = (-len(head)) % 32
    return head + b"\x00" * head_pad + b"".join(payloads)


def _drive_conduct(hf: dict, files: dict[str, bytes], **make):
    steps = conduct(hf, **make)
    req = next(steps)
    while req[0] not in ("done", "missing"):
        kind = req[0]
        if kind == "text":
            name = req[2]
            ans = files[name].decode("utf-8") if name in files else None
        elif kind == "bytes":
            name = req[2]
            ans = files.get(name)
        elif kind == "range":
            _, _, name, begin, end = req
            raw = files.get(name)
            ans = (raw[begin:end], len(raw)) if raw is not None else None
        elif kind == "size":
            name = req[2]
            ans = len(files[name])
        elif kind == "stream":
            _, _, name, begin, end, _before, _total, feed = req
            chunk = files[name][begin:end]
            if chunk:
                feed(chunk)
            ans = None
        else:
            raise AssertionError(f"Unexpected conduct request: {req!r}")
        req = steps.send(ans)
    assert req[0] == "done", f"conduct failed: {req!r}"
    return req[1]


def test_split_gguf_names_parsing():
    assert split_gguf_names("model.gguf") is None
    assert split_gguf_names("model-00001-of-00001.gguf") is None
    assert split_gguf_names("Qwen4-35B-Q4_K_M-00001-of-00003.gguf") == [
        "Qwen4-35B-Q4_K_M-00001-of-00003.gguf",
        "Qwen4-35B-Q4_K_M-00002-of-00003.gguf",
        "Qwen4-35B-Q4_K_M-00003-of-00003.gguf",
    ]


def test_split_gguf_matches_single_file_bit_for_bit():
    rng = np.random.default_rng(19)
    dim, hidden, n_layers, n_heads, n_kv_heads, vocab_size = 64, 128, 2, 4, 2, 256
    head_dim = dim // n_heads
    kv_dim = n_kv_heads * head_dim
    arch = "qwen3"

    metadata: list[tuple[str, int, object]] = [
        ("general.architecture", 8, arch),
        (f"{arch}.block_count", 4, n_layers),
        (f"{arch}.context_length", 4, 32),
        (f"{arch}.embedding_length", 4, dim),
        (f"{arch}.feed_forward_length", 4, hidden),
        (f"{arch}.attention.head_count", 4, n_heads),
        (f"{arch}.attention.head_count_kv", 4, n_kv_heads),
        (f"{arch}.attention.key_length", 4, head_dim),
        (f"{arch}.attention.layer_norm_rms_epsilon", 6, 1e-6),
        (f"{arch}.rope.freq_base", 6, 10000.0),
        ("tokenizer.ggml.model", 8, "gpt2"),
        ("tokenizer.ggml.pre", 8, "qwen2"),
        ("tokenizer.ggml.bos_token_id", 4, 1),
        ("tokenizer.ggml.eos_token_id", 4, 2),
        ("tokenizer.ggml.tokens", 9, (8, [f"w{i}" for i in range(vocab_size - 1)] + ["w0w1"])),
        ("tokenizer.ggml.token_type", 9, (5, [1] * vocab_size)),
        ("tokenizer.ggml.merges", 9, (8, ["w0 w1"])),
    ]

    def f32(name: str, shape: tuple[int, ...]):
        return (name, shape, 0, np.ones(shape, dtype=np.float32).tobytes())

    def q8(name: str, shape: tuple[int, ...]):
        raw, _ = q8_0_blocks((rng.standard_normal(shape) * 0.1).astype(np.float32))
        return (name, shape, 8, raw)

    tensors = [
        q8("token_embd.weight", (vocab_size, dim)),
        f32("output_norm.weight", (dim,)),
        q8("output.weight", (vocab_size, dim)),
    ]
    for l in range(n_layers):
        p = f"blk.{l}."
        tensors.extend([
            f32(p + "attn_norm.weight", (dim,)),
            f32(p + "ffn_norm.weight", (dim,)),
            q8(p + "attn_q.weight", (dim, dim)),
            q8(p + "attn_k.weight", (kv_dim, dim)),
            q8(p + "attn_v.weight", (kv_dim, dim)),
            q8(p + "attn_output.weight", (dim, dim)),
            f32(p + "attn_q_norm.weight", (head_dim,)),
            f32(p + "attn_k_norm.weight", (head_dim,)),
            q8(p + "ffn_gate.weight", (hidden, dim)),
            q8(p + "ffn_up.weight", (hidden, dim)),
            q8(p + "ffn_down.weight", (dim, hidden)),
        ])

    single_bytes = _pack_gguf(metadata, tensors)
    mid = len(tensors) // 2
    shard1 = _pack_gguf([*metadata, ("split.no", 4, 0), ("split.count", 4, 2)], tensors[:mid])
    shard2 = _pack_gguf([("general.architecture", 8, arch), ("split.no", 4, 1), ("split.count", 4, 2)], tensors[mid:])

    conv_single = Conversion.from_gguf(single_bytes, dtype="int8", max_seq_len=16)
    conv_single.feed(single_bytes[conv_single.base :])
    conv_single.finish()

    conv_split = _drive_conduct(
        {"weights": "model-Q8_0-00001-of-00002.gguf"},
        {
            "model-Q8_0-00001-of-00002.gguf": shard1,
            "model-Q8_0-00002-of-00002.gguf": shard2,
        },
        dtype="int8",
        max_seq_len=16,
    )

    m_single = Llama(bytes(conv_single.checkpoint), conv_single.tokenizer, **conv_single.options)
    m_split = Llama(bytes(conv_split.checkpoint), conv_split.tokenizer, **conv_split.options)
    for pos, tok in enumerate([1, 5, 9, 2]):
        assert np.array_equal(m_single.forward(tok, pos), m_split.forward(tok, pos))
