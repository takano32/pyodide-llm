"""Unit tests for T836.2.1 Sparse MoE converter (Qwen3-MoE, Mixtral, GGUF fused 3D & blocks=True)."""

from __future__ import annotations

import json
import struct

import numpy as np
import pytest
from convert.conversion import Conversion
from gguf_helpers import metadata_value, q8_0_blocks
from llm import Llama
from test_convert import safetensors_file


def _tiny_bytebpe_tokenizer(vocab_size: int) -> bytes:
    vocab = {f"t{i}": i for i in range(vocab_size - 1)}
    vocab["t0t1"] = vocab_size - 1
    tok = {
        "version": "1.0",
        "model": {"type": "BPE", "vocab": vocab, "merges": ["t0 t1"]},
        "added_tokens": [],
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": True},
        "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": True},
    }
    return json.dumps(tok).encode("utf-8")


def _qwen3_moe_tensors(
    *,
    dim: int = 64,
    n_layers: int = 2,
    n_heads: int = 4,
    n_kv_heads: int = 2,
    vocab_size: int = 256,
    experts: int = 4,
    expert_dim: int = 64,
    shared_dim: int = 64,
    split_experts: bool = True,
    mixtral: bool = False,
    seed: int = 123,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    head_dim = dim // n_heads
    kv_dim = n_kv_heads * head_dim
    tensors: dict[str, np.ndarray] = {
        "model.embed_tokens.weight": (rng.standard_normal((vocab_size, dim)) * 0.1).astype(np.float32),
        "model.norm.weight": np.ones(dim, dtype=np.float32),
        "lm_head.weight": (rng.standard_normal((vocab_size, dim)) * 0.1).astype(np.float32),
    }
    for l in range(n_layers):
        p = f"model.layers.{l}."
        tensors[p + "input_layernorm.weight"] = np.ones(dim, dtype=np.float32)
        tensors[p + "post_attention_layernorm.weight"] = np.ones(dim, dtype=np.float32)
        tensors[p + "self_attn.q_proj.weight"] = (rng.standard_normal((dim, dim)) * 0.1).astype(np.float32)
        tensors[p + "self_attn.k_proj.weight"] = (rng.standard_normal((kv_dim, dim)) * 0.1).astype(np.float32)
        tensors[p + "self_attn.v_proj.weight"] = (rng.standard_normal((kv_dim, dim)) * 0.1).astype(np.float32)
        tensors[p + "self_attn.o_proj.weight"] = (rng.standard_normal((dim, dim)) * 0.1).astype(np.float32)
        if not mixtral:
            tensors[p + "self_attn.q_norm.weight"] = np.ones(head_dim, dtype=np.float32)
            tensors[p + "self_attn.k_norm.weight"] = np.ones(head_dim, dtype=np.float32)
        if mixtral:
            tensors[p + "block_sparse_moe.gate.weight"] = (rng.standard_normal((experts, dim)) * 0.2).astype(np.float32)
            if split_experts:
                for e in range(experts):
                    ep = p + f"block_sparse_moe.experts.{e}."
                    tensors[ep + "w1.weight"] = (rng.standard_normal((expert_dim, dim)) * 0.1).astype(np.float32)
                    tensors[ep + "w2.weight"] = (rng.standard_normal((dim, expert_dim)) * 0.1).astype(np.float32)
                    tensors[ep + "w3.weight"] = (rng.standard_normal((expert_dim, dim)) * 0.1).astype(np.float32)
            else:
                ep = p + "block_sparse_moe.experts."
                tensors[ep + "w1.weight"] = (rng.standard_normal((experts, expert_dim, dim)) * 0.1).astype(np.float32)
                tensors[ep + "w2.weight"] = (rng.standard_normal((experts, dim, expert_dim)) * 0.1).astype(np.float32)
                tensors[ep + "w3.weight"] = (rng.standard_normal((experts, expert_dim, dim)) * 0.1).astype(np.float32)
        else:
            tensors[p + "mlp.gate.weight"] = (rng.standard_normal((experts, dim)) * 0.2).astype(np.float32)
            if split_experts:
                for e in range(experts):
                    ep = p + f"mlp.experts.{e}."
                    tensors[ep + "gate_proj.weight"] = (rng.standard_normal((expert_dim, dim)) * 0.1).astype(np.float32)
                    tensors[ep + "down_proj.weight"] = (rng.standard_normal((dim, expert_dim)) * 0.1).astype(np.float32)
                    tensors[ep + "up_proj.weight"] = (rng.standard_normal((expert_dim, dim)) * 0.1).astype(np.float32)
            else:
                ep = p + "mlp.experts."
                tensors[ep + "gate_proj.weight"] = (rng.standard_normal((experts, expert_dim, dim)) * 0.1).astype(np.float32)
                tensors[ep + "down_proj.weight"] = (rng.standard_normal((experts, dim, expert_dim)) * 0.1).astype(np.float32)
                tensors[ep + "up_proj.weight"] = (rng.standard_normal((experts, expert_dim, dim)) * 0.1).astype(np.float32)
            if shared_dim > 0:
                sp = p + "mlp.shared_expert."
                tensors[sp + "gate_proj.weight"] = (rng.standard_normal((shared_dim, dim)) * 0.1).astype(np.float32)
                tensors[sp + "down_proj.weight"] = (rng.standard_normal((dim, shared_dim)) * 0.1).astype(np.float32)
                tensors[sp + "up_proj.weight"] = (rng.standard_normal((shared_dim, dim)) * 0.1).astype(np.float32)
    return tensors


@pytest.mark.parametrize("split_experts,shared_dim", [(True, 64), (False, 0)])
def test_qwen3_moe_safetensors_conversion(split_experts, shared_dim):
    vocab_size = 256
    tensors = _qwen3_moe_tensors(vocab_size=vocab_size, split_experts=split_experts, shared_dim=shared_dim)
    raw = safetensors_file(tensors)
    header_len = struct.unpack_from("<Q", raw, 0)[0]
    header_text = raw[8 : 8 + header_len].decode("utf-8")
    base = 8 + header_len

    config = {
        "model_type": "qwen3_moe",
        "hidden_size": 64,
        "moe_intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "vocab_size": vocab_size,
        "max_position_embeddings": 32,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "norm_topk_prob": True,
        "tie_word_embeddings": False,
        "bos_token_id": 1,
        "eos_token_id": 2,
    }
    if shared_dim > 0:
        config["shared_expert_intermediate_size"] = shared_dim

    conv = Conversion(header_text, base, json.dumps(config), _tiny_bytebpe_tokenizer(vocab_size), "tokenizer.json", dtype="int8", max_seq_len=16)
    conv.feed(raw)
    conv.finish()
    assert conv.options["moe"]["experts"] == 4
    assert conv.options["moe"]["top_k"] == 2
    assert conv.options["moe"]["shared"] == (1 if shared_dim > 0 else 0)

    model = Llama(bytes(conv.checkpoint), conv.tokenizer, **conv.options)
    logits = model.forward(1, 0)
    assert logits.shape == (vocab_size,)
    assert np.isfinite(logits).all()


def test_mixtral_safetensors_conversion():
    vocab_size = 256
    tensors = _qwen3_moe_tensors(vocab_size=vocab_size, split_experts=True, shared_dim=0, mixtral=True)
    raw = safetensors_file(tensors)
    header_len = struct.unpack_from("<Q", raw, 0)[0]
    header_text = raw[8 : 8 + header_len].decode("utf-8")
    base = 8 + header_len

    config = {
        "model_type": "mixtral",
        "hidden_size": 64,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "vocab_size": vocab_size,
        "max_position_embeddings": 32,
        "num_local_experts": 4,
        "num_experts_per_tok": 2,
        "tie_word_embeddings": False,
        "bos_token_id": 1,
        "eos_token_id": 2,
    }
    conv = Conversion(header_text, base, json.dumps(config), _tiny_bytebpe_tokenizer(vocab_size), "tokenizer.json", dtype="float32", max_seq_len=16)
    conv.feed(raw)
    conv.finish()
    assert conv.options["moe"]["experts"] == 4
    model = Llama(bytes(conv.checkpoint), conv.tokenizer, **conv.options)
    logits = model.forward(1, 0)
    assert logits.shape == (vocab_size,)
    assert np.isfinite(logits).all()


def _build_qwen3_moe_gguf(*, dim=256, n_layers=2, n_heads=4, n_kv_heads=2, vocab_size=256, experts=4, top_k=2, expert_dim=256, shared_dim=256, use_q4_k=False):
    rng = np.random.default_rng(77)
    head_dim = dim // n_heads
    kv_dim = n_kv_heads * head_dim
    arch = "qwen3moe"
    s = lambda text: struct.pack("<Q", len(text.encode())) + text.encode()

    metadata = [
        ("general.architecture", 8, arch),
        (f"{arch}.block_count", 4, n_layers),
        (f"{arch}.context_length", 4, 32),
        (f"{arch}.embedding_length", 4, dim),
        (f"{arch}.feed_forward_length", 4, expert_dim),
        (f"{arch}.attention.head_count", 4, n_heads),
        (f"{arch}.attention.head_count_kv", 4, n_kv_heads),
        (f"{arch}.attention.key_length", 4, head_dim),
        (f"{arch}.attention.layer_norm_rms_epsilon", 6, 1e-6),
        (f"{arch}.rope.freq_base", 6, 10000.0),
        (f"{arch}.expert_count", 4, experts),
        (f"{arch}.expert_used_count", 4, top_k),
        (f"{arch}.expert_feed_forward_length", 4, expert_dim),
        (f"{arch}.expert_weights_norm", 7, True),
        ("tokenizer.ggml.model", 8, "gpt2"),
        ("tokenizer.ggml.pre", 8, "qwen2"),
        ("tokenizer.ggml.bos_token_id", 4, 1),
        ("tokenizer.ggml.eos_token_id", 4, 2),
        ("tokenizer.ggml.tokens", 9, (8, [f"w{i}" for i in range(vocab_size - 1)] + ["w0w1"])),
        ("tokenizer.ggml.token_type", 9, (5, [1] * vocab_size)),
        ("tokenizer.ggml.merges", 9, (8, ["w0 w1"])),
    ]
    if shared_dim > 0:
        metadata.append((f"{arch}.expert_shared_count", 4, 1))
        metadata.append((f"{arch}.expert_shared_feed_forward_length", 4, shared_dim))

    tensors_spec: list[tuple[str, tuple[int, ...], int, bytes]] = []

    def add_f32(name: str, shape: tuple[int, ...], val: np.ndarray | None = None):
        arr = np.ones(shape, dtype=np.float32) if val is None else val.astype(np.float32)
        tensors_spec.append((name, shape, 0, arr.tobytes()))

    def add_mat(name: str, shape: tuple[int, ...]):
        if use_q4_k:
            # GGML type 12 = Q4_K (144 bytes per 256 values)
            n_blocks = int(np.prod(shape)) // 256
            raw = rng.integers(0, 64, size=(n_blocks, 144), dtype=np.uint8)
            # Set valid small float16 d/dmin (0x3800 = 0.5)
            raw[:, 0] = 0x00
            raw[:, 1] = 0x38
            raw[:, 2] = 0x00
            raw[:, 3] = 0x34
            tensors_spec.append((name, shape, 12, raw.tobytes()))
        else:
            arr = (rng.standard_normal(shape) * 0.1).astype(np.float32)
            raw_bytes, _ = q8_0_blocks(arr)
            tensors_spec.append((name, shape, 8, raw_bytes))

    add_mat("token_embd.weight", (vocab_size, dim))
    add_f32("output_norm.weight", (dim,))
    add_mat("output.weight", (vocab_size, dim))
    for l in range(n_layers):
        p = f"blk.{l}."
        add_f32(p + "attn_norm.weight", (dim,))
        add_f32(p + "ffn_norm.weight", (dim,))
        add_mat(p + "attn_q.weight", (dim, dim))
        add_mat(p + "attn_k.weight", (kv_dim, dim))
        add_mat(p + "attn_v.weight", (kv_dim, dim))
        add_mat(p + "attn_output.weight", (dim, dim))
        add_f32(p + "attn_q_norm.weight", (head_dim,))
        add_f32(p + "attn_k_norm.weight", (head_dim,))
        add_f32(p + "ffn_gate_inp.weight", (experts, dim), rng.standard_normal((experts, dim)) * 0.2)
        add_mat(p + "ffn_gate_exps.weight", (experts, expert_dim, dim))
        add_mat(p + "ffn_down_exps.weight", (experts, dim, expert_dim))
        add_mat(p + "ffn_up_exps.weight", (experts, expert_dim, dim))
        if shared_dim > 0:
            add_mat(p + "ffn_gate_shexp.weight", (shared_dim, dim))
            add_mat(p + "ffn_down_shexp.weight", (dim, shared_dim))
            add_mat(p + "ffn_up_shexp.weight", (shared_dim, dim))

    out = [b"GGUF", struct.pack("<IQQ", 3, len(tensors_spec), len(metadata))]
    for key, kind, value in metadata:
        out.append(s(key) + struct.pack("<I", kind) + metadata_value(kind, value))

    offset = 0
    payloads: list[bytes] = []
    for name, shape, gtype, raw in tensors_spec:
        dims_rev = list(reversed(shape))
        out.append(s(name) + struct.pack("<I", len(dims_rev)) + b"".join(struct.pack("<Q", d) for d in dims_rev))
        out.append(struct.pack("<IQ", gtype, offset))
        pad = (-len(raw)) % 32
        payloads.append(raw + b"\x00" * pad)
        offset += len(raw) + pad

    head_bytes = b"".join(out)
    head_pad = (-len(head_bytes)) % 32
    return head_bytes + b"\x00" * head_pad + b"".join(payloads)


@pytest.mark.parametrize("use_q4_k,blocks", [(False, False), (True, True)])
def test_qwen3_moe_gguf_conversion_and_blocks_kept(use_q4_k, blocks):
    raw = _build_qwen3_moe_gguf(use_q4_k=use_q4_k)
    conv = Conversion.from_gguf(raw, dtype="int8", max_seq_len=16, blocks=blocks)
    conv.feed(raw[conv.base :])
    conv.finish()
    assert conv.options["moe"]["experts"] == 4
    assert conv.options["moe"]["top_k"] == 2
    assert conv.options["moe"]["shared"] == 1
    if blocks:
        assert conv.options["kinds"]["moe_w1"] == "Q4_K"
        assert conv.options["kinds"]["moe_w2"] == "Q4_K"
        assert conv.options["kinds"]["moe_w3"] == "Q4_K"

    model = Llama(bytes(conv.checkpoint), conv.tokenizer, **conv.options)
    logits = model.forward(1, 0)
    assert logits.shape == (256,)
    assert np.isfinite(logits).all()
