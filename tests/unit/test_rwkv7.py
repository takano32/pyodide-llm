"""T961.3.1 & T961.3.2: RWKV-7 (Goose) conversion, NumPy inference, snapshot save/restore, and >4096-token O(1) memory tests."""
from __future__ import annotations

import numpy as np
from convert.families import FAMILIES
from convert.families.rwkv7 import RWKV7, convert_rwkv7_checkpoint, extract_rwkv7_config
from engine.rwkv7 import Rwkv7Config, Rwkv7Snapshot, Rwkv7State, rwkv7_forward_step


def _make_synthetic_rwkv7(*, seed: int = 7, dim: int = 16, n_layers: int = 2, head_dim: int = 4) -> tuple[dict[str, object], dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    n_heads = dim // head_dim
    vocab_size = 24
    ffn_dim = dim * 2
    decay_lora = 6
    a_lora = 6
    g_lora = 6

    config: dict[str, object] = {
        "model_type": "rwkv7",
        "hidden_size": dim,
        "num_hidden_layers": n_layers,
        "num_attention_heads": n_heads,
        "head_dim": head_dim,
        "vocab_size": vocab_size,
        "intermediate_size": ffn_dim,
        "decay_low_rank_dim": decay_lora,
        "a_low_rank_dim": a_lora,
        "gate_low_rank_dim": g_lora,
    }

    def rand(*shape: int, scale: float = 0.2) -> np.ndarray:
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    tensors: dict[str, np.ndarray] = {
        "emb.weight": rand(vocab_size, dim, scale=0.3),
        "ln_out.weight": (1.0 + rand(dim, scale=0.05)).astype(np.float32),
        "ln_out.bias": rand(dim, scale=0.02),
        "head.weight": rand(vocab_size, dim, scale=0.2),
    }

    for l in range(n_layers):
        p = f"blocks.{l}."
        tensors[f"{p}ln1.weight"] = (1.0 + rand(dim, scale=0.05)).astype(np.float32)
        tensors[f"{p}ln1.bias"] = rand(dim, scale=0.02)
        tensors[f"{p}ln2.weight"] = (1.0 + rand(dim, scale=0.05)).astype(np.float32)
        tensors[f"{p}ln2.bias"] = rand(dim, scale=0.02)
        for name in ("x_r", "x_w", "x_k", "x_v", "x_a", "x_g"):
            tensors[f"{p}att.{name}"] = np.clip(0.5 + rand(dim, scale=0.1), 0.0, 1.0).astype(np.float32)
        tensors[f"{p}att.receptance.weight"] = rand(dim, dim)
        tensors[f"{p}att.key.weight"] = rand(dim, dim)
        tensors[f"{p}att.value.weight"] = rand(dim, dim)
        tensors[f"{p}att.output.weight"] = rand(dim, dim)
        tensors[f"{p}att.w0"] = rand(dim, scale=0.1)
        tensors[f"{p}att.w1"] = rand(decay_lora, dim)
        tensors[f"{p}att.w2"] = rand(dim, decay_lora)
        tensors[f"{p}att.a0"] = rand(dim, scale=0.1)
        tensors[f"{p}att.a1"] = rand(a_lora, dim)
        tensors[f"{p}att.a2"] = rand(dim, a_lora)
        tensors[f"{p}att.g1"] = rand(g_lora, dim)
        tensors[f"{p}att.g2"] = rand(dim, g_lora)
        tensors[f"{p}att.k_k"] = (1.0 + rand(dim, scale=0.1)).astype(np.float32)
        tensors[f"{p}att.k_a"] = (1.0 + rand(dim, scale=0.1)).astype(np.float32)
        tensors[f"{p}att.r_k"] = rand(n_heads, head_dim, scale=0.1)
        tensors[f"{p}att.ln_x.weight"] = (1.0 + rand(dim, scale=0.05)).astype(np.float32)
        tensors[f"{p}att.ln_x.bias"] = rand(dim, scale=0.02)
        tensors[f"{p}ffn.x_k"] = np.clip(0.5 + rand(dim, scale=0.1), 0.0, 1.0).astype(np.float32)
        tensors[f"{p}ffn.key.weight"] = rand(ffn_dim, dim)
        tensors[f"{p}ffn.value.weight"] = rand(dim, ffn_dim)

    return config, tensors


def test_rwkv7_family_registration_and_config() -> None:
    assert FAMILIES["rwkv7"] is RWKV7
    assert RWKV7.title == "RWKV-7"
    assert RWKV7.gguf == "rwkv7"

    config, _ = _make_synthetic_rwkv7()
    parsed = extract_rwkv7_config(config)
    assert parsed["kv_cache_bytes"] == 0
    assert parsed["rewindable"] is False
    # 2 layers * (2*16 + 4*4*4) * 4 bytes = 2 * 96 * 4 = 768 bytes
    assert parsed["state_bytes"] == 768


def test_rwkv7_conversion_forward_and_snapshot_restore() -> None:
    config, tensors = _make_synthetic_rwkv7(seed=13)
    cfg_dict, weights = convert_rwkv7_checkpoint(config, tensors)
    cfg = Rwkv7Config.from_dict(cfg_dict)
    state = Rwkv7State(cfg.n_layers, cfg.dim, cfg.n_heads, cfg.head_dim)

    for tok in (1, 4, 7):
        logits = rwkv7_forward_step(tok, cfg, weights, state)
        assert logits.shape == (cfg.vocab_size,)
        assert np.all(np.isfinite(logits))

    # Save snapshot (both in-memory and binary serialized)
    snap = state.snapshot()
    blob = snap.to_bytes()
    snap_decoded = Rwkv7Snapshot.from_bytes(blob)
    assert snap_decoded.pos == 3

    # Advance 3 tokens
    expected_seq = [rwkv7_forward_step(tok, cfg, weights, state) for tok in (2, 9, 11)]

    # Restore from binary snapshot and verify exact bit-level reproduction
    state.restore(snap_decoded)
    assert state.pos == 3
    replayed_seq = [rwkv7_forward_step(tok, cfg, weights, state) for tok in (2, 9, 11)]
    for exp, got in zip(expected_seq, replayed_seq, strict=True):
        np.testing.assert_array_equal(got, exp)


def test_rwkv7_over_4096_tokens_zero_kv_memory_growth() -> None:
    """T961.3.2: Verify >4,096 consecutive tokens incur strictly 0 additional KV/state memory."""
    config, tensors = _make_synthetic_rwkv7(seed=21, dim=8, n_layers=1, head_dim=4)
    cfg_dict, weights = convert_rwkv7_checkpoint(config, tensors)
    cfg = Rwkv7Config.from_dict(cfg_dict)
    state = Rwkv7State(cfg.n_layers, cfg.dim, cfg.n_heads, cfg.head_dim)

    initial_bytes = state.memory_bytes
    assert state.kv_cache_bytes == 0

    total_tokens = 4100
    last_logits = np.zeros(cfg.vocab_size, dtype=np.float32)
    for step in range(total_tokens):
        last_logits = rwkv7_forward_step(step % cfg.vocab_size, cfg, weights, state)

    assert state.pos == total_tokens
    assert state.kv_cache_bytes == 0
    assert state.memory_bytes == initial_bytes
    assert np.all(np.isfinite(last_logits))
