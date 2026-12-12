"""T1645: Resilience, boundary, and memory-safety unit tests for engine.mla."""
from __future__ import annotations

import numpy as np
import pytest
from engine.mla import (
    MlaCompressedKvCache,
    MlaConfig,
    apply_decoupled_rope,
    mla_forward_step,
    rms_norm,
)


def _make_tiny_mla(q_lora_rank: int | None = 6) -> tuple[MlaConfig, dict[str, np.ndarray]]:
    rng = np.random.default_rng(1645)
    cfg = MlaConfig(
        dim=8,
        n_heads=2,
        kv_lora_rank=4,
        qk_nope_head_dim=4,
        qk_rope_head_dim=4,
        v_head_dim=4,
        q_lora_rank=q_lora_rank,
        max_seq_len=8,
    )
    q_total = cfg.n_heads * cfg.qk_head_dim
    weights: dict[str, np.ndarray] = {
        "w_dkv": rng.normal(0.0, 0.2, (cfg.kv_lora_rank, cfg.dim)).astype(np.float32),
        "kv_a_norm": np.ones(cfg.kv_lora_rank, dtype=np.float32),
        "w_kr": rng.normal(0.0, 0.2, (cfg.qk_rope_head_dim, cfg.dim)).astype(np.float32),
        "w_uk": rng.normal(0.0, 0.2, (cfg.n_heads, cfg.qk_nope_head_dim, cfg.kv_lora_rank)).astype(np.float32),
        "w_uv": rng.normal(0.0, 0.2, (cfg.n_heads, cfg.v_head_dim, cfg.kv_lora_rank)).astype(np.float32),
        "w_o": rng.normal(0.0, 0.2, (cfg.dim, cfg.n_heads * cfg.v_head_dim)).astype(np.float32),
    }
    if q_lora_rank is not None:
        weights["w_dq"] = rng.normal(0.0, 0.2, (q_lora_rank, cfg.dim)).astype(np.float32)
        weights["q_a_norm"] = np.ones(q_lora_rank, dtype=np.float32)
        weights["w_uq"] = rng.normal(0.0, 0.2, (q_total, q_lora_rank)).astype(np.float32)
    else:
        weights["w_q"] = rng.normal(0.0, 0.2, (q_total, cfg.dim)).astype(np.float32)
    return cfg, weights


def test_mla_config_validation_and_properties() -> None:
    cfg = MlaConfig(dim=16, n_heads=2, kv_lora_rank=4, qk_nope_head_dim=4, qk_rope_head_dim=4, v_head_dim=4)
    assert cfg.qk_head_dim == 8
    assert cfg.compressed_slot_dim == 8

    for bad_kwargs in (
        {"dim": 0},
        {"n_heads": -1},
        {"kv_lora_rank": True},
        {"qk_nope_head_dim": 0},
        {"qk_rope_head_dim": 3},
        {"qk_rope_head_dim": 0},
        {"v_head_dim": 0},
        {"q_lora_rank": 0},
        {"rope_theta": 0.0},
        {"rope_theta": float("nan")},
        {"rms_norm_eps": -1e-6},
        {"rms_norm_eps": float("inf")},
        {"max_seq_len": 0},
    ):
        base = {
            "dim": 16,
            "n_heads": 2,
            "kv_lora_rank": 4,
            "qk_nope_head_dim": 4,
            "qk_rope_head_dim": 4,
            "v_head_dim": 4,
            **bad_kwargs,
        }
        with pytest.raises(ValueError):
            MlaConfig(**base)  # type: ignore[arg-type]


def test_rms_norm_and_decoupled_rope_boundaries() -> None:
    zero = np.zeros(4, dtype=np.float32)
    w = np.ones(4, dtype=np.float32)
    np.testing.assert_array_equal(rms_norm(zero, w), zero)

    with pytest.raises(ValueError, match="eps"):
        rms_norm(zero, w, eps=0.0)
    with pytest.raises(ValueError, match="1D"):
        rms_norm(np.float32(1.0), w)
    with pytest.raises(ValueError, match="weight shape"):
        rms_norm(zero, np.ones(3, dtype=np.float32))
    with pytest.raises(ValueError, match="finite"):
        rms_norm(np.array([1.0, float("nan"), 0.0, 0.0], dtype=np.float32), w)

    # RoPE pos=0 is exact identity and pos>0 preserves L2 norm
    v = np.array([1.0, -2.0, 3.0, -4.0], dtype=np.float32)
    np.testing.assert_allclose(apply_decoupled_rope(v, 0), v, atol=1e-6)
    rotated = apply_decoupled_rope(v, 17)
    assert np.linalg.norm(rotated) == pytest.approx(np.linalg.norm(v), rel=1e-5)

    with pytest.raises(ValueError, match="pos"):
        apply_decoupled_rope(v, -1)
    with pytest.raises(ValueError, match="theta"):
        apply_decoupled_rope(v, 1, theta=0.0)
    with pytest.raises(ValueError, match="even"):
        apply_decoupled_rope(np.ones(3, dtype=np.float32), 1)
    with pytest.raises(ValueError, match="even"):
        apply_decoupled_rope(np.empty(0, dtype=np.float32), 1)
    with pytest.raises(ValueError, match="finite"):
        apply_decoupled_rope(np.array([1.0, float("inf")], dtype=np.float32), 1)


def test_mla_compressed_kv_cache_memory_and_error_guards() -> None:
    cache = MlaCompressedKvCache(2, 4, 4, 2, dtype="float16")
    assert cache.memory_bytes() == 2 * 4 * 6 * 2
    assert cache.compression_ratio(0, 8) == 0.0
    assert cache.compression_ratio(4, 8) > 0.0

    # Empty read length=0 returns empty slices
    c0, k0 = cache.read(0, 0)
    assert c0.shape == (0, 4) and k0.shape == (0, 2)

    # Update, read, and reset
    cache.update(1, 3, np.ones(4, dtype=np.float32), np.full(2, -1.0, dtype=np.float32))
    c_read, k_read = cache.read(1, 4)
    np.testing.assert_allclose(c_read[3], np.ones(4, dtype=np.float32))
    np.testing.assert_allclose(k_read[3], np.full(2, -1.0, dtype=np.float32))
    cache.reset()
    c_after, _ = cache.read(1, 4)
    np.testing.assert_array_equal(c_after, np.zeros((4, 4), dtype=np.float32))

    # Boundary & corruption guards
    with pytest.raises(ValueError):
        MlaCompressedKvCache(True, 4, 4, 2)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unsupported MLA cache dtype"):
        MlaCompressedKvCache(1, 4, 4, 2, dtype="int8")  # type: ignore[arg-type]
    with pytest.raises(IndexError):
        cache.update(2, 0, np.zeros(4), np.zeros(2))
    with pytest.raises(IndexError):
        cache.update(0, 4, np.zeros(4), np.zeros(2))
    with pytest.raises(IndexError):
        cache.read(0, 5)
    with pytest.raises(ValueError, match="c_kv size"):
        cache.update(0, 0, np.zeros(3), np.zeros(2))
    with pytest.raises(ValueError, match="k_rope size"):
        cache.update(0, 0, np.zeros(4), np.zeros(3))
    with pytest.raises(ValueError, match="finite"):
        cache.update(0, 0, np.array([float("nan"), 0.0, 0.0, 0.0]), np.zeros(2))
    with pytest.raises(ValueError, match="overflow"):
        cache.update(0, 0, np.full(4, 1e5, dtype=np.float32), np.zeros(2))
    with pytest.raises(ValueError, match="n_kv_heads"):
        cache.gqa_baseline_bytes(-1, 8)


def test_mla_forward_step_absorbed_parity_and_guards() -> None:
    for q_rank in (6, None):
        cfg, weights = _make_tiny_mla(q_lora_rank=q_rank)
        cache_exp = MlaCompressedKvCache(1, cfg.max_seq_len, cfg.kv_lora_rank, cfg.qk_rope_head_dim)
        cache_abs = MlaCompressedKvCache(1, cfg.max_seq_len, cfg.kv_lora_rank, cfg.qk_rope_head_dim)
        rng = np.random.default_rng(7)
        for pos in range(3):
            x = rng.normal(0.0, 1.0, cfg.dim).astype(np.float32)
            out_exp = mla_forward_step(x, pos, 0, cfg, weights, cache_exp, absorbed=False)
            out_abs = mla_forward_step(x, pos, 0, cfg, weights, cache_abs, absorbed=True)
            np.testing.assert_allclose(out_exp, out_abs, atol=1e-5, rtol=1e-5)

    cfg, weights = _make_tiny_mla(q_lora_rank=6)
    cache = MlaCompressedKvCache(1, cfg.max_seq_len, cfg.kv_lora_rank, cfg.qk_rope_head_dim)
    x = np.ones(cfg.dim, dtype=np.float32)

    # Cache dim mismatch
    bad_cache = MlaCompressedKvCache(1, cfg.max_seq_len, cfg.kv_lora_rank + 1, cfg.qk_rope_head_dim)
    with pytest.raises(ValueError, match="cache dims"):
        mla_forward_step(x, 0, 0, cfg, weights, bad_cache)

    # Wrong input size & non-finite input
    with pytest.raises(ValueError, match="input size"):
        mla_forward_step(np.ones(cfg.dim - 1, dtype=np.float32), 0, 0, cfg, weights, cache)
    with pytest.raises(ValueError, match="finite"):
        mla_forward_step(np.array([float("nan")] + [0.0] * (cfg.dim - 1), dtype=np.float32), 0, 0, cfg, weights, cache)

    # Missing weight key & bad weight shape
    missing_w = {k: v for k, v in weights.items() if k != "w_o"}
    with pytest.raises(ValueError, match="Missing required MLA weight"):
        mla_forward_step(x, 0, 0, cfg, missing_w, cache)

    bad_shape_w = {**weights, "w_o": np.zeros((cfg.dim, 1), dtype=np.float32)}
    with pytest.raises(ValueError, match="shape"):
        mla_forward_step(x, 0, 0, cfg, bad_shape_w, cache)
