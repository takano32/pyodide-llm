"""T957.3.1 & T957.3.3: DeepSeek MLA conversion, NumPy reference parity, and KV memory reduction tests."""
from __future__ import annotations

import numpy as np
from convert.families import FAMILIES
from convert.families.deepseek_mla import DEEPSEEK_MLA, convert_mla_weights, extract_mla_config
from engine.mla import MlaCompressedKvCache, MlaConfig, mla_forward_step


def _make_dummy_mla_tensors(
    cfg: MlaConfig,
    *,
    layer_idx: int = 0,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    prefix = f"model.layers.{layer_idx}.self_attn."
    q_head_dim = cfg.qk_nope_head_dim + cfg.qk_rope_head_dim
    tensors: dict[str, np.ndarray] = {
        f"{prefix}kv_a_proj_with_mqa.weight": rng.normal(
            0.0, 0.2, size=(cfg.kv_lora_rank + cfg.qk_rope_head_dim, cfg.dim)
        ).astype(np.float32),
        f"{prefix}kv_a_layernorm.weight": rng.uniform(0.8, 1.2, size=(cfg.kv_lora_rank,)).astype(np.float32),
        f"{prefix}kv_b_proj.weight": rng.normal(
            0.0, 0.2, size=(cfg.n_heads * (cfg.qk_nope_head_dim + cfg.v_head_dim), cfg.kv_lora_rank)
        ).astype(np.float32),
        f"{prefix}o_proj.weight": rng.normal(
            0.0, 0.2, size=(cfg.dim, cfg.n_heads * cfg.v_head_dim)
        ).astype(np.float32),
    }
    if cfg.q_lora_rank is not None:
        tensors[f"{prefix}q_a_proj.weight"] = rng.normal(0.0, 0.2, size=(cfg.q_lora_rank, cfg.dim)).astype(np.float32)
        tensors[f"{prefix}q_a_layernorm.weight"] = rng.uniform(0.8, 1.2, size=(cfg.q_lora_rank,)).astype(np.float32)
        tensors[f"{prefix}q_b_proj.weight"] = rng.normal(
            0.0, 0.2, size=(cfg.n_heads * q_head_dim, cfg.q_lora_rank)
        ).astype(np.float32)
    else:
        tensors[f"{prefix}q_proj.weight"] = rng.normal(
            0.0, 0.2, size=(cfg.n_heads * q_head_dim, cfg.dim)
        ).astype(np.float32)
    return tensors


def test_deepseek_mla_family_registration_and_conversion() -> None:
    assert FAMILIES["deepseek_v2"] is DEEPSEEK_MLA
    raw_cfg = {
        "model_type": "deepseek_v2",
        "hidden_size": 32,
        "num_attention_heads": 4,
        "kv_lora_rank": 12,
        "q_lora_rank": 16,
        "qk_nope_head_dim": 8,
        "qk_rope_head_dim": 4,
        "v_head_dim": 8,
        "rope_theta": 10000.0,
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 64,
    }
    parsed = extract_mla_config(raw_cfg)
    cfg = MlaConfig(**parsed)
    raw_tensors = _make_dummy_mla_tensors(cfg, layer_idx=0, seed=11)
    converted = convert_mla_weights(raw_tensors, parsed, layer_idx=0)

    assert converted["w_dkv"].shape == (12, 32)
    assert converted["w_kr"].shape == (4, 32)
    assert converted["w_uk"].shape == (4, 8, 12)
    assert converted["w_uv"].shape == (4, 8, 12)
    assert converted["w_dq"].shape == (16, 32)
    assert converted["w_uq"].shape == (4 * 12, 16)
    assert converted["w_o"].shape == (32, 32)


def test_mla_expanded_and_absorbed_numpy_reference_match_across_steps() -> None:
    for q_lora_rank in (None, 16):
        cfg = MlaConfig(
            dim=32,
            n_heads=4,
            kv_lora_rank=12,
            qk_nope_head_dim=8,
            qk_rope_head_dim=4,
            v_head_dim=8,
            q_lora_rank=q_lora_rank,
            max_seq_len=16,
        )
        raw_tensors = _make_dummy_mla_tensors(cfg, layer_idx=0, seed=77 if q_lora_rank is None else 88)
        weights = convert_mla_weights(raw_tensors, cfg.__dict__, layer_idx=0)

        cache_exp = MlaCompressedKvCache(1, cfg.max_seq_len, cfg.kv_lora_rank, cfg.qk_rope_head_dim)
        cache_abs = MlaCompressedKvCache(1, cfg.max_seq_len, cfg.kv_lora_rank, cfg.qk_rope_head_dim)

        rng = np.random.default_rng(101)
        for pos in range(6):
            x = rng.normal(0.0, 1.0, size=(cfg.dim,)).astype(np.float32)
            out_exp = mla_forward_step(x, pos, 0, cfg, weights, cache_exp, absorbed=False)
            out_abs = mla_forward_step(x, pos, 0, cfg, weights, cache_abs, absorbed=True)
            assert out_exp.shape == (cfg.dim,)
            assert np.all(np.isfinite(out_exp))
            np.testing.assert_allclose(out_abs, out_exp, rtol=1e-4, atol=1e-4)


def test_mla_kv_cache_memory_reduction_benchmark_vs_gqa_and_mha() -> None:
    # DeepSeek-V2/V3 standard MLA geometry: kv_lora_rank=512, qk_rope_head_dim=64, 60 layers, 4096 context (fp16)
    cache = MlaCompressedKvCache(
        n_layers=60,
        max_seq_len=4096,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        dtype="float16",
    )
    mla_bytes = cache.memory_bytes()
    gqa_bytes = cache.gqa_baseline_bytes(n_kv_heads=8, head_dim=128)
    mha_bytes = cache.gqa_baseline_bytes(n_kv_heads=128, head_dim=128)

    gqa_reduction = cache.compression_ratio(n_kv_heads=8, head_dim=128)
    mha_reduction = cache.compression_ratio(n_kv_heads=128, head_dim=128)

    # 576 / 2048 = 0.28125 -> 71.875% reduction vs 8-head GQA
    assert abs(gqa_reduction - (1.0 - 576.0 / 2048.0)) < 1e-6
    assert gqa_reduction > 0.70
    # 576 / 32768 = 0.017578 -> 98.24% reduction vs 128-head MHA
    assert mha_reduction > 0.98
    assert mla_bytes < gqa_bytes < mha_bytes
