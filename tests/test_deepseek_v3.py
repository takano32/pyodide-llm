"""T3067: DeepSeek-V3 / R1 / V3.2 (`deepseek_v3`) conversion and forward-pass numerical equivalence tests."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
from convert.families import (
    FAMILIES,
    GGUF_ARCH_ALIASES,
    KNOWN_ARCHITECTURES,
    resolve_gguf_arch,
)
from convert.families.deepseek_mla import (
    DEEPSEEK_V3,
    convert_deepseek_v3_layer_weights,
    dequant_fp8_block,
    extract_deepseek_v3_config,
    is_mtp_tensor,
)
from engine.mla import MlaCompressedKvCache, MlaConfig, mla_forward_step
from engine.moe import (
    MoELayer,
    OnDemandExpertStore,
    SwiGLUExpert,
    shared_routed_moe_forward,
    topk_route,
)


def _synthetic_v3_config(**overrides: Any) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "model_type": "deepseek_v3",
        "architectures": ["DeepseekV3ForCausalLM"],
        "hidden_size": 32,
        "num_hidden_layers": 2,
        "first_k_dense_replace": 0,
        "num_attention_heads": 4,
        "kv_lora_rank": 12,
        "q_lora_rank": 16,
        "qk_nope_head_dim": 8,
        "qk_rope_head_dim": 4,
        "v_head_dim": 8,
        "rope_theta": 10000.0,
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 64,
        "n_routed_experts": 16,
        "n_shared_experts": 1,
        "num_experts_per_tok": 4,
        "moe_intermediate_size": 16,
        "n_group": 4,
        "topk_group": 2,
        "routed_scaling_factor": 2.5,
        "scoring_func": "sigmoid",
        "norm_topk_prob": True,
        "num_nextn_predict_layers": 1,
    }
    cfg.update(overrides)
    return cfg


def _make_synthetic_v3_tensors(
    cfg: dict[str, Any],
    *,
    layer_idx: int = 0,
    seed: int = 2026,
    with_mtp: bool = True,
    with_fp8_scales: bool = False,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    dim = int(cfg["hidden_size"])
    n_heads = int(cfg["num_attention_heads"])
    kv_lora = int(cfg["kv_lora_rank"])
    q_lora = int(cfg["q_lora_rank"])
    d_nope = int(cfg["qk_nope_head_dim"])
    d_rope = int(cfg["qk_rope_head_dim"])
    d_v = int(cfg["v_head_dim"])
    n_exp = int(cfg["n_routed_experts"])
    n_shared = int(cfg["n_shared_experts"])
    moe_h = int(cfg["moe_intermediate_size"])
    n_layers = int(cfg["num_hidden_layers"])

    p = f"model.layers.{layer_idx}."
    tensors: dict[str, np.ndarray] = {
        f"{p}self_attn.kv_a_proj_with_mqa.weight": rng.normal(0.0, 0.15, (kv_lora + d_rope, dim)).astype(np.float32),
        f"{p}self_attn.kv_a_layernorm.weight": rng.uniform(0.8, 1.2, (kv_lora,)).astype(np.float32),
        f"{p}self_attn.kv_b_proj.weight": rng.normal(0.0, 0.15, (n_heads * (d_nope + d_v), kv_lora)).astype(np.float32),
        f"{p}self_attn.q_a_proj.weight": rng.normal(0.0, 0.15, (q_lora, dim)).astype(np.float32),
        f"{p}self_attn.q_a_layernorm.weight": rng.uniform(0.8, 1.2, (q_lora,)).astype(np.float32),
        f"{p}self_attn.q_b_proj.weight": rng.normal(0.0, 0.15, (n_heads * (d_nope + d_rope), q_lora)).astype(np.float32),
        f"{p}self_attn.o_proj.weight": rng.normal(0.0, 0.15, (dim, n_heads * d_v)).astype(np.float32),
        f"{p}mlp.gate.weight": rng.normal(0.0, 0.2, (n_exp, dim)).astype(np.float32),
        f"{p}mlp.gate.e_score_correction_bias": rng.normal(0.0, 0.25, (n_exp,)).astype(np.float32),
    }

    for eid in range(n_exp):
        tensors[f"{p}mlp.experts.{eid}.gate_proj.weight"] = rng.normal(0.0, 0.15, (moe_h, dim)).astype(np.float32)
        tensors[f"{p}mlp.experts.{eid}.up_proj.weight"] = rng.normal(0.0, 0.15, (moe_h, dim)).astype(np.float32)
        tensors[f"{p}mlp.experts.{eid}.down_proj.weight"] = rng.normal(0.0, 0.15, (dim, moe_h)).astype(np.float32)

    if n_shared > 0:
        sh = moe_h * n_shared
        tensors[f"{p}mlp.shared_experts.gate_proj.weight"] = rng.normal(0.0, 0.15, (sh, dim)).astype(np.float32)
        tensors[f"{p}mlp.shared_experts.up_proj.weight"] = rng.normal(0.0, 0.15, (sh, dim)).astype(np.float32)
        tensors[f"{p}mlp.shared_experts.down_proj.weight"] = rng.normal(0.0, 0.15, (dim, sh)).astype(np.float32)

    if with_fp8_scales:
        bs = (16, 16)
        for key in list(tensors):
            if key.endswith(".weight") and tensors[key].ndim == 2:
                rows, cols = tensors[key].shape
                sr = (rows + bs[0] - 1) // bs[0]
                sc = (cols + bs[1] - 1) // bs[1]
                tensors[f"{key}_scale_inv"] = rng.uniform(0.5, 2.0, (sr, sc)).astype(np.float32)

    if with_mtp:
        mtp = f"model.layers.{n_layers}."
        tensors[f"{mtp}self_attn.kv_a_proj_with_mqa.weight"] = np.zeros((kv_lora + d_rope, dim), dtype=np.float32)
        tensors[f"{mtp}eh_proj.weight"] = np.zeros((dim, dim * 2), dtype=np.float32)
        tensors[f"{mtp}enorm.weight"] = np.ones((dim,), dtype=np.float32)
        tensors[f"{mtp}hnorm.weight"] = np.ones((dim,), dtype=np.float32)

    return tensors


def _ref_silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def _ref_deepseek_v3_moe(
    x: np.ndarray,
    w_router: np.ndarray,
    e_bias: np.ndarray,
    ew1: np.ndarray,
    ew2: np.ndarray,
    ew3: np.ndarray,
    sw1: np.ndarray,
    sw2: np.ndarray,
    sw3: np.ndarray,
    *,
    top_k: int,
    n_group: int,
    topk_group: int,
    routed_scaling_factor: float,
    norm_topk_prob: bool,
) -> np.ndarray:
    """Independent float64 NumPy reference matching HF DeepseekV3MoE routing math."""
    x64 = x.astype(np.float64)
    logits = w_router.astype(np.float64) @ x64
    scores = 1.0 / (1.0 + np.exp(-logits))
    sel = scores + e_bias.astype(np.float64)

    g_size = sel.shape[0] // n_group
    grouped = sel.reshape(n_group, g_size)
    top2_per_group = np.sort(grouped, axis=1)[:, -2:]
    group_scores = top2_per_group.sum(axis=1)
    chosen_groups = np.argsort(-group_scores, kind="stable")[:topk_group]

    masked = np.full((n_group, g_size), -math.inf, dtype=np.float64)
    masked[chosen_groups] = grouped[chosen_groups]
    chosen_experts = np.argsort(-masked.reshape(-1), kind="stable")[:top_k]

    weights = scores[chosen_experts].copy()
    if norm_topk_prob:
        weights /= weights.sum()
    weights *= routed_scaling_factor

    out = np.zeros_like(x64)
    for eid, w in zip(chosen_experts, weights, strict=True):
        h = _ref_silu(ew1[eid].astype(np.float64) @ x64) * (ew3[eid].astype(np.float64) @ x64)
        out += w * (ew2[eid].astype(np.float64) @ h)
    sh = _ref_silu(sw1.astype(np.float64) @ x64) * (sw3.astype(np.float64) @ x64)
    out += sw2.astype(np.float64) @ sh
    return out.astype(np.float32)


def test_deepseek_v3_registry_and_aliases() -> None:
    assert FAMILIES["deepseek_v3"] is DEEPSEEK_V3
    assert KNOWN_ARCHITECTURES["DeepseekV3ForCausalLM"] == "deepseek_v3"
    for alias in ("deepseek_v3", "deepseek-v3", "deepseek-r1", "deepseek_r1", "deepseek-v3.2", "deepseek_v3_2"):
        assert GGUF_ARCH_ALIASES[alias] == "deepseek2"
        assert resolve_gguf_arch(alias) == "deepseek2"


def test_extract_deepseek_v3_config_and_validation() -> None:
    raw = _synthetic_v3_config(quantization_config={"weight_block_size": [128, 128]})
    parsed = extract_deepseek_v3_config(raw)
    assert parsed["n_routed_experts"] == 16
    assert parsed["n_shared_experts"] == 1
    assert parsed["n_group"] == 4
    assert parsed["topk_group"] == 2
    assert parsed["routed_scaling_factor"] == pytest.approx(2.5)
    assert parsed["scoring_func"] == "sigmoid"
    assert parsed["norm_topk_prob"] is True
    assert parsed["num_nextn_predict_layers"] == 1
    assert parsed["fp8_block_size"] == (128, 128)

    with pytest.raises(ValueError, match="divisible"):
        extract_deepseek_v3_config(_synthetic_v3_config(n_routed_experts=15, n_group=4))
    with pytest.raises(ValueError, match="topk_group"):
        extract_deepseek_v3_config(_synthetic_v3_config(n_group=4, topk_group=5))
    with pytest.raises(ValueError, match="routed_scaling_factor"):
        extract_deepseek_v3_config(_synthetic_v3_config(routed_scaling_factor=0.0))
    with pytest.raises(ValueError, match="scoring_func"):
        extract_deepseek_v3_config(_synthetic_v3_config(scoring_func="gelu"))


def test_mtp_tensor_detection_and_safe_skip() -> None:
    raw = _synthetic_v3_config(num_hidden_layers=2, num_nextn_predict_layers=1)
    parsed = extract_deepseek_v3_config(raw)
    tensors = _make_synthetic_v3_tensors(raw, layer_idx=0, with_mtp=True)

    assert not is_mtp_tensor("model.layers.0.self_attn.o_proj.weight", n_layers=2)
    assert not is_mtp_tensor("model.layers.1.mlp.gate.weight", n_layers=2)
    assert is_mtp_tensor("model.layers.2.self_attn.kv_a_proj_with_mqa.weight", n_layers=2)
    assert is_mtp_tensor("model.layers.2.eh_proj.weight", n_layers=2)
    assert is_mtp_tensor("blk.2.attn_kv_a_mqa.weight", n_layers=2)
    assert is_mtp_tensor("mtp.enorm.weight", n_layers=2)

    assert convert_deepseek_v3_layer_weights(tensors, parsed, layer_idx=2) is None


def test_fp8_block_dequant_conversion() -> None:
    raw = _synthetic_v3_config(quantization_config={"weight_block_size": [16, 16]})
    parsed = extract_deepseek_v3_config(raw)
    tensors = _make_synthetic_v3_tensors(raw, layer_idx=0, with_mtp=False, with_fp8_scales=True)

    conv = convert_deepseek_v3_layer_weights(tensors, parsed, layer_idx=0)
    assert conv is not None
    expected_wo = dequant_fp8_block(
        tensors["model.layers.0.self_attn.o_proj.weight"],
        tensors["model.layers.0.self_attn.o_proj.weight_scale_inv"],
        block_size=(16, 16),
    )
    np.testing.assert_allclose(conv["w_o"], expected_wo, rtol=1e-6, atol=1e-6)
    expected_router = dequant_fp8_block(
        tensors["model.layers.0.mlp.gate.weight"],
        tensors["model.layers.0.mlp.gate.weight_scale_inv"],
        block_size=(16, 16),
    )
    np.testing.assert_allclose(conv["moe_router"], expected_router, rtol=1e-6, atol=1e-6)


def test_deepseek_v3_conversion_and_forward_equivalence() -> None:
    raw = _synthetic_v3_config()
    parsed = extract_deepseek_v3_config(raw)
    tensors = _make_synthetic_v3_tensors(raw, layer_idx=0, seed=77, with_mtp=True)

    conv = convert_deepseek_v3_layer_weights(tensors, parsed, layer_idx=0)
    assert conv is not None
    assert conv["moe_router"].shape == (16, 32)
    assert conv["moe_router_bias"].shape == (16,)
    assert conv["moe_w1"].shape == (16, 16, 32)
    assert conv["moe_w2"].shape == (16, 32, 16)
    assert conv["moe_w3"].shape == (16, 16, 32)
    assert conv["moe_shared_w1"].shape == (16, 32)

    mla_cfg = MlaConfig(
        dim=parsed["dim"],
        n_heads=parsed["n_heads"],
        kv_lora_rank=parsed["kv_lora_rank"],
        qk_nope_head_dim=parsed["qk_nope_head_dim"],
        qk_rope_head_dim=parsed["qk_rope_head_dim"],
        v_head_dim=parsed["v_head_dim"],
        q_lora_rank=parsed["q_lora_rank"],
        rope_theta=parsed["rope_theta"],
        rms_norm_eps=parsed["rms_norm_eps"],
        max_seq_len=parsed["max_seq_len"],
    )
    cache_exp = MlaCompressedKvCache(1, mla_cfg.max_seq_len, mla_cfg.kv_lora_rank, mla_cfg.qk_rope_head_dim)
    cache_abs = MlaCompressedKvCache(1, mla_cfg.max_seq_len, mla_cfg.kv_lora_rank, mla_cfg.qk_rope_head_dim)

    def _loader(eid: int) -> SwiGLUExpert:
        return SwiGLUExpert(conv["moe_w1"][eid], conv["moe_w2"][eid], conv["moe_w3"][eid])

    store = OnDemandExpertStore(_loader, max_resident=16)
    shared = SwiGLUExpert(conv["moe_shared_w1"], conv["moe_shared_w2"], conv["moe_shared_w3"])
    moe_layer = MoELayer(
        conv["moe_router"],
        store,
        top_k=parsed["num_experts_per_tok"],
        norm_topk_prob=parsed["norm_topk_prob"],
        shared_expert=shared,
        router_bias=conv["moe_router_bias"],
        router_act=parsed["scoring_func"],
        routed_scaling_factor=parsed["routed_scaling_factor"],
        n_group=parsed["n_group"],
        topk_group=parsed["topk_group"],
        selection_bias=True,
    )

    rng = np.random.default_rng(123)
    for pos in range(4):
        x = rng.normal(0.0, 1.0, (parsed["dim"],)).astype(np.float32)

        attn_exp = mla_forward_step(x, pos, 0, mla_cfg, conv, cache_exp, absorbed=False)
        attn_abs = mla_forward_step(x, pos, 0, mla_cfg, conv, cache_abs, absorbed=True)
        np.testing.assert_allclose(attn_abs, attn_exp, rtol=1e-4, atol=1e-4)

        ref_moe = _ref_deepseek_v3_moe(
            attn_exp,
            conv["moe_router"],
            conv["moe_router_bias"],
            conv["moe_w1"],
            conv["moe_w2"],
            conv["moe_w3"],
            conv["moe_shared_w1"],
            conv["moe_shared_w2"],
            conv["moe_shared_w3"],
            top_k=parsed["num_experts_per_tok"],
            n_group=parsed["n_group"],
            topk_group=parsed["topk_group"],
            routed_scaling_factor=parsed["routed_scaling_factor"],
            norm_topk_prob=parsed["norm_topk_prob"],
        )
        out_layer = moe_layer(attn_exp)
        out_fn = shared_routed_moe_forward(
            attn_exp,
            conv["moe_router"],
            conv["moe_w1"],
            conv["moe_w2"],
            conv["moe_w3"],
            top_k=parsed["num_experts_per_tok"],
            shared_w1=conv["moe_shared_w1"],
            shared_w2=conv["moe_shared_w2"],
            shared_w3=conv["moe_shared_w3"],
            router_act=parsed["scoring_func"],
            norm_topk_prob=parsed["norm_topk_prob"],
            router_bias=conv["moe_router_bias"],
            routed_scaling_factor=parsed["routed_scaling_factor"],
            n_group=parsed["n_group"],
            topk_group=parsed["topk_group"],
            selection_bias=True,
        )
        np.testing.assert_allclose(out_layer, ref_moe, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(out_fn, ref_moe, rtol=1e-5, atol=1e-5)


def test_selection_bias_does_not_alter_unbiased_weights_and_softmax_unchanged() -> None:
    x = np.array([1.0, 0.5, -0.5, 0.25], dtype=np.float32)
    rw = np.array(
        [
            [0.4, 0.1, 0.0, 0.2],
            [0.2, -0.1, 0.3, 0.0],
            [-0.2, 0.2, 0.1, 0.1],
            [0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    bias = np.array([0.0, 0.0, 10.0, 0.0], dtype=np.float32)

    idx, weights = topk_route(
        x,
        rw,
        top_k=1,
        norm_topk_prob=False,
        router_act="sigmoid",
        router_bias=bias,
        routed_scaling_factor=2.0,
        selection_bias=True,
    )
    assert int(idx[0]) == 2
    expected_unbiased = float(1.0 / (1.0 + np.exp(-(rw[2] @ x)))) * 2.0
    assert float(weights[0]) == pytest.approx(expected_unbiased, rel=1e-5)

    # Softmax default remains unaffected
    sm_idx, sm_w = topk_route(x, rw, top_k=2, norm_topk_prob=True, router_act="softmax")
    assert sm_idx.shape == (2,)
    assert float(sm_w.sum()) == pytest.approx(1.0, rel=1e-6)
