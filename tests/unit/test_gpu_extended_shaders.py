"""Unit tests for src/python/engine/gpu_extended_shaders.py (T3078)."""

from __future__ import annotations

import numpy as np
import pytest
from engine.gpu_extended_shaders import (
    EXTENDED_SHADER_CATALOG,
    EXTENDED_SHADERS_BY_NAME,
    extended_shader_registry_json,
    pack_bitnet_ternary_2bit,
    ref_bidirectional_attn_mask,
    ref_bitnet_ternary_dequant_dot,
    ref_depthwise_causal_conv1d,
    ref_mla_compressed_kv_proj,
    ref_moe_sigmoid_group_topk,
    ref_vit_patch_embed_proj,
    ref_wkv7_step,
    validate_wgsl_structure,
)

EXPECTED_SHADERS = {
    "depthwise_causal_conv1d",
    "wkv7_step",
    "mla_compressed_kv_proj",
    "moe_sigmoid_group_topk",
    "bidirectional_attn_mask",
    "vit_patch_embed_proj",
    "bitnet_ternary_dequant_dot",
}


def test_catalog_contains_all_expected_shaders() -> None:
    names = [spec.name for spec in EXTENDED_SHADER_CATALOG]
    assert len(names) == len(set(names))
    assert set(names) == EXPECTED_SHADERS
    assert set(EXTENDED_SHADERS_BY_NAME.keys()) == EXPECTED_SHADERS


@pytest.mark.parametrize("spec", EXTENDED_SHADER_CATALOG, ids=lambda s: s.name)
def test_wgsl_structure_valid(spec: object) -> None:
    from engine.gpu_extended_shaders import ExtendedShaderSpec

    assert isinstance(spec, ExtendedShaderSpec)
    info = validate_wgsl_structure(spec.wgsl, expected_entry_point=spec.entry_point)
    assert spec.entry_point in info["entry_points"]
    assert info["workgroup_sizes"][0] == spec.workgroup_size
    assert info["binding_count"] == len(spec.bindings)
    assert info["binding_count"] >= 2
    assert isinstance(info["group0_signature"], str)
    assert spec.layout_signature == info["group0_signature"]


def test_dispatch_groups_ceiling() -> None:
    conv = EXTENDED_SHADERS_BY_NAME["depthwise_causal_conv1d"]
    assert conv.dispatch_groups(1) == (1, 1, 1)
    assert conv.dispatch_groups(64) == (1, 1, 1)
    assert conv.dispatch_groups(65) == (2, 1, 1)
    assert conv.dispatch_groups(128, 3, 2) == (2, 3, 2)
    with pytest.raises(ValueError, match="positive"):
        conv.dispatch_groups(0)


def test_registry_json_shape() -> None:
    rows = extended_shader_registry_json()
    assert len(rows) == len(EXTENDED_SHADER_CATALOG)
    for row in rows:
        assert row["name"] in EXPECTED_SHADERS
        assert isinstance(row["family"], str)
        assert row["entryPoint"] == "main"
        assert isinstance(row["workgroupSize"], list) and len(row["workgroupSize"]) == 3
        assert isinstance(row["layoutSignature"], str)
        assert isinstance(row["bindings"], list) and len(row["bindings"]) >= 2


def test_validate_wgsl_structure_rejects_invalid_shaders() -> None:
    with pytest.raises(ValueError, match="Unbalanced"):
        validate_wgsl_structure(
            "@group(0) @binding(0) var<storage, read> a: array<f32>;\n"
            "@compute @workgroup_size(1)\nfn main() { let x = 1;"
        )
    with pytest.raises(ValueError, match="missing a valid"):
        validate_wgsl_structure("fn helper() -> f32 { return 1.0; }")
    with pytest.raises(ValueError, match="Duplicate WGSL binding"):
        validate_wgsl_structure(
            "@group(0) @binding(0) var<storage, read> a: array<f32>;\n"
            "@group(0) @binding(0) var<storage, read> b: array<f32>;\n"
            "@compute @workgroup_size(1)\nfn main() {}"
        )
    with pytest.raises(ValueError, match="Expected entry point"):
        validate_wgsl_structure(
            "@group(0) @binding(0) var<storage, read> a: array<f32>;\n"
            "@compute @workgroup_size(1)\nfn other() {}",
            expected_entry_point="main",
        )


def test_ref_depthwise_causal_conv1d() -> None:
    x = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32)
    w = np.array([[0.5, 1.0], [2.0, -1.0]], dtype=np.float32)
    b = np.array([0.1, -0.2], dtype=np.float32)

    out = ref_depthwise_causal_conv1d(x, w, b, apply_silu=False)
    expected = np.array(
        [
            [1.0 * 1.0 + 0.1, 2.0 * (-1.0) - 0.2],
            [1.0 * 0.5 + 3.0 * 1.0 + 0.1, 2.0 * 2.0 + 4.0 * (-1.0) - 0.2],
            [3.0 * 0.5 + 5.0 * 1.0 + 0.1, 4.0 * 2.0 + 6.0 * (-1.0) - 0.2],
        ],
        dtype=np.float32,
    )
    np.testing.assert_allclose(out, expected, rtol=1e-6, atol=1e-6)

    out_silu = ref_depthwise_causal_conv1d(x, w, b, apply_silu=True)
    expected_silu = expected / (1.0 + np.exp(-expected))
    np.testing.assert_allclose(out_silu, expected_silu, rtol=1e-6, atol=1e-6)


def test_ref_wkv7_step() -> None:
    state = np.array([[[1.0, 2.0], [3.0, 4.0]]], dtype=np.float32)
    w = np.array([[0.5, 0.25]], dtype=np.float32)
    kk = np.array([[1.0, 0.0]], dtype=np.float32)
    a = np.array([[0.1, 0.2]], dtype=np.float32)
    v = np.array([[2.0, -1.0]], dtype=np.float32)
    k_tilde = np.array([[0.5, 1.5]], dtype=np.float32)
    r = np.array([[1.0, -1.0]], dtype=np.float32)

    new_s, y = ref_wkv7_step(state, w, kk, a, v, k_tilde, r)
    s_dot_kk = state[0] @ kk[0]
    expected_s = (
        state[0] * w[0][None, :]
        - np.outer(s_dot_kk, kk[0] * a[0])
        + np.outer(v[0], k_tilde[0])
    )
    expected_y = expected_s @ r[0]
    np.testing.assert_allclose(new_s[0], expected_s, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(y[0], expected_y, rtol=1e-6, atol=1e-6)


def test_ref_mla_compressed_kv_proj() -> None:
    rng = np.random.default_rng(42)
    x = rng.normal(size=(8,)).astype(np.float32)
    w_dkv = rng.normal(size=(4, 8)).astype(np.float32)
    w_kr = rng.normal(size=(3, 8)).astype(np.float32)

    c_kv, k_rope = ref_mla_compressed_kv_proj(x, w_dkv, w_kr)
    assert c_kv.shape == (4,)
    assert k_rope.shape == (3,)
    np.testing.assert_allclose(c_kv, w_dkv @ x, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(k_rope, w_kr @ x, rtol=1e-5, atol=1e-6)


def test_ref_moe_sigmoid_group_topk() -> None:
    logits = np.array([0.0, 2.0, -1.0, 1.0, 3.0, -2.0, 0.5, 0.1], dtype=np.float32)
    # Bias pushes group 0 above group 1 while keeping weights based on unbiased sigmoid(logits).
    bias = np.array([5.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)

    indices, weights = ref_moe_sigmoid_group_topk(
        logits, bias, n_groups=2, topk_groups=1, top_k=2, routed_scaling=2.0
    )
    assert indices.tolist() == [1, 0]
    raw_scores = 1.0 / (1.0 + np.exp(-logits[indices]))
    expected_w = raw_scores / np.sum(raw_scores) * 2.0
    np.testing.assert_allclose(weights, expected_w, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(np.sum(weights), 2.0, rtol=1e-6)


def test_ref_bidirectional_attn_mask() -> None:
    scores = np.ones((2, 4, 4), dtype=np.float32)
    padding_mask = np.array([1, 1, 1, 0], dtype=np.uint32)
    masked = ref_bidirectional_attn_mask(scores, padding_mask, mask_value=-1e9)
    # Bidirectional: valid token at key 2 is visible from query 0.
    assert masked[0, 0, 2] == 1.0
    assert masked[1, 3, 1] == 1.0
    # Padding key 3 is masked across all queries and heads.
    assert np.all(masked[:, :, 3] == np.float32(-1e9))


def test_ref_vit_patch_embed_proj() -> None:
    rng = np.random.default_rng(7)
    patches = rng.normal(size=(5, 12)).astype(np.float32)
    weight = rng.normal(size=(6, 12)).astype(np.float32)
    bias = rng.normal(size=(6,)).astype(np.float32)

    out = ref_vit_patch_embed_proj(patches, weight, bias)
    expected = patches @ weight.T + bias[None, :]
    np.testing.assert_allclose(out, expected, rtol=1e-5, atol=1e-6)


def test_ref_bitnet_ternary_dequant_dot() -> None:
    weights = np.array([-1, 0, 1, 1, -1, 0, 0, 1, 1, -1, 1, 0, -1, -1, 1, 0, 1, -1], dtype=np.int32)
    x = np.linspace(-1.5, 2.0, num=weights.size, dtype=np.float32)
    packed = pack_bitnet_ternary_2bit(weights)
    assert packed.shape == (2,)
    got = ref_bitnet_ternary_dequant_dot(packed, x, scale=0.25, num_elems=weights.size)
    expected = float(np.dot(weights.astype(np.float32), x) * 0.25)
    np.testing.assert_allclose(got, expected, rtol=1e-6, atol=1e-6)

    with pytest.raises(ValueError, match="Ternary weights"):
        pack_bitnet_ternary_2bit(np.array([2, 0, -1]))
