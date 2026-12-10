"""T972 verification: gpu_shaders, gpu_plan, and gpu_tape Python SSOT."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from engine.gpu_shaders import (
    dequantize_kv_q8_0_cpu,
    dequantize_mlx4_cpu,
    load_static_wgsl_catalog,
    quantize_kv_q8_0_cpu,
    wgsl_catalog_digest,
)
from engine.gpu_plan import (
    plan_vision_patches,
    reference_layer_norm_f64,
    reference_matvec_f64,
    reference_rms_norm_f64,
    reference_softmax_f64,
    select_gpu_pipelines,
)
from engine.gpu_tape import build_token_step_tape

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_t972_1_static_wgsl_catalog_and_quant_references() -> None:
    wgsl_dir = REPO_ROOT / "src/runtime/shaders/wgsl"
    catalog = load_static_wgsl_catalog(wgsl_dir)
    assert len(catalog) == 21
    d1 = wgsl_catalog_digest(catalog)
    d2 = wgsl_catalog_digest(catalog)
    assert d1 == d2
    # Swapping order must change digest (order-sensitive key invariant)
    assert wgsl_catalog_digest(list(reversed(catalog))) != d1

    rng = np.random.default_rng(42)
    vec = rng.standard_normal(64).astype(np.float32)
    q, sc = quantize_kv_q8_0_cpu(vec)
    rec = dequantize_kv_q8_0_cpu(q, sc)
    assert np.max(np.abs(vec - rec)) < 0.05

    packed = np.array([0x21, 0x43], dtype=np.uint8)  # lo=1, hi=2, lo=3, hi=4
    out = dequantize_mlx4_cpu(packed, scales=np.array([2.0]), biases=np.array([0.5]), group_size=4)
    assert np.allclose(out, [2.5, 4.5, 6.5, 8.5])


def test_t972_2_float64_references_vision_and_pipeline_selection() -> None:
    x = np.array([1.0, 2.0, 3.0, 4.0])
    w = np.ones(4)
    rms = reference_rms_norm_f64(x, w)
    assert np.mean(rms * rms) == pytest.approx(1.0, rel=1e-4)

    ln = reference_layer_norm_f64(x, w, np.zeros(4))
    assert np.mean(ln) == pytest.approx(0.0, abs=1e-12)
    assert np.var(ln) == pytest.approx(1.0, rel=1e-4)

    mv = reference_matvec_f64(np.eye(4) * 2.0, x)
    assert np.allclose(mv, [2.0, 4.0, 6.0, 8.0])

    sm = reference_softmax_f64(x)
    assert float(np.sum(sm)) == pytest.approx(1.0)

    vp = plan_vision_patches(width=224, height=224, patch_size=14, merge_size=2)
    assert vp == {"grid_w": 16, "grid_h": 16, "raw_patches": 256, "merged_tokens": 64}

    sel = select_gpu_pipelines(dp4a=True, subgroups=True, moe=True, sparse_attn=True, mxfp4=True)
    assert "fused_dp4a_matvec" in sel["pipelines"]
    assert "moe_router_topk" in sel["pipelines"]
    assert len(sel["layout_keys"]) > 0


def test_t972_3_dispatch_tape_generation() -> None:
    tape = build_token_step_tape(
        layers=2,
        dim=512,
        hidden_dim=1024,
        heads=8,
        kv_heads=4,
        head_dim=64,
        vocab=32000,
        dp4a=True,
    )
    assert tape["version"] == 1
    assert tape["layers"] == 2
    ops = tape["ops"]
    assert ops[0]["op"] == "embed"
    assert ops[-1]["op"] == "sample"
    assert all(op["wg_x"] >= 1 for op in ops)
