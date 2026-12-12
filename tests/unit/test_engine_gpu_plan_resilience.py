"""T1627: Unit tests for engine.gpu_plan strict types, numerical/overflow guards, and boundary resilience."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "python"))

from engine.gpu_plan import (
    plan_vision_patches,
    reference_layer_norm_f64,
    reference_matvec_f64,
    reference_rms_norm_f64,
    reference_softmax_f64,
    select_gpu_pipelines,
)


def test_reference_rms_norm_normal_edge_and_abnormal_inputs() -> None:
    x = np.array([3.0, 4.0], dtype=np.float32)
    w = np.array([1.0, 2.0], dtype=np.float32)
    out = reference_rms_norm_f64(x, w, eps=1e-6)
    assert out.dtype == np.float64
    expected_inv = 1.0 / np.sqrt(12.5 + 1e-6)
    np.testing.assert_allclose(out, np.array([3.0 * expected_inv, 8.0 * expected_inv]))

    # Zero vector stays finite (eps prevents division by zero)
    zeros = reference_rms_norm_f64([0.0, 0.0, 0.0], [1.0, 1.0, 1.0], eps=1e-5)
    np.testing.assert_array_equal(zeros, np.zeros(3, dtype=np.float64))

    # Empty, shape mismatch, NaN/Inf, invalid eps, float64 overflow
    with pytest.raises(ValueError, match="non-empty"):
        reference_rms_norm_f64([], [])
    with pytest.raises(ValueError, match="Shape mismatch"):
        reference_rms_norm_f64([1.0, 2.0], [1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="NaN or Inf"):
        reference_rms_norm_f64([1.0, float("nan")], [1.0, 1.0])
    with pytest.raises(ValueError, match="NaN or Inf"):
        reference_rms_norm_f64([1.0, 2.0], [1.0, float("inf")])
    for bad_eps in (0.0, -1e-5, float("nan"), float("inf"), True, "1e-5"):
        with pytest.raises(ValueError, match="eps"):
            reference_rms_norm_f64([1.0, 2.0], [1.0, 1.0], eps=bad_eps)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="overflows"):
        reference_rms_norm_f64([1e200, 1e200], [1.0, 1.0])


def test_reference_layer_norm_normal_edge_and_abnormal_inputs() -> None:
    x = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    w = np.ones(4, dtype=np.float64)
    b = np.array([0.5, -0.5, 0.25, -0.25], dtype=np.float64)
    out = reference_layer_norm_f64(x, w, bias=b, eps=1e-5)
    assert out.shape == (4,)
    assert np.all(np.isfinite(out))

    # Constant vector -> zero variance, finite output equals bias
    const_out = reference_layer_norm_f64([5.0, 5.0, 5.0], [2.0, 2.0, 2.0], bias=[1.0, -1.0, 0.5])
    np.testing.assert_allclose(const_out, [1.0, -1.0, 0.5])

    # Shape mismatches, NaN/Inf, invalid eps, overflow
    with pytest.raises(ValueError, match="non-empty"):
        reference_layer_norm_f64([], [])
    with pytest.raises(ValueError, match="Shape mismatch"):
        reference_layer_norm_f64([1.0, 2.0], [1.0])
    with pytest.raises(ValueError, match="Shape mismatch"):
        reference_layer_norm_f64([1.0, 2.0], [1.0, 1.0], bias=[0.0])
    with pytest.raises(ValueError, match="NaN or Inf"):
        reference_layer_norm_f64([1.0, 2.0], [1.0, 1.0], bias=[0.0, float("nan")])
    with pytest.raises(ValueError, match="eps"):
        reference_layer_norm_f64([1.0, 2.0], [1.0, 1.0], eps=0.0)
    with pytest.raises(ValueError, match="overflows"):
        reference_layer_norm_f64([-1e200, 1e200], [1.0, 1.0])


def test_reference_matvec_normal_and_abnormal_inputs() -> None:
    w = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
    x = np.array([1.0, -1.0, 2.0], dtype=np.float32)
    out = reference_matvec_f64(w, x)
    assert out.dtype == np.float64
    np.testing.assert_allclose(out, [5.0, 11.0])

    # Wrong dimensionality, empty, inner dim mismatch, NaN/Inf, overflow
    with pytest.raises(ValueError, match="non-empty"):
        reference_matvec_f64(np.zeros((0, 3)), [1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="2D"):
        reference_matvec_f64([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="1D"):
        reference_matvec_f64([[1.0, 2.0]], [[1.0], [2.0]])
    with pytest.raises(ValueError, match="Inner dimension mismatch"):
        reference_matvec_f64([[1.0, 2.0, 3.0]], [1.0, 2.0])
    with pytest.raises(ValueError, match="NaN or Inf"):
        reference_matvec_f64([[1.0, float("nan")]], [1.0, 2.0])
    with pytest.raises(ValueError, match="overflowed"):
        reference_matvec_f64([[1e200, 1e200]], [1e200, 1e200])


def test_reference_softmax_stability_and_guards() -> None:
    # Extreme large values remain numerically stable and sum to 1.0
    out = reference_softmax_f64([1000.0, 1001.0, 999.0])
    assert out.dtype == np.float64
    assert float(np.sum(out)) == pytest.approx(1.0)
    assert out[1] > out[0] > out[2] > 0.0

    # Single element -> [1.0]
    np.testing.assert_allclose(reference_softmax_f64([-500.0]), [1.0])

    with pytest.raises(ValueError, match="non-empty"):
        reference_softmax_f64([])
    with pytest.raises(ValueError, match="NaN or Inf"):
        reference_softmax_f64([1.0, float("inf")])
    with pytest.raises(ValueError, match="NaN or Inf"):
        reference_softmax_f64([1.0, float("nan")])


def test_plan_vision_patches_boundaries_and_memory_limit() -> None:
    # Normal grid and merge
    plan = plan_vision_patches(width=224, height=224, patch_size=14, merge_size=2)
    assert plan == {"grid_w": 16, "grid_h": 16, "raw_patches": 256, "merged_tokens": 64}

    # Image smaller than patch_size clamps to 1x1
    tiny = plan_vision_patches(width=8, height=8, patch_size=16, merge_size=2)
    assert tiny == {"grid_w": 1, "grid_h": 1, "raw_patches": 1, "merged_tokens": 1}

    # Exact max_patches boundary succeeds; exceeding raises ValueError
    assert plan_vision_patches(width=224, height=224, patch_size=14, max_patches=256)["raw_patches"] == 256
    with pytest.raises(ValueError, match="exceeds max_patches"):
        plan_vision_patches(width=224, height=224, patch_size=14, max_patches=255)

    # Invalid zero, negative, or bool arguments rejected
    for kwargs, name in [
        ({"width": 0, "height": 64, "patch_size": 16}, "width"),
        ({"width": -64, "height": 64, "patch_size": 16}, "width"),
        ({"width": True, "height": 64, "patch_size": 16}, "width"),
        ({"width": 64, "height": 0, "patch_size": 16}, "height"),
        ({"width": 64, "height": 64, "patch_size": 0}, "patch_size"),
        ({"width": 64, "height": 64, "patch_size": 16, "merge_size": 0}, "merge_size"),
        ({"width": 64, "height": 64, "patch_size": 16, "max_patches": 0}, "max_patches"),
    ]:
        with pytest.raises(ValueError, match=name):
            plan_vision_patches(**kwargs)  # type: ignore[arg-type]


def test_select_gpu_pipelines_combinations_and_type_guards() -> None:
    base = select_gpu_pipelines(dp4a=False, subgroups=False)
    assert "fused_matvec" in base["pipelines"]
    assert "fused_dp4a_matvec" not in base["pipelines"]
    assert base["subgroups"] is False
    assert isinstance(base["layout_keys"], list) and len(base["layout_keys"]) > 0

    full = select_gpu_pipelines(dp4a=True, subgroups=True, moe=True, sparse_attn=True, mxfp4=True)
    for expected in ("fused_dp4a_matvec", "moe_router_topk", "sparse_flash_attn", "mxfp4_matvec"):
        assert expected in full["pipelines"]
    assert full["subgroups"] is True

    # Non-bool flags rejected explicitly (prevents truthy string "false" bug)
    for bad_kwargs, field in [
        ({"dp4a": "false", "subgroups": False}, "dp4a"),
        ({"dp4a": False, "subgroups": 1}, "subgroups"),
        ({"dp4a": False, "subgroups": False, "moe": "yes"}, "moe"),
        ({"dp4a": False, "subgroups": False, "sparse_attn": 0}, "sparse_attn"),
        ({"dp4a": False, "subgroups": False, "mxfp4": None}, "mxfp4"),
    ]:
        with pytest.raises(TypeError, match=field):
            select_gpu_pipelines(**bad_kwargs)  # type: ignore[arg-type]
