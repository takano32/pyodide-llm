"""T3175.1: Unit tests for hybrid CPU/RAM FFN offload planning (`cpu_ffn_plan.py`)."""
from __future__ import annotations

import pytest
from engine.cpu_ffn_plan import (
    FFN_MATRICES,
    GIB,
    WASM32_SAFE_RAM_BYTES,
    ffn_bytes_per_layer_from_plan,
    plan_cpu_ffn_offload,
)


def test_auto_offload_30b_q4_fits_8gb_and_12gb_vram() -> None:
    # Modeled after Muse Glimmer 1.5 30B QAT-Q4_K (~16.4 GB total, 60 layers, ~150 MiB FFN/layer -> ~9.0 GiB FFN)
    n_layers = 60
    total_gpu = int(16.4 * GIB)
    ffn_per_layer = int(150 * (2**20))

    # 8 GiB VRAM budget: offloads all 60 FFN layers -> ~7.6 GiB VRAM
    p8 = plan_cpu_ffn_offload(
        total_layers=n_layers,
        total_gpu_bytes=total_gpu,
        ffn_bytes_per_layer=ffn_per_layer,
        vram_budget_bytes=8 * GIB,
        cpu_ffn_layers="auto",
    )
    assert p8["cpu_ffn_count"] == 58
    assert p8["cpu_ffn_layers"] == list(range(2, 60))
    assert p8["fits_vram"] is True
    assert p8["gpu_vram_bytes"] <= 8 * GIB
    assert p8["needs_wasm64"] is True
    assert p8["recommended_ram_gb"] == 16

    # 12 GiB VRAM budget: offloads ~31 trailing layers
    p12 = plan_cpu_ffn_offload(
        total_layers=n_layers,
        total_gpu_bytes=total_gpu,
        ffn_bytes_per_layer=ffn_per_layer,
        vram_budget_bytes=12 * GIB,
        cpu_ffn_layers="auto",
    )
    assert 25 <= p12["cpu_ffn_count"] <= 35
    assert p12["fits_vram"] is True
    assert p12["gpu_vram_bytes"] <= 12 * GIB

    # 24 GiB VRAM budget: 0 layers offloaded
    p24 = plan_cpu_ffn_offload(
        total_layers=n_layers,
        total_gpu_bytes=total_gpu,
        ffn_bytes_per_layer=ffn_per_layer,
        vram_budget_bytes=24 * GIB,
        cpu_ffn_layers="auto",
    )
    assert p24["cpu_ffn_count"] == 0
    assert p24["cpu_ffn_layers"] == []
    assert p24["cpu_ram_bytes"] == 0
    assert p24["needs_wasm64"] is False
    assert p24["fits_vram"] is True


def test_explicit_cpu_ffn_layers_and_clamping() -> None:
    p = plan_cpu_ffn_offload(
        total_layers=40,
        total_gpu_bytes=16 * GIB,
        ffn_bytes_per_layer=256 * (2**20),
        vram_budget_bytes=8 * GIB,
        cpu_ffn_layers=999,
    )
    assert p["cpu_ffn_count"] == 40
    assert p["cpu_ffn_layers"] == list(range(40))
    assert p["offloaded_ffn_bytes"] == 40 * 256 * (2**20)
    assert p["gpu_vram_bytes"] == 6 * GIB
    assert p["recommended_ram_gb"] == 32

    p0 = plan_cpu_ffn_offload(
        total_layers=40,
        total_gpu_bytes=16 * GIB,
        ffn_bytes_per_layer=256 * (2**20),
        vram_budget_bytes=8 * GIB,
        cpu_ffn_layers=0,
    )
    assert p0["cpu_ffn_count"] == 0
    assert p0["fits_vram"] is False
    assert p0["cpu_ram_bytes"] == 0


def test_heterogeneous_per_layer_ffn_bytes() -> None:
    per_layer = [100 * (2**20), 100 * (2**20), 200 * (2**20), 200 * (2**20)]
    p = plan_cpu_ffn_offload(
        total_layers=4,
        total_gpu_bytes=1000 * (2**20),
        ffn_bytes_per_layer=per_layer,
        vram_budget_bytes=700 * (2**20),
        cpu_ffn_layers="auto",
    )
    # Offloading trailing layers 3 (200 MiB) and 2 (200 MiB) reduces 1000 -> 600 <= 700 MiB
    assert p["cpu_ffn_count"] == 2
    assert p["cpu_ffn_layers"] == [2, 3]
    assert p["offloaded_ffn_bytes"] == 400 * (2**20)
    assert p["gpu_vram_bytes"] == 600 * (2**20)
    assert p["fits_vram"] is True


def test_ffn_bytes_per_layer_from_plan() -> None:
    mock_plan = {
        "layers": [{}, {}, {}, {}],
        "tensors": {
            "w1": {"shape": [4, 128, 64], "bytes": 4000},
            "w2": {"shape": [4, 64, 128], "bytes": 4000},
            "w3": {"shape": [4, 128, 64], "bytes": 4000},
            "wq": {"shape": [4, 64, 64], "bytes": 2000},
        },
    }
    assert ffn_bytes_per_layer_from_plan(mock_plan) == [3000, 3000, 3000, 3000]
    assert "w1" in FFN_MATRICES
    assert WASM32_SAFE_RAM_BYTES > 3 * GIB


def test_validation_errors() -> None:
    with pytest.raises(ValueError):
        plan_cpu_ffn_offload(total_layers=-1, total_gpu_bytes=100, ffn_bytes_per_layer=10, vram_budget_bytes=50)
    with pytest.raises(ValueError):
        plan_cpu_ffn_offload(total_layers=4, total_gpu_bytes=100, ffn_bytes_per_layer=[10, 10], vram_budget_bytes=50)
    with pytest.raises(ValueError):
        plan_cpu_ffn_offload(
            total_layers=4, total_gpu_bytes=100, ffn_bytes_per_layer=10, vram_budget_bytes=50, cpu_ffn_layers="bad"
        )
