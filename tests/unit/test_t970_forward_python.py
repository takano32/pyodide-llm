"""T970 verification: checkpoint/native-core retirement, forward_plan, and arch_setup."""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pytest
from engine.arch_setup import (
    can_rewind_rwkv7_position,
    chunked_attention_start,
    dequantize_ple_row,
    estimate_rwkv7_memory,
    ngram_bucket,
    nope_temperature_scale,
    plan_ergo_routing,
    plan_gated_residual,
    plan_mla_cache,
    ple_row_stride,
    should_use_sparse_attn_gpu,
)
from engine.forward_plan import (
    GPU_RECOVERY_MAX_RETRIES,
    GpuRecoveryPlanner,
    architecture_of,
    plan_gpu_fit,
    plan_memory_footprint,
    plan_thread_splits,
    sizes_of_form,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_t970_1_retired_files_and_zero_fflate_in_src() -> None:
    retired = [
        "src/runtime/checkpoint-layout.ts",
        "src/runtime/checkpoint-dtype.ts",
        "src/runtime/native-core.ts",
        "src/runtime/worker/native.ts",
    ]
    assert not [p for p in retired if (REPO_ROOT / p).exists()]
    fflate_hits = [
        str(p.relative_to(REPO_ROOT))
        for p in (REPO_ROOT / "src").rglob("*")
        if p.suffix in {".ts", ".tsx"} and "fflate" in p.read_text(encoding="utf-8", errors="ignore")
    ]
    assert not fflate_hits, f"Residual fflate imports in src/: {fflate_hits}"


def test_t970_2_forward_plan_sizes_memory_threads_gpu_recovery() -> None:
    assert architecture_of("llama")["rope"] is True
    sz = sizes_of_form([512, 1024, 8, 8, 4, 32000, 2048], {"arch": "qwen3", "head_dim": 64})
    assert sz["kv_dim"] == 256
    mem = plan_memory_footprint([512, 1024, 8, 8, 4, 32000, 2048], half_kv=True)
    assert mem["kv_total_bytes"] == 8 * 2 * 2048 * 256 * 2
    assert mem["total_runtime_bytes"] > mem["kv_total_bytes"]

    splits = plan_thread_splits(100, 4, align=4)
    assert splits[0][0] == 0 and splits[-1][1] == 100
    assert sum(b - a for a, b in splits) == 100

    fit = plan_gpu_fit(500_000_000, 100_000_000, max_buffer_size=1_000_000_000, max_storage_binding=128_000_000, vram_budget=800_000_000)
    assert fit["mode"] == "gpu-alone" and fit["fits_alone"] is True
    no_fit = plan_gpu_fit(900_000_000, 100_000_000, max_buffer_size=1_000_000_000, max_storage_binding=128_000_000, vram_budget=200_000_000)
    assert no_fit["mode"] == "gpu-hybrid"

    rec = GpuRecoveryPlanner()
    assert rec.on_device_lost("oom")["action"] == "retry-gpu"
    assert rec.on_device_lost("oom")["action"] == "retry-gpu"
    assert rec.retries == GPU_RECOVERY_MAX_RETRIES
    assert rec.on_device_lost("oom")["action"] == "fallback-cpu"


def test_t970_3_arch_setup_planners_and_zero_copy_ple() -> None:
    assert nope_temperature_scale(0) == pytest.approx(1.0)
    assert nope_temperature_scale(16384) > 1.0
    assert chunked_attention_start(2050, 1024) == 2048

    rwkv = estimate_rwkv7_memory(layers=24, heads=16, head_dim=64, dim=1024, seq_len=8192)
    assert rwkv["savings_bytes"] > 0
    assert can_rewind_rwkv7_position(0, 10, False) is True
    assert can_rewind_rwkv7_position(5, 10, False) is False
    assert can_rewind_rwkv7_position(5, 10, True) is True

    mla = plan_mla_cache(layers=12, seq_len=4096, kv_lora_rank=512, qk_rope_head_dim=64)
    assert mla["row_dim"] == 576 and mla["total_bytes"] == 12 * 4096 * 576 * 2

    sparse_yes = should_use_sparse_attn_gpu(seq_len=4096, block_size=64, top_blocks=8, has_webgpu=True)
    assert sparse_yes["use_gpu"] is True
    sparse_no = should_use_sparse_attn_gpu(seq_len=512, block_size=64, top_blocks=8, has_webgpu=True)
    assert sparse_no["use_gpu"] is False

    routed = plan_ergo_routing([0.1, 2.0, 1.5, -1.0], top_k=2)
    assert routed["indices"] == [1, 2]
    assert sum(routed["weights"]) == pytest.approx(1.0)

    gr = plan_gated_residual(num_streams=4, dim=512)
    assert gr["stream_bytes_f32"] == 4 * 512 * 4

    b1 = ngram_bucket([10, 20, 30], 2, 1024)
    b2 = ngram_bucket([99, 20, 30], 2, 1024)
    assert b1 == b2
    assert ple_row_stride(8, "int8") == 12
    assert ple_row_stride(8, "int4") == 8

    # Zero-copy int8 PLE dequantization
    raw = bytearray(struct.pack("<f", 0.5) + bytes([2, 4, 254, 0]))
    vals = dequantize_ple_row(memoryview(raw), 4, "int8")
    assert np.allclose(vals, [1.0, 2.0, -1.0, 0.0])
