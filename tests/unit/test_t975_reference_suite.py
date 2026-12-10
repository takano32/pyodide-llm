"""T975.3: Unified pytest reference suite for bench, kernels, smoke, and eval math."""
from __future__ import annotations

import numpy as np
from engine.arch_setup import estimate_rwkv7_memory, nope_temperature_scale, plan_mla_cache
from engine.benchmark_check import (
    verify_float16_roundtrip,
    verify_layer_output,
    verify_sampler_step,
    verify_ternary_packing,
)
from engine.gpu_shaders import dequantize_kv_q8_0_cpu, quantize_kv_q8_0_cpu
from engine.sampler import penalize_like_cpu, sample_like_cpu


def test_t975_3_unified_python_reference_calculations() -> None:
    rng = np.random.default_rng(7)
    vec = rng.standard_normal(128).astype(np.float32)

    q, sc = quantize_kv_q8_0_cpu(vec)
    rec = dequantize_kv_q8_0_cpu(q, sc)
    assert verify_layer_output(rec, vec, tolerance=0.05)["ok"] is True
    assert verify_float16_roundtrip(vec, tolerance=0.01)["ok"] is True
    assert verify_ternary_packing([-1, 0, 1, 0, -1, 1, 1, -1])["ok"] is True

    logits = np.array([0.2, 1.5, 4.2, 3.8, -2.0], dtype=np.float32)
    pen = logits.copy()
    penalize_like_cpu(pen, [2], penalty=1.5, presence=0.5, written=1)
    assert sample_like_cpu(pen, temperature=0.0, topp=1.0, random_value=0.0) == 3
    assert verify_sampler_step(logits, gpu_token=2, history=[], temperature=0.0, topp=0.9, random_value=0.1)["ok"] is True

    assert nope_temperature_scale(8192) > 1.0
    assert estimate_rwkv7_memory(layers=12, heads=8, head_dim=64, dim=512, seq_len=4096)["savings_bytes"] > 0
    assert plan_mla_cache(layers=12, seq_len=2048, kv_lora_rank=256, qk_rope_head_dim=64)["row_dim"] == 320
    assert float(np.sum(np.exp(logits - np.max(logits)))) > 1.0
