from __future__ import annotations

import numpy as np
from engine.cpu_ffn_plan import plan_cpu_ffn_offload


def _rms_norm(x: np.ndarray, w: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    inv = np.float32(1.0 / np.sqrt(float(np.mean(x * x)) + eps))
    return (x * inv * w).astype(np.float32)


def _silu(x: np.ndarray) -> np.ndarray:
    return (x / (1.0 + np.exp(-x))).astype(np.float32)


def _forward_hybrid(
    x0: np.ndarray,
    layers: list[dict[str, np.ndarray]],
    final_norm: np.ndarray,
    lm_head: np.ndarray,
    cpu_ffn_layers: set[int],
) -> tuple[np.ndarray, list[str]]:
    x = x0.astype(np.float32, copy=True)
    trace: list[str] = []
    for idx, layer in enumerate(layers):
        # Attention (always on WebGPU in hybrid mode)
        h_att = _rms_norm(x, layer["att_norm"])
        q = layer["wq"] @ h_att
        k = layer["wk"] @ h_att
        v = layer["wv"] @ h_att
        gate = np.float32(1.0 / (1.0 + np.exp(-float(np.dot(q, k)) / np.sqrt(x.shape[0]))))
        x = (x + (layer["wo"] @ (v * gate))).astype(np.float32)

        # FFN (WebGPU or Wasm64 CPU/RAM)
        if idx in cpu_ffn_layers:
            trace.append(f"cpu-ffn:{idx}")
            host_x = x.copy()
            h_ffn = _rms_norm(host_x, layer["ffn_norm"])
            act = _silu(layer["w1"] @ h_ffn) * (layer["w3"] @ h_ffn)
            x = (host_x + (layer["w2"] @ act)).astype(np.float32)
        else:
            trace.append(f"gpu-ffn:{idx}")
            h_ffn = _rms_norm(x, layer["ffn_norm"])
            act = _silu(layer["w1"] @ h_ffn) * (layer["w3"] @ h_ffn)
            x = (x + (layer["w2"] @ act)).astype(np.float32)

    logits = (lm_head @ _rms_norm(x, final_norm)).astype(np.float32)
    return logits, trace


def test_hybrid_ffn_logits_parity_and_vram_savings() -> None:
    rng = np.random.default_rng(3175)
    dim, hidden, vocab, num_layers = 16, 48, 32, 4
    layers = [
        {
            "att_norm": rng.uniform(0.8, 1.2, size=(dim,)).astype(np.float32),
            "wq": rng.normal(0.0, 0.1, size=(dim, dim)).astype(np.float32),
            "wk": rng.normal(0.0, 0.1, size=(dim, dim)).astype(np.float32),
            "wv": rng.normal(0.0, 0.1, size=(dim, dim)).astype(np.float32),
            "wo": rng.normal(0.0, 0.1, size=(dim, dim)).astype(np.float32),
            "ffn_norm": rng.uniform(0.8, 1.2, size=(dim,)).astype(np.float32),
            "w1": rng.normal(0.0, 0.1, size=(hidden, dim)).astype(np.float32),
            "w2": rng.normal(0.0, 0.1, size=(dim, hidden)).astype(np.float32),
            "w3": rng.normal(0.0, 0.1, size=(hidden, dim)).astype(np.float32),
        }
        for _ in range(num_layers)
    ]
    x0 = rng.normal(0.0, 0.5, size=(dim,)).astype(np.float32)
    final_norm = np.ones((dim,), dtype=np.float32)
    lm_head = rng.normal(0.0, 0.1, size=(vocab, dim)).astype(np.float32)

    all_gpu, t_gpu = _forward_hybrid(x0, layers, final_norm, lm_head, set())
    all_cpu, t_cpu = _forward_hybrid(x0, layers, final_norm, lm_head, {0, 1, 2, 3})
    hybrid_tail, t_tail = _forward_hybrid(x0, layers, final_norm, lm_head, {2, 3})
    hybrid_alt, t_alt = _forward_hybrid(x0, layers, final_norm, lm_head, {1, 3})

    assert float(np.max(np.abs(all_gpu - all_cpu))) == 0.0
    assert float(np.max(np.abs(all_gpu - hybrid_tail))) == 0.0
    assert float(np.max(np.abs(all_gpu - hybrid_alt))) == 0.0
    assert t_gpu == ["gpu-ffn:0", "gpu-ffn:1", "gpu-ffn:2", "gpu-ffn:3"]
    assert t_cpu == ["cpu-ffn:0", "cpu-ffn:1", "cpu-ffn:2", "cpu-ffn:3"]
    assert t_tail == ["gpu-ffn:0", "gpu-ffn:1", "cpu-ffn:2", "cpu-ffn:3"]
    assert t_alt == ["gpu-ffn:0", "cpu-ffn:1", "gpu-ffn:2", "cpu-ffn:3"]

    # Verify VRAM reduction on 8 GiB budget
    gib = 1024**3
    ffn_per_layer = [int(0.22 * gib)] * 48
    plan_8g = plan_cpu_ffn_offload(
        total_layers=48,
        ffn_bytes_per_layer=ffn_per_layer,
        total_gpu_bytes=int(7.4 * gib) + sum(ffn_per_layer),
        vram_budget_bytes=8 * gib,
        cpu_ffn_layers="auto",
    )
    assert plan_8g["fits_vram"]
    assert plan_8g["cpu_ffn_count"] >= 45
    assert plan_8g["gpu_vram_bytes"] <= 8 * gib
    assert plan_8g["recommended_ram_gb"] == 32
