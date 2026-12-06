"""T845.4.3: End-to-end synthetic Amazon Ergo integration test (MXFP4 + Local/Global NoPE + Sigmoid MoE + Per-Dim Gate)."""

import json
import subprocess
import sys

import numpy as np
from convert.families import FAMILIES, GGUF
from convert.families.ergo import ergo_moe_from_config, ergo_options
from convert.mxfp4 import pack_mxfp4_interleaved
from convert.readers import SOURCES
from engine.ergo_ops import ergo_double_norm_sublayer, ergo_moe_layer


def test_ergo_family_registered_and_options():
    assert "ergo" in FAMILIES
    assert "ergo" in GGUF
    assert GGUF["ergo"][0] == "ergo"

    cfg = {
        "model_type": "ergo",
        "num_hidden_layers": 8,
        "global_attention_interval": 4,
        "sliding_window": 512,
        "num_experts": 16,
        "num_experts_per_tok": 4,
        "moe_intermediate_size": 64,
        "shared_expert_intermediate_size": 64,
        "routed_scaling_factor": 2.0,
    }
    opts = ergo_options(cfg)
    assert opts["unturned"] == [3, 7]
    assert opts["local"] == {"layers": [0, 1, 2, 4, 5, 6], "window": 512}
    moe = ergo_moe_from_config(cfg)
    assert moe is not None
    assert moe["router"] == "sigmoid"
    assert moe["routed_scaling_factor"] == 2.0
    assert moe["expert_norm"] is True
    assert moe["dense_layers"] == [0]


def test_ergo_e2e_mxfp4_to_numpy_and_cpu_parity():
    """End-to-end 2-layer synthetic Ergo pass: layer 0 Dense MLP, layer 1 MXFP4 Sigmoid MoE + Per-Dim Residual Gate."""
    rng = np.random.default_rng(2026)
    dim, e_dim, n_exp, top_k = 32, 32, 4, 2

    # Pack layer 1 expert weights as MXFP4 and decode via SOURCES["MXFP4"]
    w1_raw = pack_mxfp4_interleaved((rng.standard_normal((n_exp, e_dim, dim), dtype=np.float32) * 0.1).astype(np.float32))
    w2_raw = pack_mxfp4_interleaved((rng.standard_normal((n_exp, dim, e_dim), dtype=np.float32) * 0.1).astype(np.float32))
    w3_raw = pack_mxfp4_interleaved((rng.standard_normal((n_exp, e_dim, dim), dtype=np.float32) * 0.1).astype(np.float32))
    w1 = SOURCES["MXFP4"].read(w1_raw).reshape(n_exp, e_dim, dim)
    w2 = SOURCES["MXFP4"].read(w2_raw).reshape(n_exp, dim, e_dim)
    w3 = SOURCES["MXFP4"].read(w3_raw).reshape(n_exp, e_dim, dim)

    x0 = rng.standard_normal((dim,), dtype=np.float32)
    dense_w = (rng.standard_normal((dim, dim), dtype=np.float32) * 0.1).astype(np.float32)
    router_w = (rng.standard_normal((n_exp, dim), dtype=np.float32) * 0.2).astype(np.float32)
    router_bias = np.array([0.0, 0.3, -0.1, 0.5], dtype=np.float32)
    enorms = np.ones((n_exp, dim), dtype=np.float32)
    n_in = np.ones((dim,), dtype=np.float32)
    n_out = np.ones((dim,), dtype=np.float32)
    gate = np.full((dim,), 0.25, dtype=np.float32)

    # Layer 0 (Dense MLP) + double RMSNorm + per-dim residual gate
    h1 = ergo_double_norm_sublayer(
        x0,
        lambda v: ergo_moe_layer(v, layer_idx=0, dense_layers=[0], dense_mlp=lambda u: dense_w @ u),
        n_in,
        n_out,
        gate,
    )
    # Layer 1 (MXFP4 Sigmoid MoE + per-expert RMSNorm) + double RMSNorm + per-dim residual gate
    h2 = ergo_double_norm_sublayer(
        h1,
        lambda v: ergo_moe_layer(
            v,
            layer_idx=1,
            dense_layers=[0],
            router_w=router_w,
            router_bias=router_bias,
            expert_w1=w1,
            expert_w2=w2,
            expert_w3=w3,
            expert_norms=enorms,
            top_k=top_k,
            router="sigmoid",
            norm_topk=True,
            scaling_factor=2.0,
        ),
        n_in,
        n_out,
        gate,
    )
    assert h2.shape == (dim,)
    assert np.all(np.isfinite(h2))

    # Cross-check layer 1 against TypeScript CPU ergoMoeLayerCpu + ergoPerDimResidualAddCpu
    payload = json.dumps({
        "dim": dim, "e_dim": e_dim, "n_exp": n_exp, "top_k": top_k,
        "h1": h1.tolist(), "h2": h2.tolist(),
        "router_w": router_w.reshape(-1).tolist(), "router_bias": router_bias.tolist(),
        "w1": w1.reshape(-1).tolist(), "w2": w2.reshape(-1).tolist(), "w3": w3.reshape(-1).tolist(),
        "enorms": enorms.reshape(-1).tolist(), "n_in": n_in.tolist(), "n_out": n_out.tolist(), "gate": gate.tolist(),
    })
    node_code = """
import { ergoMoeLayerCpu, ergoPerDimResidualAddCpu } from "./src/runtime/forward/ergo.ts";
const ref = JSON.parse(process.argv[1]);
const h1 = new Float32Array(ref.h1);
// pre-RMSNorm (n_in = 1)
let ss = 0;
for (let i = 0; i < ref.dim; i++) ss += h1[i] * h1[i];
const inv = 1 / Math.sqrt(ss / ref.dim + 1e-6);
const xIn = new Float32Array(ref.dim);
for (let i = 0; i < ref.dim; i++) xIn[i] = h1[i] * inv * ref.n_in[i];
const sub = ergoMoeLayerCpu({
  x: xIn, layerIdx: 1, dim: ref.dim, expertDim: ref.e_dim, experts: ref.n_exp, topK: ref.top_k,
  denseLayers: [0], routerW: new Float32Array(ref.router_w), routerBias: new Float32Array(ref.router_bias),
  expertW1: new Float32Array(ref.w1), expertW2: new Float32Array(ref.w2), expertW3: new Float32Array(ref.w3),
  expertNorms: new Float32Array(ref.enorms), router: "sigmoid", normTopK: true, scalingFactor: 2.0,
});
const got = ergoPerDimResidualAddCpu(h1, sub, new Float32Array(ref.n_out), new Float32Array(ref.gate), 1e-6, true);
let maxDiff = 0;
for (let i = 0; i < ref.dim; i++) maxDiff = Math.max(maxDiff, Math.abs(got[i] - ref.h2[i]));
if (!(maxDiff < 1e-5)) { console.error("maxDiff=", maxDiff); process.exit(1); }
"""
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", node_code, payload],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Node parity failed: {proc.stderr or proc.stdout} (python={sys.executable})"
