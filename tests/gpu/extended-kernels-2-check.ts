// tests/gpu/extended-kernels-2-check.ts (T3088):
// Verifies WGSL source contracts, metadata, uniform packers, and numerical parity
// between src/runtime/shaders/extended-kernels-2.ts and src/python/engine/gpu_extended_shaders.py.
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import {
  EXTENDED_KERNELS_2_BY_NAME,
  EXTENDED_KERNELS_2_SPECS,
  bidirectionalAttnMaskParams,
  bidirectionalAttnMaskWgsl,
  dispatchGroupsFor,
  extendedKernels2RegistryJson,
  mlaCompressedKvProjParams,
  mlaCompressedKvProjWgsl,
  moeSigmoidGroupTopkParams,
  moeSigmoidGroupTopkWgsl,
  refBidirectionalAttnMask,
  refMlaCompressedKvProj,
  refMoeSigmoidGroupTopk,
  refVitPatchEmbedProj,
  vitPatchEmbedProjParams,
  vitPatchEmbedProjWgsl,
} from "../../src/runtime/shaders/extended-kernels-2.ts";

interface PythonParityPayload {
  registry: Array<{
    name: string;
    family: string;
    entryPoint: string;
    workgroupSize: number[];
    layoutSignature: string;
    fallbackStatus: string;
    description: string;
    bindings: Array<{ binding: number; bufferType: string }>;
  }>;
  wgsl: Record<string, string>;
  mla: {
    x: number[];
    w_dkv: number[];
    w_kr: number[];
    dim: number;
    kv_lora_rank: number;
    qk_rope_head_dim: number;
    c_kv: number[];
    k_rope: number[];
  };
  moe_multi: {
    logits: number[];
    bias: number[];
    n_groups: number;
    topk_groups: number;
    top_k: number;
    routed_scaling: number;
    indices: number[];
    weights: number[];
  };
  moe_single_group: {
    logits: number[];
    bias: number[];
    n_groups: number;
    topk_groups: number;
    top_k: number;
    routed_scaling: number;
    indices: number[];
    weights: number[];
  };
  moe_tie: {
    logits: number[];
    bias: number[];
    n_groups: number;
    topk_groups: number;
    top_k: number;
    routed_scaling: number;
    indices: number[];
    weights: number[];
  };
  attn_mask: {
    scores: number[];
    padding_mask: number[];
    n_heads: number;
    seq_len: number;
    mask_value: number;
    out: number[];
  };
  vit_bias: {
    patches: number[];
    weight: number[];
    bias: number[];
    num_patches: number;
    patch_dim: number;
    hidden_dim: number;
    out: number[];
  };
  vit_no_bias: {
    patches: number[];
    weight: number[];
    num_patches: number;
    patch_dim: number;
    hidden_dim: number;
    out: number[];
  };
}

function assertCloseArray(actual: ArrayLike<number>, expected: ArrayLike<number>, label: string, atol = 1e-5): void {
  assert.equal(actual.length, expected.length, `${label}: length mismatch (${actual.length} vs ${expected.length})`);
  for (let i = 0; i < expected.length; i++) {
    const diff = Math.abs(actual[i] - expected[i]);
    assert.ok(
      diff <= atol,
      `${label}[${i}]: expected ${expected[i]}, got ${actual[i]} (diff=${diff} > atol=${atol})`,
    );
  }
}

const pythonScript = `
import json, sys
import numpy as np
sys.path.insert(0, "scripts")
from build_wgsl import minify_wgsl
from engine.gpu_extended_shaders import (
    EXTENDED_SHADERS_BY_NAME,
    extended_shader_registry_json,
    ref_bidirectional_attn_mask,
    ref_mla_compressed_kv_proj,
    ref_moe_sigmoid_group_topk,
    ref_vit_patch_embed_proj,
    validate_wgsl_structure,
)

targets = [
    "mla_compressed_kv_proj",
    "moe_sigmoid_group_topk",
    "bidirectional_attn_mask",
    "vit_patch_embed_proj",
]

for name in targets:
    spec = EXTENDED_SHADERS_BY_NAME[name]
    validate_wgsl_structure(spec.wgsl, expected_entry_point=spec.entry_point)

rng = np.random.default_rng(3088)

# 1. MLA compressed KV projection
dim, kv_lora_rank, qk_rope_head_dim = 17, 6, 4
x = rng.normal(size=(dim,)).astype(np.float32)
w_dkv = rng.normal(size=(kv_lora_rank, dim)).astype(np.float32)
w_kr = rng.normal(size=(qk_rope_head_dim, dim)).astype(np.float32)
c_kv, k_rope = ref_mla_compressed_kv_proj(x, w_dkv, w_kr)

# 2. MoE sigmoid group top-k (group_size > 1)
logits_m = rng.normal(size=(16,)).astype(np.float32)
bias_m = rng.normal(scale=0.3, size=(16,)).astype(np.float32)
idx_m, wt_m = ref_moe_sigmoid_group_topk(
    logits_m, bias_m, n_groups=4, topk_groups=2, top_k=4, routed_scaling=2.5
)

# 3. MoE sigmoid group top-k (group_size == 1)
logits_s = rng.normal(size=(6,)).astype(np.float32)
bias_s = rng.normal(scale=0.2, size=(6,)).astype(np.float32)
idx_s, wt_s = ref_moe_sigmoid_group_topk(
    logits_s, bias_s, n_groups=6, topk_groups=3, top_k=2, routed_scaling=1.5
)

# 4. MoE deterministic tie-breaking
logits_t = np.zeros(8, dtype=np.float32)
bias_t = np.zeros(8, dtype=np.float32)
idx_t, wt_t = ref_moe_sigmoid_group_topk(
    logits_t, bias_t, n_groups=4, topk_groups=2, top_k=3, routed_scaling=1.0
)

# 5. Bidirectional attention mask
n_heads, seq_len, mask_value = 3, 5, -1e9
scores = rng.normal(size=(n_heads, seq_len, seq_len)).astype(np.float32)
padding_mask = np.array([1, 1, 0, 1, 0], dtype=np.uint32)
masked = ref_bidirectional_attn_mask(scores, padding_mask, mask_value=mask_value)

# 6. ViT patch embedding projection (with & without bias)
num_patches, patch_dim, hidden_dim = 5, 12, 7
patches = rng.normal(size=(num_patches, patch_dim)).astype(np.float32)
vit_w = rng.normal(size=(hidden_dim, patch_dim)).astype(np.float32)
vit_b = rng.normal(size=(hidden_dim,)).astype(np.float32)
vit_out_b = ref_vit_patch_embed_proj(patches, vit_w, vit_b)
vit_out_nb = ref_vit_patch_embed_proj(patches, vit_w, None)

payload = {
    "registry": [r for r in extended_shader_registry_json() if r["name"] in targets],
    "wgsl": {name: minify_wgsl(EXTENDED_SHADERS_BY_NAME[name].wgsl) for name in targets},
    "mla": {
        "x": x.tolist(),
        "w_dkv": w_dkv.reshape(-1).tolist(),
        "w_kr": w_kr.reshape(-1).tolist(),
        "dim": dim,
        "kv_lora_rank": kv_lora_rank,
        "qk_rope_head_dim": qk_rope_head_dim,
        "c_kv": c_kv.tolist(),
        "k_rope": k_rope.tolist(),
    },
    "moe_multi": {
        "logits": logits_m.tolist(),
        "bias": bias_m.tolist(),
        "n_groups": 4,
        "topk_groups": 2,
        "top_k": 4,
        "routed_scaling": 2.5,
        "indices": idx_m.tolist(),
        "weights": wt_m.tolist(),
    },
    "moe_single_group": {
        "logits": logits_s.tolist(),
        "bias": bias_s.tolist(),
        "n_groups": 6,
        "topk_groups": 3,
        "top_k": 2,
        "routed_scaling": 1.5,
        "indices": idx_s.tolist(),
        "weights": wt_s.tolist(),
    },
    "moe_tie": {
        "logits": logits_t.tolist(),
        "bias": bias_t.tolist(),
        "n_groups": 4,
        "topk_groups": 2,
        "top_k": 3,
        "routed_scaling": 1.0,
        "indices": idx_t.tolist(),
        "weights": wt_t.tolist(),
    },
    "attn_mask": {
        "scores": scores.reshape(-1).tolist(),
        "padding_mask": padding_mask.tolist(),
        "n_heads": n_heads,
        "seq_len": seq_len,
        "mask_value": mask_value,
        "out": masked.reshape(-1).tolist(),
    },
    "vit_bias": {
        "patches": patches.reshape(-1).tolist(),
        "weight": vit_w.reshape(-1).tolist(),
        "bias": vit_b.tolist(),
        "num_patches": num_patches,
        "patch_dim": patch_dim,
        "hidden_dim": hidden_dim,
        "out": vit_out_b.reshape(-1).tolist(),
    },
    "vit_no_bias": {
        "patches": patches.reshape(-1).tolist(),
        "weight": vit_w.reshape(-1).tolist(),
        "num_patches": num_patches,
        "patch_dim": patch_dim,
        "hidden_dim": hidden_dim,
        "out": vit_out_nb.reshape(-1).tolist(),
    },
}
print(json.dumps(payload))
`;

const raw = execFileSync("python3", ["-c", pythonScript], {
  env: { ...process.env, PYTHONPATH: "src/python" },
  encoding: "utf8",
  maxBuffer: 8 * 1024 * 1024,
});
const py = JSON.parse(raw) as PythonParityPayload;

// 1. Metadata & WGSL byte-for-byte parity
assert.equal(EXTENDED_KERNELS_2_SPECS.length, 4);
assert.deepEqual(extendedKernels2RegistryJson(), py.registry);
assert.equal(mlaCompressedKvProjWgsl(), py.wgsl.mla_compressed_kv_proj);
assert.equal(moeSigmoidGroupTopkWgsl(), py.wgsl.moe_sigmoid_group_topk);
assert.equal(bidirectionalAttnMaskWgsl(), py.wgsl.bidirectional_attn_mask);
assert.equal(vitPatchEmbedProjWgsl(), py.wgsl.vit_patch_embed_proj);

for (const name of [
  "mla_compressed_kv_proj",
  "moe_sigmoid_group_topk",
  "bidirectional_attn_mask",
  "vit_patch_embed_proj",
] as const) {
  const spec = EXTENDED_KERNELS_2_BY_NAME[name];
  assert.equal(spec.wgsl, py.wgsl[name], `${name} WGSL mismatch`);
  assert.ok(spec.wgsl.includes("@compute"), `${name} must define @compute`);
  assert.ok(spec.wgsl.includes(`fn ${spec.entryPoint}(`), `${name} must define entry point ${spec.entryPoint}`);
}

// 2. Dispatch groups & uniform parameter packers
assert.deepEqual([...dispatchGroupsFor(EXTENDED_KERNELS_2_BY_NAME.mla_compressed_kv_proj, 65)], [2, 1, 1]);
assert.deepEqual([...dispatchGroupsFor(EXTENDED_KERNELS_2_BY_NAME.moe_sigmoid_group_topk, 1)], [1, 1, 1]);
assert.deepEqual([...dispatchGroupsFor(EXTENDED_KERNELS_2_BY_NAME.bidirectional_attn_mask, 128)], [2, 1, 1]);
assert.deepEqual([...dispatchGroupsFor(EXTENDED_KERNELS_2_BY_NAME.vit_patch_embed_proj, 129)], [3, 1, 1]);

assert.deepEqual([...mlaCompressedKvProjParams(512, 64, 32)], [512, 64, 32, 0]);

const moeBuf = moeSigmoidGroupTopkParams(256, 8, 4, 8, 2.5);
assert.equal(moeBuf.byteLength, 32);
const moeView = new DataView(moeBuf.buffer);
assert.equal(moeView.getUint32(0, true), 256);
assert.equal(moeView.getUint32(4, true), 8);
assert.equal(moeView.getUint32(8, true), 4);
assert.equal(moeView.getUint32(12, true), 8);
assert.equal(moeView.getFloat32(16, true), 2.5);
assert.equal(moeView.getUint32(20, true), 0);

const maskBuf = bidirectionalAttnMaskParams(4, 16, -1e9);
assert.equal(maskBuf.byteLength, 16);
const maskView = new DataView(maskBuf.buffer);
assert.equal(maskView.getUint32(0, true), 4);
assert.equal(maskView.getUint32(4, true), 16);
assert.equal(maskView.getFloat32(8, true), Math.fround(-1e9));
assert.equal(maskView.getUint32(12, true), 0);

assert.deepEqual([...vitPatchEmbedProjParams(196, 768, 1024, true)], [196, 768, 1024, 1]);
assert.deepEqual([...vitPatchEmbedProjParams(196, 768, 1024, false)], [196, 768, 1024, 0]);

// Validation guards
assert.throws(() => mlaCompressedKvProjParams(0, 4, 4));
assert.throws(() => moeSigmoidGroupTopkParams(8, 3, 2, 2));
assert.throws(() => moeSigmoidGroupTopkParams(8, 4, 1, 3));
assert.throws(() => bidirectionalAttnMaskParams(1, 0));
assert.throws(() => vitPatchEmbedProjParams(0, 4, 4, false));

// 3. Numerical parity
const mlaActual = refMlaCompressedKvProj(
  new Float32Array(py.mla.x),
  new Float32Array(py.mla.w_dkv),
  new Float32Array(py.mla.w_kr),
  py.mla.dim,
  py.mla.kv_lora_rank,
  py.mla.qk_rope_head_dim,
);
assertCloseArray(mlaActual.cKv, py.mla.c_kv, "mla.cKv");
assertCloseArray(mlaActual.kRope, py.mla.k_rope, "mla.kRope");

for (const [label, data] of [
  ["moe_multi", py.moe_multi],
  ["moe_single_group", py.moe_single_group],
  ["moe_tie", py.moe_tie],
] as const) {
  const res = refMoeSigmoidGroupTopk(new Float32Array(data.logits), new Float32Array(data.bias), {
    nGroups: data.n_groups,
    topkGroups: data.topk_groups,
    topK: data.top_k,
    routedScaling: data.routed_scaling,
  });
  assert.deepEqual([...res.indices], data.indices, `${label}.indices mismatch`);
  assertCloseArray(res.weights, data.weights, `${label}.weights`);
}

const maskActual = refBidirectionalAttnMask(
  new Float32Array(py.attn_mask.scores),
  new Uint32Array(py.attn_mask.padding_mask),
  py.attn_mask.n_heads,
  py.attn_mask.seq_len,
  py.attn_mask.mask_value,
);
assertCloseArray(maskActual, py.attn_mask.out, "attn_mask.out", 0);

const vitBiasActual = refVitPatchEmbedProj(
  new Float32Array(py.vit_bias.patches),
  new Float32Array(py.vit_bias.weight),
  py.vit_bias.num_patches,
  py.vit_bias.patch_dim,
  py.vit_bias.hidden_dim,
  new Float32Array(py.vit_bias.bias),
);
assertCloseArray(vitBiasActual, py.vit_bias.out, "vit_bias.out");

const vitNoBiasActual = refVitPatchEmbedProj(
  new Float32Array(py.vit_no_bias.patches),
  new Float32Array(py.vit_no_bias.weight),
  py.vit_no_bias.num_patches,
  py.vit_no_bias.patch_dim,
  py.vit_no_bias.hidden_dim,
);
assertCloseArray(vitNoBiasActual, py.vit_no_bias.out, "vit_no_bias.out");

console.log("extended-kernels-2-check: ok (4 WGSL shaders, metadata, packers, parity vs Python)");
