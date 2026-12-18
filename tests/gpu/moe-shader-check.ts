// tests/gpu/moe-shader-check.ts (T836.4.1, T836.4.2):
// Verifies Sparse MoE WGSL shaders, uniform builders, CPU reference parity, and gpu/moe.ts dispatch passes.
import assert from "node:assert/strict";
import { MOE_EXPERT_DOWN_ACCUM, MOE_ROUTER_TOPK, moeDownParams, moeExpertGateUpShader, moeExpertParams, moeRouteLikeCpu, moeRouterParams } from "../../src/runtime/shaders.ts";
import { moeBufferBytes, moePasses, prepareMoe } from "../../src/runtime/gpu/moe.ts";
import type { Model } from "../../src/runtime/gpu/device.ts";

// 1. WGSL strings contain expected entry points and bindings
assert.ok(MOE_ROUTER_TOPK.includes("@compute @workgroup_size(64)"));
assert.ok(MOE_ROUTER_TOPK.includes("fn main("));
assert.ok(MOE_EXPERT_DOWN_ACCUM.includes("fn main("));
for (const act of ["silu", "gelu", "relu2", "gpt_oss_swiglu"] as const) {
  const code = moeExpertGateUpShader({ activation: act });
  assert.ok(code.includes("@compute @workgroup_size(64)"), `gateUp(${act}) missing workgroup_size`);
  assert.ok(!code.includes("undefined"), `gateUp(${act}) leaked undefined`);
}

// 2. Uniform buffer builders produce 32-byte aligned Uint32Array(8)
assert.equal(moeRouterParams(64, 8, 2, true, 0, 64, 1).byteLength, 32);
assert.equal(moeExpertParams(64, 128, 8, 2, 65536, 64, 1, 0).byteLength, 48);
assert.equal(moeDownParams(64, 128, 8, 2, 64, true, 1, 0).byteLength, 48);

// 3. CPU reference router matches softmax + Top-K + norm_topk
const { indices, weights } = moeRouteLikeCpu(new Float32Array([0.1, 2.0, -1.0, 2.0, 0.5]), 2, true);
assert.deepEqual(Array.from(indices), [1, 3]); // deterministic lower-index tie-break
assert.ok(Math.abs(weights[0] - 0.5) < 1e-6 && Math.abs(weights[1] - 0.5) < 1e-6);

// 4. Buffer sizing + prepareMoe + moePasses against mock GPUDevice
const moe = { experts: 8, top_k: 2, shared: 1, expert_dim: 128, shared_dim: 128, norm_topk: true };
assert.ok(moeBufferBytes(moe, 64, 4) > 0);

const createdBuffers: number[] = [];
const createdShaders: string[] = [];
const mockBuf = () => ({ destroy() {} }) as unknown as GPUBuffer;
const mockPipe = () => ({ getBindGroupLayout: () => ({}) }) as unknown as GPUComputePipeline;
const mockModel = {
  device: {
    createBuffer: ({ size }: { size: number }) => {
      createdBuffers.push(size);
      return mockBuf();
    },
    createShaderModule: ({ code }: { code: string }) => {
      createdShaders.push(code);
      return {};
    },
    createComputePipelineAsync: async () => mockPipe(),
    createBindGroup: () => ({}),
    queue: { writeBuffer() {} },
  },
  owned: [] as GPUBuffer[],
  plan: { dim: 64, batch: 4, activation: "silu" as const },
} as unknown as Model;

const state = await prepareMoe(mockModel, moe, 4);
assert.equal(createdShaders.length, 5); // 3 routed + 2 shared-expert pipelines (moe.shared === 1)
assert.equal(createdBuffers.length, 6); // 5 routed + sharedHidden scratch buffer

const passes = moePasses(mockModel, state, {
  layer: 1,
  tokens: 3,
  xBuf: mockBuf(),
  routerBuf: mockBuf(),
  w1Buf: mockBuf(),
  w2Buf: mockBuf(),
  w3Buf: mockBuf(),
  outBuf: mockBuf(),
  addResidual: true,
});
assert.equal(passes.length, 3);
assert.equal(passes[0][2], 3); // router: tokens workgroups
assert.equal(passes[1][2], Math.ceil(128 / 64)); // gateUp: ceil(expert_dim / 64)
assert.equal(passes[1][3], 3 * 2); // gateUp: tokens * top_k
assert.equal(passes[2][2], Math.ceil(64 / 64)); // downAccum: ceil(dim / 64)
assert.equal(passes[2][3], 3); // downAccum: tokens

console.log("moe-shader-check: ok (3 WGSL kernels, uniform builders, router parity, prepareMoe + moePasses)");
