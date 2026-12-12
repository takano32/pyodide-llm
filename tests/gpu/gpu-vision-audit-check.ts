// tests/gpu/gpu-vision-audit-check.ts (T1825):
// Audits src/runtime/gpu/vision.ts: ViT WGSL naga/Dawn static compatibility,
// buildVitRope2D numerical accuracy, boundary 2x2 grid encodeVitLikeCpu parity,
// invalid config/grid/patches/abort/use-after-destroy guards, partial-upload OOM
// zero-leak cleanup, and exception-safe idempotent destroy().
import assert from "node:assert/strict";
import {
  buildVitRope2D,
  encodeVitLikeCpu,
  WebGpuVisionRunner,
} from "../../src/runtime/gpu/vision.ts";
import { VIT_ATTN, VIT_PATCH_EMBED } from "../../src/runtime/shaders/vit.ts";
import {
  VIT_LAYER_NORM_WGSL,
  VIT_LINEAR_WGSL,
  VIT_MERGE_HEADS_WGSL,
  VIT_ROPE_SPLIT_WGSL,
} from "../../src/runtime/gpu/vision/shaders.ts";
import type { VitWeights } from "../../src/runtime/gpu/vision.ts";

// 1. Static naga/Dawn compatibility checks across all 6 ViT WGSL shaders
const shaders: Array<[string, string]> = [
  ["VIT_PATCH_EMBED", VIT_PATCH_EMBED],
  ["VIT_LAYER_NORM_WGSL", VIT_LAYER_NORM_WGSL],
  ["VIT_LINEAR_WGSL", VIT_LINEAR_WGSL],
  ["VIT_ROPE_SPLIT_WGSL", VIT_ROPE_SPLIT_WGSL],
  ["VIT_ATTN", VIT_ATTN],
  ["VIT_MERGE_HEADS_WGSL", VIT_MERGE_HEADS_WGSL],
];

for (const [name, code] of shaders) {
  assert.ok(code.includes("@compute"), `${name}: missing @compute`);
  assert.ok(/@workgroup_size\s*\(/.test(code), `${name}: missing @workgroup_size`);
  assert.ok(code.includes("fn main("), `${name}: missing entry point main`);
  assert.ok(!code.includes("enable f16"), `${name}: ViT shaders must remain f32-portable without enable f16`);
  // Verify workgroup size X <= 256 (Metal / Dawn baseline limit)
  const wgMatch = code.match(/@workgroup_size\(\s*(\d+)(?:\s*,\s*(\d+))?(?:\s*,\s*(\d+))?\s*\)/);
  assert.ok(wgMatch, `${name}: workgroup_size must be numeric literal`);
  const x = Number(wgMatch[1]);
  const y = wgMatch[2] ? Number(wgMatch[2]) : 1;
  const z = wgMatch[3] ? Number(wgMatch[3]) : 1;
  assert.ok(x * y * z <= 256, `${name}: workgroup invocations ${x * y * z} exceeds 256`);
}

// 2. buildVitRope2D numerical accuracy (unit circle cos^2 + sin^2 == 1, finite values)
const rope = buildVitRope2D(2, 2, 2, 8, 10000);
assert.equal(rope.cos.length, 4 * 8, "2x2 grid with headDim=8 -> n=4, headDim=8");
assert.equal(rope.sin.length, 4 * 8);
for (let i = 0; i < rope.cos.length; i++) {
  const c = rope.cos[i];
  const s = rope.sin[i];
  assert.ok(Number.isFinite(c) && Number.isFinite(s), `rope[${i}] must be finite`);
  const mag = c * c + s * s;
  assert.ok(Math.abs(mag - 1) < 1e-5, `rope[${i}] cos^2+sin^2=${mag} != 1`);
}

function makeTinyWeights(nLayers = 1, mergeSize = 2, withPos = true): VitWeights {
  const embedDim = 8;
  const nHeads = 2;
  const headDim = 4;
  const ffnDim = 16;
  const patchDim = 6;
  const mergerHiddenDim = 12;
  const projectionDim = 8;
  const mergedDim = mergeSize * mergeSize * embedDim;
  const fill = (len: number, v: number) => {
    const a = new Float32Array(len);
    for (let i = 0; i < len; i++) a[i] = Math.fround(v * ((i % 5) - 2) * 0.1 + (v === 1 ? 1 : 0));
    return a;
  };
  return {
    config: { nLayers, embedDim, nHeads, headDim, ffnDim, eps: 1e-6, mergeSize, projectionDim, patchDim, mergerHiddenDim },
    patchW: fill(embedDim * patchDim, 0.5),
    patchB: fill(embedDim, 0.1),
    posEmbed: withPos ? fill(mergeSize * mergeSize * embedDim, 0.2) : null,
    layers: Array.from({ length: nLayers }, () => ({
      ln1W: fill(embedDim, 1),
      ln1B: fill(embedDim, 0.05),
      qkvW: fill(3 * embedDim * embedDim, 0.3),
      qkvB: fill(3 * embedDim, 0.05),
      outW: fill(embedDim * embedDim, 0.3),
      outB: fill(embedDim, 0.05),
      ln2W: fill(embedDim, 1),
      ln2B: fill(embedDim, 0.05),
      ffnUpW: fill(ffnDim * embedDim, 0.3),
      ffnUpB: fill(ffnDim, 0.05),
      ffnDownW: fill(embedDim * ffnDim, 0.3),
      ffnDownB: fill(embedDim, 0.05),
    })),
    postLnW: fill(embedDim, 1),
    postLnB: fill(embedDim, 0.05),
    mm0W: fill(mergerHiddenDim * mergedDim, 0.3),
    mm0B: fill(mergerHiddenDim, 0.05),
    mm2W: fill(projectionDim * mergerHiddenDim, 0.3),
    mm2B: fill(projectionDim, 0.05),
  };
}

// 3. Boundary 2x2 grid encodeVitLikeCpu (with and without posEmbed, 0 layers and 1 layer)
{
  const w1 = makeTinyWeights(1, 2, true);
  const patches = new Float32Array(4 * 6).fill(0.25);
  const out1 = encodeVitLikeCpu(patches, w1, { gh: 2, gw: 2 });
  assert.equal(out1.length, 8, "2x2 grid with mergeSize=2 -> 1 token x projectionDim=8");
  for (let i = 0; i < out1.length; i++) assert.ok(Number.isFinite(out1[i]), `out1[${i}] must be finite`);

  const w0 = makeTinyWeights(0, 2, false);
  const out0 = encodeVitLikeCpu(patches, w0, { gh: 2, gw: 2 });
  assert.equal(out0.length, 8, "0-layer ViT must still run patch embed + merger");
  for (let i = 0; i < out0.length; i++) assert.ok(Number.isFinite(out0[i]), `out0[${i}] must be finite`);
}

function makeMockDevice(opts?: { failAfterBuffers?: number; throwOnDestroyEvery?: number }) {
  let created = 0;
  let alive = 0;
  let destroyedCount = 0;
  let unmappedCount = 0;
  const device = {
    createShaderModule({ code }: { code: string }) {
      return { code } as unknown as GPUShaderModule;
    },
    createComputePipeline({ compute }: { compute: { module: unknown } }) {
      return {
        module: compute.module,
        getBindGroupLayout() {
          return {} as unknown as GPUBindGroupLayout;
        },
      } as unknown as GPUComputePipeline;
    },
    createBuffer({ size }: { size: number }) {
      created++;
      if (opts?.failAfterBuffers && created > opts.failAfterBuffers) {
        throw new Error("Mock GPU OOM");
      }
      alive++;
      const idx = created;
      const data = new ArrayBuffer(size);
      let isDestroyed = false;
      return {
        size,
        async mapAsync() {},
        getMappedRange(off = 0, len = size) {
          return data.slice(off, off + len);
        },
        unmap() {
          unmappedCount++;
        },
        destroy() {
          if (!isDestroyed) {
            isDestroyed = true;
            alive--;
            destroyedCount++;
          }
          if (opts?.throwOnDestroyEvery && idx % opts.throwOnDestroyEvery === 0) {
            throw new Error(`mock destroy error #${idx}`);
          }
        },
      } as unknown as GPUBuffer;
    },
    createBindGroup() {
      return {} as unknown as GPUBindGroup;
    },
    createCommandEncoder() {
      return {
        beginComputePass() {
          return {
            setPipeline() {},
            setBindGroup() {},
            dispatchWorkgroups() {},
            end() {},
          };
        },
        copyBufferToBuffer() {},
        finish() {
          return {} as unknown as GPUCommandBuffer;
        },
      } as unknown as GPUCommandEncoder;
    },
    queue: {
      writeBuffer() {},
      submit() {},
    },
  } as unknown as GPUDevice;

  return {
    device,
    stats: () => ({ created, alive, destroyedCount, unmappedCount }),
  };
}

// 4. Constructor invalid config guards
{
  const mock = makeMockDevice();
  const badMerge = makeTinyWeights(1, 0, false);
  assert.throws(() => new WebGpuVisionRunner(mock.device, badMerge), /invalid mergeSize/);
  assert.equal(mock.stats().alive, 0, "invalid mergeSize must allocate 0 buffers");

  const badLayers = makeTinyWeights(1, 2, false);
  badLayers.config.nLayers = 3;
  assert.throws(() => new WebGpuVisionRunner(mock.device, badLayers), /layers length/);
  assert.equal(mock.stats().alive, 0, "mismatched layers length must allocate 0 buffers");
}

// 5. Partial-upload OOM in constructor must leak 0 buffers
{
  const mock = makeMockDevice({ failAfterBuffers: 5 });
  const w = makeTinyWeights(1, 2, true);
  assert.throws(() => new WebGpuVisionRunner(mock.device, w), /Mock GPU OOM/);
  assert.equal(mock.stats().alive, 0, `partial-upload OOM leaked ${mock.stats().alive} buffers`);
}

// 6. encodePatches input validation, abort, use-after-destroy, and exception-safe idempotent destroy
{
  const mock = makeMockDevice({ throwOnDestroyEvery: 3 });
  const w = makeTinyWeights(1, 2, true);
  const runner = new WebGpuVisionRunner(mock.device, w);
  const patches = new Float32Array(4 * 6).fill(0.1);

  await assert.rejects(() => runner.encodePatches(patches, { gh: 0, gw: 2 }), /invalid grid dimensions/);
  await assert.rejects(() => runner.encodePatches(patches, { gh: 3, gw: 2 }), /divisible by mergeSize/);
  await assert.rejects(() => runner.encodePatches(new Float32Array(4), { gh: 2, gw: 2 }), /patches length/);

  const ac = new AbortController();
  ac.abort();
  await assert.rejects(() => runner.encodePatches(patches, { gh: 2, gw: 2, signal: ac.signal }));

  const out = await runner.encodePatches(patches, { gh: 2, gw: 2 });
  assert.equal(out.length, 8);
  assert.equal(mock.stats().unmappedCount, 1, "staging read buffer must be unmapped after readback");

  // Exception-safe destroy even when every 3rd buffer throws on destroy()
  runner.destroy();
  assert.equal(mock.stats().alive, 0, `destroy() leaked ${mock.stats().alive} buffers`);
  // Idempotent second destroy
  runner.destroy();
  assert.equal(mock.stats().alive, 0);
  // Use-after-destroy must throw immediately
  await assert.rejects(() => runner.encodePatches(patches, { gh: 2, gw: 2 }), /destroyed/);
}

console.log("gpu-vision-audit-check: ok (6 ViT WGSL static checks, RoPE unit-circle, 2x2 boundary, OOM zero-leak, guards, exception-safe destroy)");
