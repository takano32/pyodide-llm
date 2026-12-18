// tests/gpu/gpu-vision-runner-check.ts (T887.1):
// Verifies WebGpuVisionRunner pipeline dispatch order, per-layer progress, AbortSignal cancellation,
// GPU buffer cleanup, and 100% numeric parity (< 1e-5) of encodeVitLikeCpu vs Python engine/mmproj.py.
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { encodeVitLikeCpu, WebGpuVisionRunner } from "../../src/runtime/gpu/vision.ts";
import type { VitWeights } from "../../src/runtime/gpu/vision.ts";

function detRand(seed: number) {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return ((s / 0x100000000) - 0.5) * 0.4;
  };
}

function mkF32(len: number, rand: () => number, scale = 1.0): Float32Array {
  const out = new Float32Array(len);
  for (let i = 0; i < len; i++) out[i] = Math.fround(rand() * scale);
  return out;
}

const rand = detRand(8871);
const gh = 4;
const gw = 4;
const mergeSize = 2;
const n = gh * gw; // 16 patches -> 4 merged tokens
const patchDim = 12;
const embedDim = 16;
const nHeads = 2;
const headDim = 8;
const ffnDim = 32;
const nLayers = 2;
const mergerHiddenDim = 24;
const projectionDim = 12;
const mergedDim = mergeSize * mergeSize * embedDim;

const weights: VitWeights = {
  config: { nLayers, embedDim, nHeads, headDim, ffnDim, eps: 1e-6, mergeSize, projectionDim, patchDim, mergerHiddenDim },
  patchW: mkF32(embedDim * patchDim, rand),
  patchB: mkF32(embedDim, rand, 0.1),
  posEmbed: mkF32(n * embedDim, rand, 0.2),
  layers: Array.from({ length: nLayers }, () => ({
    ln1W: mkF32(embedDim, rand, 0.2).map((v) => v + 1.0),
    ln1B: mkF32(embedDim, rand, 0.05),
    qkvW: mkF32(3 * embedDim * embedDim, rand),
    qkvB: mkF32(3 * embedDim, rand, 0.05),
    outW: mkF32(embedDim * embedDim, rand),
    outB: mkF32(embedDim, rand, 0.05),
    ln2W: mkF32(embedDim, rand, 0.2).map((v) => v + 1.0),
    ln2B: mkF32(embedDim, rand, 0.05),
    ffnUpW: mkF32(ffnDim * embedDim, rand),
    ffnUpB: mkF32(ffnDim, rand, 0.05),
    ffnDownW: mkF32(embedDim * ffnDim, rand),
    ffnDownB: mkF32(embedDim, rand, 0.05),
  })),
  postLnW: mkF32(embedDim, rand, 0.2).map((v) => v + 1.0),
  postLnB: mkF32(embedDim, rand, 0.05),
  mm0W: mkF32(mergerHiddenDim * mergedDim, rand),
  mm0B: mkF32(mergerHiddenDim, rand, 0.05),
  mm2W: mkF32(projectionDim * mergerHiddenDim, rand),
  mm2B: mkF32(projectionDim, rand, 0.05),
};
const patches = mkF32(n * patchDim, rand);

// 1. Verify encodeVitLikeCpu matches Python Qwen3VLVision math within 1e-5
const tsOut = encodeVitLikeCpu(patches, weights, { gh, gw });
const toB64 = (a: Float32Array) => Buffer.from(a.buffer, a.byteOffset, a.byteLength).toString("base64");
const pyScript = `
import base64, json, sys
import numpy as np
sys.path.insert(0, "src/python")
from engine.mmproj import Qwen3VLVision

d = json.loads(sys.stdin.read())
f32 = lambda k, shape: np.frombuffer(base64.b64decode(d[k]), dtype=np.float32).reshape(shape).copy()

cfg = d["config"]
gh, gw, m = d["gh"], d["gw"], cfg["mergeSize"]
n, ed, fd, pd = gh * gw, cfg["embedDim"], cfg["ffnDim"], cfg["patchDim"]
md, mhd, proj = m * m * ed, cfg["mergerHiddenDim"], cfg["projectionDim"]

tensors = {
    "v.patch_embd.weight": f32("patchW", (ed, pd)),
    "v.patch_embd.bias": f32("patchB", (ed,)),
    "v.position_embd.weight": f32("posEmbed", (n, ed)),
    "v.post_ln.weight": f32("postLnW", (ed,)),
    "v.post_ln.bias": f32("postLnB", (ed,)),
    "mm.0.weight": f32("mm0W", (mhd, md)),
    "mm.0.bias": f32("mm0B", (mhd,)),
    "mm.2.weight": f32("mm2W", (proj, mhd)),
    "mm.2.bias": f32("mm2B", (proj,)),
}
for i, lw in enumerate(d["layers"]):
    p = f"v.blk.{i}"
    tensors[f"{p}.ln1.weight"] = np.frombuffer(base64.b64decode(lw["ln1W"]), dtype=np.float32).copy()
    tensors[f"{p}.ln1.bias"] = np.frombuffer(base64.b64decode(lw["ln1B"]), dtype=np.float32).copy()
    tensors[f"{p}.attn_qkv.weight"] = np.frombuffer(base64.b64decode(lw["qkvW"]), dtype=np.float32).reshape(3 * ed, ed).copy()
    tensors[f"{p}.attn_qkv.bias"] = np.frombuffer(base64.b64decode(lw["qkvB"]), dtype=np.float32).copy()
    tensors[f"{p}.attn_out.weight"] = np.frombuffer(base64.b64decode(lw["outW"]), dtype=np.float32).reshape(ed, ed).copy()
    tensors[f"{p}.attn_out.bias"] = np.frombuffer(base64.b64decode(lw["outB"]), dtype=np.float32).copy()
    tensors[f"{p}.ln2.weight"] = np.frombuffer(base64.b64decode(lw["ln2W"]), dtype=np.float32).copy()
    tensors[f"{p}.ln2.bias"] = np.frombuffer(base64.b64decode(lw["ln2B"]), dtype=np.float32).copy()
    tensors[f"{p}.ffn_up.weight"] = np.frombuffer(base64.b64decode(lw["ffnUpW"]), dtype=np.float32).reshape(fd, ed).copy()
    tensors[f"{p}.ffn_up.bias"] = np.frombuffer(base64.b64decode(lw["ffnUpB"]), dtype=np.float32).copy()
    tensors[f"{p}.ffn_down.weight"] = np.frombuffer(base64.b64decode(lw["ffnDownW"]), dtype=np.float32).reshape(ed, fd).copy()
    tensors[f"{p}.ffn_down.bias"] = np.frombuffer(base64.b64decode(lw["ffnDownB"]), dtype=np.float32).copy()

meta = {
    "clip.projector_type": "qwen3vl_merger",
    "clip.vision.block_count": cfg["nLayers"],
    "clip.vision.embedding_length": ed,
    "clip.vision.attention.head_count": cfg["nHeads"],
    "clip.vision.attention.layer_norm_epsilon": cfg["eps"],
    "clip.vision.patch_size": 2,
    "clip.vision.spatial_merge_size": m,
    "clip.vision.projection_dim": proj,
}
vis = Qwen3VLVision(meta, tensors)
patches_arr = f32("patches", (n, pd))
pos_arr = f32("posEmbed", (n, ed))
vis.preprocess = lambda rgb, max_size=None, **kwargs: (patches_arr, gh, gw)
vis._interpolate_pos_embed = lambda _gh, _gw: pos_arr
res = vis.encode(np.zeros((8, 8, 3), dtype=np.float32))
print(base64.b64encode(res.astype(np.float32).tobytes()).decode("ascii"))
`;

const pyB64 = execFileSync("python3", ["-c", pyScript], {
  input: JSON.stringify({
    config: weights.config,
    gh,
    gw,
    patches: toB64(patches),
    patchW: toB64(weights.patchW),
    patchB: toB64(weights.patchB),
    posEmbed: toB64(weights.posEmbed!),
    postLnW: toB64(weights.postLnW),
    postLnB: toB64(weights.postLnB),
    mm0W: toB64(weights.mm0W),
    mm0B: toB64(weights.mm0B),
    mm2W: toB64(weights.mm2W),
    mm2B: toB64(weights.mm2B),
    layers: weights.layers.map((lw) => ({
      ln1W: toB64(lw.ln1W),
      ln1B: toB64(lw.ln1B),
      qkvW: toB64(lw.qkvW),
      qkvB: toB64(lw.qkvB),
      outW: toB64(lw.outW),
      outB: toB64(lw.outB),
      ln2W: toB64(lw.ln2W),
      ln2B: toB64(lw.ln2B),
      ffnUpW: toB64(lw.ffnUpW),
      ffnUpB: toB64(lw.ffnUpB),
      ffnDownW: toB64(lw.ffnDownW),
      ffnDownB: toB64(lw.ffnDownB),
    })),
  }),
  encoding: "utf8",
}).trim();
const pyBuf = Buffer.from(pyB64, "base64");
const pyOut = new Float32Array(pyBuf.buffer, pyBuf.byteOffset, pyBuf.byteLength / 4);
assert.equal(tsOut.length, pyOut.length);
let maxDiff = 0;
for (let i = 0; i < tsOut.length; i++) {
  const d = Math.abs(tsOut[i] - pyOut[i]);
  if (d > maxDiff) maxDiff = d;
}
assert.ok(maxDiff < 1e-5, `TS vs Python Qwen3VLVision maxDiff=${maxDiff}`);

// 2. Verify WebGpuVisionRunner dispatches, progress, cancellation, and cleanup on a mock GPUDevice
let aliveBufs = 0;
let dispatches = 0;
let submits = 0;
const mockDevice = {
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
    aliveBufs++;
    const data = new ArrayBuffer(size);
    return {
      size,
      async mapAsync() {},
      getMappedRange(off = 0, len = size) {
        return data.slice(off, off + len);
      },
      unmap() {},
      destroy() {
        aliveBufs--;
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
          dispatchWorkgroups() {
            dispatches++;
          },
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
    submit() {
      submits++;
    },
  },
} as unknown as GPUDevice;

const runner = new WebGpuVisionRunner(mockDevice, weights);
const progressEvents: Array<[number, number]> = [];
const gpuRes = await runner.encodePatches(patches, {
  gh,
  gw,
  onProgress: (done, total) => progressEvents.push([done, total]),
});
assert.equal(gpuRes.length, (n / (mergeSize * mergeSize)) * projectionDim);
assert.deepEqual(progressEvents, [[1, 2], [2, 2]], "must report per-layer progress");
// 1 patch + 2 layers * 9 passes + 3 merger passes = 22 dispatches; 1 + 2 + 1 = 4 submits
assert.equal(dispatches, 22, `expected 22 compute dispatches, got ${dispatches}`);
assert.equal(submits, 4, `expected 4 queue submits, got ${submits}`);

// Abort mid-encode after layer 1
const ac = new AbortController();
let aborted = false;
try {
  await runner.encodePatches(patches, {
    gh,
    gw,
    signal: ac.signal,
    onProgress: (done) => {
      if (done === 1) ac.abort();
    },
  });
} catch {
  aborted = true;
}
assert.equal(aborted, true, "encodePatches must abort cleanly when AbortSignal fires");

// 3. T908.2.1 & T908.2.2: Single-command-encoder submit + GPU scratch buffer reuse pool
const beforeReuseAlive = aliveBufs;
const submitsBeforeSingle = submits;
const dispatchesBeforeSingle = dispatches;
const singleRes = await runner.encodePatches(patches, { gh, gw });
assert.equal(singleRes.length, (n / (mergeSize * mergeSize)) * projectionDim);
assert.equal(submits - submitsBeforeSingle, 1, "omitting onProgress must consolidate ViT into 1 command encoder submit");
assert.equal(dispatches - dispatchesBeforeSingle, 22, "single-submit ViT must still dispatch all 22 passes");
assert.equal(aliveBufs, beforeReuseAlive, "reusing scratch pool for same (gh, gw) must allocate 0 new GPU buffers");
const stats = runner.poolStats();
assert.equal(stats.allocations, 1, `expected 1 scratch pool allocation, got ${stats.allocations}`);
assert.ok(stats.hits >= 2, `expected >= 2 scratch pool hits across repeated calls, got ${stats.hits}`);
assert.ok(stats.pooledBuffers > 0, "pooledBuffers must be tracked while runner is alive");

// 4. T1057: Explicit scratch VRAM release between multimodal turns (releaseScratchAfter & releaseScratch)
const releasedRes = await runner.encodePatches(patches, { gh, gw, releaseScratchAfter: true });
assert.equal(releasedRes.length, (n / (mergeSize * mergeSize)) * projectionDim);
assert.equal(runner.poolStats().pooledBuffers, 0, "releaseScratchAfter must destroy all scratch buffers immediately after readback");
const weightsOnlyAlive = aliveBufs;
assert.ok(weightsOnlyAlive > 0 && weightsOnlyAlive < beforeReuseAlive, "persistent ViT weights must stay alive after scratch release");

runner.destroy();
assert.equal(aliveBufs, 0, `all GPU buffers must be destroyed (leaked=${aliveBufs})`);
assert.equal(runner.poolStats().pooledBuffers, 0, "destroy() must release pooled scratch buffers");

console.log(`gpu-vision-runner-check: ok (TS vs Python mmproj.py maxDiff=${maxDiff.toExponential(2)}; 22 GPU dispatches, 1-submit mode, pool hits=${stats.hits}, progress, abort, 0 leaked buffers)`);
