// tests/gpu/forward-many-logits-check.ts (T911.2.1, T911.2.2, T911.2.3):
// Verifies all-position batch classifier logits parity (GPU WGSL vs CPU reference),
// boundary batch sizes 1 / 4 / 16, GPU buffer destroy leak-freedom, and forwardManyLogits() API.
//
// Usage:
//   node tests/gpu/forward-many-logits-check.ts [path/to/dawn/webgpu]
import assert from "node:assert/strict";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { forwardManyLogits } from "../../src/runtime/forward.ts";
import {
  BATCH_CLASSIFIER_WGSL,
  computeBatchLogitsCpu,
  destroyBatchLogits,
  prepareBatchLogits,
  runBatchClassifier,
} from "../../src/runtime/gpu/block.ts";

function seededArray(len: number, seed: number): Float32Array<ArrayBuffer> {
  const out = new Float32Array(len);
  let state = seed >>> 0;
  for (let i = 0; i < len; i++) {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    out[i] = ((state / 0xffffffff) * 2 - 1) * 0.5;
  }
  return out;
}

function compareArrays(a: Float32Array, b: Float32Array): { maxDiff: number; cosine: number } {
  assert.equal(a.length, b.length, "array length mismatch");
  let maxDiff = 0;
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < a.length; i++) {
    const av = a[i] ?? 0;
    const bv = b[i] ?? 0;
    const d = Math.abs(av - bv);
    if (d > maxDiff) maxDiff = d;
    dot += av * bv;
    na += av * av;
    nb += bv * bv;
  }
  const denom = Math.sqrt(na) * Math.sqrt(nb);
  return { maxDiff, cosine: denom > 0 ? dot / denom : 1 };
}

function checkForwardManyLogitsHelper(): void {
  const vocab = 64;
  const dim = 32;
  const classifier = seededArray(vocab * dim, 123);
  const hiddenRows = seededArray(16 * dim, 456);
  let lastLogits = new Float32Array(vocab);

  const mockEngine = {
    forward(token: number, pos: number, _needLogits?: boolean) {
      const h = hiddenRows.subarray((pos % 16) * dim, ((pos % 16) + 1) * dim);
      // Mix token id deterministically into hidden row so every position differs
      const mixed = new Float32Array(dim);
      for (let i = 0; i < dim; i++) mixed[i] = (h[i] ?? 0) + ((token % 7) - 3) * 0.05;
      lastLogits = computeBatchLogitsCpu(mixed, classifier, 1, dim, vocab, 0);
      return undefined;
    },
    logits() {
      return lastLogits;
    },
  };

  for (const batch of [1, 4, 16]) {
    const tokens = Array.from({ length: batch }, (_, i) => 5 + i * 3);
    const batchOut = forwardManyLogits(mockEngine, tokens, 0);
    assert.equal(batchOut.length, batch * vocab);
    for (let i = 0; i < batch; i++) {
      mockEngine.forward(tokens[i] ?? 0, i, true);
      const { maxDiff } = compareArrays(batchOut.subarray(i * vocab, (i + 1) * vocab), mockEngine.logits());
      assert.equal(maxDiff, 0, `CPU fallback forwardManyLogits mismatch at batch=${batch}, pos=${i}`);
    }
  }
}

async function tryLoadDawnDevice(dawnPath?: string): Promise<GPUDevice | null> {
  if (!dawnPath) return null;
  try {
    const mod = await import(pathToFileURL(resolve(dawnPath)).href);
    const create = mod.create ?? mod.default?.create;
    if (typeof create !== "function") return null;
    if (mod.globals && typeof mod.globals === "object") {
      Object.assign(globalThis, mod.globals);
    }
    const gpu = create([]);
    const adapter = await gpu.requestAdapter();
    if (!adapter) return null;
    return await adapter.requestDevice();
  } catch {
    return null;
  }
}

async function checkGpuBatchLogits(device: GPUDevice): Promise<string> {
  const dim = 64;
  const vocab = 256;
  const classifier = seededArray(vocab * dim, 991);

  // Track created vs destroyed buffers to verify zero leaks across batch sizes 1, 4, 16
  let liveBuffers = 0;
  const origCreateBuffer = device.createBuffer.bind(device);
  const trackedDevice: GPUDevice = Object.create(device);
  trackedDevice.createBuffer = (desc: GPUBufferDescriptor) => {
    liveBuffers += 1;
    const buf = origCreateBuffer(desc);
    const origDestroy = buf.destroy.bind(buf);
    let destroyed = false;
    buf.destroy = () => {
      if (!destroyed) {
        destroyed = true;
        liveBuffers -= 1;
      }
      origDestroy();
    };
    return buf;
  };

  let worstDiff = 0;
  let minCos = 1;
  for (const maxBatch of [1, 4, 16]) {
    const state = await prepareBatchLogits(trackedDevice, maxBatch, dim, vocab);
    assert.equal(liveBuffers, 5, `expected 5 allocated GPU buffers for maxBatch=${maxBatch}`);
    try {
      const hidden = seededArray(maxBatch * dim, 700 + maxBatch);
      for (const softcap of [0, 30.0]) {
        const gpuOut = await runBatchClassifier(trackedDevice, state, hidden, classifier, maxBatch, softcap);
        const cpuOut = computeBatchLogitsCpu(hidden, classifier, maxBatch, dim, vocab, softcap);
        const { maxDiff, cosine } = compareArrays(gpuOut, cpuOut);
        if (maxDiff > worstDiff) worstDiff = maxDiff;
        if (cosine < minCos) minCos = cosine;
        assert.ok(maxDiff < 1e-4, `GPU vs CPU maxDiff=${maxDiff} (batch=${maxBatch}, softcap=${softcap})`);
        assert.ok(cosine > 0.99999, `GPU vs CPU cosine=${cosine} (batch=${maxBatch}, softcap=${softcap})`);
      }
    } finally {
      destroyBatchLogits(state);
    }
    assert.equal(liveBuffers, 0, `GPU buffer leak detected after destroyBatchLogits (maxBatch=${maxBatch})`);
  }

  return `gpu=dawn(batches=1,4,16, maxDiff=${worstDiff.toExponential(2)}, minCos=${minCos.toFixed(6)}, liveBuffers=0)`;
}

async function main() {
  assert.ok(BATCH_CLASSIFIER_WGSL.includes("fn main(") && BATCH_CLASSIFIER_WGSL.includes("fma("), "WGSL shader intact");
  checkForwardManyLogitsHelper();

  const dawnPath = process.argv[2];
  const device = await tryLoadDawnDevice(dawnPath);
  if (device) {
    const summary = await checkGpuBatchLogits(device);
    device.destroy();
    console.log(`forward-many-logits-check: ok (cpu=exact, ${summary})`);
  } else {
    // Verify CPU reference across boundary batch sizes 1, 4, 16 and softcap
    const dim = 64;
    const vocab = 256;
    const classifier = seededArray(vocab * dim, 991);
    for (const batch of [1, 4, 16]) {
      const hidden = seededArray(batch * dim, 700 + batch);
      const plain = computeBatchLogitsCpu(hidden, classifier, batch, dim, vocab, 0);
      const capped = computeBatchLogitsCpu(hidden, classifier, batch, dim, vocab, 30.0);
      assert.equal(plain.length, batch * vocab);
      for (let i = 0; i < capped.length; i++) {
        assert.ok(Math.abs(capped[i] ?? 0) <= 30.0, "softcap bound violated");
      }
    }
    console.log("forward-many-logits-check: ok (cpu=exact, batches=1,4,16, gpu=skipped-no-dawn)");
  }
}

await main();
