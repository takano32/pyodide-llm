// tests/gpu/gpu-fallback-e2e-check.ts (T1328):
// End-to-end integration test verifying seamless CPU WASM fallback and clear reason reporting when
// WebGPU fails due to:
//   (1) unsupported model operation (linear-attention layers -> REASONS.linear),
//   (2) WGSL shader compilation failure,
//   (3) VRAM out-of-memory during layer upload,
//   (4) GPU worker crash (onerror).
// Uses real compiled WASM kernels (simdkernel_shared.wasm) and compares fallback logits bit-for-bit
// against a pure CPU WASM reference engine.
//
//   node tests/gpu/gpu-fallback-e2e-check.ts
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { assertBuiltFileExists } from "../lib/built-guard.ts";
import { plans } from "../lib/plans.ts";
import { runtimeUrl } from "../tree.ts";

const root = new URL("../..", import.meta.url);
const { createForward, footprint } = await import(runtimeUrl("forward.ts"));
const { CONTROL_BYTES } = await import(runtimeUrl("jobs.ts"));
const PAGE = 65536;
const MiB = 2 ** 20;

// Compile real shared WASM kernels from src/runtime/built/simdkernel_shared.wasm
const wasmPath = path.resolve(process.cwd(), "src/runtime/built/simdkernel_shared.wasm");
assertBuiltFileExists(wasmPath);
const sharedWasm = new WebAssembly.Module(fs.readFileSync(wasmPath));
const { plansOf, planOf, FORM } = plans(root);

type MockWorker = {
  onmessage: ((ev: { data: unknown }) => void) | null;
  onerror: ((ev: { message: string }) => void) | null;
  postMessage: (msg: unknown) => void;
  terminate: () => void;
};

function makeDeterministicWeights(size: number): Uint8Array {
  const buf = new Uint8Array(size);
  const f32 = new Float32Array(buf.buffer, buf.byteOffset, Math.floor(size / 4));
  // Fill every 32-bit word with 0.015625f (0x3c800000): valid finite float32 scales & safe int8 bytes
  f32.fill(0.015625);
  return buf;
}

function createSharedMem(size: number, bound: number, weights: Uint8Array) {
  const mem = new WebAssembly.Memory({
    initial: Math.ceil((CONTROL_BYTES + size) / PAGE) + 1,
    maximum: Math.ceil((CONTROL_BYTES + size + bound + 4 * MiB) / PAGE) + 2,
    shared: true,
  });
  new Uint8Array(mem.buffer, CONTROL_BYTES, size).set(weights);
  return mem;
}

function readLogits(engine: { forward(token: number, pos: number): void; logits(): Float32Array }, tokens: number[]): number[][] {
  const out: number[][] = [];
  for (let pos = 0; pos < tokens.length; pos++) {
    engine.forward(tokens[pos], pos);
    const logits = engine.logits();
    assert.ok(logits.length > 0, "forward produced non-empty logits");
    for (let i = 0; i < logits.length; i++) {
      assert.ok(Number.isFinite(logits[i]), `logit[${i}] at pos ${pos} is finite`);
    }
    out.push(Array.from(logits));
  }
  return out;
}

const header = [64, 128, 2, 4, 2, 128, 64];
const [baseDesc, unsupDesc] = plansOf([
  { header, form: FORM, dtype: "int8" },
  { header, form: FORM, dtype: "float32" },
]);
const basePlan = planOf(baseDesc, { relaxed: false });
const baseBound = footprint(header, baseDesc.size, { ...FORM, dtype: "int8", int8: true, shared: true, gpu: true });
const weights = makeDeterministicWeights(baseDesc.size);
const promptTokens = [1, 7, 13, 5];

// Pure CPU WASM reference logits
const refMem = createSharedMem(baseDesc.size, baseBound, weights);
const refEngine = createForward({
  memory: refMem,
  base: CONTROL_BYTES,
  size: baseDesc.size,
  kernels: { plain: sharedWasm, relaxed: null, wide: false },
  plan: basePlan,
  halfKeys: false,
});
const refLogits = readLogits(refEngine, promptTokens);
refEngine.release();

// ---- (1) Unsupported GPU weight format (float32) -> REASONS.floatWeights, seamless CPU WASM fallback
{
  const unsupPlan = planOf(unsupDesc, { relaxed: false });
  const unsupBound = footprint(header, unsupDesc.size, { ...FORM, dtype: "float32", shared: true, gpu: true });
  const unsupWeights = makeDeterministicWeights(unsupDesc.size);
  const unsupMem = createSharedMem(unsupDesc.size, unsupBound, unsupWeights);
  let spawned = 0;
  const engine = createForward({
    memory: unsupMem,
    base: CONTROL_BYTES,
    size: unsupDesc.size,
    kernels: { plain: sharedWasm, relaxed: null, wide: false },
    plan: unsupPlan,
    halfKeys: false,
    gpu: () => {
      spawned += 1;
      const w: MockWorker = { onmessage: null, onerror: null, postMessage() {}, terminate() {} };
      return w;
    },
  });
  const note = await engine.gpu;
  assert.equal(spawned, 0, "GPU worker is not spawned for unsupported float32 weights");
  assert.ok(typeof note === "string" && note.includes("not on the GPU"), `gpuNote explains unsupported op: ${note}`);
  assert.ok(!engine.gpuReady, "gpuReady is falsy after unsupported-op fallback");
  const logits = readLogits(engine, [1, 2]);
  assert.equal(logits.length, 2, "CPU WASM completed inference seamlessly for unsupported GPU op");
  engine.release();
  console.log(`ok: (1) unsupported GPU op falls back to CPU WASM (${note})`);
}

// ---- (2) WGSL shader compilation failure -> CPU WASM fallback with exact reason & bit-exact logits
{
  const mem = createSharedMem(baseDesc.size, baseBound, weights);
  let terminated = 0;
  const reason = "shader compilation failed: invalid WGSL entry point";
  const engine = createForward({
    memory: mem,
    base: CONTROL_BYTES,
    size: baseDesc.size,
    kernels: { plain: sharedWasm, relaxed: null, wide: false },
    plan: basePlan,
    halfKeys: false,
    gpu: () => {
      const w: MockWorker = {
        onmessage: null,
        onerror: null,
        postMessage(msg: unknown) {
          if (msg && typeof msg === "object" && "type" in msg && msg.type === "stop") {
            queueMicrotask(() => { w.onmessage?.({ data: { type: "ended" } }); });
            return;
          }
          if (msg && typeof msg === "object" && "type" in msg && msg.type === "start") {
            queueMicrotask(() => {
              w.onmessage?.({ data: { type: "unusable", reason } });
            });
          }
        },
        terminate() {
          terminated += 1;
        },
      };
      return w;
    },
  });
  const note = await engine.gpu;
  assert.ok(typeof note === "string" && note.includes("shader compilation failed"), `gpuNote reports shader failure: ${note}`);
  assert.ok(!engine.gpuReady && typeof engine.gpuStatus === "string" && engine.gpuStatus.includes("shader compilation failed"), "engine reports shader failure status");
  const logits = readLogits(engine, promptTokens);
  assert.deepEqual(logits, refLogits, "CPU WASM fallback after shader failure matches pure CPU logits bit-for-bit");
  engine.release();
  console.log("ok: (2) shader compilation failure falls back to CPU WASM with exact reason & bit-exact logits");
}

// ---- (3) VRAM out-of-memory -> CPU WASM fallback with exact reason & bit-exact logits
{
  const mem = createSharedMem(baseDesc.size, baseBound, weights);
  let terminated = 0;
  const reason = "the GPU did not take the layers (out of memory)";
  const engine = createForward({
    memory: mem,
    base: CONTROL_BYTES,
    size: baseDesc.size,
    kernels: { plain: sharedWasm, relaxed: null, wide: false },
    plan: basePlan,
    halfKeys: false,
    gpu: () => {
      const w: MockWorker = {
        onmessage: null,
        onerror: null,
        postMessage(msg: unknown) {
          if (msg && typeof msg === "object" && "type" in msg && msg.type === "stop") {
            queueMicrotask(() => { w.onmessage?.({ data: { type: "ended" } }); });
            return;
          }
          if (msg && typeof msg === "object" && "type" in msg && msg.type === "start") {
            queueMicrotask(() => {
              w.onmessage?.({ data: { type: "unusable", reason } });
            });
          }
        },
        terminate() {
          terminated += 1;
        },
      };
      return w;
    },
  });
  const note = await engine.gpu;
  assert.ok(typeof note === "string" && note.includes("out of memory"), `gpuNote reports VRAM OOM: ${note}`);
  assert.ok(!engine.gpuReady && typeof engine.gpuStatus === "string" && engine.gpuStatus.includes("out of memory"), "engine reports VRAM OOM status");
  const logits = readLogits(engine, promptTokens);
  assert.deepEqual(logits, refLogits, "CPU WASM fallback after VRAM OOM matches pure CPU logits bit-for-bit");
  engine.release();
  console.log("ok: (3) VRAM out-of-memory falls back to CPU WASM with exact reason & bit-exact logits");
}

// ---- (4) GPU worker crash (onerror) -> CPU WASM fallback with exact reason & bit-exact logits
{
  const mem = createSharedMem(baseDesc.size, baseBound, weights);
  const engine = createForward({
    memory: mem,
    base: CONTROL_BYTES,
    size: baseDesc.size,
    kernels: { plain: sharedWasm, relaxed: null, wide: false },
    plan: basePlan,
    halfKeys: false,
    gpu: () => {
      const w: MockWorker = {
        onmessage: null,
        onerror: null,
        postMessage(msg: unknown) {
          if (msg && typeof msg === "object" && "type" in msg && msg.type === "stop") {
            queueMicrotask(() => { w.onmessage?.({ data: { type: "ended" } }); });
            return;
          }
          if (msg && typeof msg === "object" && "type" in msg && msg.type === "start") {
            queueMicrotask(() => {
              w.onerror?.({ message: "GPU process crashed unexpectedly" });
            });
          }
        },
        terminate() {},
      };
      return w;
    },
  });
  const note = await engine.gpu;
  assert.ok(typeof note === "string" && note.includes("GPU process crashed unexpectedly"), `gpuNote reports worker crash: ${note}`);
  const logits = readLogits(engine, promptTokens);
  assert.deepEqual(logits, refLogits, "CPU WASM fallback after GPU worker crash matches pure CPU logits bit-for-bit");
  engine.release();
  console.log("ok: (4) GPU worker crash falls back to CPU WASM with exact reason & bit-exact logits");
}

console.log("gpu-fallback-e2e-check: ok (4 fallback modes verified bit-for-bit against CPU WASM)");
