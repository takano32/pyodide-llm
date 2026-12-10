// tests/kernels/kv-q8-0-check.ts (T909.3.2):
// Verifies WASM SIMD128 Q8_0 KV kernels (to_q8_0_kv, from_q8_0_kv, flash_attn_q8_0),
// WebGPU KV_Q8_0_ATTN shader math parity vs WASM & FP16, and low-memory/long-context Q8_0 auto-enablement policy.
import assert from "node:assert/strict";
import fs from "node:fs";
import { execFileSync } from "node:child_process";
import { built } from "../tree.ts";
import { KV_Q8_THRESHOLDS, kvBytesForMode, shouldUseKvQ8_0 } from "../../src/runtime/forward.ts";
import { KV_Q8_0_ATTN, kvQ8_0AttnLikeCpu, kvQ8_0AttnParams, packKvQ8_0ForWgsl } from "../../src/runtime/shaders/kv-q8-0.ts";

function detRand(seed: number) {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return ((s / 0x100000000) - 0.5) * 1.4;
  };
}

function cosine(a: Float32Array, b: Float32Array): number {
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  const d = Math.sqrt(na * nb);
  return d === 0 ? 1 : dot / d;
}

// 1. Instantiate compiled WASM SIMD kernel module
const wasmBytes = fs.readFileSync(built("simdkernel_plain.wasm"));
const memory = new WebAssembly.Memory({ initial: 64 });
const inst = new WebAssembly.Instance(new WebAssembly.Module(wasmBytes), { env: { memory } });
const exports = inst.exports as unknown as {
  to_f16: (out: number, x: number, n: number) => number;
  flash_attn_f16: (out: number, q: number, kc: number, vc: number, att: number, pos: number, nh: number, nkv: number, hs: number, h0: number, h1: number) => void;
  to_q8_0_kv: (dst: number, src: number, n: number) => void;
  from_q8_0_kv: (dst: number, src: number, n: number) => void;
  flash_attn_q8_0: (out: number, q: number, kc: number, vc: number, att: number, pos: number, nh: number, nkv: number, hs: number, h0: number, h1: number) => void;
};

const nh = 8;
const nkv = 2;
const hs = 64;
const seq = 128;
const pos = seq - 1;
const kvDim = nkv * hs;
const rand = detRand(90932);

const qHost = new Float32Array(nh * hs);
for (let i = 0; i < qHost.length; i++) qHost[i] = Math.fround(rand());
const kHost = new Float32Array(seq * kvDim);
const vHost = new Float32Array(seq * kvDim);
for (let i = 0; i < kHost.length; i++) {
  kHost[i] = Math.fround(rand());
  vHost[i] = Math.fround(rand());
}

// Layout in WASM linear memory
let cursor = 64;
const alloc = (bytes: number) => {
  const at = cursor;
  cursor = Math.ceil((cursor + bytes) / 64) * 64;
  return at;
};

const qPtr = alloc(qHost.byteLength);
const kF32Ptr = alloc(kHost.byteLength);
const vF32Ptr = alloc(vHost.byteLength);
const kF16Ptr = alloc(kHost.length * 2);
const vF16Ptr = alloc(vHost.length * 2);
const q8RowBytes = (kvDim / 32) * 34;
const kQ8Ptr = alloc(seq * q8RowBytes);
const vQ8Ptr = alloc(seq * q8RowBytes);
const roundtripPtr = alloc(kHost.byteLength);
const attPtr = alloc(nh * seq * 4);
const outF16Ptr = alloc(nh * hs * 4);
const outQ8Ptr = alloc(nh * hs * 4);

new Float32Array(memory.buffer, qPtr, qHost.length).set(qHost);
new Float32Array(memory.buffer, kF32Ptr, kHost.length).set(kHost);
new Float32Array(memory.buffer, vF32Ptr, vHost.length).set(vHost);

// 2. Verify to_q8_0_kv / from_q8_0_kv round-trip & parity vs Python pack_q8_0_bytes / unpack_q8_0_bytes
exports.to_q8_0_kv(kQ8Ptr, kF32Ptr, kHost.length);
exports.to_q8_0_kv(vQ8Ptr, vF32Ptr, vHost.length);
exports.from_q8_0_kv(roundtripPtr, kQ8Ptr, kHost.length);
const wasmRestored = new Float32Array(memory.buffer, roundtripPtr, kHost.length).slice();
assert.ok(cosine(kHost, wasmRestored) > 0.9999, `WASM Q8_0 roundtrip cosine=${cosine(kHost, wasmRestored)}`);

// Cross-check first 256 floats against Python engine/kv_cache.py
const sample = kHost.subarray(0, 256);
const pyB64 = execFileSync(
  "python3",
  [
    "-c",
    `
import base64, sys
import numpy as np
sys.path.insert(0, "src/python")
from engine.kv_cache import pack_q8_0_bytes, unpack_q8_0_bytes
arr = np.frombuffer(base64.b64decode(sys.stdin.read().strip()), dtype=np.float32)
raw = pack_q8_0_bytes(arr)
rest = unpack_q8_0_bytes(raw, arr.shape)
print(base64.b64encode(rest.tobytes()).decode("ascii"))
`,
  ],
  {
    input: Buffer.from(sample.buffer, sample.byteOffset, sample.byteLength).toString("base64"),
    encoding: "utf8",
  },
).trim();
const pyBuf = Buffer.from(pyB64, "base64");
const pyRestored = new Float32Array(pyBuf.buffer, pyBuf.byteOffset, pyBuf.byteLength / 4);
let pyVsWasmMax = 0;
for (let i = 0; i < 256; i++) {
  pyVsWasmMax = Math.max(pyVsWasmMax, Math.abs(pyRestored[i] - wasmRestored[i]));
}
assert.ok(pyVsWasmMax < 1e-2, `Python vs WASM Q8_0 dequant maxDiff=${pyVsWasmMax}`);

// 3. Verify WASM flash_attn_q8_0 vs WASM flash_attn_f16
exports.to_f16(kF16Ptr, kF32Ptr, kHost.length);
exports.to_f16(vF16Ptr, vF32Ptr, vHost.length);
exports.flash_attn_f16(outF16Ptr, qPtr, kF16Ptr, vF16Ptr, attPtr, pos, nh, nkv, hs, 0, nh);
exports.flash_attn_q8_0(outQ8Ptr, qPtr, kQ8Ptr, vQ8Ptr, attPtr, pos, nh, nkv, hs, 0, nh);
const outF16 = new Float32Array(memory.buffer, outF16Ptr, nh * hs).slice();
const outWasmQ8 = new Float32Array(memory.buffer, outQ8Ptr, nh * hs).slice();
let wasmVsF16Max = 0;
for (let i = 0; i < outF16.length; i++) {
  wasmVsF16Max = Math.max(wasmVsF16Max, Math.abs(outF16[i] - outWasmQ8[i]));
}
const wasmVsF16Cos = cosine(outF16, outWasmQ8);
assert.ok(wasmVsF16Max < 1.5e-2, `WASM flash_attn_q8_0 vs f16 maxDiff=${wasmVsF16Max}`);
assert.ok(wasmVsF16Cos > 0.9995, `WASM flash_attn_q8_0 vs f16 cosine=${wasmVsF16Cos}`);

// 4. Verify WebGPU KV_Q8_0_ATTN WGSL shader structure + CPU reference parity vs WASM Q8_0 and FP16
assert.ok(KV_Q8_0_ATTN.includes("@compute") && KV_Q8_0_ATTN.includes("unpack2x16float"));
const wgslParams = kvQ8_0AttnParams(nh, nkv, hs, pos);
assert.equal(wgslParams[0], nh);
assert.equal(wgslParams[4], hs >> 5);
const kWgsl = packKvQ8_0ForWgsl(kHost);
const vWgsl = packKvQ8_0ForWgsl(vHost);
const outWgslRef = kvQ8_0AttnLikeCpu({
  q: qHost,
  kQuants: kWgsl.quants,
  kScales: kWgsl.scales,
  vQuants: vWgsl.quants,
  vScales: vWgsl.scales,
  nHeads: nh,
  nKvHeads: nkv,
  headSize: hs,
  pos,
});
let wgslVsWasmMax = 0;
let wgslVsF16Max = 0;
for (let i = 0; i < outF16.length; i++) {
  wgslVsWasmMax = Math.max(wgslVsWasmMax, Math.abs(outWgslRef[i] - outWasmQ8[i]));
  wgslVsF16Max = Math.max(wgslVsF16Max, Math.abs(outWgslRef[i] - outF16[i]));
}
assert.ok(wgslVsWasmMax < 1e-4, `WGSL ref vs WASM flash_attn_q8_0 maxDiff=${wgslVsWasmMax}`);
assert.ok(wgslVsF16Max < 1.5e-2, `WGSL ref vs FP16 maxDiff=${wgslVsF16Max}`);

// 5. Verify T909.2.3 low-memory & long-context Q8_0 KV auto-enablement policy
assert.equal(KV_Q8_THRESHOLDS.lowMaxBufferBytes, 1024 * 1024 * 1024);
assert.equal(KV_Q8_THRESHOLDS.longContextSeqLen, 4096);
const iphoneDecision = shouldUseKvQ8_0({
  nLayers: 16,
  nKvHeads: 8,
  headSize: 64,
  seqLen: 2048,
  maxBufferSize: 683 * 1024 * 1024,
  deviceMemoryGiB: null,
});
assert.equal(iphoneDecision.useQ8, true);
assert.equal(iphoneDecision.mode, "q8_0");
assert.ok(iphoneDecision.reason.includes("low-max-buffer"));
assert.equal(iphoneDecision.q8Bytes, kvBytesForMode(16, 8, 64, 2048, "q8_0"));
assert.ok(iphoneDecision.savedBytes > 0);

const desktopShort = shouldUseKvQ8_0({
  nLayers: 16,
  nKvHeads: 8,
  headSize: 64,
  seqLen: 1024,
  maxBufferSize: 4096 * 1024 * 1024,
  deviceMemoryGiB: 16,
});
assert.equal(desktopShort.useQ8, false);
assert.equal(desktopShort.mode, "fp16");

const desktopLong = shouldUseKvQ8_0({
  nLayers: 16,
  nKvHeads: 8,
  headSize: 64,
  seqLen: 4096,
  maxBufferSize: 4096 * 1024 * 1024,
  deviceMemoryGiB: 16,
});
assert.equal(desktopLong.useQ8, true);
assert.ok(desktopLong.reason.includes("long-context"));

const forcedFp16 = shouldUseKvQ8_0({
  nLayers: 16,
  nKvHeads: 8,
  headSize: 64,
  seqLen: 8192,
  maxBufferSize: 683 * 1024 * 1024,
  forceKvMode: "fp16",
});
assert.equal(forcedFp16.useQ8, false);
assert.equal(forcedFp16.mode, "fp16");

console.log(
  `kv-q8-0-check: ok (WASM Q8_0 vs FP16 maxDiff=${wasmVsF16Max.toExponential(2)} cos=${wasmVsF16Cos.toFixed(6)}, WGSL vs WASM maxDiff=${wgslVsWasmMax.toExponential(2)}, auto-policy verified)`,
);
