// tests/kernels/q4_0-tail-python-parity-check.ts (T1934):
// Verifies Q4_0 (18-byte / 32-element GGUF blocks) decoding & WASM SIMD matmul pipeline
// across non-16/32-multiple row counts (1,3,7,15,17,31,33,65), non-multiple group counts
// (n=32,64,96,128,160,224), arbitrary [r0, r1] slices with canary guards, boundary nibbles
// (0, 8, 15), WASM32==WASM64==Relaxed parity, and Python convert/readers.py Q4_0 reference parity.
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";

const BUILT_DIR = path.resolve("src/runtime/built");

function callExport(exports: WebAssembly.Exports, name: string, ...args: (number | bigint)[]): unknown {
  const fn = exports[name];
  if (typeof fn !== "function") throw new Error(`missing WASM export: ${name}`);
  return fn(...args);
}

const mem32 = new WebAssembly.Memory({ initial: 32 });
const mem64 = new WebAssembly.Memory({ initial: 32n, maximum: 32n, address: "i64" });
const load = async (file: string, memory: WebAssembly.Memory) => {
  const { instance } = await WebAssembly.instantiate(fs.readFileSync(path.join(BUILT_DIR, file)), { env: { memory } });
  return instance.exports;
};

const k32 = await load("simdkernel_plain.wasm", mem32);
const k64 = await load("simdkernel_plain64.wasm", mem64);
const r32 = await load("simdkernel_relaxed_plain.wasm", mem32);
const r64 = await load("simdkernel_relaxed_plain64.wasm", mem64);

const CASES: Array<{ rows: number; n: number; r0: number; r1: number }> = [
  { rows: 1, n: 32, r0: 0, r1: 1 },
  { rows: 3, n: 64, r0: 0, r1: 3 },
  { rows: 7, n: 96, r0: 1, r1: 6 },
  { rows: 15, n: 128, r0: 2, r1: 14 },
  { rows: 17, n: 160, r0: 3, r1: 17 },
  { rows: 31, n: 224, r0: 5, r1: 29 },
  { rows: 33, n: 96, r0: 0, r1: 33 },
  { rows: 65, n: 160, r0: 17, r1: 63 },
];

let seed = 0x19340400;
const nextByte = () => ((seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) >>> 24) & 0xff;
const rnd = () => ((seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 0xffffffff) * 2 - 1;

function makeQ40Raw(rows: number, n: number): Uint8Array {
  const ng = n / 32;
  const raw = new Uint8Array(rows * ng * 18);
  for (let b = 0; b < rows * ng; b++) {
    const p = b * 18;
    // Finite non-subnormal float16 scale in ~[0.015, 0.5]
    const exp = 9 + (nextByte() % 5);
    const mant = nextByte() | ((nextByte() & 3) << 8);
    const sign = (nextByte() & 1) << 15;
    const h = sign | (exp << 10) | mant;
    raw[p] = h & 0xff;
    raw[p + 1] = (h >>> 8) & 0xff;
    for (let i = 0; i < 16; i++) raw[p + 2 + i] = nextByte();
    if (b === 0) {
      raw[p + 2] = 0x08; // lo=8(0), hi=0(-8)
      raw[p + 3] = 0xf0; // lo=0(-8), hi=15(+7)
    }
  }
  return raw;
}

const pyDecodeScript = `
import json, sys, base64
sys.path.insert(0, "src/python")
import numpy as np
from convert.readers import SOURCES

q4_0_src = SOURCES["Q4_0"]
cases = json.loads(sys.stdin.read())
out = []
for c in cases:
    rows, n, r0, r1 = c["rows"], c["n"], c["r0"], c["r1"]
    raw = np.frombuffer(base64.b64decode(c["rawB64"]), dtype=np.uint8)
    w_f32 = q4_0_src.read(raw).reshape(rows, n).astype(np.float32)
    x = np.array(c["x"], dtype=np.float32)
    ref_f32 = (w_f32[r0:r1].astype(np.float64) @ x.astype(np.float64)).tolist()
    # Symmetric int8 group-32 quantization of decoded Q4_0 weights (engine checkpoint format)
    ng = n // 32
    wg = w_f32.reshape(rows, ng, 32)
    ws = np.max(np.abs(wg), axis=2) / np.float32(127.0)
    inv = np.where(ws > 0, np.float32(1.0) / ws, np.float32(0.0))
    wq = np.clip(np.rint(wg * inv[:, :, None]), -127, 127).astype(np.int8)
    ref_qf = np.sum(np.sum(wq[r0:r1].astype(np.float64) * x.reshape(ng, 32)[None, :, :].astype(np.float64), axis=2) * ws[r0:r1].astype(np.float64), axis=1).tolist()
    out.append({
        "refF32": ref_f32,
        "refQF": ref_qf,
        "wF32B64": base64.b64encode(w_f32.tobytes()).decode("ascii"),
        "wqB64": base64.b64encode(wq.tobytes()).decode("ascii"),
        "wsB64": base64.b64encode(ws.astype(np.float32).tobytes()).decode("ascii"),
    })
print(json.dumps(out))
`;

const prepared = CASES.map((c) => {
  const x = new Float32Array(c.n);
  for (let i = 0; i < c.n; i++) x[i] = Math.fround(rnd() * 2.0);
  const raw = makeQ40Raw(c.rows, c.n);
  return { ...c, x, rawB64: Buffer.from(raw).toString("base64") };
});

const pyDecoded: Array<{ refF32: number[]; refQF: number[]; wF32B64: string; wqB64: string; wsB64: string }> = JSON.parse(
  execFileSync("python3", ["-c", pyDecodeScript], {
    input: JSON.stringify(prepared.map((p) => ({ rows: p.rows, n: p.n, r0: p.r0, r1: p.r1, x: Array.from(p.x), rawB64: p.rawB64 }))),
    encoding: "utf8",
  }).trim(),
);

const CANARY = -77777.25;
let maxF32Err = 0;
let maxQ8VsRefErr = 0;

for (let idx = 0; idx < prepared.length; idx++) {
  const { rows, n, r0, r1, x } = prepared[idx];
  const dec = pyDecoded[idx];
  const ng = n / 32;
  const wF32Bytes = Buffer.from(dec.wF32B64, "base64");
  const wqBytes = Buffer.from(dec.wqB64, "base64");
  const wsBytes = Buffer.from(dec.wsB64, "base64");

  const xOff = 4096, xqOff = 16384, xqBiasOff = 24576, xsOff = 32768;
  const wfOff = 65536, wqOff = 327680, wsOff = 458752, sumOff = 524288;
  const outFOff = 589824, outPOff = 606208, outROff = 622592, outQFOff = 638976;

  for (const m of [mem32, mem64]) {
    new Float32Array(m.buffer, xOff, n).set(x);
    new Uint8Array(m.buffer, wfOff, wF32Bytes.length).set(wF32Bytes);
    new Uint8Array(m.buffer, wqOff, wqBytes.length).set(wqBytes);
    new Uint8Array(m.buffer, wsOff, wsBytes.length).set(wsBytes);
    for (const o of [outFOff, outPOff, outROff, outQFOff]) new Float32Array(m.buffer, o, rows).fill(CANARY);
  }

  // f32 matvec on decoded Q4_0 weights
  callExport(k32, "mul_mat_vec_f32", outFOff, xOff, wfOff, n, r0, r1);
  callExport(k64, "mul_mat_vec_f32", BigInt(outFOff), BigInt(xOff), BigInt(wfOff), n, r0, r1);

  // int8 quantized matvec (plain, relaxed, q8_f32)
  callExport(k32, "quantize_x", xqBiasOff, xsOff, xOff, n, 64);
  callExport(k64, "quantize_x", BigInt(xqBiasOff), BigInt(xsOff), BigInt(xOff), n, 64);
  for (const m of [mem32, mem64]) {
    const u = new Uint8Array(m.buffer, xqBiasOff, n);
    const i8 = new Int8Array(m.buffer, xqOff, n);
    for (let i = 0; i < n; i++) i8[i] = u[i] - 64;
  }
  callExport(k32, "int8_sums", sumOff, wqOff, rows * ng);
  callExport(k64, "int8_sums", BigInt(sumOff), BigInt(wqOff), rows * ng);
  callExport(k32, "mul_mat_vec_q8", outPOff, xqOff, xsOff, wqOff, wsOff, n, r0, r1);
  callExport(k64, "mul_mat_vec_q8", BigInt(outPOff), BigInt(xqOff), BigInt(xsOff), BigInt(wqOff), BigInt(wsOff), n, r0, r1);
  callExport(r32, "mul_mat_vec_q8", outROff, xqBiasOff, xsOff, wqOff, wsOff, sumOff, n, r0, r1);
  callExport(r64, "mul_mat_vec_q8", BigInt(outROff), BigInt(xqBiasOff), BigInt(xsOff), BigInt(wqOff), BigInt(wsOff), BigInt(sumOff), n, r0, r1);
  callExport(k32, "mul_mat_vec_q8_f32", outQFOff, xOff, wqOff, wsOff, n, r0, r1);
  callExport(k64, "mul_mat_vec_q8_f32", BigInt(outQFOff), BigInt(xOff), BigInt(wqOff), BigInt(wsOff), n, r0, r1);

  const f32_32 = new Float32Array(mem32.buffer, outFOff, rows);
  const f32_64 = new Float32Array(mem64.buffer, outFOff, rows);
  const p32 = new Float32Array(mem32.buffer, outPOff, rows);
  const p64 = new Float32Array(mem64.buffer, outPOff, rows);
  const rel32 = new Float32Array(mem32.buffer, outROff, rows);
  const rel64 = new Float32Array(mem64.buffer, outROff, rows);
  const qf32 = new Float32Array(mem32.buffer, outQFOff, rows);
  const qf64 = new Float32Array(mem64.buffer, outQFOff, rows);

  for (let r = 0; r < rows; r++) {
    if (r < r0 || r >= r1) {
      assert.equal(f32_32[r], CANARY, `f32_32 clobbered row ${r}`);
      assert.equal(f32_64[r], CANARY, `f32_64 clobbered row ${r}`);
      assert.equal(p32[r], CANARY, `q8_32 clobbered row ${r}`);
      assert.equal(p64[r], CANARY, `q8_64 clobbered row ${r}`);
      assert.equal(rel32[r], CANARY, `rel32 clobbered row ${r}`);
      assert.equal(rel64[r], CANARY, `rel64 clobbered row ${r}`);
      assert.equal(qf32[r], CANARY, `qf32 clobbered row ${r}`);
      assert.equal(qf64[r], CANARY, `qf64 clobbered row ${r}`);
    } else {
      assert.equal(f32_32[r], f32_64[r], `Q4_0 f32 WASM32 vs WASM64 mismatch`);
      assert.equal(p32[r], p64[r], `Q4_0 q8 WASM32 vs WASM64 mismatch`);
      assert.equal(rel32[r], rel64[r], `Q4_0 relaxed WASM32 vs WASM64 mismatch`);
      assert.equal(qf32[r], qf64[r], `Q4_0 q8_f32 WASM32 vs WASM64 mismatch`);
      assert.ok(Math.abs(p32[r] - rel32[r]) <= 1e-4 * Math.max(1, Math.abs(p32[r])), `Q4_0 plain vs relaxed mismatch`);
      const ref = dec.refF32[r - r0];
      const fErr = Math.abs(f32_32[r] - ref) / Math.max(1, Math.abs(ref));
      const refQ = dec.refQF[r - r0];
      const qErr = Math.abs(qf32[r] - refQ) / Math.max(1, Math.abs(refQ));
      maxF32Err = Math.max(maxF32Err, fErr);
      maxQ8VsRefErr = Math.max(maxQ8VsRefErr, qErr);
      assert.ok(fErr < 1e-5, `Q4_0 f32 vs Python readers.py ref error too high: ${fErr}`);
      assert.ok(qErr < 1e-5, `Q4_0 q8_f32 vs Python quantized ref error too high: ${qErr}`);
    }
  }
}

console.log(
  `q4_0-tail-python-parity-check: ok (${CASES.length} non-multiple cases, WASM32==WASM64==Relaxed & Python Q4_0 readers.py parity: f32=${maxF32Err.toExponential(2)}, q8_f32=${maxQ8VsRefErr.toExponential(2)})`,
);
