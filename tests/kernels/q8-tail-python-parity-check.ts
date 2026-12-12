// tests/kernels/q8-tail-python-parity-check.ts (T1932):
// Verifies WASM SIMD quantized int8 symmetric matmul (mul_mat_vec_q8 plain/relaxed/WASM64
// and mul_mat_vec_q8_f32 plain/WASM64) on non-16/32-multiple row counts, arbitrary [r0, r1]
// slices with out-of-range canary guards, all 4-group unroll tail remainders (ng % 4 = 0,1,2,3),
// and exact numerical parity against a Python NumPy reference implementation.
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

// Non-multiple row counts & all ng%4 tail cases (n=32->1g, 64->2g, 96->3g, 128->4g, 160->5g, 224->7g)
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

let seed = 0x1932abcd;
const rnd = () => {
  seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
  return (seed / 0xffffffff) * 2 - 1;
};

const CANARY = -99999.25;
const pyPayload: Array<{
  rows: number; n: number; r0: number; r1: number;
  x: number[]; wq: number[]; ws: number[];
  gotQ8: number[]; gotQ8F32: number[];
}> = [];

for (const c of CASES) {
  const { rows, n, r0, r1 } = c;
  const ng = n / 32;
  const x = new Float32Array(n);
  const wq = new Int8Array(rows * n);
  const ws = new Float32Array(rows * ng);
  for (let i = 0; i < n; i++) x[i] = Math.fround(rnd() * 3.0);
  for (let i = 0; i < wq.length; i++) wq[i] = Math.round(rnd() * 127);
  for (let i = 0; i < ws.length; i++) ws[i] = Math.fround(0.005 + Math.abs(rnd()) * 0.05);

  const xOff = 4096;
  const xqOff = 16384;
  const xqBiasOff = 24576;
  const xsOff = 32768;
  const wqOff = 65536;
  const wsOff = 262144;
  const sumOff = 327680;
  const outPOff = 393216;
  const outROff = 409600;
  const outFOff = 425984;

  for (const m of [mem32, mem64]) {
    new Float32Array(m.buffer, xOff, n).set(x);
    new Int8Array(m.buffer, wqOff, wq.length).set(wq);
    new Float32Array(m.buffer, wsOff, ws.length).set(ws);
    new Float32Array(m.buffer, outPOff, rows).fill(CANARY);
    new Float32Array(m.buffer, outROff, rows).fill(CANARY);
    new Float32Array(m.buffer, outFOff, rows).fill(CANARY);
  }

  // Quantize activations with bias=64 (relaxed) and unbias for plain so both multiply exact same xq/xs
  callExport(k32, "quantize_x", xqBiasOff, xsOff, xOff, n, 64);
  callExport(k64, "quantize_x", BigInt(xqBiasOff), BigInt(xsOff), BigInt(xOff), n, 64);
  for (const m of [mem32, mem64]) {
    const u = new Uint8Array(m.buffer, xqBiasOff, n);
    const i8 = new Int8Array(m.buffer, xqOff, n);
    for (let i = 0; i < n; i++) i8[i] = u[i] - 64;
  }

  callExport(k32, "int8_sums", sumOff, wqOff, rows * ng);
  callExport(k64, "int8_sums", BigInt(sumOff), BigInt(wqOff), rows * ng);

  // Execute plain32, plain64, relaxed32, relaxed64, q8_f32 (32 & 64)
  callExport(k32, "mul_mat_vec_q8", outPOff, xqOff, xsOff, wqOff, wsOff, n, r0, r1);
  callExport(k64, "mul_mat_vec_q8", BigInt(outPOff), BigInt(xqOff), BigInt(xsOff), BigInt(wqOff), BigInt(wsOff), n, r0, r1);
  callExport(r32, "mul_mat_vec_q8", outROff, xqBiasOff, xsOff, wqOff, wsOff, sumOff, n, r0, r1);
  callExport(r64, "mul_mat_vec_q8", BigInt(outROff), BigInt(xqBiasOff), BigInt(xsOff), BigInt(wqOff), BigInt(wsOff), BigInt(sumOff), n, r0, r1);
  callExport(k32, "mul_mat_vec_q8_f32", outFOff, xOff, wqOff, wsOff, n, r0, r1);
  callExport(k64, "mul_mat_vec_q8_f32", BigInt(outFOff), BigInt(xOff), BigInt(wqOff), BigInt(wsOff), n, r0, r1);

  const p32 = new Float32Array(mem32.buffer, outPOff, rows);
  const p64 = new Float32Array(mem64.buffer, outPOff, rows);
  const rel32 = new Float32Array(mem32.buffer, outROff, rows);
  const rel64 = new Float32Array(mem64.buffer, outROff, rows);
  const f32_32 = new Float32Array(mem32.buffer, outFOff, rows);
  const f32_64 = new Float32Array(mem64.buffer, outFOff, rows);

  for (let r = 0; r < rows; r++) {
    if (r < r0 || r >= r1) {
      assert.equal(p32[r], CANARY, `plain32 clobbered out-of-range row ${r} outside [${r0},${r1})`);
      assert.equal(p64[r], CANARY, `plain64 clobbered out-of-range row ${r}`);
      assert.equal(rel32[r], CANARY, `relaxed32 clobbered out-of-range row ${r}`);
      assert.equal(rel64[r], CANARY, `relaxed64 clobbered out-of-range row ${r}`);
      assert.equal(f32_32[r], CANARY, `q8_f32_32 clobbered out-of-range row ${r}`);
      assert.equal(f32_64[r], CANARY, `q8_f32_64 clobbered out-of-range row ${r}`);
    } else {
      assert.equal(p32[r], p64[r], `plain32 vs plain64 mismatch (${rows}x${n} r=${r})`);
      assert.equal(rel32[r], rel64[r], `relaxed32 vs relaxed64 mismatch (${rows}x${n} r=${r})`);
      assert.equal(f32_32[r], f32_64[r], `q8_f32 32 vs 64 mismatch (${rows}x${n} r=${r})`);
      assert.ok(Math.abs(p32[r] - rel32[r]) <= 1e-4 * Math.max(1, Math.abs(p32[r])), `plain vs relaxed mismatch (${rows}x${n} r=${r})`);
    }
  }

  // Also compare plain (with un-biased quantize_x bias=0) against Python NumPy reference
  callExport(k32, "quantize_x", xqOff, xsOff, xOff, n, 0);
  callExport(k32, "mul_mat_vec_q8", outPOff, xqOff, xsOff, wqOff, wsOff, n, r0, r1);
  pyPayload.push({
    rows, n, r0, r1,
    x: Array.from(x),
    wq: Array.from(wq),
    ws: Array.from(ws),
    gotQ8: Array.from(new Float32Array(mem32.buffer, outPOff, rows).slice(r0, r1)),
    gotQ8F32: Array.from(f32_32.slice(r0, r1)),
  });
}

// Verify exact parity against Python NumPy reference
const pyScript = `
import json, sys
import numpy as np

cases = json.loads(sys.stdin.read())
max_q8_err = 0.0
max_f32_err = 0.0
for c in cases:
    rows, n, r0, r1 = c["rows"], c["n"], c["r0"], c["r1"]
    ng = n // 32
    x = np.array(c["x"], dtype=np.float32)
    wq = np.array(c["wq"], dtype=np.int8).reshape(rows, ng, 32)
    ws = np.array(c["ws"], dtype=np.float32).reshape(rows, ng)
    # Reference quantize_x (group=32, symmetric int8)
    xg = x.reshape(ng, 32)
    xs = np.max(np.abs(xg), axis=1) / np.float32(127.0)
    inv = np.where(xs > 0, np.float32(1.0) / xs, np.float32(0.0))
    xq = np.clip(np.rint(xg * inv[:, None]), -127, 127).astype(np.int8)
    ref_q8 = np.sum(
        np.sum(wq[r0:r1].astype(np.int32) * xq[None, :, :].astype(np.int32), axis=2).astype(np.float64)
        * ws[r0:r1].astype(np.float64) * xs[None, :].astype(np.float64),
        axis=1,
    )
    ref_f32 = np.sum(
        np.sum(wq[r0:r1].astype(np.float64) * xg[None, :, :].astype(np.float64), axis=2) * ws[r0:r1].astype(np.float64),
        axis=1,
    )
    got_q8 = np.array(c["gotQ8"], dtype=np.float64)
    got_f32 = np.array(c["gotQ8F32"], dtype=np.float64)
    err_q8 = float(np.max(np.abs(got_q8 - ref_q8) / np.maximum(1.0, np.abs(ref_q8))))
    err_f32 = float(np.max(np.abs(got_f32 - ref_f32) / np.maximum(1.0, np.abs(ref_f32))))
    max_q8_err = max(max_q8_err, err_q8)
    max_f32_err = max(max_f32_err, err_f32)
    assert err_q8 < 1e-4, f"q8 Python parity failed ({rows}x{n}): {err_q8}"
    assert err_f32 < 1e-5, f"q8_f32 Python parity failed ({rows}x{n}): {err_f32}"
print(json.dumps({"max_q8_err": max_q8_err, "max_f32_err": max_f32_err}))
`;

const pyOut = execFileSync("python3", ["-c", pyScript], {
  input: JSON.stringify(pyPayload),
  encoding: "utf8",
});
const stats = JSON.parse(pyOut.trim());
console.log(
  `q8-tail-python-parity-check: ok (${CASES.length} non-multiple cases, WASM32/64/Relaxed/q8_f32 & Python NumPy parity: q8=${stats.max_q8_err.toExponential(2)}, q8_f32=${stats.max_f32_err.toExponential(2)})`,
);
