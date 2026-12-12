// tests/kernels/q6-tail-python-parity-check.ts (T1933):
// Verifies WASM SIMD packed int6 quantized matmul (mul_mat_vec_q6 plain/relaxed/WASM64
// and six_sums) on non-16/32-multiple row counts, arbitrary [r0, r1] slices with canary guards,
// non-multiple group counts (ng = 1, 2, 3, 4, 5, 7), boundary values (-32, 0, +31),
// and exact numerical parity against a Python NumPy bit-unpacking reference implementation.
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

let seed = 0x1933cafe;
const rnd = () => {
  seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
  return (seed / 0xffffffff) * 2 - 1;
};

const CANARY = -88888.5;
const pyPayload: Array<{
  rows: number; n: number; r0: number; r1: number;
  x: number[]; wPacked: number[]; ws: number[];
  gotQ6: number[];
}> = [];

for (const c of CASES) {
  const { rows, n, r0, r1 } = c;
  const ng = n / 32;
  const x = new Float32Array(n);
  const wPacked = new Uint8Array(rows * ng * 24);
  const ws = new Float32Array(rows * ng);

  for (let i = 0; i < n; i++) x[i] = Math.fround(rnd() * 2.5);
  for (let r = 0; r < rows; r++) {
    for (let g = 0; g < ng; g++) {
      ws[r * ng + g] = Math.fround(0.01 + Math.abs(rnd()) * 0.04);
      const vals = new Int8Array(32);
      for (let i = 0; i < 32; i++) {
        // Exercise boundary values (-32, 0, +31) on first row
        if (r === 0 && i === 0) vals[i] = -32;
        else if (r === 0 && i === 1) vals[i] = 31;
        else if (r === 0 && i === 2) vals[i] = 0;
        else vals[i] = Math.max(-32, Math.min(31, Math.round(rnd() * 31)));
      }
      const base = (r * ng + g) * 24;
      for (let i = 0; i < 16; i++) {
        const lo0 = (vals[i] + 32) & 0x0f;
        const lo1 = (vals[16 + i] + 32) & 0x0f;
        wPacked[base + i] = lo0 | (lo1 << 4);
      }
      for (let i = 0; i < 8; i++) {
        const h0 = ((vals[i] + 32) >> 4) & 0x03;
        const h1 = ((vals[8 + i] + 32) >> 4) & 0x03;
        const h2 = ((vals[16 + i] + 32) >> 4) & 0x03;
        const h3 = ((vals[24 + i] + 32) >> 4) & 0x03;
        wPacked[base + 16 + i] = h0 | (h1 << 2) | (h2 << 4) | (h3 << 6);
      }
    }
  }

  const xOff = 4096;
  const xqOff = 16384;
  const xqBiasOff = 24576;
  const xsOff = 32768;
  const wqOff = 65536;
  const wsOff = 262144;
  const sumOff = 327680;
  const outPOff = 393216;
  const outROff = 409600;

  for (const m of [mem32, mem64]) {
    new Float32Array(m.buffer, xOff, n).set(x);
    new Uint8Array(m.buffer, wqOff, wPacked.length).set(wPacked);
    new Float32Array(m.buffer, wsOff, ws.length).set(ws);
    new Float32Array(m.buffer, outPOff, rows).fill(CANARY);
    new Float32Array(m.buffer, outROff, rows).fill(CANARY);
  }

  callExport(k32, "quantize_x", xqBiasOff, xsOff, xOff, n, 64);
  callExport(k64, "quantize_x", BigInt(xqBiasOff), BigInt(xsOff), BigInt(xOff), n, 64);
  for (const m of [mem32, mem64]) {
    const u = new Uint8Array(m.buffer, xqBiasOff, n);
    const i8 = new Int8Array(m.buffer, xqOff, n);
    for (let i = 0; i < n; i++) i8[i] = u[i] - 64;
  }

  callExport(k32, "six_sums", sumOff, wqOff, rows * ng);
  callExport(k64, "six_sums", BigInt(sumOff), BigInt(wqOff), rows * ng);
  callExport(k32, "mul_mat_vec_q6", outPOff, xqOff, xsOff, wqOff, wsOff, n, r0, r1);
  callExport(k64, "mul_mat_vec_q6", BigInt(outPOff), BigInt(xqOff), BigInt(xsOff), BigInt(wqOff), BigInt(wsOff), n, r0, r1);
  callExport(r32, "mul_mat_vec_q6", outROff, xqBiasOff, xsOff, wqOff, wsOff, sumOff, n, r0, r1);
  callExport(r64, "mul_mat_vec_q6", BigInt(outROff), BigInt(xqBiasOff), BigInt(xsOff), BigInt(wqOff), BigInt(wsOff), BigInt(sumOff), n, r0, r1);

  const p32 = new Float32Array(mem32.buffer, outPOff, rows);
  const p64 = new Float32Array(mem64.buffer, outPOff, rows);
  const rel32 = new Float32Array(mem32.buffer, outROff, rows);
  const rel64 = new Float32Array(mem64.buffer, outROff, rows);

  for (let r = 0; r < rows; r++) {
    if (r < r0 || r >= r1) {
      assert.equal(p32[r], CANARY, `plain32 clobbered out-of-range row ${r}`);
      assert.equal(p64[r], CANARY, `plain64 clobbered out-of-range row ${r}`);
      assert.equal(rel32[r], CANARY, `relaxed32 clobbered out-of-range row ${r}`);
      assert.equal(rel64[r], CANARY, `relaxed64 clobbered out-of-range row ${r}`);
    } else {
      assert.equal(p32[r], p64[r], `plain32 vs plain64 q6 mismatch (${rows}x${n} r=${r})`);
      assert.equal(rel32[r], rel64[r], `relaxed32 vs relaxed64 q6 mismatch (${rows}x${n} r=${r})`);
      assert.ok(Math.abs(p32[r] - rel32[r]) <= 1e-4 * Math.max(1, Math.abs(p32[r])), `plain vs relaxed q6 mismatch (${rows}x${n} r=${r})`);
    }
  }

  // Unbiased quantize_x for Python reference parity
  callExport(k32, "quantize_x", xqOff, xsOff, xOff, n, 0);
  callExport(k32, "mul_mat_vec_q6", outPOff, xqOff, xsOff, wqOff, wsOff, n, r0, r1);
  pyPayload.push({
    rows, n, r0, r1,
    x: Array.from(x),
    wPacked: Array.from(wPacked),
    ws: Array.from(ws),
    gotQ6: Array.from(new Float32Array(mem32.buffer, outPOff, rows).slice(r0, r1)),
  });
}

const pyScript = `
import json, sys
import numpy as np

cases = json.loads(sys.stdin.read())
max_err = 0.0
for c in cases:
    rows, n, r0, r1 = c["rows"], c["n"], c["r0"], c["r1"]
    ng = n // 32
    x = np.array(c["x"], dtype=np.float32).reshape(ng, 32)
    xs = np.max(np.abs(x), axis=1) / np.float32(127.0)
    inv = np.where(xs > 0, np.float32(1.0) / xs, np.float32(0.0))
    xq = np.clip(np.rint(x * inv[:, None]), -127, 127).astype(np.int32)

    wp = np.array(c["wPacked"], dtype=np.uint8).reshape(rows, ng, 24)
    ws = np.array(c["ws"], dtype=np.float32).reshape(rows, ng)
    lo = wp[:, :, :16]
    hi = wp[:, :, 16:]
    # Unpack 32 signed 6-bit integers (-32..31) per group
    u = np.zeros((rows, ng, 32), dtype=np.int32)
    u[:, :, 0:8] = (lo[:, :, 0:8] & 0x0f) | ((hi & 0x03) << 4)
    u[:, :, 8:16] = (lo[:, :, 8:16] & 0x0f) | (((hi >> 2) & 0x03) << 4)
    u[:, :, 16:24] = ((lo[:, :, 0:8] >> 4) & 0x0f) | (((hi >> 4) & 0x03) << 4)
    u[:, :, 24:32] = ((lo[:, :, 8:16] >> 4) & 0x0f) | (((hi >> 6) & 0x03) << 4)
    w = np.where(u >= 32, u - 64, u) * 4
    ref = np.sum(
        np.sum(w[r0:r1] * xq[None, :, :], axis=2).astype(np.float64)
        * ws[r0:r1].astype(np.float64) * xs[None, :].astype(np.float64),
        axis=1,
    )
    got = np.array(c["gotQ6"], dtype=np.float64)
    err = float(np.max(np.abs(got - ref) / np.maximum(1.0, np.abs(ref))))
    max_err = max(max_err, err)
    assert err < 1e-4, f"q6 Python parity failed ({rows}x{n}): {err}"
print(json.dumps({"max_err": max_err}))
`;

const pyOut = execFileSync("python3", ["-c", pyScript], {
  input: JSON.stringify(pyPayload),
  encoding: "utf8",
});
const stats = JSON.parse(pyOut.trim());
console.log(
  `q6-tail-python-parity-check: ok (${CASES.length} non-multiple cases, WASM32/64/Relaxed & Python NumPy parity: max_err=${stats.max_err.toExponential(2)})`,
);
