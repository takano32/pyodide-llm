// tests/kernels/_block32-tail-harness.ts:
// Shared verification harness for 32-element GGUF block formats (Q4_1, Q5_0, Q8_0, IQ4_NL):
// tests non-16/32-multiple row counts, arbitrary [r0, r1] slices with canary guards,
// non-multiple group counts (ng = 1, 2, 3, 4, 5, 7), WASM32 == WASM64 == Relaxed parity,
// and exact Python convert/readers.py decoding + matvec reference parity (< 1e-5).
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";

const BUILT_DIR = path.resolve("src/runtime/built");

export type Block32Format = "Q4_1" | "Q5_0" | "Q8_0" | "IQ4_NL";

const FORMAT_SPEC: Record<Block32Format, { blockBytes: number; halfOffsets: number[] }> = {
  Q4_1: { blockBytes: 20, halfOffsets: [0, 2] },
  Q5_0: { blockBytes: 22, halfOffsets: [0] },
  Q8_0: { blockBytes: 34, halfOffsets: [0] },
  IQ4_NL: { blockBytes: 18, halfOffsets: [0] },
};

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

export function callExport(exports: WebAssembly.Exports, name: string, ...args: (number | bigint)[]): unknown {
  const fn = exports[name];
  if (typeof fn !== "function") throw new Error(`missing WASM export: ${name}`);
  return fn(...args);
}

export async function runBlock32TailParity(format: Block32Format, seedInit: number, checkWidenQ80 = false) {
  const spec = FORMAT_SPEC[format];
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

  let seed = seedInit >>> 0;
  const nextByte = () => ((seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) >>> 24) & 0xff;
  const rnd = () => ((seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 0xffffffff) * 2 - 1;

  function makeRaw(rows: number, n: number): Uint8Array {
    const ng = n / 32;
    const raw = new Uint8Array(rows * ng * spec.blockBytes);
    for (let b = 0; b < rows * ng; b++) {
      const p = b * spec.blockBytes;
      for (let i = 0; i < spec.blockBytes; i++) raw[p + i] = nextByte();
      for (const hOff of spec.halfOffsets) {
        const exp = 9 + (nextByte() % 5);
        const mant = nextByte() | ((nextByte() & 3) << 8);
        const sign = (nextByte() & 1) << 15;
        const h = sign | (exp << 10) | mant;
        raw[p + hOff] = h & 0xff;
        raw[p + hOff + 1] = (h >>> 8) & 0xff;
      }
      if (b === 0 && spec.blockBytes >= 18) {
        // Boundary nibbles/bytes at start of first block
        const dataStart = spec.halfOffsets.length * 2;
        raw[p + dataStart] = 0x00;
        raw[p + dataStart + 1] = 0xff;
      }
    }
    return raw;
  }

  const prepared = CASES.map((c) => {
    const x = new Float32Array(c.n);
    for (let i = 0; i < c.n; i++) x[i] = Math.fround(rnd() * 2.0);
    const raw = makeRaw(c.rows, c.n);
    return { ...c, x, raw, rawB64: Buffer.from(raw).toString("base64") };
  });

  const pyDecodeScript = `
import json, sys, base64
sys.path.insert(0, "src/python")
import numpy as np
from convert.readers import SOURCES

fmt = sys.argv[1]
src = SOURCES[fmt]
cases = json.loads(sys.stdin.read())
out = []
for c in cases:
    rows, n, r0, r1 = c["rows"], c["n"], c["r0"], c["r1"]
    raw = np.frombuffer(base64.b64decode(c["rawB64"]), dtype=np.uint8)
    w_f32 = src.read(raw).reshape(rows, n).astype(np.float32)
    x = np.array(c["x"], dtype=np.float32)
    ref_f32 = (w_f32[r0:r1].astype(np.float64) @ x.astype(np.float64)).tolist()
    ng = n // 32
    wg = w_f32.reshape(rows, ng, 32)
    ws = np.max(np.abs(wg), axis=2) / np.float32(127.0)
    inv = np.where(ws > 0, np.float32(1.0) / ws, np.float32(0.0))
    wq = np.clip(np.rint(wg * inv[:, :, None]), -127, 127).astype(np.int8)
    ref_qf = np.sum(
        np.sum(wq[r0:r1].astype(np.float64) * x.reshape(ng, 32)[None, :, :].astype(np.float64), axis=2)
        * ws[r0:r1].astype(np.float64),
        axis=1,
    ).tolist()
    out.append({
        "refF32": ref_f32,
        "refQF": ref_qf,
        "wF32B64": base64.b64encode(w_f32.tobytes()).decode("ascii"),
        "wqB64": base64.b64encode(wq.tobytes()).decode("ascii"),
        "wsB64": base64.b64encode(ws.astype(np.float32).tobytes()).decode("ascii"),
    })
print(json.dumps(out))
`;

  const pyDecoded: Array<{ refF32: number[]; refQF: number[]; wF32B64: string; wqB64: string; wsB64: string }> = JSON.parse(
    execFileSync("python3", ["-c", pyDecodeScript, format], {
      input: JSON.stringify(prepared.map((p) => ({ rows: p.rows, n: p.n, r0: p.r0, r1: p.r1, x: Array.from(p.x), rawB64: p.rawB64 }))),
      encoding: "utf8",
    }).trim(),
  );

  const CANARY = -66666.75;
  let maxF32Err = 0;
  let maxQFErr = 0;
  let maxWidenErr = 0;

  for (let idx = 0; idx < prepared.length; idx++) {
    const { rows, n, r0, r1, x, raw } = prepared[idx];
    const dec = pyDecoded[idx];
    const ng = n / 32;
    const wF32Bytes = Buffer.from(dec.wF32B64, "base64");
    const wqBytes = Buffer.from(dec.wqB64, "base64");
    const wsBytes = Buffer.from(dec.wsB64, "base64");

    const xOff = 4096, xqOff = 16384, xqBiasOff = 24576, xsOff = 32768;
    const wfOff = 65536, wqOff = 327680, wsOff = 458752, sumOff = 524288;
    const outFOff = 589824, outPOff = 606208, outROff = 622592, outQFOff = 638976;
    const rawOff = 700000, widenOff = 900000;

    for (const m of [mem32, mem64]) {
      new Float32Array(m.buffer, xOff, n).set(x);
      new Uint8Array(m.buffer, wfOff, wF32Bytes.length).set(wF32Bytes);
      new Uint8Array(m.buffer, wqOff, wqBytes.length).set(wqBytes);
      new Uint8Array(m.buffer, wsOff, wsBytes.length).set(wsBytes);
      for (const o of [outFOff, outPOff, outROff, outQFOff]) new Float32Array(m.buffer, o, rows).fill(CANARY);
    }

    if (checkWidenQ80) {
      for (const m of [mem32, mem64]) new Uint8Array(m.buffer, rawOff, raw.length).set(raw);
      callExport(k32, "widen_q8_0", widenOff, rawOff, rows * ng);
      callExport(k64, "widen_q8_0", BigInt(widenOff), BigInt(rawOff), rows * ng);
      const w32 = new Float32Array(mem32.buffer, widenOff, rows * n);
      const w64 = new Float32Array(mem64.buffer, widenOff, rows * n);
      const refW = new Float32Array(wF32Bytes.buffer, wF32Bytes.byteOffset, rows * n);
      for (let i = 0; i < rows * n; i++) {
        assert.equal(w32[i], w64[i], `widen_q8_0 WASM32 vs WASM64 mismatch at ${i}`);
        const d = Math.abs(w32[i] - refW[i]);
        maxWidenErr = Math.max(maxWidenErr, d);
        assert.ok(d <= 1e-6, `widen_q8_0 vs Python readers.py mismatch at ${i}: ${w32[i]} vs ${refW[i]}`);
      }
    }

    callExport(k32, "mul_mat_vec_f32", outFOff, xOff, wfOff, n, r0, r1);
    callExport(k64, "mul_mat_vec_f32", BigInt(outFOff), BigInt(xOff), BigInt(wfOff), n, r0, r1);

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
        assert.equal(f32_32[r], CANARY, `${format} f32_32 clobbered row ${r}`);
        assert.equal(f32_64[r], CANARY, `${format} f32_64 clobbered row ${r}`);
        assert.equal(p32[r], CANARY, `${format} q8_32 clobbered row ${r}`);
        assert.equal(p64[r], CANARY, `${format} q8_64 clobbered row ${r}`);
        assert.equal(rel32[r], CANARY, `${format} rel32 clobbered row ${r}`);
        assert.equal(rel64[r], CANARY, `${format} rel64 clobbered row ${r}`);
        assert.equal(qf32[r], CANARY, `${format} qf32 clobbered row ${r}`);
        assert.equal(qf64[r], CANARY, `${format} qf64 clobbered row ${r}`);
      } else {
        assert.equal(f32_32[r], f32_64[r], `${format} f32 WASM32 vs WASM64 mismatch`);
        assert.equal(p32[r], p64[r], `${format} q8 WASM32 vs WASM64 mismatch`);
        assert.equal(rel32[r], rel64[r], `${format} relaxed WASM32 vs WASM64 mismatch`);
        assert.equal(qf32[r], qf64[r], `${format} q8_f32 WASM32 vs WASM64 mismatch`);
        assert.ok(Math.abs(p32[r] - rel32[r]) <= 1e-4 * Math.max(1, Math.abs(p32[r])), `${format} plain vs relaxed mismatch`);
        const ref = dec.refF32[r - r0];
        const refQ = dec.refQF[r - r0];
        const fErr = Math.abs(f32_32[r] - ref) / Math.max(1, Math.abs(ref));
        const qErr = Math.abs(qf32[r] - refQ) / Math.max(1, Math.abs(refQ));
        maxF32Err = Math.max(maxF32Err, fErr);
        maxQFErr = Math.max(maxQFErr, qErr);
        assert.ok(fErr < 1e-5, `${format} f32 vs Python readers.py ref error too high: ${fErr}`);
        assert.ok(qErr < 1e-5, `${format} q8_f32 vs Python quantized ref error too high: ${qErr}`);
      }
    }
  }

  return { cases: CASES.length, maxF32Err, maxQFErr, maxWidenErr };
}
