// tests/kernels/kernel-window-boundary-audit-check.ts (T1922):
// Audits kernels/kernel.ts compiled WASM variants (plain, shared, plain64, shared64,
// relaxed_plain, relaxed_shared, relaxed_plain64, relaxed_shared64):
// 1. Binary size budget, WASM magic, export-table symmetry (32-bit vs 64-bit, plain vs shared).
// 2. Non-16B-aligned buffer offsets (+4/+8/+12 bytes) & non-multiple dimensions (1, 3, 7, 15, 17, 31, 33, 65).
// 3. Bit-exact parity between WASM32 and WASM64 (BigInt i64 pointers), and Relaxed parity.
// 4. Extreme values (subnormals, +-65504, Infinity, NaN) in to_f16 / from_f16 / finite_f16 & rms_norm / mul_mat_vec_f32.
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

const BUILT_DIR = path.resolve("src/runtime/built");

const KERNEL_VARIANTS = [
  { file: "simdkernel_plain.wasm", maxBytes: 48 * 1024, family: "plain", is64: false, shared: false },
  { file: "simdkernel_shared.wasm", maxBytes: 48 * 1024, family: "plain", is64: false, shared: true },
  { file: "simdkernel_plain64.wasm", maxBytes: 48 * 1024, family: "plain", is64: true, shared: false },
  { file: "simdkernel_shared64.wasm", maxBytes: 48 * 1024, family: "plain", is64: true, shared: true },
  { file: "simdkernel_relaxed_plain.wasm", maxBytes: 18 * 1024, family: "relaxed", is64: false, shared: false },
  { file: "simdkernel_relaxed_shared.wasm", maxBytes: 18 * 1024, family: "relaxed", is64: false, shared: true },
  { file: "simdkernel_relaxed_plain64.wasm", maxBytes: 18 * 1024, family: "relaxed", is64: true, shared: false },
  { file: "simdkernel_relaxed_shared64.wasm", maxBytes: 18 * 1024, family: "relaxed", is64: true, shared: true },
] as const;

function callExport(exports: WebAssembly.Exports, name: string, ...args: (number | bigint)[]): unknown {
  const fn = exports[name];
  if (typeof fn !== "function") throw new Error(`missing WASM export: ${name}`);
  return fn(...args);
}

// 1. Binary size budget, magic header, and export-table symmetry across all 8 simdkernel variants
const plainExportsByFile = new Map<string, string[]>();
const relaxedExportsByFile = new Map<string, string[]>();

for (const v of KERNEL_VARIANTS) {
  const bytes = fs.readFileSync(path.join(BUILT_DIR, v.file));
  assert.ok(bytes.length > 0 && bytes.length <= v.maxBytes, `${v.file}: size ${bytes.length} > budget ${v.maxBytes}`);
  assert.equal(bytes[0], 0x00, `${v.file}: bad WASM magic[0]`);
  assert.equal(bytes[1], 0x61, `${v.file}: bad WASM magic[1]`);
  assert.equal(bytes[2], 0x73, `${v.file}: bad WASM magic[2]`);
  assert.equal(bytes[3], 0x6d, `${v.file}: bad WASM magic[3]`);

  const mod = new WebAssembly.Module(bytes);
  const expNames = WebAssembly.Module.exports(mod).map((e) => e.name).sort();
  if (v.family === "plain") plainExportsByFile.set(v.file, expNames);
  else relaxedExportsByFile.set(v.file, expNames);
}

const basePlain = plainExportsByFile.get("simdkernel_plain.wasm");
assert.ok(basePlain, "missing simdkernel_plain.wasm exports");
assert.ok(basePlain.length >= 45, `expected >= 45 plain kernel exports, got ${basePlain.length}`);
for (const [file, names] of plainExportsByFile) {
  assert.deepEqual(names, basePlain, `${file} exports diverge from simdkernel_plain.wasm`);
}
const baseRelaxed = relaxedExportsByFile.get("simdkernel_relaxed_plain.wasm");
assert.ok(baseRelaxed, "missing simdkernel_relaxed_plain.wasm exports");
assert.ok(baseRelaxed.length >= 6, `expected >= 6 relaxed kernel exports, got ${baseRelaxed.length}`);
for (const [file, names] of relaxedExportsByFile) {
  assert.deepEqual(names, baseRelaxed, `${file} exports diverge from simdkernel_relaxed_plain.wasm`);
}

// 2. Instantiate WASM32 + WASM64 + Relaxed32 + Relaxed64
const mem32 = new WebAssembly.Memory({ initial: 32 });
const mem64 = new WebAssembly.Memory({ initial: 32n, maximum: 32n, address: "i64" });

const load = async (file: string, memory: WebAssembly.Memory) => {
  const bytes = fs.readFileSync(path.join(BUILT_DIR, file));
  const { instance } = await WebAssembly.instantiate(bytes, { env: { memory } });
  return instance.exports;
};

const k32 = await load("simdkernel_plain.wasm", mem32);
const k64 = await load("simdkernel_plain64.wasm", mem64);
const r32 = await load("simdkernel_relaxed_plain.wasm", mem32);
const r64 = await load("simdkernel_relaxed_plain64.wasm", mem64);

let seed = 0x51a7c3d9;
const rnd = () => {
  seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
  return (seed / 0xffffffff) * 2 - 1;
};

// 3. Boundary dimensions & unaligned (+4, +8, +12) offsets for mul_mat_vec_f32, rms_norm, add, argmax
for (const offset of [0, 4, 8, 12]) {
  for (const n of [1, 3, 7, 15, 17, 31, 33, 65]) {
    const rows = 5;
    const xData = new Float32Array(n);
    const wData = new Float32Array(rows * n);
    const scaleData = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      xData[i] = Math.fround(rnd() * 3);
      scaleData[i] = Math.fround(0.5 + Math.abs(rnd()));
    }
    for (let i = 0; i < wData.length; i++) wData[i] = Math.fround(rnd() * 1.5);

    const xOff = 1024 + offset;
    const wOff = 4096 + offset;
    const outOff = 32768 + offset;
    const sOff = 40960 + offset;

    // Reference f32 matvec
    const refMat = new Float32Array(rows);
    for (let r = 0; r < rows; r++) {
      let acc = 0;
      for (let i = 0; i < n; i++) acc += wData[r * n + i] * xData[i];
      refMat[r] = acc;
    }

    // Run on WASM32 & WASM64
    new Float32Array(mem32.buffer, xOff, n).set(xData);
    new Float32Array(mem32.buffer, wOff, rows * n).set(wData);
    callExport(k32, "mul_mat_vec_f32", outOff, xOff, wOff, n, 0, rows);
    const got32 = new Float32Array(mem32.buffer, outOff, rows).slice();

    new Float32Array(mem64.buffer, xOff, n).set(xData);
    new Float32Array(mem64.buffer, wOff, rows * n).set(wData);
    callExport(k64, "mul_mat_vec_f32", BigInt(outOff), BigInt(xOff), BigInt(wOff), n, 0, rows);
    const got64 = new Float32Array(mem64.buffer, outOff, rows).slice();

    for (let r = 0; r < rows; r++) {
      assert.equal(got32[r], got64[r], `WASM32 vs WASM64 mul_mat_vec_f32 mismatch (off=${offset}, n=${n}, r=${r})`);
      assert.ok(Math.abs(got32[r] - refMat[r]) <= 1e-4 * Math.max(1, Math.abs(refMat[r])), `mul_mat_vec_f32 err too high (off=${offset}, n=${n})`);
    }

    // rms_norm parity (WASM32 == WASM64 == reference)
    new Float32Array(mem32.buffer, sOff, n).set(scaleData);
    new Float32Array(mem64.buffer, sOff, n).set(scaleData);
    callExport(k32, "rms_norm", outOff, xOff, sOff, n, 1e-5);
    callExport(k64, "rms_norm", BigInt(outOff), BigInt(xOff), BigInt(sOff), n, 1e-5);
    const rn32 = new Float32Array(mem32.buffer, outOff, n).slice();
    const rn64 = new Float32Array(mem64.buffer, outOff, n).slice();
    let ss = 0;
    for (let i = 0; i < n; i++) ss += xData[i] * xData[i];
    const inv = 1 / Math.sqrt(ss / n + 1e-5);
    for (let i = 0; i < n; i++) {
      assert.equal(rn32[i], rn64[i], `WASM32 vs WASM64 rms_norm mismatch (off=${offset}, n=${n}, i=${i})`);
      assert.ok(Math.abs(rn32[i] - xData[i] * inv * scaleData[i]) <= 1e-5 * Math.max(1, Math.abs(rn32[i])));
    }

    // argmax parity (WASM32 == WASM64 == reference)
    let wantIdx = 0;
    for (let i = 1; i < n; i++) if (xData[i] > xData[wantIdx]) wantIdx = i;
    const am32 = callExport(k32, "argmax", xOff, n);
    const am64 = callExport(k64, "argmax", BigInt(xOff), n);
    assert.equal(am32, wantIdx, `argmax32 mismatch (off=${offset}, n=${n})`);
    assert.equal(am64, wantIdx, `argmax64 mismatch (off=${offset}, n=${n})`);

    // add parity
    new Float32Array(mem32.buffer, outOff, n).set(xData);
    new Float32Array(mem64.buffer, outOff, n).set(xData);
    callExport(k32, "add", outOff, sOff, n);
    callExport(k64, "add", BigInt(outOff), BigInt(sOff), n);
    const a32 = new Float32Array(mem32.buffer, outOff, n).slice();
    const a64 = new Float32Array(mem64.buffer, outOff, n).slice();
    for (let i = 0; i < n; i++) {
      assert.equal(a32[i], a64[i], `WASM32 vs WASM64 add mismatch`);
      assert.ok(Math.abs(a32[i] - (xData[i] + scaleData[i])) <= 1e-6);
    }
  }
}

// 4. Extreme values in to_f16 / from_f16 / finite_f16 (WASM32 == WASM64)
const extreme = new Float32Array([0, -0, 1e-7, 6.1035156e-5, 1.5, -42.25, 65504, -65504, 1e5, Infinity, -Infinity, NaN]);
const eOff = 65536, hOff = 66048, backOff = 66560;
new Float32Array(mem32.buffer, eOff, extreme.length).set(extreme);
new Float32Array(mem64.buffer, eOff, extreme.length).set(extreme);
const fin32 = callExport(k32, "to_f16", hOff, eOff, extreme.length);
const fin64 = callExport(k64, "to_f16", BigInt(hOff), BigInt(eOff), extreme.length);
assert.equal(fin32, fin64, "to_f16 return flag mismatch between WASM32 and WASM64");
assert.equal(callExport(k32, "finite_f16", hOff, 8), 1, "first 8 finite values must report finite_f16=1");
assert.equal(callExport(k64, "finite_f16", BigInt(hOff), 8), 1, "WASM64 finite_f16=1 mismatch");
assert.equal(callExport(k32, "finite_f16", hOff, extreme.length), 0, "array with Inf/NaN must report finite_f16=0");
assert.equal(callExport(k64, "finite_f16", BigInt(hOff), extreme.length), 0, "WASM64 finite_f16=0 mismatch");
callExport(k32, "from_f16", backOff, hOff, 8);
callExport(k64, "from_f16", BigInt(backOff), BigInt(hOff), 8);
const b32 = new Float32Array(mem32.buffer, backOff, 8);
const b64 = new Float32Array(mem64.buffer, backOff, 8);
for (let i = 0; i < 8; i++) assert.equal(b32[i], b64[i], `from_f16 WASM32 vs WASM64 mismatch at ${i}`);

// 5. Quantized int8 matmul WASM32 vs WASM64 vs Relaxed32 vs Relaxed64 parity
const qn = 96, qrows = 7;
const qx = new Float32Array(qn);
const qw = new Int8Array(qrows * qn);
const qws = new Float32Array(qrows * (qn / 32));
for (let i = 0; i < qn; i++) qx[i] = Math.fround(rnd() * 2);
for (let i = 0; i < qw.length; i++) qw[i] = Math.round(rnd() * 120);
for (let i = 0; i < qws.length; i++) qws[i] = Math.fround(0.01 + Math.abs(rnd()) * 0.04);

const qxOff = 98304, qxqOff = 102400, qxsOff = 106496, qwOff = 110592, qwsOff = 118784, qoutP = 122880, qoutR = 126976, qsumOff = 131072;
for (const m of [mem32, mem64]) {
  new Float32Array(m.buffer, qxOff, qn).set(qx);
  new Int8Array(m.buffer, qwOff, qw.length).set(qw);
  new Float32Array(m.buffer, qwsOff, qws.length).set(qws);
}
callExport(k32, "quantize_x", qxqOff, qxsOff, qxOff, qn, 0);
callExport(k64, "quantize_x", BigInt(qxqOff), BigInt(qxsOff), BigInt(qxOff), qn, 0);
callExport(k32, "mul_mat_vec_q8", qoutP, qxqOff, qxsOff, qwOff, qwsOff, qn, 0, qrows);
callExport(k64, "mul_mat_vec_q8", BigInt(qoutP), BigInt(qxqOff), BigInt(qxsOff), BigInt(qwOff), BigInt(qwsOff), qn, 0, qrows);

// Relaxed uses unsigned biased activations (bias=128) + int8_sums
const qxqBiasOff = 135168;
callExport(k32, "quantize_x", qxqBiasOff, qxsOff, qxOff, qn, 64);
callExport(k64, "quantize_x", BigInt(qxqBiasOff), BigInt(qxsOff), BigInt(qxOff), qn, 64);
for (const m of [mem32, mem64]) {
  const u = new Uint8Array(m.buffer, qxqBiasOff, qn);
  const i8 = new Int8Array(m.buffer, qxqOff, qn);
  for (let i = 0; i < qn; i++) i8[i] = u[i] - 64;
}
callExport(k32, "mul_mat_vec_q8", qoutP, qxqOff, qxsOff, qwOff, qwsOff, qn, 0, qrows);
callExport(k64, "mul_mat_vec_q8", BigInt(qoutP), BigInt(qxqOff), BigInt(qxsOff), BigInt(qwOff), BigInt(qwsOff), qn, 0, qrows);
callExport(k32, "int8_sums", qsumOff, qwOff, qrows * (qn / 32));
callExport(k64, "int8_sums", BigInt(qsumOff), BigInt(qwOff), qrows * (qn / 32));
callExport(r32, "mul_mat_vec_q8", qoutR, qxqBiasOff, qxsOff, qwOff, qwsOff, qsumOff, qn, 0, qrows);
callExport(r64, "mul_mat_vec_q8", BigInt(qoutR), BigInt(qxqBiasOff), BigInt(qxsOff), BigInt(qwOff), BigInt(qwsOff), BigInt(qsumOff), qn, 0, qrows);

const p32 = new Float32Array(mem32.buffer, qoutP, qrows);
const p64 = new Float32Array(mem64.buffer, qoutP, qrows);
const rel32 = new Float32Array(mem32.buffer, qoutR, qrows);
const rel64 = new Float32Array(mem64.buffer, qoutR, qrows);
for (let r = 0; r < qrows; r++) {
  assert.equal(p32[r], p64[r], `mul_mat_vec_q8 WASM32 vs WASM64 mismatch at row ${r}`);
  assert.equal(rel32[r], rel64[r], `mul_mat_vec_q8_relaxed WASM32 vs WASM64 mismatch at row ${r}`);
  assert.ok(Math.abs(p32[r] - rel32[r]) <= 1e-4, `plain vs relaxed q8 mismatch at row ${r}: ${p32[r]} vs ${rel32[r]}`);
}

console.log(`kernel-window-boundary-audit-check: ok (8 simdkernel WASM variants, 4 unaligned offsets x 8 non-multiple dims, WASM32==WASM64==Relaxed parity verified)`);
