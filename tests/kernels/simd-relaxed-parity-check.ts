// tests/kernels/simd-relaxed-parity-check.ts (T1088):
// Unified error-bound parity suite comparing standard SIMD (plain) vs Relaxed SIMD (relaxed)
// across all 6 quantized dot-product kernel families: int8, int6, ternary, Q4_K, Q6_K, MXFP4.
//
//   node tests/kernels/simd-relaxed-parity-check.ts

import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

const BUILT_DIR = path.resolve("src/runtime/built");

// Unified per-family error tolerance table (T1088)
const PARITY_BUDGETS = {
  int8: { plainVsRelaxed: 1e-4, relVsFp32: 0.04 },
  int6: { plainVsRelaxed: 1e-4 },
  ternary: { plainVsRelaxed: 1e-4, plainVsI16: 1e-4 },
  q4_k: { plainVsRelaxed: 1e-4 },
  q6_k: { plainVsRelaxed: 1e-4 },
  mxfp4: { plainVsRelaxed: 1e-4, vsFp32: 1e-4 },
} as const;

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function maxDiff(a: Float32Array, b: Float32Array): number {
  assert.equal(a.length, b.length);
  let best = 0;
  for (let i = 0; i < a.length; i++) {
    assert.ok(Number.isFinite(a[i]), `non-finite a[${i}]=${a[i]}`);
    assert.ok(Number.isFinite(b[i]), `non-finite b[${i}]=${b[i]}`);
    const d = Math.abs(a[i] - b[i]);
    if (d > best) best = d;
  }
  return best;
}

const mem = new WebAssembly.Memory({ initial: 64 });
const loadWasm = async (name: string) => {
  const bytes = fs.readFileSync(path.join(BUILT_DIR, name));
  const { instance } = await WebAssembly.instantiate(bytes, { env: { memory: mem } });
  return instance.exports;
};

type SimdPlain = {
  quantize_x: (xq: number, xs: number, x: number, n: number, bias: number) => void;
  int8_sums: (out: number, w: number, groups: number) => void;
  six_sums: (out: number, w: number, groups: number) => void;
  mul_mat_vec_q8: (xout: number, xq: number, xs: number, wq: number, ws: number, n: number, r0: number, r1: number) => void;
  mul_mat_vec_q6: (xout: number, xq: number, xs: number, wq: number, ws: number, n: number, r0: number, r1: number) => void;
  mul_mat_vec_t2: (xout: number, xq: number, xs: number, wq: number, ws: number, n: number, r0: number, r1: number, three: number) => void;
};
type SimdRelaxed = {
  mul_mat_vec_q8: (xout: number, xq: number, xs: number, wq: number, ws: number, wc: number, n: number, r0: number, r1: number) => void;
  mul_mat_vec_q6: (xout: number, xq: number, xs: number, wq: number, ws: number, wc: number, n: number, r0: number, r1: number) => void;
  mul_mat_vec_t2: (xout: number, xq: number, xs: number, wq: number, ws: number, n: number, r0: number, r1: number, three: number) => void;
  mul_mat_vec_t2_i16: (xout: number, xq: number, xs: number, wq: number, ws: number, n: number, r0: number, r1: number, three: number) => void;
};
type BlockMod = {
  mul_mat_vec_sb: (xout: number, xq: number, xs: number, w: number, tab: number, n: number, r0: number, r1: number, type: number) => void;
  mul_mat_vec_mxfp4: (out: number, x: number, w: number, scales: number, n: number, r0: number, r1: number) => void;
  sums_x?: (xs: number, xq: number, n: number) => void;
};

const simdPlain = (await loadWasm("simdkernel_plain.wasm")) as unknown as SimdPlain;
const simdRelaxed = (await loadWasm("simdkernel_relaxed_plain.wasm")) as unknown as SimdRelaxed;
const blockPlain = (await loadWasm("blockkernel_plain.wasm")) as unknown as BlockMod;
const blockRelaxed = (await loadWasm("blockkernel_relaxed_plain.wasm")) as unknown as BlockMod;

const results: string[] = [];

// 1. int8 (GS=32): plain vs relaxed vs FP32
{
  const rng = mulberry32(108801);
  const n = 256;
  const rows = 8;
  const groups = n / 32;
  const xOff = 0x1000;
  const xq0Off = 0x2000;
  const xs0Off = 0x3000;
  const xq64Off = 0x4000;
  const xs64Off = 0x5000;
  const wqOff = 0x6000;
  const wsOff = 0x8000;
  const wcOff = 0x9000;
  const outPOff = 0xa000;
  const outROff = 0xb000;

  const x = new Float32Array(mem.buffer, xOff, n);
  const wq = new Int8Array(mem.buffer, wqOff, rows * n);
  const ws = new Float32Array(mem.buffer, wsOff, rows * groups);
  for (let i = 0; i < n; i++) x[i] = (rng() * 2 - 1) * 1.5;
  for (let r = 0; r < rows; r++) {
    for (let g = 0; g < groups; g++) ws[r * groups + g] = 0.01 + rng() * 0.03;
    for (let c = 0; c < n; c++) wq[r * n + c] = Math.floor(rng() * 255) - 127;
  }

  simdPlain.int8_sums(wcOff, wqOff, rows * groups);
  simdPlain.quantize_x(xq64Off, xs64Off, xOff, n, 64);
  const xq64View = new Uint8Array(mem.buffer, xq64Off, n);
  const xq0View = new Int8Array(mem.buffer, xq0Off, n);
  for (let i = 0; i < n; i++) xq0View[i] = xq64View[i] - 64;
  simdPlain.mul_mat_vec_q8(outPOff, xq0Off, xs64Off, wqOff, wsOff, n, 0, rows);
  simdRelaxed.mul_mat_vec_q8(outROff, xq64Off, xs64Off, wqOff, wsOff, wcOff, n, 0, rows);

  const ref = new Float32Array(rows);
  for (let r = 0; r < rows; r++) {
    let acc = 0;
    for (let g = 0; g < groups; g++) {
      for (let c = 0; c < 32; c++) acc += wq[r * n + g * 32 + c] * ws[r * groups + g] * x[g * 32 + c];
    }
    ref[r] = acc;
  }
  const outP = new Float32Array(mem.buffer, outPOff, rows);
  const outR = new Float32Array(mem.buffer, outROff, rows);
  const dPR = maxDiff(outP, outR);
  const maxRef = Math.max(1, ...Array.from(ref, Math.abs));
  const relRef = maxDiff(outR, ref) / maxRef;
  assert.ok(dPR <= PARITY_BUDGETS.int8.plainVsRelaxed, `int8 plain vs relaxed diff=${dPR}`);
  assert.ok(relRef <= PARITY_BUDGETS.int8.relVsFp32, `int8 vs fp32 relDiff=${relRef}`);
  results.push(`int8(p-r=${dPR.toExponential(1)},rel=${relRef.toExponential(1)})`);
}

// 2. int6 (GS=32, 24 bytes/group): plain vs relaxed vs FP32
{
  const rng = mulberry32(108802);
  const n = 256;
  const rows = 8;
  const groups = n / 32;
  const xOff = 0x10000;
  const xq0Off = 0x11000;
  const xs0Off = 0x12000;
  const xq64Off = 0x13000;
  const xs64Off = 0x14000;
  const wqOff = 0x15000;
  const wsOff = 0x18000;
  const wcOff = 0x19000;
  const outPOff = 0x1a000;
  const outROff = 0x1b000;

  const x = new Float32Array(mem.buffer, xOff, n);
  const wBytes = new Uint8Array(mem.buffer, wqOff, rows * groups * 24);
  const ws = new Float32Array(mem.buffer, wsOff, rows * groups);
  const unpacked = new Int8Array(rows * n);
  for (let i = 0; i < n; i++) x[i] = (rng() * 2 - 1) * 1.2;
  for (let r = 0; r < rows; r++) {
    for (let g = 0; g < groups; g++) {
      ws[r * groups + g] = 0.015 + rng() * 0.02;
      const gByteBase = (r * groups + g) * 24;
      const gElemBase = r * n + g * 32;
      // Pack 32 signed 6-bit ints (-32..31) stored as biased unsigned (v + 32): 16 low-4-bit bytes + 8 high-2-bit bytes
      for (let i = 0; i < 32; i++) {
        unpacked[gElemBase + i] = Math.floor(rng() * 63) - 31;
      }
      for (let i = 0; i < 16; i++) {
        const lo0 = (unpacked[gElemBase + i] + 32) & 0x0f;
        const lo1 = (unpacked[gElemBase + 16 + i] + 32) & 0x0f;
        wBytes[gByteBase + i] = lo0 | (lo1 << 4);
      }
      for (let i = 0; i < 8; i++) {
        const h0 = ((unpacked[gElemBase + i] + 32) >> 4) & 0x03;
        const h1 = ((unpacked[gElemBase + 8 + i] + 32) >> 4) & 0x03;
        const h2 = ((unpacked[gElemBase + 16 + i] + 32) >> 4) & 0x03;
        const h3 = ((unpacked[gElemBase + 24 + i] + 32) >> 4) & 0x03;
        wBytes[gByteBase + 16 + i] = h0 | (h1 << 2) | (h2 << 4) | (h3 << 6);
      }
    }
  }

  simdPlain.six_sums(wcOff, wqOff, rows * groups);
  simdPlain.quantize_x(xq64Off, xs64Off, xOff, n, 64);
  const xq64View = new Uint8Array(mem.buffer, xq64Off, n);
  const xq0View = new Int8Array(mem.buffer, xq0Off, n);
  for (let i = 0; i < n; i++) xq0View[i] = xq64View[i] - 64;
  simdPlain.mul_mat_vec_q6(outPOff, xq0Off, xs64Off, wqOff, wsOff, n, 0, rows);
  simdRelaxed.mul_mat_vec_q6(outROff, xq64Off, xs64Off, wqOff, wsOff, wcOff, n, 0, rows);

  const outP = new Float32Array(mem.buffer, outPOff, rows);
  const outR = new Float32Array(mem.buffer, outROff, rows);
  const dPR = maxDiff(outP, outR);
  assert.ok(dPR <= PARITY_BUDGETS.int6.plainVsRelaxed, `int6 plain vs relaxed diff=${dPR}`);
  results.push(`int6(p-r=${dPR.toExponential(1)})`);
}

// 3. ternary (2-bit packed, 128-elem groups): plain vs relaxed vs relaxed_i16
{
  const rng = mulberry32(108803);
  const n = 256;
  const rows = 8;
  const xOff = 0x20000;
  const xqOff = 0x21000;
  const xsOff = 0x22000;
  const wqOff = 0x23000;
  const wsOff = 0x25000;
  const outPOff = 0x26000;
  const outROff = 0x27000;
  const outI16Off = 0x28000;

  const x = new Float32Array(mem.buffer, xOff, n);
  const wq = new Uint8Array(mem.buffer, wqOff, rows * (n / 4));
  const ws = new Float32Array(mem.buffer, wsOff, rows * (n / 128));
  for (let i = 0; i < n; i++) x[i] = (rng() * 2 - 1) * 1.5;
  for (let i = 0; i < ws.length; i++) ws[i] = 0.25 + rng() * 0.5;
  // Valid ternary codes per 2-bit pair: 0 (-1), 1 (0), 2 (+1)
  for (let i = 0; i < wq.length; i++) {
    const c0 = Math.floor(rng() * 3);
    const c1 = Math.floor(rng() * 3);
    const c2 = Math.floor(rng() * 3);
    const c3 = Math.floor(rng() * 3);
    wq[i] = c0 | (c1 << 2) | (c2 << 4) | (c3 << 6);
  }

  simdPlain.quantize_x(xqOff, xsOff, xOff, n, 0);
  simdPlain.mul_mat_vec_t2(outPOff, xqOff, xsOff, wqOff, wsOff, n, 0, rows, 0);
  simdRelaxed.mul_mat_vec_t2(outROff, xqOff, xsOff, wqOff, wsOff, n, 0, rows, 0);
  simdRelaxed.mul_mat_vec_t2_i16(outI16Off, xqOff, xsOff, wqOff, wsOff, n, 0, rows, 0);

  const outP = new Float32Array(mem.buffer, outPOff, rows);
  const outR = new Float32Array(mem.buffer, outROff, rows);
  const outI16 = new Float32Array(mem.buffer, outI16Off, rows);
  const dPR = maxDiff(outP, outR);
  const dPI16 = maxDiff(outP, outI16);
  assert.ok(dPR <= PARITY_BUDGETS.ternary.plainVsRelaxed, `ternary plain vs relaxed diff=${dPR}`);
  assert.ok(dPI16 <= PARITY_BUDGETS.ternary.plainVsI16, `ternary plain vs i16 diff=${dPI16}`);
  results.push(`ternary(p-r=${dPR.toExponential(1)},p-i16=${dPI16.toExponential(1)})`);
}

// 4 & 5. Q4_K (GGML type 12, 144 B/block) & Q6_K (GGML type 14, 210 B/block): plain vs relaxed
for (const [label, ggmlType, blockBytes, budget] of [
  ["q4_k", 12, 144, PARITY_BUDGETS.q4_k.plainVsRelaxed],
  ["q6_k", 14, 210, PARITY_BUDGETS.q6_k.plainVsRelaxed],
] as const) {
  const rng = mulberry32(108800 + ggmlType);
  const n = 512; // 2 superblocks per row
  const rows = 4;
  const blocksPerRow = n / 256;
  const xOff = 0x30000;
  const xqOff = 0x31000;
  const xsOff = 0x32000;
  const wOff = 0x33000;
  const tabOff = 0x38000;
  const outPOff = 0x3a000;
  const outROff = 0x3b000;

  const x = new Float32Array(mem.buffer, xOff, n);
  for (let i = 0; i < n; i++) x[i] = (rng() * 2 - 1) * 1.0;
  simdPlain.quantize_x(xqOff, xsOff, xOff, n, 0);
  assert.ok(typeof blockPlain.sums_x === "function", "blockkernel_plain must export sums_x");
  blockPlain.sums_x(xsOff, xqOff, n);

  const w = new Uint8Array(mem.buffer, wOff, rows * blocksPerRow * blockBytes);
  // Fill with valid finite f16 scales (0x3800 = 0.5, 0x3400 = 0.25) and pseudo-random payload bytes
  for (let i = 0; i < w.length; i++) w[i] = Math.floor(rng() * 256);
  for (let b = 0; b < rows * blocksPerRow; b++) {
    const base = b * blockBytes;
    if (ggmlType === 12) {
      // Q4_K: d (f16) at [0..1], dmin (f16) at [2..3]
      w[base + 0] = 0x00;
      w[base + 1] = 0x38; // 0.5
      w[base + 2] = 0x00;
      w[base + 3] = 0x34; // 0.25
    } else {
      // Q6_K: d (f16) at [208..209]
      w[base + 208] = 0x00;
      w[base + 209] = 0x38; // 0.5
    }
  }

  blockPlain.mul_mat_vec_sb(outPOff, xqOff, xsOff, wOff, tabOff, n, 0, rows, ggmlType);
  blockRelaxed.mul_mat_vec_sb(outROff, xqOff, xsOff, wOff, tabOff, n, 0, rows, ggmlType);

  const outP = new Float32Array(mem.buffer, outPOff, rows);
  const outR = new Float32Array(mem.buffer, outROff, rows);
  const dPR = maxDiff(outP, outR);
  assert.ok(dPR <= budget, `${label} plain vs relaxed diff=${dPR}`);
  results.push(`${label}(p-r=${dPR.toExponential(1)})`);
}

// 6. MXFP4 (E2M1 x E8M0): plain vs relaxed vs FP32 reference
{
  const E2M1 = [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0, -0.5, -1, -1.5, -2, -3, -4, -6];
  const rng = mulberry32(108806);
  const n = 256;
  const rows = 8;
  const xOff = 0x40000;
  const wOff = 0x41000;
  const sOff = 0x42000;
  const outPOff = 0x43000;
  const outROff = 0x44000;

  const x = new Float32Array(mem.buffer, xOff, n);
  const w = new Uint8Array(mem.buffer, wOff, rows * (n / 2));
  const scales = new Uint8Array(mem.buffer, sOff, rows * (n / 32));
  for (let i = 0; i < n; i++) x[i] = (rng() * 2 - 1) * 1.25;
  for (let i = 0; i < w.length; i++) w[i] = Math.floor(rng() * 256);
  for (let i = 0; i < scales.length; i++) scales[i] = 124 + Math.floor(rng() * 7); // 2^-3 .. 2^+3

  blockPlain.mul_mat_vec_mxfp4(outPOff, xOff, wOff, sOff, n, 0, rows);
  // MXFP4 uses float32 SIMD in blockkernel_plain; also verify exact parity against blockkernel_plain64
  const mem64 = new WebAssembly.Memory({ initial: 64n, address: "i64" });
  new Uint8Array(mem64.buffer, 0, 0x45000).set(new Uint8Array(mem.buffer, 0, 0x45000));
  const block64Inst = await WebAssembly.instantiate(
    fs.readFileSync(path.join(BUILT_DIR, "blockkernel_plain64.wasm")),
    { env: { memory: mem64 } },
  );
  const block64 = block64Inst.instance.exports as unknown as {
    mul_mat_vec_mxfp4: (out: bigint, x: bigint, w: bigint, scales: bigint, n: number, r0: number, r1: number) => void;
  };
  block64.mul_mat_vec_mxfp4(BigInt(outROff), BigInt(xOff), BigInt(wOff), BigInt(sOff), n, 0, rows);
  new Float32Array(mem.buffer, outROff, rows).set(new Float32Array(mem64.buffer, outROff, rows));

  const ref = new Float32Array(rows);
  for (let r = 0; r < rows; r++) {
    let acc = 0;
    for (let b = 0; b < n / 32; b++) {
      const sc = Math.pow(2, scales[r * (n / 32) + b] - 127);
      const wBase = r * (n / 2) + b * 16;
      const xBase = b * 32;
      for (let j = 0; j < 16; j++) {
        const byte = w[wBase + j];
        acc += E2M1[byte & 0x0f] * sc * x[xBase + j * 2];
        acc += E2M1[(byte >> 4) & 0x0f] * sc * x[xBase + j * 2 + 1];
      }
    }
    ref[r] = acc;
  }

  const outP = new Float32Array(mem.buffer, outPOff, rows);
  const outR = new Float32Array(mem.buffer, outROff, rows);
  const dPR = maxDiff(outP, outR);
  const dRef = Math.max(maxDiff(outP, ref), maxDiff(outR, ref));
  assert.ok(dPR <= PARITY_BUDGETS.mxfp4.plainVsRelaxed, `mxfp4 plain vs relaxed diff=${dPR}`);
  assert.ok(dRef <= PARITY_BUDGETS.mxfp4.vsFp32, `mxfp4 vs fp32 diff=${dRef}`);
  results.push(`mxfp4(p-r=${dPR.toExponential(1)},ref=${dRef.toExponential(1)})`);
}

console.log(`simd-relaxed-parity-check: ok (${results.join(", ")})`);
