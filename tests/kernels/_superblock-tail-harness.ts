// tests/kernels/_superblock-tail-harness.ts:
// Shared verification harness for 256-element GGUF superblock formats
// (Q4_K, Q5_K, Q6_K, IQ1_S, IQ2_XXS, IQ3_XXS, IQ4_XS):
// tests non-16/32-multiple row counts (1,3,7,15,17,31,33), arbitrary [r0, r1] slices
// with canary guards, 1..3 superblocks per row (n=256,512,768), multi-token non-4-multiple
// mul_mat_sb (tokens=1,3,5,7), WASM32 == WASM64 == Relaxed bit parity, sb_row dequant parity,
// and exact Python convert/superblocks.py reference parity (< 1e-5).
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";

const BUILT_DIR = path.resolve("src/runtime/built");

export type SuperblockFormat = "Q4_K" | "Q5_K" | "Q6_K" | "IQ1_S" | "IQ2_XXS" | "IQ3_XXS" | "IQ4_XS";

const SB_SPEC: Record<SuperblockFormat, { typeId: number; blockBytes: number; halfOffsets: number[] }> = {
  Q4_K: { typeId: 12, blockBytes: 144, halfOffsets: [0, 2] },
  Q5_K: { typeId: 13, blockBytes: 176, halfOffsets: [0, 2] },
  Q6_K: { typeId: 14, blockBytes: 210, halfOffsets: [208] },
  IQ2_XXS: { typeId: 16, blockBytes: 66, halfOffsets: [0] },
  IQ3_XXS: { typeId: 18, blockBytes: 98, halfOffsets: [0] },
  IQ1_S: { typeId: 19, blockBytes: 50, halfOffsets: [0] },
  IQ4_XS: { typeId: 23, blockBytes: 136, halfOffsets: [0] },
};

const CASES: Array<{ rows: number; n: number; r0: number; r1: number }> = [
  { rows: 1, n: 256, r0: 0, r1: 1 },
  { rows: 3, n: 512, r0: 0, r1: 3 },
  { rows: 7, n: 768, r0: 1, r1: 6 },
  { rows: 15, n: 256, r0: 2, r1: 14 },
  { rows: 17, n: 512, r0: 3, r1: 17 },
  { rows: 31, n: 768, r0: 5, r1: 29 },
  { rows: 33, n: 256, r0: 0, r1: 33 },
];

function callExport(exports: WebAssembly.Exports, name: string, ...args: (number | bigint)[]): unknown {
  const fn = exports[name];
  if (typeof fn !== "function") throw new Error(`missing WASM export: ${name}`);
  return fn(...args);
}

export async function runSuperblockTailParity(format: SuperblockFormat, seedInit: number) {
  const spec = SB_SPEC[format];
  const mem32 = new WebAssembly.Memory({ initial: 64 });
  const mem64 = new WebAssembly.Memory({ initial: 64n, maximum: 64n, address: "i64" });
  const load = async (file: string, memory: WebAssembly.Memory) => {
    const { instance } = await WebAssembly.instantiate(fs.readFileSync(path.join(BUILT_DIR, file)), { env: { memory } });
    return instance.exports;
  };

  const b32 = await load("blockkernel_plain.wasm", mem32);
  const b64 = await load("blockkernel_plain64.wasm", mem64);
  const r32 = await load("blockkernel_relaxed_plain.wasm", mem32);
  const r64 = await load("blockkernel_relaxed_plain64.wasm", mem64);

  let seed = seedInit >>> 0;
  const nextByte = () => ((seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) >>> 24) & 0xff;

  function makeRaw(rows: number, n: number): Uint8Array {
    const blocks = n / 256;
    const raw = new Uint8Array(rows * blocks * spec.blockBytes);
    for (let r = 0; r < rows; r++) {
      for (let b = 0; b < blocks; b++) {
        const p = (r * blocks + b) * spec.blockBytes;
        const fill = r === rows - 1 && rows >= 7 ? 0x00 : r === rows - 2 && rows >= 7 ? 0xff : -1;
        for (let i = 0; i < spec.blockBytes; i++) raw[p + i] = fill >= 0 ? fill : nextByte();
        for (const hOff of spec.halfOffsets) {
          const exp = 10 + (nextByte() % 4);
          const mant = nextByte() | ((nextByte() & 3) << 8);
          const sign = (nextByte() & 1) << 15;
          const h = sign | (exp << 10) | mant;
          raw[p + hOff] = h & 0xff;
          raw[p + hOff + 1] = (h >>> 8) & 0xff;
        }
      }
    }
    return raw;
  }

  const prepared = CASES.map((c) => {
    const xq = new Int8Array(c.n);
    const xs = new Float32Array(c.n / 32);
    for (let i = 0; i < c.n; i++) xq[i] = ((nextByte() % 255) - 127);
    for (let g = 0; g < c.n / 32; g++) xs[g] = Math.fround(0.01 + (nextByte() / 255) * 0.05);
    const raw = makeRaw(c.rows, c.n);
    return { ...c, xq, xs, raw, rawB64: Buffer.from(raw).toString("base64") };
  });

  // Python convert/grids.py + convert/superblocks.py reference decode & float64 matvec
  const pyScript = `
import json, sys, base64
sys.path.insert(0, "src/python")
import numpy as np
from convert.grids import codebooks
from convert.superblocks import SUPERBLOCKS

fmt = sys.argv[1]
_, size, read_fn = SUPERBLOCKS[fmt]
cb_bytes = bytes(codebooks()[0])
cases = json.loads(sys.stdin.read())
out_cases = []
for c in cases:
    rows, n, r0, r1 = c["rows"], c["n"], c["r0"], c["r1"]
    raw = np.frombuffer(base64.b64decode(c["rawB64"]), dtype=np.uint8)
    w_f32 = read_fn(raw).reshape(rows, n).astype(np.float32)
    xq = np.array(c["xq"], dtype=np.int8).reshape(n // 32, 32)
    xs = np.array(c["xs"], dtype=np.float32)
    x_eff = (xq.astype(np.float64) * xs[:, None].astype(np.float64)).reshape(n)
    ref = (w_f32[r0:r1].astype(np.float64) @ x_eff).tolist()
    out_cases.append({
        "ref": ref,
        "row0B64": base64.b64encode(w_f32[0].tobytes()).decode("ascii"),
    })
print(json.dumps({"codebooksB64": base64.b64encode(cb_bytes).decode("ascii"), "cases": out_cases}))
`;

  const pyRes: { codebooksB64: string; cases: Array<{ ref: number[]; row0B64: string }> } = JSON.parse(
    execFileSync("python3", ["-c", pyScript, format], {
      input: JSON.stringify(prepared.map((p) => ({ rows: p.rows, n: p.n, r0: p.r0, r1: p.r1, xq: Array.from(p.xq), xs: Array.from(p.xs), rawB64: p.rawB64 }))),
      encoding: "utf8",
    }).trim(),
  );

  const cbBytes = Buffer.from(pyRes.codebooksB64, "base64");
  const bookOff = 4096;
  const tabOff = 65536;
  for (const m of [mem32, mem64]) new Uint8Array(m.buffer, bookOff, cbBytes.length).set(cbBytes);
  const tabLen32 = callExport(b32, "sb_tables", tabOff, bookOff);
  const tabLen64 = callExport(b64, "sb_tables", BigInt(tabOff), BigInt(bookOff));
  assert.equal(tabLen32, tabLen64, `${format} sb_tables length mismatch 32 vs 64`);
  assert.equal(tabLen32, 34992, `${format} unexpected sb_tables byte count ${tabLen32}`);

  const CANARY = -55555.5;
  let maxRefErr = 0;

  for (let idx = 0; idx < prepared.length; idx++) {
    const { rows, n, r0, r1, xq, xs, raw } = prepared[idx];
    const dec = pyRes.cases[idx];

    const xqOff = 131072;
    const xsOff = 147456; // holds xs (n/8 bytes) + sums_x (n/2 bytes)
    const wOff = 196608;
    const rowFOff = 524288;
    const outPOff = 589824;
    const outROff = 606208;

    for (const m of [mem32, mem64]) {
      new Int8Array(m.buffer, xqOff, n).set(xq);
      new Float32Array(m.buffer, xsOff, n / 32).set(xs);
      new Uint8Array(m.buffer, wOff, raw.length).set(raw);
      new Float32Array(m.buffer, outPOff, rows).fill(CANARY);
      new Float32Array(m.buffer, outROff, rows).fill(CANARY);
    }

    // 1. sb_row dequant parity against Python superblocks.py
    callExport(b32, "sb_row", rowFOff, wOff, tabOff, n, spec.typeId);
    callExport(b64, "sb_row", BigInt(rowFOff), BigInt(wOff), BigInt(tabOff), n, spec.typeId);
    const refRow0Buf = Buffer.from(dec.row0B64, "base64");
    const refRow0 = new Float32Array(refRow0Buf.buffer, refRow0Buf.byteOffset, n);
    const gotRow32 = new Float32Array(mem32.buffer, rowFOff, n);
    const gotRow64 = new Float32Array(mem64.buffer, rowFOff, n);
    for (let i = 0; i < n; i++) {
      assert.equal(gotRow32[i], gotRow64[i], `${format} sb_row WASM32 vs WASM64 mismatch at ${i}`);
      assert.ok(Math.abs(gotRow32[i] - refRow0[i]) <= 1e-6 * Math.max(1, Math.abs(refRow0[i])), `${format} sb_row vs Python mismatch at ${i}: ${gotRow32[i]} vs ${refRow0[i]}`);
    }

    // 2. sums_x + mul_mat_vec_sb across plain32, plain64, relaxed32, relaxed64
    callExport(b32, "sums_x", xsOff, xqOff, n);
    callExport(b64, "sums_x", BigInt(xsOff), BigInt(xqOff), n);
    callExport(b32, "mul_mat_vec_sb", outPOff, xqOff, xsOff, wOff, tabOff, n, r0, r1, spec.typeId);
    callExport(b64, "mul_mat_vec_sb", BigInt(outPOff), BigInt(xqOff), BigInt(xsOff), BigInt(wOff), BigInt(tabOff), n, r0, r1, spec.typeId);
    callExport(r32, "mul_mat_vec_sb", outROff, xqOff, xsOff, wOff, tabOff, n, r0, r1, spec.typeId);
    callExport(r64, "mul_mat_vec_sb", BigInt(outROff), BigInt(xqOff), BigInt(xsOff), BigInt(wOff), BigInt(tabOff), n, r0, r1, spec.typeId);

    const p32 = new Float32Array(mem32.buffer, outPOff, rows);
    const p64 = new Float32Array(mem64.buffer, outPOff, rows);
    const rel32 = new Float32Array(mem32.buffer, outROff, rows);
    const rel64 = new Float32Array(mem64.buffer, outROff, rows);

    const most = Math.max(1, ...dec.ref.map((v) => Math.abs(v)));
    for (let r = 0; r < rows; r++) {
      if (r < r0 || r >= r1) {
        assert.equal(p32[r], CANARY, `${format} plain32 clobbered out-of-range row ${r}`);
        assert.equal(p64[r], CANARY, `${format} plain64 clobbered out-of-range row ${r}`);
        assert.equal(rel32[r], CANARY, `${format} relaxed32 clobbered out-of-range row ${r}`);
        assert.equal(rel64[r], CANARY, `${format} relaxed64 clobbered out-of-range row ${r}`);
      } else {
        assert.equal(p32[r], p64[r], `${format} plain32 vs plain64 mismatch (${rows}x${n} r=${r})`);
        assert.equal(rel32[r], rel64[r], `${format} relaxed32 vs relaxed64 mismatch (${rows}x${n} r=${r})`);
        assert.equal(p32[r], rel32[r], `${format} plain vs relaxed mismatch (${rows}x${n} r=${r})`);
        const err = Math.abs(p32[r] - dec.ref[r - r0]) / most;
        maxRefErr = Math.max(maxRefErr, err);
        assert.ok(err <= 1e-5, `${format} vs Python superblocks.py error too high (${rows}x${n} r=${r}): ${err}`);
      }
    }
  }

  // 3. Multi-token non-4-multiple mul_mat_sb (tokens=1, 3, 5, 7) parity with mul_mat_vec_sb
  const mRows = 7, mN = 512, mFrame = 1024, mStride = 11; // non-multiple row count & output stride
  const mRaw = makeRaw(mRows, mN);
  const mWOff = 700000, mXqBase = 800000, mXsBase = 816384, mOutMat = 850000, mOutVec = 870000;
  new Uint8Array(mem32.buffer, mWOff, mRaw.length).set(mRaw);
  for (const tokens of [1, 3, 5, 7]) {
    for (let t = 0; t < tokens; t++) {
      const txq = new Int8Array(mN);
      const txs = new Float32Array(mN / 32);
      for (let i = 0; i < mN; i++) txq[i] = ((nextByte() % 255) - 127);
      for (let g = 0; g < mN / 32; g++) txs[g] = Math.fround(0.01 + (nextByte() / 255) * 0.04);
      new Int8Array(mem32.buffer, mXqBase + t * mFrame, mN).set(txq);
      new Float32Array(mem32.buffer, mXsBase + t * mFrame, mN / 32).set(txs);
      callExport(b32, "sums_x", mXsBase + t * mFrame, mXqBase + t * mFrame, mN);
    }
    callExport(r32, "mul_mat_sb", mOutMat, mXqBase, mXsBase, mWOff, tabOff, mN, 1, 6, tokens, mStride * 4, mFrame, spec.typeId);
    const matView = new Float32Array(mem32.buffer, mOutMat, tokens * mStride);
    for (let t = 0; t < tokens; t++) {
      callExport(b32, "mul_mat_vec_sb", mOutVec, mXqBase + t * mFrame, mXsBase + t * mFrame, mWOff, tabOff, mN, 1, 6, spec.typeId);
      const vecView = new Float32Array(mem32.buffer, mOutVec, mRows);
      for (let r = 1; r < 6; r++) {
        assert.equal(matView[t * mStride + r], vecView[r], `${format} mul_mat_sb vs mul_mat_vec_sb mismatch (tokens=${tokens}, t=${t}, r=${r})`);
      }
    }
  }

  return { cases: CASES.length, maxRefErr };
}
