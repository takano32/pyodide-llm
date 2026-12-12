// tests/kernels/ternary-tail-python-parity-check.ts (T1946):
// Verifies Ternary 1.58-bit (PQ2_0: 32B/128-element codes + f16 scales) across non-16/32-multiple
// row counts (1, 3, 7, 15, 17, 31, 33, 65), arbitrary [r0, r1] canary guards, 1..5 groups/row
// (non-4-multiple group tails: 128, 256, 384, 512, 640), ternary_x byte-exact parity with Python
// engine/packing.py (plus non-ternary rejection), bit-exact WASM32 == WASM64 == Relaxed ==
// Relaxed-i16 parity, non-4-multiple mul_mat_t2 / mul_mat_t2_i16, and Python reference parity.
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "..", "..");
const built = resolve(root, "src/runtime/built");

function callExport(exports: WebAssembly.Exports, name: string, ...args: (number | bigint)[]): unknown {
  const fn = exports[name];
  assert.equal(typeof fn, "function", `missing export ${name}`);
  return Reflect.apply(fn, undefined, args);
}

function makeRng(seedInit: number): () => number {
  let seed = seedInit >>> 0;
  return (): number => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 0x100000000;
  };
}

interface PyTernaryResult {
  packedB64: string;
  scalesF16B64: string;
  refOut: number[];
}

function pyTernaryPackAndRef(
  weightsF32: Float32Array,
  xF32: Float32Array,
  rows: number,
  n: number,
  r0: number,
  r1: number,
): PyTernaryResult {
  const payload = JSON.stringify({
    wB64: Buffer.from(weightsF32.buffer, weightsF32.byteOffset, weightsF32.byteLength).toString("base64"),
    xB64: Buffer.from(xF32.buffer, xF32.byteOffset, xF32.byteLength).toString("base64"),
    rows,
    n,
    r0,
    r1,
  });
  const py = `
import base64, json, sys
import numpy as np
sys.path.insert(0, ${JSON.stringify(resolve(root, "src/python"))})
from engine.packing import ternary, unpack_ternary

req = json.loads(sys.stdin.read())
rows, n, r0, r1 = req["rows"], req["n"], req["r0"], req["r1"]
w = np.frombuffer(base64.b64decode(req["wB64"]), dtype=np.float32).reshape(rows, n)
x = np.frombuffer(base64.b64decode(req["xB64"]), dtype=np.float32)

packed, scales_f16 = ternary(w)
# Also quantize x in groups of 32 identically to quantize_x(..., bias=0)
xg = x.reshape(-1, 32)
xs = np.max(np.abs(xg), axis=1) / 127.0
inv = np.where(xs > 0, 1.0 / xs, 0.0)
xq = np.round(xg * inv[:, None]).astype(np.int32)
x_rec = (xq * xs[:, None]).reshape(n).astype(np.float64)

signs = unpack_ternary(packed).reshape(rows, n).astype(np.float64)
s_f32 = scales_f16.astype(np.float32).reshape(rows, n // 128).astype(np.float64)
w_rec = signs * np.repeat(s_f32, 128, axis=1)
ref = (w_rec[r0:r1] @ x_rec).tolist()

print(json.dumps({
    "packedB64": base64.b64encode(packed.tobytes()).decode("ascii"),
    "scalesF16B64": base64.b64encode(scales_f16.tobytes()).decode("ascii"),
    "refOut": ref,
}))
`;
  const stdout = execFileSync("python3", ["-c", py], { input: payload, encoding: "utf8" });
  const parsed: unknown = JSON.parse(stdout);
  assert.ok(parsed && typeof parsed === "object", "python response must be object");
  const packedB64 = Reflect.get(parsed, "packedB64");
  const scalesF16B64 = Reflect.get(parsed, "scalesF16B64");
  const refOut = Reflect.get(parsed, "refOut");
  assert.equal(typeof packedB64, "string");
  assert.equal(typeof scalesF16B64, "string");
  assert.ok(Array.isArray(refOut));
  return { packedB64, scalesF16B64, refOut };
}

const mem32 = new WebAssembly.Memory({ initial: 64, maximum: 64 });
const mem64 = new WebAssembly.Memory({ initial: 64n, maximum: 64n, address: "i64" });

const p32 = (await WebAssembly.instantiate(readFileSync(resolve(built, "simdkernel_plain.wasm")), { env: { memory: mem32 } })).instance.exports;
const p64 = (await WebAssembly.instantiate(readFileSync(resolve(built, "simdkernel_plain64.wasm")), { env: { memory: mem64 } })).instance.exports;
const r32 = (await WebAssembly.instantiate(readFileSync(resolve(built, "simdkernel_relaxed_plain.wasm")), { env: { memory: mem32 } })).instance.exports;
const r64 = (await WebAssembly.instantiate(readFileSync(resolve(built, "simdkernel_relaxed_plain64.wasm")), { env: { memory: mem64 } })).instance.exports;

const rng = makeRng(0x19460158);
const CANARY = -987654.25;
// Non-16/32-multiple row counts + non-4-multiple group counts (1..5 groups of 128)
const CASES: Array<{ rows: number; n: number; r0: number; r1: number; tokens: number }> = [
  { rows: 1, n: 128, r0: 0, r1: 1, tokens: 1 },
  { rows: 3, n: 256, r0: 1, r1: 3, tokens: 3 },
  { rows: 7, n: 384, r0: 2, r1: 6, tokens: 5 },
  { rows: 15, n: 512, r0: 3, r1: 14, tokens: 7 },
  { rows: 17, n: 640, r0: 5, r1: 16, tokens: 5 },
  { rows: 31, n: 128, r0: 7, r1: 29, tokens: 3 },
  { rows: 33, n: 384, r0: 0, r1: 33, tokens: 5 },
  { rows: 65, n: 640, r0: 11, r1: 59, tokens: 3 },
];

// Representable float16 scales (exact in fp16)
const F16_SCALES = [0.0, 0.0625, 0.125, 0.25, 0.375, 0.5, 0.75, 1.0, 1.5, 2.0];
let maxRefErr = 0;

for (const tc of CASES) {
  const { rows, n, r0, r1, tokens } = tc;
  const ng128 = n >> 7;
  const ng32 = n >> 5;
  const wF32 = new Float32Array(rows * n);
  for (let r = 0; r < rows; r++) {
    for (let g = 0; g < ng128; g++) {
      const s = F16_SCALES[Math.floor(rng() * F16_SCALES.length)];
      const base = r * n + g * 128;
      // Guarantee at least one +/-s when s > 0 so group max equals s
      let hasMax = false;
      for (let i = 0; i < 128; i++) {
        const pick = Math.floor(rng() * 3) - 1; // -1, 0, +1
        wF32[base + i] = pick * s;
        if (pick !== 0) hasMax = true;
      }
      if (s > 0 && !hasMax) wF32[base] = s;
    }
  }
  const xF32 = new Float32Array(n);
  for (let i = 0; i < n; i++) xF32[i] = (rng() - 0.5) * 3.0;

  const pyRes = pyTernaryPackAndRef(wF32, xF32, rows, n, r0, r1);
  const pyPacked = Buffer.from(pyRes.packedB64, "base64");
  const pyScalesF16 = Buffer.from(pyRes.scalesF16B64, "base64");

  const align16 = (v: number): number => (v + 15) & ~15;
  let off = 64;
  const wF32Off = off; off = align16(off + wF32.byteLength);
  const wqOff = off; off = align16(off + rows * (n >> 2));
  const wsF32Off = off; off = align16(off + rows * ng128 * 4);
  const wsF16Off = off; off = align16(off + rows * ng128 * 2);
  const xOff = off; off = align16(off + xF32.byteLength);
  const xqOff = off; off = align16(off + n);
  const xsOff = off; off = align16(off + ng32 * 8); // float32 scales + int32 neg sums
  const outPOff = off; off = align16(off + rows * 4);
  const outROff = off; off = align16(off + rows * 4);
  const outI16Off = off; off = align16(off + rows * 4);
  // Multi-token tile buffers (non-4-multiple tokens)
  const frame = align16(n + ng32 * 8);
  const multiXOff = off; off = align16(off + tokens * frame);
  const outTileOff = off; off = align16(off + tokens * rows * 4);
  const outTileI16Off = off; off = align16(off + tokens * rows * 4);

  for (const m of [mem32, mem64]) {
    new Float32Array(m.buffer, wF32Off, wF32.length).set(wF32);
    new Float32Array(m.buffer, xOff, xF32.length).set(xF32);
    new Float32Array(m.buffer, outPOff, rows).fill(CANARY);
    new Float32Array(m.buffer, outROff, rows).fill(CANARY);
    new Float32Array(m.buffer, outI16Off, rows).fill(CANARY);
    new Float32Array(m.buffer, outTileOff, tokens * rows).fill(CANARY);
    new Float32Array(m.buffer, outTileI16Off, tokens * rows).fill(CANARY);
  }

  // 1) Verify ternary_x byte-exact parity with Python packing.py + to_f16 scales
  const bad32 = callExport(p32, "ternary_x", wqOff, wsF32Off, wF32Off, rows * n);
  const bad64 = callExport(p64, "ternary_x", BigInt(wqOff), BigInt(wsF32Off), BigInt(wF32Off), rows * n);
  assert.equal(bad32, 0, "ternary_x32 rejected valid ternary weights");
  assert.equal(bad64, 0, "ternary_x64 rejected valid ternary weights");
  const badF16_32 = callExport(p32, "to_f16", wsF16Off, wsF32Off, rows * ng128);
  const badF16_64 = callExport(p64, "to_f16", BigInt(wsF16Off), BigInt(wsF32Off), rows * ng128);
  assert.equal(badF16_32, 0);
  assert.equal(badF16_64, 0);

  const wq32 = Buffer.from(mem32.buffer, wqOff, pyPacked.length);
  const wq64 = Buffer.from(mem64.buffer, wqOff, pyPacked.length);
  assert.equal(Buffer.compare(wq32, pyPacked), 0, "ternary_x32 packed bytes != Python packing.ternary");
  assert.equal(Buffer.compare(wq64, pyPacked), 0, "ternary_x64 packed bytes != Python packing.ternary");
  const ws32 = Buffer.from(mem32.buffer, wsF16Off, pyScalesF16.length);
  const ws64 = Buffer.from(mem64.buffer, wsF16Off, pyScalesF16.length);
  assert.equal(Buffer.compare(ws32, pyScalesF16), 0, "ternary_x32 f16 scales != Python halves_of");
  assert.equal(Buffer.compare(ws64, pyScalesF16), 0, "ternary_x64 f16 scales != Python halves_of");

  // 2) Quantize & interleave activations
  callExport(p32, "quantize_x", xqOff, xsOff, xOff, n, 0);
  callExport(p64, "quantize_x", BigInt(xqOff), BigInt(xsOff), BigInt(xOff), n, 0);
  callExport(p32, "interleave", xqOff, xsOff, n);
  callExport(p64, "interleave", BigInt(xqOff), BigInt(xsOff), n);

  // 3) Run plain / relaxed / relaxed_i16 GEMV on WASM32 & WASM64
  callExport(p32, "mul_mat_vec_t2", outPOff, xqOff, xsOff, wqOff, wsF16Off, n, r0, r1, 3);
  callExport(p64, "mul_mat_vec_t2", BigInt(outPOff), BigInt(xqOff), BigInt(xsOff), BigInt(wqOff), BigInt(wsF16Off), n, r0, r1, 3);
  callExport(r32, "mul_mat_vec_t2", outROff, xqOff, xsOff, wqOff, wsF16Off, n, r0, r1, 3);
  callExport(r64, "mul_mat_vec_t2", BigInt(outROff), BigInt(xqOff), BigInt(xsOff), BigInt(wqOff), BigInt(wsF16Off), n, r0, r1, 3);
  callExport(r32, "mul_mat_vec_t2_i16", outI16Off, xqOff, xsOff, wqOff, wsF16Off, n, r0, r1, 3);
  callExport(r64, "mul_mat_vec_t2_i16", BigInt(outI16Off), BigInt(xqOff), BigInt(xsOff), BigInt(wqOff), BigInt(wsF16Off), n, r0, r1, 3);

  const outP32 = new Float32Array(mem32.buffer, outPOff, rows);
  const outP64 = new Float32Array(mem64.buffer, outPOff, rows);
  const outR32 = new Float32Array(mem32.buffer, outROff, rows);
  const outR64 = new Float32Array(mem64.buffer, outROff, rows);
  const outI32 = new Float32Array(mem32.buffer, outI16Off, rows);
  const outI64 = new Float32Array(mem64.buffer, outI16Off, rows);

  for (let r = 0; r < rows; r++) {
    if (r < r0 || r >= r1) {
      assert.equal(outP32[r], CANARY, `t2 plain32 clobbered row ${r}`);
      assert.equal(outP64[r], CANARY, `t2 plain64 clobbered row ${r}`);
      assert.equal(outR32[r], CANARY, `t2 relaxed32 clobbered row ${r}`);
      assert.equal(outR64[r], CANARY, `t2 relaxed64 clobbered row ${r}`);
      assert.equal(outI32[r], CANARY, `t2_i16 relaxed32 clobbered row ${r}`);
      assert.equal(outI64[r], CANARY, `t2_i16 relaxed64 clobbered row ${r}`);
    } else {
      // Plain, Relaxed, and Relaxed-i16 are guaranteed bit-identical
      assert.equal(outP32[r], outP64[r], `t2 plain 32 vs 64 mismatch at row ${r}`);
      assert.equal(outP32[r], outR32[r], `t2 plain vs relaxed32 mismatch at row ${r}`);
      assert.equal(outR32[r], outR64[r], `t2 relaxed 32 vs 64 mismatch at row ${r}`);
      assert.equal(outP32[r], outI32[r], `t2 plain vs relaxed_i16_32 mismatch at row ${r}`);
      assert.equal(outI32[r], outI64[r], `t2_i16 32 vs 64 mismatch at row ${r}`);
      const ref = pyRes.refOut[r - r0];
      const err = Math.abs(outP32[r] - ref) / Math.max(1, Math.abs(ref));
      maxRefErr = Math.max(maxRefErr, err);
      assert.ok(err < 1e-5, `t2 vs Python ref error too high at row ${r}: ${err}`);
    }
  }

  // 4) Non-4-multiple multi-token mul_mat_t2 & mul_mat_t2_i16 (WASM32 & WASM64)
  for (let t = 0; t < tokens; t++) {
    const xt = new Float32Array(n);
    for (let i = 0; i < n; i++) xt[i] = t === 0 ? xF32[i] : (rng() - 0.5) * 2.5;
    const txq = multiXOff + t * frame;
    const txs = txq + n;
    for (const m of [mem32, mem64]) {
      new Float32Array(m.buffer, xOff, n).set(xt);
    }
    callExport(p32, "quantize_x", txq, txs, xOff, n, 0);
    callExport(p64, "quantize_x", BigInt(txq), BigInt(txs), BigInt(xOff), n, 0);
    callExport(p32, "interleave", txq, txs, n);
    callExport(p64, "interleave", BigInt(txq), BigInt(txs), n);
  }
  const osBytes = rows * 4;
  callExport(r32, "mul_mat_t2", outTileOff, multiXOff, multiXOff + n, wqOff, wsF16Off, n, r0, r1, tokens, osBytes, frame, 3);
  callExport(r64, "mul_mat_t2", BigInt(outTileOff), BigInt(multiXOff), BigInt(multiXOff + n), BigInt(wqOff), BigInt(wsF16Off), n, r0, r1, tokens, osBytes, frame, 3);
  callExport(r32, "mul_mat_t2_i16", outTileI16Off, multiXOff, multiXOff + n, wqOff, wsF16Off, n, r0, r1, tokens, osBytes, frame, 3);
  callExport(r64, "mul_mat_t2_i16", BigInt(outTileI16Off), BigInt(multiXOff), BigInt(multiXOff + n), BigInt(wqOff), BigInt(wsF16Off), n, r0, r1, tokens, osBytes, frame, 3);

  const t32 = new Float32Array(mem32.buffer, outTileOff, tokens * rows);
  const t64 = new Float32Array(mem64.buffer, outTileOff, tokens * rows);
  const ti32 = new Float32Array(mem32.buffer, outTileI16Off, tokens * rows);
  const ti64 = new Float32Array(mem64.buffer, outTileI16Off, tokens * rows);
  for (let t = 0; t < tokens; t++) {
    for (let r = 0; r < rows; r++) {
      const idx = t * rows + r;
      if (r < r0 || r >= r1) {
        assert.equal(t32[idx], CANARY, `mul_mat_t2 clobbered (${t},${r})`);
        assert.equal(ti32[idx], CANARY, `mul_mat_t2_i16 clobbered (${t},${r})`);
      } else {
        assert.equal(t32[idx], t64[idx], `mul_mat_t2 32 vs 64 mismatch (${t},${r})`);
        assert.equal(t32[idx], ti32[idx], `mul_mat_t2 vs i16 mismatch (${t},${r})`);
        assert.equal(ti32[idx], ti64[idx], `mul_mat_t2_i16 32 vs 64 mismatch (${t},${r})`);
        if (t === 0) assert.equal(t32[idx], outP32[r], `mul_mat_t2 token 0 != mul_mat_vec_t2 at row ${r}`);
      }
    }
  }
}

// 5) Verify ternary_x rejects non-ternary values
const badInput = new Float32Array(128).fill(1.0);
badInput[77] = 0.5;
new Float32Array(mem32.buffer, 64, 128).set(badInput);
new Float32Array(mem64.buffer, 64, 128).set(badInput);
assert.equal(callExport(p32, "ternary_x", 1024, 2048, 64, 128), 1, "ternary_x32 must reject non-ternary input");
assert.equal(callExport(p64, "ternary_x", 1024n, 2048n, 64n, 128), 1, "ternary_x64 must reject non-ternary input");

console.log(
  `ternary-tail-python-parity-check: ok (${CASES.length} non-multiple cases, ternary_x byte-exact, bit-exact plain==relaxed==i16==WASM64, mul_mat_t2 & Python packing.py parity: max_err=${maxRefErr.toExponential(2)})`,
);
