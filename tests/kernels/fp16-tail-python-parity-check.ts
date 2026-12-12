// tests/kernels/fp16-tail-python-parity-check.ts (T1949):
// Verifies FP16 original weights path (to_f16, from_f16, finite_f16, and mul_mat_vec_f32 on
// FP16-decoded weights) across non-16/32-multiple row & column sizes (1, 3, 7, 15, 17, 31, 33, 65),
// arbitrary [r0, r1] canary guards, subnormals/ties-to-even/Inf/NaN tail detection, bit-exact
// plain == shared == plain64 == shared64 parity, and Python NumPy float16 parity.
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

interface PyFp16Result {
  wF16B64: string;
  wDecB64: string;
  refOut: number[];
}

function pyFp16Ref(
  wF32: Float32Array,
  xF32: Float32Array,
  rows: number,
  n: number,
  r0: number,
  r1: number,
): PyFp16Result {
  const payload = JSON.stringify({
    wB64: Buffer.from(wF32.buffer, wF32.byteOffset, wF32.byteLength).toString("base64"),
    xB64: Buffer.from(xF32.buffer, xF32.byteOffset, xF32.byteLength).toString("base64"),
    rows,
    n,
    r0,
    r1,
  });
  const py = `
import base64, json, sys
import numpy as np

req = json.loads(sys.stdin.read())
rows, n, r0, r1 = req["rows"], req["n"], req["r0"], req["r1"]
w = np.frombuffer(base64.b64decode(req["wB64"]), dtype=np.float32).reshape(rows, n)
x = np.frombuffer(base64.b64decode(req["xB64"]), dtype=np.float32)

w_f16 = w.astype(np.float16)
w_dec = w_f16.astype(np.float32)
ref = (w_dec[r0:r1].astype(np.float64) @ x.astype(np.float64)).tolist()

print(json.dumps({
    "wF16B64": base64.b64encode(w_f16.tobytes()).decode("ascii"),
    "wDecB64": base64.b64encode(w_dec.tobytes()).decode("ascii"),
    "refOut": ref,
}))
`;
  const stdout = execFileSync("python3", ["-c", py], { input: payload, encoding: "utf8" });
  const parsed: unknown = JSON.parse(stdout);
  assert.ok(parsed && typeof parsed === "object");
  const wF16B64 = Reflect.get(parsed, "wF16B64");
  const wDecB64 = Reflect.get(parsed, "wDecB64");
  const refOut = Reflect.get(parsed, "refOut");
  assert.equal(typeof wF16B64, "string");
  assert.equal(typeof wDecB64, "string");
  assert.ok(Array.isArray(refOut));
  return { wF16B64, wDecB64, refOut };
}

const mem32 = new WebAssembly.Memory({ initial: 64, maximum: 64 });
const memS32 = new WebAssembly.Memory({ initial: 64, maximum: 64, shared: true });
const mem64 = new WebAssembly.Memory({ initial: 64n, maximum: 64n, address: "i64" });
const memS64 = new WebAssembly.Memory({ initial: 64n, maximum: 64n, address: "i64", shared: true });

const k32 = (await WebAssembly.instantiate(readFileSync(resolve(built, "simdkernel_plain.wasm")), { env: { memory: mem32 } })).instance.exports;
const ks32 = (await WebAssembly.instantiate(readFileSync(resolve(built, "simdkernel_shared.wasm")), { env: { memory: memS32 } })).instance.exports;
const k64 = (await WebAssembly.instantiate(readFileSync(resolve(built, "simdkernel_plain64.wasm")), { env: { memory: mem64 } })).instance.exports;
const ks64 = (await WebAssembly.instantiate(readFileSync(resolve(built, "simdkernel_shared64.wasm")), { env: { memory: memS64 } })).instance.exports;

const rng = makeRng(0x1949f160);
const CANARY = -987654.25;
const U16_CANARY = 0xbeef;

// Non-16/32-multiple rows AND non-16/32-multiple columns!
const CASES: Array<{ rows: number; n: number; r0: number; r1: number }> = [
  { rows: 1, n: 1, r0: 0, r1: 1 },
  { rows: 3, n: 3, r0: 1, r1: 3 },
  { rows: 7, n: 7, r0: 2, r1: 6 },
  { rows: 15, n: 15, r0: 3, r1: 14 },
  { rows: 17, n: 17, r0: 5, r1: 16 },
  { rows: 31, n: 31, r0: 7, r1: 29 },
  { rows: 33, n: 33, r0: 0, r1: 33 },
  { rows: 65, n: 65, r0: 11, r1: 59 },
];

// Edge FP16 values: zero, -0, smallest subnormal (2^-24), subnormal boundary, ties-to-even, 65504
const EDGE_VALS = [0.0, -0.0, 5.960464477539063e-8, -5.960464477539063e-8, 6.103515625e-5, 1.00048828125, 1.00146484375, -65504.0, 65504.0];
let maxRefErr = 0;

for (const tc of CASES) {
  const { rows, n, r0, r1 } = tc;
  const total = rows * n;
  const wF32 = new Float32Array(total);
  for (let i = 0; i < total; i++) {
    if (i < EDGE_VALS.length) {
      wF32[i] = EDGE_VALS[i];
    } else {
      wF32[i] = (rng() - 0.5) * 4.0;
    }
  }
  const xF32 = new Float32Array(n);
  for (let i = 0; i < n; i++) xF32[i] = (rng() - 0.5) * 2.0;

  const pyRes = pyFp16Ref(wF32, xF32, rows, n, r0, r1);
  const pyF16 = Buffer.from(pyRes.wF16B64, "base64");
  const pyDec = Buffer.from(pyRes.wDecB64, "base64");

  const align16 = (v: number): number => (v + 15) & ~15;
  let off = 64;
  const wSrcOff = off; off = align16(off + wF32.byteLength);
  const wF16Off = off; off = align16(off + (total + 4) * 2); // +4 tail canary slots
  const wDecOff = off; off = align16(off + (total + 4) * 4); // +4 tail canary slots
  const xOff = off; off = align16(off + xF32.byteLength);
  const outOff = off; off = align16(off + rows * 4);

  for (const m of [mem32, memS32, mem64, memS64]) {
    new Float32Array(m.buffer, wSrcOff, total).set(wF32);
    new Uint16Array(m.buffer, wF16Off, total + 4).fill(U16_CANARY);
    new Float32Array(m.buffer, wDecOff, total + 4).fill(CANARY);
    new Float32Array(m.buffer, xOff, n).set(xF32);
    new Float32Array(m.buffer, outOff, rows).fill(CANARY);
  }

  // 1) to_f16 + finite_f16 + from_f16 across all 4 binaries
  assert.equal(callExport(k32, "to_f16", wF16Off, wSrcOff, total), 0);
  assert.equal(callExport(ks32, "to_f16", wF16Off, wSrcOff, total), 0);
  assert.equal(callExport(k64, "to_f16", BigInt(wF16Off), BigInt(wSrcOff), total), 0);
  assert.equal(callExport(ks64, "to_f16", BigInt(wF16Off), BigInt(wSrcOff), total), 0);

  assert.equal(callExport(k32, "finite_f16", wF16Off, total), 1);
  assert.equal(callExport(k64, "finite_f16", BigInt(wF16Off), total), 1);

  callExport(k32, "from_f16", wDecOff, wF16Off, total);
  callExport(ks32, "from_f16", wDecOff, wF16Off, total);
  callExport(k64, "from_f16", BigInt(wDecOff), BigInt(wF16Off), total);
  callExport(ks64, "from_f16", BigInt(wDecOff), BigInt(wF16Off), total);

  // Check byte-exact to_f16 and from_f16 parity with Python NumPy + tail canaries untouched
  for (const m of [mem32, memS32, mem64, memS64]) {
    const gotF16 = Buffer.from(m.buffer, wF16Off, total * 2);
    const gotDec = Buffer.from(m.buffer, wDecOff, total * 4);
    assert.equal(Buffer.compare(gotF16, pyF16), 0, `to_f16 bytes != Python float16 (rows=${rows}, n=${n})`);
    assert.equal(Buffer.compare(gotDec, pyDec), 0, `from_f16 bytes != Python float16->float32 (rows=${rows}, n=${n})`);
    const tailU16 = new Uint16Array(m.buffer, wF16Off + total * 2, 4);
    const tailF32 = new Float32Array(m.buffer, wDecOff + total * 4, 4);
    for (let k = 0; k < 4; k++) {
      assert.equal(tailU16[k], U16_CANARY, `to_f16 clobbered tail slot ${k}`);
      assert.equal(tailF32[k], CANARY, `from_f16 clobbered tail slot ${k}`);
    }
  }

  // 2) mul_mat_vec_f32 on FP16-decoded weights
  callExport(k32, "mul_mat_vec_f32", outOff, xOff, wDecOff, n, r0, r1);
  callExport(ks32, "mul_mat_vec_f32", outOff, xOff, wDecOff, n, r0, r1);
  callExport(k64, "mul_mat_vec_f32", BigInt(outOff), BigInt(xOff), BigInt(wDecOff), n, r0, r1);
  callExport(ks64, "mul_mat_vec_f32", BigInt(outOff), BigInt(xOff), BigInt(wDecOff), n, r0, r1);

  const p32 = new Float32Array(mem32.buffer, outOff, rows);
  const s32 = new Float32Array(memS32.buffer, outOff, rows);
  const p64 = new Float32Array(mem64.buffer, outOff, rows);
  const s64 = new Float32Array(memS64.buffer, outOff, rows);

  for (let r = 0; r < rows; r++) {
    if (r < r0 || r >= r1) {
      assert.equal(p32[r], CANARY, `fp16->f32 plain32 clobbered row ${r}`);
      assert.equal(s32[r], CANARY, `fp16->f32 shared32 clobbered row ${r}`);
      assert.equal(p64[r], CANARY, `fp16->f32 plain64 clobbered row ${r}`);
      assert.equal(s64[r], CANARY, `fp16->f32 shared64 clobbered row ${r}`);
    } else {
      assert.equal(p32[r], s32[r], `fp16->f32 plain32 vs shared32 mismatch at row ${r}`);
      assert.equal(p32[r], p64[r], `fp16->f32 plain32 vs plain64 mismatch at row ${r}`);
      assert.equal(p64[r], s64[r], `fp16->f32 plain64 vs shared64 mismatch at row ${r}`);
      const ref = pyRes.refOut[r - r0];
      const err = Math.abs(p32[r] - ref) / Math.max(1, Math.abs(ref));
      maxRefErr = Math.max(maxRefErr, err);
      assert.ok(err < 1e-6, `fp16->f32 vs Python float16 ref error too high at row ${r}: ${err}`);
    }
  }
}

// 3) Verify finite_f16 & to_f16 detect Inf/NaN in BOTH SIMD body and non-8-multiple scalar tail
for (const tailLen of [1, 7, 9, 15, 17]) {
  const f32Arr = new Float32Array(tailLen).fill(1.0);
  f32Arr[tailLen - 1] = Number.NaN;
  new Float32Array(mem32.buffer, 64, tailLen).set(f32Arr);
  new Float32Array(mem64.buffer, 64, tailLen).set(f32Arr);
  assert.equal(callExport(k32, "to_f16", 1024, 64, tailLen), 1, `to_f16(32) missed tail NaN at len=${tailLen}`);
  assert.equal(callExport(k64, "to_f16", 1024n, 64n, tailLen), 1, `to_f16(64) missed tail NaN at len=${tailLen}`);
  assert.equal(callExport(k32, "finite_f16", 1024, tailLen), 0, `finite_f16(32) missed tail Inf/NaN at len=${tailLen}`);
  assert.equal(callExport(k64, "finite_f16", 1024n, tailLen), 0, `finite_f16(64) missed tail Inf/NaN at len=${tailLen}`);
}

console.log(
  `fp16-tail-python-parity-check: ok (${CASES.length} non-multiple row/col cases, byte-exact to_f16/from_f16, finite_f16 tail NaN guard, bit-exact plain==shared==plain64==shared64 & Python NumPy float16 parity: max_err=${maxRefErr.toExponential(2)})`,
);
