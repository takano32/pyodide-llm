// tests/kernels/mxfp4-tail-python-parity-check.ts (T1948):
// Verifies OCP MXFP4 (FP4 E2M1 + E8M0 shared exponent, 32-element blocks) mul_mat_vec_mxfp4
// across non-16/32-multiple row counts (1, 3, 7, 15, 17, 31, 33, 65), non-4-multiple block counts
// (1, 2, 3, 5, 7 blocks/row => n = 32, 64, 96, 160, 224), arbitrary [r0, r1] canary guards,
// edge E8M0 exponents (0, 255, 127, small/large), all 16 E2M1 nibble codes, bit-exact
// blockkernel plain == shared == plain64 == shared64 parity, and Python convert/mxfp4.py parity.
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

function pyMxfp4Ref(
  wBytes: Uint8Array,
  scalesBytes: Uint8Array,
  xF32: Float32Array,
  rows: number,
  n: number,
  r0: number,
  r1: number,
): number[] {
  const payload = JSON.stringify({
    wB64: Buffer.from(wBytes.buffer, wBytes.byteOffset, wBytes.byteLength).toString("base64"),
    sB64: Buffer.from(scalesBytes.buffer, scalesBytes.byteOffset, scalesBytes.byteLength).toString("base64"),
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
from convert.mxfp4 import dequantize_mxfp4_split, dequantize_mxfp4_interleaved

req = json.loads(sys.stdin.read())
rows, n, r0, r1 = req["rows"], req["n"], req["r0"], req["r1"]
nb = n // 32
w_u8 = np.frombuffer(base64.b64decode(req["wB64"]), dtype=np.uint8).reshape(rows, nb * 16)
s_u8 = np.frombuffer(base64.b64decode(req["sB64"]), dtype=np.uint8).reshape(rows, nb)
x = np.frombuffer(base64.b64decode(req["xB64"]), dtype=np.float32)

dec_split = dequantize_mxfp4_split(w_u8, s_u8)
interleaved = np.concatenate([s_u8.reshape(-1, 1), w_u8.reshape(-1, 16)], axis=1).tobytes()
dec_inter = dequantize_mxfp4_interleaved(interleaved).reshape(rows, n)
assert np.array_equal(dec_split, dec_inter), "split vs interleaved MXFP4 mismatch"

ref = (dec_split[r0:r1].astype(np.float64) @ x.astype(np.float64)).tolist()
print(json.dumps({"ref": ref}))
`;
  const stdout = execFileSync("python3", ["-c", py], { input: payload, encoding: "utf8" });
  const parsed: unknown = JSON.parse(stdout);
  assert.ok(parsed && typeof parsed === "object");
  const ref = Reflect.get(parsed, "ref");
  assert.ok(Array.isArray(ref));
  return ref;
}

const mem32 = new WebAssembly.Memory({ initial: 64, maximum: 64 });
const memS32 = new WebAssembly.Memory({ initial: 64, maximum: 64, shared: true });
const mem64 = new WebAssembly.Memory({ initial: 64n, maximum: 64n, address: "i64" });
const memS64 = new WebAssembly.Memory({ initial: 64n, maximum: 64n, address: "i64", shared: true });

const b32 = (await WebAssembly.instantiate(readFileSync(resolve(built, "blockkernel_plain.wasm")), { env: { memory: mem32 } })).instance.exports;
const bs32 = (await WebAssembly.instantiate(readFileSync(resolve(built, "blockkernel_shared.wasm")), { env: { memory: memS32 } })).instance.exports;
const b64 = (await WebAssembly.instantiate(readFileSync(resolve(built, "blockkernel_plain64.wasm")), { env: { memory: mem64 } })).instance.exports;
const bs64 = (await WebAssembly.instantiate(readFileSync(resolve(built, "blockkernel_shared64.wasm")), { env: { memory: memS64 } })).instance.exports;

const rng = makeRng(0x1948e201);
const CANARY = -987654.25;
const CASES: Array<{ rows: number; nb: number; r0: number; r1: number }> = [
  { rows: 1, nb: 1, r0: 0, r1: 1 },
  { rows: 3, nb: 2, r0: 1, r1: 3 },
  { rows: 7, nb: 3, r0: 2, r1: 6 },
  { rows: 15, nb: 5, r0: 3, r1: 14 },
  { rows: 17, nb: 7, r0: 5, r1: 16 },
  { rows: 31, nb: 1, r0: 7, r1: 29 },
  { rows: 33, nb: 3, r0: 0, r1: 33 },
  { rows: 65, nb: 5, r0: 11, r1: 59 },
];

const EXP_POOL = [0, 255, 121, 123, 125, 126, 127, 128, 129, 130];
let maxRefErr = 0;

for (const tc of CASES) {
  const { rows, nb, r0, r1 } = tc;
  const n = nb * 32;
  const wBytes = new Uint8Array(rows * nb * 16);
  const sBytes = new Uint8Array(rows * nb);
  for (let i = 0; i < wBytes.length; i++) {
    if (i < 16) {
      wBytes[i] = (i & 0x0f) | (((15 - i) & 0x0f) << 4);
    } else {
      wBytes[i] = Math.floor(rng() * 256);
    }
  }
  for (let i = 0; i < sBytes.length; i++) {
    sBytes[i] = EXP_POOL[Math.floor(rng() * EXP_POOL.length)];
  }
  sBytes[r0 * nb] = 127;
  if (nb >= 2) sBytes[r0 * nb + 1] = 255;
  if (nb >= 3) sBytes[r0 * nb + 2] = 0;

  const xF32 = new Float32Array(n);
  for (let i = 0; i < n; i++) xF32[i] = (rng() - 0.5) * 3.0;

  const pyRef = pyMxfp4Ref(wBytes, sBytes, xF32, rows, n, r0, r1);

  const align16 = (v: number): number => (v + 15) & ~15;
  let off = 64;
  const xOff = off; off = align16(off + xF32.byteLength);
  const wOff = off; off = align16(off + wBytes.byteLength);
  const sOff = off; off = align16(off + sBytes.byteLength);
  const outOff = off; off = align16(off + rows * 4);

  for (const m of [mem32, memS32, mem64, memS64]) {
    new Float32Array(m.buffer, xOff, n).set(xF32);
    new Uint8Array(m.buffer, wOff, wBytes.length).set(wBytes);
    new Uint8Array(m.buffer, sOff, sBytes.length).set(sBytes);
    new Float32Array(m.buffer, outOff, rows).fill(CANARY);
  }

  callExport(b32, "mul_mat_vec_mxfp4", outOff, xOff, wOff, sOff, n, r0, r1);
  callExport(bs32, "mul_mat_vec_mxfp4", outOff, xOff, wOff, sOff, n, r0, r1);
  callExport(b64, "mul_mat_vec_mxfp4", BigInt(outOff), BigInt(xOff), BigInt(wOff), BigInt(sOff), n, r0, r1);
  callExport(bs64, "mul_mat_vec_mxfp4", BigInt(outOff), BigInt(xOff), BigInt(wOff), BigInt(sOff), n, r0, r1);

  const p32 = new Float32Array(mem32.buffer, outOff, rows);
  const s32 = new Float32Array(memS32.buffer, outOff, rows);
  const p64 = new Float32Array(mem64.buffer, outOff, rows);
  const s64 = new Float32Array(memS64.buffer, outOff, rows);

  for (let r = 0; r < rows; r++) {
    if (r < r0 || r >= r1) {
      assert.equal(p32[r], CANARY, `mxfp4 plain32 clobbered row ${r}`);
      assert.equal(s32[r], CANARY, `mxfp4 shared32 clobbered row ${r}`);
      assert.equal(p64[r], CANARY, `mxfp4 plain64 clobbered row ${r}`);
      assert.equal(s64[r], CANARY, `mxfp4 shared64 clobbered row ${r}`);
    } else {
      assert.equal(p32[r], s32[r], `mxfp4 plain32 vs shared32 mismatch at row ${r}`);
      assert.equal(p32[r], p64[r], `mxfp4 plain32 vs plain64 mismatch at row ${r}`);
      assert.equal(p64[r], s64[r], `mxfp4 plain64 vs shared64 mismatch at row ${r}`);
      const ref = pyRef[r - r0];
      const err = Math.abs(p32[r] - ref) / Math.max(1, Math.abs(ref));
      maxRefErr = Math.max(maxRefErr, err);
      assert.ok(err < 1e-5, `mxfp4 vs Python mxfp4.py ref error too high at row ${r}: ${err}`);
    }
  }
}

console.log(
  `mxfp4-tail-python-parity-check: ok (${CASES.length} non-multiple cases, E8M0 edge exponents, bit-exact plain==shared==plain64==shared64 & Python convert/mxfp4.py parity: max_err=${maxRefErr.toExponential(2)})`,
);
