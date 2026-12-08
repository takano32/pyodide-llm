// tests/kernels/mxfp4-wasm-check.ts (T886.1.2):
// Verifies WASM SIMD mul_mat_vec_mxfp4 in blockkernel_plain.wasm against both
// Python NumPy (convert/mxfp4.py dequantize_mxfp4_split) and JS matvecMxfp4LikeCpu within 1e-5.
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import { matvecMxfp4LikeCpu } from "../../src/runtime/shaders/mxfp4.ts";
import { built } from "../tree.ts";

function detRand(seed: number) {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s;
  };
}

const wasmBytes = fs.readFileSync(built("blockkernel_plain.wasm"));
const memory = new WebAssembly.Memory({ initial: 16 });
const instance = new WebAssembly.Instance(new WebAssembly.Module(wasmBytes), { env: { memory } });
const mulMatVecMxfp4 = instance.exports.mul_mat_vec_mxfp4 as (
  out: number,
  x: number,
  w: number,
  scales: number,
  n: number,
  row0: number,
  row1: number,
) => void;
assert.equal(typeof mulMatVecMxfp4, "function", "blockkernel_plain.wasm must export mul_mat_vec_mxfp4");

const SHAPES: Array<{ rows: number; cols: number; row0: number; row1: number }> = [
  { rows: 16, cols: 32, row0: 0, row1: 16 },
  { rows: 32, cols: 128, row0: 5, row1: 27 },
  { rows: 12, cols: 256, row0: 0, row1: 12 },
];

const pyCases: Array<{
  rows: number;
  cols: number;
  blocksB64: string;
  scalesB64: string;
  xB64: string;
}> = [];
const wasmOutputs: Float32Array[] = [];
const jsOutputs: Float32Array[] = [];

let seed = 8861;
for (const { rows, cols, row0, row1 } of SHAPES) {
  const rng = detRand(seed++);
  const blocks = new Uint8Array(rows * (cols / 2));
  for (let i = 0; i < blocks.length; i++) blocks[i] = rng() & 0xff;
  const scales = new Uint8Array(rows * (cols / 32));
  for (let i = 0; i < scales.length; i++) {
    // Include normal E8M0 exponents (122..131) plus edge cases 0 and 255
    if (i === 0) scales[i] = 0;
    else if (i === 1) scales[i] = 255;
    else scales[i] = 118 + (rng() % 10);
  }
  const x = new Float32Array(cols);
  for (let i = 0; i < cols; i++) x[i] = Math.fround(((rng() / 0x100000000) - 0.5) * 1.5);

  // Place into Wasm linear memory at 64-byte aligned offsets
  const xAddr = 4096;
  const wAddr = xAddr + Math.ceil(x.byteLength / 64) * 64;
  const sAddr = wAddr + Math.ceil(blocks.byteLength / 64) * 64;
  const outAddr = sAddr + Math.ceil(scales.byteLength / 64) * 64;

  const u8 = new Uint8Array(memory.buffer);
  const f32 = new Float32Array(memory.buffer);
  f32.fill(0, outAddr / 4, outAddr / 4 + rows);
  u8.set(new Uint8Array(x.buffer), xAddr);
  u8.set(blocks, wAddr);
  u8.set(scales, sAddr);

  mulMatVecMxfp4(outAddr, xAddr, wAddr, sAddr, cols, row0, row1);

  const gotFull = new Float32Array(memory.buffer, outAddr, rows).slice();
  // Verify rows outside [row0, row1) were untouched
  for (let r = 0; r < rows; r++) {
    if (r < row0 || r >= row1) assert.equal(gotFull[r], 0, `row ${r} outside [${row0}, ${row1}) must stay 0`);
  }
  wasmOutputs.push(gotFull.slice(row0, row1));

  // JS CPU reference
  const blocksU32 = new Uint32Array(blocks.buffer, blocks.byteOffset, blocks.byteLength / 4);
  const scalesPad = new Uint8Array(Math.ceil(scales.byteLength / 4) * 4);
  scalesPad.set(scales);
  const scalesU32 = new Uint32Array(scalesPad.buffer);
  const jsFull = matvecMxfp4LikeCpu(blocksU32, scalesU32, x, rows, cols);
  jsOutputs.push(jsFull.slice(row0, row1));

  pyCases.push({
    rows,
    cols,
    blocksB64: Buffer.from(blocks).toString("base64"),
    scalesB64: Buffer.from(scales).toString("base64"),
    xB64: Buffer.from(x.buffer).toString("base64"),
  });
}

// Python NumPy reference via convert/mxfp4.py
const pyScript = `
import base64, json, sys
import numpy as np
sys.path.insert(0, "src/python")
from convert.mxfp4 import dequantize_mxfp4_split

cases = json.loads(sys.stdin.read())
out = []
for c in cases:
    rows, cols = c["rows"], c["cols"]
    b = np.frombuffer(base64.b64decode(c["blocksB64"]), dtype=np.uint8).reshape(rows, cols // 2)
    s = np.frombuffer(base64.b64decode(c["scalesB64"]), dtype=np.uint8).reshape(rows, cols // 32)
    x = np.frombuffer(base64.b64decode(c["xB64"]), dtype=np.float32)
    w = dequantize_mxfp4_split(b, s).astype(np.float64)
    y = (w @ x.astype(np.float64)).astype(np.float32)
    out.append(base64.b64encode(y.tobytes()).decode("ascii"))
print(json.dumps(out))
`;
const pyRaw = execFileSync("python3", ["-c", pyScript], { input: JSON.stringify(pyCases), encoding: "utf8" });
const pyB64 = JSON.parse(pyRaw) as string[];

let worstDiff = 0;
for (let i = 0; i < SHAPES.length; i++) {
  const { row0, row1, rows, cols } = SHAPES[i];
  const pyBuf = Buffer.from(pyB64[i], "base64");
  const pyFull = new Float32Array(pyBuf.buffer, pyBuf.byteOffset, pyBuf.byteLength / 4);
  const pySlice = pyFull.slice(row0, row1);
  const wasmSlice = wasmOutputs[i];
  const jsSlice = jsOutputs[i];

  for (let r = 0; r < wasmSlice.length; r++) {
    const dPy = Math.abs(wasmSlice[r] - pySlice[r]) / Math.max(1, Math.abs(pySlice[r]));
    const dJs = Math.abs(wasmSlice[r] - jsSlice[r]) / Math.max(1, Math.abs(jsSlice[r]));
    if (dPy > worstDiff) worstDiff = dPy;
    assert.ok(dPy < 1e-5, `shape ${rows}x${cols} row ${row0 + r}: WASM vs NumPy diff=${dPy}`);
    assert.ok(dJs < 1e-5, `shape ${rows}x${cols} row ${row0 + r}: WASM vs JS diff=${dJs}`);
  }
}

console.log(`mxfp4-wasm-check: ok (3 shapes incl. sliced rows + E8M0 edge exponents matched NumPy & JS within 1e-5; maxDiff=${worstDiff.toExponential(2)})`);
