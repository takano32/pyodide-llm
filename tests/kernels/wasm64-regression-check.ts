// tests/kernels/wasm64-regression-check.ts (T947.2):
// - T947.2.1: >4 GiB virtual-offset BigInt pointer regression for mul_mat_vec_f32 & mul_mat_vec_q8
// - T947.2.2: >4 GiB virtual-offset BigInt pointer regression for flash_attn, flash_attn_capped & blockkernel mul_mat_vec_mxfp4
// - T947.2.3: kernels/wasm64.ts AssemblyScript transform contract & binary Memory64/i64-pointer inspection
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("../..", import.meta.url));
const builtDir = path.join(root, "src/runtime/built");

function readU32Leb(buf: Uint8Array, pos: number): [number, number] {
  let val = 0;
  let shift = 0;
  let p = pos;
  while (true) {
    const b = buf[p++];
    val |= (b & 0x7f) << shift;
    shift += 7;
    if ((b & 0x80) === 0) return [val, p];
  }
}

function readU64Leb(buf: Uint8Array, pos: number): [bigint, number] {
  let val = 0n;
  let shift = 0n;
  let p = pos;
  while (true) {
    const b = buf[p++];
    val |= BigInt(b & 0x7f) << shift;
    shift += 7n;
    if ((b & 0x80) === 0) return [val, p];
  }
}

type WasmInspection = {
  memoryFlags: number;
  memoryInitial: bigint;
  memoryMax: bigint | null;
  typeParams: number[][];
  funcTypes: number[];
  exports: Map<string, number>;
};

function inspectWasm64Binary(buf: Uint8Array): WasmInspection {
  assert.equal(buf[0], 0x00);
  assert.equal(buf[1], 0x61);
  assert.equal(buf[2], 0x73);
  assert.equal(buf[3], 0x6d);

  let pos = 8;
  let memoryFlags = -1;
  let memoryInitial = 0n;
  let memoryMax: bigint | null = null;
  const typeParams: number[][] = [];
  const funcTypes: number[] = [];
  const exports = new Map<string, number>();

  while (pos < buf.length) {
    const secId = buf[pos++];
    const [secSize, secStart] = readU32Leb(buf, pos);
    const secEnd = secStart + secSize;
    let p = secStart;

    if (secId === 1) {
      const [count, next] = readU32Leb(buf, p);
      p = next;
      for (let i = 0; i < count; i++) {
        assert.equal(buf[p++], 0x60, "expected functype 0x60");
        const [nParams, p2] = readU32Leb(buf, p);
        p = p2;
        const params: number[] = [];
        for (let j = 0; j < nParams; j++) params.push(buf[p++]);
        const [nResults, p3] = readU32Leb(buf, p);
        p = p3 + nResults;
        typeParams.push(params);
      }
    } else if (secId === 2) {
      const [count, next] = readU32Leb(buf, p);
      p = next;
      for (let i = 0; i < count; i++) {
        const [modLen, p2] = readU32Leb(buf, p);
        p = p2 + modLen;
        const [nameLen, p3] = readU32Leb(buf, p);
        p = p3 + nameLen;
        const kind = buf[p++];
        if (kind === 0x02) {
          // Memory import: limits flags (bit 0 = has max, bit 1 = shared, bit 2 = memory64)
          memoryFlags = buf[p++];
          const is64 = (memoryFlags & 0x04) !== 0;
          if (is64) {
            const [init64, p4] = readU64Leb(buf, p);
            memoryInitial = init64;
            p = p4;
            if ((memoryFlags & 0x01) !== 0) {
              const [max64, p5] = readU64Leb(buf, p);
              memoryMax = max64;
              p = p5;
            }
          } else {
            const [init32, p4] = readU32Leb(buf, p);
            memoryInitial = BigInt(init32);
            p = p4;
            if ((memoryFlags & 0x01) !== 0) {
              const [max32, p5] = readU32Leb(buf, p);
              memoryMax = BigInt(max32);
              p = p5;
            }
          }
        } else {
          // Skip other import kinds if ever added
          p = secEnd;
          break;
        }
      }
    } else if (secId === 3) {
      const [count, next] = readU32Leb(buf, p);
      p = next;
      for (let i = 0; i < count; i++) {
        const [typeIdx, p2] = readU32Leb(buf, p);
        funcTypes.push(typeIdx);
        p = p2;
      }
    } else if (secId === 7) {
      const [count, next] = readU32Leb(buf, p);
      p = next;
      for (let i = 0; i < count; i++) {
        const [nameLen, p2] = readU32Leb(buf, p);
        const name = Buffer.from(buf.subarray(p2, p2 + nameLen)).toString("utf8");
        p = p2 + nameLen;
        const kind = buf[p++];
        const [idx, p3] = readU32Leb(buf, p);
        p = p3;
        if (kind === 0x00) exports.set(name, idx);
      }
    }
    pos = secEnd;
  }

  return { memoryFlags, memoryInitial, memoryMax, typeParams, funcTypes, exports };
}

// ---- T947.2.3: kernels/wasm64.ts AssemblyScript transform contract & binary verification
{
  const transformSrc = fs.readFileSync(path.join(root, "kernels/wasm64.ts"), "utf8");
  for (const required of [
    "extends Transform",
    "afterParse()",
    "assemblyscript.setTarget",
    "sizeType = binaryen.i64",
    "afterCompile(",
    "getMemoryInfo(",
    "setMemory(",
    "addMemoryImport(",
    "MAXIMUM_PAGES = 262144",
  ]) {
    assert.ok(transformSrc.includes(required), `kernels/wasm64.ts missing contract hook: ${required}`);
  }

  const WASM64_MODULES = [
    ["simdkernel_plain64.wasm", false, "mul_mat_vec_f32", 3],
    ["simdkernel_shared64.wasm", true, "mul_mat_vec_f32", 3],
    ["simdkernel_relaxed_plain64.wasm", false, "mul_mat_vec_q8", 5],
    ["simdkernel_relaxed_shared64.wasm", true, "mul_mat_vec_q8", 5],
    ["blockkernel_plain64.wasm", false, "mul_mat_vec_mxfp4", 4],
    ["blockkernel_shared64.wasm", true, "mul_mat_vec_mxfp4", 4],
    ["blockkernel_relaxed_plain64.wasm", false, "mul_mat_vec_sb", 5],
    ["blockkernel_relaxed_shared64.wasm", true, "mul_mat_vec_sb", 5],
  ] as const;

  const I64_TYPE = 0x7e;
  for (const [filename, isShared, sampleFn, ptrCount] of WASM64_MODULES) {
    const bytes = new Uint8Array(fs.readFileSync(path.join(builtDir, filename)));
    const info = inspectWasm64Binary(bytes);
    assert.ok(info.memoryFlags >= 0, `${filename}: missing memory import`);
    assert.ok((info.memoryFlags & 0x04) !== 0, `${filename}: memory import missing memory64 flag (0x04)`);
    if (isShared) {
      assert.ok((info.memoryFlags & 0x02) !== 0, `${filename}: shared64 missing shared flag (0x02)`);
      assert.equal(info.memoryMax, 262144n, `${filename}: shared64 max pages must be 262144 (16 GiB)`);
    }
    const fnIdx = info.exports.get(sampleFn);
    assert.ok(fnIdx !== undefined, `${filename}: missing export ${sampleFn}`);
    const params = info.typeParams[info.funcTypes[fnIdx]];
    for (let i = 0; i < ptrCount; i++) {
      assert.equal(params[i], I64_TYPE, `${filename}:${sampleFn} param[${i}] must be i64 (0x7e)`);
    }
  }
}

// ---- T947.2.1 & T947.2.2: >4 GiB virtual-offset BigInt pointer execution
{
  // 65540 pages = 4 GiB + 256 KiB (lazy zero-pages on Linux; < 1 MiB RSS)
  const mem = new WebAssembly.Memory({ initial: 65540n, address: "i64" });
  const ABOVE_4G = 0x1_0000_0000n; // exact 4 GiB boundary (truncates to 0 in 32-bit!)
  const baseNum = Number(ABOVE_4G);

  // Sentinel at address 0: must stay intact (detects any 32-bit pointer truncation wrap-around)
  const sentinel = new Float32Array(mem.buffer, 0, 8);
  sentinel.fill(12345.5);

  const simdBytes = fs.readFileSync(path.join(builtDir, "simdkernel_plain64.wasm"));
  const blockBytes = fs.readFileSync(path.join(builtDir, "blockkernel_plain64.wasm"));
  const { instance: simdInst } = await WebAssembly.instantiate(simdBytes, { env: { memory: mem } });
  const { instance: blockInst } = await WebAssembly.instantiate(blockBytes, { env: { memory: mem } });

  type Simd64 = {
    mul_mat_vec_f32: (xout: bigint, x: bigint, w: bigint, n: number, r0: number, r1: number) => void;
    quantize_x: (xq: bigint, xs: bigint, x: bigint, n: number, bias: number) => void;
    mul_mat_vec_q8: (xout: bigint, xq: bigint, xs: bigint, wq: bigint, ws: bigint, wc: bigint, n: number, r0: number, r1: number) => void;
    flash_attn: (out: bigint, q: bigint, kc: bigint, vc: bigint, att: bigint, pos: number, nh: number, nkv: number, hs: number, h0: number, h1: number) => void;
    flash_attn_capped: (out: bigint, q: bigint, kc: bigint, vc: bigint, att: bigint, pos: number, nh: number, nkv: number, hs: number, h0: number, h1: number, cap: number) => void;
  };
  type Block64 = {
    mul_mat_vec_mxfp4: (out: bigint, x: bigint, w: bigint, scales: bigint, n: number, r0: number, r1: number) => void;
  };

  const simd = simdInst.exports as unknown as Simd64;
  const block = blockInst.exports as unknown as Block64;

  // T947.2.1a: mul_mat_vec_f32 strictly above 4 GiB
  {
    const n = 32;
    const rows = 4;
    const xOff = ABOVE_4G + 0n;
    const wOff = ABOVE_4G + 256n;
    const outOff = ABOVE_4G + 2048n;
    const x = new Float32Array(mem.buffer, baseNum, n);
    const w = new Float32Array(mem.buffer, baseNum + 256, rows * n);
    const out = new Float32Array(mem.buffer, baseNum + 2048, rows);
    for (let i = 0; i < n; i++) x[i] = (i - 16) * 0.25;
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < n; c++) w[r * n + c] = ((r + 1) * (c % 5) - 2) * 0.1;
    }
    simd.mul_mat_vec_f32(outOff, xOff, wOff, n, 0, rows);
    for (let r = 0; r < rows; r++) {
      let want = 0;
      for (let c = 0; c < n; c++) want += w[r * n + c] * x[c];
      assert.ok(Math.abs(out[r] - want) < 1e-4, `mul_mat_vec_f32 >4GiB row ${r}: got ${out[r]}, want ${want}`);
    }
  }

  // T947.2.1b: quantize_x + mul_mat_vec_q8 strictly above 4 GiB
  {
    const n = 64;
    const rows = 4;
    const groups = n / 32;
    const xOff = ABOVE_4G + 4096n;
    const xqOff = ABOVE_4G + 4608n;
    const xsOff = ABOVE_4G + 5120n;
    const wqOff = ABOVE_4G + 5632n;
    const wsOff = ABOVE_4G + 6144n;
    const outOff = ABOVE_4G + 6656n;
    const x = new Float32Array(mem.buffer, baseNum + 4096, n);
    const wq = new Int8Array(mem.buffer, baseNum + 5632, rows * n);
    const ws = new Float32Array(mem.buffer, baseNum + 6144, rows * groups);
    const out = new Float32Array(mem.buffer, baseNum + 6656, rows);
    for (let i = 0; i < n; i++) x[i] = Math.sin(i * 0.3) * 2.0;
    for (let r = 0; r < rows; r++) {
      for (let g = 0; g < groups; g++) ws[r * groups + g] = 0.02 * (r + 1);
      for (let c = 0; c < n; c++) wq[r * n + c] = ((r * 7 + c * 3) % 21) - 10;
    }
    simd.quantize_x(xqOff, xsOff, xOff, n, 0);
    simd.mul_mat_vec_q8(outOff, xqOff, xsOff, wqOff, wsOff, n, 0, rows);
    for (let r = 0; r < rows; r++) {
      let want = 0;
      for (let g = 0; g < groups; g++) {
        for (let c = 0; c < 32; c++) want += wq[r * n + g * 32 + c] * ws[r * groups + g] * x[g * 32 + c];
      }
      assert.ok(Math.abs(out[r] - want) < 0.08, `mul_mat_vec_q8 >4GiB row ${r}: got ${out[r]}, want ${want}`);
    }
  }

  // T947.2.2a: flash_attn & flash_attn_capped strictly above 4 GiB
  {
    const nh = 2;
    const nkv = 2;
    const hs = 16;
    const pos = 3; // 4 positions (0..3)
    const qOff = ABOVE_4G + 16384n;
    const kOff = ABOVE_4G + 17408n;
    const vOff = ABOVE_4G + 18432n;
    const attOff = ABOVE_4G + 19456n;
    const outOff = ABOVE_4G + 20480n;
    const outCapOff = ABOVE_4G + 21504n;

    const q = new Float32Array(mem.buffer, baseNum + 16384, nh * hs);
    const k = new Float32Array(mem.buffer, baseNum + 17408, (pos + 1) * nkv * hs);
    const v = new Float32Array(mem.buffer, baseNum + 18432, (pos + 1) * nkv * hs);
    const out = new Float32Array(mem.buffer, baseNum + 20480, nh * hs);
    const outCap = new Float32Array(mem.buffer, baseNum + 21504, nh * hs);

    for (let i = 0; i < q.length; i++) q[i] = ((i % 5) - 2) * 0.4;
    for (let i = 0; i < k.length; i++) {
      k[i] = ((i % 7) - 3) * 0.3;
      v[i] = ((i % 9) - 4) * 0.25;
    }

    simd.flash_attn(outOff, qOff, kOff, vOff, attOff, pos, nh, nkv, hs, 0, nh);
    simd.flash_attn_capped(outCapOff, qOff, kOff, vOff, attOff, pos, nh, nkv, hs, 0, nh, 50.0);

    const scale = 1 / Math.sqrt(hs);
    for (let h = 0; h < nh; h++) {
      const scores: number[] = [];
      for (let p = 0; p <= pos; p++) {
        let s = 0;
        for (let d = 0; d < hs; d++) s += q[h * hs + d] * k[(p * nkv + h) * hs + d] * scale;
        scores.push(s);
      }
      const maxS = Math.max(...scores);
      const exps = scores.map((s) => Math.exp(s - maxS));
      const sumE = exps.reduce((a, b) => a + b, 0);
      for (let d = 0; d < hs; d++) {
        let want = 0;
        for (let p = 0; p <= pos; p++) want += (exps[p] / sumE) * v[(p * nkv + h) * hs + d];
        assert.ok(Math.abs(out[h * hs + d] - want) < 1e-4, `flash_attn >4GiB h=${h} d=${d}: got ${out[h * hs + d]}, want ${want}`);
        assert.ok(Number.isFinite(outCap[h * hs + d]), `flash_attn_capped >4GiB h=${h} d=${d} not finite`);
      }
    }
  }

  // T947.2.2b: blockkernel_plain64.wasm mul_mat_vec_mxfp4 strictly above 4 GiB
  {
    const n = 32;
    const rows = 2;
    const xOff = ABOVE_4G + 32768n;
    const wOff = ABOVE_4G + 33280n;
    const sOff = ABOVE_4G + 33792n;
    const outOff = ABOVE_4G + 34304n;
    const x = new Float32Array(mem.buffer, baseNum + 32768, n);
    const w = new Uint8Array(mem.buffer, baseNum + 33280, rows * (n / 2));
    const scales = new Uint8Array(mem.buffer, baseNum + 33792, rows * (n / 32));
    const out = new Float32Array(mem.buffer, baseNum + 34304, rows);

    x.fill(1.0);
    // E2M1 nibble 0x2 = +1.0, packed lo=0x2, hi=0x2 => 0x22; E8M0 scale 127 = 2^0 = 1.0
    w.fill(0x22);
    scales[0] = 127; // scale = 1.0 => sum of 32 ones = 32.0
    scales[1] = 128; // scale = 2.0 => sum of 32 twos = 64.0
    block.mul_mat_vec_mxfp4(outOff, xOff, wOff, sOff, n, 0, rows);
    assert.ok(Math.abs(out[0] - 32.0) < 1e-4, `mul_mat_vec_mxfp4 >4GiB row 0: got ${out[0]}, want 32.0`);
    assert.ok(Math.abs(out[1] - 64.0) < 1e-4, `mul_mat_vec_mxfp4 >4GiB row 1: got ${out[1]}, want 64.0`);
  }

  // T1087: 4 GiB boundary-straddling (0x1_0000_0000 crossing) pointer arithmetic & overflow regressions.
  // Place a second sentinel at low-memory 0x200 (512 B) to catch (0xFFFF_FE00 + delta) 32-bit wraparound.
  const lowSentinel = new Float32Array(mem.buffer, 512, 16);
  lowSentinel.fill(-9876.25);

  const relaxedBytes = fs.readFileSync(path.join(builtDir, "simdkernel_relaxed_plain64.wasm"));
  const { instance: relaxedInst } = await WebAssembly.instantiate(relaxedBytes, { env: { memory: mem } });
  const relaxed = relaxedInst.exports as unknown as {
    mul_mat_vec_q8: (xout: bigint, xq: bigint, xs: bigint, wq: bigint, ws: bigint, n: number, r0: number, r1: number) => void;
  };

  // T1087.1: mul_mat_vec_f32 weight matrix straddling 0x1_0000_0000 (starts at 4GiB - 256B, spans 1024B)
  {
    const n = 32;
    const rows = 8;
    const wOff = ABOVE_4G - 256n; // rows 0..1 below 4GiB, rows 2..7 above 4GiB
    const xOff = ABOVE_4G + 65536n;
    const outOff = ABOVE_4G + 66048n;
    const w = new Float32Array(mem.buffer, Number(wOff), rows * n);
    const x = new Float32Array(mem.buffer, Number(xOff), n);
    const out = new Float32Array(mem.buffer, Number(outOff), rows);
    for (let i = 0; i < n; i++) x[i] = Math.cos(i * 0.2);
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < n; c++) w[r * n + c] = ((r * 3 + c) % 11 - 5) * 0.15;
    }
    simd.mul_mat_vec_f32(outOff, xOff, wOff, n, 0, rows);
    for (let r = 0; r < rows; r++) {
      let want = 0;
      for (let c = 0; c < n; c++) want += w[r * n + c] * x[c];
      assert.ok(Math.abs(out[r] - want) < 1e-4, `T1087 mul_mat_vec_f32 straddle 4GiB row ${r}: got ${out[r]}, want ${want}`);
    }
  }

  // T1087.2: mul_mat_vec_q8 (plain64 + relaxed64) weight matrix straddling 0x1_0000_0000
  {
    const n = 64;
    const rows = 8;
    const groups = n / 32;
    const wqOff = ABOVE_4G - 128n; // rows 0..1 below 4GiB, rows 2..7 above 4GiB
    const wsOff = ABOVE_4G + 69632n;
    const xOff = ABOVE_4G + 70000n;
    const xqOff = ABOVE_4G + 70512n;
    const xsOff = ABOVE_4G + 71024n;
    const outPlainOff = ABOVE_4G + 71536n;
    const outRelaxOff = ABOVE_4G + 72048n;
    const x = new Float32Array(mem.buffer, Number(xOff), n);
    const wq = new Int8Array(mem.buffer, Number(wqOff), rows * n);
    const ws = new Float32Array(mem.buffer, Number(wsOff), rows * groups);
    const outPlain = new Float32Array(mem.buffer, Number(outPlainOff), rows);
    const outRelax = new Float32Array(mem.buffer, Number(outRelaxOff), rows);
    for (let i = 0; i < n; i++) x[i] = Math.sin(i * 0.4) * 1.5;
    for (let r = 0; r < rows; r++) {
      for (let g = 0; g < groups; g++) ws[r * groups + g] = 0.015 * (r + 1);
      for (let c = 0; c < n; c++) wq[r * n + c] = ((r * 13 + c * 5) % 25) - 12;
    }
    const wcOff = ABOVE_4G + 72560n;
    const xq64Off = ABOVE_4G + 73072n;
    const xs64Off = ABOVE_4G + 73584n;
    const wc = new Int32Array(mem.buffer, Number(wcOff), rows * groups);
    for (let r = 0; r < rows; r++) {
      for (let g = 0; g < groups; g++) {
        let s = 0;
        for (let c = 0; c < 32; c++) s += wq[r * n + g * 32 + c];
        wc[r * groups + g] = -64 * s;
      }
    }
    simd.quantize_x(xqOff, xsOff, xOff, n, 0);
    simd.mul_mat_vec_q8(outPlainOff, xqOff, xsOff, wqOff, wsOff, n, 0, rows);
    simd.quantize_x(xq64Off, xs64Off, xOff, n, 64);
    relaxed.mul_mat_vec_q8(outRelaxOff, xq64Off, xs64Off, wqOff, wsOff, wcOff, n, 0, rows);
    for (let r = 0; r < rows; r++) {
      let want = 0;
      for (let g = 0; g < groups; g++) {
        for (let c = 0; c < 32; c++) want += wq[r * n + g * 32 + c] * ws[r * groups + g] * x[g * 32 + c];
      }
      assert.ok(Math.abs(outPlain[r] - want) < 0.08, `T1087 plain64 q8 straddle row ${r}: got ${outPlain[r]}, want ${want}`);
      assert.ok(Math.abs(outRelax[r] - want) < 0.08, `T1087 relaxed64 q8 straddle row ${r}: got ${outRelax[r]}, want ${want}`);
    }
  }

  // T1087.3: flash_attn KV cache straddling 0x1_0000_0000 (positions 0..1 below 4GiB, 2..7 above 4GiB)
  {
    const nh = 2;
    const nkv = 2;
    const hs = 16;
    const pos = 7; // 8 positions * 2 kv * 16 * 4B = 1024B
    const kOff = ABOVE_4G - 256n;
    const vOff = ABOVE_4G + 80000n;
    const qOff = ABOVE_4G + 82048n;
    const attOff = ABOVE_4G + 83072n;
    const outOff = ABOVE_4G + 84096n;
    const q = new Float32Array(mem.buffer, Number(qOff), nh * hs);
    const k = new Float32Array(mem.buffer, Number(kOff), (pos + 1) * nkv * hs);
    const v = new Float32Array(mem.buffer, Number(vOff), (pos + 1) * nkv * hs);
    const out = new Float32Array(mem.buffer, Number(outOff), nh * hs);
    for (let i = 0; i < q.length; i++) q[i] = ((i % 7) - 3) * 0.35;
    for (let i = 0; i < k.length; i++) {
      k[i] = ((i % 11) - 5) * 0.2;
      v[i] = ((i % 9) - 4) * 0.3;
    }
    simd.flash_attn(outOff, qOff, kOff, vOff, attOff, pos, nh, nkv, hs, 0, nh);
    const scale = 1 / Math.sqrt(hs);
    for (let h = 0; h < nh; h++) {
      const scores: number[] = [];
      for (let p = 0; p <= pos; p++) {
        let s = 0;
        for (let d = 0; d < hs; d++) s += q[h * hs + d] * k[(p * nkv + h) * hs + d] * scale;
        scores.push(s);
      }
      const maxS = Math.max(...scores);
      const exps = scores.map((s) => Math.exp(s - maxS));
      const sumE = exps.reduce((a, b) => a + b, 0);
      for (let d = 0; d < hs; d++) {
        let want = 0;
        for (let p = 0; p <= pos; p++) want += (exps[p] / sumE) * v[(p * nkv + h) * hs + d];
        assert.ok(Math.abs(out[h * hs + d] - want) < 1e-4, `T1087 flash_attn straddle 4GiB h=${h} d=${d}: got ${out[h * hs + d]}, want ${want}`);
      }
    }
  }

  // T1087.4: blockkernel_plain64.wasm mul_mat_vec_mxfp4 straddling 0x1_0000_0000
  {
    const n = 32;
    const rows = 8;
    const wOff = ABOVE_4G - 32n; // rows 0..1 below 4GiB, rows 2..7 above 4GiB
    const sOff = ABOVE_4G + 89600n;
    const xOff = ABOVE_4G + 90112n;
    const outOff = ABOVE_4G + 90624n;
    const x = new Float32Array(mem.buffer, Number(xOff), n);
    const w = new Uint8Array(mem.buffer, Number(wOff), rows * (n / 2));
    const scales = new Uint8Array(mem.buffer, Number(sOff), rows * (n / 32));
    const out = new Float32Array(mem.buffer, Number(outOff), rows);
    x.fill(1.0);
    w.fill(0x22);
    for (let r = 0; r < rows; r++) scales[r] = 127 + (r % 2); // 1.0 or 2.0
    block.mul_mat_vec_mxfp4(outOff, xOff, wOff, sOff, n, 0, rows);
    for (let r = 0; r < rows; r++) {
      const want = r % 2 === 0 ? 32.0 : 64.0;
      assert.ok(Math.abs(out[r] - want) < 1e-4, `T1087 mxfp4 straddle 4GiB row ${r}: got ${out[r]}, want ${want}`);
    }
  }

  // T1087.5: out-of-bounds 64-bit pointer must trap with WebAssembly.RuntimeError (no silent wraparound)
  assert.throws(
    () => simd.mul_mat_vec_f32(BigInt(mem.buffer.byteLength) + 1024n, ABOVE_4G, ABOVE_4G, 32, 0, 1),
    WebAssembly.RuntimeError,
    "OOB memory64 pointer must trap with WebAssembly.RuntimeError",
  );

  for (let i = 0; i < lowSentinel.length; i++) {
    assert.equal(lowSentinel[i], -9876.25, `low-memory sentinel[${i}] corrupted (32-bit pointer wrap!)`);
  }

  // Verify address 0 sentinel was never corrupted by any 32-bit truncation
  for (let i = 0; i < sentinel.length; i++) {
    assert.equal(sentinel[i], 12345.5, `address 0 sentinel[${i}] corrupted (32-bit pointer wrap!)`);
  }
}

console.log("wasm64-regression-check: ok (8 wasm64 binaries verified; mul_mat_vec_f32/q8, flash_attn, mul_mat_vec_mxfp4 >4GiB BigInt offsets & wasm64.ts transform contract passed)");
