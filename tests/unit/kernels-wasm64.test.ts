// tests/unit/kernels-wasm64.test.ts (T1931):
// AssemblyScript WASM64 (Memory64 / usize / i64 pointer crossing 4 GiB) transform audit,
// built *64.wasm binary header/section/size parity checks, and live >4 GiB execution tests.
import { existsSync, readFileSync, statSync } from "node:fs";
import { describe, expect, it } from "vitest";

const WASM64_TRANSFORM_PATH = "kernels/wasm64.ts";
const BUILD_SCRIPT_PATH = "kernels/build.py";
const WASM64_SRC = readFileSync(WASM64_TRANSFORM_PATH, "utf-8");
const BUILD_SRC = readFileSync(BUILD_SCRIPT_PATH, "utf-8");

const WASM_PAGE_BYTES = 65_536;
const FOUR_GIB_BYTES = 0x1_0000_0000n;
const EXPECTED_MAX_PAGES = 262_144n; // 16 GiB of 64 KiB pages
const I32_TYPE = 0x7f;
const I64_TYPE = 0x7e;

const WASM_VARIANT_PAIRS = [
  {
    name: "simdkernel_plain",
    wasm32: "src/runtime/built/simdkernel_plain.wasm",
    wasm64: "src/runtime/built/simdkernel_plain64.wasm",
    shared: false,
    sampleExport: "mul_mat_vec_f32",
    pointerParamCount: 3,
  },
  {
    name: "simdkernel_shared",
    wasm32: "src/runtime/built/simdkernel_shared.wasm",
    wasm64: "src/runtime/built/simdkernel_shared64.wasm",
    shared: true,
    sampleExport: "mul_mat_vec_f32",
    pointerParamCount: 3,
  },
  {
    name: "simdkernel_relaxed_plain",
    wasm32: "src/runtime/built/simdkernel_relaxed_plain.wasm",
    wasm64: "src/runtime/built/simdkernel_relaxed_plain64.wasm",
    shared: false,
    sampleExport: "mul_mat_vec_q8",
    pointerParamCount: 5,
  },
  {
    name: "simdkernel_relaxed_shared",
    wasm32: "src/runtime/built/simdkernel_relaxed_shared.wasm",
    wasm64: "src/runtime/built/simdkernel_relaxed_shared64.wasm",
    shared: true,
    sampleExport: "mul_mat_vec_q8",
    pointerParamCount: 5,
  },
  {
    name: "blockkernel_plain",
    wasm32: "src/runtime/built/blockkernel_plain.wasm",
    wasm64: "src/runtime/built/blockkernel_plain64.wasm",
    shared: false,
    sampleExport: "mul_mat_vec_mxfp4",
    pointerParamCount: 4,
  },
  {
    name: "blockkernel_shared",
    wasm32: "src/runtime/built/blockkernel_shared.wasm",
    wasm64: "src/runtime/built/blockkernel_shared64.wasm",
    shared: true,
    sampleExport: "mul_mat_vec_mxfp4",
    pointerParamCount: 4,
  },
  {
    name: "blockkernel_relaxed_plain",
    wasm32: "src/runtime/built/blockkernel_relaxed_plain.wasm",
    wasm64: "src/runtime/built/blockkernel_relaxed_plain64.wasm",
    shared: false,
    sampleExport: "mul_mat_vec_sb",
    pointerParamCount: 5,
  },
  {
    name: "blockkernel_relaxed_shared",
    wasm32: "src/runtime/built/blockkernel_relaxed_shared.wasm",
    wasm64: "src/runtime/built/blockkernel_relaxed_shared64.wasm",
    shared: true,
    sampleExport: "mul_mat_vec_sb",
    pointerParamCount: 5,
  },
] as const;

type WasmModuleSummary = {
  memoryFlags: number;
  memoryInitial: bigint;
  memoryMax: bigint | null;
  typeParams: number[][];
  funcTypes: number[];
  exports: Map<string, number>;
};

type WideMemoryDescriptor = {
  initial: bigint;
  maximum?: bigint;
  shared?: boolean;
  address: "i64";
};

function stripLineComments(src: string): string {
  return src.replace(/\/\/[^\n]*/g, "");
}

function readU32Leb(buf: Uint8Array, pos: number): [number, number] {
  let val = 0;
  let shift = 0;
  let p = pos;
  while (p < buf.length) {
    const b = buf[p];
    p += 1;
    val |= (b & 0x7f) << shift;
    shift += 7;
    if ((b & 0x80) === 0) return [val, p];
  }
  throw new Error("Truncated u32 LEB128 in WebAssembly binary");
}

function readU64Leb(buf: Uint8Array, pos: number): [bigint, number] {
  let val = 0n;
  let shift = 0n;
  let p = pos;
  while (p < buf.length) {
    const b = buf[p];
    p += 1;
    val |= BigInt(b & 0x7f) << shift;
    shift += 7n;
    if ((b & 0x80) === 0) return [val, p];
  }
  throw new Error("Truncated u64 LEB128 in WebAssembly binary");
}

function parseWasmModule(buf: Uint8Array): WasmModuleSummary {
  if (
    buf.length < 8 ||
    buf[0] !== 0x00 ||
    buf[1] !== 0x61 ||
    buf[2] !== 0x73 ||
    buf[3] !== 0x6d ||
    buf[4] !== 0x01 ||
    buf[5] !== 0x00 ||
    buf[6] !== 0x00 ||
    buf[7] !== 0x00
  ) {
    throw new Error("Invalid WebAssembly v1 binary header");
  }

  let pos = 8;
  let memoryFlags = -1;
  let memoryInitial = 0n;
  let memoryMax: bigint | null = null;
  const typeParams: number[][] = [];
  const funcTypes: number[] = [];
  const exports = new Map<string, number>();

  while (pos < buf.length) {
    const secId = buf[pos];
    pos += 1;
    const [secSize, secStart] = readU32Leb(buf, pos);
    const secEnd = secStart + secSize;
    let p = secStart;

    if (secId === 1) {
      // Type section
      const [count, next] = readU32Leb(buf, p);
      p = next;
      for (let i = 0; i < count; i++) {
        if (buf[p] !== 0x60) throw new Error(`Expected functype 0x60 at offset ${p}`);
        p += 1;
        const [nParams, p2] = readU32Leb(buf, p);
        p = p2;
        const params: number[] = [];
        for (let j = 0; j < nParams; j++) {
          params.push(buf[p]);
          p += 1;
        }
        const [nResults, p3] = readU32Leb(buf, p);
        p = p3 + nResults;
        typeParams.push(params);
      }
    } else if (secId === 2) {
      // Import section
      const [count, next] = readU32Leb(buf, p);
      p = next;
      for (let i = 0; i < count; i++) {
        const [modLen, p2] = readU32Leb(buf, p);
        p = p2 + modLen;
        const [nameLen, p3] = readU32Leb(buf, p);
        p = p3 + nameLen;
        const kind = buf[p];
        p += 1;
        if (kind === 0x02) {
          // Memory import limits: bit 0 = hasMax, bit 1 = shared, bit 2 = memory64
          memoryFlags = buf[p];
          p += 1;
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
          p = secEnd;
          break;
        }
      }
    } else if (secId === 3) {
      // Function section
      const [count, next] = readU32Leb(buf, p);
      p = next;
      for (let i = 0; i < count; i++) {
        const [typeIdx, p2] = readU32Leb(buf, p);
        funcTypes.push(typeIdx);
        p = p2;
      }
    } else if (secId === 7) {
      // Export section
      const [count, next] = readU32Leb(buf, p);
      p = next;
      for (let i = 0; i < count; i++) {
        const [nameLen, p2] = readU32Leb(buf, p);
        const name = Buffer.from(buf.subarray(p2, p2 + nameLen)).toString("utf-8");
        p = p2 + nameLen;
        const kind = buf[p];
        p += 1;
        const [idx, p3] = readU32Leb(buf, p);
        p = p3;
        if (kind === 0x00) exports.set(name, idx);
      }
    }
    pos = secEnd;
  }

  return { memoryFlags, memoryInitial, memoryMax, typeParams, funcTypes, exports };
}

function createMemory64(descriptor: WideMemoryDescriptor): WebAssembly.Memory {
  const created: unknown = Reflect.construct(WebAssembly.Memory, [descriptor]);
  if (!(created instanceof WebAssembly.Memory)) {
    throw new Error("Reflect.construct(WebAssembly.Memory) did not return a WebAssembly.Memory");
  }
  return created;
}

type Simd64Exports = {
  mul_mat_vec_f32(xout: bigint, x: bigint, w: bigint, n: number, r0: number, r1: number): void;
  to_f16(out: bigint, x: bigint, n: number): number;
  from_f16(out: bigint, x: bigint, n: number): void;
  finite_f16(x: bigint, n: number): number;
};

function loadSimd64Exports(exports: WebAssembly.Exports): Simd64Exports {
  const { mul_mat_vec_f32, to_f16, from_f16, finite_f16 } = exports;
  if (
    typeof mul_mat_vec_f32 !== "function" ||
    typeof to_f16 !== "function" ||
    typeof from_f16 !== "function" ||
    typeof finite_f16 !== "function"
  ) {
    throw new Error("simdkernel_*64.wasm missing expected exports (mul_mat_vec_f32, to_f16, from_f16, finite_f16)");
  }
  return {
    mul_mat_vec_f32: (xout, x, w, n, r0, r1) => {
      mul_mat_vec_f32(xout, x, w, n, r0, r1);
    },
    to_f16: (out, x, n) => Number(to_f16(out, x, n)),
    from_f16: (out, x, n) => {
      from_f16(out, x, n);
    },
    finite_f16: (x, n) => Number(finite_f16(x, n)),
  };
}

describe("kernels/wasm64.ts (T1931 AssemblyScript WASM64 transform audit)", () => {
  it("configures Target.Wasm64, binaryen.i64 sizeType, 16 GiB shared page cap, and 64-bit memory import", () => {
    const code = stripLineComments(WASM64_SRC);

    expect(code).toContain('import { Transform } from "assemblyscript/transform";');
    expect(code).toContain('import * as assemblyscript from "assemblyscript";');
    expect(code).toContain('import binaryen from "binaryen";');
    expect(code).toContain("const WASM64 = 2;");
    expect(code).toContain("const MAXIMUM_PAGES = 262144;");
    expect(BigInt(262_144) * BigInt(WASM_PAGE_BYTES)).toBe(16n * 1024n * 1024n * 1024n);
    expect(BigInt(262_144) * BigInt(WASM_PAGE_BYTES)).toBeGreaterThan(FOUR_GIB_BYTES);

    expect(code).toContain("export default class Wasm64 extends Transform");
    expect(code).toContain("afterParse()");
    expect(code).toContain("assemblyscript.setTarget(this.program.options, WASM64);");
    expect(code).toContain("this.program.module.sizeType = binaryen.i64;");

    expect(code).toContain("afterCompile(module)");
    expect(code).toContain('const memory = module.getMemoryInfo("0");');
    // 6th argument `true` sets Memory64 (i64 index type); shared gets 16 GiB max, plain gets -1 (unbounded)
    expect(code).toContain(
      'module.setMemory(memory.initial, memory.shared ? MAXIMUM_PAGES : -1, null, [], memory.shared, true, "0");',
    );
    expect(code).toContain(
      'if (memory.module) module.addMemoryImport("0", memory.module, memory.base, memory.shared);',
    );
  });

  it("is wired into kernels/build.py with --transform and --enable memory64 for all *64.wasm builds", () => {
    expect(BUILD_SRC).toContain('flags += ["--transform", str(Path(__file__).parent / "wasm64.ts")]');
    expect(BUILD_SRC).toContain('(",memory64" if wasm64 else "")');
  });
});

describe("src/runtime/built/*64.wasm binary existence, size parity, and Memory64/i64 contracts", () => {
  it("ships all 8 wasm32/wasm64 pairs with valid headers and tight size parity", () => {
    for (const pair of WASM_VARIANT_PAIRS) {
      expect(existsSync(pair.wasm32), `missing ${pair.wasm32}`).toBe(true);
      expect(existsSync(pair.wasm64), `missing ${pair.wasm64}`).toBe(true);

      const size32 = statSync(pair.wasm32).size;
      const size64 = statSync(pair.wasm64).size;
      expect(size32).toBeGreaterThan(8_192);
      expect(size64).toBeGreaterThan(8_192);

      // 64-bit pointer instructions add a modest LEB/opcode overhead (< 10% delta vs 32-bit twin)
      const ratio = size64 / size32;
      expect(ratio, `${pair.name} size64/size32 ratio`).toBeGreaterThan(0.95);
      expect(ratio, `${pair.name} size64/size32 ratio`).toBeLessThan(1.1);
    }
  });

  it("encodes Memory64 flags, 16 GiB shared limits, export parity, and i64 pointer params across all 8 *64.wasm binaries", () => {
    for (const pair of WASM_VARIANT_PAIRS) {
      const mod32 = parseWasmModule(new Uint8Array(readFileSync(pair.wasm32)));
      const mod64 = parseWasmModule(new Uint8Array(readFileSync(pair.wasm64)));

      // Memory import flags: bit 0 = hasMax, bit 1 = shared, bit 2 = memory64
      expect(mod32.memoryFlags, `${pair.wasm32} missing memory import`).toBeGreaterThanOrEqual(0);
      expect(mod64.memoryFlags, `${pair.wasm64} missing memory import`).toBeGreaterThanOrEqual(0);
      expect(mod32.memoryFlags & 0x04, `${pair.wasm32} must not set memory64 flag`).toBe(0);
      expect(mod64.memoryFlags & 0x04, `${pair.wasm64} must set memory64 flag (0x04)`).toBe(0x04);

      if (pair.shared) {
        expect(mod64.memoryFlags & 0x07, `${pair.wasm64} shared64 flags must be 0x07`).toBe(0x07);
        expect(mod64.memoryMax, `${pair.wasm64} shared64 max pages must be 262144 (16 GiB)`).toBe(EXPECTED_MAX_PAGES);
      } else {
        expect(mod64.memoryFlags & 0x02, `${pair.wasm64} plain64 must not set shared flag`).toBe(0);
        expect(mod64.memoryMax, `${pair.wasm64} plain64 must have unbounded max`).toBeNull();
      }

      // Export name parity between 32-bit and 64-bit twins
      const names32 = Array.from(mod32.exports.keys()).sort();
      const names64 = Array.from(mod64.exports.keys()).sort();
      expect(names64, `${pair.name} export set mismatch`).toEqual(names32);

      // Pointer parameters must be i32 (0x7f) in 32-bit twin and i64 (0x7e) in 64-bit twin
      const fnIdx32 = mod32.exports.get(pair.sampleExport);
      const fnIdx64 = mod64.exports.get(pair.sampleExport);
      expect(fnIdx32, `${pair.wasm32} missing export ${pair.sampleExport}`).toBeDefined();
      expect(fnIdx64, `${pair.wasm64} missing export ${pair.sampleExport}`).toBeDefined();
      if (fnIdx32 === undefined || fnIdx64 === undefined) continue;

      const params32 = mod32.typeParams[mod32.funcTypes[fnIdx32]];
      const params64 = mod64.typeParams[mod64.funcTypes[fnIdx64]];
      expect(params64.length).toBe(params32.length);
      for (let i = 0; i < pair.pointerParamCount; i++) {
        expect(params32[i], `${pair.wasm32}:${pair.sampleExport} param[${i}] should be i32`).toBe(I32_TYPE);
        expect(params64[i], `${pair.wasm64}:${pair.sampleExport} param[${i}] should be i64`).toBe(I64_TYPE);
      }
    }
  });
});

describe("live WASM64 >4 GiB addressing safety (plain64 and shared64)", () => {
  it("executes simdkernel_plain64.wasm straddling and above 4 GiB without 32-bit wrap-around", async () => {
    // 65540 pages = 4 GiB + 256 KiB (demand-paged on Linux; negligible physical RSS)
    const memory = createMemory64({ initial: 65_540n, address: "i64" });
    const sentinel = new Float32Array(memory.buffer, 0, 16);
    sentinel.fill(12_345.5);

    const wasmBytes = readFileSync("src/runtime/built/simdkernel_plain64.wasm");
    const { instance } = await WebAssembly.instantiate(wasmBytes, { env: { memory } });
    const simd = loadSimd64Exports(instance.exports);

    // 1. Straddle the exact 4 GiB boundary (0x1_0000_0000n) with to_f16 / from_f16 / finite_f16
    // 9 float32 values = 36 bytes starting at 4 GiB - 16 bytes -> bytes [4GiB-16, 4GiB+20)
    const straddleInOff = FOUR_GIB_BYTES - 16n;
    const aboveF16Off = FOUR_GIB_BYTES + 256n;
    const aboveOutOff = FOUR_GIB_BYTES + 512n;

    const samples = [0.0, -0.0, 1.0, -2.5, 42.25, 0.125, -0.5, 1024.0, -7.75];
    const f32In = new Float32Array(memory.buffer, Number(straddleInOff), samples.length);
    const f32Out = new Float32Array(memory.buffer, Number(aboveOutOff), samples.length);
    f32In.set(samples);

    expect(simd.to_f16(aboveF16Off, straddleInOff, samples.length)).toBe(0);
    expect(simd.finite_f16(aboveF16Off, samples.length)).toBe(1);
    simd.from_f16(aboveOutOff, aboveF16Off, samples.length);
    for (let i = 0; i < samples.length; i++) {
      expect(f32Out[i]).toBeCloseTo(samples[i], 5);
    }

    // 2. Execute mul_mat_vec_f32 strictly above 4 GiB (where low 32 bits of base equal 0x1000)
    const n = 16;
    const rows = 4;
    const xOff = FOUR_GIB_BYTES + 4096n;
    const wOff = FOUR_GIB_BYTES + 4608n;
    const outOff = FOUR_GIB_BYTES + 6144n;
    const x = new Float32Array(memory.buffer, Number(xOff), n);
    const w = new Float32Array(memory.buffer, Number(wOff), rows * n);
    const out = new Float32Array(memory.buffer, Number(outOff), rows);
    for (let i = 0; i < n; i++) x[i] = (i - 7) * 0.5;
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < n; c++) w[r * n + c] = (r + 1) * 0.25 + c * 0.125;
    }

    simd.mul_mat_vec_f32(outOff, xOff, wOff, n, 0, rows);
    for (let r = 0; r < rows; r++) {
      let expected = 0;
      for (let c = 0; c < n; c++) expected += w[r * n + c] * x[c];
      expect(out[r]).toBeCloseTo(expected, 4);
    }

    // Address-0 sentinel must remain untouched (proves no 32-bit pointer truncation)
    for (let i = 0; i < sentinel.length; i++) {
      expect(sentinel[i]).toBe(12_345.5);
    }
  });

  it("instantiates and executes simdkernel_shared64.wasm on a shared 16 GiB-capped Memory64 above 4 GiB", async () => {
    const sharedMem = createMemory64({
      initial: 65_540n,
      maximum: EXPECTED_MAX_PAGES,
      shared: true,
      address: "i64",
    });
    const sentinel = new Float32Array(sharedMem.buffer, 0, 8);
    sentinel.fill(-987.25);

    const wasmBytes = readFileSync("src/runtime/built/simdkernel_shared64.wasm");
    const { instance } = await WebAssembly.instantiate(wasmBytes, { env: { memory: sharedMem } });
    const simd = loadSimd64Exports(instance.exports);

    const n = 8;
    const rows = 2;
    const xOff = FOUR_GIB_BYTES + 1024n;
    const wOff = FOUR_GIB_BYTES + 1536n;
    const outOff = FOUR_GIB_BYTES + 2048n;
    const x = new Float32Array(sharedMem.buffer, Number(xOff), n);
    const w = new Float32Array(sharedMem.buffer, Number(wOff), rows * n);
    const out = new Float32Array(sharedMem.buffer, Number(outOff), rows);
    for (let i = 0; i < n; i++) x[i] = i + 1;
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < n; c++) w[r * n + c] = (r + 1) * (c + 1) * 0.5;
    }

    simd.mul_mat_vec_f32(outOff, xOff, wOff, n, 0, rows);
    for (let r = 0; r < rows; r++) {
      let expected = 0;
      for (let c = 0; c < n; c++) expected += w[r * n + c] * x[c];
      expect(out[r]).toBeCloseTo(expected, 4);
    }

    for (let i = 0; i < sentinel.length; i++) {
      expect(sentinel[i]).toBe(-987.25);
    }
  });
});
