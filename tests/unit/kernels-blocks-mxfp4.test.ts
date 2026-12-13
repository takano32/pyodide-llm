// tests/unit/kernels-blocks-mxfp4.test.ts (T1902):
// Static audit and live WASM contract tests for kernels/blocks/mxfp4.ts and prebuilt blockkernel_*.wasm variants.
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const SRC_PATH = path.join(ROOT, "kernels/blocks/mxfp4.ts");
const BUILT_DIR = path.join(ROOT, "src/runtime/built");
const SOURCE = fs.readFileSync(SRC_PATH, "utf8");

const BLOCKKERNEL_VARIANTS = [
  "blockkernel_plain.wasm",
  "blockkernel_plain64.wasm",
  "blockkernel_shared.wasm",
  "blockkernel_shared64.wasm",
  "blockkernel_relaxed_plain.wasm",
  "blockkernel_relaxed_plain64.wasm",
  "blockkernel_relaxed_shared.wasm",
  "blockkernel_relaxed_shared64.wasm",
] as const;

const E2M1_TABLE = [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6] as const;

function decodeE8m0(e: number): number {
  if (e === 255) return 0;
  if (e === 0) return 2 ** -127;
  return 2 ** (e - 127);
}

function refMulMatVecMxfp4(
  x: Float32Array,
  w: Uint8Array,
  scales: Uint8Array,
  n: number,
  row0: number,
  row1: number,
): Float32Array {
  const out = new Float32Array(row1);
  const blocksPerRow = n >> 5;
  const wRowBytes = blocksPerRow << 4;
  for (let row = row0; row < row1; row++) {
    let acc = 0;
    for (let b = 0; b < blocksPerRow; b++) {
      const scale = decodeE8m0(scales[row * blocksPerRow + b] ?? 0);
      if (scale === 0) continue;
      const wBase = row * wRowBytes + b * 16;
      const xBase = b * 32;
      let blockSum = 0;
      for (let i = 0; i < 16; i++) {
        const byte = w[wBase + i] ?? 0;
        const lo = E2M1_TABLE[byte & 0x0f] ?? 0;
        const hi = E2M1_TABLE[(byte >> 4) & 0x0f] ?? 0;
        blockSum += lo * (x[xBase + i * 2] ?? 0) + hi * (x[xBase + i * 2 + 1] ?? 0);
      }
      acc += blockSum * scale;
    }
    out[row] = Math.fround(acc);
  }
  return out;
}

describe("kernels/blocks/mxfp4.ts static audit", () => {
  it("uses usize pointer types and widens row offsets before multiplying/shifting for WASM64 safety", () => {
    expect(SOURCE).toContain("export function mul_mat_vec_mxfp4(");
    expect(SOURCE).toContain("out: usize,");
    expect(SOURCE).toContain("x: usize,");
    expect(SOURCE).toContain("w: usize,");
    expect(SOURCE).toContain("scales: usize,");
    expect(SOURCE).toContain("const blocksPerRow: usize = <usize>(n >> 5);");
    expect(SOURCE).toContain("const wRowBytes: usize = blocksPerRow << 4;");
    expect(SOURCE).toContain("let wAt: usize = w + (<usize>row) * wRowBytes;");
    expect(SOURCE).toContain("let sAt: usize = scales + (<usize>row) * blocksPerRow;");
    expect(SOURCE).toContain("store<f32>(out + (<usize>row << 2), <f32>acc);");
  });

  it("enforces zero-data-segment LUT, 32-element SIMD block unpacking, and f64 accumulation", () => {
    expect(SOURCE).not.toContain("memory.data");
    expect(SOURCE).toContain("const lut2 = i8x16(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);");
    expect(SOURCE).toContain("const maskLo = i8x16.splat(0x0f);");
    expect(SOURCE).toContain("const loI8 = i8x16.swizzle(lut2, loNib);");
    expect(SOURCE).toContain("const hiI8 = i8x16.swizzle(lut2, hiNib);");
    // All 8 16-byte f32x4 chunks (0..112) cover the 128-byte (32-float) block
    for (const offset of [16, 32, 48, 64, 80, 96, 112]) {
      expect(SOURCE).toContain(`xAt + ${offset}`);
    }
    expect(SOURCE).toContain("wAt += 16;");
    expect(SOURCE).toContain("xAt += 128;");
    expect(SOURCE).toContain("let acc: f64 = 0.0;");
    // E8M0 NaN sentinel (255) and subnormal (0) handling
    expect(SOURCE).toContain("if (e == 255) return 0.0;");
    expect(SOURCE).toContain("if (e == 0) return reinterpret<f32>(0x00400000) * 0.5;");
  });
});

describe("prebuilt blockkernel_*.wasm sanity and live mul_mat_vec_mxfp4 execution", () => {
  it("verifies all 8 blockkernel_*.wasm variants exist with valid WASM headers and bounded sizes", () => {
    for (const file of BLOCKKERNEL_VARIANTS) {
      const fullPath = path.join(BUILT_DIR, file);
      expect(fs.existsSync(fullPath)).toBe(true);
      const bytes = fs.readFileSync(fullPath);
      // Valid WASM magic (\0asm) and version (1)
      expect([...bytes.subarray(0, 8)]).toEqual([0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00]);
      // Sanity bounds: non-trivial compiled module and under 256 KiB
      expect(bytes.byteLength).toBeGreaterThan(10_000);
      expect(bytes.byteLength).toBeLessThan(256 * 1024);
    }
  });

  it("executes mul_mat_vec_mxfp4 in blockkernel_plain.wasm and matches JS reference across edge cases", async () => {
    const wasmBytes = fs.readFileSync(path.join(BUILT_DIR, "blockkernel_plain.wasm"));
    const memory = new WebAssembly.Memory({ initial: 2 });
    const { instance } = await WebAssembly.instantiate(wasmBytes, { env: { memory } });
    const fn = instance.exports.mul_mat_vec_mxfp4;
    expect(typeof fn).toBe("function");
    if (typeof fn !== "function") return;

    const rows = 4;
    const n = 64; // 2 MXFP4 blocks per row
    const blocksPerRow = n >> 5;
    const wRowBytes = blocksPerRow << 4;

    const xOff = 0;
    const wOff = 1024;
    const sOff = 2048;
    const outOff = 4096;

    const xView = new Float32Array(memory.buffer, xOff, n);
    const wView = new Uint8Array(memory.buffer, wOff, rows * wRowBytes);
    const sView = new Uint8Array(memory.buffer, sOff, rows * blocksPerRow);
    const outView = new Float32Array(memory.buffer, outOff, rows);

    for (let i = 0; i < n; i++) {
      xView[i] = ((i % 7) - 3) * 0.25;
    }
    for (let i = 0; i < wView.length; i++) {
      const lo = i & 0x0f;
      const hi = (i * 5 + 3) & 0x0f;
      wView[i] = lo | (hi << 4);
    }
    // Row 0: normal scales (127 = 1.0, 128 = 2.0)
    // Row 1: E8M0 NaN sentinel (255 -> 0.0) in both blocks
    // Row 2: subnormal E8M0 (0 -> 2^-127) and normal (126 = 0.5)
    // Row 3: mixed NaN sentinel (255) and normal (129 = 4.0)
    sView.set([127, 128, 255, 255, 0, 126, 255, 129]);
    outView.fill(-999);

    Reflect.apply(fn, undefined, [outOff, xOff, wOff, sOff, n, 0, rows]);
    const expected = refMulMatVecMxfp4(xView, wView, sView, n, 0, rows);

    for (let r = 0; r < rows; r++) {
      expect(outView[r]).toBeCloseTo(expected[r] ?? 0, 4);
    }
    expect(outView[1]).toBe(0);

    // Partial row slice [1, 3) leaves rows 0 and 3 untouched
    outView.fill(123);
    Reflect.apply(fn, undefined, [outOff, xOff, wOff, sOff, n, 1, 3]);
    expect(outView[0]).toBe(123);
    expect(outView[1]).toBe(0);
    expect(outView[2]).toBeCloseTo(expected[2] ?? 0, 4);
    expect(outView[3]).toBe(123);

    // Empty row range (row0 === row1) and n < 32 (0 blocks) do not write out of bounds
    outView.fill(77);
    Reflect.apply(fn, undefined, [outOff, xOff, wOff, sOff, n, 2, 2]);
    expect([...outView]).toEqual([77, 77, 77, 77]);

    Reflect.apply(fn, undefined, [outOff, xOff, wOff, sOff, 16, 0, 1]);
    expect(outView[0]).toBe(0);
    expect(outView[1]).toBe(77);
  });
});
