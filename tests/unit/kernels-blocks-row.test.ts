// tests/unit/kernels-blocks-row.test.ts (T1903): Audit & contract tests for kernels/blocks/row.ts and built blockkernel_*.wasm.
import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";

const ROW_PATH = path.resolve(process.cwd(), "kernels/blocks/row.ts");
const BUILT_DIR = path.resolve(process.cwd(), "src/runtime/built");
const SOURCE = fs.readFileSync(ROW_PATH, "utf8");

const EXPECTED_BLOCK_TYPES = [
  "IQ1_M",
  "IQ2_XXS",
  "IQ3_S",
  "IQ2_XS",
  "IQ2_S",
  "IQ3_XXS",
  "IQ1_S",
  "Q2_K",
  "IQ4_XS",
  "Q3_K",
  "Q4_K",
  "Q5_K",
  "Q6_K",
] as const;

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

describe("T1903: kernels/blocks/row.ts WASM64, SIMD alignment, dispatch, and built binary audit", () => {
  it("uses WASM64-safe usize pointer parameters and widened pointer arithmetic without 32-bit truncation", () => {
    expect(SOURCE).toContain("export function sb_row(out: usize, w: usize, tab: usize, n: i32, type: i32): void");
    expect(SOURCE).toContain("function floatScale<K>(p: usize, h: i32): f32");
    expect(SOURCE).toContain(
      "function rowOf<K>(out: usize, row: usize, tab: usize, n: i32, bits: v128, first: v128, three: v128, fifteen: v128): void",
    );

    // Superblock row pointer and output byte offset widen loop indices to usize before multiplication/shifting
    expect(SOURCE).toContain("const p = row + <usize>b * size;");
    expect(SOURCE).toContain("const to = out + (((<usize>b << 8) + (<usize>h << 4)) << 2)");

    // Half-scale offsets for K2/K3/K6 stay in usize address space
    expect(SOURCE).toContain("half(p + 80)");
    expect(SOURCE).toContain("half(p + 108)");
    expect(SOURCE).toContain("half(p + 208)");
  });

  it("enforces 256-weight superblock stride, 16-byte SIMD vector stores, and IQ1/minimums paths", () => {
    // 256 elements per superblock (n >> 8), 16 sub-blocks of 16 weights each
    expect(SOURCE).toContain("for (let b = 0; b < n >> 8; b++)");
    expect(SOURCE).toContain("for (let h = 0; h < 16; h++)");

    // 4 contiguous 16-byte v128 stores = 64 bytes (16 f32s) per sub-block
    expect(SOURCE).toContain("v128.store(to, v0);");
    expect(SOURCE).toContain("v128.store(to, v1, 16);");
    expect(SOURCE).toContain("v128.store(to, v2, 32);");
    expect(SOURCE).toContain("v128.store(to, v3, 48);");

    // IQ1_S / IQ1_M ±0.125 grid shift path and hasMinimums subtraction path
    expect(SOURCE).toContain("const eighth = f32x4.splat(0.125), less = f32x4.splat(-0.125);");
    expect(SOURCE).toContain("v128.bitselect(less, eighth,");
    expect(SOURCE).toContain("if (hasMinimums<K>())");
    expect(SOURCE).toContain("blockMinimum<K>(p) * <f32>minimumOf<K>(p, h)");
  });

  it("dispatches all 13 superblock quantization types in sb_row", () => {
    const sbRowStart = SOURCE.indexOf("export function sb_row(");
    expect(sbRowStart).toBeGreaterThan(-1);
    const body = SOURCE.slice(sbRowStart);
    for (const blockType of EXPECTED_BLOCK_TYPES) {
      expect(body, `missing dispatch for ${blockType}`).toContain(`type == ${blockType}`);
    }
  });

  it("ships all 8 prebuilt blockkernel_*.wasm variants with valid WASM magic headers and sane code sizes", () => {
    for (const filename of BLOCKKERNEL_VARIANTS) {
      const fullPath = path.join(BUILT_DIR, filename);
      expect(fs.existsSync(fullPath), `missing ${filename}`).toBe(true);
      const bytes = fs.readFileSync(fullPath);
      expect(bytes.byteLength, `${filename} non-trivial size`).toBeGreaterThan(10_000);
      expect(bytes.byteLength, `${filename} bounded size`).toBeLessThan(256 * 1024);
      // WebAssembly binary magic (\0asm) + version 1
      expect(Array.from(bytes.subarray(0, 8))).toEqual([0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00]);
    }
  });

  it("exports sb_row in blockkernel_plain.wasm and handles n=0 and unknown type safely without memory corruption", async () => {
    const wasmBytes = fs.readFileSync(path.join(BUILT_DIR, "blockkernel_plain.wasm"));
    const mod = await WebAssembly.compile(wasmBytes);
    const exportNames = WebAssembly.Module.exports(mod).map((e) => e.name);
    expect(exportNames).toContain("sb_row");

    const memory = new WebAssembly.Memory({ initial: 2 });
    const instance = await WebAssembly.instantiate(mod, { env: { memory } });
    const sbRow = instance.exports.sb_row;
    expect(typeof sbRow).toBe("function");
    if (typeof sbRow !== "function") return;

    const view = new Float32Array(memory.buffer, 0, 256);
    view.fill(7.5);
    // n = 0 and n < 256 (e.g. 128) perform 0 iterations; unknown type = 999 is a clean no-op
    sbRow(0, 1024, 2048, 0, 10);
    sbRow(0, 1024, 2048, 128, 10);
    sbRow(0, 1024, 2048, 256, 999);
    expect(Array.from(view).every((v) => v === 7.5)).toBe(true);
  });
});
