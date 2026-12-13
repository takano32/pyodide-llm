// tests/unit/kernels-relaxed-dots.test.ts (T1924): Audit & contract tests for kernels/relaxed/dots.ts and simdkernel_relaxed_*.wasm.
import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";

const DOTS_PATH = path.resolve(process.cwd(), "kernels/relaxed/dots.ts");
const BUILT_DIR = path.resolve(process.cwd(), "src/runtime/built");
const SOURCE = fs.readFileSync(DOTS_PATH, "utf8");

const SIMDKERNEL_RELAXED_VARIANTS = [
  "simdkernel_relaxed_plain.wasm",
  "simdkernel_relaxed_plain64.wasm",
  "simdkernel_relaxed_shared.wasm",
  "simdkernel_relaxed_shared64.wasm",
] as const;

const BLOCKKERNEL_RELAXED_VARIANTS = [
  "blockkernel_relaxed_plain.wasm",
  "blockkernel_relaxed_plain64.wasm",
  "blockkernel_relaxed_shared.wasm",
  "blockkernel_relaxed_shared64.wasm",
] as const;

describe("T1924: kernels/relaxed/dots.ts Relaxed SIMD, WASM64, and built binary audit", () => {
  it("declares WASM64-safe usize pointers and uses i32x4.relaxed_dot_i8x16_i7x16_add_s with zero accumulator", () => {
    expect(SOURCE).toContain("export function signed_dots(out: usize, a: usize, b: usize): void");
    expect(SOURCE).toContain(
      "v128.store(out, i32x4.relaxed_dot_i8x16_i7x16_add_s(v128.load(a), v128.load(b), i32x4.splat(0)));",
    );
    // No 32-bit pointer casts or loops that could truncate WASM64 addresses
    expect(SOURCE).not.toMatch(/<(i32|u32)>\s*(out|a|b)/);
  });

  it("ships all 4 simdkernel_relaxed_*.wasm and 4 blockkernel_relaxed_*.wasm variants with valid headers and sane sizes", () => {
    for (const filename of SIMDKERNEL_RELAXED_VARIANTS) {
      const fullPath = path.join(BUILT_DIR, filename);
      expect(fs.existsSync(fullPath), `missing ${filename}`).toBe(true);
      const bytes = fs.readFileSync(fullPath);
      expect(bytes.byteLength, `${filename} non-trivial size`).toBeGreaterThan(5_000);
      expect(bytes.byteLength, `${filename} compact size`).toBeLessThan(64 * 1024);
      expect(Array.from(bytes.subarray(0, 8))).toEqual([0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00]);
    }
    for (const filename of BLOCKKERNEL_RELAXED_VARIANTS) {
      const fullPath = path.join(BUILT_DIR, filename);
      expect(fs.existsSync(fullPath), `missing ${filename}`).toBe(true);
      const bytes = fs.readFileSync(fullPath);
      expect(bytes.byteLength, `${filename} non-trivial size`).toBeGreaterThan(50_000);
      expect(bytes.byteLength, `${filename} bounded size`).toBeLessThan(256 * 1024);
      expect(Array.from(bytes.subarray(0, 8))).toEqual([0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00]);
    }
  });

  it("exports signed_dots in both simdkernel_relaxed_plain.wasm and blockkernel_relaxed_plain.wasm and computes exact 4-lane dot products", async () => {
    for (const filename of ["simdkernel_relaxed_plain.wasm", "blockkernel_relaxed_plain.wasm"] as const) {
      const wasmBytes = fs.readFileSync(path.join(BUILT_DIR, filename));
      const mod = await WebAssembly.compile(wasmBytes);
      const exportNames = WebAssembly.Module.exports(mod).map((e) => e.name);
      expect(exportNames, `${filename} exports signed_dots`).toContain("signed_dots");

      const memory = new WebAssembly.Memory({ initial: 1 });
      const instance = await WebAssembly.instantiate(mod, { env: { memory } });
      const signedDots = instance.exports.signed_dots;
      expect(typeof signedDots).toBe("function");
      if (typeof signedDots !== "function") return;

      // Layout: sentinel guard words around out at offset 64..79; a at 128..143; b at 160..175
      const outWords = new Int32Array(memory.buffer, 60, 6);
      outWords.fill(0x1234567);

      const aBytes = new Int8Array(memory.buffer, 128, 16);
      const bBytes = new Int8Array(memory.buffer, 160, 16);
      // 7-bit non-negative b values: ARM64 SDOT and x86 PMADDUBSW must agree identically
      aBytes.set([1, -2, 3, -4, 10, 20, -30, 40, -128, 127, 0, 1, 5, 5, 5, 5]);
      bBytes.set([2, 3, 4, 5, 1, 1, 1, 1, 1, 1, 127, 100, 0, 1, 2, 3]);

      signedDots(64, 128, 160);

      // Guard words before (index 0) and after (index 5) out must remain untouched
      expect(outWords[0]).toBe(0x1234567);
      expect(outWords[5]).toBe(0x1234567);
      // Exact 4-lane i32 sums:
      // lane 0: 1*2 + (-2)*3 + 3*4 + (-4)*5 = 2 - 6 + 12 - 20 = -12
      // lane 1: 10 + 20 - 30 + 40 = 40
      // lane 2: -128 + 127 + 0 + 100 = 99
      // lane 3: 0 + 5 + 10 + 15 = 30
      expect(Array.from(outWords.subarray(1, 5))).toEqual([-12, 40, 99, 30]);

      // Probe with top-bit-set b = 0xff (-1 signed / 255 unsigned) and a = 1:
      // Result must be either -4 (signed/ARM64) or 1020 (unsigned/x86) per lane
      aBytes.fill(1);
      new Uint8Array(memory.buffer, 160, 16).fill(0xff);
      signedDots(64, 128, 160);
      for (let lane = 0; lane < 4; lane++) {
        expect([-4, 1020]).toContain(outWords[1 + lane]);
      }
    }
  });
});
