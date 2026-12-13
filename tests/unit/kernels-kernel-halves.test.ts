// tests/unit/kernels-kernel-halves.test.ts (T1915):
// AssemblyScript SIMD / Relaxed / WASM64 pointer-width, alignment, bounds-guard,
// and f16 conversion contract + live WASM execution tests for kernels/kernel/halves.ts.
import { existsSync, readFileSync, statSync } from "node:fs";
import { describe, expect, it } from "vitest";

const SRC_PATH = "kernels/kernel/halves.ts";
const RAW_SRC = readFileSync(SRC_PATH, "utf-8");

const SIMDKERNEL_VARIANTS = [
  "src/runtime/built/simdkernel_plain.wasm",
  "src/runtime/built/simdkernel_plain64.wasm",
  "src/runtime/built/simdkernel_relaxed_plain.wasm",
  "src/runtime/built/simdkernel_relaxed_plain64.wasm",
  "src/runtime/built/simdkernel_shared.wasm",
  "src/runtime/built/simdkernel_shared64.wasm",
  "src/runtime/built/simdkernel_relaxed_shared.wasm",
  "src/runtime/built/simdkernel_relaxed_shared64.wasm",
] as const;

type HalvesExports = {
  to_f16(out: number, x: number, n: number): number;
  from_f16(out: number, x: number, n: number): void;
  finite_f16(x: number, n: number): number;
};

function stripLineComments(src: string): string {
  return src.replace(/\/\/[^\n]*/g, "");
}

function loadHalvesExports(exports: WebAssembly.Exports): HalvesExports {
  const { to_f16, from_f16, finite_f16 } = exports;
  if (typeof to_f16 !== "function" || typeof from_f16 !== "function" || typeof finite_f16 !== "function") {
    throw new Error("simdkernel_plain.wasm missing expected halves exports (to_f16, from_f16, finite_f16)");
  }
  return {
    to_f16: (out, x, n) => Number(to_f16(out, x, n)),
    from_f16: (out, x, n) => {
      from_f16(out, x, n);
    },
    finite_f16: (x, n) => Number(finite_f16(x, n)),
  };
}

describe("kernels/kernel/halves.ts (T1915 source & WASM64 audit)", () => {
  it("uses usize for all pointer parameters and widens loop indices before shifting for WASM64 safety", () => {
    const code = stripLineComments(RAW_SRC);
    expect(code).toContain("function halves4(p: usize): v128");
    expect(code).toContain("function half(p: usize): f32");
    expect(code).toContain("export function to_f16(out: usize, x: usize, n: i32): i32");
    expect(code).toContain("export function from_f16(out: usize, x: usize, n: i32): void");
    expect(code).toContain("export function finite_f16(x: usize, n: i32): i32");
    expect(code).toContain("export function f32ToF16(v: f32): u16");

    // Every indexed byte offset must cast `i` to `<usize>i` before shifting
    expect(code).toContain("x + (<usize>i << 2)");
    expect(code).toContain("out + (<usize>i << 1)");
    expect(code).toContain("out + (<usize>i << 2)");
    expect(code).toContain("x + (<usize>i << 1)");
    expect(code).not.toMatch(/[+-]\s*\(?i\s*<<\s*[12]/);
  });

  it("enforces IEEE-754 f16 bit constants, round-to-nearest-even, and SIMD + scalar tail loops", () => {
    const code = stripLineComments(RAW_SRC);
    expect(code).toContain("const HALF_BITS: i32 = <i32>0x8fffffff;");
    expect(code).toContain("const HALF_SCALE: f32 = 5.192296858534828e33;");
    // Round-to-nearest-even tie-breaker in both normal and subnormal branches
    expect(code).toContain("rest > middle || (rest == middle && (value & 1))");
    expect(code).toContain("rest > 0x1000 || (rest == 0x1000 && (value & 1))");
    // 4-wide SIMD + scalar tail in from_f16; 8-wide SIMD + scalar tail in finite_f16
    expect(code).toContain("for (; i + 4 <= n; i += 4)");
    expect(code).toContain("for (; i + 8 <= n; i += 8)");
    expect(code).toContain("v128.load16x4_s");
    expect(code).toContain("v128.any_true(found)");
  });

  it("verifies all prebuilt simdkernel_*.wasm artifacts exist with valid WASM magic and non-trivial sizes", () => {
    for (const rel of SIMDKERNEL_VARIANTS) {
      expect(existsSync(rel), `missing ${rel}`).toBe(true);
      const stat = statSync(rel);
      expect(stat.size).toBeGreaterThan(8_192);
      const bytes = readFileSync(rel);
      // WebAssembly binary magic header: \0asm
      expect(Array.from(bytes.subarray(0, 4))).toEqual([0x00, 0x61, 0x73, 0x6d]);
    }
  });
});

describe("simdkernel_plain.wasm live halves execution (to_f16 / from_f16 / finite_f16)", () => {
  it("round-trips finite values, handles signed zero/subnormals/tails, and detects non-finite inputs", async () => {
    const wasmBytes = readFileSync("src/runtime/built/simdkernel_plain.wasm");
    const memory = new WebAssembly.Memory({ initial: 2 });
    const instance = await WebAssembly.instantiate(wasmBytes, { env: { memory } });
    const halves = loadHalvesExports(instance.instance.exports);

    const f32In = new Float32Array(memory.buffer, 0, 16);
    const u16Mid = new Uint16Array(memory.buffer, 256, 16);
    const f32Out = new Float32Array(memory.buffer, 512, 16);

    // 1. Non-multiple-of-4 and non-multiple-of-8 length (n = 9) tests both SIMD and scalar tail paths
    const samples = [0.0, -0.0, 1.0, -1.5, 65504.0, 6.103515625e-5, 5.960464477539063e-8, 0.25, -42.5];
    f32In.set(samples);
    const badFinite = halves.to_f16(256, 0, samples.length);
    expect(badFinite).toBe(0);
    expect(halves.finite_f16(256, samples.length)).toBe(1);

    halves.from_f16(512, 256, samples.length);
    for (let i = 0; i < samples.length; i++) {
      expect(f32Out[i]).toBeCloseTo(samples[i], 6);
    }
    // Preserve -0.0 sign bit through to_f16 -> from_f16
    expect(Object.is(f32Out[1], -0)).toBe(true);

    // 2. Zero-length boundary is a safe no-op
    expect(halves.to_f16(256, 0, 0)).toBe(0);
    halves.from_f16(512, 256, 0);
    expect(halves.finite_f16(256, 0)).toBe(1);

    // 3. NaN and Infinity increment `bad` in to_f16 and fail finite_f16 (including in scalar tail index 8)
    f32In[0] = 1.0;
    f32In[1] = Number.NaN;
    f32In[2] = Number.POSITIVE_INFINITY;
    f32In[3] = Number.NEGATIVE_INFINITY;
    const badNonFinite = halves.to_f16(256, 0, 4);
    expect(badNonFinite).toBe(3);
    expect(halves.finite_f16(256, 4)).toBe(0);

    // 4. finite_f16 detects non-finite exponent (0x7c00 / 0x7e00) in the scalar tail (index 8 of 9)
    u16Mid.fill(0x3c00, 0, 9); // 1.0 in f16
    expect(halves.finite_f16(256, 9)).toBe(1);
    u16Mid[8] = 0x7e00; // qNaN in tail slot
    expect(halves.finite_f16(256, 9)).toBe(0);
  });
});
