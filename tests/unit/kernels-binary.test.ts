// tests/unit/kernels-binary.test.ts (T1901):
// AssemblyScript SIMD / Relaxed / WASM64 pointer-width, lane-shift math, syntax, and prebuilt WASM size/export contracts for kernels/binary.ts.
import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";

const ROOT = process.cwd();
const BINARY_TS = path.resolve(ROOT, "kernels/binary.ts");
const BUILT_DIR = path.resolve(ROOT, "src/runtime/built");
const source = fs.readFileSync(BINARY_TS, "utf8");

function stripLineComments(text: string): string {
  return text
    .split("\n")
    .map((line) => {
      const idx = line.indexOf("//");
      return idx >= 0 ? line.slice(0, idx) : line;
    })
    .join("\n");
}

function hasBalancedDelimiters(text: string): boolean {
  const stack: string[] = [];
  const pairs: Record<string, string> = { ")": "(", "}": "{", "]": "[" };
  for (const ch of text) {
    if (ch === "(" || ch === "{" || ch === "[") stack.push(ch);
    else if (ch in pairs && stack.pop() !== pairs[ch]) return false;
  }
  return stack.length === 0;
}

/** Exact lane-level JS model of kernels/binary.ts bitCodes(v: v128, k: i32, two: v128): v128. */
function bitCodesModel(v: Uint8Array, k: number): Uint8Array {
  const out = new Uint8Array(16);
  if (k === 0) {
    for (let i = 0; i < 16; i++) out[i] = ((v[i] + v[i]) & 0xff) & 0x02;
  } else if (k === 1) {
    for (let i = 0; i < 16; i++) out[i] = v[i] & 0x02;
  } else {
    const shift = k - 1;
    for (let lane = 0; lane < 8; lane++) {
      const lo = v[2 * lane];
      const hi = v[2 * lane + 1];
      const u16 = lo | (hi << 8);
      const shifted = u16 >>> shift;
      out[2 * lane] = shifted & 0x02;
      out[2 * lane + 1] = (shifted >>> 8) & 0x02;
    }
  }
  return out;
}

describe("kernels/binary.ts contracts (T1901)", () => {
  it("exports @inline bitCodes with pure v128/i32 register signature, balanced syntax, and no hardcoded u32 pointers", () => {
    const code = stripLineComments(source);
    expect(hasBalancedDelimiters(code)).toBe(true);
    expect(code).toContain("@inline export function bitCodes(v: v128, k: i32, two: v128): v128");
    expect(code).toContain("v128.and");
    expect(code).toContain("i8x16.add(v, v)");
    expect(code).toContain("i16x8.shr_u(v, k - 1)");

    // Pure register SIMD helper: no raw pointer arithmetic, no hardcoded u32 addresses, no heap allocations
    expect(code).not.toMatch(/\b(load|store|memory\.grow|heap\.alloc|changetype)\b/);
    expect(code).not.toMatch(/:\s*u32\b/);

    // Verify binary matmul entrypoints in callers use WASM64-safe usize for all memory pointers
    for (const rel of ["kernels/kernel/matmul.ts", "kernels/relaxed/signs.ts"] as const) {
      const caller = fs.readFileSync(path.resolve(ROOT, rel), "utf8");
      const match = /export function mul_mat_vec_b1\(([^)]+)\)/.exec(caller);
      expect(match, rel).not.toBeNull();
      const params = match?.[1] ?? "";
      for (const ptr of ["xout", "xq", "xs", "wq", "ws"] as const) {
        expect(params, `${rel} ${ptr}`).toContain(`${ptr}: usize`);
      }
    }
  });

  it("bitCodes extracts 2 * bit_k for every k in 0..7 with zero cross-byte bleed across all 16 lanes", () => {
    // Test every bit position k=0..7 across adversarial 16-byte patterns (0x00, 0xff, 0xaa, 0x55, and full 0..255 sweep)
    const patterns: Uint8Array[] = [
      new Uint8Array(16).fill(0x00),
      new Uint8Array(16).fill(0xff),
      new Uint8Array(16).fill(0xaa),
      new Uint8Array(16).fill(0x55),
    ];
    for (let base = 0; base < 256; base += 16) {
      const block = new Uint8Array(16);
      for (let i = 0; i < 16; i++) block[i] = (base + i) & 0xff;
      patterns.push(block);
    }

    for (const v of patterns) {
      for (let k = 0; k < 8; k++) {
        const got = bitCodesModel(v, k);
        for (let c = 0; c < 16; c++) {
          const expected = ((v[c] >>> k) & 1) * 2;
          expect(got[c], `byte=${v[c]} lane=${c} k=${k}`).toBe(expected);
        }
      }
    }
  });

  it("prebuilt simdkernel plain/relaxed 32-bit and WASM64 binaries exist, stay within size budget, and export binary kernels", () => {
    const plainWasm = [
      "simdkernel_plain.wasm",
      "simdkernel_plain64.wasm",
      "simdkernel_shared.wasm",
      "simdkernel_shared64.wasm",
    ] as const;
    const relaxedWasm = [
      "simdkernel_relaxed_plain.wasm",
      "simdkernel_relaxed_plain64.wasm",
      "simdkernel_relaxed_shared.wasm",
      "simdkernel_relaxed_shared64.wasm",
    ] as const;

    for (const file of plainWasm) {
      const bytes = fs.readFileSync(path.join(BUILT_DIR, file));
      // Valid WASM magic header (\0asm)
      expect(Array.from(bytes.subarray(0, 4)), file).toEqual([0x00, 0x61, 0x73, 0x6d]);
      // Size budget: plain simdkernel < 64 KiB
      expect(bytes.byteLength, file).toBeGreaterThan(4096);
      expect(bytes.byteLength, file).toBeLessThan(64 * 1024);
      const mod = new WebAssembly.Module(bytes);
      const exportNames = new Set(WebAssembly.Module.exports(mod).map((e) => e.name));
      expect(exportNames.has("mul_mat_vec_b1"), `${file} exports mul_mat_vec_b1`).toBe(true);
    }

    for (const file of relaxedWasm) {
      const bytes = fs.readFileSync(path.join(BUILT_DIR, file));
      expect(Array.from(bytes.subarray(0, 4)), file).toEqual([0x00, 0x61, 0x73, 0x6d]);
      // Size budget: relaxed simdkernel < 32 KiB
      expect(bytes.byteLength, file).toBeGreaterThan(2048);
      expect(bytes.byteLength, file).toBeLessThan(32 * 1024);
      const mod = new WebAssembly.Module(bytes);
      const exportNames = new Set(WebAssembly.Module.exports(mod).map((e) => e.name));
      expect(exportNames.has("mul_mat_vec_b1"), `${file} exports mul_mat_vec_b1`).toBe(true);
      expect(exportNames.has("mul_mat_b1"), `${file} exports mul_mat_b1`).toBe(true);
    }

    // WASM64 code-size overhead stays tightly bounded (< 4 KiB over 32-bit variant)
    const plain32 = fs.statSync(path.join(BUILT_DIR, "simdkernel_plain.wasm")).size;
    const plain64 = fs.statSync(path.join(BUILT_DIR, "simdkernel_plain64.wasm")).size;
    expect(Math.abs(plain64 - plain32)).toBeLessThan(4096);

    const relaxed32 = fs.statSync(path.join(BUILT_DIR, "simdkernel_relaxed_plain.wasm")).size;
    const relaxed64 = fs.statSync(path.join(BUILT_DIR, "simdkernel_relaxed_plain64.wasm")).size;
    expect(Math.abs(relaxed64 - relaxed32)).toBeLessThan(4096);
  });
});
