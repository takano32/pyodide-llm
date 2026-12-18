// tests/unit/kernels-kernel-math.test.ts (T1916):
// AssemblyScript SIMD / Relaxed / WASM64 pointer-width, Cephes expf stability, SIMD stride/tail, and built WASM contract tests for kernels/kernel/math.ts.
import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";

const ROOT = process.cwd();
const MATH_TS = path.resolve(ROOT, "kernels/kernel/math.ts");
const BUILT_DIR = path.resolve(ROOT, "src/runtime/built");
const source = fs.readFileSync(MATH_TS, "utf8");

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

/** Exact f32 JS model of kernels/kernel/math.ts fexp() (table-free Cephes expf). */
function fexpModel(xIn: number): number {
  let x = Math.fround(xIn);
  if (x < -87.0) return 0;
  if (x > 88.0) x = 88.0;
  const k = Math.fround(Math.round(Math.fround(x * Math.fround(1.44269504088896341))));
  const r = Math.fround(
    Math.fround(x - Math.fround(k * Math.fround(0.693359375))) - Math.fround(k * Math.fround(-2.1219444e-4)),
  );
  let p = Math.fround(1.98756915e-4);
  p = Math.fround(Math.fround(p * r) + Math.fround(1.3981999507e-3));
  p = Math.fround(Math.fround(p * r) + Math.fround(8.3334519073e-3));
  p = Math.fround(Math.fround(p * r) + Math.fround(4.1665795894e-2));
  p = Math.fround(Math.fround(p * r) + Math.fround(1.6666665459e-1));
  p = Math.fround(Math.fround(p * r) + Math.fround(5.0000001201e-1));
  const e = Math.fround(Math.fround(Math.fround(p * Math.fround(r * r)) + r) + Math.fround(1.0));
  const buf = new ArrayBuffer(4);
  const u32 = new Uint32Array(buf);
  const f32 = new Float32Array(buf);
  u32[0] = ((k | 0) + 127) << 23;
  return Math.fround(e * f32[0]);
}

describe("kernels/kernel/math.ts contracts (T1916)", () => {
  it("has balanced syntax, expected exports, and WASM64-safe usize pointer arithmetic", () => {
    const code = stripLineComments(source);
    expect(hasBalancedDelimiters(code)).toBe(true);
    expect(code).toContain("const GS: i32 = 32;");
    expect(code).toContain("export { GS, hsum, laneSum, groupSums, fexp, vexp, flog, fsoftplus, largest };");

    // largest() takes usize base pointer and widens index i to <usize>i << 2 before pointer addition
    expect(code).toContain("@inline function largest(at: usize, n: i32, from: f32): f32");
    const ptrAdds = code.match(/at\s*\+\s*\(<usize>i\s*<<\s*2\)/g) ?? [];
    expect(ptrAdds.length).toBe(3);

    // No hardcoded u32 pointer parameters or dynamic heap allocations
    expect(code).not.toMatch(/\(.*:\s*u32/);
    expect(code).not.toMatch(/\b(memory\.grow|heap\.alloc|Math\.)\b/);
  });

  it("enforces SIMD 32-wide unroll, 4-wide tail, scalar remainder, and safe 16-byte immediate load offsets in largest()", () => {
    const code = stripLineComments(source);
    expect(code).toContain("if (n >= 4)");
    expect(code).toContain("for (i = 4; i + 32 <= n; i += 32)");
    expect(code).toContain("for (; i + 4 <= n; i += 4)");
    expect(code).toContain("for (; i < n; i++)");

    // Unrolled offsets cover 8 x 16 = 128 bytes (32 f32s)
    for (const off of [16, 32, 48, 64, 80, 96, 112]) {
      expect(code).toContain(`v128.load(a, ${off})`);
    }

    // Verify groupSums uses 4-way transpose shuffles across all 4 input vectors
    expect(code).toContain("v128.shuffle<i32>(d0, d1, 0, 4, 1, 5)");
    expect(code).toContain("v128.shuffle<i32>(d2, d3, 2, 6, 3, 7)");
  });

  it("fexp and vexp clamp inputs to [-87, 88] and match Math.exp within f32 accuracy without overflow/NaN", () => {
    const code = stripLineComments(source);
    expect(code).toContain("if (x < -87.0) return 0;");
    expect(code).toContain("if (x > 88.0) x = 88.0;");
    expect(code).toContain("f32x4.min(f32x4.max(x, f32x4.splat(-87.0)), f32x4.splat(88.0))");
    expect(code).toContain("i32x4.trunc_sat_f32x4_s(k)");

    // Extreme underflow/overflow boundaries stay finite and exact
    expect(fexpModel(-1000)).toBe(0);
    expect(fexpModel(-87.5)).toBe(0);
    expect(Number.isFinite(fexpModel(88.0))).toBe(true);
    expect(fexpModel(1000)).toBe(fexpModel(88.0));

    // Accuracy across [-80, 80] matches Math.exp within 1e-6 relative error
    for (const x of [-80, -20, -1, -0.5, 0, 0.5, 1, 5, 20, 80]) {
      const got = fexpModel(x);
      const ref = Math.exp(x);
      const relErr = Math.abs(got - ref) / Math.max(ref, 1e-38);
      expect(relErr, `x=${x}`).toBeLessThan(1e-6);
    }
  });

  it("prebuilt simdkernel_*.wasm binaries exist, stay within size budget, and export math-dependent kernels", () => {
    const plainFiles = [
      "simdkernel_plain.wasm",
      "simdkernel_plain64.wasm",
      "simdkernel_shared.wasm",
      "simdkernel_shared64.wasm",
    ] as const;

    for (const file of plainFiles) {
      const bytes = fs.readFileSync(path.join(BUILT_DIR, file));
      expect(Array.from(bytes.subarray(0, 4)), file).toEqual([0x00, 0x61, 0x73, 0x6d]);
      expect(bytes.byteLength, file).toBeGreaterThan(4096);
      expect(bytes.byteLength, file).toBeLessThan(64 * 1024);

      const mod = new WebAssembly.Module(bytes);
      const exportsSet = new Set(WebAssembly.Module.exports(mod).map((e) => e.name));
      for (const fn of ["rms_norm", "flash_attn", "sample", "swiglu", "gelu"] as const) {
        expect(exportsSet.has(fn), `${file} exports ${fn}`).toBe(true);
      }
    }

    const relaxedFiles = [
      "simdkernel_relaxed_plain.wasm",
      "simdkernel_relaxed_plain64.wasm",
      "simdkernel_relaxed_shared.wasm",
      "simdkernel_relaxed_shared64.wasm",
    ] as const;
    for (const file of relaxedFiles) {
      const bytes = fs.readFileSync(path.join(BUILT_DIR, file));
      expect(Array.from(bytes.subarray(0, 4)), file).toEqual([0x00, 0x61, 0x73, 0x6d]);
      expect(bytes.byteLength, file).toBeGreaterThan(2048);
      expect(bytes.byteLength, file).toBeLessThan(32 * 1024);
    }
  });
});
