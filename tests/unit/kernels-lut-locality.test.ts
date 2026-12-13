// tests/unit/kernels-lut-locality.test.ts (T1992):
// Audits WASM quantization LUT placement, zero-data-segment invariant, 16-byte SIMD alignment,
// L1 cache locality, and live sb_tables / MXFP4 LUT contracts.
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const KERNELS_DIR = path.join(ROOT, "kernels");
const BUILT_DIR = path.join(ROOT, "src/runtime/built");

function collectTsFiles(dir: string): string[] {
  const out: string[] = [];
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      if (entry.name === "__pycache__") continue;
      out.push(...collectTsFiles(full));
    } else if (entry.name.endsWith(".ts")) {
      out.push(full);
    }
  }
  return out.sort();
}

function dataSectionBytes(wasm: Uint8Array): number {
  let total = 0;
  let pos = 8; // skip \0asm + version
  while (pos < wasm.byteLength) {
    const id = wasm[pos++];
    if (id === undefined) break;
    let size = 0;
    let shift = 0;
    while (pos < wasm.byteLength) {
      const byte = wasm[pos++] ?? 0;
      size |= (byte & 0x7f) << shift;
      if ((byte & 0x80) === 0) break;
      shift += 7;
    }
    if (id === 11) total += size;
    pos += size;
  }
  return total;
}

describe("WASM quantization LUT placement and cache locality (T1992)", () => {
  it("keeps zero StaticArray / memory.data static data segments across all kernel sources and built .wasm binaries", () => {
    for (const file of collectTsFiles(KERNELS_DIR)) {
      const src = fs.readFileSync(file, "utf8");
      expect(src).not.toContain("memory.data(");
      expect(src).not.toContain("StaticArray<");
    }

    for (const name of ["blockkernel_plain.wasm", "simdkernel_plain.wasm"]) {
      const bytes = fs.readFileSync(path.join(BUILT_DIR, name));
      expect(dataSectionBytes(bytes)).toBe(0);
    }
  });

  it("uses register-resident 16-entry FP4 E2M1 v128 LUTs in both plain and relaxed MXFP4 kernels", () => {
    const expectedLut = "const lut2 = i8x16(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);";
    const plain = fs.readFileSync(path.join(KERNELS_DIR, "blocks/mxfp4.ts"), "utf8");
    const relaxed = fs.readFileSync(path.join(KERNELS_DIR, "blocks/mxfp4_relaxed.ts"), "utf8");

    expect(plain).toContain(expectedLut);
    expect(relaxed).toContain(expectedLut);
    expect(plain).toContain("i8x16.swizzle(lut2,");
    expect(relaxed).toContain("i8x16.relaxed_swizzle(lut2,");
  });

  it("verifies contiguous 16-byte-aligned IQ/k-quant LUT layout fits L1 cache budgets", () => {
    const typesSrc = fs.readFileSync(path.join(KERNELS_DIR, "blocks/types.ts"), "utf8");
    expect(typesSrc).toContain(
      "const T_IQ2XS: usize = 2048, T_IQ2S: usize = 6144, T_IQ3XXS: usize = 14336, T_IQ3S: usize = 15360, T_IQ1S: usize = 17408;",
    );
    expect(typesSrc).toContain("const T_SIGNS: usize = 33792, T_IQ4: usize = 34816, T_VECTORS: usize = 34864;");
    expect(typesSrc).toContain("const GRIDS: usize = 33792, TABLES: i32 = 34992;");

    const offsets = [0, 2048, 6144, 14336, 15360, 17408, 33792, 34816, 34864, 34992];
    for (const off of offsets) {
      expect(off % 16).toBe(0);
    }

    // Per-quantization active working set fits comfortably within a 32 KiB L1d cache
    const iq1GridBytes = 33792 - 17408; // 16 KiB (largest single grid)
    const signsBytes = 34816 - 33792; // 1 KiB
    const iq4TableBytes = 34864 - 34816; // 48 B (< 1 cache line)
    const vectorsBytes = 34992 - 34864; // 128 B (2 cache lines)

    expect(iq1GridBytes).toBe(16384);
    expect(signsBytes).toBe(1024);
    expect(iq4TableBytes).toBe(48);
    expect(vectorsBytes).toBe(128);
    expect(iq1GridBytes + signsBytes + vectorsBytes).toBeLessThanOrEqual(32 * 1024);
  });

  it("executes sb_tables in blockkernel_plain.wasm and verifies IQ4_XS 16-entry LUT, even-parity signs, and SIMD vectors", async () => {
    const wasmBytes = fs.readFileSync(path.join(BUILT_DIR, "blockkernel_plain.wasm"));
    const memory = new WebAssembly.Memory({ initial: 2 });
    const { instance } = await WebAssembly.instantiate(wasmBytes, { env: { memory } });
    const sbTables = instance.exports.sb_tables;
    expect(typeof sbTables).toBe("function");
    if (typeof sbTables !== "function") return;

    const GRIDS = 33792;
    const T_SIGNS = 33792;
    const T_IQ4 = 34816;
    const T_VECTORS = 34864;
    const TABLES = 34992;

    const codebooksOff = 0;
    const areaOff = 40960;

    // Standard llama.cpp IQ4_NL / IQ4_XS 16-entry non-linear quantization table
    const iq4Nl = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];
    const codebooksI8 = new Int8Array(memory.buffer, codebooksOff + GRIDS, 16);
    codebooksI8.set(iq4Nl);

    const written = Reflect.apply(sbTables, undefined, [areaOff, codebooksOff]);
    expect(written).toBe(TABLES);

    // Verify IQ4_XS values, magnitudes, and negative sign masks at areaOff + T_IQ4
    const values = new Int8Array(memory.buffer, areaOff + T_IQ4, 16);
    const mags = new Int8Array(memory.buffer, areaOff + T_IQ4 + 16, 16);
    const negMasks = new Uint8Array(memory.buffer, areaOff + T_IQ4 + 32, 16);
    expect([...values]).toEqual(iq4Nl);
    expect([...mags]).toEqual(iq4Nl.map((v) => Math.abs(v)));
    expect([...negMasks]).toEqual(iq4Nl.map((v) => (v < 0 ? 255 : 0)));

    // Verify every 8-byte entry in T_SIGNS has an even count of 0xff minus-sign bytes
    const signs = new Uint8Array(memory.buffer, areaOff + T_SIGNS, 128 * 8);
    for (let i = 0; i < 128; i++) {
      let minusCount = 0;
      for (let j = 0; j < 8; j++) {
        const b = signs[i * 8 + j] ?? 0;
        expect(b === 0 || b === 255).toBe(true);
        if (b === 255) minusCount += 1;
      }
      expect(minusCount % 2).toBe(0);
    }

    // Verify V_FIFTEEN (offset 48) and V_POWERS4 (offset 112) inside T_VECTORS
    const vFifteen = new Uint8Array(memory.buffer, areaOff + T_VECTORS + 48, 16);
    expect([...vFifteen]).toEqual(Array(16).fill(15));
    const vPowers4 = new Int32Array(memory.buffer, areaOff + T_VECTORS + 112, 4);
    expect([...vPowers4]).toEqual([4096, 256, 16, 1]);
  });
});
