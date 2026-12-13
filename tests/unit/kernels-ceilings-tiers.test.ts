// T1988: Audit & contract unit tests for WASM ceilings memory-bandwidth benchmark
// across L1/L2/L3/DRAM working-set tiers, ceilings_plain.wasm & ceilings_relaxed_plain.wasm
// execution, and sections-ceilings.ts paired()/rate() invariants.

import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { paired, rate } from "../../src/runtime/benchmark/sections-ceilings.ts";

const BUILT_DIR = path.resolve(process.cwd(), "src/runtime/built");
const KiB = 1024;
const MiB = 1024 * 1024;
const WASM_PAGE = 65536;

interface MemoryTier {
  readonly name: "L1" | "L2" | "L3" | "DRAM";
  readonly bytes: number;
  readonly passes: number;
}

const MEMORY_TIERS: readonly MemoryTier[] = [
  { name: "L1", bytes: 16 * KiB, passes: 8 },
  { name: "L2", bytes: 256 * KiB, passes: 4 },
  { name: "L3", bytes: 4 * MiB, passes: 2 },
  { name: "DRAM", bytes: 16 * MiB, passes: 1 },
] as const;

function isReadFn(value: unknown): value is (p: number, bytes: number, passes: number) => number {
  return typeof value === "function";
}

function isDotFn(value: unknown): value is (p: number, passes: number) => number {
  return typeof value === "function";
}

function isDotRegistersFn(
  value: unknown,
): value is (passes: number, first: number, times: number, step: number) => number {
  return typeof value === "function";
}

function xorLaneChecksum(ints: Int32Array, passes: number): number {
  const lanes = [0, 0, 0, 0];
  for (let i = 0; i < ints.length; i++) {
    lanes[i & 3] = (lanes[i & 3] + ints[i]) | 0;
  }
  return (
    Math.imul(passes, lanes[0]) ^
    Math.imul(passes, lanes[1]) ^
    Math.imul(passes, lanes[2]) ^
    Math.imul(passes, lanes[3])
  );
}

describe("WASM ceilings L1/L2/L3/DRAM working-set tier configuration (T1988)", () => {
  it("enforces strictly monotonic tier sizes and 64-byte SIMD stride alignment", () => {
    for (let i = 0; i < MEMORY_TIERS.length; i++) {
      const tier = MEMORY_TIERS[i];
      expect(tier.bytes, `${tier.name} positive bytes`).toBeGreaterThan(0);
      expect(tier.bytes % 64, `${tier.name} 64-byte SIMD alignment`).toBe(0);
      expect(tier.passes, `${tier.name} positive passes`).toBeGreaterThan(0);
      if (i > 0) {
        expect(tier.bytes, `${tier.name} > ${MEMORY_TIERS[i - 1].name}`).toBeGreaterThan(MEMORY_TIERS[i - 1].bytes);
      }
    }
  });
});

describe("ceilings_plain.wasm L1/L2/L3/DRAM sweep execution & bandwidth rate (T1988)", () => {
  it("executes read() cleanly across L1 (16 KiB), L2 (256 KiB), L3 (4 MiB), and DRAM (16 MiB) tiers", async () => {
    const wasmPath = path.join(BUILT_DIR, "ceilings_plain.wasm");
    expect(fs.existsSync(wasmPath)).toBe(true);
    const wasmBytes = fs.readFileSync(wasmPath);

    const base = 64;
    const maxTierBytes = MEMORY_TIERS[MEMORY_TIERS.length - 1].bytes;
    const pages = Math.ceil((base + maxTierBytes) / WASM_PAGE) + 1;
    const memory = new WebAssembly.Memory({ initial: pages, maximum: pages });
    const { instance } = await WebAssembly.instantiate(wasmBytes, { env: { memory } });

    const readFn: unknown = instance.exports.read;
    expect(isReadFn(readFn)).toBe(true);
    if (!isReadFn(readFn)) return;

    // Populate deterministic pattern across the full DRAM working set
    const fullInts = new Int32Array(memory.buffer, base, maxTierBytes / 4);
    for (let i = 0; i < fullInts.length; i++) {
      fullInts[i] = ((i * 2654435761) ^ (i >>> 3)) | 0;
    }

    for (const tier of MEMORY_TIERS) {
      const tierInts = new Int32Array(memory.buffer, base, tier.bytes / 4);
      const expectedChecksum = xorLaneChecksum(tierInts, tier.passes);

      const t0 = performance.now();
      const gotChecksum = readFn(base, tier.bytes, tier.passes);
      const elapsedMs = Math.max(performance.now() - t0, 1e-3);

      expect(gotChecksum, `${tier.name} checksum`).toBe(expectedChecksum);

      const rated = rate(tier.bytes, { ms: elapsedMs, passes: tier.passes, ratio: 2.0 });
      expect(Number.isFinite(rated.rate), `${tier.name} finite GB/s`).toBe(true);
      expect(rated.rate, `${tier.name} positive GB/s`).toBeGreaterThan(0);
      expect(rated.passes).toBe(tier.passes);
    }
  });
});

describe("ceilings_relaxed_plain.wasm L1 dot & register ceilings (T1988)", () => {
  it("verifies 8 KiB L1 dot() and register dotRegisters() checksums when relaxed SIMD is supported", async () => {
    const wasmPath = path.join(BUILT_DIR, "ceilings_relaxed_plain.wasm");
    expect(fs.existsSync(wasmPath)).toBe(true);
    const wasmBytes = fs.readFileSync(wasmPath);

    const memory = new WebAssembly.Memory({ initial: 1, maximum: 1 });
    let instance: WebAssembly.Instance;
    try {
      ({ instance } = await WebAssembly.instantiate(wasmBytes, { env: { memory } }));
    } catch {
      // Host engine lacks relaxed SIMD; skip runtime execution cleanly.
      return;
    }

    const dotFn: unknown = instance.exports.dot;
    const dotRegFn: unknown = instance.exports.dotRegisters;
    expect(isDotFn(dotFn)).toBe(true);
    expect(isDotRegistersFn(dotRegFn)).toBe(true);
    if (!isDotFn(dotFn) || !isDotRegistersFn(dotRegFn)) return;

    const base = 0;
    const w = new Int8Array(memory.buffer, base, 4096);
    const x = new Uint8Array(memory.buffer, base + 4096, 4096);
    const sums = [0, 0, 0, 0];
    for (let i = 0; i < 4096; i++) {
      w[i] = ((i * 13) % 251) - 125;
      x[i] = (i * 7) & 0x7f; // 7-bit unsigned activation per ceilings_relaxed.ts contract
      sums[(i >> 2) & 3] = (sums[(i >> 2) & 3] + w[i] * x[i]) | 0;
    }

    for (const passes of [1, 4]) {
      const expected =
        Math.imul(passes, sums[0]) ^
        Math.imul(passes, sums[1]) ^
        Math.imul(passes, sums[2]) ^
        Math.imul(passes, sums[3]);
      expect(dotFn(base, passes), `dot passes=${passes}`).toBe(expected);
    }

    // dotRegisters(0, 3, 5, 1): sum of initial lanes 4*28000 + 8*6 = 112048
    expect(dotRegFn(0, 3, 5, 1)).toBe(112048);
    // 1 pass: a=3, b=5 -> each of 32 lanes adds 4*3*5 = 60 -> +1920
    expect(dotRegFn(1, 3, 5, 1)).toBe(112048 + 32 * 4 * 3 * 5);
  });
});

describe("sections-ceilings.ts paired() and rate() cut-short & bandwidth invariants (T1988)", () => {
  it("computes exact GB/s from paired() measurements and detects compiled-away or bad-checksum loops", () => {
    const measured = paired(
      (n) => n * 25,
      (n) => n > 0,
    );
    expect(measured.passes).toBe(1);
    expect(measured.ms).toBe(25);
    expect(measured.ratio).toBe(2);
    expect(measured.unsteady).toBeUndefined();

    // 16 MiB in 25 ms = 0.016777216 GB / 0.025 s = 0.67108864 GB/s
    const bw = rate(16 * MiB, measured);
    expect(bw.rate).toBeCloseTo((16 * MiB) / 0.025 / 1e9, 8);

    // Bad checksum must be rejected as cut-short
    expect(() =>
      paired(
        (n) => n * 25,
        () => false,
      ),
    ).toThrow(/checksum/);

    // Non-scaling loop (2n takes same time as n -> ratio 1.0 < SHORT 1.3) must be rejected
    expect(() =>
      paired(
        () => 25,
        () => true,
      ),
    ).toThrow(/does not do its passes/);
  });
});
