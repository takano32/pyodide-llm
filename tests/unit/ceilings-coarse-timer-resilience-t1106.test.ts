import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, it } from "vitest";
import { paired, rate } from "../../src/runtime/benchmark/sections-ceilings.ts";
import { kindOf } from "../../src/runtime/failure.ts";

const ROOT = resolve(import.meta.dirname, "..", "..");

type CeilingsPlainExports = {
  read: (p: number, bytes: number, passes: number) => number;
  fma: (passes: number, w: number, x0: number, step: number) => number;
};

type CeilingsRelaxedExports = {
  dot: (p: number, passes: number) => number;
  dotRegisters: (passes: number, a0: number, b0: number, step: number) => number;
};

describe("T1106: ceilings.ts / ceilings_relaxed.ts & paired() coarse-timer resilience", () => {
  it("stabilizes under 2ms quantized coarse timers and occasional 0ms/spike outliers without NaN/Infinity", () => {
    // True speed: 0.25 ms per pass, quantized to 2ms ticks (simulating non-COOP/COEP coarse timer)
    const quantize2ms = (ms: number) => Math.floor(ms / 2) * 2;
    const coarseRes = paired(
      (n) => quantize2ms(n * 0.25),
      () => true,
    );
    assert.ok(Number.isFinite(coarseRes.ms) && coarseRes.ms > 0);
    assert.ok(coarseRes.ratio >= 1.6 && coarseRes.ratio <= 2.2);
    const rated = rate(1e6, coarseRes);
    assert.ok(Number.isFinite(rated.rate) && rated.rate > 0);

    // Occasional 0ms glitch on once + outlier spike on twice should be absorbed by median & retry
    let calls = 0;
    const jittery = paired(
      (n) => {
        calls++;
        if (calls === 10) return 0; // simulate 0ms coarse-timer glitch
        if (calls === 11) return n * 2.5; // spike
        return n * 0.5;
      },
      () => true,
    );
    assert.ok(Number.isFinite(jittery.ms) && jittery.ms > 0);
    assert.ok(Number.isFinite(jittery.ratio));
  });

  it("still throws Failure(cut-short) when a loop is compiled away or checksum fails", () => {
    let constantErr: unknown;
    try {
      paired(
        () => 25, // constant time regardless of n => ratio = 1.0 < SHORT
        () => true,
      );
    } catch (e) {
      constantErr = e;
    }
    assert.equal(kindOf(constantErr), "cut-short");

    let checksumErr: unknown;
    try {
      paired(
        (n) => n * 0.5,
        () => false,
      );
    } catch (e) {
      checksumErr = e;
    }
    assert.equal(kindOf(checksumErr), "cut-short");
  });

  it("runs compiled ceilings_plain.wasm and ceilings_relaxed_plain.wasm with exact checksums", async () => {
    const plainBytes = readFileSync(resolve(ROOT, "src", "runtime", "built", "ceilings_plain.wasm"));
    const relaxedBytes = readFileSync(resolve(ROOT, "src", "runtime", "built", "ceilings_relaxed_plain.wasm"));
    const memory = new WebAssembly.Memory({ initial: 4 });
    const plain = (await WebAssembly.instantiate(plainBytes, { env: { memory } })).instance
      .exports as unknown as CeilingsPlainExports;
    const relaxed = (await WebAssembly.instantiate(relaxedBytes, { env: { memory } })).instance
      .exports as unknown as CeilingsRelaxedExports;

    const base = 4096;
    const bytes = 4096;
    const ints = new Int32Array(memory.buffer, base, bytes / 4);
    const lanes = [0, 0, 0, 0];
    for (let i = 0; i < ints.length; i++) {
      const v = (i * 17 - 500) | 0;
      ints[i] = v;
      lanes[i & 3] = (lanes[i & 3] + v) | 0;
    }
    const passes = 5;
    const expectedRead = lanes.reduce((acc, lane) => acc ^ Math.imul(passes, lane), 0);
    assert.equal(plain.read(base, bytes, passes), expectedRead);

    const fmaVal = plain.fma(4, 1, 0.9999, 1e-7);
    assert.ok(Number.isFinite(fmaVal) && fmaVal > 0);

    const dotRegVal = relaxed.dotRegisters(8, 3, 5, 1);
    assert.ok(Number.isInteger(dotRegVal));
  });
});
