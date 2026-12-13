// tests/unit/kernels-bench-regression.test.ts (T1990):
// WASM kernel microbenchmark regression threshold (-15% warning / degradation detection)
// contract tests + lightweight real simdkernel_plain.wasm throughput verification.
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import type { CpuKernelRow } from "../../src/runtime/contracts/benchmark.ts";

const DEFAULT_WARN_RATIO = 0.85; // -15% throughput regression warning threshold

type RegressionStatus = "ok" | "warn" | "invalid";

type RegressionVerdict = {
  kernel: string;
  status: RegressionStatus;
  baseline: number;
  current: number;
  ratio: number;
  deltaPct: number;
  thresholdRatio: number;
  warning?: string;
  reason?: string;
};

type KernelBenchSample = {
  kernel: string;
  throughput: number;
  baseline: number;
};

type SuiteRegressionReport = {
  verdicts: RegressionVerdict[];
  warnings: RegressionVerdict[];
  invalids: RegressionVerdict[];
  hasWarnings: boolean;
  hasInvalids: boolean;
};

function evaluateThroughputRegression(
  kernel: string,
  current: number,
  baseline: number,
  thresholdRatio: number = DEFAULT_WARN_RATIO,
): RegressionVerdict {
  if (!Number.isFinite(thresholdRatio) || thresholdRatio <= 0 || thresholdRatio > 1) {
    return {
      kernel,
      status: "invalid",
      baseline,
      current,
      ratio: Number.NaN,
      deltaPct: Number.NaN,
      thresholdRatio,
      reason: `invalid thresholdRatio=${String(thresholdRatio)} (must be finite in (0, 1])`,
    };
  }
  if (!Number.isFinite(baseline) || baseline <= 0) {
    return {
      kernel,
      status: "invalid",
      baseline,
      current,
      ratio: Number.NaN,
      deltaPct: Number.NaN,
      thresholdRatio,
      reason: `invalid baseline=${String(baseline)} (must be finite and > 0)`,
    };
  }
  if (!Number.isFinite(current) || current < 0) {
    return {
      kernel,
      status: "invalid",
      baseline,
      current,
      ratio: Number.NaN,
      deltaPct: Number.NaN,
      thresholdRatio,
      reason: `invalid current=${String(current)} (must be finite and >= 0)`,
    };
  }

  const ratio = current / baseline;
  const deltaPct = (ratio - 1) * 100;

  if (ratio < thresholdRatio) {
    const dropPct = ((1 - ratio) * 100).toFixed(2);
    const limitPct = ((1 - thresholdRatio) * 100).toFixed(0);
    return {
      kernel,
      status: "warn",
      baseline,
      current,
      ratio,
      deltaPct,
      thresholdRatio,
      warning: `${kernel}: throughput regressed by -${dropPct}% (ratio=${ratio.toFixed(4)} < ${thresholdRatio.toFixed(2)}, -${limitPct}% warning threshold)`,
    };
  }

  return {
    kernel,
    status: "ok",
    baseline,
    current,
    ratio,
    deltaPct,
    thresholdRatio,
  };
}

function evaluateKernelBenchSuite(
  samples: readonly KernelBenchSample[],
  thresholdRatio: number = DEFAULT_WARN_RATIO,
): SuiteRegressionReport {
  const verdicts = samples.map((s) =>
    evaluateThroughputRegression(s.kernel, s.throughput, s.baseline, thresholdRatio),
  );
  const warnings = verdicts.filter((v) => v.status === "warn");
  const invalids = verdicts.filter((v) => v.status === "invalid");
  return {
    verdicts,
    warnings,
    invalids,
    hasWarnings: warnings.length > 0,
    hasInvalids: invalids.length > 0,
  };
}

function computeRowBandwidthGBps(row: CpuKernelRow): number {
  if (row.ms === undefined || !Number.isFinite(row.ms) || row.ms <= 0) return Number.NaN;
  if (!Number.isFinite(row.bytes) || row.bytes <= 0) return Number.NaN;
  // bytes / ms === KB/s; divide by 1e6 -> GB/s (decimal, matching benchmark/sections.ts)
  return row.bytes / (row.ms * 1e6);
}

type SimdPlainExports = {
  mul_mat_vec_f32(xout: number, x: number, w: number, n: number, r0: number, r1: number): void;
  to_f16(out: number, x: number, n: number): number;
};

function loadSimdPlainExports(exports: WebAssembly.Exports): SimdPlainExports {
  const { mul_mat_vec_f32, to_f16 } = exports;
  if (typeof mul_mat_vec_f32 !== "function" || typeof to_f16 !== "function") {
    throw new Error("simdkernel_plain.wasm missing expected exports (mul_mat_vec_f32, to_f16)");
  }
  return {
    mul_mat_vec_f32: (xout, x, w, n, r0, r1) => {
      mul_mat_vec_f32(xout, x, w, n, r0, r1);
    },
    to_f16: (out, x, n) => Number(to_f16(out, x, n)),
  };
}

describe("WASM kernel microbenchmark -15% regression threshold evaluator (T1990)", () => {
  it("passes at or above the 0.85 threshold (exact boundary, parity, and speedup)", () => {
    const exactBoundary = evaluateThroughputRegression("mul_mat_vec_f32", 85, 100);
    expect(exactBoundary.status).toBe("ok");
    expect(exactBoundary.ratio).toBeCloseTo(0.85, 10);
    expect(exactBoundary.deltaPct).toBeCloseTo(-15, 10);
    expect(exactBoundary.warning).toBeUndefined();

    const parity = evaluateThroughputRegression("mul_mat_vec_q8", 120, 120);
    expect(parity.status).toBe("ok");
    expect(parity.ratio).toBe(1);
    expect(parity.deltaPct).toBe(0);

    const speedup = evaluateThroughputRegression("mul_mat_vec_mxfp4", 132, 100);
    expect(speedup.status).toBe("ok");
    expect(speedup.ratio).toBeCloseTo(1.32, 10);
    expect(speedup.deltaPct).toBeCloseTo(32, 10);
  });

  it("emits a regression warning strictly below the 0.85 (-15%) threshold", () => {
    const slightDrop = evaluateThroughputRegression("mul_mat_vec_f32", 84.99, 100);
    expect(slightDrop.status).toBe("warn");
    expect(slightDrop.ratio).toBeLessThan(DEFAULT_WARN_RATIO);
    expect(slightDrop.deltaPct).toBeLessThan(-15);
    expect(slightDrop.warning).toContain("mul_mat_vec_f32");
    expect(slightDrop.warning).toContain("-15%");

    const severeDrop = evaluateThroughputRegression("mul_mat_vec_q8", 50, 100);
    expect(severeDrop.status).toBe("warn");
    expect(severeDrop.ratio).toBeCloseTo(0.5, 10);
    expect(severeDrop.deltaPct).toBeCloseTo(-50, 10);

    const stalled = evaluateThroughputRegression("flash_attn", 0, 100);
    expect(stalled.status).toBe("warn");
    expect(stalled.ratio).toBe(0);
    expect(stalled.deltaPct).toBe(-100);
  });

  it("rejects zero, negative, NaN, and non-finite baselines/measurements/thresholds as invalid", () => {
    const cases: readonly [string, number, number, number?][] = [
      ["zero_baseline", 100, 0],
      ["neg_baseline", 100, -10],
      ["nan_baseline", 100, Number.NaN],
      ["inf_baseline", 100, Number.POSITIVE_INFINITY],
      ["neg_current", -1, 100],
      ["nan_current", Number.NaN, 100],
      ["inf_current", Number.POSITIVE_INFINITY, 100],
      ["bad_threshold_zero", 100, 100, 0],
      ["bad_threshold_gt1", 100, 100, 1.1],
      ["bad_threshold_nan", 100, 100, Number.NaN],
    ];

    for (const [name, current, baseline, threshold] of cases) {
      const verdict = evaluateThroughputRegression(name, current, baseline, threshold);
      expect(verdict.status, name).toBe("invalid");
      expect(Number.isNaN(verdict.ratio), `${name} ratio should be NaN`).toBe(true);
      expect(verdict.reason, `${name} should provide reason`).toBeTruthy();
    }
  });

  it("aggregates multi-kernel benchmark suites and integrates with CpuKernelRow bandwidth metrics", () => {
    const healthyRow: CpuKernelRow = {
      kernel: "mul_mat_vec_q8",
      weights: "int8",
      relaxed: false,
      tokens: 1,
      values: 2048 * 2048,
      bytes: 4_194_304,
      copies: 1,
      ms: 0.4,
      passes: 5,
      ratio: 1.02,
    };
    const degradedRow: CpuKernelRow = {
      kernel: "mul_mat_vec_ternary",
      weights: "ternary",
      relaxed: false,
      tokens: 1,
      values: 2048 * 2048,
      bytes: 1_048_576,
      copies: 1,
      ms: 0.25,
      passes: 5,
      ratio: 1.04,
    };

    const q8GBps = computeRowBandwidthGBps(healthyRow);
    const ternaryGBps = computeRowBandwidthGBps(degradedRow);
    expect(q8GBps).toBeGreaterThan(0);
    expect(ternaryGBps).toBeGreaterThan(0);

    const report = evaluateKernelBenchSuite([
      { kernel: healthyRow.kernel, throughput: q8GBps, baseline: q8GBps * 1.05 }, // ~0.952 -> ok
      { kernel: degradedRow.kernel, throughput: ternaryGBps, baseline: ternaryGBps * 1.3 }, // ~0.769 -> warn
      { kernel: "skipped_kernel", throughput: computeRowBandwidthGBps({ ...healthyRow, ms: undefined }), baseline: 10 },
    ]);

    expect(report.verdicts).toHaveLength(3);
    expect(report.hasWarnings).toBe(true);
    expect(report.warnings.map((w) => w.kernel)).toEqual(["mul_mat_vec_ternary"]);
    expect(report.hasInvalids).toBe(true);
    expect(report.invalids.map((v) => v.kernel)).toEqual(["skipped_kernel"]);
  });
});

describe("live simdkernel_plain.wasm microbenchmark throughput sanity", () => {
  it("executes mul_mat_vec_f32 and to_f16 with verified output and positive finite throughput", async () => {
    const wasmBytes = readFileSync("src/runtime/built/simdkernel_plain.wasm");
    const memory = new WebAssembly.Memory({ initial: 8 });
    const { instance } = await WebAssembly.instantiate(wasmBytes, { env: { memory } });
    const simd = loadSimdPlainExports(instance.exports);

    const n = 256;
    const rows = 64;
    const xOff = 0;
    const wOff = 2048;
    const outOff = wOff + rows * n * 4;
    const f16Off = outOff + rows * 4 + 256;

    const x = new Float32Array(memory.buffer, xOff, n);
    const w = new Float32Array(memory.buffer, wOff, rows * n);
    const out = new Float32Array(memory.buffer, outOff, rows);

    for (let i = 0; i < n; i++) x[i] = ((i % 13) - 6) * 0.125;
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < n; c++) w[r * n + c] = (((r + c) % 7) - 3) * 0.0625;
    }

    // Warmup
    simd.mul_mat_vec_f32(outOff, xOff, wOff, n, 0, rows);
    const badF16 = simd.to_f16(f16Off, outOff, rows);
    expect(badF16).toBe(0);

    // Timed micro-invocation loop
    const iterations = 64;
    const startNs = process.hrtime.bigint();
    for (let iter = 0; iter < iterations; iter++) {
      simd.mul_mat_vec_f32(outOff, xOff, wOff, n, 0, rows);
    }
    const elapsedNs = process.hrtime.bigint() - startNs;

    // Verify numeric output against reference dot product on row 0 and last row
    for (const r of [0, rows - 1]) {
      let expected = 0;
      for (let c = 0; c < n; c++) expected += w[r * n + c] * x[c];
      expect(out[r]).toBeCloseTo(expected, 4);
    }

    // Compute throughput in GB/s (bytes read per invocation = weights + input vector)
    const elapsedSec = Math.max(Number(elapsedNs) / 1e9, 1e-9);
    const bytesPerIter = (rows * n + n) * 4;
    const gbPerSec = (bytesPerIter * iterations) / (elapsedSec * 1e9);

    expect(Number.isFinite(gbPerSec)).toBe(true);
    expect(gbPerSec).toBeGreaterThan(0);

    // Self-baseline passes; simulated -20% degradation triggers -15% warning
    expect(evaluateThroughputRegression("simdkernel_plain:mul_mat_vec_f32", gbPerSec, gbPerSec).status).toBe("ok");
    const degraded = evaluateThroughputRegression("simdkernel_plain:mul_mat_vec_f32", gbPerSec * 0.8, gbPerSec);
    expect(degraded.status).toBe("warn");
    expect(degraded.ratio).toBeCloseTo(0.8, 10);
  });
});
