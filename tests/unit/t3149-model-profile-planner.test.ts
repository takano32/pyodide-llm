// tests/unit/t3149-model-profile-planner.test.ts (T3149.3.2):
// Operational profile verification across all 2,121 catalog models × 6 memory tiers
// (2 / 4 / 6.5 / 8 / 16 / 32 GiB) × 14 browser/device environments:
// first-load gating, memory ceilings, monotonic fit/OOM decisions, WebGPU/WASM
// backend selection, Safari maxBufferSize guards, and OPFS cache reuse.

import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { deviceKeyOf } from "../../src/benchmark/tables/export.ts";
import { MODELS } from "../../src/models/listed.ts";
import {
  MOBILE_MAX_BUFFER_BYTES,
  PAGE_MEMORY,
  UNASKED_BYTES,
  asksBefore,
  exceedsMaxBuffer,
  fits,
  memoryWarning,
  modelBytes,
  requiredMemoryGb,
} from "../../src/models/memory.ts";
import { type CompatibilityLevel, assessCompatibility } from "../../src/models/picker-meta.ts";
import { assessInMemoryModelFallback } from "../../src/page/persistence.ts";
import { BOTH_ON_8, formatPlacementTelemetry, weightsPlace } from "../../src/runtime/forward/alone.ts";
import {
  FLOW_BYTES_DEFAULT,
  FLOW_BYTES_MID,
  FLOW_BYTES_MOBILE,
  gpuOnlyFlowBytes,
  measureGpuOnlyPeakRamSavings,
} from "../../src/runtime/forward/aloneplan.ts";
import { safariTablesFit } from "../../src/runtime/forward/gpufit.ts";

const EXPECTED_CATALOG_COUNT = 2121;
const MEMORY_TIERS_GIB = [2, 4, 6.5, 8, 16, 32] as const;
const COMPAT_RANK: Record<CompatibilityLevel, number> = {
  exceeds: 0,
  heavy: 1,
  comfortable: 2,
};
const PLACE_RANK: Record<"cpu" | "gpu" | "both", number> = {
  cpu: 0,
  gpu: 1,
  both: 2,
};

interface EnvironmentProfile {
  readonly id: string;
  readonly userAgent: string;
  readonly threads: number;
  readonly deviceMemory?: number;
  readonly hasWebGpu: boolean;
  readonly gpuAdapter?: string;
  readonly maxBufferSize?: number;
  readonly opfsSupported: boolean;
}

const FOURTEEN_ENVIRONMENTS: readonly EnvironmentProfile[] = [
  {
    id: "ios-safari-se-cpu",
    userAgent:
      "Mozilla/5.0 (iPhone; CPU iPhone OS 18_1 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.1 Mobile/15E148 Safari/604.1",
    threads: 6,
    hasWebGpu: false,
    maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    opfsSupported: false,
  },
  {
    id: "ios-safari-15pro-webgpu",
    userAgent:
      "Mozilla/5.0 (iPhone; CPU iPhone OS 18_3 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.3 Mobile/15E148 Safari/604.1",
    threads: 6,
    hasWebGpu: true,
    gpuAdapter: "Apple GPU",
    maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    opfsSupported: true,
  },
  {
    id: "android-chrome-2gb-wasm",
    userAgent:
      "Mozilla/5.0 (Linux; Android 14; Pixel 6a) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Mobile Safari/537.36",
    threads: 4,
    deviceMemory: 2,
    hasWebGpu: false,
    opfsSupported: true,
  },
  {
    id: "android-chrome-4gb-webgpu",
    userAgent:
      "Mozilla/5.0 (Linux; Android 14; Pixel 7a) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Mobile Safari/537.36",
    threads: 8,
    deviceMemory: 4,
    hasWebGpu: true,
    gpuAdapter: "ARM Mali-G710",
    maxBufferSize: 256 * 1024 * 1024,
    opfsSupported: true,
  },
  {
    id: "android-chrome-6.5gb-webgpu",
    userAgent:
      "Mozilla/5.0 (Linux; Android 15; Pixel 8) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/132.0.0.0 Mobile Safari/537.36",
    threads: 8,
    deviceMemory: 6.5,
    hasWebGpu: true,
    gpuAdapter: "ARM Immortalis-G715",
    maxBufferSize: 1024 * 1024 * 1024,
    opfsSupported: true,
  },
  {
    id: "android-chrome-8gb-webgpu",
    userAgent:
      "Mozilla/5.0 (Linux; Android 15; Pixel 9) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/132.0.0.0 Mobile Safari/537.36",
    threads: 8,
    deviceMemory: 8,
    hasWebGpu: true,
    gpuAdapter: "Qualcomm Adreno (TM) 750",
    maxBufferSize: 1024 * 1024 * 1024,
    opfsSupported: true,
  },
  {
    id: "android-firefox-wasm",
    userAgent: "Mozilla/5.0 (Android 15; Mobile; rv:134.0) Gecko/134.0 Firefox/134.0",
    threads: 8,
    hasWebGpu: false,
    opfsSupported: true,
  },
  {
    id: "macos-safari-m3-webgpu",
    userAgent:
      "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 Safari/605.1.15",
    threads: 8,
    hasWebGpu: true,
    gpuAdapter: "Apple M3",
    maxBufferSize: 2 * 1024 * 1024 * 1024,
    opfsSupported: true,
  },
  {
    id: "macos-chrome-m3-16gb",
    userAgent:
      "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/132.0.0.0 Safari/537.36",
    threads: 12,
    deviceMemory: 16,
    hasWebGpu: true,
    gpuAdapter: "Apple M3 Pro",
    maxBufferSize: 4 * 1024 * 1024 * 1024,
    opfsSupported: true,
  },
  {
    id: "windows-chrome-8gb-igpu",
    userAgent:
      "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/132.0.0.0 Safari/537.36",
    threads: 8,
    deviceMemory: 8,
    hasWebGpu: true,
    gpuAdapter: "Intel(R) Iris(R) Xe Graphics",
    maxBufferSize: 2 * 1024 * 1024 * 1024,
    opfsSupported: true,
  },
  {
    id: "windows-chrome-16gb-rtx",
    userAgent:
      "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/132.0.0.0 Safari/537.36",
    threads: 16,
    deviceMemory: 16,
    hasWebGpu: true,
    gpuAdapter: "NVIDIA GeForce RTX 4070",
    maxBufferSize: 4 * 1024 * 1024 * 1024,
    opfsSupported: true,
  },
  {
    id: "windows-edge-32gb-rtx",
    userAgent:
      "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/132.0.0.0 Safari/537.36 Edg/132.0.0.0",
    threads: 24,
    deviceMemory: 32,
    hasWebGpu: true,
    gpuAdapter: "NVIDIA GeForce RTX 4090",
    maxBufferSize: 4 * 1024 * 1024 * 1024,
    opfsSupported: true,
  },
  {
    id: "linux-firefox-wasm",
    userAgent: "Mozilla/5.0 (X11; Linux x86_64; rv:134.0) Gecko/20100101 Firefox/134.0",
    threads: 16,
    hasWebGpu: false,
    opfsSupported: true,
  },
  {
    id: "linux-chrome-8gb-no-opfs",
    userAgent:
      "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/132.0.0.0 Safari/537.36",
    threads: 12,
    deviceMemory: 8,
    hasWebGpu: true,
    gpuAdapter: "AMD Radeon RX 7800 XT",
    maxBufferSize: 2 * 1024 * 1024 * 1024,
    opfsSupported: false,
  },
];

function derivePlacementFootprint(weightBytes: number) {
  const cpu = weightBytes + PAGE_MEMORY;
  const gpu = Math.round(weightBytes * 0.92);
  const gpuOnly = Math.round(weightBytes * 0.14) + PAGE_MEMORY;
  return { cpu, gpu, gpuOnly };
}

describe("T3149.3.2: 2,121 models × 6 memory tiers × 14 environments operational profile planner", () => {
  it("loads all 2,121 catalog/models.json entries in lockstep with MODELS and produces zero NaN/negative memory estimates", () => {
    const raw = JSON.parse(fs.readFileSync(path.resolve("catalog/models.json"), "utf8")) as {
      models: Array<{ id: string }>;
    };
    expect(raw.models).toHaveLength(EXPECTED_CATALOG_COUNT);
    expect(MODELS).toHaveLength(EXPECTED_CATALOG_COUNT);
    expect(raw.models.map((m) => m.id)).toEqual(MODELS.map((m) => m.id));

    for (const entry of MODELS) {
      const keptBytes = modelBytes(entry, true);
      const unkeptBytes = modelBytes(entry, false);
      expect(keptBytes, `${entry.id}: modelBytes(keeps=true)`).toBeDefined();
      expect(unkeptBytes, `${entry.id}: modelBytes(keeps=false)`).toBeDefined();
      const kb = keptBytes ?? -1;
      const ub = unkeptBytes ?? -1;
      expect(Number.isFinite(kb), `${entry.id}: finite keptBytes`).toBe(true);
      expect(Number.isFinite(ub), `${entry.id}: finite unkeptBytes`).toBe(true);
      expect(kb, `${entry.id}: positive keptBytes`).toBeGreaterThan(0);
      expect(ub, `${entry.id}: positive unkeptBytes`).toBeGreaterThan(0);
      // Cache reuse (OPFS keeps=true) must never require more RAM than keeps=false
      expect(ub, `${entry.id}: unkept >= kept`).toBeGreaterThanOrEqual(kb);

      const reqKept = requiredMemoryGb(entry, true);
      const reqUnkept = requiredMemoryGb(entry, false);
      expect([4, 8, 16]).toContain(reqKept);
      expect([4, 8, 16]).toContain(reqUnkept);
      expect(reqUnkept).toBeGreaterThanOrEqual(reqKept);

      // First-load prompt gate consistency
      expect(asksBefore(entry)).toBe((entry.download ?? 0) > UNASKED_BYTES);

      // GPU-only peak RAM savings must never yield NaN or negative figures
      const savings = measureGpuOnlyPeakRamSavings({
        checkpointBytes: kb,
        gpuOffloadedBytes: Math.round(kb * 0.85),
        deviceMemoryGb: 8,
      });
      expect(Number.isFinite(savings.cpuFullPeakBytes)).toBe(true);
      expect(Number.isFinite(savings.gpuOnlyPeakBytes)).toBe(true);
      expect(Number.isFinite(savings.savedBytes)).toBe(true);
      expect(Number.isFinite(savings.reductionPercent)).toBe(true);
      expect(savings.cpuFullPeakBytes).toBeGreaterThan(0);
      expect(savings.gpuOnlyPeakBytes).toBeGreaterThanOrEqual(0);
      expect(savings.savedBytes).toBeGreaterThanOrEqual(0);
      expect(savings.reductionPercent).toBeGreaterThanOrEqual(0);
      expect(savings.reductionPercent).toBeLessThanOrEqual(100);
    }
  });

  it("enforces monotonic fit/OOM, compatibility, placement, and staging decisions across 2/4/6.5/8/16/32 GiB tiers for all 2,121 models", () => {
    // Staging window budgets are monotonically non-decreasing across tiers
    const flowWindows = MEMORY_TIERS_GIB.map((tier) => gpuOnlyFlowBytes(tier));
    expect(flowWindows).toEqual([
      FLOW_BYTES_MOBILE,
      FLOW_BYTES_MOBILE,
      FLOW_BYTES_MID,
      FLOW_BYTES_MID,
      FLOW_BYTES_DEFAULT,
      FLOW_BYTES_DEFAULT,
    ]);

    const fitCountsByTier = MEMORY_TIERS_GIB.map(() => 0);

    for (const entry of MODELS) {
      const weightBytes = modelBytes(entry, true) ?? entry.download ?? entry.bytes ?? 0;
      const footprint = derivePlacementFootprint(weightBytes);

      let prevFits = false;
      let prevCompatGpu = -1;
      let prevCompatCpu = -1;
      let prevPlaceGpu = -1;
      let prevPlaceCpu = -1;
      let prevInMemExceeds = true;
      let prevInMemCeiling = 0;

      for (let i = 0; i < MEMORY_TIERS_GIB.length; i += 1) {
        const tier = MEMORY_TIERS_GIB[i];

        // 1. memory.ts fits() monotonicity
        const doesFit = fits(entry, tier, true);
        if (doesFit) fitCountsByTier[i] += 1;
        if (prevFits) {
          expect(doesFit, `${entry.id}: fits() regressed at ${tier} GiB`).toBe(true);
        }
        prevFits = doesFit;

        // Warning string is empty iff fits() is true
        const warning = memoryWarning(entry, tier, true);
        expect(warning === "").toBe(doesFit);

        // 2. picker-meta.ts assessCompatibility() monotonicity for both WebGPU and WASM
        const compatGpu = assessCompatibility(entry, {
          deviceMemory: tier,
          hasWebGpu: true,
          keeps: true,
        });
        const compatCpu = assessCompatibility(entry, {
          deviceMemory: tier,
          hasWebGpu: false,
          keeps: true,
        });

        expect(Number.isFinite(compatGpu.estimatedMemoryBytes)).toBe(true);
        expect(compatGpu.estimatedMemoryBytes).toBeGreaterThan(0);
        expect(compatGpu.backendHint).toBe("WebGPU + CPU");
        expect(compatCpu.backendHint).toBe("CPU (WASM SIMD)");
        expect(compatGpu.estimatedMemoryBytes).toBe(compatCpu.estimatedMemoryBytes);

        const rankGpu = COMPAT_RANK[compatGpu.level];
        const rankCpu = COMPAT_RANK[compatCpu.level];
        expect(rankGpu, `${entry.id}: GPU compat regressed at ${tier} GiB`).toBeGreaterThanOrEqual(prevCompatGpu);
        expect(rankCpu, `${entry.id}: CPU compat regressed at ${tier} GiB`).toBeGreaterThanOrEqual(prevCompatCpu);
        prevCompatGpu = rankGpu;
        prevCompatCpu = rankCpu;

        // 3. forward/alone.ts weightsPlace() monotonicity & valid GPU/WASM placement
        const placeGpu = weightsPlace({ ...footprint, deviceMemory: tier, eligible: true });
        const placeCpu = weightsPlace({ ...footprint, deviceMemory: tier, eligible: false });

        expect(["cpu", "gpu", "both"]).toContain(placeGpu.mode);
        expect(["cpu", "both"]).toContain(placeCpu.mode);
        expect(placeCpu.mode, `${entry.id}: ineligible model must not enter gpu-only`).not.toBe("gpu");

        const pRankGpu = PLACE_RANK[placeGpu.mode];
        const pRankCpu = PLACE_RANK[placeCpu.mode];
        expect(pRankGpu, `${entry.id}: GPU placement regressed at ${tier} GiB`).toBeGreaterThanOrEqual(prevPlaceGpu);
        expect(pRankCpu, `${entry.id}: CPU placement regressed at ${tier} GiB`).toBeGreaterThanOrEqual(prevPlaceCpu);
        prevPlaceGpu = pRankGpu;
        prevPlaceCpu = pRankCpu;

        const telemetry = formatPlacementTelemetry({ ...footprint, deviceMemory: tier, eligible: true }, placeGpu);
        expect(Number.isFinite(telemetry.cpuGiB) && telemetry.cpuGiB > 0).toBe(true);
        expect(Number.isFinite(telemetry.gpuGiB) && telemetry.gpuGiB >= 0).toBe(true);
        expect(Number.isFinite(telemetry.combinedGiB) && telemetry.combinedGiB > 0).toBe(true);
        expect(Number.isFinite(telemetry.thresholdGiB) && telemetry.thresholdGiB > 0).toBe(true);
        expect(Number.isFinite(telemetry.headroomGiB)).toBe(true);
        expect(telemetry.thresholdGiB).toBe(tier >= 8 ? BOTH_ON_8 / 2 ** 30 : tier / 2);

        // 4. persistence.ts in-memory fallback (no OPFS) monotonicity
        const fallback = assessInMemoryModelFallback({
          opfsSupported: false,
          modelBytes: weightBytes,
          deviceMemoryGb: tier,
        });
        expect(Number.isFinite(fallback.maxRecommendedModelBytes)).toBe(true);
        expect(fallback.maxRecommendedModelBytes).toBeGreaterThanOrEqual(prevInMemCeiling);
        if (!prevInMemExceeds) {
          expect(fallback.exceedsLimit, `${entry.id}: in-memory fallback regressed at ${tier} GiB`).toBe(false);
        }
        prevInMemCeiling = fallback.maxRecommendedModelBytes;
        prevInMemExceeds = fallback.exceedsLimit;
      }
    }

    // Aggregate catalog fit counts must be monotonically non-decreasing across tiers
    for (let i = 1; i < fitCountsByTier.length; i += 1) {
      expect(fitCountsByTier[i]).toBeGreaterThanOrEqual(fitCountsByTier[i - 1]);
    }
    expect(fitCountsByTier[0]).toBeGreaterThan(0);
    expect(fitCountsByTier[fitCountsByTier.length - 1]).toBeGreaterThan(fitCountsByTier[0]);
  });

  it("tracks all 14 environments × 2,121 models for WebGPU/WASM selection, OPFS cache reuse, and Safari buffer ceilings", () => {
    expect(FOURTEEN_ENVIRONMENTS).toHaveLength(14);

    // Every environment produces a deterministic non-empty device key
    const deviceKeys = FOURTEEN_ENVIRONMENTS.map((env) =>
      deviceKeyOf(
        {
          userAgent: env.userAgent,
          threads: env.threads,
          memory: env.deviceMemory ?? null,
        },
        env.gpuAdapter ? { adapter: env.gpuAdapter } : null,
      ),
    );
    for (const key of deviceKeys) {
      expect(key.length).toBeGreaterThan(0);
      expect(key).not.toContain("NaN");
    }

    const safariBufferLimits = [
      256 * 1024 * 1024,
      MOBILE_MAX_BUFFER_BYTES,
      1024 * 1024 * 1024,
      2 * 1024 * 1024 * 1024,
      4 * 1024 * 1024 * 1024,
    ] as const;

    for (const env of FOURTEEN_ENVIRONMENTS) {
      let webGpuCount = 0;
      let wasmCount = 0;

      for (const entry of MODELS) {
        const compat = assessCompatibility(entry, {
          deviceMemory: env.deviceMemory,
          hasWebGpu: env.hasWebGpu,
          keeps: env.opfsSupported,
          maxBufferSize: env.maxBufferSize,
        });

        expect(["comfortable", "heavy", "exceeds"]).toContain(compat.level);
        expect(Number.isFinite(compat.estimatedMemoryBytes)).toBe(true);
        expect(compat.estimatedMemoryBytes).toBeGreaterThan(0);

        if (env.hasWebGpu) {
          expect(compat.backendHint).toBe("WebGPU + CPU");
          webGpuCount += 1;
        } else {
          expect(compat.backendHint).toBe("CPU (WASM SIMD)");
          wasmCount += 1;
        }

        const weightBytes = modelBytes(entry, env.opfsSupported) ?? entry.download ?? entry.bytes ?? 0;
        const bufferOver = exceedsMaxBuffer(entry, env.maxBufferSize, env.opfsSupported);
        if (bufferOver) {
          expect(compat.bufferWarning).toBeDefined();
          expect(compat.level).not.toBe("comfortable");
        }

        // OPFS cache reuse vs in-memory fallback check
        const storagePlan = assessInMemoryModelFallback({
          opfsSupported: env.opfsSupported,
          modelBytes: weightBytes,
          deviceMemoryGb: env.deviceMemory,
        });
        expect(storagePlan.mode).toBe(env.opfsSupported ? "opfs" : "in-memory-fallback");
        if (env.opfsSupported) {
          expect(storagePlan.exceedsLimit).toBe(false);
        }

        // Placement check with environment's WebGPU eligibility
        const place = weightsPlace({
          ...derivePlacementFootprint(weightBytes),
          deviceMemory: env.deviceMemory,
          eligible: env.hasWebGpu,
        });
        expect(["cpu", "gpu", "both"]).toContain(place.mode);
        if (!env.hasWebGpu) {
          expect(place.mode).not.toBe("gpu");
        }
      }

      expect(webGpuCount + wasmCount).toBe(EXPECTED_CATALOG_COUNT);
    }

    // Safari (deviceMemory === undefined) GPU table fit must be monotonic in maxBufferSize
    for (const entry of MODELS) {
      const weightBytes = modelBytes(entry, true) ?? entry.download ?? entry.bytes ?? 0;
      const tableBytes = Math.round(weightBytes * 0.25);
      let prevFits = false;
      for (const limit of safariBufferLimits) {
        const ok = safariTablesFit({
          totalGpuBytes: weightBytes,
          tableBytes,
          embeddingBytes: tableBytes,
          maxBufferSize: limit,
          deviceMemory: undefined,
          sharedClassifier: true,
        });
        if (prevFits) {
          expect(ok, `${entry.id}: safariTablesFit regressed at maxBufferSize=${limit}`).toBe(true);
        }
        prevFits = ok;
      }
      // Negative sizes must always be rejected
      expect(
        safariTablesFit({
          totalGpuBytes: -1,
          tableBytes: 0,
          maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
          deviceMemory: undefined,
        }),
      ).toBe(false);
    }
  });
});
