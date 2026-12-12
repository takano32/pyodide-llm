// tests/unit/device-memory-placement-matrix.test.ts (T1348): Exhaustive model placement,
// staging window, and fallback matrix across virtual low/mid/high deviceMemory (2 / 4 / 8 GB).
import { describe, expect, it } from "vitest";
import { formatPlacementTelemetry, weightsPlace } from "../../src/runtime/forward/alone.ts";
import {
  FLOW_BYTES_MID,
  FLOW_BYTES_MOBILE,
  gpuOnlyFlowBytes,
} from "../../src/runtime/forward/aloneplan.ts";
import { assessInMemoryModelFallback } from "../../src/page/persistence.ts";

const MiB = 1024 * 1024;

describe("Virtual deviceMemory=2/4/8 placement & fallback matrix (T1348)", () => {
  it("handles 2 GB low-memory devices (1 GiB placement room, 16 MiB staging, 256 MiB in-memory cap)", () => {
    // 150M small model fits both CPU and GPU copies
    const small = weightsPlace({
      cpu: 200 * MiB,
      gpu: 180 * MiB,
      gpuOnly: 60 * MiB,
      deviceMemory: 2,
      eligible: true,
    });
    expect(small.mode).toBe("both");

    // 1B model exceeds 1 GiB combined, so GPU-only takes over when eligible
    const medGpu = weightsPlace({
      cpu: 850 * MiB,
      gpu: 780 * MiB,
      gpuOnly: 140 * MiB,
      deviceMemory: 2,
      eligible: true,
    });
    expect(medGpu.mode).toBe("gpu");

    const medCpu = weightsPlace({
      cpu: 850 * MiB,
      gpu: 780 * MiB,
      gpuOnly: 140 * MiB,
      deviceMemory: 2,
      eligible: false,
    });
    expect(medCpu.mode).toBe("cpu");

    // 3B model exceeds 1 GiB even in GPU-only mode -> stays on CPU
    const large = weightsPlace({
      cpu: 2100 * MiB,
      gpu: 1900 * MiB,
      gpuOnly: 250 * MiB,
      deviceMemory: 2,
      eligible: true,
    });
    expect(large.mode).toBe("cpu");

    expect(gpuOnlyFlowBytes(2)).toBe(FLOW_BYTES_MOBILE);
    const fallback = assessInMemoryModelFallback({
      opfsSupported: false,
      modelBytes: 300 * MiB,
      deviceMemoryGb: 2,
    });
    expect(fallback.maxRecommendedModelBytes).toBe(256 * MiB);
    expect(fallback.exceedsLimit).toBe(true);
  });

  it("handles 4 GB mainstream mobile devices (2 GiB placement room, 16 MiB staging)", () => {
    const halfB = weightsPlace({
      cpu: 550 * MiB,
      gpu: 480 * MiB,
      gpuOnly: 100 * MiB,
      deviceMemory: 4,
      eligible: true,
    });
    expect(halfB.mode).toBe("both");

    const onePointFiveB = weightsPlace({
      cpu: 1300 * MiB,
      gpu: 1200 * MiB,
      gpuOnly: 220 * MiB,
      deviceMemory: 4,
      eligible: true,
    });
    expect(onePointFiveB.mode).toBe("gpu");

    const threeB = weightsPlace({
      cpu: 2200 * MiB,
      gpu: 2000 * MiB,
      gpuOnly: 300 * MiB,
      deviceMemory: 4,
      eligible: true,
    });
    expect(threeB.mode).toBe("cpu");

    expect(gpuOnlyFlowBytes(4)).toBe(FLOW_BYTES_MOBILE);
  });

  it("handles 8 GB devices (6.5 GiB BOTH_ON_8 threshold, 32 MiB staging, 7B GPU-only offload)", () => {
    const threeB = weightsPlace({
      cpu: 2200 * MiB,
      gpu: 2000 * MiB,
      gpuOnly: 300 * MiB,
      deviceMemory: 8,
      eligible: true,
    });
    expect(threeB.mode).toBe("both");

    const sevenBGpu = weightsPlace({
      cpu: 4400 * MiB,
      gpu: 4000 * MiB,
      gpuOnly: 600 * MiB,
      deviceMemory: 8,
      eligible: true,
    });
    expect(sevenBGpu.mode).toBe("gpu");

    const sevenBCpu = weightsPlace({
      cpu: 4400 * MiB,
      gpu: 4000 * MiB,
      gpuOnly: 600 * MiB,
      deviceMemory: 8,
      eligible: false,
    });
    expect(sevenBCpu.mode).toBe("cpu");

    const telemetry = formatPlacementTelemetry(
      {
        cpu: 4400 * MiB,
        gpu: 4000 * MiB,
        gpuOnly: 600 * MiB,
        deviceMemory: 8,
        eligible: true,
      },
      sevenBGpu,
    );
    expect(telemetry.mode).toBe("gpu");
    expect(telemetry.deviceMemoryGiB).toBe(8);
    expect(telemetry.thresholdGiB).toBe(6.5);
    expect(telemetry.line).toContain("mode=gpu");
    expect(gpuOnlyFlowBytes(8)).toBe(FLOW_BYTES_MID);
  });

  it("honors forced GPU-only mode when eligible and ignores NaN deviceMemory safely", () => {
    const forced = weightsPlace({
      cpu: 3000 * MiB,
      gpu: 2800 * MiB,
      gpuOnly: 500 * MiB,
      deviceMemory: 2,
      eligible: true,
      forced: true,
    });
    expect(forced.mode).toBe("gpu");

    const nanMem = weightsPlace({
      cpu: 500 * MiB,
      gpu: 450 * MiB,
      deviceMemory: Number.NaN,
      eligible: false,
    });
    expect(nanMem.mode).toBe("both");
  });
});
