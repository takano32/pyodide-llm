import { describe, expect, it, vi } from "vitest";
import {
  SharedPipelineLayoutCache,
  parseWorkgroupSize,
  validateWorkgroupSizeLimits,
} from "../../src/runtime/gpu/pipeline-cache.ts";
import { WGSL_MODULES } from "../../src/runtime/shaders/wgsl-bundle.ts";

describe("T1074: WGSL @workgroup_size pre-validation against device compute limits", () => {
  const MOBILE_MIN_LIMITS = {
    maxComputeWorkgroupSizeX: 256,
    maxComputeWorkgroupSizeY: 256,
    maxComputeWorkgroupSizeZ: 64,
    maxComputeInvocationsPerWorkgroup: 256,
  };

  it("parses literal, const, and override @workgroup_size declarations accurately", () => {
    expect(parseWorkgroupSize("@compute @workgroup_size(64) fn main() {}")).toEqual({
      x: 64,
      y: 1,
      z: 1,
      invocations: 64,
    });
    expect(parseWorkgroupSize("@compute @workgroup_size(8, 8, 2) fn main() {}")).toEqual({
      x: 8,
      y: 8,
      z: 2,
      invocations: 128,
    });
    expect(
      parseWorkgroupSize("const WG_SIZE: u32 = 128u;\n@compute @workgroup_size(WG_SIZE) fn main() {}"),
    ).toEqual({
      x: 128,
      y: 1,
      z: 1,
      invocations: 128,
    });
    expect(
      parseWorkgroupSize("override workgroup_size_x: u32 = 64u;\n@compute @workgroup_size(workgroup_size_x) fn main() {}", {
        workgroup_size_x: 512,
      }),
    ).toEqual({
      x: 512,
      y: 1,
      z: 1,
      invocations: 512,
    });
  });

  it("rejects shaders exceeding mobile maxComputeWorkgroupSizeX or maxComputeInvocationsPerWorkgroup before pipeline creation", async () => {
    expect(() =>
      validateWorkgroupSizeLimits(
        "@compute @workgroup_size(512) fn main() {}",
        MOBILE_MIN_LIMITS,
        undefined,
        "oversized-x",
      ),
    ).toThrow(/maxComputeWorkgroupSizeX/);

    expect(() =>
      validateWorkgroupSizeLimits(
        "@compute @workgroup_size(16, 32, 1) fn main() {}",
        MOBILE_MIN_LIMITS,
        undefined,
        "oversized-invocations",
      ),
    ).toThrow(/maxComputeInvocationsPerWorkgroup/);

    const createComputePipelineAsync = vi.fn();
    const fakeDevice = {
      limits: MOBILE_MIN_LIMITS,
      createShaderModule: vi.fn(),
      createComputePipelineAsync,
      createBindGroupLayout: vi.fn(),
      createPipelineLayout: vi.fn(),
    } as unknown as GPUDevice;

    const cache = new SharedPipelineLayoutCache(fakeDevice);
    await expect(
      cache.createPipelineAsync(
        "override WG: u32 = 64u;\n@compute @workgroup_size(WG) fn main() {}",
        { WG: 512 },
        "override-too-large",
      ),
    ).rejects.toThrow(/maxComputeWorkgroupSizeX/);
    expect(createComputePipelineAsync).not.toHaveBeenCalled();
    expect(cache.getStats().failedCount).toBe(1);
  });

  it("verifies all bundled .wgsl modules fit within WebGPU minimum mobile limits (<= 256)", () => {
    let checkedComputeModules = 0;
    for (const [name, code] of Object.entries(WGSL_MODULES)) {
      const size = validateWorkgroupSizeLimits(code, MOBILE_MIN_LIMITS, undefined, name);
      if (size) {
        checkedComputeModules += 1;
        expect(size.x).toBeLessThanOrEqual(256);
        expect(size.invocations).toBeLessThanOrEqual(256);
      }
    }
    expect(checkedComputeModules).toBeGreaterThanOrEqual(10);
  });
});
