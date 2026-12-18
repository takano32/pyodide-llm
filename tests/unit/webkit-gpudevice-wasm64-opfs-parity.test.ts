// tests/unit/webkit-gpudevice-wasm64-opfs-parity.test.ts (T3148.2.3):
// Regression tests for WebKit GPUDevice release/cleanup invariants, Wasm64 memory pressure
// guardrails, and OPFS fault-tolerance helpers.

import { afterEach, describe, expect, it, vi } from "vitest";
import {
  attachUncapturedErrorLogger,
  SharedPipelineLayoutCache,
} from "../../src/runtime/gpu/pipeline-cache.ts";
import {
  WASM64_HEAP_LIMIT,
  checkWasm64MemoryPressure,
} from "../../src/runtime/forward/memory.ts";
import {
  isQuotaExceededError,
  isSyncAccessLockContentionError,
  rollbackOnQuotaExceeded,
} from "../../src/runtime/kept/opfs.ts";

const SAFARI_WEBKIT_UA =
  "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 Safari/605.1.15";
const CHROME_UA =
  "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36";

const origNavigatorDesc = Object.getOwnPropertyDescriptor(globalThis, "navigator");

function mockUserAgent(userAgent: string): void {
  Object.defineProperty(globalThis, "navigator", {
    configurable: true,
    value: { userAgent },
  });
}

afterEach(() => {
  if (origNavigatorDesc) {
    Object.defineProperty(globalThis, "navigator", origNavigatorDesc);
  }
});

describe("T3148.2.3 WebKit GPUDevice release, Wasm64 memory, and OPFS resilience", () => {
  it("skips uncapturederror listener attachment on WebKit to avoid WebContent teardown crashes", () => {
    mockUserAgent(SAFARI_WEBKIT_UA);
    const addEventListener = vi.fn();
    const removeEventListener = vi.fn();
    const fakeDevice = { addEventListener, removeEventListener } as unknown as GPUDevice;

    const detach = attachUncapturedErrorLogger(fakeDevice);
    expect(addEventListener).not.toHaveBeenCalled();
    detach();
    expect(removeEventListener).not.toHaveBeenCalled();
  });

  it("attaches and cleanly detaches uncapturederror listener on Chromium", () => {
    mockUserAgent(CHROME_UA);
    const addEventListener = vi.fn();
    const removeEventListener = vi.fn();
    const fakeDevice = { addEventListener, removeEventListener } as unknown as GPUDevice;

    const detach = attachUncapturedErrorLogger(fakeDevice);
    expect(addEventListener).toHaveBeenCalledTimes(1);
    expect(addEventListener.mock.calls[0]?.[0]).toBe("uncapturederror");
    detach();
    expect(removeEventListener).toHaveBeenCalledTimes(1);
    expect(removeEventListener.mock.calls[0]?.[0]).toBe("uncapturederror");
  });

  it("bypasses pushErrorScope/popErrorScope during pipeline compile on WebKit only", async () => {
    const shaderCode = `
      @group(0) @binding(0) var<storage, read> a: array<f32>;
      @group(0) @binding(1) var<storage, read_write> b: array<f32>;
      @compute @workgroup_size(64)
      fn main(@builtin(global_invocation_id) id: vec3<u32>) { b[id.x] = a[id.x]; }
    `;

    const makeDevice = () => ({
      limits: {
        maxComputeWorkgroupSizeX: 256,
        maxComputeWorkgroupSizeY: 256,
        maxComputeWorkgroupSizeZ: 64,
        maxComputeInvocationsPerWorkgroup: 256,
      },
      pushErrorScope: vi.fn(),
      popErrorScope: vi.fn(async () => null),
      createShaderModule: vi.fn(() => ({})),
      createComputePipelineAsync: vi.fn(async () => ({})),
    });

    mockUserAgent(SAFARI_WEBKIT_UA);
    const webkitDevice = makeDevice();
    const webkitCache = new SharedPipelineLayoutCache(webkitDevice as unknown as GPUDevice);
    await webkitCache.createPipelineAsync(shaderCode, undefined, "webkit-test");
    expect(webkitDevice.pushErrorScope).not.toHaveBeenCalled();
    expect(webkitDevice.popErrorScope).not.toHaveBeenCalled();

    mockUserAgent(CHROME_UA);
    const chromeDevice = makeDevice();
    const chromeCache = new SharedPipelineLayoutCache(chromeDevice as unknown as GPUDevice);
    await chromeCache.createPipelineAsync(shaderCode, undefined, "chrome-test");
    expect(chromeDevice.pushErrorScope).toHaveBeenCalled();
    expect(chromeDevice.popErrorScope).toHaveBeenCalled();
  });

  it("enforces Wasm64 memory pressure transitions and ceiling guards", () => {
    const GiB = 1024 ** 3;
    expect(checkWasm64MemoryPressure(4 * GiB, 0.5 * GiB, { deviceMemoryGiB: 8 }).level).toBe("safe");
    expect(checkWasm64MemoryPressure(5 * GiB, 0.5 * GiB, { deviceMemoryGiB: 8 }).level).toBe("warn");
    expect(checkWasm64MemoryPressure(6.5 * GiB, 0.5 * GiB, { deviceMemoryGiB: 8 }).level).toBe("critical");
    expect(checkWasm64MemoryPressure(WASM64_HEAP_LIMIT, 65536, { deviceMemoryGiB: 32 }).level).toBe("exceeds_limit");
    expect(() => checkWasm64MemoryPressure(Number.NaN, 0)).toThrow(/invalid checkpoint size/);
  });

  it("classifies OPFS quota/lock errors and rolls back partial directories cleanly", async () => {
    const quotaErr = Object.assign(new Error("disk full"), { name: "QuotaExceededError" });
    expect(isQuotaExceededError(quotaErr)).toBe(true);
    expect(
      isSyncAccessLockContentionError(
        Object.assign(new Error("createSyncAccessHandle lock held"), { name: "NoModificationAllowedError" }),
      ),
    ).toBe(true);

    const removed: string[] = [];
    const result = await rollbackOnQuotaExceeded("partial-shard-dir", 512 * 1024 * 1024, quotaErr, {
      removePartial: async (entryName: string) => {
        removed.push(entryName);
      },
    });
    expect(result.isQuota).toBe(true);
    expect(result.rolledBack).toBe(true);
    expect(removed).toEqual(["partial-shard-dir"]);
  });
});
