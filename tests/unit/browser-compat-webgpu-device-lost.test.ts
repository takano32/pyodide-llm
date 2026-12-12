// tests/unit/browser-compat-webgpu-device-lost.test.ts (T2782):
// Cross-browser compatibility tests for WebGPU device.lost recovery & CPU automatic fallback.

import fs from "node:fs";
import path from "node:path";
import { describe, expect, it, vi } from "vitest";
import { createGpuRecovery, GPU_RECOVERY_MAX_RETRIES } from "../../src/runtime/forward/gpu-recovery.ts";

const ROOT = path.resolve(new URL("../..", import.meta.url).pathname);

describe("Cross-browser WebGPU device.lost recovery & CPU fallback (T2782)", () => {
  it("recovers within bounded retries and coalesces concurrent device.lost notifications", async () => {
    let calls = 0;
    const onFallback = vi.fn();
    const controller = createGpuRecovery({
      maxRetries: GPU_RECOVERY_MAX_RETRIES,
      rebuild: async (attempt) => {
        calls += 1;
        await new Promise((r) => setTimeout(r, 5));
        return attempt === 2;
      },
      onFallback,
    });

    const p1 = controller.handleDeviceLost("unknown: mobile background resume");
    expect(controller.isRecovering()).toBe(true);
    const p2 = controller.handleDeviceLost("duplicate event");
    const [r1, r2] = await Promise.all([p1, p2]);

    expect(r1).toEqual({ recovered: true, attempt: 2 });
    expect(r2).toEqual(r1);
    expect(calls).toBe(2);
    expect(onFallback).not.toHaveBeenCalled();
    expect(controller.isRecovering()).toBe(false);
  });

  it("falls back to CPU once after exhausting retries and allows reset on fresh model load", async () => {
    const onFallback = vi.fn();
    const controller = createGpuRecovery({
      maxRetries: 2,
      rebuild: async () => {
        throw new Error("adapter unavailable");
      },
      onFallback,
    });

    const outcome = await controller.handleDeviceLost("unknown: GPU reset");
    expect(outcome).toEqual({
      recovered: false,
      attempts: 2,
      reason: "unknown: GPU reset",
      fallback: "cpu",
    });
    expect(onFallback).toHaveBeenCalledTimes(1);

    // Subsequent loss after fallback does not re-trigger rebuild or duplicate callback.
    const second = await controller.handleDeviceLost("again");
    expect(second.recovered).toBe(false);
    expect(onFallback).toHaveBeenCalledTimes(1);

    controller.reset();
    expect(controller.attempts()).toBe(0);
  });

  it("gpu/device.ts ignores intentional reason === 'destroyed' on device.lost", () => {
    const src = fs.readFileSync(path.join(ROOT, "src/runtime/gpu/device.ts"), "utf8");
    expect(src).toContain("device.lost.then(");
    expect(src).toContain('info.reason !== "destroyed"');
  });
});
