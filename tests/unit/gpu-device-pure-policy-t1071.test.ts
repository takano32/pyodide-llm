import { describe, expect, it } from "vitest";
import {
  evaluateAdapterEligibility,
  formatAdapterDescription,
  formatDeviceLostReason,
  resolveRemembered,
  selectDeviceRequest,
} from "../../src/runtime/gpu/device.ts";
import type { Matrices, Remembered } from "../../src/runtime/contracts/gpu/protocol.ts";

describe("T1071: gpu/device.ts pure policy helpers", () => {
  const int8Matrices: Matrices = {
    q: { rows: 64, cols: 64, packing: "int8" },
  };
  const ternaryMatrices: Matrices = {
    q: { rows: 64, cols: 64, packing: "ternary" },
  };
  const q4kMatrices: Matrices = {
    q: { rows: 64, cols: 256, packing: "Q4_K" },
  };

  it("evaluateAdapterEligibility rejects fallback adapters unless forced and checks packed DP4A", () => {
    const rejectedFallback = evaluateAdapterEligibility(
      { isFallbackAdapter: true },
      false,
      { force: { fallback: false }, matrices: int8Matrices },
      { packed: true },
    );
    expect(rejectedFallback.ok).toBe(false);

    const allowedFallback = evaluateAdapterEligibility(
      { isFallbackAdapter: true },
      false,
      { force: { fallback: true }, matrices: int8Matrices },
      { packed: false },
    );
    expect(allowedFallback).toEqual({ ok: true, fallback: true, own: null });

    const rejectedTernary = evaluateAdapterEligibility(
      {},
      false,
      { force: { fallback: false }, matrices: ternaryMatrices },
      { packed: false },
    );
    expect(rejectedTernary.ok).toBe(false);

    const acceptedTernary = evaluateAdapterEligibility(
      {},
      false,
      { force: { fallback: false }, matrices: ternaryMatrices },
      { packed: true },
    );
    expect(acceptedTernary).toEqual({ ok: true, fallback: false, own: "ternary" });

    const acceptedBlocks = evaluateAdapterEligibility(
      {},
      false,
      { force: { fallback: false }, matrices: q4kMatrices },
      { packed: true },
    );
    expect(acceptedBlocks).toEqual({ ok: true, fallback: false, own: "blocks" });
  });

  it("selectDeviceRequest filters supported optional features and computes binding limit", () => {
    const req = selectDeviceRequest(new Set(["shader-f16", "timestamp-query"]), {
      maxStorageBufferBindingSize: 128 << 20,
      maxBufferSize: 256 << 20,
      maxComputeWorkgroupStorageSize: 32768,
      maxComputeInvocationsPerWorkgroup: 256,
      maxComputeWorkgroupSizeX: 256,
    });
    expect(req.requiredFeatures).toEqual(["shader-f16"]);
    expect(req.limit).toBe(128 << 20);
    expect(req.requiredLimits.maxComputeWorkgroupSizeX).toBe(256);

    const reqBoth = selectDeviceRequest(new Set(["shader-f16", "subgroups"]), {
      maxStorageBufferBindingSize: 512 << 20,
      maxBufferSize: 256 << 20,
      maxComputeWorkgroupStorageSize: 16384,
      maxComputeInvocationsPerWorkgroup: 512,
      maxComputeWorkgroupSizeX: 512,
    });
    expect(reqBoth.requiredFeatures).toEqual(["shader-f16", "subgroups"]);
    expect(reqBoth.limit).toBe(256 << 20);
  });

  it("formats adapter descriptions, device lost reasons, and resolves remembered cache entries", () => {
    expect(formatAdapterDescription({ vendor: "apple", architecture: "metal-3" }, false)).toBe("apple metal-3");
    expect(formatAdapterDescription({}, true)).toBe("a GPU (a fallback adapter: the CPU in the GPU's place)");
    expect(formatDeviceLostReason("unknown", "OOM")).toBe("the GPU was lost (unknown: OOM)");
    expect(formatDeviceLostReason("destroyed")).toBe("the GPU was lost (destroyed)");

    const remembered: Remembered = { key: "k1", form: "a", ms: 1.5 };
    expect(resolveRemembered(remembered, "k1")).toBe(remembered);
    expect(resolveRemembered(remembered, "k2")).toBeNull();
    expect(resolveRemembered(null, "k1")).toBeNull();
  });
});
