// tests/unit/runtime-shaders-key.test.ts (T1837): Unit & invariant tests for src/runtime/shaders/key.ts.
import { afterEach, describe, expect, it } from "vitest";
import {
  type Adapter,
  deviceFeatures,
  deviceKey,
  devicePromptForms,
  type Made,
} from "../../src/runtime/shaders/key.ts";

const ORIG_NAVIGATOR_DESC = Object.getOwnPropertyDescriptor(globalThis, "navigator");

function setFakeNavigator(opts: { userAgent?: string; wgslFeatures?: string[] | null }): void {
  const wgslLanguageFeatures =
    opts.wgslFeatures === null || opts.wgslFeatures === undefined
      ? undefined
      : new Set<string>(opts.wgslFeatures);
  Object.defineProperty(globalThis, "navigator", {
    configurable: true,
    value: {
      userAgent: opts.userAgent ?? "TestBrowser/1.0",
      gpu: wgslLanguageFeatures ? { wgslLanguageFeatures } : undefined,
    },
  });
}

function makeAdapter(opts: {
  features?: string[];
  memory?: number;
  invocations?: number;
  sizeX?: number;
  info?: Adapter["info"];
} = {}): Adapter {
  const featureSet = new Set<string>(opts.features ?? []);
  return {
    features: { has: (name: string) => featureSet.has(name) },
    limits: {
      maxComputeWorkgroupStorageSize: opts.memory ?? 32768,
      maxComputeInvocationsPerWorkgroup: opts.invocations ?? 256,
      maxComputeWorkgroupSizeX: opts.sizeX ?? 256,
    },
    ...(opts.info !== undefined ? { info: opts.info } : {}),
  };
}

afterEach(() => {
  if (ORIG_NAVIGATOR_DESC) {
    Object.defineProperty(globalThis, "navigator", ORIG_NAVIGATOR_DESC);
  }
});

describe("deviceFeatures", () => {
  it("resolves half, shuffles, subgroups, and packed accurately across WebGPU & WGSL feature combos", () => {
    setFakeNavigator({ wgslFeatures: null });
    const withSubgroups = makeAdapter({ features: ["shader-f16", "subgroups"] });
    expect(deviceFeatures(withSubgroups)).toEqual({
      half: true,
      shuffles: true,
      subgroups: false,
      packed: false,
    });

    setFakeNavigator({ wgslFeatures: ["subgroup_id", "packed_4x8_integer_dot_product"] });
    expect(deviceFeatures(withSubgroups)).toEqual({
      half: true,
      shuffles: true,
      subgroups: true,
      packed: true,
    });

    // WGSL subgroup_id without device subgroups feature must keep subgroups=false
    const noSubgroups = makeAdapter({ features: [] });
    expect(deviceFeatures(noSubgroups)).toEqual({
      half: false,
      shuffles: false,
      subgroups: false,
      packed: true,
    });
  });

  it("rejects malformed device objects missing features.has", () => {
    const callInvalid = (arg: unknown) => Reflect.apply(deviceFeatures, undefined, [arg]);
    expect(() => callInvalid(null)).toThrow("device.features.has must be a function");
    expect(() => callInvalid({ features: {} })).toThrow("device.features.has must be a function");
  });
});

describe("devicePromptForms", () => {
  it("sizes prompt forms by limits and supports null, ternary, and blocks own modes", () => {
    setFakeNavigator({ wgslFeatures: ["packed_4x8_integer_dot_product", "subgroup_id"] });
    const adapter = makeAdapter({
      features: ["shader-f16", "subgroups"],
      memory: 32768,
      invocations: 256,
      sizeX: 256,
    });
    const features = deviceFeatures(adapter);

    const baseForms = devicePromptForms(features, adapter.limits, null);
    const ternaryForms = devicePromptForms(features, adapter.limits, "ternary");
    const blockForms = devicePromptForms(features, adapter.limits, "blocks");
    expect(baseForms.length).toBeGreaterThan(0);
    expect(ternaryForms.length).toBeGreaterThan(0);
    expect(blockForms.length).toBeGreaterThan(0);

    // Zero limits boundary does not throw
    const zeroLimits: Made["limits"] = {
      maxComputeWorkgroupStorageSize: 0,
      maxComputeInvocationsPerWorkgroup: 0,
      maxComputeWorkgroupSizeX: 0,
    };
    expect(Array.isArray(devicePromptForms(features, zeroLimits, null))).toBe(true);
  });

  it("rejects negative, NaN, or infinite limits and unsupported own modes", () => {
    const features = { half: false, shuffles: false, subgroups: false, packed: false };
    const baseLimits: Made["limits"] = {
      maxComputeWorkgroupStorageSize: 16384,
      maxComputeInvocationsPerWorkgroup: 256,
      maxComputeWorkgroupSizeX: 256,
    };

    expect(() =>
      devicePromptForms(features, { ...baseLimits, maxComputeWorkgroupStorageSize: -1 }),
    ).toThrow("maxComputeWorkgroupStorageSize");
    expect(() =>
      devicePromptForms(features, { ...baseLimits, maxComputeInvocationsPerWorkgroup: Number.NaN }),
    ).toThrow("maxComputeInvocationsPerWorkgroup");
    expect(() =>
      devicePromptForms(features, { ...baseLimits, maxComputeWorkgroupSizeX: Number.POSITIVE_INFINITY }),
    ).toThrow("maxComputeWorkgroupSizeX");

    const callInvalidOwn = (own: unknown) =>
      Reflect.apply(devicePromptForms, undefined, [features, baseLimits, own]);
    expect(() => callInvalidOwn("invalid-mode")).toThrow("unsupported shader own mode");
  });
});

describe("deviceKey", () => {
  it("produces deterministic keys with exact pipe structure and distinguishes own modes and WGSL features", () => {
    setFakeNavigator({
      userAgent: "Chrome/131",
      wgslFeatures: ["packed_4x8_integer_dot_product", "subgroup_id"],
    });
    const adapter = makeAdapter({
      features: ["shader-f16", "subgroups"],
      info: { vendor: "apple", architecture: "metal-3", device: "m3", description: "Apple M3" },
    });
    const device = makeAdapter({ features: ["shader-f16", "subgroups"] });

    const k1 = deviceKey(adapter);
    const k2 = deviceKey(adapter, device);
    expect(k1).toBe(k2);

    const parts = k1.split("|");
    expect(parts).toHaveLength(8);
    expect(parts.slice(0, 7)).toEqual([
      "apple",
      "metal-3",
      "m3",
      "Apple M3",
      "Chrome/131",
      "packed",
      "subgroup_id",
    ]);
    expect(parts[7]).toMatch(/^[0-9a-f]{1,8}$/);

    // Distinct keys for null vs ternary vs blocks
    const kTernary = deviceKey(adapter, adapter, "ternary");
    const kBlocks = deviceKey(adapter, adapter, "blocks");
    expect(kTernary).not.toBe(k1);
    expect(kBlocks).not.toBe(k1);
    expect(kBlocks).not.toBe(kTernary);

    // Toggling WGSL language features changes the key
    setFakeNavigator({ userAgent: "Chrome/131", wgslFeatures: [] });
    const kNoWgsl = deviceKey(adapter);
    expect(kNoWgsl).not.toBe(k1);
    expect(kNoWgsl.split("|").slice(5, 7)).toEqual(["", ""]);
  });

  it("handles missing adapter.info cleanly and rejects missing adapter or invalid own", () => {
    setFakeNavigator({ userAgent: "Firefox/132", wgslFeatures: null });
    const minimal = makeAdapter();
    const key = deviceKey(minimal);
    const parts = key.split("|");
    expect(parts.slice(0, 5)).toEqual(["", "", "", "", "Firefox/132"]);

    const callInvalidAdapter = () => Reflect.apply(deviceKey, undefined, [null]);
    expect(() => callInvalidAdapter()).toThrow("adapter is required");

    const callInvalidOwn = () => Reflect.apply(deviceKey, undefined, [minimal, minimal, "bogus"]);
    expect(() => callInvalidOwn()).toThrow("unsupported shader own mode");
  });
});
