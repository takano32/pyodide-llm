// tests/unit/browser-compat-webgpu-features.test.ts (T2780):
// Cross-browser compatibility tests for WebGPU shader-f16 / subgroups / packed_4x8_integer_dot_product detection.

import { afterEach, describe, expect, it } from "vitest";
import { deviceFeatures, deviceKey, devicePromptForms } from "../../src/runtime/shaders/key.ts";

const DEFAULT_LIMITS = {
  maxComputeWorkgroupStorageSize: 32768,
  maxComputeInvocationsPerWorkgroup: 256,
  maxComputeWorkgroupSizeX: 256,
};

function stubNavigatorGpu(wgslFeatures: Set<string> | undefined) {
  const desc = Object.getOwnPropertyDescriptor(globalThis, "navigator");
  Object.defineProperty(globalThis, "navigator", {
    configurable: true,
    value: {
      userAgent: "TestBrowser/1.0",
      gpu: wgslFeatures ? { wgslLanguageFeatures: wgslFeatures } : undefined,
    },
  });
  return () => {
    if (desc) Object.defineProperty(globalThis, "navigator", desc);
    else Reflect.deleteProperty(globalThis, "navigator");
  };
}

let restore: (() => void) | null = null;
afterEach(() => {
  restore?.();
  restore = null;
});

describe("Cross-browser WebGPU feature detection (T2780)", () => {
  it("detects full Chromium feature set (shader-f16 + subgroups + subgroup_id + packed_4x8_integer_dot_product)", () => {
    restore = stubNavigatorGpu(new Set(["subgroup_id", "packed_4x8_integer_dot_product"]));
    const device = { features: new Set(["shader-f16", "subgroups"]), limits: DEFAULT_LIMITS };
    const f = deviceFeatures(device);
    expect(f).toEqual({ half: true, shuffles: true, subgroups: true, packed: true });

    const forms = devicePromptForms(f, DEFAULT_LIMITS, null);
    expect(forms.length).toBeGreaterThan(0);
  });

  it("handles WebKit-like partial support (subgroups without subgroup_id or packed DP4A)", () => {
    restore = stubNavigatorGpu(new Set());
    const device = { features: new Set(["shader-f16", "subgroups"]), limits: DEFAULT_LIMITS };
    const f = deviceFeatures(device);
    expect(f).toEqual({ half: true, shuffles: true, subgroups: false, packed: false });

    const forms = devicePromptForms(f, DEFAULT_LIMITS, null);
    expect(forms.length).toBeGreaterThan(0);
  });

  it("degrades safely when navigator.gpu / wgslLanguageFeatures are absent (Firefox / non-WebGPU)", () => {
    restore = stubNavigatorGpu(undefined);
    const device = { features: new Set<string>(), limits: DEFAULT_LIMITS };
    const f = deviceFeatures(device);
    expect(f).toEqual({ half: false, shuffles: false, subgroups: false, packed: false });

    const forms = devicePromptForms(f, DEFAULT_LIMITS, null);
    expect(forms.length).toBeGreaterThan(0);
  });

  it("changes deviceKey when WGSL language features toggle under the same adapter", () => {
    const adapter = {
      features: new Set(["shader-f16", "subgroups"]),
      limits: DEFAULT_LIMITS,
      info: { vendor: "test", architecture: "arch", device: "dev", description: "desc" },
    };
    restore = stubNavigatorGpu(new Set(["subgroup_id", "packed_4x8_integer_dot_product"]));
    const keyFull = deviceKey(adapter, adapter, null);
    restore();
    restore = stubNavigatorGpu(new Set());
    const keyBasic = deviceKey(adapter, adapter, null);
    expect(keyFull).not.toBe(keyBasic);
  });
});
