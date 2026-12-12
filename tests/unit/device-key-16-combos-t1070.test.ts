import { afterEach, describe, expect, it } from "vitest";
import { deviceFeatures, deviceKey, type Adapter } from "../../src/runtime/shaders/key.ts";

const STD_LIMITS = {
  maxComputeWorkgroupStorageSize: 32768,
  maxComputeInvocationsPerWorkgroup: 256,
  maxComputeWorkgroupSizeX: 256,
};

function makeAdapter(opts: { f16: boolean; subgroups: boolean; vendor?: string; arch?: string }): Adapter {
  const feats = new Set<string>();
  if (opts.f16) feats.add("shader-f16");
  if (opts.subgroups) feats.add("subgroups");
  return {
    features: { has: (name: string) => feats.has(name) },
    limits: STD_LIMITS,
    info: {
      vendor: opts.vendor ?? "test-vendor",
      architecture: opts.arch ?? "test-arch",
      device: "test-dev",
      description: "test-gpu",
    },
  };
}

function setWgslLanguageFeatures(features: readonly string[]): () => void {
  const origDesc = Object.getOwnPropertyDescriptor(globalThis, "navigator");
  const set = new Set(features);
  Object.defineProperty(globalThis, "navigator", {
    configurable: true,
    value: {
      userAgent: "TestAgent/1.0",
      gpu: {
        wgslLanguageFeatures: { has: (name: string) => set.has(name) },
      },
    },
  });
  return () => {
    if (origDesc) {
      Object.defineProperty(globalThis, "navigator", origDesc);
    } else {
      Reflect.deleteProperty(globalThis, "navigator");
    }
  };
}

describe("T1070 WebGPU deviceKey 16 feature-flag combinations & collision audit", () => {
  let restore: (() => void) | null = null;
  afterEach(() => {
    restore?.();
    restore = null;
  });

  it("produces 16 distinct keys across all 16 combinations of (f16, subgroups, subgroup_id, packed) for each own mode", () => {
    for (const own of [null, "ternary", "blocks"] as const) {
      const seen = new Map<string, string>();
      for (const f16 of [false, true]) {
        for (const subgroups of [false, true]) {
          for (const subgroupId of [false, true]) {
            for (const packed of [false, true]) {
              const lang: string[] = [];
              if (subgroupId) lang.push("subgroup_id");
              if (packed) lang.push("packed_4x8_integer_dot_product");
              restore?.();
              restore = setWgslLanguageFeatures(lang);

              const adapter = makeAdapter({ f16, subgroups });
              const parsed = deviceFeatures(adapter);
              expect(parsed).toEqual({
                half: f16,
                shuffles: subgroups,
                subgroups: subgroups && subgroupId,
                packed,
              });

              const combo = `f16=${Number(f16)},sg=${Number(subgroups)},sgid=${Number(subgroupId)},packed=${Number(packed)}`;
              const key = deviceKey(adapter, adapter, own);
              expect(seen.has(key), `collision between ${seen.get(key)} and ${combo} for own=${String(own)}`).toBe(false);
              seen.set(key, combo);
            }
          }
        }
      }
      expect(seen.size).toBe(16);
    }
  });

  it("separates null, ternary, and blocks own-modes and preserves adapter/device key symmetry", () => {
    restore = setWgslLanguageFeatures(["subgroup_id", "packed_4x8_integer_dot_product"]);
    const adapter = makeAdapter({ f16: true, subgroups: true });
    const kNull = deviceKey(adapter, adapter, null);
    const kTernary = deviceKey(adapter, adapter, "ternary");
    const kBlocks = deviceKey(adapter, adapter, "blocks");

    expect(new Set([kNull, kTernary, kBlocks]).size).toBe(3);
    // Worker adapter key and GPU device key must match identically
    expect(deviceKey(adapter)).toBe(kNull);
    expect(deviceKey(adapter, makeAdapter({ f16: true, subgroups: true }), null)).toBe(kNull);
    // Distinct vendor/architecture must never collide
    expect(deviceKey(makeAdapter({ f16: true, subgroups: true, vendor: "other" }))).not.toBe(kNull);
  });
});
