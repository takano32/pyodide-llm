// tests/unit/t3149-platform-matrix-opfs-pwa.test.ts (T3149.3.1):
// 14-platform capability matrix × memory boundary × OPFS conflict/quota fallback × offline PWA/SW invariants.

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it, vi } from "vitest";
import {
  MOBILE_GUARD_MAX_BUFFER_BYTES,
  gpuMobileGuardReason,
  gpuPlan,
  gpuSkippedSteps,
} from "../../src/benchmark/tables/gpusection.ts";
import { MODELS } from "../../src/models/listed.ts";
import {
  MOBILE_MAX_BUFFER_BYTES,
  PAGE_MEMORY,
  exceedsMaxBuffer,
  fits,
  memoryWarning,
  weightsFor,
} from "../../src/models/memory.ts";
import {
  type DeviceEnv,
  assessCompatibility,
} from "../../src/models/picker-meta.ts";
import {
  collectEnvironmentDiagnostics,
  formatEnvironmentDiagnostics,
} from "../../src/page/diagnostics.ts";
import {
  DownloadAutoResumeController,
  offlineUncachedMessage,
  resolveOfflineKeptOnlyFilter,
} from "../../src/page/offline.ts";
import {
  CURRENT_MANIFEST_VERSION,
  OpfsLockWaitController,
  OpfsRepairController,
  planOpfsGcClient,
} from "../../src/page/opfs-repair.ts";
import {
  FLOW_BYTES_DEFAULT,
  FLOW_BYTES_MID,
  FLOW_BYTES_MOBILE,
  gpuOnlyFlowBytes,
  measureGpuOnlyPeakRamSavings,
} from "../../src/runtime/forward/aloneplan.ts";
import {
  WASM32_HEAP_LIMIT_2G,
  WASM32_HEAP_LIMIT_4G,
  WASM64_HEAP_LIMIT,
  checkWasm32HeapFit,
  checkWasm64MemoryPressure,
} from "../../src/runtime/forward/memory.ts";
import { type Converted, keptName } from "../../src/runtime/kept.ts";
import {
  type EvictionCandidate,
  OpfsManifestCache,
  ensureOpfsSpace,
  estimateOpfsSpace,
  isQuotaExceededError,
  isSyncAccessLockContentionError,
  rollbackOnQuotaExceeded,
  selectLruEvictions,
  storageRefusedMessage,
  verifyCheckpointHeaderAndSize,
} from "../../src/runtime/kept/opfs.ts";
import {
  MAX_KEPT_NAME_LENGTH,
  validateKeptName,
} from "../../src/runtime/kept/place.ts";

const ROOT = fileURLToPath(new URL("../..", import.meta.url));
const GiB = 1024 ** 3;
const MiB = 1024 ** 2;

interface PlatformProfile {
  readonly id: string;
  readonly browser: "Chrome" | "Firefox" | "Safari" | "Edge";
  readonly formFactor: "Desktop" | "Mobile" | "ChromeOS" | "Docker";
  readonly userAgent: string;
  readonly deviceMemory: number | undefined;
  readonly webgpu: boolean;
  readonly webgpuFallbackAdapter: boolean;
  readonly webgpuPacked: boolean;
  readonly maxBufferSize: number | undefined;
  readonly wasm64: boolean;
  readonly relaxedSimd: boolean;
  readonly crossOriginIsolated: boolean;
  readonly sharedArrayBuffer: boolean;
  readonly opfs: boolean;
}

const PLATFORM_PROFILES: readonly PlatformProfile[] = [
  {
    id: "chrome-desktop-macos",
    browser: "Chrome",
    formFactor: "Desktop",
    userAgent: "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_7) AppleWebKit/537.36 Chrome/134.0.0.0 Safari/537.36",
    deviceMemory: 8,
    webgpu: true,
    webgpuFallbackAdapter: false,
    webgpuPacked: true,
    maxBufferSize: 4 * GiB,
    wasm64: true,
    relaxedSimd: true,
    crossOriginIsolated: true,
    sharedArrayBuffer: true,
    opfs: true,
  },
  {
    id: "chrome-desktop-windows",
    browser: "Chrome",
    formFactor: "Desktop",
    userAgent: "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/134.0.0.0 Safari/537.36",
    deviceMemory: 8,
    webgpu: true,
    webgpuFallbackAdapter: false,
    webgpuPacked: true,
    maxBufferSize: 2 * GiB,
    wasm64: true,
    relaxedSimd: true,
    crossOriginIsolated: true,
    sharedArrayBuffer: true,
    opfs: true,
  },
  {
    id: "chrome-desktop-linux",
    browser: "Chrome",
    formFactor: "Desktop",
    userAgent: "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/134.0.0.0 Safari/537.36",
    deviceMemory: 8,
    webgpu: true,
    webgpuFallbackAdapter: false,
    webgpuPacked: true,
    maxBufferSize: 2 * GiB,
    wasm64: true,
    relaxedSimd: true,
    crossOriginIsolated: true,
    sharedArrayBuffer: true,
    opfs: true,
  },
  {
    id: "chrome-mobile-android-8gb",
    browser: "Chrome",
    formFactor: "Mobile",
    userAgent: "Mozilla/5.0 (Linux; Android 15; Pixel 9) AppleWebKit/537.36 Chrome/134.0.0.0 Mobile Safari/537.36",
    deviceMemory: 8,
    webgpu: true,
    webgpuFallbackAdapter: false,
    webgpuPacked: true,
    maxBufferSize: 1024 * MiB,
    wasm64: true,
    relaxedSimd: true,
    crossOriginIsolated: true,
    sharedArrayBuffer: true,
    opfs: true,
  },
  {
    id: "chrome-mobile-android-4gb",
    browser: "Chrome",
    formFactor: "Mobile",
    userAgent: "Mozilla/5.0 (Linux; Android 13; Pixel 6a) AppleWebKit/537.36 Chrome/134.0.0.0 Mobile Safari/537.36",
    deviceMemory: 4,
    webgpu: true,
    webgpuFallbackAdapter: false,
    webgpuPacked: false,
    maxBufferSize: 512 * MiB,
    wasm64: false,
    relaxedSimd: true,
    crossOriginIsolated: true,
    sharedArrayBuffer: true,
    opfs: true,
  },
  {
    id: "chrome-chromeos-4gb",
    browser: "Chrome",
    formFactor: "ChromeOS",
    userAgent: "Mozilla/5.0 (X11; CrOS x86_64 14541.0.0) AppleWebKit/537.36 Chrome/134.0.0.0 Safari/537.36",
    deviceMemory: 4,
    webgpu: false,
    webgpuFallbackAdapter: false,
    webgpuPacked: false,
    maxBufferSize: undefined,
    wasm64: true,
    relaxedSimd: true,
    crossOriginIsolated: true,
    sharedArrayBuffer: true,
    opfs: true,
  },
  {
    id: "edge-desktop-windows",
    browser: "Edge",
    formFactor: "Desktop",
    userAgent: "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/134.0.0.0 Safari/537.36 Edg/134.0.0.0",
    deviceMemory: 8,
    webgpu: true,
    webgpuFallbackAdapter: false,
    webgpuPacked: true,
    maxBufferSize: 2 * GiB,
    wasm64: true,
    relaxedSimd: true,
    crossOriginIsolated: true,
    sharedArrayBuffer: true,
    opfs: true,
  },
  {
    id: "edge-mobile-android-4gb",
    browser: "Edge",
    formFactor: "Mobile",
    userAgent: "Mozilla/5.0 (Linux; Android 14; Pixel 7) AppleWebKit/537.36 Chrome/134.0.0.0 Mobile Safari/537.36 EdgA/134.0.0.0",
    deviceMemory: 4,
    webgpu: true,
    webgpuFallbackAdapter: false,
    webgpuPacked: false,
    maxBufferSize: 512 * MiB,
    wasm64: false,
    relaxedSimd: true,
    crossOriginIsolated: false,
    sharedArrayBuffer: false,
    opfs: true,
  },
  {
    id: "firefox-desktop-linux",
    browser: "Firefox",
    formFactor: "Desktop",
    userAgent: "Mozilla/5.0 (X11; Linux x86_64; rv:136.0) Gecko/20100101 Firefox/136.0",
    deviceMemory: undefined,
    webgpu: true,
    webgpuFallbackAdapter: false,
    webgpuPacked: false,
    maxBufferSize: 2 * GiB,
    wasm64: true,
    relaxedSimd: true,
    crossOriginIsolated: true,
    sharedArrayBuffer: true,
    opfs: true,
  },
  {
    id: "firefox-desktop-windows",
    browser: "Firefox",
    formFactor: "Desktop",
    userAgent: "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:136.0) Gecko/20100101 Firefox/136.0",
    deviceMemory: undefined,
    webgpu: false,
    webgpuFallbackAdapter: false,
    webgpuPacked: false,
    maxBufferSize: undefined,
    wasm64: true,
    relaxedSimd: true,
    crossOriginIsolated: true,
    sharedArrayBuffer: true,
    opfs: true,
  },
  {
    id: "firefox-mobile-android",
    browser: "Firefox",
    formFactor: "Mobile",
    userAgent: "Mozilla/5.0 (Android 14; Mobile; rv:136.0) Gecko/136.0 Firefox/136.0",
    deviceMemory: undefined,
    webgpu: false,
    webgpuFallbackAdapter: false,
    webgpuPacked: false,
    maxBufferSize: undefined,
    wasm64: false,
    relaxedSimd: false,
    crossOriginIsolated: true,
    sharedArrayBuffer: true,
    opfs: true,
  },
  {
    id: "safari-desktop-macos",
    browser: "Safari",
    formFactor: "Desktop",
    userAgent: "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.3 Safari/605.1.15",
    deviceMemory: undefined,
    webgpu: true,
    webgpuFallbackAdapter: false,
    webgpuPacked: false,
    maxBufferSize: 2 * GiB,
    wasm64: false,
    relaxedSimd: false,
    crossOriginIsolated: true,
    sharedArrayBuffer: true,
    opfs: true,
  },
  {
    id: "safari-mobile-ios",
    browser: "Safari",
    formFactor: "Mobile",
    userAgent: "Mozilla/5.0 (iPhone; CPU iPhone OS 18_3 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.3 Mobile/15E148 Safari/604.1",
    deviceMemory: undefined,
    webgpu: true,
    webgpuFallbackAdapter: false,
    webgpuPacked: false,
    maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    wasm64: false,
    relaxedSimd: false,
    crossOriginIsolated: false,
    sharedArrayBuffer: false,
    opfs: false,
  },
  {
    id: "chrome-docker-headless",
    browser: "Chrome",
    formFactor: "Docker",
    userAgent: "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 HeadlessChrome/134.0.0.0 Safari/537.36",
    deviceMemory: 2,
    webgpu: true,
    webgpuFallbackAdapter: true,
    webgpuPacked: false,
    maxBufferSize: 256 * MiB,
    wasm64: true,
    relaxedSimd: true,
    crossOriginIsolated: false,
    sharedArrayBuffer: false,
    opfs: false,
  },
];

describe("T3149.3.1: 14-platform capability matrix & fallback execution plans", () => {
  it("covers exactly 14 distinct platform profiles across Chrome/Firefox/Safari/Edge and Desktop/Mobile/ChromeOS/Docker", () => {
    expect(PLATFORM_PROFILES).toHaveLength(14);
    expect(new Set(PLATFORM_PROFILES.map((p) => p.id)).size).toBe(14);
    expect(new Set(PLATFORM_PROFILES.map((p) => p.browser))).toEqual(
      new Set(["Chrome", "Firefox", "Safari", "Edge"]),
    );
    expect(new Set(PLATFORM_PROFILES.map((p) => p.formFactor))).toEqual(
      new Set(["Desktop", "Mobile", "ChromeOS", "Docker"]),
    );
  });

  it("selects valid compatibility and fallback execution plans without throwing across all 14 profiles", () => {
    const sampleModels = [
      MODELS.find((m) => m.id === "tiny-lm"),
      MODELS.find((m) => (m.download ?? m.bytes ?? 0) >= 200e6 && (m.download ?? m.bytes ?? 0) <= 1.2e9),
      MODELS.find((m) => (m.needs ?? 0) >= 8 || (m.converted ?? 0) >= 3 * GiB),
    ].filter((m): m is NonNullable<typeof m> => m !== undefined);
    expect(sampleModels.length).toBeGreaterThanOrEqual(2);

    for (const profile of PLATFORM_PROFILES) {
      const env: DeviceEnv = {
        deviceMemory: profile.deviceMemory,
        hasWebGpu: profile.webgpu && !profile.webgpuFallbackAdapter,
        keeps: profile.opfs,
        maxBufferSize: profile.maxBufferSize,
      };

      for (const model of sampleModels) {
        const assessment = assessCompatibility(model, env);
        expect(["comfortable", "heavy", "exceeds"]).toContain(assessment.level);
        expect(assessment.reason.length).toBeGreaterThan(0);
        expect(assessment.estimatedMemoryBytes).toBeGreaterThanOrEqual(PAGE_MEMORY);
        expect([4, 8, 16]).toContain(assessment.requiredMemoryGb);
        expect(assessment.backendHint).toBe(env.hasWebGpu ? "WebGPU + CPU" : "CPU (WASM SIMD)");

        const warn = memoryWarning(model, profile.deviceMemory, profile.opfs);
        expect(typeof warn).toBe("string");
        if (fits(model, profile.deviceMemory, profile.opfs)) {
          expect(warn).toBe("");
        }

        const dtype = weightsFor(model, undefined, profile.deviceMemory);
        expect(dtype === undefined || typeof dtype === "string").toBe(true);

        if (profile.maxBufferSize !== undefined && exceedsMaxBuffer(model, profile.maxBufferSize, profile.opfs)) {
          expect(assessment.bufferWarning).toContain("maxBufferSize");
        }
      }

      const flowBytes = gpuOnlyFlowBytes(profile.deviceMemory);
      expect([FLOW_BYTES_MOBILE, FLOW_BYTES_MID, FLOW_BYTES_DEFAULT]).toContain(flowBytes);
      if (profile.deviceMemory !== undefined && profile.deviceMemory <= 4) {
        expect(flowBytes).toBe(FLOW_BYTES_MOBILE);
      }

      const savings = measureGpuOnlyPeakRamSavings({
        checkpointBytes: 1200 * MiB,
        gpuOffloadedBytes: 1000 * MiB,
        apartTableBytes: 64 * MiB,
        deviceMemoryGb: profile.deviceMemory,
      });
      expect(savings.gpuOnlyPeakBytes).toBeLessThan(savings.cpuFullPeakBytes);
      expect(savings.savedBytes).toBeGreaterThan(0);
      expect(savings.reductionPercent).toBeGreaterThan(0);

      // Verify GPU benchmark/execution plan selection and mobile/fallback guards
      const planOptions = { deviceMemory: profile.deviceMemory ?? null };
      const gpuInfo = {
        packed: profile.webgpuPacked,
        fallback: profile.webgpuFallbackAdapter,
        maxBufferSize: profile.maxBufferSize,
      };

      for (const mode of ["quick", "standard", "full"] as const) {
        const steps = gpuPlan(gpuInfo, ["llm-jp-3 150M", "Llama 3.2 1B"], mode, planOptions);
        expect(steps.length).toBeGreaterThan(0);
        if (profile.webgpuFallbackAdapter) {
          expect(steps.map((s) => s.message.step)).toEqual(["check", "nan"]);
        }
      }

      const guardReason = gpuMobileGuardReason(gpuInfo, planOptions);
      const skipped = gpuSkippedSteps(gpuInfo, ["llm-jp-3 150M", "Llama 3.2 1B"], "full", planOptions);
      const shouldGuard =
        (profile.maxBufferSize !== undefined && profile.maxBufferSize < MOBILE_GUARD_MAX_BUFFER_BYTES) ||
        (profile.deviceMemory === undefined && profile.maxBufferSize === undefined) ||
        (profile.deviceMemory !== undefined && profile.deviceMemory < 4);
      if (shouldGuard) {
        expect(guardReason).toBeTruthy();
        if (!profile.webgpuFallbackAdapter) {
          expect(skipped?.steps.length ?? 0).toBeGreaterThan(0);
        }
      } else {
        expect(guardReason).toBeUndefined();
      }
    }
  });

  it("evaluates Wasm32 and Wasm64 memory boundaries consistently across all 14 profiles", () => {
    for (const profile of PLATFORM_PROFILES) {
      if (!profile.wasm64) {
        const small = checkWasm32HeapFit(512 * MiB, 256 * MiB, {
          limitBytes: WASM32_HEAP_LIMIT_2G,
          hasMemory64: false,
          shared: profile.sharedArrayBuffer,
        });
        expect(small.status).toBe("ok");
        expect(small.fits).toBe(true);

        const near = checkWasm32HeapFit(1700 * MiB, 250 * MiB, {
          limitBytes: WASM32_HEAP_LIMIT_2G,
          hasMemory64: false,
          shared: profile.sharedArrayBuffer,
        });
        expect(near.status).toBe("near_limit");
        expect(near.fits).toBe(true);
        expect(near.message).toContain("32-bit WebAssembly heap limit");

        const over = checkWasm32HeapFit(4 * GiB, 512 * MiB, {
          limitBytes: WASM32_HEAP_LIMIT_4G,
          hasMemory64: false,
          shared: profile.sharedArrayBuffer,
        });
        expect(over.status).toBe("exceeds_limit");
        expect(over.fits).toBe(false);
        expect(over.message).toContain("Chrome or Firefox");
      } else {
        const pressureLow = checkWasm64MemoryPressure(1 * GiB, 256 * MiB, {
          deviceMemoryGiB: profile.deviceMemory ?? null,
          shared: profile.sharedArrayBuffer,
        });
        if (profile.deviceMemory !== undefined && profile.deviceMemory <= 2) {
          expect(["warn", "critical"]).toContain(pressureLow.level);
        } else {
          expect(pressureLow.level).toBe("safe");
        }

        const pressureOverLimit = checkWasm64MemoryPressure(WASM64_HEAP_LIMIT, 65536, {
          deviceMemoryGiB: profile.deviceMemory ?? null,
          shared: profile.sharedArrayBuffer,
        });
        expect(pressureOverLimit.level).toBe("exceeds_limit");
      }
    }
  });

  it("collects and formats environment diagnostics cleanly for all 14 profiles", async () => {
    for (const profile of PLATFORM_PROFILES) {
      const mockGpu = profile.webgpu
        ? ({
            requestAdapter: vi.fn(async () => ({
              info: {
                vendor: profile.webgpuFallbackAdapter ? "google" : "vendor",
                architecture: profile.webgpuFallbackAdapter ? "swiftshader" : "arch",
                device: profile.id,
              },
              features: new Set(profile.webgpuPacked ? ["shader-f16", "subgroups"] : ["shader-f16"]),
              limits: { maxBufferSize: profile.maxBufferSize ?? 1024 * MiB },
            })),
          } as unknown as GPU)
        : null;

      const mockStorage = profile.opfs
        ? ({
            getDirectory: vi.fn(),
            estimate: vi.fn(async () => ({ usage: 128 * MiB, quota: 4096 * MiB })),
          } as unknown as Pick<StorageManager, "estimate" | "getDirectory">)
        : null;

      const summary = await collectEnvironmentDiagnostics({
        capturedAt: "2026-12-18T11:00:00.000Z",
        userAgent: profile.userAgent,
        crossOriginIsolated: profile.crossOriginIsolated,
        sharedArrayBuffer: profile.sharedArrayBuffer,
        wasm64: profile.wasm64,
        relaxedSimd: profile.relaxedSimd,
        gpu: mockGpu,
        storage: mockStorage,
        recentErrors: [],
      });

      expect(summary.coi.crossOriginIsolated).toBe(profile.crossOriginIsolated);
      expect(summary.coi.sharedArrayBuffer).toBe(profile.sharedArrayBuffer);
      expect(summary.wasm.wasm64).toBe(profile.wasm64);
      expect(summary.webgpu.available).toBe(profile.webgpu);
      expect(summary.opfs.available).toBe(profile.opfs);

      const formatted = formatEnvironmentDiagnostics(summary);
      expect(formatted).toContain("## pyodide-llm Environment Diagnostics");
      expect(formatted).toContain(`crossOriginIsolated=${profile.crossOriginIsolated ? "yes" : "no"}`);
      expect(formatted).toContain(`WASM64=${profile.wasm64 ? "yes" : "no"}`);
      expect(formatted).toContain(`opfs=${profile.opfs ? "yes" : "no"}`);
    }
  });
});

describe("T3149.3.1: OPFS cache key sanitization, quota-exceeded fallback, and conflict resilience", () => {
  it("sanitizes arbitrary repo/revision/file/override combinations into valid bounded OPFS keys", () => {
    const trickyModels: Converted[] = [
      {
        id: "local",
        hf: {
          repo: "org/sub-dir/model name?v=1#frag",
          revision: "main/release\\v2",
          weights: "nested/dir/model Q4_K_M.gguf",
        },
        conversion: { dtype: "int8", blocks: true },
      },
      {
        id: "hf-long-overrides",
        hf: {
          repo: "example-org/very-long-model-repository-name-with-unicode-日本語",
          revision: "a".repeat(40),
          vocabulary: {
            repo: "example-org/tokenizer-repo",
            revision: "b".repeat(40),
            overrides: Object.fromEntries(
              Array.from({ length: 20 }, (_, i) => [`override_key_${i}`, `long_value_${"x".repeat(16)}_${i}`]),
            ),
          },
        },
        conversion: { dtype: "float16", max_seq_len: 8192 },
      },
    ];

    for (const model of trickyModels) {
      const key = keptName(model);
      expect(key.length).toBeGreaterThan(0);
      expect(key.length).toBeLessThanOrEqual(MAX_KEPT_NAME_LENGTH);
      expect(key).not.toContain("/");
      expect(key).not.toContain("\\");
      expect(key).not.toContain("?");
      expect(key).not.toContain("#");
      expect(key).not.toContain("\0");
      expect(validateKeptName(key)).toBe(key);
    }

    // Long overrides must deterministically hash to stay <= 255 bytes
    const hashedKey = keptName(trickyModels[1]);
    expect(decodeURIComponent(hashedKey)).toMatch(/\{#[0-9a-f]{16}\}/);

    // Traversal sequences ("..") are explicitly rejected by validateKeptName even after URI encoding
    const traversalKey = keptName({
      id: "local",
      hf: { repo: "org/../../etc", revision: "main" },
    });
    expect(() => validateKeptName(traversalKey)).toThrow(/unsafe path characters/);
  });

  it("rejects unsafe OPFS cache keys (empty, traversal, separators, NUL, oversized)", () => {
    const unsafeKeys = [
      "",
      "   ",
      ".",
      "..",
      "foo/../bar",
      "foo/bar",
      "foo\\bar",
      "bad\0key",
      "a".repeat(MAX_KEPT_NAME_LENGTH + 1),
    ];
    for (const bad of unsafeKeys) {
      expect(() => validateKeptName(bad)).toThrow();
    }
  });

  it("handles OPFS quota-exceeded fallback, LRU eviction, rollback, and lock contention", async () => {
    const quotaErr = Object.assign(new Error("The quota has been exceeded."), { name: "QuotaExceededError" });
    const shortWriteErr = new Error("the origin private file system took only part of a write");
    const lockErr = Object.assign(new Error("SyncAccessHandle locked by another tab"), {
      name: "NoModificationAllowedError",
    });

    expect(isQuotaExceededError(quotaErr)).toBe(true);
    expect(isQuotaExceededError(shortWriteErr)).toBe(true);
    expect(isQuotaExceededError(new Error("network reset"))).toBe(false);
    expect(isSyncAccessLockContentionError(lockErr)).toBe(true);

    const candidates: EvictionCandidate[] = [
      { name: "oldest-model", bytes: 400 * MiB, saved: 1000 },
      { name: "pinned-active", bytes: 500 * MiB, saved: 2000 },
      { name: "middle-model", bytes: 300 * MiB, saved: 3000 },
      { name: "newest-model", bytes: 600 * MiB, saved: 4000 },
    ];

    const plan = selectLruEvictions(candidates, 600 * MiB, { protect: ["pinned-active"] });
    expect(plan.evict.map((c) => c.name)).toEqual(["oldest-model", "middle-model"]);
    expect(plan.reclaimedBytes).toBe(700 * MiB);
    expect(plan.sufficientAfterEviction).toBe(true);

    let usedBytes = 900 * MiB;
    const quotaBytes = 1024 * MiB;
    const evictedNames: string[] = [];
    const ensured = await ensureOpfsSpace(500 * MiB, {
      headroomBytes: 64 * MiB,
      protect: ["pinned-active"],
      estimate: async () => ({ usage: usedBytes, quota: quotaBytes }),
      listKept: async () => candidates,
      removeEntry: async (name) => {
        evictedNames.push(name);
        const match = candidates.find((c) => c.name === name);
        if (match) usedBytes = Math.max(0, usedBytes - match.bytes);
      },
    });
    expect(ensured.ok).toBe(true);
    expect(evictedNames).toEqual(["oldest-model", "middle-model"]);
    expect(evictedNames).not.toContain("pinned-active");

    const estFailure = await estimateOpfsSpace(100 * MiB, {
      estimate: async () => {
        throw new Error("storage.estimate unavailable");
      },
    });
    expect(estFailure.sufficient).toBe(true);
    expect(estFailure.quota).toBe(Infinity);

    const removedPartials: string[] = [];
    const rollback = await rollbackOnQuotaExceeded("active-partial", 600 * MiB, quotaErr, {
      removePartial: async (entryName) => {
        removedPartials.push(entryName);
      },
      listKept: async () => candidates,
      protect: ["pinned-active"],
    });
    expect(rollback.isQuota).toBe(true);
    expect(rollback.rolledBack).toBe(true);
    expect(removedPartials).toEqual(["active-partial"]);
    expect(rollback.suggestedEvictions.map((c) => c.name)).toEqual(["oldest-model", "middle-model"]);
    expect(rollback.message).toContain("not enough browser storage");
    expect(storageRefusedMessage(quotaErr, 1e9, candidates)).toContain("free space by removing older cached models");
  });

  it("plans safe OPFS GC, verifies checkpoint headers in O(1), and handles lock wait cancellation/timeout", async () => {
    const gcPlan = planOpfsGcClient(
      {
        "healthy-model": {
          manifest: { version: CURRENT_MANIFEST_VERSION, chunks: 2, total_bytes: 2048, prefix: "model" },
          files: { "model.000": 1024, "model.001": 1024, "stray.tmp": 64, "manifest.json": 120 },
        },
        "broken-incomplete": {
          manifest: { version: CURRENT_MANIFEST_VERSION, chunks: 2, total_bytes: 2048, prefix: "model" },
          files: { "model.000": 1024 },
        },
        "broken-old-ver": {
          manifest: { version: 0, chunks: 1, total_bytes: 512 },
          files: { "chunk.000": 512 },
        },
      },
      { "orphan.part": 128, "keep.txt": 16 },
    );

    expect(gcPlan.healthyModels).toEqual(["healthy-model"]);
    expect(gcPlan.brokenModels.map((b) => [b.modelId, b.status])).toEqual([
      ["broken-incomplete", "incomplete"],
      ["broken-old-ver", "version_mismatch"],
    ]);
    expect(gcPlan.deletePaths).toContain("healthy-model/stray.tmp");
    expect(gcPlan.deletePaths).toContain("orphan.part");
    expect(gcPlan.deletePaths).not.toContain("keep.txt");

    const deleted: string[] = [];
    const repairCtrl = new OpfsRepairController();
    const outcome = await repairCtrl.repair({
      listEntries: async () => ({
        modelDirs: {
          "broken-incomplete": { manifest: null, files: { "model.bin": 512 } },
        },
        rootFiles: { "leftover.lock": 32 },
      }),
      deletePath: async (p) => {
        deleted.push(p);
      },
    });
    expect(outcome.failedDeletes).toEqual([]);
    expect(deleted).toEqual(["broken-incomplete/model.bin", "leftover.lock"]);

    // O(1) checkpoint header verification: valid GGUF v3 vs zero-filled header
    const validGguf = new Uint8Array(128);
    validGguf.set([0x47, 0x47, 0x55, 0x46, 0x03, 0x00, 0x00, 0x00]); // "GGUF" v3
    const validCheck = await verifyCheckpointHeaderAndSize(
      {
        size: validGguf.byteLength,
        slice: (s = 0, e = validGguf.byteLength) => ({
          arrayBuffer: async () => validGguf.slice(s, e).buffer,
        }),
      },
      validGguf.byteLength,
    );
    expect(validCheck.ok).toBe(true);
    expect(validCheck.format).toBe("gguf");

    const zeroBuf = new Uint8Array(128);
    const zeroCheck = await verifyCheckpointHeaderAndSize(
      {
        size: zeroBuf.byteLength,
        slice: (s = 0, e = zeroBuf.byteLength) => ({
          arrayBuffer: async () => zeroBuf.slice(s, e).buffer,
        }),
      },
      zeroBuf.byteLength,
    );
    expect(zeroCheck.ok).toBe(false);
    expect(zeroCheck.reason).toBe("zero_filled_header");

    // OpfsManifestCache TTL & storageRef isolation
    const cache = new OpfsManifestCache(1000);
    const storageA = { id: "a" };
    const storageB = { id: "b" };
    cache.set([], 1000, storageA);
    expect(cache.get(1500, storageA)).toEqual([]);
    expect(cache.get(1500, storageB)).toBeNull();
    expect(cache.get(2500, storageA)).toBeNull();

    // OpfsLockWaitController timeout & retry state transitions
    const lockCtrl = new OpfsLockWaitController();
    const timedOut = await lockCtrl.run(
      () => new Promise<string>(() => {}),
      { timeoutMs: 15 },
    );
    expect(timedOut.status).toBe("timeout");
    expect(timedOut.retryable).toBe(true);
    expect(lockCtrl.getSnapshot().canRetry).toBe(true);
  });
});

describe("T3149.3.1: Offline PWA manifest, Service Worker cache versioning, and offline state invariants", () => {
  it("validates public/manifest.webmanifest structure, icons, and shortcuts", () => {
    const manifestPath = path.join(ROOT, "public/manifest.webmanifest");
    const raw = fs.readFileSync(manifestPath, "utf8");
    const manifest = JSON.parse(raw) as {
      name?: string;
      short_name?: string;
      start_url?: string;
      scope?: string;
      display?: string;
      background_color?: string;
      theme_color?: string;
      icons?: Array<{ src: string; sizes?: string; type?: string; purpose?: string }>;
      shortcuts?: Array<{ name: string; url: string; icons?: Array<{ src: string }> }>;
    };

    expect(manifest.name).toBeTruthy();
    expect(manifest.short_name).toBeTruthy();
    expect(manifest.start_url).toBe("./");
    expect(manifest.scope).toBe("./");
    expect(manifest.display).toBe("standalone");
    expect(manifest.background_color).toMatch(/^#[0-9a-fA-F]{6}$/);
    expect(manifest.theme_color).toMatch(/^#[0-9a-fA-F]{6}$/);

    const purposes = new Set((manifest.icons ?? []).map((icon) => icon.purpose));
    expect(purposes.has("any")).toBe(true);
    expect(purposes.has("maskable")).toBe(true);
    for (const icon of manifest.icons ?? []) {
      const resolved = path.join(ROOT, "public", icon.src.replace(/^\.\//, ""));
      expect(fs.existsSync(resolved)).toBe(true);
    }

    const shortcutUrls = new Set((manifest.shortcuts ?? []).map((s) => s.url));
    expect(shortcutUrls.has("./decide/")).toBe(true);
    expect(shortcutUrls.has("./benchmark/")).toBe(true);
  });

  it("enforces Service Worker (public/coi.js) cache versioning, purge, COOP/COEP, and range invariants", () => {
    const swSrc = fs.readFileSync(path.join(ROOT, "public/coi.js"), "utf8");

    // Versioned cache name and old-cache prefix purging
    expect(swSrc).toMatch(/const\s+KEPT\s*=\s*"offline-v\d+"/);
    expect(swSrc).toContain('const OLD_CACHE_PREFIXES = ["offline-v", "pyodide-llm-shell-"]');
    expect(swSrc).toContain("async function purgeOldCaches()");
    expect(swSrc).toContain("await quietly(purgeOldCaches());");

    // Build-version ?v= cleanup and offline=0 opt-out purge
    expect(swSrc).toContain('const OFFLINE = new URL(self.location.href).searchParams.get("offline") !== "0"');
    expect(swSrc).toContain('const BUILD = new URL(self.location.href).searchParams.get("v")');
    expect(swSrc).toContain("if (!OFFLINE) await quietly(caches.delete(KEPT));");
    expect(swSrc).toContain("await quietly(forget());");

    // COOP / COEP isolation headers and opaque response safety
    expect(swSrc).toContain('"Cross-Origin-Opener-Policy", "same-origin"');
    expect(swSrc).toContain('"Cross-Origin-Embedder-Policy", "require-corp"');
    expect(swSrc).toContain("if (response.status === 0) return response;");

    // Range requests and 8 MiB model shards excluded from SW Cache API; app-shell precaching wired
    expect(swSrc).toContain('request.method !== "GET" || request.headers.has("range")');
    expect(swSrc).toContain("!/\\/models\\/.*\\.\\d{3}$/.test(url.pathname)");
    expect(swSrc).toContain('url.pathname.includes("/_astro/")');
    expect(swSrc).toContain('data.type === "precache-shell"');
  });

  it("maintains COI reload-loop guard and deterministic offline filter / auto-resume behavior", async () => {
    const isolationSrc = fs.readFileSync(path.join(ROOT, "src/page/isolation.ts"), "utf8");
    expect(isolationSrc).toContain('sessionStorage.getItem("coi-reloaded")');
    expect(isolationSrc).toContain('sessionStorage.setItem("coi-reloaded", "1")');
    expect(isolationSrc).toContain('sessionStorage.getItem("coi-fallback")');
    expect(isolationSrc).toContain('loaded?.type !== "reload"');

    // Offline kept-only filter auto-enables when offline with saved models and restores on reconnect
    const initial = { keptOnly: false, autoEnabledByOffline: false };
    const offlineWithKept = resolveOfflineKeptOnlyFilter(initial, { offline: true, keptCount: 2 });
    expect(offlineWithKept).toEqual({ keptOnly: true, autoEnabledByOffline: true });
    const restoredOnline = resolveOfflineKeptOnlyFilter(offlineWithKept, { offline: false, keptCount: 2 });
    expect(restoredOnline).toEqual({ keptOnly: false, autoEnabledByOffline: false });
    expect(resolveOfflineKeptOnlyFilter(initial, { offline: true, keptCount: 0 })).toEqual({
      keptOnly: false,
      autoEnabledByOffline: false,
    });

    expect(offlineUncachedMessage("TestModel", 2)).toContain("2 件");
    expect(offlineUncachedMessage("TestModel", 0)).toContain("ローカルファイル");

    // Auto-resume defers on offline or saveData and resumes cleanly once online
    let online = false;
    let saveData = true;
    const deferred: string[] = [];
    const resumed: Array<[string, number]> = [];
    const controller = new DownloadAutoResumeController({
      cooldownMs: 0,
      nav: {
        get onLine() {
          return online;
        },
        connection: {
          get saveData() {
            return saveData;
          },
        },
      },
      onResume: async (modelId, attempt) => {
        resumed.push([modelId, attempt]);
        return true;
      },
      onDeferredForSaveData: (modelId) => {
        deferred.push(modelId);
      },
    });

    controller.markInterrupted("qwen-test");
    expect(await controller.tryResume()).toBe("skipped"); // offline

    online = true;
    expect(await controller.tryResume()).toBe("skipped"); // saveData active
    expect(deferred).toEqual(["qwen-test"]);

    saveData = false;
    expect(await controller.tryResume()).toBe("resumed");
    expect(resumed).toEqual([["qwen-test", 1]]);
    expect(controller.getPending()).toBeNull();
  });
});
