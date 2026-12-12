import { describe, expect, it } from "vitest";
import { en } from "../../src/page/locales/en.ts";
import { ja } from "../../src/page/locales/ja.ts";
import {
  BACKGROUND_EVICTION_MS,
  probeWebGpuAdapterHealth,
  shouldProbeForegroundHealth,
} from "../../src/page/mobile-ui.ts";

describe("T1004: foreground visibilitychange WebGPU/Worker recovery", () => {
  it("probes only when a model is active and hidden duration meets threshold", () => {
    expect(
      shouldProbeForegroundHealth({ hiddenDurationMs: BACKGROUND_EVICTION_MS, modelLoaded: true, generating: false }),
    ).toBe(true);
    expect(
      shouldProbeForegroundHealth({ hiddenDurationMs: BACKGROUND_EVICTION_MS - 1, modelLoaded: true, generating: false }),
    ).toBe(false);
    expect(
      shouldProbeForegroundHealth({ hiddenDurationMs: BACKGROUND_EVICTION_MS + 1000, modelLoaded: false, generating: false }),
    ).toBe(false);
    expect(
      shouldProbeForegroundHealth({ hiddenDurationMs: BACKGROUND_EVICTION_MS, modelLoaded: false, generating: true }),
    ).toBe(true);
  });

  it("classifies WebGPU adapter health as ok, unavailable, or lost", async () => {
    expect(await probeWebGpuAdapterHealth(undefined)).toBe("unavailable");
    expect(await probeWebGpuAdapterHealth({ requestAdapter: async () => ({ name: "mock" }) })).toBe("ok");
    expect(await probeWebGpuAdapterHealth({ requestAdapter: async () => null })).toBe("lost");
    expect(
      await probeWebGpuAdapterHealth({
        requestAdapter: async () => {
          throw new Error("device lost");
        },
      }),
    ).toBe("lost");
  });

  it("provides en/ja recovery guidance for background GPU eviction", () => {
    expect(en["recovery.backgroundGpuLost"]).toContain("WebGPU");
    expect(ja["recovery.backgroundGpuLost"]).toContain("WebGPU");
  });
});
