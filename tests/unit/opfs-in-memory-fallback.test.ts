// tests/unit/opfs-in-memory-fallback.test.ts (T1319): Unit tests for legacy-browser
// OPFS-unsupported in-memory fallback assessment and model size ceiling warnings.
import { describe, expect, it } from "vitest";
import {
  IN_MEMORY_FALLBACK_MAX_MODEL_BYTES,
  assessInMemoryModelFallback,
} from "../../src/page/persistence.ts";

describe("OPFS-unsupported in-memory fallback assessment (T1319)", () => {
  it("does not warn when OPFS is supported", () => {
    const res = assessInMemoryModelFallback({
      opfsSupported: true,
      modelBytes: 1_500_000_000,
    });
    expect(res.mode).toBe("opfs");
    expect(res.exceedsLimit).toBe(false);
    expect(res.warning).toBeNull();
  });

  it("allows small models in memory without warning when OPFS is unavailable", () => {
    const res = assessInMemoryModelFallback({
      opfsSupported: false,
      modelBytes: 180 * 1024 * 1024,
    });
    expect(res.mode).toBe("in-memory-fallback");
    expect(res.maxRecommendedModelBytes).toBe(IN_MEMORY_FALLBACK_MAX_MODEL_BYTES);
    expect(res.exceedsLimit).toBe(false);
    expect(res.warning).toBeNull();
  });

  it("warns in Japanese and English when a model exceeds the in-memory fallback limit", () => {
    const ja = assessInMemoryModelFallback({
      opfsSupported: false,
      modelBytes: 850 * 1024 * 1024,
      locale: "ja",
    });
    expect(ja.exceedsLimit).toBe(true);
    expect(ja.warning).toContain("OPFS 未対応");
    expect(ja.warning).toContain("推奨上限");

    const en = assessInMemoryModelFallback({
      opfsSupported: false,
      modelBytes: 850 * 1024 * 1024,
      locale: "en",
    });
    expect(en.exceedsLimit).toBe(true);
    expect(en.warning).toContain("OPFS is unsupported");
    expect(en.warning).toContain("in-memory limit");
  });

  it("tightens the in-memory ceiling on low-RAM devices", () => {
    const res = assessInMemoryModelFallback({
      opfsSupported: false,
      modelBytes: 350 * 1024 * 1024,
      deviceMemoryGb: 2,
    });
    expect(res.maxRecommendedModelBytes).toBe(256 * 1024 * 1024);
    expect(res.exceedsLimit).toBe(true);
    expect(res.warning).not.toBeNull();
  });
});
