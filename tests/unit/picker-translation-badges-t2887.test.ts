// T2887: Unit tests for translation model download-size formatting, mobile download warnings,
// and offline-ready badge metadata in `src/page/picker-state.ts`.

import { describe, expect, it } from "vitest";
import { CATALOG_INDEX } from "../../src/models/catalog.ts";
import {
  classifyDownloadWarningTier,
  formatDownloadSizeLabel,
  getTranslationModelBadges,
  isTranslationModel,
  LARGE_DOWNLOAD_LIMIT_BYTES,
  LIGHT_DOWNLOAD_LIMIT_BYTES,
} from "../../src/page/picker-state.ts";

describe("T2887: translation model download size & offline-ready badges", () => {
  it("formats download sizes cleanly across KB, MB, GB, and invalid inputs", () => {
    expect(formatDownloadSizeLabel(0)).toBe("0 MB");
    expect(formatDownloadSizeLabel(-100)).toBe("0 MB");
    expect(formatDownloadSizeLabel(Number.NaN)).toBe("0 MB");
    expect(formatDownloadSizeLabel(512)).toBe("1 KB");
    expect(formatDownloadSizeLabel(410_135_168)).toBe("410 MB");
    expect(formatDownloadSizeLabel(573_123_200)).toBe("573 MB");
    expect(formatDownloadSizeLabel(1_225_608_352)).toBe("1.2 GB");
    expect(formatDownloadSizeLabel(1_807_199_392)).toBe("1.8 GB");
    expect(formatDownloadSizeLabel(5_280_442_080)).toBe("5.3 GB");
  });

  it("classifies download warning tiers around 1 GB and 3 GB thresholds", () => {
    expect(classifyDownloadWarningTier(410_135_168)).toBe("light");
    expect(classifyDownloadWarningTier(LIGHT_DOWNLOAD_LIMIT_BYTES - 1)).toBe("light");
    expect(classifyDownloadWarningTier(LIGHT_DOWNLOAD_LIMIT_BYTES)).toBe("wifi-recommended");
    expect(classifyDownloadWarningTier(1_807_199_392)).toBe("wifi-recommended");
    expect(classifyDownloadWarningTier(LARGE_DOWNLOAD_LIMIT_BYTES)).toBe("large-download");
    expect(classifyDownloadWarningTier(5_280_442_080)).toBe("large-download");
  });

  it("detects translation models via tag, id, or display name", () => {
    expect(isTranslationModel({ tags: ["japanese", "translation"] })).toBe(true);
    expect(isTranslationModel({ id: "hf-cat-translate-1.4b" })).toBe(true);
    expect(isTranslationModel({ name: "PFN PLaMo 3 Translate 2B" })).toBe(true);
    expect(isTranslationModel({ id: "hf-qwen2.5-0.5b-instruct", tags: ["gguf"] })).toBe(false);
  });

  it("returns light info + offline-ready badges for sub-1GB translation models", () => {
    const badges = getTranslationModelBadges({
      id: "hf-plamo-3-translate-0.8b-q2",
      download: 410_135_168,
      tags: ["japanese", "translation"],
    });

    expect(badges.map((b) => b.id)).toEqual(["download-size", "offline-ready"]);
    expect(badges[0]?.label).toBe("410 MB");
    expect(badges[0]?.tone).toBe("info");
    expect(badges[1]?.label).toBe("Offline-ready");
    expect(badges[1]?.tone).toBe("success");
  });

  it("adds Wi-Fi / large-download warning badges when uncached >= 1 GB, and suppresses warning when cached", () => {
    const mediumUncached = getTranslationModelBadges({
      id: "hf-plamo-3-translate-2b",
      downloadBytes: 1_807_199_392,
      cached: false,
    });
    expect(mediumUncached.map((b) => b.id)).toEqual([
      "download-size",
      "offline-ready",
      "mobile-warning",
    ]);
    expect(mediumUncached[0]?.label).toBe("1.8 GB");
    expect(mediumUncached[0]?.tone).toBe("warning");
    expect(mediumUncached[2]?.label).toBe("Wi-Fi recommended");

    const largeUncached = getTranslationModelBadges({
      id: "hf-plamo-3-translate-8b",
      downloadBytes: 5_280_442_080,
      cached: false,
    });
    expect(largeUncached.map((b) => b.id)).toEqual([
      "download-size",
      "offline-ready",
      "mobile-warning",
    ]);
    expect(largeUncached[0]?.label).toBe("5.3 GB");
    expect(largeUncached[2]?.label).toBe("Large download");

    const largeCached = getTranslationModelBadges({
      id: "hf-plamo-3-translate-8b",
      downloadBytes: 5_280_442_080,
      cached: true,
    });
    expect(largeCached.map((b) => b.id)).toEqual(["download-size", "offline-ready", "cached"]);
    expect(largeCached[2]?.label).toBe("Cached offline");
    expect(largeCached[2]?.tone).toBe("success");
  });

  it("produces non-empty size & offline-ready badges for every translation model in CATALOG_INDEX", () => {
    const translationModels = CATALOG_INDEX.models.filter((m) => isTranslationModel(m));
    expect(translationModels.length).toBeGreaterThanOrEqual(8);

    for (const model of translationModels) {
      const badges = getTranslationModelBadges(model);
      const sizeBadge = badges.find((b) => b.id === "download-size");
      const offlineBadge = badges.find((b) => b.id === "offline-ready");
      expect(sizeBadge).toBeDefined();
      expect(sizeBadge?.label).toMatch(/(?:MB|GB)$/);
      expect(offlineBadge?.label).toBe("Offline-ready");
    }
  });
});
