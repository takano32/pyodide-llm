import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { MODELS } from "../../src/models.ts";
import {
  assessCompatibility,
  filterAndSortModels,
  formatBytes,
  PICKER_MAKERS,
  PICKER_MODELS,
  sizeBandOf,
} from "../../src/models/picker-meta.ts";

describe("T2937: Python/TS boundary audit for src/models/picker-meta.ts & licenses.ts", () => {
  it("keeps picker-meta.ts DOM-free and aligns PICKER_MODELS 1-to-1 with catalog MODELS", () => {
    const src = readFileSync("src/models/picker-meta.ts", "utf-8");
    expect(src).not.toMatch(/\b(document|window|localStorage|fetch)\b/);

    expect(PICKER_MODELS.length).toBe(MODELS.length);
    expect(PICKER_MAKERS.length).toBeGreaterThan(0);
    expect(sizeBandOf(50_000_000)).toBe("tiny");
    expect(sizeBandOf(200_000_000)).toBe("small");
    expect(formatBytes(1024 * 1024)).toContain("MB");

    const first = MODELS[0];
    expect(first).toBeDefined();
    if (first) {
      const assessment = assessCompatibility(first, { deviceMemory: 8, hasWebGpu: true, keeps: true });
      expect(["comfortable", "heavy", "exceeds"]).toContain(assessment.level);
    }

    const sorted = filterAndSortModels(PICKER_MODELS, { sort: "size-asc" });
    expect(sorted.length).toBe(PICKER_MODELS.length);
  });

  it("verifies licenses.ts is a thin re-export and both files are classified without any/ts-ignore", () => {
    const doc = readFileSync("docs/notes/python-ts-boundary.md", "utf-8");
    const licensesSrc = readFileSync("src/models/licenses.ts", "utf-8");
    expect(licensesSrc.trim().split("\n").length).toBeLessThanOrEqual(15);

    for (const rel of ["src/models/picker-meta.ts", "src/models/licenses.ts"]) {
      expect(doc).toContain(`\`${rel}\``);
      const src = readFileSync(rel, "utf-8");
      const code = src.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/[^\n]*/g, "");
      expect(code).not.toMatch(/(?::\s*any\b|\bas\s+any\b|<any>)/);
      expect(src).not.toMatch(/@ts-ignore|@ts-expect-error/);
    }
  });
});
