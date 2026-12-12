// tests/unit/preview-mobile-snapshots.test.ts (T1401)
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";

describe("T1401 preview.yml mobile visual regression snapshots", () => {
  it("captures 375x667, 375x300 (keyboard), and Android 412x915 viewports in screenshots.ts", () => {
    const src = readFileSync(resolve(process.cwd(), "tests/lib/screenshots.ts"), "utf-8");
    expect(src).toContain("mobile-375x667");
    expect(src).toContain("width: 375, height: 667");
    expect(src).toContain("mobile-375x300-kbd");
    expect(src).toContain("width: 375, height: 300");
    expect(src).toContain("android-412x915");
    expect(src).toContain("width: 412, height: 915");
    expect(src).toContain("scrollWidth > mv.width");
  });

  it("runs screenshots.ts and uploads screenshots/ artifact in preview.yml", () => {
    const wf = readFileSync(resolve(process.cwd(), ".github/workflows/preview.yml"), "utf-8");
    expect(wf).toContain("node tests/lib/screenshots.ts screenshots");
    expect(wf).toContain("375x667");
    expect(wf).toContain("375x300");
    expect(wf).toContain("412x915");
    expect(wf).toContain("path: screenshots/");
  });
});
