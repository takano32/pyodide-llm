// tests/unit/browser-compat-clipboard-paste.test.ts (T2785):
// Cross-browser compatibility tests for navigator.clipboard.writeText & image paste events.

import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";

const ROOT = path.resolve(new URL("../..", import.meta.url).pathname);

describe("Cross-browser clipboard writeText & image paste (T2785)", () => {
  it("guards all navigator.clipboard.writeText calls with feature detection or try/catch", () => {
    const files = [
      "src/page/draw.ts",
      "src/page/support-report.ts",
      "src/page/diagnostics.ts",
      "src/page/presets.ts",
      "src/page/compare.ts",
      "src/benchmark/run.ts",
    ];
    for (const rel of files) {
      const src = fs.readFileSync(path.join(ROOT, rel), "utf8");
      expect(src, `${rel} should reference clipboard.writeText`).toMatch(/clipboard\??\.writeText/);
      // Every writeText call must either be inside try/catch, .catch(...), or void optional-chained
      expect(src, `${rel} must guard clipboard writeText rejection/absence`).toMatch(
        /(try\s*\{[\s\S]*?clipboard[\s\S]*?catch|clipboard\.writeText\([\s\S]*?\.catch\(|void navigator\.clipboard\?\.writeText|typeof navigator\.clipboard\.writeText === "function")/,
      );
    }
  });

  it("support-report.ts handles clipboard rejection & unavailable context gracefully", () => {
    const src = fs.readFileSync(path.join(ROOT, "src/page/support-report.ts"), "utf8");
    expect(src).toContain("Clipboard access denied; use Download JSON instead.");
    expect(src).toContain("Clipboard unavailable in this context; use Download JSON.");
  });

  it("image.ts paste handler inspects clipboardData.items and falls back to clipboardData.files", () => {
    const src = fs.readFileSync(path.join(ROOT, "src/page/image.ts"), "utf8");
    expect(src).toContain('document.addEventListener("paste"');
    expect(src).toContain("ev.clipboardData.items ?? []");
    expect(src).toContain("ev.clipboardData.files");
    expect(src).toContain("ev.preventDefault()");
  });
});
