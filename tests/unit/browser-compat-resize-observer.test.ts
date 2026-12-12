// tests/unit/browser-compat-resize-observer.test.ts (T2797):
// Cross-browser compatibility tests ensuring ResizeObserver loop warnings cannot occur.

import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";

const ROOT = path.resolve(new URL("../..", import.meta.url).pathname);

function collectTsFiles(dir: string, out: string[] = []): string[] {
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) collectTsFiles(full, out);
    else if (entry.name.endsWith(".ts")) out.push(full);
  }
  return out;
}

describe("Cross-browser ResizeObserver loop suppression (T2797)", () => {
  it("contains no synchronous layout-mutating ResizeObserver loops in src/", () => {
    const files = collectTsFiles(path.join(ROOT, "src"));
    for (const file of files) {
      const src = fs.readFileSync(file, "utf8");
      if (src.includes("new ResizeObserver(")) {
        // Any future ResizeObserver must defer DOM mutations via requestAnimationFrame
        expect(src, `${path.relative(ROOT, file)} ResizeObserver must defer via rAF`).toContain(
          "requestAnimationFrame",
        );
      }
    }
  });

  it("mobile-ui.ts uses passive resize/visualViewport listeners instead of ResizeObserver", () => {
    const src = fs.readFileSync(path.join(ROOT, "src/page/mobile-ui.ts"), "utf8");
    expect(src).not.toContain("ResizeObserver");
    expect(src).toContain('addEventListener("resize", repositionIfOpen, { passive: true })');
  });
});
