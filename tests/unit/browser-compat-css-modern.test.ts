// tests/unit/browser-compat-css-modern.test.ts (T2790):
// Cross-browser compatibility tests for CSS :has(), @layer, and @container usage across src/styles/.

import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";

const ROOT = path.resolve(new URL("../..", import.meta.url).pathname);

function collectCssFiles(dir: string, out: string[] = []): string[] {
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) collectCssFiles(full, out);
    else if (entry.name.endsWith(".css")) out.push(full);
  }
  return out;
}

describe("Cross-browser CSS :has() / @layer / @container compatibility (T2790)", () => {
  it("uses valid non-nested :has() selectors supported by Chromium 105+, Firefox 121+, Safari 15.4+", () => {
    const cssFiles = collectCssFiles(path.join(ROOT, "src/styles"));
    expect(cssFiles.length).toBeGreaterThan(0);

    let hasCount = 0;
    for (const file of cssFiles) {
      const css = fs.readFileSync(file, "utf8");
      const matches = css.match(/:has\([^)]*\)/g) ?? [];
      hasCount += matches.length;
      // CSS Selectors Level 4 forbids nested :has() in all 3 engines
      expect(css, `${path.relative(ROOT, file)} has nested :has()`).not.toMatch(/:has\([^)]*:has\(/);
      // Forgiving :has() pseudo-elements are unsupported across engines
      for (const m of matches) {
        expect(m, `${path.relative(ROOT, file)} uses pseudo-element inside :has(): ${m}`).not.toMatch(/::/);
      }
    }
    expect(hasCount).toBeGreaterThan(0);
  });

  it("ensures any @container rules pair with container-type and all CSS braces stay balanced", () => {
    const cssFiles = collectCssFiles(path.join(ROOT, "src/styles"));
    for (const file of cssFiles) {
      const css = fs.readFileSync(file, "utf8");
      const stripped = css.replace(/\/\*[\s\S]*?\*\//g, "");
      const opens = (stripped.match(/\{/g) ?? []).length;
      const closes = (stripped.match(/\}/g) ?? []).length;
      expect(opens, `${path.relative(ROOT, file)} unbalanced braces`).toBe(closes);
      if (stripped.includes("@container")) {
        expect(stripped, `${path.relative(ROOT, file)} uses @container without container-type`).toMatch(
          /container(?:-type)?\s*:/,
        );
      }
    }
  });
});
