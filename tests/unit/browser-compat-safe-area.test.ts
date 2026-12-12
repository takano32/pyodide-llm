// tests/unit/browser-compat-safe-area.test.ts (T2771):
// Cross-browser compatibility tests for CSS env(safe-area-inset-*) and viewport-fit=cover.

import { readCssBundle } from "../lib/read-css.ts";
import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";

const ROOT = path.resolve(new URL("../..", import.meta.url).pathname);

describe("Cross-browser safe-area-inset and viewport-fit=cover (T2771)", () => {
  it("index.html sets viewport-fit=cover in its viewport meta tag", () => {
    const html = fs.readFileSync(path.join(ROOT, "index.html"), "utf8");
    expect(html).toMatch(/<meta\s+name="viewport"[^>]*viewport-fit=cover/);
  });

  it("all env(safe-area-inset-*) usages in chat.css and picker/modal.css specify explicit 0px fallbacks", () => {
    const envRe = /env\(\s*safe-area-inset-(top|right|bottom|left)\s*([^)]*)\)/g;
    let total = 0;
    for (const rel of ["src/styles/chat.css", "src/styles/picker/modal.css"]) {
      const css = readCssBundle(rel);
      for (const match of css.matchAll(envRe)) {
        total += 1;
        const fallback = match[2].trim();
        expect(fallback, `${rel}: missing fallback in ${match[0]}`).toMatch(/^,\s*0(?:px)?$/);
      }
    }
    expect(total).toBeGreaterThanOrEqual(15);
  });
});
