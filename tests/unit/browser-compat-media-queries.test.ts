// tests/unit/browser-compat-media-queries.test.ts (T2799):
// Cross-browser compatibility tests for prefers-color-scheme, prefers-reduced-motion & forced-colors.

import { readCssBundle } from "../lib/read-css.ts";
import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";

const ROOT = path.resolve(new URL("../..", import.meta.url).pathname);

describe("Cross-browser accessibility & theme media queries (T2799)", () => {
  it("tokens.css supports light default, prefers-color-scheme: dark, and forced-colors: active", () => {
    const tokens = fs.readFileSync(path.join(ROOT, "src/styles/tokens.css"), "utf8");
    expect(tokens).toContain("@media (prefers-color-scheme: dark)");
    expect(tokens).toContain("@media (forced-colors: active)");
    expect(tokens).toContain("CanvasText");
    expect(tokens).toContain("HighlightText");
  });

  it("chat.css, benchmark.css, and modal.css honor prefers-reduced-motion: reduce", () => {
    for (const rel of [
      "src/styles/chat.css",
      "src/styles/benchmark.css",
      "src/styles/picker/modal.css",
    ]) {
      const css = readCssBundle(rel);
      expect(css, `${rel} missing prefers-reduced-motion`).toContain("@media (prefers-reduced-motion: reduce)");
    }
  });
});
