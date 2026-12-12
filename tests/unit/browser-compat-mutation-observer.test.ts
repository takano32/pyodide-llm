// tests/unit/browser-compat-mutation-observer.test.ts (T2773):
// Cross-browser compatibility contract tests for MutationObserver microtask load & infinite-loop prevention.

import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";

const ROOT = path.resolve(new URL("../..", import.meta.url).pathname);

describe("Cross-browser MutationObserver loop & load guards (T2773)", () => {
  it("mobile-ui.ts guards attribute writes with equality check so MutationObserver cannot loop infinitely", () => {
    const src = fs.readFileSync(path.join(ROOT, "src/page/mobile-ui.ts"), "utf8");
    expect(src).toContain("if (el.dataset.hasItems !== next)");
    expect(src).not.toMatch(/observer\.observe\(\s*document\.body\b/);
  });

  it("branches.ts scopes MutationObserver to childList only and checks feature availability", () => {
    const src = fs.readFileSync(path.join(ROOT, "src/page/branches.ts"), "utf8");
    expect(src).toContain('typeof MutationObserver === "function"');
    expect(src).toContain("chatObserver.observe(chatEl, { childList: true })");
  });

  it("structured-doc.ts short-circuits MutationObserver callback when no source is active", () => {
    const src = fs.readFileSync(path.join(ROOT, "src/page/structured-doc.ts"), "utf8");
    expect(src).toContain("if (!currentSource) return;");
    expect(src).not.toMatch(/observer\.observe\(\s*document\.body\b/);
  });
});
