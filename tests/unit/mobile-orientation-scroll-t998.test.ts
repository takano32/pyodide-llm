import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { computeScrollAnchorRatio, restoreScrollTopFromRatio } from "../../src/page/mobile-ui.ts";

const ROOT = path.resolve(import.meta.dirname, "../..");

describe("T998: Mobile orientationchange #chat scroll preservation & debounced --app-height sync", () => {
  it("preserves bottom-pinning and mid-conversation scroll ratio across height changes", () => {
    // Pinned at bottom stays pinned after portrait -> landscape reflow
    const bottomRatio = computeScrollAnchorRatio({ scrollTop: 980, scrollHeight: 1500, clientHeight: 500 });
    expect(bottomRatio).toBe(1);
    expect(restoreScrollTopFromRatio(bottomRatio, 1200, 300)).toBe(900);

    // Mid-conversation reading position (50%) maps cleanly to 50% of new scrollable range
    const midRatio = computeScrollAnchorRatio({ scrollTop: 500, scrollHeight: 1500, clientHeight: 500 });
    expect(midRatio).toBeCloseTo(0.5, 4);
    expect(restoreScrollTopFromRatio(midRatio, 1300, 300)).toBe(500);

    // Non-scrollable content stays at 0
    expect(restoreScrollTopFromRatio(1, 300, 500)).toBe(0);
  });

  it("wires rAF coalescing and orientationchange settle debounce in mobile-ui.ts", () => {
    const src = fs.readFileSync(path.join(ROOT, "src/page/mobile-ui.ts"), "utf8");
    expect(src).toContain("scheduleViewportSync");
    expect(src).toContain("requestAnimationFrame");
    expect(src).toContain('addEventListener("orientationchange"');
    expect(src).toContain("restoreScrollTopFromRatio");
  });
});
