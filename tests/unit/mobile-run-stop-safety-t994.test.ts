import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { STOP_TAP_GUARD_MS, shouldIgnoreRapidStopTap } from "../../src/page/mobile-ui.ts";
import { readCssBundle } from "../lib/read-css.ts";

const ROOT = path.resolve(import.meta.dirname, "../..");

describe("T994: #run send/stop mis-tap guard, distinct state color, and press feedback", () => {
  it("ignores accidental double-tap within STOP_TAP_GUARD_MS after submit", () => {
    expect(shouldIgnoreRapidStopTap(1000 + 100, 1000)).toBe(true);
    expect(shouldIgnoreRapidStopTap(1000 + STOP_TAP_GUARD_MS - 1, 1000)).toBe(true);
    expect(shouldIgnoreRapidStopTap(1000 + STOP_TAP_GUARD_MS, 1000)).toBe(false);
    expect(shouldIgnoreRapidStopTap(5000, 1000)).toBe(false);
    expect(shouldIgnoreRapidStopTap(5000, 0)).toBe(false);
  });

  it("wires data-state/aria-pressed in draw.ts, rapid-stop guard in composer.ts, and stop styles in CSS", () => {
    const drawTs = fs.readFileSync(path.join(ROOT, "src/page/draw.ts"), "utf8");
    expect(drawTs).toContain('run.dataset.state = current ? "stop" : "send"');
    expect(drawTs).toContain('run.setAttribute("aria-pressed"');

    const compTs = fs.readFileSync(path.join(ROOT, "src/page/composer.ts"), "utf8");
    expect(compTs).toContain("shouldIgnoreRapidStopTap");

    const css = readCssBundle("src/styles/chat.css");
    expect(css).toMatch(/#run\[data-state="stop"\]\s*\{[^}]*background:\s*var\(--bad/);
    expect(css).toMatch(/#run:active:not\(:disabled\)\s*\{[^}]*transform:\s*scale\(/);
    expect(css).toMatch(/#run\s*\{[^}]*touch-action:\s*manipulation;/);
  });
});
