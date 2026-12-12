// tests/unit/forced-colors-a11y.test.ts (T1477):
// Verifies @media (forced-colors: active) high-contrast visibility rules in src/styles/tokens.css.

import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";

const ROOT = path.resolve(new URL("../..", import.meta.url).pathname);
const TOKENS_PATH = path.join(ROOT, "src/styles/tokens.css");

function extractForcedColorsBlock(css: string): string {
  const start = css.indexOf("@media (forced-colors: active)");
  if (start === -1) return "";
  const openBrace = css.indexOf("{", start);
  if (openBrace === -1) return "";
  let depth = 0;
  for (let i = openBrace; i < css.length; i++) {
    const ch = css[i];
    if (ch === "{") depth++;
    else if (ch === "}") {
      depth--;
      if (depth === 0) return css.slice(openBrace + 1, i);
    }
  }
  return "";
}

describe("forced-colors: active high-contrast visibility (T1477)", () => {
  const tokensCss = fs.readFileSync(TOKENS_PATH, "utf8");
  const forcedColorsBlock = extractForcedColorsBlock(tokensCss);

  it("defines a non-empty @media (forced-colors: active) block with CSS System Color tokens", () => {
    expect(forcedColorsBlock.length).toBeGreaterThan(0);
    for (const keyword of ["Canvas", "CanvasText", "GrayText", "Highlight", "HighlightText", "ButtonText"]) {
      expect(forcedColorsBlock, `missing CSS System Color keyword ${keyword}`).toContain(keyword);
    }
  });

  it("enforces explicit borders and forced-color-adjust: auto for buttons", () => {
    expect(forcedColorsBlock).toMatch(
      /button,\s*\[role="button"\]\s*\{[^}]*border:\s*1px solid ButtonText;[^}]*forced-color-adjust:\s*auto;/s,
    );
  });

  it("highlights selected, pressed, and current states with Highlight/HighlightText", () => {
    expect(forcedColorsBlock).toMatch(
      /\[aria-selected="true"\],\s*\[aria-pressed="true"\],\s*\[aria-current="true"\]\s*\{[^}]*background:\s*Highlight;[^}]*color:\s*HighlightText;[^}]*border-color:\s*Highlight;[^}]*forced-color-adjust:\s*none;/s,
    );
  });

  it("enforces visible :focus-visible outline using Highlight", () => {
    expect(forcedColorsBlock).toMatch(
      /:focus-visible\s*\{[^}]*outline:\s*2px solid Highlight;[^}]*outline-offset:\s*2px;/s,
    );
  });

  it("preserves borders and Highlight fills for progress and meter bars", () => {
    expect(forcedColorsBlock).toMatch(
      /progress,\s*\[role="progressbar"\],\s*\.progress-bar,\s*\.meter-bar\s*\{[^}]*border:\s*1px solid CanvasText;[^}]*background:\s*Canvas;[^}]*forced-color-adjust:\s*none;/s,
    );
    expect(forcedColorsBlock).toMatch(
      /\.progress-fill,\s*\.meter-fill\s*\{[^}]*background:\s*Highlight;[^}]*forced-color-adjust:\s*none;/s,
    );
    expect(forcedColorsBlock).toMatch(/progress::-webkit-progress-value\s*\{[^}]*background:\s*Highlight;/s);
    expect(forcedColorsBlock).toMatch(/progress::-moz-progress-bar\s*\{[^}]*background:\s*Highlight;/s);
  });
});
