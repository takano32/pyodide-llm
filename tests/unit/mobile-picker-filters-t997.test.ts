import { describe, expect, it } from "vitest";
import { readCssBundle } from "../lib/read-css.ts";

describe("T997: Mobile ModelPicker horizontal-scrolling filter chips & compact list density", () => {
  it("keeps picker shelf and filter chip rows horizontally scrollable with snap and >= 36px targets", () => {
    const css = readCssBundle("src/styles/picker.css");
    expect(css).toMatch(/\.picker-chips-row\s*\{[^}]*flex-wrap:\s*nowrap;[^}]*overflow-x:\s*auto;[^}]*scroll-snap-type:\s*x\s+proximity;/);
    expect(css).toMatch(/\.picker-shelf-chip,\s*\.picker-chip\s*\{[^}]*min-height:\s*36px;/);
    expect(css).toMatch(/\.picker-meta-controls\s*\{[^}]*flex-wrap:\s*nowrap;[^}]*overflow-x:\s*auto;/);
  });

  it("compacts picker list padding and row spacing on <= 640px for higher above-the-fold model density", () => {
    const css = readCssBundle("src/styles/picker.css");
    expect(css).toMatch(/@media\s*\(max-width:\s*640px\)[\s\S]*?\.picker-list\s*\{[^}]*padding:\s*0\.45rem\s+0\.6rem;/);
  });
});
