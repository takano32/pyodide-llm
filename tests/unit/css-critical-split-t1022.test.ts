import { readdirSync, readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";

describe("T1022: critical vs deferred CSS bundle split", () => {
  it("keeps picker.css and panels.css out of initial render-blocking main.css", () => {
    const astroFiles = readdirSync("dist/_astro");
    const mainCssFile = astroFiles.find((f) => /^main\..*\.css$/.test(f));
    const pickerCssFile = astroFiles.find((f) => /^ModelPicker\..*\.css$/.test(f));
    const panelsCssFile = astroFiles.find((f) => /^panels\..*\.css$/.test(f));

    expect(mainCssFile).toBeTruthy();
    expect(pickerCssFile).toBeTruthy();
    expect(panelsCssFile).toBeTruthy();

    const mainCss = readFileSync(`dist/_astro/${mainCssFile}`, "utf8");
    expect(mainCss.length).toBeLessThan(35_000);
    expect(mainCss).not.toContain(".picker-modal");
    expect(mainCss).not.toContain(".diagnostics-panel");
  });
});
