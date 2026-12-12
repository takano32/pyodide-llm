import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { shouldRestoreAttachTriggerFocus } from "../../src/page/mobile-ui.ts";

const ROOT = path.resolve(import.meta.dirname, "../..");

describe("T988: Android Chrome file-picker attach-sheet focus guard", () => {
  it("suppresses trigger focus restoration when launching a file picker", () => {
    expect(shouldRestoreAttachTriggerFocus({ filePickerLaunched: true })).toBe(false);
    expect(
      shouldRestoreAttachTriggerFocus({ filePickerLaunched: true, activeElementIsPrompt: false }),
    ).toBe(false);
  });

  it("suppresses trigger focus restoration when user already focused #prompt", () => {
    expect(
      shouldRestoreAttachTriggerFocus({ filePickerLaunched: false, activeElementIsPrompt: true }),
    ).toBe(false);
  });

  it("restores trigger focus on normal sheet close (Escape / toggle)", () => {
    expect(shouldRestoreAttachTriggerFocus({ filePickerLaunched: false })).toBe(true);
    expect(
      shouldRestoreAttachTriggerFocus({ filePickerLaunched: false, activeElementIsPrompt: false }),
    ).toBe(true);
  });

  it("wires launchFilePicker, cancel blur guard, and single onLocaleChange registration in mobile-ui.ts", () => {
    const src = fs.readFileSync(path.join(ROOT, "src/page/mobile-ui.ts"), "utf8");
    expect(src).toContain("shouldRestoreAttachTriggerFocus");
    expect(src).toContain("launchFilePicker");
    expect(src).toContain('addEventListener("cancel"');
    expect(src).toContain("preventScroll: true");
    // Ensure onLocaleChange is not registered inside beforetoggle
    const beforeToggleBlock = src.slice(src.indexOf('addEventListener("beforetoggle"'));
    const endOfBeforeToggle = beforeToggleBlock.indexOf("});");
    expect(beforeToggleBlock.slice(0, endOfBeforeToggle)).not.toContain("onLocaleChange");
  });
});
