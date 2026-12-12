import { describe, expect, it } from "vitest";
import { detectLocalFolderSupport } from "../../src/page/local-loader.ts";
import { en } from "../../src/page/locales/en.ts";
import { ja } from "../../src/page/locales/ja.ts";

describe("T1002: local folder picker mobile fallback detection", () => {
  it("uses FSA when showDirectoryPicker is available", () => {
    expect(
      detectLocalFolderSupport({ hasShowDirectoryPicker: true, hasWebkitDirectory: true, isMobileUa: false }),
    ).toEqual({ mode: "fsa", canPickDirectory: true });
  });

  it("falls back to webkitdirectory on non-mobile browsers without FSA", () => {
    expect(
      detectLocalFolderSupport({ hasShowDirectoryPicker: false, hasWebkitDirectory: true, isMobileUa: false }),
    ).toEqual({ mode: "webkitdirectory", canPickDirectory: true });
  });

  it("marks directory picking unsupported on mobile browsers lacking showDirectoryPicker", () => {
    expect(
      detectLocalFolderSupport({ hasShowDirectoryPicker: false, hasWebkitDirectory: true, isMobileUa: true }),
    ).toEqual({ mode: "unsupported", canPickDirectory: false });
    expect(
      detectLocalFolderSupport({ hasShowDirectoryPicker: false, hasWebkitDirectory: false, isMobileUa: true }),
    ).toEqual({ mode: "unsupported", canPickDirectory: false });
  });

  it("provides localized en/ja fallback guidance", () => {
    expect(en["localFolder.unsupportedHint"]).toContain(".gguf");
    expect(ja["localFolder.unsupportedHint"]).toContain(".gguf");
  });
});
