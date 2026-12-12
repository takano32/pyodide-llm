// T1253: Contract tests for capture="environment" rear-camera integration in the mobile attach sheet.

import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import { en } from "../../src/page/locales/en.ts";
import { ja } from "../../src/page/locales/ja.ts";

describe("mobile attach sheet capture=environment camera integration (T1253)", () => {
  it("declares #image-camera-file with accept=image/* and capture=environment in index.html", () => {
    const html = readFileSync(resolve(process.cwd(), "index.html"), "utf-8");
    expect(html).toMatch(
      /<input[^>]*id="image-camera-file"[^>]*type="file"[^>]*accept="image\/\*"[^>]*capture="environment"/,
    );
  });

  it("provides en and ja locale strings for attach.camera and attach.cameraHint", () => {
    expect(en["attach.camera"].length).toBeGreaterThan(0);
    expect(en["attach.cameraHint"].length).toBeGreaterThan(0);
    expect(ja["attach.camera"].length).toBeGreaterThan(0);
    expect(ja["attach.cameraHint"].length).toBeGreaterThan(0);
  });

  it("wires attach-action-camera in mobile-ui.ts and handles onchange/clear in image.ts", () => {
    const mobileUi = readFileSync(resolve(process.cwd(), "src/page/mobile-ui.ts"), "utf-8");
    const imageTs = readFileSync(resolve(process.cwd(), "src/page/image.ts"), "utf-8");

    expect(mobileUi).toContain('"attach-action-camera"');
    expect(mobileUi).toContain('"image-camera-file"');
    expect(mobileUi).toContain("cameraBtn.hidden = nextVisionHidden");
    expect(imageTs).toContain('getOptionalEl("image-camera-file")');
  });
});
