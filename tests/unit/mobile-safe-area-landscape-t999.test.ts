import { describe, expect, it } from "vitest";
import { readCssBundle } from "../lib/read-css.ts";

describe("T999: Landscape safe-area-inset-left/right support for notch / Dynamic Island devices", () => {
  it("applies safe-area-inset-left and safe-area-inset-right with 0px fallback across #chat, header, footer, .sheet, and .history-drawer", () => {
    const css = readCssBundle("src/styles/chat.css");
    expect(css).toMatch(/\.sheet\s*\{[^}]*env\(safe-area-inset-right,\s*0px\)[^}]*env\(safe-area-inset-left,\s*0px\)/);
    expect(css).toMatch(/body\.landscape-compact\s+#chat\s*\{[^}]*env\(safe-area-inset-left,\s*0px\)[^}]*env\(safe-area-inset-right,\s*0px\)/);
    expect(css).toMatch(/@media\s*\(orientation:\s*landscape\)[\s\S]*?#chat\s*\{[^}]*env\(safe-area-inset-left,\s*0px\)/);
    expect(css).toMatch(/@media\s*\(orientation:\s*landscape\)[\s\S]*?\.history-drawer\s*\{[^}]*env\(safe-area-inset-left,\s*0px\)/);
    expect(css).toMatch(/@media\s*\(orientation:\s*landscape\)[\s\S]*?\.scroll-to-bottom-btn\s*\{[^}]*env\(safe-area-inset-right,\s*0px\)/);
  });
});
