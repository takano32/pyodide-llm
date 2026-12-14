import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { chatScrollJumpMode, isNearChatBottom, shouldShowScrollToBottomButton } from "../../src/page/mobile-ui.ts";
import { readCssBundle } from "../lib/read-css.ts";

const ROOT = path.resolve(import.meta.dirname, "../..");

describe("T993: Streaming auto-scroll pause on manual scroll-up & jump-to-bottom button", () => {
  it("detects when #chat is pinned near bottom vs scrolled up", () => {
    expect(isNearChatBottom({ scrollTop: 960, scrollHeight: 1500, clientHeight: 500 })).toBe(true);
    expect(isNearChatBottom({ scrollTop: 1000, scrollHeight: 1500, clientHeight: 500 })).toBe(true);
    expect(isNearChatBottom({ scrollTop: 900, scrollHeight: 1500, clientHeight: 500 })).toBe(false);
  });

  it("shows jump-to-bottom button only when overflowing and scrolled away from bottom", () => {
    expect(shouldShowScrollToBottomButton({ scrollTop: 0, scrollHeight: 400, clientHeight: 500 })).toBe(false);
    expect(shouldShowScrollToBottomButton({ scrollTop: 950, scrollHeight: 1500, clientHeight: 500 })).toBe(false);
    expect(shouldShowScrollToBottomButton({ scrollTop: 500, scrollHeight: 1500, clientHeight: 500 })).toBe(true);
  });

  it("switches to jump-to-top mode when overflowing and near/at bottom", () => {
    expect(chatScrollJumpMode({ scrollTop: 0, scrollHeight: 400, clientHeight: 500 })).toBe("hidden");
    expect(chatScrollJumpMode({ scrollTop: 0, scrollHeight: 600, clientHeight: 500 })).toBe("hidden");
    expect(chatScrollJumpMode({ scrollTop: 0, scrollHeight: 1500, clientHeight: 500 })).toBe("bottom");
    expect(chatScrollJumpMode({ scrollTop: 500, scrollHeight: 1500, clientHeight: 500 })).toBe("bottom");
    expect(chatScrollJumpMode({ scrollTop: 950, scrollHeight: 1500, clientHeight: 500 })).toBe("top");
    expect(chatScrollJumpMode({ scrollTop: 1000, scrollHeight: 1500, clientHeight: 500 })).toBe("top");
  });

  it("wires mountChatScrollFollowUI, drawAnswer sync, CSS, and en/ja labels", () => {
    const drawTs = fs.readFileSync(path.join(ROOT, "src/page/draw.ts"), "utf8");
    expect(drawTs).toContain("isNearChatBottom(chat)");
    expect(drawTs).toContain("syncScrollToBottomButton()");
    const mainTs = fs.readFileSync(path.join(ROOT, "src/page/main.ts"), "utf8");
    expect(mainTs).toContain("mountChatScrollFollowUI()");
    const css = readCssBundle("src/styles/chat.css");
    expect(css).toMatch(/\.scroll-to-bottom-btn\s*\{[^}]*min-width:\s*40px;[^}]*min-height:\s*40px;/);
    expect(fs.readFileSync(path.join(ROOT, "src/page/locales/en.ts"), "utf8")).toContain('"chat.scrollToBottom"');
    expect(fs.readFileSync(path.join(ROOT, "src/page/locales/en.ts"), "utf8")).toContain('"chat.scrollToTop"');
    expect(fs.readFileSync(path.join(ROOT, "src/page/locales/ja.ts"), "utf8")).toContain('"chat.scrollToBottom"');
    expect(fs.readFileSync(path.join(ROOT, "src/page/locales/ja.ts"), "utf8")).toContain('"chat.scrollToTop"');
  });
});
