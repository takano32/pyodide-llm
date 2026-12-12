import { describe, expect, it } from "vitest";
import { readCssBundle } from "../lib/read-css.ts";

describe("T995: Mobile attachment chip rows horizontal scroll & >= 36px delete buttons", () => {
  it("keeps #rag-bar, #audio-attach-bar, and #vision in single-row horizontal scroll on mobile", () => {
    const css = readCssBundle("src/styles/chat.css");
    expect(css).toMatch(
      /#rag-bar\[data-has-items="true"\],\s*#audio-attach-bar\[data-has-items="true"\],\s*#vision\[data-has-items="true"\]\s*\{[^}]*flex-wrap:\s*nowrap;[^}]*overflow-x:\s*auto;/,
    );
    expect(css).toMatch(/\.rag-doc-list,\s*\.image-previews\s*\{[^}]*flex-wrap:\s*nowrap;[^}]*overflow-x:\s*auto;/);
  });

  it("guarantees >= 36x36px touch targets for all individual remove buttons", () => {
    const css = readCssBundle("src/styles/chat.css");
    expect(css).toMatch(
      /\.rag-chip-remove,\s*\.audio-remove-btn,\s*#image-clear,\s*\.image-thumb-actions\s+button\s*\{[^}]*min-width:\s*36px;[^}]*min-height:\s*36px;/,
    );
  });
});
