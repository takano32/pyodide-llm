import { readProductionChatCssBundle } from "../lib/read-css.ts";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { computeAttachSheetPosition, computeViewportKeyboardState, shouldSubmitOnPromptKeydown, shouldSwipeDismiss, supportsPopoverApi } from "../../src/page/mobile-ui.ts";

// T981: #attach-sheet viewport edge clamping & keyboard transition repositioning
const cases: Array<{
  name: string;
  trigger: { left: number; right: number; top: number; bottom: number };
  viewport: { width: number; height: number; offsetLeft?: number; offsetTop?: number };
  sheetWidth?: number;
  dir?: string;
}> = [
  {
    name: "iPhone SE portrait (375x667)",
    trigger: { left: 18, right: 62, top: 610, bottom: 654 },
    viewport: { width: 375, height: 667 },
    sheetWidth: 320,
  },
  {
    name: "iPhone SE keyboard-open (375x300)",
    trigger: { left: 18, right: 62, top: 248, bottom: 292 },
    viewport: { width: 375, height: 300 },
    sheetWidth: 320,
  },
  {
    name: "Narrow right-edge trigger (320px wide)",
    trigger: { left: 260, right: 304, top: 500, bottom: 544 },
    viewport: { width: 320, height: 568 },
    sheetWidth: 320,
  },
  {
    name: "RTL layout clamping (375x667)",
    trigger: { left: 310, right: 354, top: 610, bottom: 654 },
    viewport: { width: 375, height: 667 },
    sheetWidth: 320,
    dir: "rtl",
  },
  {
    name: "Android landscape (667x375) with visualViewport offset",
    trigger: { left: 600, right: 644, top: 320, bottom: 364 },
    viewport: { width: 667, height: 375, offsetLeft: 0, offsetTop: 12 },
    sheetWidth: 320,
  },
  {
    name: "Negative trigger left (scrolled off-edge)",
    trigger: { left: -24, right: 20, top: 480, bottom: 524 },
    viewport: { width: 412, height: 915 },
    sheetWidth: 320,
  },
];

for (const c of cases) {
  const pos = computeAttachSheetPosition(c.trigger, c.viewport, c.sheetWidth, c.dir);
  const effectiveWidth = Math.min(c.sheetWidth ?? 320, Math.max(200, c.viewport.width - 32));
  const minLeft = (c.viewport.offsetLeft ?? 0) + 16;
  const maxRight = (c.viewport.offsetLeft ?? 0) + c.viewport.width - 16;
  assert.ok(pos.left >= minLeft, `${c.name}: left ${pos.left} < ${minLeft}`);
  assert.ok(
    pos.left + effectiveWidth <= maxRight + 1,
    `${c.name}: right edge ${pos.left + effectiveWidth} exceeds ${maxRight}`,
  );
  assert.ok(pos.bottom >= 16, `${c.name}: bottom ${pos.bottom} < 16`);
  assert.ok(pos.maxHeight >= 160, `${c.name}: maxHeight ${pos.maxHeight} < 160`);
  assert.ok(
    pos.maxHeight <= c.viewport.height - 32,
    `${c.name}: maxHeight ${pos.maxHeight} exceeds viewport height`,
  );
}

// T982: Popover API fallback detection, CSS display rules, Escape & outside-tap closure
assert.equal(supportsPopoverApi({ showPopover() {}, hidePopover() {} }), true);
assert.equal(supportsPopoverApi({ showPopover() {} }), false);
assert.equal(supportsPopoverApi({}), false);

const chatCss = readProductionChatCssBundle();
assert.match(chatCss, /data-popover-fallback="true"/, "chat.css must style popover fallback state");
assert.match(chatCss, /data-open="true"/, "chat.css must style data-open fallback state");

const mobileUiTs = readFileSync("src/page/mobile-ui.ts", "utf8");
assert.match(mobileUiTs, /event\.key === "Escape"/, "mobile-ui.ts must close fallback sheet on Escape");
assert.match(mobileUiTs, /!sheet\.contains\(target\)/, "mobile-ui.ts must close fallback sheet on outside tap");

// T983: interactive-widget=resizes-content & visualViewport reconciliation
const indexHtml = readFileSync("index.html", "utf8");
assert.match(indexHtml, /interactive-widget=resizes-content/, "index.html must declare interactive-widget=resizes-content");

const androidResized = computeViewportKeyboardState({
  innerWidth: 412, innerHeight: 380, visualWidth: 412, visualHeight: 380, visualScale: 1, promptFocused: true,
});
assert.equal(androidResized.appHeightPx, 380);
assert.equal(androidResized.keyboardOpen, true);
assert.equal(androidResized.isPinchZoomed, false);

const iosSafariKb = computeViewportKeyboardState({
  innerWidth: 375, innerHeight: 667, visualWidth: 375, visualHeight: 300, visualScale: 1, promptFocused: true,
});
assert.equal(iosSafariKb.appHeightPx, 300);
assert.equal(iosSafariKb.keyboardOpen, true);

const pinchZoomed = computeViewportKeyboardState({
  innerWidth: 375, innerHeight: 667, visualWidth: 250, visualHeight: 320, visualScale: 1.5, promptFocused: false,
});
assert.equal(pinchZoomed.isPinchZoomed, true);
assert.equal(pinchZoomed.appHeightPx, 667);
assert.equal(pinchZoomed.keyboardOpen, false);

const desktopState = computeViewportKeyboardState({
  innerWidth: 1280, innerHeight: 800, visualWidth: 1280, visualHeight: 800, visualScale: 1, promptFocused: true,
});
assert.equal(desktopState.keyboardOpen, false);

// T984: Japanese IME composition Enter guard (isComposing / keyCode 229 / Process / compositionstart)
assert.equal(shouldSubmitOnPromptKeydown({ key: "Enter", ctrlKey: true, metaKey: false, isComposing: true, keyCode: 13 }, false), false);
assert.equal(shouldSubmitOnPromptKeydown({ key: "Enter", ctrlKey: false, metaKey: true, isComposing: false, keyCode: 229 }, false), false);
assert.equal(shouldSubmitOnPromptKeydown({ key: "Process", ctrlKey: true, metaKey: false, isComposing: false, keyCode: 229 }, false), false);
assert.equal(shouldSubmitOnPromptKeydown({ key: "Enter", ctrlKey: false, metaKey: true, isComposing: false, keyCode: 13 }, true), false);
assert.equal(shouldSubmitOnPromptKeydown({ key: "Enter", ctrlKey: false, metaKey: false, isComposing: false, keyCode: 13 }, false), false);
assert.equal(shouldSubmitOnPromptKeydown({ key: "Enter", ctrlKey: true, metaKey: false, isComposing: false, keyCode: 13 }, false), true);
assert.equal(shouldSubmitOnPromptKeydown({ key: "Enter", ctrlKey: false, metaKey: true, isComposing: false, keyCode: 13 }, false), true);

const composerTs = readFileSync("src/page/composer.ts", "utf8");
assert.match(composerTs, /shouldSubmitOnPromptKeydown/, "composer.ts must use shouldSubmitOnPromptKeydown");
assert.match(composerTs, /compositionstart/, "composer.ts must track compositionstart");
assert.match(composerTs, /compositionend/, "composer.ts must track compositionend");

// T985: Landscape compact layout (667x375 & 568x320) without false keyboard-open
const landscapeIdleSE = computeViewportKeyboardState({
  innerWidth: 667, innerHeight: 375, visualWidth: 667, visualHeight: 375, visualScale: 1, promptFocused: false,
});
assert.equal(landscapeIdleSE.landscapeCompact, true);
assert.equal(landscapeIdleSE.keyboardOpen, false);

const landscapeIdleNarrow = computeViewportKeyboardState({
  innerWidth: 568, innerHeight: 320, visualWidth: 568, visualHeight: 320, visualScale: 1, promptFocused: false,
});
assert.equal(landscapeIdleNarrow.landscapeCompact, true);
assert.equal(landscapeIdleNarrow.keyboardOpen, false);

const landscapeTyping = computeViewportKeyboardState({
  innerWidth: 667, innerHeight: 220, visualWidth: 667, visualHeight: 220, visualScale: 1, promptFocused: true,
});
assert.equal(landscapeTyping.landscapeCompact, true);
assert.equal(landscapeTyping.keyboardOpen, true);

assert.match(chatCss, /body\.landscape-compact/, "chat.css must define body.landscape-compact rules");
assert.match(chatCss, /orientation:\s*landscape/, "chat.css must include landscape media query");

// T986: Drawer/sheet background scroll lock & swipe-to-dismiss
assert.equal(shouldSwipeDismiss(90, 12, "right"), true);
assert.equal(shouldSwipeDismiss(40, 5, "right"), false);
assert.equal(shouldSwipeDismiss(80, 75, "right"), false);
assert.equal(shouldSwipeDismiss(-90, 0, "right"), false);
assert.equal(shouldSwipeDismiss(10, 96, "down"), true);
assert.equal(shouldSwipeDismiss(5, 40, "down"), false);
assert.equal(shouldSwipeDismiss(70, 80, "down"), false);
assert.equal(shouldSwipeDismiss(0, -90, "down"), false);

assert.match(chatCss, /\.history-drawer[\s\S]*?overscroll-behavior:\s*contain/, "chat.css .history-drawer must contain overscroll");
assert.match(chatCss, /body\.drawer-scroll-lock\s+#chat/, "chat.css must lock #chat scroll when drawer is open");
const historyDrawerTsx = readFileSync("src/page/components/HistoryDrawer.tsx", "utf8");
assert.match(historyDrawerTsx, /drawer-scroll-lock/, "HistoryDrawer.tsx must toggle drawer-scroll-lock");
assert.match(historyDrawerTsx, /shouldSwipeDismiss/, "HistoryDrawer.tsx must support swipe-right dismiss");

console.log(`mobile-ui-check: ok (${cases.length} attach-sheet clamp cases + popover fallback + viewport/landscape + IME + drawer swipe/scroll-lock verified)`);
