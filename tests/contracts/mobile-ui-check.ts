import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { computeAttachSheetPosition, supportsPopoverApi } from "../../src/page/mobile-ui.ts";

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

const chatCss = readFileSync("src/styles/chat.css", "utf8");
assert.match(chatCss, /data-popover-fallback="true"/, "chat.css must style popover fallback state");
assert.match(chatCss, /data-open="true"/, "chat.css must style data-open fallback state");

const mobileUiTs = readFileSync("src/page/mobile-ui.ts", "utf8");
assert.match(mobileUiTs, /event\.key === "Escape"/, "mobile-ui.ts must close fallback sheet on Escape");
assert.match(mobileUiTs, /!sheet\.contains\(target\)/, "mobile-ui.ts must close fallback sheet on outside tap");

console.log(`mobile-ui-check: ok (${cases.length} attach-sheet clamp cases + popover fallback verified)`);
