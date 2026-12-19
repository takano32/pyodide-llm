// tests/contracts/ui-a11y-check.ts (T893.1.2, T893.2):
// Verifies ARIA attributes, aria-live regions, keyboard navigation & focus restoration
// in ModelPicker / index.html, and OPFS storage management UI hooks.
import { readCssBundle, readProductionChatCssBundle } from "../lib/read-css.ts";
import assert from "node:assert/strict";
import fs from "node:fs";
import { fileURLToPath } from "node:url";

const read = (rel: string) => fs.readFileSync(fileURLToPath(new URL(`../../${rel}`, import.meta.url)), "utf8");

// 1. index.html live regions, landmarks, and OPFS management elements
const html = read("index.html");
assert.match(html, /<main id="chat"[^>]*aria-live="polite"/, "#chat must have aria-live=\"polite\"");
assert.match(html, /<div id="status"[^>]*role="status"[^>]*aria-live="polite"/, "#status must have role=\"status\" and aria-live=\"polite\"");
assert.match(html, /<form id="composer"[^>]*aria-label=/, "#composer must have an aria-label");
assert.match(html, /<textarea id="prompt"[^>]*aria-label="Prompt"/, "#prompt must have aria-label=\"Prompt\"");
assert.match(html, /<span id="image-name"[^>]*aria-live="polite"/, "#image-name must have aria-live=\"polite\"");
assert.match(html, /id="kept-total"/, "index.html must include #kept-total");
assert.match(html, /id="kept-clear-all"/, "index.html must include #kept-clear-all");
assert.match(html, /<div id="storage-banner"[^>]*role="alert"/, "index.html must include #storage-banner with role=\"alert\"");

// 2. ModelPicker keyboard navigation, ARIA combobox/dialog/listbox, and focus restore
const picker = read("src/page/components/ModelPicker.tsx");
const card = read("src/page/components/ModelCard.tsx");
const filters = read("src/page/components/ModelPickerFilters.tsx");

for (const attr of [
  'aria-haspopup="dialog"',
  'aria-expanded={open}',
  'role="dialog"',
  'aria-modal="true"',
  'aria-labelledby="picker-title"',
  'role="combobox"',
  'aria-activedescendant={activeOptionId}',
  'role="status" aria-live="polite"',
  "previousFocusRef",
]) {
  assert.ok(picker.includes(attr), `ModelPicker.tsx must include ${attr}`);
}
for (const key of ['"ArrowDown"', '"ArrowUp"', '"ArrowLeft"', '"ArrowRight"', '"Home"', '"End"', '"Escape"', '"Tab"', '"Enter"']) {
  assert.ok(picker.includes(key), `ModelPicker.tsx must handle ${key} keyboard navigation`);
}
assert.ok(card.includes('role="listbox"') && card.includes('role="option"') && card.includes("aria-selected"), "ModelCard.tsx must use listbox/option/aria-selected");
assert.ok(filters.includes("aria-pressed"), "ModelPickerFilters.tsx must expose aria-pressed on filter chips");

// 3. OPFS storage UI wiring in list.ts
const listSrc = read("src/page/list.ts");
assert.ok(listSrc.includes("clearAllKept"), "list.ts must export clearAllKept");
assert.ok(listSrc.includes("updateStorageBanner"), "list.ts must export updateStorageBanner");
assert.ok(listSrc.includes("navigator.storage?.estimate"), "list.ts must query navigator.storage.estimate");


// 4. T927.3.2: 3-page landmarks (/benchmark/, /decide/), focus-visible rings, and shortcuts dialog
const benchHtml = read("benchmark/index.html");
assert.match(benchHtml, /<header>/, "benchmark/index.html must include <header>");
assert.match(benchHtml, /<main[^>]*aria-label=/, "benchmark/index.html <main> must have aria-label");

const decideHtml = read("decide/index.html");
assert.match(decideHtml, /<header>/, "decide/index.html must include <header>");
assert.match(decideHtml, /<nav[^>]*aria-label=/, "decide/index.html <nav> must have aria-label");
assert.match(decideHtml, /<main id="decide-root"[^>]*aria-label=/, "decide/index.html <main> must have aria-label");

const shortcutsSrc = read("src/page/shortcuts.ts");
for (const token of ['role", "dialog"', 'aria-modal", "true"', 'aria-labelledby", "shortcuts-title"', "previousFocus", '"Escape"', '"Tab"']) {
  assert.ok(shortcutsSrc.includes(token), `shortcuts.ts must include ${token}`);
}
assert.ok(readProductionChatCssBundle().includes(":focus-visible"), "production chat CSS bundle must define :focus-visible styling");
for (const cssRel of ["src/styles/benchmark.css", "src/styles/decide.css"]) {
  assert.ok(readCssBundle(cssRel).includes(":focus-visible"), `${cssRel} must define :focus-visible styling`);
}


// 5. T1461: WCAG 2.1 AA contrast ratio audit (>= 4.5:1) for light & dark themes in tokens.css
function relativeLuminance(hex: string): number {
  const clean = hex.replace("#", "");
  const rgb = [0, 2, 4].map((i) => Number.parseInt(clean.slice(i, i + 2), 16) / 255);
  const lin = rgb.map((c) => (c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4));
  return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2];
}
function contrastRatio(fg: string, bg: string): number {
  const l1 = relativeLuminance(fg);
  const l2 = relativeLuminance(bg);
  return (Math.max(l1, l2) + 0.05) / (Math.min(l1, l2) + 0.05);
}
function parseTokens(cssBlock: string): Record<string, string> {
  const out: Record<string, string> = {};
  for (const m of cssBlock.matchAll(/--([a-z0-9-]+):\s*(#[0-9a-fA-F]{6})\s*;/g)) {
    out[m[1]] = m[2];
  }
  return out;
}

const tokensCss = read("src/styles/tokens.css");
const darkIdx = tokensCss.indexOf("prefers-color-scheme: dark");
assert.ok(darkIdx > 0, "tokens.css must define dark theme block");
const lightTokens = parseTokens(tokensCss.slice(0, darkIdx));
const darkTokens = parseTokens(tokensCss.slice(darkIdx));

const contrastPairs: Array<[string, string]> = [
  ["text", "bg"],
  ["text", "panel"],
  ["muted", "bg"],
  ["muted", "panel"],
  ["accent", "bg"],
  ["accent", "panel"],
  ["accent-text", "accent"],
  ["bad", "bg"],
  ["bad", "panel"],
  ["ok", "bg"],
  ["ok", "panel"],
  ["warn", "bg"],
  ["warn", "panel"],
  ["err", "bg"],
  ["picker-warn-text", "panel"],
];
for (const [themeName, tokens] of [["light", lightTokens], ["dark", darkTokens]] as const) {
  for (const [fg, bg] of contrastPairs) {
    assert.ok(tokens[fg] && tokens[bg], `tokens.css (${themeName}) missing --${fg} or --${bg}`);
    const ratio = contrastRatio(tokens[fg], tokens[bg]);
    assert.ok(
      ratio >= 4.5,
      `WCAG 2.1 AA contrast failure in ${themeName} theme: --${fg} (${tokens[fg]}) on --${bg} (${tokens[bg]}) = ${ratio.toFixed(2)}:1 (< 4.5:1)`,
    );
  }
}

// HistoryDrawer Escape key dismissal + focus restoration + modal.css focus-visible
const historyDrawerSrc = read("src/page/components/HistoryDrawer.tsx");
assert.ok(historyDrawerSrc.includes('"Escape"'), "HistoryDrawer.tsx must support Escape key dismissal");
assert.ok(historyDrawerSrc.includes("toggleRef.current?.focus()"), "HistoryDrawer.tsx must restore focus to toggle button on close");
assert.ok(readCssBundle("src/styles/picker.css").includes(":focus-visible"), "picker.css bundle must define :focus-visible styling");


// 6. T1462: Streaming #chat and #status aria-live / aria-busy optimization (prevent per-token SR flooding)
assert.match(html, /<main id="chat"[^>]*aria-busy="false"/, "#chat must initialize aria-busy=\"false\"");
assert.match(html, /<div id="status"[^>]*aria-busy="false"/, "#status must initialize aria-busy=\"false\"");
const drawSrc = read("src/page/draw.ts");
assert.ok(drawSrc.includes('chat.setAttribute("aria-busy", busyAttr)'), "draw.ts must toggle aria-busy on #chat during streaming");
assert.ok(drawSrc.includes('status.setAttribute("aria-busy", busyAttr)'), "draw.ts must toggle aria-busy on #status during streaming");
assert.ok(drawSrc.includes("if (statusText.textContent !== line) statusText.textContent = line;"), "draw.ts must deduplicate unchanged #status-text writes");

console.log("ui-a11y-check: ok (ARIA roles, aria-live regions, keyboard nav, focus restore, and OPFS storage UI verified)");
