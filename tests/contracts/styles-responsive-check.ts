// tests/contracts/styles-responsive-check.ts (T952):
// Verifies src/styles/ modular split, shared light/dark WCAG AA tokens,
// Biome CSS lint wiring, mobile overflow CSS guards, and Playwright mobile CI wiring.
import { readProductionChatCssBundle } from "../lib/read-css.ts";
import assert from "node:assert/strict";
import fs from "node:fs";
import { fileURLToPath } from "node:url";

const root = new URL("../../", import.meta.url);
const read = (rel: string): string => fs.readFileSync(fileURLToPath(new URL(rel, root)), "utf8");

// 1. T952.1: Modular split of picker.css + shared tokens.css
const pickerBarrel = read("src/styles/picker.css");
for (const imp of [
  './tokens.css',
  './picker/modal.css',
  './picker/filters.css',
  './picker/cards.css',
  './picker/detail.css',
]) {
  assert.ok(pickerBarrel.includes(imp), `src/styles/picker.css must @import ${imp}`);
}
assert.ok(pickerBarrel.trim().split("\n").length <= 12, "src/styles/picker.css must stay a thin @import barrel");

for (const partial of [
  "src/styles/picker/modal.css",
  "src/styles/picker/filters.css",
  "src/styles/picker/cards.css",
  "src/styles/picker/detail.css",
]) {
  const lines = read(partial).trim().split("\n").length;
  assert.ok(lines > 20 && lines <= 350, `${partial} should be modular (20..350 lines), got ${lines}`);
}

// 1b. T987 / T3163.1.2: Modular production split of chat-critical.css + deferred panels.css into src/styles/chat/*.css partials
const chatCriticalBarrel = read("src/styles/chat-critical.css");
for (const imp of [
  "./tokens.css",
  "./chat/base.css",
  "./chat/messages.css",
  "./chat/composer.css",
  "./chat/mobile.css",
]) {
  assert.ok(chatCriticalBarrel.includes(imp), `src/styles/chat-critical.css must @import ${imp}`);
}
assert.ok(chatCriticalBarrel.trim().split("\n").length <= 12, "src/styles/chat-critical.css must stay a thin @import barrel");
const deferredPanelsCss = read("src/styles/chat/panels.css");
for (const imp of ["./overlays.css", "./drawer.css"]) {
  assert.ok(deferredPanelsCss.includes(imp), `src/styles/chat/panels.css must @import ${imp}`);
}
for (const partial of [
  "src/styles/chat/base.css",
  "src/styles/chat/messages.css",
  "src/styles/chat/composer.css",
  "src/styles/chat/drawer.css",
  "src/styles/chat/overlays.css",
  "src/styles/chat/panels.css",
  "src/styles/chat/mobile.css",
]) {
  const lines = read(partial).trim().split("\n").length;
  assert.ok(lines >= 20 && lines <= 550, `${partial} should be modular (20..550 lines), got ${lines}`);
}

for (const entryCss of ["src/styles/chat-critical.css", "src/styles/benchmark.css", "src/styles/decide.css"]) {
  assert.match(read(entryCss), /@import\s+["']\.\/tokens\.css["'];/, `${entryCss} must @import ./tokens.css`);
}

// 2. T952.2.1: Biome CSS lint enabled for src/styles/**/*.css
const biome = JSON.parse(read("biome.json")) as {
  files: { includes: string[] };
  linter: { rules: { correctness: Record<string, string>; suspicious: Record<string, string> } };
};
assert.ok(biome.files.includes.includes("src/styles/**/*.css"), "biome.json must include src/styles/**/*.css");
for (const rule of ["noUnknownProperty", "noUnknownUnit", "noInvalidPositionAtImportRule"]) {
  assert.equal(biome.linter.rules.correctness[rule], "error", `biome.json must enable correctness.${rule}`);
}
for (const rule of ["noDuplicateProperties", "noDuplicateAtImportRules", "noEmptyBlock"]) {
  assert.equal(biome.linter.rules.suspicious[rule], "error", `biome.json must enable suspicious.${rule}`);
}

// 3. T952.2.3: WCAG 2.1 AA contrast ratio verification (>= 4.5:1) for light & dark tokens
const tokensCss = read("src/styles/tokens.css");
const darkIdx = tokensCss.indexOf("prefers-color-scheme: dark");
assert.ok(darkIdx > 0, "tokens.css must define @media (prefers-color-scheme: dark)");
const lightBlock = tokensCss.slice(0, darkIdx);
const darkBlock = tokensCss.slice(darkIdx);

function parseHexTokens(block: string): Record<string, string> {
  const out: Record<string, string> = {};
  for (const m of block.matchAll(/(--[\w-]+)\s*:\s*(#[0-9a-fA-F]{6})\s*;/g)) {
    out[m[1]] = m[2].toLowerCase();
  }
  return out;
}

function relativeLuminance(hex: string): number {
  const r = parseInt(hex.slice(1, 3), 16) / 255;
  const g = parseInt(hex.slice(3, 5), 16) / 255;
  const b = parseInt(hex.slice(5, 7), 16) / 255;
  const lin = (c: number) => (c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4);
  return 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b);
}

function contrastRatio(fg: string, bg: string): number {
  const l1 = relativeLuminance(fg);
  const l2 = relativeLuminance(bg);
  const [hi, lo] = l1 >= l2 ? [l1, l2] : [l2, l1];
  return (hi + 0.05) / (lo + 0.05);
}

const lightTokens = parseHexTokens(lightBlock);
const darkTokens = parseHexTokens(darkBlock);

const pairs: ReadonlyArray<[string, string, number]> = [
  ["--text", "--bg", 4.5],
  ["--text", "--panel", 4.5],
  ["--muted", "--bg", 4.5],
  ["--muted", "--panel", 4.5],
  ["--accent", "--bg", 4.5],
  ["--bad", "--bg", 4.5],
  ["--ok", "--bg", 4.5],
  ["--warn", "--bg", 4.5],
  ["--err", "--bg", 4.5],
  ["--picker-warn-text", "--bg", 4.5],
  ["--accent-text", "--picker-accent-fill", 4.5],
];

for (const [themeName, tokens] of [
  ["light", lightTokens],
  ["dark", darkTokens],
] as const) {
  for (const [fgKey, bgKey, minRatio] of pairs) {
    const fg = tokens[fgKey];
    const bg = tokens[bgKey];
    assert.ok(fg && bg, `${themeName} theme missing token ${fgKey} or ${bgKey}`);
    const ratio = contrastRatio(fg, bg);
    assert.ok(
      ratio >= minRatio,
      `${themeName} contrast ${fgKey} (${fg}) on ${bgKey} (${bg}) is ${ratio.toFixed(2)}:1, expected >= ${minRatio}:1`,
    );
  }
}

// 4. T952.3: Mobile overflow CSS guards & Playwright E2E + CI wiring
const decideCss = read("src/styles/decide.css");
assert.match(decideCss, /box-sizing:\s*border-box/, "decide.css must set box-sizing: border-box");
assert.match(decideCss, /max-width:\s*100%/, "decide.css form controls must cap max-width: 100%");
assert.match(decideCss, /@media\s*\(max-width:\s*480px\)/, "decide.css must tighten .opt-row on mobile widths");

const benchmarkCss = read("src/styles/benchmark.css");
assert.match(benchmarkCss, /box-sizing:\s*border-box/, "benchmark.css must set box-sizing: border-box");
assert.match(benchmarkCss, /\.out\s*\{[^}]*overflow-x:\s*auto/, "benchmark.css .out must scroll horizontally internally");

const mobileTest = read("tests/browser/mobile-overflow.ts");
assert.match(mobileTest, /375/, "mobile-overflow.ts must verify 375px mobile width");
assert.match(mobileTest, /390/, "mobile-overflow.ts must verify 390px mobile width");
assert.match(mobileTest, /scrollWidth\s*<=\s*.*clientWidth|scrollWidth\s*>\s*.*clientWidth/, "mobile-overflow.ts must check scrollWidth vs clientWidth");
assert.match(mobileTest, /prefers-color-scheme|colorScheme/, "mobile-overflow.ts must verify light & dark themes");

const browsersYml = read(".github/workflows/browsers.yml");
const testsYml = read(".github/workflows/tests.yml");
assert.ok(
  browsersYml.includes("tests/browser/mobile-overflow.ts") || testsYml.includes("tests/browser/mobile-overflow.ts"),
  "tests/browser/mobile-overflow.ts must be wired into browser CI workflow",
);

// 5. T978.4.1: iPhone SE (375x667 idle & 375x300 keyboard-open) layout guards
const chatCss = readProductionChatCssBundle();
assert.match(chatCss, /@media\s*\(max-width:\s*640px\)/, "chat.css must define mobile <= 640px layout rules");
assert.match(chatCss, /\.github-corner,\s*\n?\s*\.ribbon\s*\{[^}]*display:\s*none/, "chat.css must hide GitHub corner/ribbon on mobile");
assert.match(chatCss, /#attach-open\b/, "chat.css must style unified #attach-open button");
assert.match(chatCss, /body\.keyboard-open\b/, "chat.css must define keyboard-open compact mode");
assert.match(chatCss, /env\(safe-area-inset-top(?:\s*,\s*0px)?\)/, "chat.css must respect env(safe-area-inset-top)");
assert.match(chatCss, /env\(safe-area-inset-bottom(?:\s*,\s*0px)?\)/, "chat.css must respect env(safe-area-inset-bottom)");

const indexHtml = read("index.html");
assert.match(indexHtml, /viewport-fit=cover/, "index.html viewport meta must include viewport-fit=cover");
assert.match(indexHtml, /id="attach-open"/, "index.html must include unified #attach-open button");
assert.match(indexHtml, /id="attach-sheet"/, "index.html must include #attach-sheet popover");

assert.match(mobileTest, /667/, "mobile-overflow.ts must verify iPhone SE 375x667 idle layout");
assert.match(mobileTest, /300/, "mobile-overflow.ts must verify iPhone SE 375x300 keyboard-open layout");
const mobileUiTs = read("src/page/mobile-ui.ts");
assert.match(mobileUiTs, /attributeFilter:\s*\["hidden",\s*"aria-pressed"\]/, "mobile-ui.ts MutationObserver must filter attributes to avoid self-trigger loops");


// T980: verify mobile-ui.ts re-entrancy guard, change-check, and Playwright idle gate
assert.ok(
  mobileUiTs.includes("if (el.dataset.hasItems !== next)") && mobileUiTs.includes("if (syncing) return;"),
  "src/page/mobile-ui.ts must guard data-has-items mutations and observer re-entrancy",
);
const mobileOverflowTs = read("tests/browser/mobile-overflow.ts");
assert.ok(
  mobileOverflowTs.includes("runaway MutationObserver loop detected") && mobileOverflowTs.includes("rafCount >= 4"),
  "tests/browser/mobile-overflow.ts must verify MutationObserver idle bounds and main-thread responsiveness (T980)",
);

// T2084: chat.css mobile 1rem prompt anti-zoom, high-contrast, reduced-motion, and narrow-width overflow guards
assert.match(chatCss, /@media\s*\(max-width:\s*640px\)[\s\S]*?#prompt\s*\{[^}]*font-size:\s*1rem;/, "chat.css mobile #prompt must use 1rem font-size to prevent iOS Safari zoom");
assert.match(chatCss, /@media\s*\(prefers-contrast:\s*more\)/, "chat.css must define prefers-contrast: more rules");
assert.match(chatCss, /@media\s*\(prefers-reduced-motion:\s*reduce\)/, "chat.css must define prefers-reduced-motion: reduce rules");
assert.match(chatCss, /header,\s+footer,\s+#composer\s*\{[^}]*max-width:\s*100%;/, "chat.css must cap header/footer/#composer max-width: 100%");

console.log(
  `styles-responsive-check: ok (5 picker partials, ${pairs.length * 2} WCAG AA light/dark contrast pairs, Biome CSS lint, mobile overflow CI wired)`,
);
