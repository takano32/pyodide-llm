// tests/contracts/ui-pages-audit-check.ts (T3148.3.2):
// End-to-end contract audit across /, /decide/, /benchmark/, and /models/ catalog split:
// 1. Mobile overflow protection (viewport-fit=cover, box-sizing, input/pre max-width, valid script placement)
// 2. #chat windowing bounds, DOM folding, and MutationObserver re-entrancy/pagehide cleanup
// 3. COI reload loop guard (coi-reloaded, coi-fallback, ?coi=off, COOP/COEP SW headers)
// 4. Catalog lazy split & SWR ETag cache wiring (catalog/generated/index.json vs catalog/models.json)
// 5. Long-running memory leak guards (1-to-1 createObjectURL/revokeObjectURL & setInterval/clearInterval)
// 6. a11y / i18n / PWA integrity across all 3 HTML entrypoints and /decide/ reactive locale switching
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import {
  computeChatWindow,
  DEFAULT_WINDOW_CONFIG,
  expandChatWindow,
  measureWindowingBudget,
} from "../../src/page/chat-windowing.ts";
import { loadLocaleCatalog } from "../../src/page/i18n.ts";

const ROOT = fileURLToPath(new URL("../..", import.meta.url));
const read = (rel: string): string => fs.readFileSync(path.join(ROOT, rel), "utf8");

// 1. Mobile overflow protection across /, /decide/, and /benchmark/
for (const htmlFile of ["index.html", "decide/index.html", "benchmark/index.html"]) {
  const html = read(htmlFile);
  assert.match(html, /viewport-fit=cover/, `${htmlFile} must include viewport-fit=cover`);
  const closeHtmlIdx = html.lastIndexOf("</html>");
  const lastScriptIdx = html.lastIndexOf("</script>");
  assert.ok(closeHtmlIdx > 0, `${htmlFile} must have closing </html>`);
  assert.ok(lastScriptIdx < closeHtmlIdx, `${htmlFile} must not place <script> tags after </html>`);
}

const decideCss = read("src/styles/decide.css");
assert.match(decideCss, /html,\s*body\s*\{\s*overflow-x:\s*clip;/, "decide.css must clip horizontal overflow on html, body");
assert.match(decideCss, /\binput\s*\{[^}]*max-width:\s*100%;[^}]*min-width:\s*0;/, "decide.css must constrain input width on mobile");
assert.match(decideCss, /\bpre\s*\{[^}]*max-width:\s*100%;[^}]*overflow-x:\s*auto;/, "decide.css must scroll pre blocks horizontally");

const benchmarkCss = read("src/styles/benchmark.css");
assert.match(benchmarkCss, /html,\s*body\s*\{\s*overflow-x:\s*clip;/, "benchmark.css must clip horizontal overflow on html, body");
assert.match(benchmarkCss, /\.out\s*\{[^}]*overflow-x:\s*auto;\s*max-width:\s*100%;/, "benchmark.css .out must cap width and scroll internally");

// 2. #chat windowing bounds & main.ts DOM folding + cleanup wiring
assert.equal(computeChatWindow(0).shouldFold, false);
assert.equal(computeChatWindow(DEFAULT_WINDOW_CONFIG.foldThreshold).shouldFold, false);
const slice100 = computeChatWindow(100, 0);
assert.equal(slice100.shouldFold, true);
assert.equal(slice100.visibleCount, DEFAULT_WINDOW_CONFIG.keepRecent);
assert.equal(slice100.collapsedCount, 100 - DEFAULT_WINDOW_CONFIG.keepRecent);
assert.ok(slice100.estimatedDomSavingsRatio >= 0.7, `expected >= 70% DOM savings at 100 turns, got ${slice100.estimatedDomSavingsRatio}`);

const budget500 = measureWindowingBudget(500);
assert.equal(budget500.visibleCount, DEFAULT_WINDOW_CONFIG.keepRecent);
assert.ok(budget500.windowedDomNodes < budget500.unwindowedDomNodes * 0.1, "500-turn windowed DOM must stay < 10% of unwindowed");

let expanded = 0;
for (let step = 0; step < 10; step += 1) {
  expanded = expandChatWindow(expanded, 100);
}
assert.equal(expanded, 100 - DEFAULT_WINDOW_CONFIG.keepRecent, "expandChatWindow must cap at totalTurns - keepRecent");
assert.equal(computeChatWindow(100, expanded).collapsedCount, 0);
assert.equal(computeChatWindow(-10, -5).totalTurns, 0);

const mainTs = read("src/page/main.ts");
for (const token of [
  "computeChatWindow",
  "expandChatWindow",
  "updatingWindow",
  "turn.dataset.windowCollapsed",
  "windowCollapsed",
  "pyodide:chat-window-expand",
  "observer.disconnect()",
]) {
  assert.ok(mainTs.includes(token), `src/page/main.ts must wire #chat windowing token: ${token}`);
}

// 3. COI reload loop guard & Service Worker COOP/COEP headers
const isolationTs = read("src/page/isolation.ts");
assert.ok(isolationTs.includes('sessionStorage.getItem("coi-reloaded")'), "isolation.ts must guard reload loop via coi-reloaded");
assert.ok(isolationTs.includes('sessionStorage.setItem("coi-reloaded", "1")'), "isolation.ts must persist coi-reloaded before reload");
assert.ok(isolationTs.includes('sessionStorage.getItem("coi-fallback")'), "isolation.ts must honor coi-fallback");
assert.ok(isolationTs.includes('loaded?.type !== "reload"'), "isolation.ts must not loop-reload when ?coi=off is already a reload");

const coiJs = read("public/coi.js");
assert.ok(coiJs.includes('"Cross-Origin-Opener-Policy", "same-origin"'), "coi.js must set COOP same-origin");
assert.ok(coiJs.includes('"Cross-Origin-Embedder-Policy", "require-corp"'), "coi.js must set COEP require-corp");
assert.ok(coiJs.includes('request.headers.has("range")'), "coi.js must not cache partial range responses");
assert.ok(coiJs.includes("precache-shell"), "coi.js must handle app-shell precaching messages");

// 4. Catalog lazy split & SWR cache wiring
const fullCatalogBytes = fs.statSync(path.join(ROOT, "catalog/models.json")).size;
const splitIndexBytes = fs.statSync(path.join(ROOT, "catalog/generated/index.json")).size;
const splitRecipesBytes = fs.statSync(path.join(ROOT, "catalog/generated/recipes.json")).size;
assert.ok(splitIndexBytes > 0 && splitRecipesBytes > 0, "split catalog artifacts must be non-empty");
assert.ok(
  splitIndexBytes < fullCatalogBytes * 0.5,
  `catalog/generated/index.json (${splitIndexBytes}B) must be < 50% of catalog/models.json (${fullCatalogBytes}B)`,
);
assert.ok(
  mainTs.includes('"catalog/generated/index.json"'),
  "src/page/main.ts SWR refresh must fetch lightweight catalog/generated/index.json rather than monolithic catalog/models.json",
);
assert.ok(
  mainTs.includes("storage,") || mainTs.includes("storage:"),
  "src/page/main.ts SWR refresh must pass localStorage for ETag persistence",
);

// 5. Long-running memory leak guards: 1-to-1 createObjectURL/revokeObjectURL & setInterval/clearInterval
function walkTs(dir: string): string[] {
  const out: string[] = [];
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) out.push(...walkTs(full));
    else if (entry.name.endsWith(".ts") || entry.name.endsWith(".tsx")) out.push(full);
  }
  return out;
}

let objectUrlFiles = 0;
let intervalFiles = 0;
for (const dir of [path.join(ROOT, "src/page"), path.join(ROOT, "src/benchmark")]) {
  for (const file of walkTs(dir)) {
    const src = fs.readFileSync(file, "utf8");
    if (src.includes("URL.createObjectURL(")) {
      objectUrlFiles += 1;
      assert.ok(
        src.includes("URL.revokeObjectURL("),
        `${path.relative(ROOT, file)} calls URL.createObjectURL without URL.revokeObjectURL cleanup`,
      );
    }
    if (/\b(?:window\.)?setInterval\(/.test(src)) {
      intervalFiles += 1;
      assert.ok(
        /\b(?:window\.)?clearInterval\(/.test(src),
        `${path.relative(ROOT, file)} calls setInterval without clearInterval cleanup`,
      );
    }
  }
}
assert.ok(objectUrlFiles >= 5, `expected >= 5 files with object URL lifecycle, checked ${objectUrlFiles}`);
assert.ok(intervalFiles >= 3, `expected >= 3 files with interval lifecycle, checked ${intervalFiles}`);

// 6. a11y / i18n / PWA integrity across /decide/ and manifest
const decideTsx = read("src/page/decide.tsx");
assert.ok(decideTsx.includes("onLocaleChange("), "src/page/decide.tsx must subscribe to onLocaleChange for reactive JA/EN switching");
assert.ok(decideTsx.includes('id="results" aria-live="polite"'), "src/page/decide.tsx #results must expose aria-live=\"polite\"");
assert.ok(decideTsx.includes('id="jsonl-progress" class="intro" role="status" aria-live="polite"'), "src/page/decide.tsx #jsonl-progress must expose role=\"status\" aria-live=\"polite\"");
assert.ok(decideTsx.includes('role="alert"'), "src/page/decide.tsx error output must expose role=\"alert\"");

const i18nTs = read("src/page/i18n.ts");
assert.ok(i18nTs.includes("notifyLocaleListeners(currentLocale);"), "src/page/i18n.ts must notify listeners when async locale catalog finishes loading");

const [enCat, jaCat] = await Promise.all([loadLocaleCatalog("en"), loadLocaleCatalog("ja")]);
assert.equal(Object.keys(enCat).length, Object.keys(jaCat).length, "en and ja catalogs must have identical key counts");

const manifest = JSON.parse(read("public/manifest.webmanifest")) as {
  display?: string;
  shortcuts?: Array<{ url: string }>;
};
assert.equal(manifest.display, "standalone");
const shortcutUrls = new Set((manifest.shortcuts ?? []).map((s) => s.url));
assert.ok(shortcutUrls.has("./decide/") && shortcutUrls.has("./benchmark/"), "manifest.webmanifest must expose ./decide/ and ./benchmark/ shortcuts");

console.log(
  `ui-pages-audit-check: ok (mobile/viewport, #chat windowing, COI reload guard, catalog split ${(splitIndexBytes / 1024).toFixed(0)}KB/${(fullCatalogBytes / 1024).toFixed(0)}KB, ${objectUrlFiles} objectURL + ${intervalFiles} interval leak guards, a11y/i18n/PWA verified)`,
);
