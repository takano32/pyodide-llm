// tests/contracts/ui-a11y-check.ts (T893.1.2, T893.2):
// Verifies ARIA attributes, aria-live regions, keyboard navigation & focus restoration
// in ModelPicker / index.html, and OPFS storage management UI hooks.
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

console.log("ui-a11y-check: ok (ARIA roles, aria-live regions, keyboard nav, focus restore, and OPFS storage UI verified)");
