// Contract test for T936.3.3: context usage meter threshold (85%), compression toast, and DOM hooks.
import { readProductionChatCssBundle } from "../lib/read-css.ts";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import {
  CONTEXT_WARN_RATIO,
  computeContextMeterState,
  formatCompressionToast,
} from "../../src/page/context-meter.ts";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");

assert.equal(CONTEXT_WARN_RATIO, 0.85);

// 1. Below 85% -> normal state
const ok = computeContextMeterState(1000, 4096);
assert.equal(ok.warning, false);
assert.equal(ok.percent, 24);
assert.ok(ok.label.includes("1,000"));
assert.ok(ok.label.includes("4,096"));

// 2. At or above 85% -> warning state with automatic compression tooltip
const warn = computeContextMeterState(3500, 4096);
assert.equal(warn.warning, true);
assert.ok(warn.percent >= 85);
assert.ok(warn.tooltip.includes("85%"));
assert.ok(warn.tooltip.includes("Attention Sink"));

// 3. Compression toast message
const toast = formatCompressionToast(512);
assert.ok(toast.includes("512"));
assert.ok(toast.toLowerCase().includes("compressed"));

// 4. DOM hooks in index.html & CSS warning class in chat.css
const html = fs.readFileSync(path.join(ROOT, "index.html"), "utf8");
for (const id of ["context-meter", "context-meter-bar", "context-meter-label", "context-toast"]) {
  assert.ok(html.includes(`id="${id}"`), `index.html must include #${id}`);
}
const css = readProductionChatCssBundle();
assert.ok(css.includes(".ctx-warn"), "chat.css must style .ctx-warn");

console.log("context-meter-check: ok");
