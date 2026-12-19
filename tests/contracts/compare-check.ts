// Contract test for T933.3.2 & T933.3.3: strict sequential memory release, AbortSignal cancel, and DOM hooks.
import { readProductionChatCssBundle } from "../lib/read-css.ts";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import {
  formatComparisonMarkdown,
  runSequentialComparison,
} from "../../src/page/compare.ts";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");

// 1. Verify Model A is completely released before Model B starts (max resident models == 1)
{
  const timeline: string[] = [];
  let resident = 0;
  let peakResident = 0;

  const snap = await runSequentialComparison({
    prompt: "Compare quantizations",
    modelA: "qwen-q8",
    modelB: "qwen-q4",
    async runModel(id) {
      resident += 1;
      peakResident = Math.max(peakResident, resident);
      timeline.push(`run:${id}`);
      return {
        output: `output from ${id}`,
        metrics: {
          ttftMs: id === "qwen-q8" ? 200 : 140,
          tokPerSec: id === "qwen-q8" ? 40 : 60,
          memoryMb: id === "qwen-q8" ? 500 : 300,
          tokens: 16,
        },
      };
    },
    async releaseModel(id) {
      resident -= 1;
      timeline.push(`release:${id}`);
    },
  });

  assert.equal(peakResident, 1, "At most 1 model may be resident in memory at a time");
  assert.equal(resident, 0, "All models must be released after comparison");
  assert.deepEqual(timeline, ["run:qwen-q8", "release:qwen-q8", "run:qwen-q4", "release:qwen-q4"]);
  assert.equal(snap.a.status, "ok");
  assert.equal(snap.b.status, "ok");
  assert.ok(snap.badge.includes("1.50× tok/s"));
  assert.ok(snap.badge.includes("-60 ms"));

  const md = formatComparisonMarkdown(snap);
  assert.ok(md.includes("## Model Comparison"));
  assert.ok(md.includes("output from qwen-q8"));
  assert.ok(md.includes("output from qwen-q4"));
}

// 2. Mid-run AbortSignal cancellation releases Model A and skips Model B
{
  const controller = new AbortController();
  const timeline: string[] = [];
  const snap = await runSequentialComparison({
    prompt: "Abort mid-way",
    modelA: "mA",
    modelB: "mB",
    signal: controller.signal,
    async runModel(id) {
      timeline.push(`run:${id}`);
      controller.abort();
      return {
        output: "partial",
        metrics: { ttftMs: 100, tokPerSec: 20, memoryMb: 200, tokens: 3 },
      };
    },
    async releaseModel(id) {
      timeline.push(`release:${id}`);
    },
  });
  assert.deepEqual(timeline, ["run:mA", "release:mA"]);
  assert.equal(snap.a.status, "cancelled");
  assert.equal(snap.b.status, "cancelled");
}

// 3. DOM hooks in index.html & 2-pane CSS in chat.css
const html = fs.readFileSync(path.join(ROOT, "index.html"), "utf8");
for (const id of [
  "compare-toggle",
  "compare-panel",
  "compare-badge",
  "compare-pane-a",
  "compare-pane-b",
  "compare-copy-md",
  "compare-cancel",
]) {
  assert.ok(html.includes(`id="${id}"`), `index.html must include #${id}`);
}
const css = readProductionChatCssBundle();
assert.ok(css.includes(".compare-panes"), "chat.css must style .compare-panes");

console.log("compare-check: ok");
