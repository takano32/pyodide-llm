// tests/contracts/decide-live-check.ts (T954.3.2): verify /decide/ Worker contract,
// temperature-scaled probability bars, JSONL batch evaluation, CSV/JSON export, and decide.tsx hooks.
import assert from "node:assert/strict";
import fs from "node:fs";
import { fileURLToPath } from "node:url";

import {
  buildDecideWorkerRequest,
  evaluateDecisionLocal,
  evaluateJsonlBatchClient,
  formatBatchCsv,
  formatBatchJson,
} from "../../src/page/decide-runtime.ts";

const defaultQuestions = [
  {
    name: "action",
    type: "choice",
    prompt: "Next action?",
    options: ["Approve refund", "Request details", "Escalate"],
  },
];

// 1. Worker request contract
const req = buildDecideWorkerRequest(
  "req_1",
  "clef-flash-4bit",
  { state: { ticket: "Approve refund after 14 days" }, questions: defaultQuestions },
  { headKind: "joint", temperature: 0.5, enforceSchema: true },
);
assert.equal(req.type, "decide");
assert.equal(req.headKind, "joint");
assert.equal(req.temperature, 0.5);

// 2. Temperature scaling sharpens confidence at lower T and sums to 1.0
const lowT = evaluateDecisionLocal(req.record, { headKind: "joint", temperature: 0.3 });
const highT = evaluateDecisionLocal(req.record, { headKind: "joint", temperature: 1.8 });
assert.equal(lowT.questions[0].topChoice, "Approve refund");
assert.ok(lowT.confidence > highT.confidence, "lower temperature must produce higher confidence");
const sumLow = lowT.questions[0].probabilities.reduce((a, b) => a + b, 0);
assert.ok(Math.abs(sumLow - 1.0) < 1e-5, "probabilities must sum to 1");
assert.ok(lowT.latencyMs >= 0);

// 3. JSONL batch evaluation with malformed lines + progress + CSV/JSON export
const jsonl = [
  JSON.stringify({ state: "Please approve refund", questions: defaultQuestions }),
  "{not valid json",
  JSON.stringify({ state: "Need to request details from user", questions: defaultQuestions }),
].join("\n");

const ticks: [number, number][] = [];
const batch = await evaluateJsonlBatchClient(jsonl, {
  headKind: "pointer",
  temperature: 0.8,
  defaultQuestions,
  onProgress: (done, total) => ticks.push([done, total]),
});
assert.equal(batch.totalLines, 3);
assert.equal(batch.evaluatedCount, 2);
assert.equal(batch.errorCount, 1);
assert.deepEqual(ticks, [[1, 3], [2, 3], [3, 3]]);

const csv = formatBatchCsv(batch);
assert.ok(csv.startsWith("line,question,top_choice,confidence,latency_ms,probabilities_json\n"));
assert.equal(csv.trim().split("\n").length, 3);

const jsonOut = JSON.parse(formatBatchJson(batch));
assert.equal(jsonOut.evaluatedCount, 2);
assert.equal(jsonOut.errorCount, 1);

// 4. decide.tsx exposes all T954 UI controls
const tsx = fs.readFileSync(fileURLToPath(new URL("../../src/page/decide.tsx", import.meta.url)), "utf8");
for (const hook of [
  'id="decide-model-status"',
  'id="decide-head"',
  'id="decide-temperature"',
  'id="decide-confidence"',
  'id="decide-latency"',
  'id="jsonl-file"',
  'id="jsonl-cancel"',
  'id="export-csv"',
  'id="export-json"',
]) {
  assert.ok(tsx.includes(hook), `src/page/decide.tsx missing ${hook}`);
}

console.log("decide-live-check OK");
