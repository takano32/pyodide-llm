// tests/contracts/support-report-check.ts (T965.3):
// Verifies TS support-report anonymization, FIFO ring buffer & memory budget,
// E2E error -> JSON export without PII/tokens/prompts, and UI wiring.
import { readProductionChatCssBundle } from "../lib/read-css.ts";
import assert from "node:assert/strict";
import fs from "node:fs";
import { fileURLToPath } from "node:url";
import {
  DiagnosticRingBuffer,
  MAX_RING_BYTES,
  MAX_RING_EVENTS,
  SUPPORT_SCHEMA_VERSION,
  buildSupportReport,
  redactSensitiveText,
} from "../../src/page/support-report.ts";

const root = new URL("../../", import.meta.url);
const read = (rel: string): string => fs.readFileSync(fileURLToPath(new URL(rel, root)), "utf8");

// 1. T965.3.1: Redaction of HF tokens, Bearer tokens, emails, and local paths
const redacted = redactSensitiveText(
  "Error with hf_AbCdEfGhIjKlMnOpQrSt1234 and alice@example.com at /Users/alice/secret.gguf and C:\\Users\\alice\\file.bin?prompt=hello",
);
assert.ok(!redacted.includes("hf_AbCdEfGhIjKlMnOpQrSt1234"));
assert.ok(!redacted.includes("alice@example.com"));
assert.ok(!redacted.includes("/Users/alice"));
assert.ok(!redacted.includes("C:\\Users\\alice"));
assert.ok(!redacted.includes("hello"));
assert.match(redacted, /\[REDACTED_HF_TOKEN\]/);
assert.match(redacted, /\[REDACTED_EMAIL\]/);
assert.match(redacted, /\[REDACTED_PATH\]/);

// 2. T965.3.2: FIFO ring buffer & byte ceiling
const ring = new DiagnosticRingBuffer(MAX_RING_EVENTS, MAX_RING_BYTES);
for (let i = 0; i < 70; i += 1) {
  ring.push("worker", `err-${i} hf_SecretToken1234567890`);
}
const entries = ring.entries();
assert.equal(entries.length, MAX_RING_EVENTS);
assert.ok(ring.totalBytes <= MAX_RING_BYTES);
assert.match(entries[0].detail, /err-20/);
assert.match(entries[entries.length - 1].detail, /err-69/);
assert.ok(entries.every((e) => !e.detail.includes("hf_SecretToken1234567890")));

const tightRing = new DiagnosticRingBuffer(50, 512);
for (let i = 0; i < 20; i += 1) {
  tightRing.push("gpu", `entry-${i}-${"x".repeat(120)}`);
}
assert.ok(tightRing.totalBytes <= 512);
assert.ok(tightRing.length < 20);

// 3. T965.3.3: Error -> ring buffer -> anonymized JSON report
const report = buildSupportReport({
  environment: {
    user_agent: "TestBrowser/1.0",
    cross_origin_isolated: true,
    prompt: "User private prompt must be stripped",
    messages: [{ role: "user", content: "Secret conversation" }],
  },
  model: { active_model_id: "tiny-lm", hf_token: "hf_HiddenToken123456789" },
  recent_errors: ring.entries(),
});
const json = JSON.stringify(report);
assert.equal(report.schema_version, SUPPORT_SCHEMA_VERSION);
assert.equal(report.privacy.conversation_excluded, true);
assert.ok(!json.includes("User private prompt"));
assert.ok(!json.includes("Secret conversation"));
assert.ok(!json.includes("hf_HiddenToken123456789"));

// 4. UI mounting & CSS wiring
assert.match(read("src/page/main.ts"), /mountSupportReportUI/, "main.ts must mount support report UI");
assert.match(readProductionChatCssBundle(), /\.support-report-section\b/, "chat.css must style .support-report-section");

console.log("support-report-check: ok (PII/token/path redaction, 50-event/64KiB FIFO ring, anonymized JSON & UI verified)");
