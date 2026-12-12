// tests/contracts/cancel-load-check.ts (T800.6): verifies #cancel-load markup in index.html
// (inside #status, outside <summary>) and that { type: "cancel" } cleanly aborts an in-flight load
// in the worker contract without posting an error.
//
//   node tests/contracts/cancel-load-check.ts
import assert from "node:assert/strict";
import { loadLocaleCatalog, t } from "../../src/page/i18n.ts";
import fs from "node:fs";
import { fileURLToPath } from "node:url";
import { contract } from "./contracts.ts";
import { workerHarness } from "../worker/worker-harness.ts";

// 1. index.html has #cancel-load inside #status and outside any <summary>
const indexHtml = fs.readFileSync(fileURLToPath(new URL("../../index.html", import.meta.url)), "utf8");
const statusStart = indexHtml.indexOf('<div id="status"');
assert.ok(statusStart >= 0, "index.html must contain #status");
let depth = 0;
let statusEnd = -1;
for (const tag of indexHtml.slice(statusStart).matchAll(/<\/?div\b[^>]*>/g)) {
  depth += tag[0].startsWith("</") ? -1 : 1;
  if (depth === 0) {
    statusEnd = statusStart + tag.index + tag[0].length;
    break;
  }
}
assert.ok(statusEnd > statusStart, "#status div must be balanced");
const statusBlock = indexHtml.slice(statusStart, statusEnd);
assert.match(
  statusBlock,
  /<button id="cancel-load" type="button" hidden>Cancel<\/button>/,
  "#cancel-load button must be inside #status with type=button and hidden",
);
for (const [summary] of indexHtml.matchAll(/<summary\b[^>]*>[\s\S]*?<\/summary>/g)) {
  assert.ok(!summary.includes("cancel-load"), "#cancel-load must not be inside <summary>");
}

// 2. ToWorker contract includes "cancel"
const toWorker = contract("messages.ts").membersOf("ToWorker");
assert.ok(toWorker.has("cancel"), "ToWorker contract must declare the cancel message");

// 3. Worker contract: { type: "cancel" } aborts an in-flight load cleanly and posts status without error
const harness = workerHarness({ told: true });
harness.fresh(() => "hang");
const { context, messages, requests } = harness;
const onmessage = context.onmessage as (event: { data: unknown }) => Promise<void>;
assert.equal(typeof onmessage, "function", "worker must register onmessage");

const model = {
  id: "tiny-cancel-test",
  name: "Tiny Cancel Test",
  checkpoint: "tiny.bin",
  tokenizer: "tok.bin",
  bytes: 1024,
  options: {},
};

// Kick off an in-flight load that hangs on model network fetch
const loadPromise = onmessage({ data: { type: "load", search: "", model, load: 1 } });
for (let i = 0; i < 50 && !requests.some((req) => req.url.includes("tiny.bin") || req.url.includes("tok.bin")); i++) {
  await new Promise((resolve) => setImmediate(resolve));
}
const modelRequests = requests.filter((req) => req.url.includes("tiny.bin") || req.url.includes("tok.bin"));
assert.ok(modelRequests.length > 0, "in-flight load must initiate a model fetch");
const inFlightSignals = modelRequests.map((req) => req.signal).filter((sig): sig is AbortSignal => Boolean(sig));
assert.ok(inFlightSignals.length > 0, "in-flight model fetch must carry an AbortSignal");
assert.ok(inFlightSignals.every((sig) => !sig.aborted), "signal should not be aborted before cancel");

// Send cancel while load is in flight
await onmessage({ data: { type: "cancel" } });
await loadPromise;

assert.ok(inFlightSignals.some((sig) => sig.aborted), "cancel must abort the in-flight load signal");
const errors = messages.filter((msg) => msg.type === "error");
assert.deepEqual(errors, [], `cancel must not post an error message, got: ${JSON.stringify(errors)}`);
const cancelStatus = messages.find(
  (msg) => msg.type === "status" && typeof msg.text === "string" && msg.text.startsWith("Cancelled"),
);
assert.ok(cancelStatus, `cancel must post a Cancelled status message, got: ${JSON.stringify(messages)}`);

// Sending cancel again when idle is a clean no-op
const beforeIdleCancel = messages.length;
await onmessage({ data: { type: "cancel" } });
assert.equal(messages.length, beforeIdleCancel, "cancel while idle must be a no-op");

// 5. T2056: receiver.ts i18n, ARIA busy/progress sync, focus restoration, mobile CSS, and lazy-load boundary
await loadLocaleCatalog("ja");
const statusKeys = [
  "status.cancelling",
  "status.benchmarking",
  "status.benchmarkDone",
  "status.reloadingCpu",
  "status.notLoaded",
  "status.loadFailed",
] as const;
for (const key of statusKeys) {
  const enVal = t(key, { model: "tiny-lm" }, "en");
  const jaVal = t(key, { model: "tiny-lm" }, "ja");
  assert.ok(enVal.length > 0 && jaVal.length > 0, `Empty receiver i18n string for ${key}`);
  assert.notEqual(enVal, jaVal, `Untranslated Japanese receiver string for ${key}`);
  assert.ok(!enVal.includes("{") && !jaVal.includes("{"), `Uninterpolated receiver placeholder for ${key}`);
}
const receiverSrc = fs.readFileSync(fileURLToPath(new URL("../../src/page/receiver.ts", import.meta.url)), "utf8");
assert.ok(receiverSrc.includes('progress.setAttribute("aria-busy", "true")'), "receiver.ts must set aria-busy=true on progress");
assert.ok(receiverSrc.includes('progress.setAttribute("aria-busy", "false")'), "receiver.ts must clear aria-busy on completion/cancel/error");
assert.ok(receiverSrc.includes("document.activeElement === cancelLoad"), "receiver.ts must restore focus when #cancel-load hides");
for (const lazyMod of ["ModelPicker", "checkpoint-transfer", "diagnostics", "rag-panel"]) {
  assert.ok(!receiverSrc.includes(lazyMod), `receiver.ts must not eagerly import lazy UI module ${lazyMod}`);
}
const chatCssSrc = fs.readFileSync(fileURLToPath(new URL("../../src/styles/chat.css", import.meta.url)), "utf8");
assert.ok(chatCssSrc.includes("#cancel-load:focus-visible"), "chat.css must style #cancel-load:focus-visible");

console.log("cancel-load-check: ok (#cancel-load outside <summary>, ToWorker has cancel, worker aborts cleanly)");
process.exit(0);
