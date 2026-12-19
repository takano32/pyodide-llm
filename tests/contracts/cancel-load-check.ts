// tests/contracts/cancel-load-check.ts (T800.6): verifies #cancel-load markup in index.html
// (inside #status, outside <summary>) and that { type: "cancel" } cleanly aborts an in-flight load
// in the worker contract without posting an error.
//
//   node tests/contracts/cancel-load-check.ts
import { readProductionChatCssBundle } from "../lib/read-css.ts";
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
const chatCssSrc = readProductionChatCssBundle();
assert.ok(chatCssSrc.includes("#cancel-load:focus-visible"), "chat.css must style #cancel-load:focus-visible");

// 6. T3148.1.3: Static audit of AbortSignal listener cleanup & Worker RPC error resilience across src/
const srcRoot = fileURLToPath(new URL("../../src", import.meta.url));
let abortListenerCount = 0;
const walkSrc = (dir: string) => {
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = `${dir}/${entry.name}`;
    if (entry.isDirectory()) {
      if (entry.name === "built") continue;
      walkSrc(full);
    } else if (entry.name.endsWith(".ts") || entry.name.endsWith(".tsx")) {
      const body = fs.readFileSync(full, "utf8");
      const adds = [...body.matchAll(/addEventListener\s*\(\s*["']abort["']\s*,/g)];
      if (adds.length === 0) continue;
      abortListenerCount += adds.length;
      let namedAdds = 0;
      for (const m of adds) {
        const start = m.index ?? 0;
        const snippet = body.slice(start, start + 320);
        assert.ok(snippet.includes("once: true"), `${full}: abort listener must specify { once: true }`);
        const afterComma = body.slice(start + m[0].length).trimStart();
        if (!afterComma.startsWith("(") && !afterComma.startsWith("async")) namedAdds += 1;
      }
      const removes = body.match(/removeEventListener\s*\(\s*["']abort["']/g) ?? [];
      assert.ok(
        removes.length >= namedAdds,
        `${full}: ${namedAdds} named abort addEventListener call(s) must have matching removeEventListener cleanup (found ${removes.length})`,
      );
    }
  }
};
walkSrc(srcRoot);
assert.ok(abortListenerCount >= 7, `expected at least 7 audited abort listeners in src/, found ${abortListenerCount}`);

const pyodideSrc = fs.readFileSync(fileURLToPath(new URL("../../src/runtime/worker/pyodide.ts", import.meta.url)), "utf8");
assert.ok(pyodideSrc.includes("prefetchAbort.abort()"), "pyodide.ts must abort speculative prefetches in finally");
assert.ok(pyodideSrc.includes("prefetchRuntime(base, prefetchAbort.signal)"), "pyodide.ts must forward AbortSignal to prefetchRuntime");
assert.ok(pyodideSrc.includes("prefetchNumpy(base, prefetchAbort.signal)"), "pyodide.ts must forward AbortSignal to prefetchNumpy");

const aloneSrc = fs.readFileSync(fileURLToPath(new URL("../../src/runtime/worker/alone.ts", import.meta.url)), "utf8");
assert.ok(aloneSrc.includes("worker.onmessageerror"), "alone.ts spawnThread must handle worker.onmessageerror");
assert.match(aloneSrc, /worker\.onerror\s*=\s*\([^)]*\)\s*=>\s*\{\s*worker\.terminate\(\);/, "alone.ts spawnThread must terminate worker on onerror");

assert.ok(receiverSrc.includes("worker.onmessageerror"), "receiver.ts must handle worker.onmessageerror to prevent stuck UI");

console.log(`cancel-load-check: ok (#cancel-load outside <summary>, ToWorker has cancel, worker aborts cleanly, ${abortListenerCount} abort listeners + Worker RPC cleanup audited)`);
process.exit(0);
