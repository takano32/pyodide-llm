import assert from "node:assert/strict";
// tests/contracts/page-parts-check.ts (T378.5): the parts of the two pages' scripts that hold something, each by itself.
//
// What the model page's script keeps has two owners, and /benchmark/'s one. The other parts say what happened, to a
// function of the owner, and read what it holds by the names they import. The owners read nothing of a page (no
// element, no address, no storage, no clock), so Node imports them as the modules they are (Node 26 takes the types
// off a .ts file), with no browser, no worker and no model:
//
//   src/page/model.ts         the model the page has and how far its load has come (T553: and the time its fetch has
//                             left, from the bytes said and the clock the caller hands over): each event changes what it says
//                             and nothing else (the others are compared whole, before and after); events out of their
//                             order do no harm; nothing of it can be assigned from outside
//   src/page/answer.ts        the answer being written: its bubble, the settings it is written with (the steps held to
//                             the context, the seed drawn once where the run samples and gone where it is greedy), and
//                             that it is being written
//   src/benchmark/running.ts  the run of /benchmark/ that is going on: one at a time, its sections and the times it is told,
//                             and what the sections found (T643.14)
//   src/page/opening.ts       the model a visit opens with, in a process of its own for each address and storage (it
//                             reads both as it loads, through address.ts and remembered.ts): the URL's first, then the
//                             one remembered, then the default (T511.6)
//
// What these are still bound to: model.ts to src/models.ts (its DEFAULT_MODEL is what a visit starts with);
// opening.ts to `location` and `localStorage` (stand-ins here). What the page draws of all this is the browsers' to
// see (tests/browser/e2e.ts, tests/bench/bench-check.ts).
//
//   node tests/contracts/page-parts-check.ts        (Node only, about a second)
import "../lib/fresh.ts";
import { run_model } from "../page-parts/model.ts";
import { run_opening } from "../page-parts/opening.ts";
import { run_folder } from "../page-parts/folder.ts";

await run_model();
await run_opening();
await run_folder();

// ---- T1327: domain-grouped worker message dispatcher & unhandled message detection
{
  const { WORKER_MESSAGE_DOMAINS, composeWorkerHandlers, dispatchWorkerMessage } = await import("../../src/page/heard.ts");
  const domains = new Set(Object.values(WORKER_MESSAGE_DOMAINS));
  assert.deepEqual([...domains].sort(), ["benchmark", "generation", "hardware", "lifecycle"], "all 4 handler domains are populated");
  assert.equal(Object.keys(WORKER_MESSAGE_DOMAINS).length, 16, "all 16 FromWorker message types are assigned to a domain");

  const seen: string[] = [];
  const noop = (name: string) => () => { seen.push(name); };
  const hearing = composeWorkerHandlers({
    lifecycle: { status: noop("status"), progress: noop("progress"), ready: noop("ready"), updated: noop("updated"), error: () => { seen.push("error"); return "away"; } },
    hardware: { gpu: noop("gpu"), "gpu-alone": noop("gpu-alone"), threads: noop("threads"), "threads-compared": noop("threads-compared") },
    generation: { token: noop("token"), chunk: noop("chunk"), withdrawn: noop("withdrawn"), cut: noop("cut"), done: noop("done") },
    benchmark: { bench: noop("bench"), paths: noop("paths") },
  });

  assert.equal(dispatchWorkerMessage(hearing, { type: "status", text: "ok" }), undefined);
  assert.equal(dispatchWorkerMessage(hearing, { type: "token", text: "hi" }), undefined);
  assert.equal(dispatchWorkerMessage(hearing, { type: "error", load: undefined, message: "boom" }), "away");
  assert.deepEqual(seen, ["status", "token", "error"], "domain-composed dispatcher routes messages accurately");

  const unhandled: string[] = [];
  const unknownPayload = JSON.parse('{"type":"future-experimental-event","value":42}');
  const res = dispatchWorkerMessage(hearing, unknownPayload, (type) => unhandled.push(type));
  assert.equal(res, "unhandled", "unknown message type returns unhandled instead of throwing");
  assert.deepEqual(unhandled, ["future-experimental-event"], "unhandled callback receives the unknown message type");
  console.log("page-parts-check: T1327 domain-grouped worker dispatcher and unhandled-message detection verified");
}
