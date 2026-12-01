// T775: shared helpers split from tests/worker/worker-parts-check.ts
// tests/worker/worker-parts-check.ts (T378.3): the parts of the worker that hold something, each by itself.
//
// What the worker's modules keep has owners (worker/request.js: what the page asked for with a load; worker/loaded.js:
// the model loaded now; worker/runtime.js: what the visit finds once; each other module its own `let`s). The others say
// what happened, to a function of the owner, and read. Held here, with no Pyodide, no model and no network:
//
//   request.js   imported as the module it is (it imports nothing): each of its functions changes what it says and
//                nothing else; the page's switches are read from the first message alone; a round's switches are a
//                load's while the round runs and the page's again after it; nothing of it can be assigned from outside
//   loaded.js    in the worker's one context (tests/worker/worker-harness.ts), on a stand-in of Pyodide and of a model: the
//                Llama and forward.js's engine come together and go together, in the order a load needs (release,
//                destroy, the cycle collector, the wait for the GPU's worker to end, and only then a cancelled load ends)
//
//   load.js      a whole load of a model of the site to the ready it reports, on stand-ins of Pyodide, llm and
//                the memory and engine forward.js makes: the model built is adopted, the one before it let go of first,
//                a model whose GPU failed on it alone is loaded again; two files of the visitor's and two URLs, each to its
//                ready (T641.4); and timing.js's page path tells the count it found
//
// What these parts are still bound to: loaded.js to runtime.js's pyodide (the collector is Python's). pool.js's and alone.js's
// (the memory kept from model to model, the model on the GPU alone, the models back on the CPU) is held where its
// stand-ins are: tests/worker/worker-sink-check.ts. worker.js's own (the run going on, the stop): tests/worker/worker-memory-check.ts.
//
//   node tests/worker/worker-parts-check.ts        (Node only, under a second)
import { fresh } from "../fresh.ts";
import assert from "node:assert/strict";
import { runtimeUrl } from "../tree.ts";
import { workerHarness } from "./worker-harness.ts";


// ---- request.js, a fresh one for every case (a module is made once for a URL)
// (T584: tests/fresh.ts, on Node and on Bun)
const request = () => fresh(runtimeUrl("worker/request.js"));
const read = (r) => ({ threads: r.threadsRequest, gpu: r.gpuRequest, root: r.root, ahead: r.loadsAhead, benching: r.benching, switches: r.switchesNow() });

export { request, read };
