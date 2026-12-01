// plan-keys-check.ts (T357)
// The two plans that cross a line as plain objects, held to both of their ends: a key one side writes and the other
// never reads, or reads and is never written, is said. Nothing else holds them: a key that is not there is undefined
// without a word (`plan.rotary` spelled otherwise turns whole heads). T375.2: the tests that run forward.js alone are
// handed Python's own plan (tests/plans.ts's planOf(), with a check's few settings over it: held to Python's keys
// here), and /benchmark/'s made-up model's, which scripts/python_facts.py writes at build time (T628.5; src/runtime/benchmark/madeup.ts,
// which runs without Pyodide), is held here to the plan Python makes for the same header, value by value.
//
//   1. Python -> forward.js: the plan Llama(backend=) hands start() (src/python/engine/external.py's ExternalForward), as
//      Python builds it for one made-up model of every layout and dtype (tests/engine_plans.py, the native Python):
//      its keys, the names of its tensors, each tensor's keys, the names of its derived tables. Against what
//      src/runtime/forward.js and src/runtime/forward/*.js read, by their syntax trees: `plan.<key>` and what is taken out of
//      `plan`; the names handed to matrix() and floats() and read off `T` (plan.tensors); the properties read off a
//      tensor (`t.<key>`, `T.<name>.<key>`, `tensors[...]`).
//   2. forward.js -> the GPU's worker: the plan of { type: "start" } (src/runtime/forward/gpuside.js's literal) and of
//      { type: "open" } (src/runtime/forward/alone.js's gpuOnlyPlan()), with what they hold one level down where that is
//      written as a literal (tokens, words, vectors, tables; a vector is read by its name as a property or in a text). Against what src/runtime/gpu.js and src/runtime/gpu/*.js read of
//      `plan` and of anything's `.plan`. Both ends by their syntax trees: the worker runs only where there is a GPU.
//      (force and remembered come from the worker and the page, and matrices is keyed by the tensors' names: their
//      insides are not looked at.)
//
//   node tests/plan-keys-check.ts          (PYTHON=.venv/bin/python; a few seconds, no Pyodide, no kernels)
//
// What it does not see: a key read under a computed name (`plan[name]`), a plan passed on under another name than
// `plan`, and whether a value is what the reader takes it for. Exit 1 on a key with one end only.
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { parse } from "@babel/parser";
import { plans as plansFor } from "./plans.ts";
import { runtime, runtimeUrl } from "./tree.ts";
import { contract, differing, posted, told } from "./contracts.ts";
import { typed, untyped } from "./untyped.ts";
import { root, failed, ok, wrong, sorted, held, typedAs, treesOf, folder, walk, member, taken, literalKeys, functionNamed, returned } from "./plan-keys-shared.ts";
import { runMore } from "./plan-keys-more.ts";


// ---- 1. Python -> forward.js

await runMore();

