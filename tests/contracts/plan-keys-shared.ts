// T775: shared helpers split from tests/contracts/plan-keys-check.ts
// plan-keys-check.ts (T357)
// The two plans that cross a line as plain objects, held to both of their ends: a key one side writes and the other
// never reads, or reads and is never written, is said. Nothing else holds them: a key that is not there is undefined
// without a word (`plan.rotary` spelled otherwise turns whole heads). T375.2: the tests that run forward.js alone are
// handed Python's own plan (tests/lib/plans.ts's planOf(), with a check's few settings over it: held to Python's keys
// here), and /benchmark/'s made-up model's, which scripts/python_facts.py writes at build time (T628.5; src/runtime/benchmark/madeup.ts,
// which runs without Pyodide), is held here to the plan Python makes for the same header, value by value.
//
//   1. Python -> forward.js: the plan Llama(backend=) hands start() (src/python/engine/external.py's ExternalForward), as
//      Python builds it for one made-up model of every layout and dtype (tests/lib/engine_plans.py, the native Python):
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
//   node tests/contracts/plan-keys-check.ts          (PYTHON=.venv/bin/python; a few seconds, no Pyodide, no kernels)
//
// What it does not see: a key read under a computed name (`plan[name]`), a plan passed on under another name than
// `plan`, and whether a value is what the reader takes it for. Exit 1 on a key with one end only.
import assert from "node:assert/strict";
import fs from "node:fs";
import { fileURLToPath } from "node:url";
import { parse } from "@babel/parser";
import { runtime } from "../tree.ts";
import { differing } from "./contracts.ts";
import { typed, untyped } from "../lib/untyped.ts";


const root = fileURLToPath(new URL("../..", import.meta.url));
let failed = 0;
const ok = (line: string) => console.log(`ok: ${line}`);
const wrong = (line: string) => { failed++; console.log(`WRONG: ${line}`); };
const sorted = (names: Iterable<string>) => [...names].sort();
// both directions of one contract: written and read are sets; unread: { key: why nothing reads it } (said, not failed)
function held(what: string, written: Set<string>, read: Set<string>, unread: Record<string, string> = {}) {
  const neverWritten = sorted(read).filter((key) => !written.has(key));
  const neverRead = sorted(written).filter((key) => !read.has(key) && !(key in unread));
  const stale = Object.keys(unread).filter((key) => read.has(key) || !written.has(key));
  if (neverWritten.length) wrong(`${what}: read and never written: ${neverWritten.join(", ")}`);
  if (neverRead.length) wrong(`${what}: written and read nowhere: ${neverRead.join(", ")}`);
  if (stale.length) wrong(`${what}: listed as read nowhere, and it is read now or written no more: ${stale.join(", ")}`);
  for (const [key, why] of Object.entries(unread)) if (!stale.includes(key)) console.log(`     (${what}: ${key} is written and read nowhere: ${why})`);
  if (!neverWritten.length && !neverRead.length && !stale.length) ok(`${what}: ${written.size} written, ${read.size} read, each at both ends${Object.keys(unread).length ? ` but ${Object.keys(unread).join(", ")}` : ""}`);
}

// T368.2: a type of src/runtime/contracts/ against what is written across the line it is the contract of: the same names
// (more: { name: why the type has it and this writer does not })
function typedAs(what: string, declared: Set<string>, written: Set<string>, more: Record<string, string> = {}) {
  const lines = differing(what, declared, written, more);
  lines.forEach(wrong);
  if (!lines.length) ok(`${what}: the type's ${declared.size} are the ${written.size} written${Object.keys(more).length ? ` and ${Object.keys(more).join(", ")}` : ""}`);
}

// ---- the syntax trees
// (T368.3: a file that is TypeScript is parsed with its types blanked, by the name the tree has it under)
const treesOf = (files: string[]) => files.map((file: string) => ({ file, program: parse(untyped(fs.readFileSync(runtime(file), "utf8"), runtime(file)), { sourceType: "module" }).program }));
// (T368.4: a folder's files in either spelling: counting those that end in .js alone read none of forward/ once it was TypeScript)
const folder = (window: string) => [window, ...fs.readdirSync(runtime(window.replace(/\.js$/, ""))).filter((file: string) => file.endsWith(".js") || typed(file)).sort()
  .map((file: string) => `${window.replace(/\.js$/, "")}/${file}`)];
function walk(node: any, visit: (node: any, parent: any) => void, parent: any = null) {
  if (!node || typeof node !== "object") return;
  if (Array.isArray(node)) { node.forEach((child) => walk(child, visit, parent)); return; }
  if (node.type) visit(node, parent);
  for (const key of Object.keys(node)) if (!["loc", "start", "end", "extra", "leadingComments", "trailingComments", "innerComments"].includes(key)) walk(node[key], visit, node.type ? node : parent);
}
const member = (node: any): boolean => (node.type === "MemberExpression" || node.type === "OptionalMemberExpression") && !node.computed && node.property.type === "Identifier";
// the keys an object pattern takes ({ a, b: c, ...rest } takes a and b)
const taken = (pattern: any): string[] => pattern.properties.filter((p: any) => p.type === "ObjectProperty" && !p.computed).map((p: any) => p.key.name ?? p.key.value);
// the keys of an object literal, through its spreads and the branches of a conditional or a logical expression
function literalKeys(node: any, into: Set<string> = new Set()): Set<string> {
  if (!node) return into;
  if (node.type === "ObjectExpression") {
    for (const property of node.properties) {
      if (property.type === "SpreadElement") literalKeys(property.argument, into);
      else if (!property.computed) into.add(property.key.name ?? property.key.value);
    }
  } else if (node.type === "ConditionalExpression") { literalKeys(node.consequent, into); literalKeys(node.alternate, into); }
  else if (node.type === "LogicalExpression") { literalKeys(node.left, into); literalKeys(node.right, into); }
  return into;
}
const functionNamed = (trees: { file: string; program: any }[], name: string): any => {
  let found: any;
  for (const { program } of trees) walk(program, (node) => { if (node.type === "FunctionDeclaration" && node.id?.name === name) found = node; });
  assert.ok(found, `no function ${name}(): tests/contracts/plan-keys-check.ts reads the plan it returns`);
  return found;
};
// the object literal a function returns (its one return of a literal)
const returned = (fn: any): any => {
  const literals: any[] = [];
  walk(fn.body, (node) => { if (node.type === "ReturnStatement" && node.argument?.type === "ObjectExpression") literals.push(node.argument); });
  assert.equal(literals.length, 1, `${fn.id.name}() returns ${literals.length} object literals, not one`);
  return literals[0];
};

export { root, failed, ok, wrong, sorted, held, typedAs, treesOf, folder, walk, member, taken, literalKeys, functionNamed, returned };
