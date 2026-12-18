// tests/contracts/contracts-check.ts (T368.2): the reader of the contracts (tests/contracts/contracts.ts) on made-up texts, and what the
// files of src/runtime/contracts/ have to be for nothing of them to reach a browser.
//
//   node tests/contracts/contracts-check.ts          (light suite; Python is not run, nothing is built; under a second)
//
// The contracts themselves are held to what is written across their lines elsewhere: plan-keys-check.ts (the plan,
// the GPU's protocol), worker-modules-check.ts (the messages), worker-sink-check.ts (the form), and the conduct's
// here (it needs nothing but three texts). Here too: that the reader they share reads a type as it says it does, and
// refuses what it does not read rather than answering with fewer keys; that every file of contracts/ holds types alone;
// and that whatever reads one says `import type` (the file is then in no bundle: tests/checks/dist-check.ts counts the
// sources that are).
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { parse } from "@babel/parser";
import { fileURLToPath } from "node:url";
import { contract, contractOf, differing, givenTo, handedTo, literalKeys, posted, readOff, returnedBy, tabled, takenBy, told, treeOf as syntaxOf, walk } from "./contracts.ts";
import { python, runtime } from "../tree.ts";

const sorted = (set: Iterable<string>) => [...set].sort();
const made = contractOf(`
import type { Elsewhere } from "../elsewhere.ts";
type Base = { load: number; root?: string };
export type Row = { a: number } | { a: number; b: string };
export type Whole = { one: number; two?: string; never?: undefined; inner: Inner | null; "quoted-key": 1; method(a: number): void; [signs: \`signs.\${number}\`]: Uint8Array };
export type Inner = { x: 1 };
export type Both = Base & { more: boolean };
export type Names = "a" | "b-c";
export type One = { type: "one"; load?: undefined; text: string };
export type Sent = One | ({ type: "two" } & Base) | { type: "three"; a: 1 } | { type: "three"; b?: 2 };
export type Asked = ["text", where: string, name: string] | ["done", unknown] | Stream;
type Stream = ["stream", string, number, number];
export type Listed = Record<string, number>;
export type Left = Omit<Whole, "one">;
export type Picked = Pick<Whole, "one">;
export type Maybe = Partial<Inner>;
export type Either<T> = T extends string ? Inner : Base;
export type Mapped = { [name in Names]: number };
export type Joined = Base & Omit<Inner, "x">;
`, "made-up.ts");
assert.deepEqual(sorted(made.keysOf("Whole")), ["inner", "method", "one", "quoted-key", "signs.<number>", "two"], "an object type's keys: not the one that can only be undefined");
assert.deepEqual(sorted(made.keysOf("Both")), ["load", "more", "root"], "an intersection's keys, through an alias");
assert.deepEqual(sorted(made.keysOf("Row")), ["a", "b"], "a union's keys are those of any of it");
assert.deepEqual(sorted(made.literalsOf("Names")), ["a", "b-c"]);
assert.deepEqual([...made.membersOf("Sent")].map(([tag, keys]) => [tag, sorted(keys)]), [["one", ["text"]], ["two", ["load", "root"]], ["three", ["a", "b"]]],
  "a union's members by their tag: two of one tag together, the tag and a key that is never there left out");
assert.deepEqual([...made.tuplesOf("Asked")], [["text", 3], ["done", 2], ["stream", 4]]);
for (const [what, read] of [["a type that is not there", () => made.keysOf("Nowhere")], ["a type this file imports", () => made.keysOf("Elsewhere")],
  ["a Record's keys", () => made.keysOf("Listed")], ["the texts of an object type", () => made.literalsOf("Inner")],
  ["the members of a union without a tag", () => made.membersOf("Row")], ["the tuples of an object type", () => made.tuplesOf("Inner")],
  // T474: the types made of other types, whose keys this reader does not work out: refused where a check asks for them
  ["an Omit's keys", () => made.keysOf("Left")], ["a Pick's keys", () => made.keysOf("Picked")], ["a Partial's keys", () => made.keysOf("Maybe")],
  ["a conditional type's keys", () => made.keysOf("Either")], ["a mapped type's keys", () => made.keysOf("Mapped")],
  ["the keys of an intersection with an Omit", () => made.keysOf("Joined")]] as const) {
  assert.throws(read, Error, `${what} was answered, not refused`);
}
assert.throws(() => contractOf("export const FORM = { a: 1 };\nexport type A = { a: number };", "a value"), /holds types alone/);
assert.throws(() => contractOf("export function f() {}", "a function"), /holds types alone/);

// what JavaScript writes and reads of a message
const tree = (text: string) => [{ file: "made-up.js", program: parse(text, { sourceType: "module" }).program }];
const worker = tree(`
  function result() { const inner = () => { return { hidden: 1 }; }; if (x) return { early: 1 }; return { late: 2, ...(y ? { maybe: 1 } : {}) }; }
  function taking({ type, prompt, ...rest }, other) {}
  let chosen; chosen = { a: 1 }; chosen.b = 2; other.c = 3;
  onCompared?.({ best, faster });
  postMessage({ type: "ready", load, ...(memory && { heap }), ...(engine.said ?? {}), ...result() });
  postMessage({ type: "ready", late: true });
  made.postMessage({ type: "start", plan });
  postMessage(notALiteral);
  const ROWS = { load(data) { use(data.model, data?.load); }, stop: () => {}, ...more };
  self.onmessage = ({ data }) => ROWS[data.type](data);
  other.onmessage = ({ data }) => { if (data.type === "load" || "stop" === data.type) 0; else if (other.type === "no") 0; };
`);
const both = posted(worker);
assert.deepEqual(sorted(both.keys()), ["ready", "start"]);
assert.deepEqual([sorted(both.get("ready")!.keys), both.get("ready")!.spreads], [["heap", "late", "load"], 2], "a message's keys through the spreads that are literals; the others counted");
assert.deepEqual(sorted(posted(worker, "owner").keys()), ["ready"], "a worker's own postMessage()");
assert.deepEqual(sorted(posted(worker, "worker").keys()), ["start"], "what is posted to a worker");
assert.deepEqual(sorted(told(worker)), ["load", "stop"]);
assert.deepEqual([sorted(tabled(worker, "ROWS").keys), tabled(worker, "ROWS").unknown], [["load", "stop"], 1], "a table's rows, and what is spread in");
assert.throws(() => tabled(worker, "NOWHERE"), /0 object literals named NOWHERE/);
assert.deepEqual(sorted(readOff(worker, "data")), ["load", "model", "type"]);
assert.deepEqual(sorted(returnedBy(worker, "result")), ["early", "late", "maybe"], "a function's own returns, not those of a function inside it");
assert.deepEqual(sorted(takenBy(worker, "taking")), ["prompt", "type"]);
assert.deepEqual(sorted(handedTo(worker, "onCompared")), ["best", "faster"]);
assert.deepEqual(sorted(givenTo(worker, "chosen")), ["a", "b"]);
assert.throws(() => returnedBy(worker, "nowhere"), /0 functions named/);
assert.deepEqual(literalKeys((parse("({ a, ...b, ...(c || { d }) })").program.body[0] as unknown as { expression: Parameters<typeof literalKeys>[0] }).expression).unknown, 2);

// both ways, and what is listed as written elsewhere
const set = (...names: string[]) => new Set(names);
assert.deepEqual(differing("x", set("a", "b"), set("a", "b")), []);
assert.match(differing("x", set("a"), set("a", "b"))[0], /written and not in the type: b/);
assert.match(differing("x", set("a", "b"), set("a"))[0], /in the type and written nowhere: b/);
assert.deepEqual(differing("x", set("a", "b"), set("a"), { b: "spread in" }), []);
assert.match(differing("x", set("a", "b"), set("a", "b"), { b: "spread in" })[0], /listed as written elsewhere/);
assert.match(differing("x", set("a"), set("a"), { b: "spread in" })[0], /listed as written elsewhere/);

// ---- T368.2: the requests of a conduct are src/runtime/contracts/conduct.ts's Request, a tuple a kind. Three texts say
// them, in two languages, and no compiler reads two of them: the tuples src/python/convert/conduct.py yields (read here
// as text: each `yield (...)` and `needed((...))`, its kind and how long it is), the answers of the worker's two answerers
// and the two ends its loop knows (src/runtime/worker/conduct.js), and the tools' answerer (tests/lib/conducting.ts).
// What this does not see: what a place of a tuple holds (a begin where the type says a name), nor what an answer is.
{
  const typed = contract("conduct.ts"), requests = typed.tuplesOf("Request");
  const same = (what: string, declared: Set<string>, written: Set<string>) => {
    const lines = differing(what, declared, written);
    assert.deepEqual(lines, [], `${lines.join("; ")}: src/runtime/contracts/conduct.ts and the conduct say different things`);
  };
  // Python's tuples: the text from `("kind",` to its closing bracket, cut at the commas of its own level
  const text = fs.readFileSync(python("convert/conduct.py"), "utf8"), yielded = new Map();
  for (const match of text.matchAll(/(?:\byield |\bneeded\()\(\s*"(\w+)",/g)) {
    let depth = 0, count = 1, starred = false, at = match.index + match[0].indexOf("(", match[0].indexOf("(") + (match[0].startsWith("needed") ? 1 : 0));
    for (; at < text.length; at++) {
      const c = text[at];
      if ("([{".includes(c)) depth++;
      else if (")]}".includes(c) && --depth === 0) break;
      else if (c === "," && depth === 1) { count++; starred ||= /^\s*\*/.test(text.slice(at + 1)); }
    }
    // (a tuple that ends in *args is as long as whoever raised says: its kind alone is held)
    const lengths = yielded.get(match[1]) ?? new Set();
    if (!starred) lengths.add(count);
    yielded.set(match[1], lengths);
  }
  same("contracts/conduct.ts's Request, to the kinds conduct.py yields", new Set(requests.keys()), new Set(yielded.keys()));
  for (const [kind, lengths] of yielded) {
    assert.deepEqual([...lengths].filter((length) => length !== requests.get(kind)), [], `conduct.py yields ("${kind}", ...) of ${[...lengths]} places, and contracts/conduct.ts's Request says ${requests.get(kind)}`);
  }
  // the answerers: every `answers: { ... }` of the worker's and of the tools', and the type's Answers
  const answering = (tree: { program: Parameters<typeof walk>[0] }) => {
    const found: Set<string>[] = [];
    walk(tree.program, (node: any) => {
      if (node.type === "ObjectProperty" && (node.key.name ?? node.key.value) === "answers" && node.value.type === "ObjectExpression") found.push(literalKeys(node.value).keys);
    });
    return found;
  };
  const worker = syntaxOf("worker/conduct.js"), tools = syntaxOf("conducting.ts", (name) => fileURLToPath(new URL(`../lib/${name}`, import.meta.url)));
  const answerers = [...answering(worker), ...answering(tools)];
  assert.equal(answerers.length, 3, `${answerers.length} answerers found in worker/conduct.js and tests/lib/conducting.ts, not the worker's two and the tools' one`);
  // (the loop's own two: what it does not ask an answerer for)
  const ends = new Set([...fs.readFileSync(runtime("worker/conduct.js"), "utf8").matchAll(/(?:\b(?:kind|request\[0\]) ===|case) "(\w+)"/g)].map(([, kind]) => kind));
  for (const answers of answerers) {
    same("contracts/conduct.ts's Answers, to an answerer's answers", typed.keysOf("Answers"), answers);
    same("contracts/conduct.ts's Request, to an answerer's answers and the loop's two ends", new Set(requests.keys()), new Set([...answers, ...ends]));
  }
  console.log(`contracts-check: contracts/conduct.ts's ${requests.size} kinds of request are the ones conduct.py yields (each as long), the ${answerers.length} answerers answer and the loop ends on`);
}

// ---- T368.3: what the worker has of Python (contracts/python.ts). The other end is read by no compiler with these
// types. What is held here is names, one way: every member a type says a module or an object has is a name its source
// has, so one renamed or dropped there fails here; and every member is one the worker uses (a type that lists what
// nothing calls is not what the worker has of it). What a call takes and gives is held by what runs the worker on the
// real ones (the smoke test, worker-fetches-check, the browsers).
// (T368.4: what the worker has of forward.ts was held here the same way, 48 names of a file written by hand,
// contracts/forward-js.ts. forward.ts and forward/ are TypeScript now: the worker reads their own types, tsc holds both
// ends, and that file and its part of this check are gone.)
{
  const read = (file: string) => fs.readFileSync(file, "utf8");
  const has = (text: string, name: string) => new RegExp(`(?<![\\w.])${name}\\b|\\.${name}\\b`).test(text);
  const worker = [runtime("worker.js"), ...(fs.readdirSync(runtime("worker")) as string[]).map((name: string) => runtime(`worker/${name}`))].map(read).join("\n");
  let held = 0;
  const holds = (typed: ReturnType<typeof contract>, type: string, where: string, text: string) => {
    const names = [...typed.keysOf(type)].filter((name) => name !== "destroy");
    assert.ok(names.length > 0, `${type} has no members`);
    for (const name of names) {
      assert.ok(has(text, name), `${type} says ${name}, and ${where} has no such name`);
      assert.ok(new RegExp(`\\b${name}\\b`).test(worker), `${type} says ${name}, which nothing of the worker uses: a contract lists what the worker has, no more`);
      held += 1;
    }
  };
  const py = contract("python.ts");
  holds(py, "EngineWindow", "src/python/llm.py", read(python("llm.py")));
  holds(py, "ConverterWindow", "src/python/llama2_convert.py", read(python("llama2_convert.py")));
  holds(py, "ConductModule", "src/python/convert/conduct.py (def conduct)", (read(python("convert/conduct.py")).match(/^def (\w+)\(/gm) ?? []).join("\n"));
  holds(py, "Llama", "src/python/engine/model.py", read(python("engine/model.py")));
  holds(py, "Conversion", "src/python/convert/conversion.py", read(python("convert/conversion.py")));
  holds(py, "TranslatingModule", "src/python/engine/translating.py (def translation)", (read(python("engine/translating.py")).match(/^def (\w+)\(/gm) ?? []).join("\n"));
  holds(py, "Sink", "src/python/convert/checkpoint.py (sink.<name>)", (read(python("convert/checkpoint.py")).match(/\bsink\.\w+\(/g) ?? []).join("\n"));
  console.log(`contracts-check: contracts/python.ts's ${held} members are names of Python's sources, each one the worker uses`);
}

// ---- the files of src/runtime/contracts/: types alone (contract() refuses a value), and read as types alone
const folder = path.dirname(runtime("contracts/plan.ts"));
const files = (fs.readdirSync(folder, { recursive: true }) as string[]).map((name: string) => name.split(path.sep).join("/")).filter((name) => name.endsWith(".ts")).sort();
// (T368.7: benchmark.ts, /benchmark/'s page and its sections' workers: both ends are TypeScript, and tsc holds each to it)
assert.deepEqual(files, ["benchmark.ts", "conduct.ts", "form.ts", "gpu/protocol.ts", "messages.ts", "plan.ts", "python.ts"], "the contracts are others now: say in AGENTS.md what holds each to its two ends");
let types = 0;
for (const name of files) types += contract(name).names.length;
// (the runtime is under src/, where the pages that read a contract are too)
const src = path.dirname(path.dirname(folder));
let readers = 0;
for (const name of fs.readdirSync(src, { recursive: true }) as string[]) {
  if (!/\.(ts|js|mjs|astro)$/.test(name)) continue;
  const text = fs.readFileSync(path.join(src, name), "utf8");
  for (const [statement] of text.matchAll(/^.*\bfrom\s+["'][^"'\n]*contracts\/[^"'\n]*["'].*$/gm)) {
    assert.match(statement, /^\s*import type\b/, `${name}: ${statement.trim()}\n    a contract is read with \`import type\`: nothing of it is to be in what a browser gets`);
    assert.match(statement, /\.ts["'];?\s*$/, `${name}: ${statement.trim()}\n    by its real name, .ts`);
    readers += 1;
  }
}
assert.ok(readers > 0, "nothing reads a contract");
console.log(`contracts-check: ok (the reader on made-up types and messages; ${files.length} files of contracts/, ${types} types and no value; ${readers} imports of them, each \`import type\`)`);
