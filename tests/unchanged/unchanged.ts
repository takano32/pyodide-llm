// unchanged.ts (T346)
// The net under a refactoring: what the working tree does, held to what another commit does (main, by default).
// Nothing here knows how the files are divided; it asks both trees the same questions and compares the answers.
//
//   node tests/unchanged/unchanged.ts [--before <a commit, default origin/main>] [shaders models calls choices exports layouts python page bench gpuworker gpusteps sizes]
//   (PYTHON=.venv/bin/python; in CI: tests.yml's extra="node tests/unchanged/unchanged.ts")
//
//   --built [<a dist>]: `shaders` with the working tree's side read from a build (T367.3.1: see where the flag is read)
//
//   shaders  every export of src/runtime/shaders.js (a text as it is; T366: a maker of WGSL as the texts it makes, for every
//            choice its text branches on; another function as its source) and deviceKey() for 192 made-up adapters: a
//            device forgets the forms it measured when the key changes (AGENTS.md). The key holds the WGSL a device is
//            given and no function's source (tests/contracts/device-key-check.ts holds that every piece of the engine's shaders
//            reaches it), so a maker may be formatted, moved or given a parameter and this still says "the same"
//   models   every export of src/models.ts: the data as JSON, and what every exported function answers for every
//            entry of the list (a builder moved to another file leaves both as they were)
//   calls    tests/unchanged/unchanged-calls.ts: the plan Python hands forward.js and every call of a kernel, 180 hashes
//   layouts  (T357) tests/unchanged/unchanged_layouts.py: what a tree says of a checkpoint's file over a grid of made-up headers, forms
//            and dtypes (18 families of the four layouts, five dtypes): tensor_rows(), Writer's places and checkpoint_size(),
//            checkpoint_dtype(), the plan Llama(backend=) hands forward.js (the engine's own order of the tensors),
//            external_tensors() and conversion_plan(); what the converter reads of 23 made-up config.json files (the
//            header, the form, an LFM2's FFN); and the repetition penalty's window. The order of a file's tensors is
//            written in four places and the unit tests walk the branches of the few models they make: here all four
//            answer for the same grid, and the next one to move them (T359) is shown what moved
//   python   the unit tests under tests/unchanged/unchanged_recorder.py: the checkpoints, options and tokenizers of every
//            conversion the tests make, the logits of every forward pass, the ids of every encode (two runs of pytest)
//   choices  (review) tests/unchanged/unchanged-choices.ts: what forward.js decides without a browser over a grid of made-up numbers (GPU or CPU for
//            a block and a step, where the weights go, the memory a model needs): the constants that choose a device are in no other check
//   exports  (review) the names a window keeps: every export of forward.js, jobs.js, kept.js, gpu.js and src/bench.ts (a function by its
//            arity, a constant as JSON), and every public name of llama2_convert and llm with its signature, a class's methods too
//            (tests/unchanged/unchanged_exports.py): the tests reach only the names they use, a facade that forgets one breaks the page
//   page     (T355 review) the model page's script (src/page/main.ts and src/page/*.ts): what it is made of, counted: every
//            string, number and regular expression, every operator, every `.name` and object key, every kind of statement and
//            expression. A moved statement counts the same wherever it is; a branch dropped, a key spelled otherwise, a limit
//            changed or `===` turned to `!==` is a count that differs. (No test outside CI's browsers runs the page's script.)
//            (T353) and the same of /benchmark/'s script (src/benchmark/main.ts and src/benchmark/*.ts)
//   bench    (T353 review) every call tests/bench/bench.ts makes to src/bench.ts, written down (tests/unchanged/unchanged-bench.ts), in both trees:
//            the arguments and the Markdown or numbers that come back. The tables' words, cells and warnings, read by nothing else
//   gpuworker (T353 review) the statements of /benchmark/'s GPU worker (src/runtime/benchmark/gpu.js and src/runtime/benchmark/gpu/*.js), and (T352)
//            of the model's (src/runtime/gpu.js and src/runtime/gpu/*.js, whose modules share `common` where the benchmark's share `shared`), each
//            function and constant as its syntax tree: `shared.<x>` (the fields the modules share) read as the `let` it was, the
//            ../ of a URL dropped, positions and comments dropped. A field taken for another (`shared.fallback` for `shared.packed`:
//            a device that is not a fallback and has the packed dot product tells them apart, one that is neither or both does not),
//            a condition, a number or a name changed in a moved statement is a statement that differs. The worker runs nowhere but in CI's
//            GPU jobs; this is the one check that reads every line of it, against the commit it was divided from
//   gpusteps (T568.1) tests/unchanged/unchanged-gpusteps.ts: what the model's GPU worker asks of a device (tests/fakes/webgpu.ts) for seven
//            made-up models (a Llama, a Qwen3, a Gemma 3, an LFM2, a Qwen3.5, a GPT-2, a GPT-NeoX; two on the GPU alone too): the buffers
//            and shaders it makes, a prompt's blocks, a step's keys and values going up, and a token's steps in every form, dispatch by dispatch. gpuworker reads the statements; this runs them, so a statement moved
//            to another file (a kind's) that binds or dispatches as before is the same here
//   sizes    the files past the size a file should have (50 KB or 800 lines): said, never failed
//
// The other tree is tests/lib/other-tree.ts's: `git archive` of the commit under .tmp/unchanged/<its hash> (made once).
// Exit 1 if anything differs.
import { execFileSync, spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { transformSync } from "esbuild";
import { parse } from "@babel/parser";
import { otherTree } from "../lib/other-tree.ts";
import { builtModule } from "../lib/bundle.ts";
import { treeOf } from "../tree.ts";
import { MAKERS_APART, makersOfWgsl } from "../lib/shader-makers.ts";
import { untyped } from "../lib/untyped.ts";

const root = fileURLToPath(new URL("../..", import.meta.url));
const args = process.argv.slice(2);
const flag = (name: string, otherwise: string) => (args.includes(name) ? args.splice(args.indexOf(name), 2)[1] : otherwise);
const before = flag("--before", "origin/main");
// --built [<a dist>] (T367.3.1): the working tree's side of `shaders` is the shaders as a build wrote them
// (dist/_astro/shaders.<hash>.js: tests/lib/bundle.ts), not the sources: every text, every maker's WGSL over its branches
// and every key, as the worker of a visitor's browser has them. A function that makes no WGSL is a bundler's print of
// its source there and is counted, not compared.
const builtAt = args.indexOf("--built");
const built = builtAt < 0 ? undefined : { dist: args[builtAt + 1] && fs.existsSync(path.join(args[builtAt + 1], "_astro")) ? args.splice(builtAt, 2)[1] : (args.splice(builtAt, 1), undefined) };
const kinds = args.length ? args : ["shaders", "models", "calls", "choices", "exports", "layouts", "python", "page", "bench", "gpuworker", "gpusteps", "sizes"];
const git = (...command: string[]) => execFileSync("git", command, { cwd: root, maxBuffer: 1 << 28 });
const python = process.env.PYTHON ?? "python3";
const LIMIT_BYTES = 50 * 1024, LIMIT_LINES = 800;

const text = (value: unknown) => (typeof value === "function" ? String(value) : typeof value === "string" ? value : JSON.stringify(value));
// the differences of two objects of texts, by name
function differences(was: Record<string, unknown>, now: Record<string, unknown>) {
  const names = [...new Set([...Object.keys(was), ...Object.keys(now)])].sort();
  return { count: names.length, differ: names.filter((name) => name in was && name in now && was[name] !== now[name]),
    gone: names.filter((name) => !(name in now)), added: names.filter((name) => !(name in was)) };
}
function said(what: string, { count, differ, gone, added }: { count: number; differ: string[]; gone: string[]; added: string[] }, more = "") {
  const wrong = differ.length + gone.length + added.length;
  // (T379.2: UNCHANGED_NAMES=<n> for more than the first twelve: a change meant to differ is read name by name)
  const most = Number(process.env.UNCHANGED_NAMES ?? 12);
  const list = (label: string, names: string[]) => (names.length ? `; ${label}: ${names.slice(0, most).join(", ")}${names.length > most ? ` and ${names.length - most} more` : ""}` : "");
  console.log(`unchanged: ${what}: ${wrong ? "CHANGED" : "the same"}: ${count} compared${more}${list("differ", differ)}${list("gone", gone)}${list("new", added)}`);
  return wrong === 0;
}

// T366: the makers of WGSL among src/runtime/shaders.js's exports, and the arguments that walk every branch of each one's
// text (a number is written into the text and chooses nothing). T379.1: the engine's makers and their arguments are the
// catalogue's rows (this tree's shaders/engine.ts, which deviceKey() hashes: makersOf()); the makers of the prompt's
// tiles (the key holds them by promptForms) and the benchmark's (fmaCeiling, mulMatVec) are tests/lib/shader-makers.ts's
// list (T379.2: read by the light suite too, which holds that no maker of WGSL is left out of both)
function makersOf(module: Record<string, any>) {
  const found: Record<string, any> = { ...MAKERS_APART };
  // (T547.3.6: and a model of llama.cpp's blocks', where the tree has them: T547.2.4 on)
  for (const { name, given } of [...module.ENGINE_SHADERS, ...module.TERNARY_SHADERS, ...(module.BLOCK_SHADERS ?? [])]) if (given) (found[name] ??= []).push([given]);
  // (T379.2) a maker with no arguments here would be compared as a syntax tree, and a text of its own never
  const unwalked = makersOfWgsl(module).filter((name) => !found[name]);
  if (unwalked.length) throw new Error(`${unwalked.join(", ")}: a maker of WGSL of shaders.ts that neither the catalogue (shaders/engine.ts) nor tests/lib/shader-makers.ts gives arguments: the net cannot compare the texts it makes`);
  return found;
}
// A maker that does not take a choice this tree's catalogue gives it (a packing the other tree has no row of) says so
// where its text would be: a difference, and the net goes on
function madeBy(module: Record<string, any>, name: string, given: unknown[]) {
  try {
    return module[name](...given);
  } catch (error) {
    return `throws ${error instanceof Error ? error.message : String(error)}`;
  }
}

// T368.5: a function of the shaders that makes no WGSL (the checks' JavaScript, the shapes, the key) by its statements, as
// a syntax tree: Node runs a .ts file with its types blanked, so that String(a function) of shaders.ts has spaces where a
// type stood, and brackets round an expression that was cast. A name, a number, a string or an operator that changed
// is another tree; a comment, white space and such brackets are not.
function statements(made: unknown) {
  const bare = (node: unknown): unknown => {
    if (Array.isArray(node)) return node.map(bare);
    if (!node || typeof node !== "object") return node;
    return Object.fromEntries(Object.entries(node).filter(([key]) => !["loc", "start", "end", "extra", "range", "leadingComments", "trailingComments", "innerComments"].includes(key)).map(([key, value]) => [key, bare(value)]));
  };
  return JSON.stringify(bare(parse(`(${String(made)})`, { sourceType: "module" }).program.body));
}
async function shaders(other: string) {
  const [was, now] = await Promise.all([treeOf(other).runtimeUrl("shaders.js"), built ? builtModule("shaders", built.dist) : treeOf(root).runtimeUrl("shaders.js")].map((url) => import(url)));
  const MAKERS = makersOf(await import(treeOf(root).runtimeUrl("shaders.js")));
  // (--built: a function that makes no WGSL is printed anew by the bundler: its source is no text to compare)
  const printed = built ? Object.entries(now).filter(([name, value]) => typeof value === "function" && !MAKERS[name]).map(([name]) => name) : [];
  const texts = (module: Record<string, any>) => Object.fromEntries(Object.entries(module).filter(([name]) => !printed.includes(name) || !(name in was) || !(name in now)).map(([name, value]) =>
    [name, typeof value === "function" && MAKERS[name] ? MAKERS[name].map((given: unknown[]) => madeBy(module, name, given)).join("\n----\n") : typeof value === "function" ? statements(value) : text(value)]));
  let ok = said(`shaders, the exports${built ? " as built" : ""}`, differences(texts(was), texts(now)), built ? ` (and ${printed.length} functions that make no WGSL, a bundler's print of their sources: there on both sides, not compared)` : "");
  const keys: { was: Record<string, string>; now: Record<string, string> } = { was: {}, now: {} };
  for (const packed of [false, true]) {
    Object.defineProperty(globalThis, "navigator", { configurable: true,
      value: { userAgent: "UA", gpu: { wgslLanguageFeatures: new Set(packed ? ["packed_4x8_integer_dot_product"] : []) } } });
    for (const f16 of [false, true]) for (const subgroups of [false, true]) for (const memory of [16384, 32768, 49152, 65536]) {
      for (const threads of [128, 256, 1024]) for (const ternary of [false, true]) {
        const device = { info: { vendor: "v", architecture: "a", device: "d", description: "x" },
          features: new Set([...(f16 ? ["shader-f16"] : []), ...(subgroups ? ["subgroups"] : [])]),
          limits: { maxComputeWorkgroupStorageSize: memory, maxComputeInvocationsPerWorkgroup: threads, maxComputeWorkgroupSizeX: threads } };
        const name = JSON.stringify([packed, f16, subgroups, memory, threads, ternary]);
        // (T547.2.3: a model's own shaders by name; a tree before it reads any true value as ternary)
        keys.was[name] = was.deviceKey(device, device, ternary ? "ternary" : null);
        keys.now[name] = now.deviceKey(device, device, ternary ? "ternary" : null);
      }
    }
  }
  ok = said("shaders, deviceKey()", differences(keys.was, keys.now), ` (one of them: ${Object.values(keys.now)[0]})`) && ok;
  return ok;
}

async function models(other: string) {
  // (T480.3: src/models.ts was src/models.js in a tree before it)
  const [was, now] = await Promise.all([other, root].map((tree) => import(pathToFileURL(path.join(tree, fs.existsSync(path.join(tree, "src/models.ts")) ? "src/models.ts" : "src/models.js")).href)));
  const answers = (module: Record<string, any>) => {
    const found: Record<string, string> = {};
    for (const [name, value] of Object.entries(module)) {
      if (typeof value !== "function") { found[name] = JSON.stringify(value); continue; }
      // a function: what it answers for every entry (and for nothing), an error's message where it throws
      module.MODELS.forEach((entry: any) => {
        for (const [label, more] of [["", []], [", asked 6 of a device of 4", [6, 4]], [", asked nothing of a device of 8", [undefined, 8]]] as Array<[string, unknown[]]>) {
          let answer;
          try { answer = JSON.stringify(value(entry, ...more)); } catch (error) { answer = `throws ${error instanceof Error ? error.message : String(error)}`; }
          found[`${name}(${entry.id}${label})`] = answer;
        }
      });
    }
    return found;
  };
  return said("models", differences(answers(was), answers(now)), ` (${now.MODELS.length} entries)`);
}

function calls(other: string) {
  const run = (tree: string) => JSON.parse(execFileSync("node", [path.join(root, "tests/unchanged/unchanged-calls.ts"), tree], { encoding: "utf8", maxBuffer: 1 << 28, env: { ...process.env, PYTHON: python } }));
  return said("the plans and the kernels' calls", differences(run(other), run(root)));
}

// (T357) what both trees say of a checkpoint's file, a config.json and the penalty's window, over one grid
function layouts(other: string) {
  const run = (tree: string) => JSON.parse(execFileSync(python, [path.join(root, "tests/unchanged/unchanged_layouts.py"), tree], { encoding: "utf8", maxBuffer: 1 << 28, env: { ...process.env, PYTHONHASHSEED: "0" } }));
  return said("the checkpoints' layouts", differences(run(other), run(root)));
}

function pythonTests(other: string) {
  const run = (tree: string, name: string) => {
    const record = path.join(root, ".tmp", "unchanged", `${name}.json`);
    fs.rmSync(record, { force: true });
    const ran = spawnSync(python, ["-m", "pytest", "tests", "-q", "-p", "unchanged_recorder", "-p", "no:cacheprovider"], { cwd: tree, maxBuffer: 1 << 28,
      env: { ...process.env, UNCHANGED_RECORD: record, PYTHONPATH: path.join(root, "tests"), PYTEST_DEBUG_TEMPROOT: path.join(root, ".tmp"),
        PYTHONHASHSEED: "0" } });  // (a test that takes its text from a set would write another every run)
    const last = ran.stdout.toString().trim().split("\n").at(-1) ?? "";
    if (!fs.existsSync(record)) throw new Error(`pytest wrote no record in ${tree}: ${last}\n${ran.stderr.toString().slice(-2000)}`);
    const flat: Record<string, string> = {};
    for (const [test, kinds] of Object.entries(JSON.parse(fs.readFileSync(record, "utf8")) as Record<string, Record<string, string>>)) for (const [kind, value] of Object.entries(kinds)) flat[`${test}: ${kind}`] = value;
    return { flat, last, status: ran.status };
  };
  const was = run(other, "before"), now = run(root, "now");
  console.log(`unchanged: pytest before: ${was.last}`);
  console.log(`unchanged: pytest now: ${now.last}`);
  // (review) a test that ran in one tree and was skipped in the other is compared with nothing: the counts must be the same
  const counts = (line: string) => line.replace(/ in [\d.]+s.*$/, "").replace(/^=+\s*|\s*=+$/g, "");
  const same = counts(was.last) === counts(now.last);
  if (!same) console.log(`unchanged: pytest ran different tests (before: ${counts(was.last)}; now: ${counts(now.last)}): CHANGED`);
  return said("what the unit tests convert and compute", differences(was.flat, now.flat)) && now.status === 0 && same;
}

function choices(other: string) {
  const run = (tree: string) => JSON.parse(execFileSync("node", [path.join(root, "tests/unchanged/unchanged-choices.ts"), tree], { encoding: "utf8", maxBuffer: 1 << 28 }));
  return said("forward.js's choices", differences(run(other), run(root)));
}

async function exports(other: string) {
  let ok = true;
  const [was, now] = await Promise.all([other, root].map(async (tree) => {
    const found: Record<string, string> = {};
    // (T367.1: a window of the runtime by its name there, wherever the tree keeps the runtime: tests/tree.ts)
    for (const file of ["forward.js", "jobs.js", "kept.js", "gpu.js", "src/bench.ts"]) {
      let module;
      // (T480.2: src/bench.ts was src/bench.js in a tree before it, and is written down by the one name)
      const own = (name: string) => (fs.existsSync(path.join(tree, name)) ? name : name.replace(/\.ts$/, ".js"));
      try { module = await import(file.startsWith("src/") ? pathToFileURL(path.join(tree, own(file))) : treeOf(tree).runtimeUrl(file)); } catch (error) { found[`${file}: import`] = `throws ${error instanceof Error ? error.message : String(error)}`; continue; }
      for (const [name, value] of Object.entries(module)) {
        found[`${file}: ${name}`] = typeof value === "function" ? `${/^class\b/.test(String(value)) ? "class" : "function"}/${value.length}` : JSON.stringify(value) ?? String(value);
      }
    }
    return found;
  }));
  ok = said("exports, the JavaScript windows", differences(was, now)) && ok;
  const python_ = (tree: string) => JSON.parse(execFileSync(python, [path.join(root, "tests/unchanged/unchanged_exports.py"), tree], { encoding: "utf8", maxBuffer: 1 << 28, env: { ...process.env, PYTHONHASHSEED: "0" } }));
  return said("exports, the Python windows", differences(python_(other), python_(root))) && ok;
}

// the parts of a page's script, counted (T355): src/page/main.ts and every .ts of src/page/ of a tree (T353: and
// src/benchmark/main.ts and src/benchmark/; falls back to legacy src/pages/*.astro <script> in older trees)
function pageShape(tree: string, astro = "index.astro", modules = "page") {
  const sources = [];
  const legacyPage = path.join(tree, "src/pages", astro);
  if (fs.existsSync(legacyPage)) {
    const match = /<script>\n([\s\S]*?)<\/script>/.exec(fs.readFileSync(legacyPage, "utf8"));
    if (!match) throw new Error(`no <script> in ${legacyPage}`);
    sources.push(match[1]);
  }
  const folder = path.join(tree, "src", modules);
  if (fs.existsSync(folder)) {
    for (const file of fs.readdirSync(folder).sort()) {
      const full = path.join(folder, file);
      if (fs.statSync(full).isFile() && /\.tsx?$/.test(file)) sources.push(fs.readFileSync(full, "utf8"));
    }
  }
  const found: Record<string, number> = {};
  const add = (key: string) => { found[key] = (found[key] ?? 0) + 1; };
  // (what the division itself changes: imports and exports, the shape of declarations, comments, `undefined` for `let x;`.
  // T471: the object the parts shared before T378.5, `page`, is in no tree the net compares with: f91d83f9 has none)
  const SKIPPED = /^(Identifier|MemberExpression|OptionalMemberExpression|ImportDeclaration|ExportNamedDeclaration|CommentLine|CommentBlock|Program|File|VariableDeclaration|VariableDeclarator|ObjectProperty|ObjectExpression)$/;
  const visit = (node: any) => {
    if (!node || typeof node !== "object") return;
    if (Array.isArray(node)) { node.forEach(visit); return; }
    if (!node.type || node.type === "ImportDeclaration") return;
    if (node.type === "UnaryExpression" && node.operator === "void") return;  // (`void 0`: esbuild's `undefined`)
    const type = node.type;
    if (!SKIPPED.test(type)) add(`node ${type}`);
    // (T368.7: a file of the runtime that a page names, a worker's in new URL(), is the same file under its other ending:
    // "../runtime/benchmark/gpu.ts" was "../runtime/benchmark/gpu.js". Only such a name, and only its ending)
    if (type === "StringLiteral" || type === "NumericLiteral" || type === "BooleanLiteral") add(`literal ${JSON.stringify(typeof node.value === "string" ? node.value.replace(/^(\.\.\/runtime\/[\w./-]+)\.ts$/, "$1.js") : node.value)}`);
    if (type === "RegExpLiteral") add(`regular expression /${node.pattern}/${node.flags}`);
    if (type === "TemplateElement") add(`template ${JSON.stringify(node.value.cooked)}`);
    if (/^(Binary|Logical|Assignment|Unary|Update)Expression$/.test(type)) add(`operator ${type} ${node.operator}`);
    if ((type === "MemberExpression" || type === "OptionalMemberExpression") && !node.computed) add(`property .${node.property.name}${node.optional ? "?" : ""}`);
    if (type === "ObjectProperty" && !node.computed && node.key.type === "Identifier" && node.key.name !== "id") add(`key ${node.key.name}`);
    for (const key of Object.keys(node)) if (key !== "loc" && key !== "extra") visit(node[key]);
  };
  for (const text of sources) {
    const { code } = transformSync(text, { loader: "ts", tsconfigRaw: { compilerOptions: { verbatimModuleSyntax: true } } });
    visit(parse(code, { sourceType: "module" }).program);
  }
  return found;
}
function page(other: string) {
  let ok = true;
  for (const [what, astro, modules] of [["the model page's script", "index.astro", "page"], ["/benchmark/'s script", "benchmark.astro", "benchmark"]]) {
    const was = pageShape(other, astro, modules), now = pageShape(root, astro, modules);
    ok = said(what, differences(was, now), ` (${Object.values(now).reduce((sum, count) => sum + count, 0)} parts)`) && ok;
  }
  return ok;
}

function bench(other: string) {
  const run = (tree: string) => {
    const record = path.join(root, ".tmp", "unchanged", `bench-${path.basename(tree)}.json`);
    fs.rmSync(record, { force: true });
    // (T629.1: the tools are .ts from then, .mjs in a tree before it)
    const tool = ["tests/bench/bench.ts", "tests/bench.mjs"].map((name) => path.join(tree, name)).find((name) => fs.existsSync(name));
    const ran = spawnSync("node", ["--import", path.join(root, "tests/unchanged/unchanged-bench.ts"), tool!], { cwd: tree, maxBuffer: 1 << 28,
      env: { ...process.env, UNCHANGED_RECORD: record } });
    if (ran.status !== 0 || !fs.existsSync(record)) throw new Error(`tests/bench/bench.ts did not finish in ${tree}: ${ran.stderr.toString().slice(-2000)}`);
    // (T301's review: a call by its name and arguments, the n-th time they were made, not by its place in the run: a test
    // that makes one call more would move every number after it, and every call would "differ")
    const flat: Record<string, string> = {}, seen: Record<string, number> = {};
    for (const [name, args, answer] of JSON.parse(fs.readFileSync(record, "utf8"))) {
      const call = `${name} ${createHash("sha1").update(args).digest("hex").slice(0, 10)} ${args.slice(0, 40).replace(/\s+/g, " ")}`;
      seen[call] = (seen[call] ?? 0) + 1;
      flat[`${call} #${seen[call]}`] = answer;
    }
    return flat;
  };
  const was = run(other), now = run(root);
  if (Object.keys(now).length < 100) throw new Error(`only ${Object.keys(now).length} calls were written down: the preload does not reach src/bench.ts`);
  return said("src/bench.ts, the calls tests/bench/bench.ts makes", differences(was, now));
}

// the statements of /benchmark/'s GPU worker (T353 review), as syntax trees. What the division adds is told apart from what it moves:
// imports, the window's loading and early queue, the `shared` object, the destructuring of what a module takes from another
// (T352: of the model's GPU worker too. worker: { window: the file a worker starts from, object: the name of the object its modules share })
function gpuWorker(tree: string, fields: Set<string>, worker: { window: string; object: string; name: string }) {
  const files = [worker.window], inFolder = worker.window.replace(/\.js$/, ""), runtime = treeOf(tree).runtime;
  const folder = runtime(inFolder, { maybe: true });
  if (fs.existsSync(folder)) for (const file of fs.readdirSync(folder).sort()) files.push(`${inFolder}/${file}`);
  // (T368.6: a file that is TypeScript with its types blanked, by the name the tree has for it: the statements are then
  // the JavaScript they were, and a type's declaration or import is none)
  const asts = files.map((file) => parse(untyped(fs.readFileSync(runtime(file), "utf8"), runtime(file)), { sourceType: "module" }).program);
  const declared = (statement: any) => {
    const names: string[] = [];
    const pattern = (node: any) => { if (!node) return; if (node.type === "Identifier") names.push(node.name); else if (node.type === "ObjectPattern") node.properties.forEach((p: any) => pattern(p.type === "RestElement" ? p.argument : p.value)); else if (node.type === "ArrayPattern") node.elements.forEach(pattern); else if (node.type === "AssignmentPattern") pattern(node.left); };
    statement.declarations.forEach((d: any) => pattern(d.id));
    return names;
  };
  // (fields: the names the modules share, the keys of the `shared` object of the tree being checked, and the `let`s of a tree before
  // the division that these became)
  const norm = (node: any): any => {
    if (Array.isArray(node)) return node.map(norm);
    if (!node || typeof node !== "object") return node;
    if (node.type === "MemberExpression" && !node.computed && node.object.type === "Identifier" && node.object.name === worker.object && fields.has(node.property.name)) return { type: "Identifier", name: node.property.name };
    const out: Record<string, any> = {};
    for (const key of Object.keys(node)) {
      if (["loc", "start", "end", "extra", "range", "leadingComments", "trailingComments", "innerComments", "shorthand"].includes(key)) continue;
      out[key] = norm(node[key]);
    }
    // (T368.5: the module an import() names is the same one under its other ending: import("../../../shaders.ts") was
    // import("../../../shaders.js"). Only the argument of an import(), and only its ending)
    if ((node.type === "ImportExpression" ? [node.source] : node.type === "CallExpression" && node.callee.type === "Import" ? node.arguments : []).some((s: any) => s.type === "StringLiteral")) {
      const named = (s: any) => (s?.type === "StringLiteral" ? { type: "StringLiteral", value: s.value.replace(/\.ts$/, ".js") } : s);
      if (out.source) out.source = named(out.source);
      if (out.arguments) out.arguments = out.arguments.map(named);
    }
    if (node.type === "TemplateElement") out.value = { raw: node.value.raw.replace(/^(\.\.\/)+/, ""), cooked: node.value.cooked.replace(/^(\.\.\/)+/, "") };
    return out;
  };
  // (`await import(…)` of a module's, or `await modules.x` of the window's)
  const importsAModule = (init: any) => JSON.stringify(init, (key, v) => (key === "loc" ? undefined : v)).includes('"type":"Import"') ||
    (init.type === "AwaitExpression" && init.argument.type === "MemberExpression" && init.argument.object.name === "modules");
  const found: Record<string, string> = {};
  for (const [index, program] of asts.entries()) for (let statement of program.body as any[]) {
    const wrapped = statement.type === "ExportNamedDeclaration";
    if (wrapped && statement.declaration) statement = statement.declaration;
    if (statement.type === "ImportDeclaration") continue;
    if (wrapped && !statement.declarations && !statement.id) {
      // (the window's names, as the tests import them; what a module exports to its neighbours is the division's)
      if (index === 0) found["export { }"] = JSON.stringify(statement.specifiers.map((s: any) => s.exported.name).sort());
      continue;
    }
    let key;
    if (statement.type === "FunctionDeclaration") key = `function ${statement.id.name}`;
    else if (statement.type === "VariableDeclaration") {
      // (not moved: the `let`s that became fields (T352: where a `let` declared one of them with others, the others are what is
      // compared), `shared`, the window's `modules` and `early`, what a module takes from another)
      if (statement.kind === "let" && statement.declarations.some((d: any) => fields.has(d.id.name))) {
        statement = { ...statement, declarations: statement.declarations.filter((d: any) => !fields.has(d.id.name)) };
        if (!statement.declarations.length) continue;
      }
      const names = declared(statement);
      if (names.some((name) => [worker.object, "modules", "early"].includes(name)) || statement.declarations.some((d: any) => d.init && importsAModule(d.init) && d.id.type === "ObjectPattern")) continue;
      key = `${statement.kind === "let" ? "let" : "const"} ${names.join(",")}`;
    } else if (statement.type === "ExpressionStatement" && statement.expression.type === "AssignmentExpression" && statement.expression.left.name === "onmessage") {
      // (the early queue is the division's; T352: the model's worker's receiver is no async function)
      const right = statement.expression.right, queue = right.body.type === "CallExpression" && right.body.callee.object?.name === "early";
      if (queue) continue;
      key = right.async ? "onmessage = async" : "onmessage =";
    } else continue;   // (the replay of the early queue)
    if (key in found) throw new Error(`${key} twice in the GPU worker`);
    found[key] = JSON.stringify(norm(statement));
  }
  return found;
}
// the keys of the `shared` object a tree's modules hold between them (none before the division)
function sharedFields(tree: string, worker: { window: string; object: string; name: string }): Set<string> {
  // (T368.7: device.ts or device.js, whichever the tree has: asked for with `maybe`, the name comes back as it was
  // spelled, and a tree whose file is TypeScript read as having no such object at all)
  const spelled = treeOf(tree).runtime(worker.window.replace(/\.js$/, "/device.js"), { maybe: true });
  const file = [spelled.replace(/\.js$/, ".ts"), spelled].find((one) => fs.existsSync(one));
  if (!file) return new Set();
  const program = parse(untyped(fs.readFileSync(file, "utf8"), file), { sourceType: "module" }).program;
  const shared = program.body.find((s: any) => s.type === "VariableDeclaration" && s.declarations[0].id.name === worker.object);
  // (T378.4: the model's worker has no such object any more: its fields are device.js's `let`s again)
  return new Set((shared as any)?.declarations[0].init.properties.map((p: any) => p.key.name) ?? []);
}
// (T352: the model's GPU worker, src/runtime/gpu.js and src/runtime/gpu/*.js, whose modules share `common`: open() has a parameter named shared)
// (window: the file a worker starts from, as the runtime names it)
const GPU_WORKERS = [{ window: "benchmark/gpu.js", object: "shared", name: "/benchmark/'s GPU worker" },
  { window: "gpu.js", object: "common", name: "the model's GPU worker" }];
function gpuworker(other: string) {
  let same = true;
  for (const worker of GPU_WORKERS) {
    // (the fields of either tree: where one tree has the object and the other the `let`s it was made of, the two read alike)
    const fields = new Set([...sharedFields(root, worker), ...sharedFields(other, worker)]);
    const was = gpuWorker(other, fields, worker), now = gpuWorker(root, fields, worker);
    if (!fields.size) console.log(`unchanged: gpuworker: ${worker.name} is one file in the working tree`);
    same = said(`${worker.name}, statement by statement`, differences(was, now)) && same;
  }
  return same;
}

// (T568.1) what both trees' GPU workers ask of a stand-in device
function gpusteps(other: string) {
  const run = (tree: string) => JSON.parse(execFileSync("node", [path.join(root, "tests/unchanged/unchanged-gpusteps.ts"), tree], { encoding: "utf8", maxBuffer: 1 << 28 }));
  return said("the GPU worker's blocks and steps", differences(run(other), run(root)));
}

function sizes() {
  // (public and src: wherever a tree keeps the runtime and the Python, it is under one of them)
  const files = git("ls-files", "public", "src", "kernels", "tests", "*.py", "*.mjs").toString().trim().split("\n")
    .filter((file: string) => /\.(js|mjs|py|ts|tsx|html)$/.test(file) && !file.startsWith("tests/fixtures/") && fs.existsSync(path.join(root, file)));
  const large = files.map((file: string) => { const body = fs.readFileSync(path.join(root, file), "utf8"); return { file, bytes: Buffer.byteLength(body), lines: body.split("\n").length }; })
    .filter(({ bytes, lines }: { bytes: number; lines: number }) => bytes > LIMIT_BYTES || lines > LIMIT_LINES).sort((a: { bytes: number }, b: { bytes: number }) => b.bytes - a.bytes);
  console.log(`unchanged: sizes: ${large.length} of ${files.length} files are past ${LIMIT_BYTES / 1024} KB or ${LIMIT_LINES} lines` +
    `${large.length ? `, ${Math.round(large.reduce((sum: number, { bytes }: { bytes: number }) => sum + bytes, 0) / 1024)} KB in them` : ""}`);
  for (const { file, bytes, lines } of large) console.log(`unchanged: sizes:   ${String(Math.round(bytes / 1024)).padStart(4)} KB ${String(lines).padStart(5)} lines  ${file}`);
  return true;
}

const { commit, folder } = (kinds.some((kind: string) => kind !== "sizes") ? otherTree(before) : {}) as { commit?: string; folder: string };
if (commit) console.log(`unchanged: the working tree against ${before} (${commit.slice(0, 7)})`);
const checks: Record<string, () => boolean | Promise<boolean>> = { shaders: () => shaders(folder), models: () => models(folder), calls: () => calls(folder), choices: () => choices(folder), exports: () => exports(folder), layouts: () => layouts(folder), python: () => pythonTests(folder), page: () => page(folder), bench: () => bench(folder), gpuworker: () => gpuworker(folder), gpusteps: () => gpusteps(folder), sizes };
let ok = true;
for (const kind of kinds) {
  if (!checks[kind]) throw new Error(`no check "${kind}": ${Object.keys(checks).join(", ")}`);
  ok = (await checks[kind]()) && ok;
}
console.log(ok ? "unchanged: ok" : "unchanged: FAILED");
process.exit(ok ? 0 : 1);
