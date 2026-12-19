// tests/checks/dist-rules-check.ts (T367.3.1): tests/checks/dist-check.ts and tests/lib/bundle.ts held to made-up builds: what each
// must say of a build that is wrong in one way, and of one that is right. No build is needed (dist-check.ts itself is
// run on the real one after `npm run build`).
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { builtModule, forwardUrl } from "../lib/bundle.ts";
import { ROOT, SITE_BYTES, distSaid, families, familyOf, undeclared } from "./dist-check.ts";
import { runtimeUrl, treeOf, RULE } from "../tree.ts";

const scratch = path.join(fileURLToPath(new URL("../..", import.meta.url)), ".tmp", "dist-rules-check", String(process.pid));
fs.rmSync(scratch, { recursive: true, force: true });
const written = (name: string, files: Record<string, string>) => {
  const folder = path.join(scratch, name);
  for (const [file, text] of Object.entries(files)) { fs.mkdirSync(path.dirname(path.join(folder, file)), { recursive: true }); fs.writeFileSync(path.join(folder, file), text); }
  return folder;
};
const ok = (said: string) => console.log(`ok: ${said}`);

// ---- the Service Worker's own rule, from its text
const coi = fs.readFileSync(treeOf().served("coi.js"), "utf8");
const family = familyOf(coi);
{
  const at = (name: string) => `https://site.test/pyodide-llm/_astro/${name}`;
  assert.equal(family(at("worker.DR4U5U7O.js")), at("worker.*.js"));
  assert.equal(family(at("worker.B-E8ZTYl.js")), at("worker.*.js"), "a hash with a - or a _ in it");
  assert.equal(family(at("simdkernel_relaxed_plain64.Dc20bOMt.wasm")), at("simdkernel_relaxed_plain64.*.wasm"));
  assert.equal(family(at("index.astro_astro_type_script_index_0_lang.BwOPHeO8.js")), at("index.astro_astro_type_script_index_0_lang.*.js"));
  assert.equal(family(at("worker-DR4U5U7O.js")), at("worker-DR4U5U7O.js"), "Vite's own name for a worker's file: no family");
  assert.throws(() => familyOf(coi.replace("function family(address)", "function kin(address)")), /coi\.js has no family\(address\)/);
  // (the function is the Service Worker's text and not a copy: another rule there is another answer here)
  assert.equal(familyOf(coi.replace(String.raw`/\/_astro\/(.+?)\.[\w-]{6,}\.(\w+)$/`, String.raw`/\/_astro\/(.+?)-[\w-]{6,}\.(\w+)$/`))(at("worker-DR4U5U7O.js")), at("worker.*.js"));
  assert.deepEqual(families(["worker.DR4U5U7O.js", "gpu.BNsfHYZd.js", "benchmark-gpu.DERyxEhn.js", "engine.D5queIE0.zip", "index.ChJdR91r.css", "index.BwOPHeO8.js"], family), []);
  assert.match(families(["worker-DR4U5U7O.js"], family).join("\n"), /^_astro\/worker-DR4U5U7O\.js: the Service Worker takes no name and hash apart in it[^\n]*never dropped for a newer one$/);
  const two = families(["gpu.BNsfHYZd.js", "gpu.DERyxEhn.js", "kept.BDa9_jbn.js"], family);
  assert.equal(two.length, 1);
  assert.match(two[0], /^_astro\/gpu\.BNsfHYZd\.js and _astro\/gpu\.DERyxEhn\.js: one family to the Service Worker \(_astro\/gpu\.\*\.js\): keeping one drops the other's copy$/);
  assert.equal(families(["shaders.C0Kxea-E.js", "shaders.C0Kxea-E.css"], family).length, 0, "the same name with another ending is another family");
  ok("coi.js's own family(), read from its text: a name without a hash apart has no family, two files of one name are one family");
}

// ---- a build of a tree whose runtime a bundler links
{
  // (a notice of a source, and the worker's file as a bundler prints it: the source marked, the notice kept and indented anew)
  const NOTICE = "/*! Copyright (c) 2023 The authors of something\n *\n * Permission is hereby granted, to any person,\n * to deal in the Software.\n */\n";
  const BUNDLED = "//#region src/runtime/worker/part.js\n\t/*! Copyright (c) 2023 The authors of something\n\t*\n\t* Permission is hereby granted, to any person,\n\t* to deal in the Software.\n\t*/\nconst P = 2;\n//#endregion\n";
  const sources = { "src/runtime/forward.js": 'import { J } from "../jobs.js";\nexport const F = J;\n', "src/runtime/jobs.js": "export const J = 1;\n", "src/runtime/worker/part.js": `${NOTICE}export const P = 2;\n`,
    "src/runtime/built/simdkernel.so": "so", "src/runtime/built/simdkernel_plain.wasm": "wasm", "src/runtime/built/engine.zip": "zip", "src/python/llm.py": "", "public/coi.js": coi, "public/coi-test/sw.js": "",
    "Makefile": "CHECKPOINTS = t.bin \\\n              t.f32\nTOKENIZERS = t.tokenizer.bin\n" };
  const good = { "index.html": "", "benchmark/index.html": "", "coi.js": coi, "coi-test/sw.js": "", "models/t.bin.000": "", "models/t.f32.000": "", "models/t.f32.001": "", "models/t.tokenizer.bin": "",
    "_astro/worker.DR4U5U7O.js": BUNDLED, "_astro/forward.Dqke8pTt.js": "export const F = 1;\n", "_astro/kept.BDa9_jbn.js": "export const k = 1;\n", "_astro/key.XnxXfX1x.js": "export const k = 2;\n", "_astro/gpu.BxCYF6dr.js": "export const g = 1;\n", "_astro/shaders.B-nxB-d4.js": "export const s = 1;\n", "_astro/simdkernel.DtNlNAG4.so": "so", "_astro/simdkernel_plain.DfCGpm7G.wasm": "wasm", "_astro/engine.D5queIE0.zip": "zip", "_astro/index.ChJdR91r.css": "" };
  const build = (name: string, change: Record<string, string | null> = {}) => {
    const tree = written(name, { ...sources, ...Object.fromEntries(Object.entries({ ...good, ...change }).filter((entry): entry is [string, string] => entry[1] !== null).map(([file, text]) => [`dist/${file}`, text])) });
    return distSaid(path.join(tree, "dist"), treeOf(tree, { ...RULE }));
  };
  const right = build("right");
  assert.deepEqual(right.said, []);
  assert.match(right.looked, /^10 files of _astro\/, each a family of its own; 3 built files in it once each; none of 3 sources as it is; 1 notices where their code is; the root holds nothing else, and no bytecode; models\/ the Makefile's checkpoints; 0\.0 MiB in all$/);
  const wrong = (name: string, change: Record<string, string | null>, ...patterns: RegExp[]) => {
    const { said } = build(name, change);
    assert.equal(said.length, patterns.length, `${name}: ${said.join(" | ")}`);
    patterns.forEach((pattern, i) => assert.match(said[i], pattern, name));
  };
  // (T383) Python's bytecode, anywhere under it
  wrong("bytecode", { "models/x/__pycache__/a.cpython-312.pyc": "b" }, /^dist\/models\/x\/__pycache__\/a\.cpython-312\.pyc: Python's bytecode is served$/);
  wrong("a name without a family", { "_astro/helper-CZLQhea1.js": "export const x = 1;\n" }, /^_astro\/helper-CZLQhea1\.js: the Service Worker takes no name and hash apart/);
  wrong("two of a family", { "_astro/worker.AAAAAAAA.js": "const another = 1;\n" }, /^_astro\/worker\.AAAAAAAA\.js and _astro\/worker\.DR4U5U7O\.js: one family/);
  wrong("worker entry exports and back-import", { "_astro/worker.DR4U5U7O.js": `${BUNDLED}export const x = 1;\n`, "_astro/kept.BDa9_jbn.js": 'import { x } from "./worker.DR4U5U7O.js";\nexport const k = x;\n' }, /worker entry exports symbols/, /imports worker entry \.\/worker\.DR4U5U7O\.js/);
  wrong("a source as it is", { "_astro/part.B1B1B1B1.js": sources["src/runtime/worker/part.js"] }, /^_astro\/part\.B1B1B1B1\.js is src\/runtime\/worker\/part\.js as it is, not bundled: a URL made with a variable copies its whole folder/);
  wrong("a file as a data: URL", { "_astro/worker.DR4U5U7O.js": `${BUNDLED}const u = "data:application/wasm;base64,AGFzbQ==";` }, /^_astro\/worker\.DR4U5U7O\.js holds a file as a data: URL \(vite\.build\.assetsInlineLimit: 0\)$/);
  wrong("a built file that is not there", { "_astro/engine.D5queIE0.zip": null }, /^src\/runtime\/built\/engine\.zip: no file of _astro\/: every built file is named once/);
  wrong("an old built file", { "_astro/simdkernel_plain.DfCGpm7G.wasm": "older" }, /^_astro\/simdkernel_plain\.DfCGpm7G\.wasm is not src\/runtime\/built\/simdkernel_plain\.wasm byte for byte/);
  // (simdkernel is no beginning of simdkernel_plain's name: each built file is looked for under its whole name)
  wrong("a built file's name that begins another's", { "_astro/simdkernel.DtNlNAG4.so": null, "_astro/simdkernel_x.DtNlNAG4.so": "so" }, /^src\/runtime\/built\/simdkernel\.so: no file of _astro\//);
  // (a built file named twice, with other bytes the second time: two files, and the two are one family besides)
  wrong("a built file twice", { "_astro/simdkernel_plain.AAAAAAAA.wasm": "older" }, /^_astro\/simdkernel_plain\.AAAAAAAA\.wasm and _astro\/simdkernel_plain\.DfCGpm7G\.wasm: one family/, /^src\/runtime\/built\/simdkernel_plain\.wasm: 2 files of _astro\/ \(/);
  wrong("a notice dropped", { "_astro/worker.DR4U5U7O.js": BUNDLED.replace("/*! Copyright", "/* Copyright") }, /^_astro\/worker\.DR4U5U7O\.js holds the code of src\/runtime\/worker\/part\.js with 0 of the 1 notices "Copyright \(c\) 2023 The authors of something/);
  wrong("a licence cut short", { "_astro/worker.DR4U5U7O.js": BUNDLED.replace("\n\t* to deal in the Software.", "") }, /with 0 of the 1 notices/);
  wrong("the code without a mark of its source", { "_astro/worker.DR4U5U7O.js": BUNDLED.replace("//#region src/runtime/worker/part.js\n", "") }, /^src\/runtime\/worker\/part\.js has 1 notices, and no file of _astro\/ is marked as holding its code/);
  {
    const tree = written("a copyright line in a // comment", { ...sources, "src/runtime/jobs.js": "// Copyright (c) 2021 Someone\nexport const J = 1;\n", ...Object.fromEntries(Object.entries(good).map(([file, text]) => [`dist/${file}`, text])) });
    const { said } = distSaid(path.join(tree, "dist"), treeOf(tree, { ...RULE }));
    assert.equal(said.length, 1, said.join(" | "));
    assert.match(said[0], /^src\/runtime\/jobs\.js: a copyright line in a comment that a bundler drops/);
  }
  {
    // (T368.1: a source that is TypeScript is a source all the same)
    const rest = Object.fromEntries(Object.entries(sources).filter(([k]) => k !== "src/runtime/jobs.js"));
    const tree = written("a copyright line in a TypeScript source", { ...rest, "src/runtime/forward.js": 'import { J } from "../jobs.ts";\nexport const F = J;\n', "src/runtime/jobs.ts": "// Copyright (c) 2021 Someone\nexport const J: number = 1;\n",
      ...Object.fromEntries(Object.entries(good).map(([file, text]) => [`dist/${file}`, text])) });
    const { said, looked } = distSaid(path.join(tree, "dist"), treeOf(tree, { ...RULE }));
    assert.equal(said.length, 1, said.join(" | "));
    assert.match(said[0], /^src\/runtime\/jobs\.ts: a copyright line in a comment that a bundler drops/);
    assert.match(looked, /none of 3 sources as it is/);
  }
  wrong("a minified worker", { "_astro/worker.DR4U5U7O.js": `${BUNDLED}${"const a=1;".repeat(600)}\n` }, /^_astro\/worker\.DR4U5U7O\.js is minified \(\d+ characters a line\)/);
  wrong("a lazy part bundled into another file", { "_astro/key.XnxXfX1x.js": null }, /^_astro\/key\.<hash>\.js is not there: key\.js was bundled into another file, and is fetched on every visit now/);
  wrong("a module of Node's asked for", { "_astro/helper.CZLQh-ea.js": 'const port = (await import("node:worker_threads")).parentPort;\n' }, /^_astro\/helper\.CZLQh-ea\.js asks for node:worker_threads: a module of Node's in a browser's file/);
  // (T448: and by its bare name, which Node takes as well; a name of Node's that is no module asked for is nothing)
  wrong("a word of Node's in a string, no import", { "_astro/helper.CZLQh-ea.js": 'export const e = "events", p = "node:path", u = { from: "url" };\n' });
  wrong("a module of Node's asked for by its bare name", { "_astro/helper.CZLQh-ea.js": 'import { parentPort } from "worker_threads";\nexport const port = parentPort;\n' }, /^_astro\/helper\.CZLQh-ea\.js asks for worker_threads: a module of Node's in a browser's file/);
  wrong("the bundler's stand-in for a module of Node's", { "_astro/__vite-browser-external.CnCWOxrk.js": "export default {};\n", "_astro/rolldown-runtime.DBMA93yC.js": "export {};\n" },
    /^_astro\/__vite-browser-external\.CnCWOxrk\.js: the bundler's stand-in for a module of Node's/, /^_astro\/rolldown-runtime\.DBMA93yC\.js: the bundler's stand-in/);
  // (T653) a checkpoint's parts left in public/models/ after the Makefile let it go, and one of the Makefile's not served
  wrong("a checkpoint left over", { "models/gone.f16.000": "", "models/gone.f16.001": "" }, /^dist\/models\/gone\.f16\.000…: no checkpoint of the Makefile's CHECKPOINTS \(a part left in public\/models\/: make models again\)$/);
  wrong("a checkpoint not served", { "models/t.f32.000": null, "models/t.f32.001": null }, /^dist\/models\/t\.f32\.000 is not there, a checkpoint of the Makefile's CHECKPOINTS$/);
  wrong("a runtime file at the root", { "worker.js": "as it was" }, /^dist\/worker\.js: nothing asks for it there \(the root holds _astro, index\.html, benchmark, decide, coi\.js, coi-test, manifest\.webmanifest, icon\.svg, icon-192\.png, icon-512\.png, models\)/);
  wrong("an archive at the root", { "engine.zip": "zip" }, /^dist\/engine\.zip: nothing asks for it there/);
  wrong("an emptied folder at the root", { "worker/.keep": "" }, /^dist\/worker: nothing asks for it there/);
  wrong("no Service Worker", { "coi.js": null }, /^dist\/coi\.js is not there$/);
  wrong("no benchmark", { "benchmark/index.html": null }, /^dist\/benchmark\/index\.html is not there$/);
  assert.deepEqual(ROOT, ["_astro", "index.html", "benchmark", "decide", "coi.js", "coi-test", "manifest.webmanifest", "icon.svg", "icon-192.png", "icon-512.png", "models"]);
  assert.throws(() => distSaid(path.join(scratch, "right", "nothing"), treeOf(path.join(scratch, "right"), { ...RULE })), /no _astro\/ in it: npm run build/);
  // (T648.5) a site heavier than GitHub Pages takes: the right build held to a line of 100 bytes, and to its own weight
  const weight = (fs.readdirSync(path.join(scratch, "right", "dist"), { recursive: true, withFileTypes: true }) as any[]).filter((entry: any) => entry.isFile())
    .reduce((sum: number, entry: any) => sum + fs.statSync(path.join(entry.parentPath, entry.name)).size, 0);
  const heavy = distSaid(path.join(scratch, "right", "dist"), treeOf(path.join(scratch, "right"), { ...RULE }), 100).said;
  assert.equal(heavy.length, 1, heavy.join(" | "));
  assert.match(heavy[0], new RegExp(`^dist/ is ${weight.toLocaleString("en")} bytes \\(0\\.0 MiB\\), more than GitHub Pages's 0\\.0 MiB: something served has to go before a model comes in$`));
  assert.deepEqual(distSaid(path.join(scratch, "right", "dist"), treeOf(path.join(scratch, "right"), { ...RULE }), weight).said, [], "a site of the line's weight is not too heavy");
  assert.equal(SITE_BYTES, 1024 ** 3);
  ok("a bundled tree's build: right, and wrong in twenty-three ways, each said in a line of its own");

  // ---- a module as a build wrote it
  const dist = path.join(scratch, "right", "dist");
  assert.equal(builtModule("forward", dist).href, pathToFileURL(path.join(dist, "_astro/forward.Dqke8pTt.js")).href);
  assert.equal((await import(builtModule("forward", dist).href)).F, 1, "what is imported is the build's file, not the sources'");
  assert.throws(() => builtModule("forwar", dist), /no _astro\/forwar\.<hash>\.js in it/);
  assert.throws(() => builtModule("lazy", dist), /no _astro\/lazy\.<hash>\.js in it/);
  assert.throws(() => builtModule("forward", path.join(scratch, "nowhere")), /no _astro\/ in it: npm run build/);
  const twice = path.join(written("two forwards", { "dist/_astro/forward.Dqke8pTt.js": "", "dist/_astro/forward.AAAAAAAA.js": "", "dist/_astro/forward-check.BBBBBBBB.js": "" }), "dist");
  assert.throws(() => builtModule("forward", twice), /2 files of _astro\/ are called forward \(forward\.AAAAAAAA\.js, forward\.Dqke8pTt\.js\)/);
  assert.equal(forwardUrl({}).href, runtimeUrl("forward.js").href, "no ENGINE_FROM: the sources");
  assert.equal(forwardUrl({ ENGINE_FROM: "sources" }).href, runtimeUrl("forward.js").href);
  assert.equal(forwardUrl({ ENGINE_FROM: "dist", ENGINE_DIST: dist }).href, pathToFileURL(path.join(dist, "_astro/forward.Dqke8pTt.js")).href);
  assert.throws(() => forwardUrl({ ENGINE_FROM: "bundle" }), /ENGINE_FROM=bundle: "dist"/);
  ok("a module as a build wrote it: the one chunk of its name, or why there is none");
}

// T445: undeclared(), what the 9th rule reads of a built file: a name read and declared nowhere, and nothing else
assert.deepEqual(undeclared("var a = 1; function f(b) { return a + b + c; }"), ["c"]);
assert.deepEqual(undeclared("const { x = y, ...z } = o; class K { v = w; m(p) { return this.v + p + x + z; } }"), ["o", "w", "y"]);
assert.deepEqual(undeclared("l: for (const i of list) { if (i) break l; } const g = function h() { return h; }; obj.prop; ({ key: 1 });"), ["list", "obj"]);
assert.deepEqual(undeclared("import { a as b } from \"./x.js\"; export { b as c }; try { b(); } catch (e) { e.at; }"), []);
// (file-wide, not by scope: a name one function declares hides another's reading it with no declaration, as said)
assert.deepEqual(undeclared("function f() { let t = 1; return t; } function g() { return t; }"), []);
ok("undeclared() counts a file's names read and declared nowhere: not a property, a key, a label, a function's own name; file-wide, not by scope");
fs.rmSync(scratch, { recursive: true, force: true });
console.log("dist-rules-check: ok");
