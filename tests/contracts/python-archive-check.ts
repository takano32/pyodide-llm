// tests/contracts/python-archive-check.ts (T367.2, in tests/python-files-check.mjs's place)
// The site's Python goes to a visitor as two archives (scripts/python_archive.py: engine.zip, converter.zip), which the worker
// fetches whole and unpacks in Pyodide. Three things are held here, each alone:
//
//   (1) the builder, on a made-up folder of sources: what goes in (a module's window and every .py under its package's
//       folder, and nothing else of the folder), in which order, with which dates, modes and compression; and that the
//       same sources give the same bytes whatever the files' dates and modes are;
//   (2) this tree's archives: what is in them is what the tools walk and place (tests/tree.ts: a tool in Node reads no
//       archive), byte for byte; every .py of the sources' folder is in one of them (a file that is nobody's would be
//       fetched by no one, and the page would fail at an import where every test in Node passes); two builds are the
//       same bytes; and an archive that lies built in the tree is the one its sources make now (an old one beside new
//       sources is what a server of public/ would hand out). What python-files-check held of the sources stays: a
//       package has an __init__.py, and its parts import by the package's own name;
//   (3) the worker's way with them (src/runtime/worker/pyodide.js and convert.js, in a vm: tests/worker/worker-harness.ts): what it
//       asks for and at which address, what it says when the archive is not there, that the converter's archive is asked
//       for when a model is first converted and not before, on a stand-in of Pyodide; and with the real Pyodide, that
//       what it unpacks is found by `import`, with the sources' bytes.
//
//   node tests/contracts/python-archive-check.ts       (PYTHON=.venv/bin/python; about three seconds)
import assert from "node:assert/strict";
import { execFileSync, spawnSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
const zlib = (await import("node:zlib" as string)).default;
import { loadPyodide } from "pyodide";
import { RULE, treeOf } from "../tree.ts";
import { workerHarness } from "../worker/worker-harness.ts";
import { workerScripts } from "../worker/worker-source.ts";

const root = fileURLToPath(new URL("../..", import.meta.url));
const python = process.env.PYTHON ?? "python3";
const work = path.join(root, ".tmp", "python-archive-check");
fs.rmSync(work, { recursive: true, force: true });
const ok = (line: string) => console.log(`ok: ${line}`);
// an archive's name -> its module (the builder's own table is ARCHIVES of scripts/python_archive.py; the walk is tests/tree.ts's)
const ARCHIVES: Record<string, string> = { "engine.zip": "llm", "converter.zip": "llama2_convert" };

/** scripts/python_archive.py of this tree: the archives of a folder of sources, written into another */
function build(sources: string, out: string): Record<string, any> {
  execFileSync(python, [path.join(root, "scripts", "python_archive.py"), sources, out], { stdio: ["ignore", "pipe", "inherit"] });
  return Object.fromEntries(Object.keys(ARCHIVES).map((name) => [name, fs.readFileSync(path.join(out, name))]));
}

/** A zip's entries as its central directory lists them: { name, method, time, date, system, mode, data, packed } */
function entriesOf(zip: any) {
  const end = zip.lastIndexOf(Buffer.from([0x50, 0x4b, 0x05, 0x06]));
  assert.ok(end >= 0, "no end of a central directory: not a zip");
  const count = zip.readUInt16LE(end + 10);
  let at = zip.readUInt32LE(end + 16);
  const entries: { name: string; method: number; time: number; date: number; system: number; mode: number; data: any; packed: any; local: number }[] = [];
  for (let i = 0; i < count; i++) {
    assert.equal(zip.readUInt32LE(at), 0x02014b50, "an entry of the central directory");
    const named = zip.readUInt16LE(at + 28), extra = zip.readUInt16LE(at + 30), comment = zip.readUInt16LE(at + 32), local = zip.readUInt32LE(at + 42);
    const packedSize = zip.readUInt32LE(at + 20), size = zip.readUInt32LE(at + 24), method = zip.readUInt16LE(at + 10);
    const begins = local + 30 + zip.readUInt16LE(local + 26) + zip.readUInt16LE(local + 28);
    const packed = zip.subarray(begins, begins + packedSize);
    const data = method === 8 ? zlib.inflateRawSync(packed) : Buffer.from(packed);
    assert.equal(data.length, size);
    assert.equal(zlib.crc32(data), zip.readUInt32LE(at + 16), "an entry's CRC-32");
    entries.push({ name: zip.toString("utf8", at + 46, at + 46 + named), method, time: zip.readUInt16LE(at + 12), date: zip.readUInt16LE(at + 14),
      system: zip[at + 5], mode: zip.readUInt32LE(at + 38) >>> 16, data, packed, local });
    at += 46 + named + extra + comment;
  }
  return entries;
}

// ---- (1) the builder, on a made-up folder
{
  const sources = path.join(work, "made-up", "sources");
  // a text that deflates to fewer bytes at level 9 than at the usual 6 (the check of the level needs one that does)
  let seed = 7;
  const word = () => ["alpha", "beta", "gamma", "delta", "tensor", "layer", "norm", "head", "plan", "rows"][(seed = (seed * 1103515245 + 12345) >>> 0) % 10];
  const long = Array.from({ length: 30000 }, (_, i) => `${word()}_${word()} = ${word()}(${word()}, ${i % 97})\n`).join("");
  const files: Record<string, string> = {
    "llm.py": "import engine\n",
    "engine/__init__.py": "PARTS = True\n",
    "engine/b.py": "B = 2\n",
    "engine/a.py": long,
    "engine/deep/c.py": "C = 'ふじ'\n",
    // what is in the package's folder and is no source
    "engine/__pycache__/a.cpython-313.pyc": "\0compiled",
    "engine/__pycache__/trap.py": "raise SystemExit('a .py of a __pycache__')\n",
    "engine/notes.txt": "not Python\n",
    "engine/a.py.orig": "an editor's copy\n",
    "llama2_convert.py": "import convert\n",
    "convert/__init__.py": "",
    "convert/x.py": "X = 1\n",  // (T3155.1.3 normalizes line endings and strips comments in-memory)
    // Python that is no module's part
    "stray.py": "raise SystemExit('nobody asked')\n",
    "tests/test_a.py": "def test_a(): pass\n",
    "convert_old/y.py": "Y = 0\n",
  };
  for (const [name, text] of Object.entries(files)) {
    fs.mkdirSync(path.dirname(path.join(sources, name)), { recursive: true });
    fs.writeFileSync(path.join(sources, name), text);
  }
  const first = build(sources, path.join(work, "made-up", "one"));
  const expected: Record<string, string[]> = {
    "engine.zip": ["engine/__init__.py", "engine/a.py", "engine/b.py", "engine/deep/c.py", "llm.py"],
    "converter.zip": ["convert/__init__.py", "convert/x.py", "llama2_convert.py"],
  };
  for (const [name, names] of Object.entries(expected)) {
    const entries = entriesOf(first[name]);
    assert.deepEqual(entries.map((entry) => entry.name), names, `${name} holds the module's window and every .py under its package's folder, in the order of their names, and nothing else`);
    assert.deepEqual([...entries].sort((a, b) => a.local - b.local).map((entry) => entry.name), names, `${name}'s files lie in the order of their names`);
    for (const entry of entries) {
      assert.ok(entry.data.equals(Buffer.from(files[entry.name])), `${name}: ${entry.name} has the source's bytes`);
      // (a zip's date: years since 1980 << 9 | month << 5 | day; its time: 0 is midnight)
      assert.deepEqual([entry.date, entry.time], [(0 << 9) | (1 << 5) | 1, 0], `${name}: ${entry.name} is dated 1980-01-01 00:00:00`);
      assert.equal(entry.method, 8, `${name}: ${entry.name} is deflated`);
      assert.deepEqual([entry.system, entry.mode], [3, 0o100644], `${name}: ${entry.name} is a file of mode 644, as of Unix`);
    }
  }
  // deflate at level 9: Python's own zlib at 9 gives the entry's bytes, and at 6 (zipfile's own choice) it gives more
  const sizes = JSON.parse(execFileSync(python, ["-c",
    "import json, sys, zlib\ndata = open(sys.argv[1], 'rb').read()\ndef size(level):\n    c = zlib.compressobj(level, zlib.DEFLATED, -15)\n    return len(c.compress(data) + c.flush())\nprint(json.dumps([size(9), size(6)]))",
    path.join(sources, "engine/a.py")]).toString());
  assert.ok(sizes[0] < sizes[1], `the made-up text deflates to as many bytes at level 6 as at 9 (${sizes}): it shows no level`);
  assert.equal(entriesOf(first["engine.zip"]).find((entry) => entry.name === "engine/a.py")!.packed.length, sizes[0], "engine/a.py is deflated at level 9");

  // the same sources, other dates and modes on the disk, another day: the same bytes
  for (const name of Object.keys(files)) fs.utimesSync(path.join(sources, name), new Date("2031-05-06T07:08:09Z"), new Date("2031-05-06T07:08:09Z"));
  fs.chmodSync(path.join(sources, "engine/b.py"), 0o755);
  fs.chmodSync(path.join(sources, "llama2_convert.py"), 0o600);
  const second = build(sources, path.join(work, "made-up", "two"));
  for (const name of Object.keys(ARCHIVES)) assert.ok(first[name].equals(second[name]), `${name} is other bytes when its sources' dates and modes on the disk are others`);
  // and other sources, other bytes: one byte more in a part
  fs.appendFileSync(path.join(sources, "convert/x.py"), "Y = 2\n");
  const third = build(sources, path.join(work, "made-up", "three"));
  assert.ok(!first["converter.zip"].equals(third["converter.zip"]) && first["engine.zip"].equals(third["engine.zip"]), "a part's change changes its own archive and no other");
  ok("the builder, on a made-up folder: a window and its package's .py files alone, by name, dated 1980-01-01, mode 644, deflate 9; the same bytes from the same sources");
}

// ---- (2) this tree's archives
const tree = treeOf(), where = `${tree.folders.python}/`;
const made = build(tree.python(), path.join(work, "tree"));
{
  const walked = Object.fromEntries(Object.entries(ARCHIVES).map(([name, module]) => [name, tree.pythonFiles(module)]));
  assert.deepEqual(Object.values(ARCHIVES).sort(), Object.keys(RULE.packages).sort(), "the archives are of the modules the tools walk (tests/tree.json)");
  const excludedPy: string[] = JSON.parse(execFileSync(python, ["-c",
    "import json, sys; sys.path.insert(0, 'scripts'); import python_archive; print(json.dumps(sorted(python_archive.ARCHIVE_EXCLUDED_MODULES)))"]).toString());
  const excludedSet = new Set(excludedPy);
  for (const [name, files] of Object.entries(walked)) {
    const entries = entriesOf(made[name]);
    const expectedFiles = [...files].filter((f: string) => !excludedSet.has(f)).sort();
    assert.deepEqual(entries.map((entry) => entry.name), expectedFiles, `${name} is not the wired files the tools walk and place (tests/tree.ts minus ARCHIVE_EXCLUDED_MODULES)`);
    for (const entry of entries) {
      const raw = fs.readFileSync(tree.python(entry.name));
      assert.ok(entry.data.length <= raw.length, `${name}: ${entry.name} stripped archive bytes (${entry.data.length}) exceed source bytes (${raw.length})`);
    }
    // what python-files-check held of the sources: the parts are one package with an __init__.py, named by its own name
    const [window, ...parts] = files;
    assert.equal(window, `${ARCHIVES[name]}.py`);
    const folders = new Set((parts as string[]).map((part) => part.split("/")[0]));
    assert.ok(folders.size === 1, `${ARCHIVES[name]}'s parts are in more than one folder, or in none`);
    for (const folder of folders) assert.ok(parts.includes(`${folder}/__init__.py`), `${folder}/ has no __init__.py`);
    for (const part of parts as string[]) {
      assert.equal(fs.readFileSync(tree.python(part), "utf8").match(/^from \.+\w* import|^import \./m), null, `${part} imports by a relative name`);
    }
  }
  const FEATURE_PKG_PREFIXES = ["benchmark/", "gpu/", "ui/"];
  const allPy = (fs.readdirSync(tree.python(), { recursive: true }) as string[]).map((name) => name.split(path.sep).join("/"))
    .filter((name: string) => name.endsWith(".py") && !name.includes("__pycache__")).sort();
  const there = allPy.filter((name: string) => !FEATURE_PKG_PREFIXES.some((prefix) => name.startsWith(prefix)));
  assert.deepEqual(Object.values(walked).flat().sort(), there, `a .py file of ${where} is in no archive (a module's window, or a file under its package's folder), or in two`);
  const again = build(tree.python(), path.join(work, "tree-again"));
  for (const name of Object.keys(ARCHIVES)) assert.ok(made[name].equals(again[name]), `${name}: two builds of the same sources are other bytes`);
  // an archive that lies built in the tree (npm run build, npm run dev and make python build them) is today's
  const beside = [];
  for (const name of Object.keys(ARCHIVES)) {
    // (beside what is served as it is, or among the built files: wherever this tree's scripts/python_archive.py writes them)
    const built = [tree.served(name, { maybe: true }), tree.built(name, { maybe: true })].find((file) => fs.existsSync(file));
    if (!built) continue;
    assert.ok(fs.readFileSync(built).equals(made[name]), `${path.relative(root, built)} is not what python_archive.py makes of ${where} now: an old archive beside newer sources (make python)`);
    beside.push(path.relative(root, built));
  }
  // and they are built wherever the site is: when a build or the development server starts, and again as a .py changes
  // under that server (T433: vite.config.ts's plugin; a site without them says "Could not fetch engine.zip: 404" and
  // nothing in Node would have said so)
  const { default: config } = await import(pathToFileURL(path.join(root, "vite.config.ts")).href);
  const plugin = config.plugins?.flat().find((one: { name?: string }) => one?.name === "python-archives");
  assert.ok(plugin && typeof plugin.buildStart === "function" && typeof plugin.configureServer === "function",
    "vite.config.ts has no plugin that makes the archives when a build or the development server starts");
  // the build's own scripts find the sources where they are: run with no arguments from another folder, each gets past
  // its imports to its missing argument (tests/unit/test_convert_hf.py imports the converter itself, by pytest's path)
  for (const script of ["scripts/convert_hf.py", "scripts/quantize.py"]) {
    const said = spawnSync(python, [path.join(root, script)], { cwd: work, encoding: "utf8", env: { ...process.env, PYTHONPATH: "", PYTHONDONTWRITEBYTECODE: "1" } }).stderr;
    assert.ok(/IndexError|the following arguments are required/.test(said) && !/ModuleNotFoundError|ImportError/.test(said), `${script} does not find the Python it imports: ${said.trim().split("\n").pop()}`);
  }
  ok(`this tree's archives hold the ${there.length} Python files of ${where} that the tools walk (${Object.entries(walked).map(([name, files]) => `${name}: ${files.length} files, ${made[name].length} bytes`).join("; ")}); ` +
    (beside.length ? `${beside.join(" and ")} ${beside.length > 1 ? "are" : "is"} those bytes` : "none is built in the tree now"));
}

// ---- (3) the worker's way with them
{
  const { context, run, requests, fresh } = workerHarness();
  assert.equal(requests.length, 0, "the worker asked for something as its modules ran");
  context.location.search = "?v=0123abc";
  // the address an archive is asked for at: the built file by its own name (the bundler gives it a name with a hash),
  // with nothing of the worker's ?v=
  const asked = (name: string) => pathToFileURL(tree.built(name, { maybe: true })).href;
  const last = (url: string) => url.slice(url.lastIndexOf("/") + 1);
  const answers = (bytes: Uint8Array) => (url: string, _init?: unknown) => (Object.keys(ARCHIVES).some((name) => url === asked(name)) ? new Response(bytes as BodyInit) : new Response("", { status: 404 }));

  // what is asked for: the archive, once; its bytes whole
  fresh(answers(made["engine.zip"]));
  // (T367.4: an archive is fetched as every built file is, by built.js's built(); its body is the caller's to read)
  const archive = (name: string, signal?: AbortSignal) => run("built")(name, signal).then((res: Response) => res.arrayBuffer());
  const came = await archive("engine.zip");
  assert.deepEqual(requests.map(({ url, method }) => `${method} ${url}`), [`GET ${asked("engine.zip")}`]);
  assert.ok(Buffer.from(came).equals(made["engine.zip"]), "the archive's bytes, whole");
  // an archive that is not there: the words a file of the site has when it cannot be fetched
  fresh(() => new Response("", { status: 404 }));
  // (as these checks have the files, they are of no build: the 404 of one that is, is tests/contracts/updated-check.ts's)
  await assert.rejects(archive("engine.zip"), { message: "Could not fetch engine.zip: 404" });
  // a load that was cancelled: the fetch is the load's to stop
  const cancelled = new AbortController();
  fresh(() => "hang");
  const waiting = archive("converter.zip", cancelled.signal);
  cancelled.abort();
  await assert.rejects(waiting, { name: "AbortError" });
  assert.equal(requests[0].signal, cancelled.signal);

  // placed: unpacked as a zip, into the folder Pyodide is in (no other folder is named); nothing where the archive did not come
  const unpacked: unknown[][] = [];
  const standIn = { unpackArchive: (...given: unknown[]) => { unpacked.push(given); } };
  await run("placePython")(standIn, Promise.resolve(came), "engine.zip");
  assert.equal(unpacked.length, 1);
  assert.deepEqual([unpacked[0][0] === came, ...unpacked[0].slice(1)], [true, "zip"], "placePython() unpacks the bytes it was given as a zip, where Pyodide is");
  await assert.rejects(run("placePython")(standIn, Promise.reject(new Error("Could not fetch engine.zip: 404"))), { message: "Could not fetch engine.zip: 404" });
  assert.equal(unpacked.length, 1, "something was unpacked of an archive that did not come");
  // an archive that came and cannot be read: said by its name, with what Pyodide said kept as the cause (T432)
  const unreadable = { unpackArchive: () => { throw new Error("ReadError: /tmp/tmpx is not a zip file"); } };
  const said = await run("placePython")(unreadable, Promise.resolve(came), "converter.zip").catch((error: any) => error);
  assert.equal(said.message, "Could not read converter.zip: the file did not arrive whole. Reload the page to try again.");
  assert.match(said.cause.message, /not a zip file/);

  // the converter: asked for by the first conversion and not before, after jinja2 was asked of Pyodide, imported once
  // it is placed and jinja2 came (T640.14: jinja2 is waited for as NumPy is); the second conversion asks for nothing
  const told: string[] = [];
  const pyodide: { version: string; jinjaCame?: () => void; unpackArchive: (bytes: ArrayBuffer, format: string) => void; loadPackage: (name: string) => Promise<void>; pyimport: (name: string) => { name: string; destroy(): void } } = {
    version: "314.0.7",
    unpackArchive: (bytes, format) => { told.push(`unpack ${format} of ${bytes.byteLength} bytes`); setTimeout(() => pyodide.jinjaCame?.(), 30); },
    // (jinja2 comes late: only after the converter's archive is unpacked)
    loadPackage: (name) => { told.push(`loadPackage ${name}`); return new Promise<void>((resolve) => { pyodide.jinjaCame = resolve; }); },
    pyimport: (name) => { told.push(`import ${name}`); return { name, destroy() {} }; },
  };
  context.stand = { pyodide };
  run("pyodide = stand.pyodide; llama2_convert = undefined;");
  fresh((url: string, init?: unknown) => { told.push(`fetch ${last(url)}`); return answers(made["converter.zip"])(url, init); });
  assert.equal(requests.length, 0);
  const load = new AbortController();
  const converter = await run("converter")(load.signal, true);
  assert.equal(converter.name, "llama2_convert");
  assert.equal(run("llama2_convert"), converter);
  assert.deepEqual(told, ["loadPackage jinja2", `fetch ${last(asked("converter.zip"))}`, `unpack zip of ${made["converter.zip"].length} bytes`, "import llama2_convert"],
    "jinja2 is asked for first, the archive fetched and unpacked meanwhile, and the converter imported once both are there");
  assert.deepEqual(requests.map(({ url, signal }) => [url, signal === load.signal]), [[asked("converter.zip"), true]], "one request, the load's to cancel");
  told.length = 0;
  assert.equal(await run("converter")(load.signal, true), converter);
  assert.deepEqual([told, requests.length], [[], 1], "the second conversion fetched or placed the converter again");
  // a converter that did not come: the conversion fails with the fetch's words, and the next one asks again
  run("llama2_convert = undefined;");
  fresh(() => new Response("", { status: 503 }));
  await assert.rejects(run("converter")(load.signal, true), { message: "Could not fetch converter.zip: 503" });
  assert.equal(run("llama2_convert"), undefined);
  // (T640.14) and a jinja2 that did not come fails the conversion with the words of a step of Pyodide's
  // (another Pyodide: a load that came is kept for the one it came to)
  context.stand = { pyodide: { ...pyodide, loadPackage: () => Promise.reject(new Error("the CDN said no")) } };
  run("pyodide = stand.pyodide;");
  fresh((url: string, init?: unknown) => answers(made["converter.zip"])(url, init));
  await assert.rejects(run("converter")(load.signal, true), { message: "the CDN said no" });
  // where no template is read (a vocabulary, a kept model's blocks widened), jinja2 is not asked for
  told.length = 0;
  assert.equal(await run("converter")(load.signal), run("llama2_convert"));
  assert.ok(!told.includes("loadPackage jinja2"), "a converter for no conversion asked for jinja2");

  // who names the archives: init() the engine's, converter() the converter's, and convert() alone calls converter().
  // (T462: init() runs in Node on a made-up Pyodide, tests/worker/worker-init-check.ts, and in a browser, tests/browser/e2e.ts; here its
  // text says that the one archive it names is the engine's, asked for before Pyodide is waited for.)
  // (the worker's window and its modules: not the table of the built files, which names every one of them, T367.3)
  const sources: Record<string, string> = Object.fromEntries(workerScripts(tree).filter(({ url }) => /\/worker(\.(js|ts)$|\/)/.test(url.pathname)).map(({ name, source }) => [name, source]));
  const naming = (pattern: RegExp) => Object.entries(sources).filter(([, source]) => pattern.test(source)).map(([name]) => name);
  // (T368.3: head, a function's first line as a pattern: the scripts are the sources with their types blanked, which
  // leaves spaces where a parameter's type was)
  const body = (source: string, head: RegExp) => { const from = source.search(head); assert.ok(from >= 0, `no ${head}`); return source.slice(from, source.indexOf("\n}\n", from)); };
  // (the names as the code says them, in quotes: the comments name them too)
  assert.deepEqual(naming(/"engine\.zip"/), ["runtime"]);
  assert.deepEqual(naming(/"converter\.zip"/), ["convert"]);
  assert.match(body(sources.runtime, /^async function init\(search *, starts *\) \{$/m), /built\("engine\.zip"\)[^]*await pyodideSteps\([^]*await placePython\(pyodide, engine, "engine\.zip"\);\s*llm = pyodide\.pyimport\("llm"\);/,
    "init() asks for the engine's archive before it waits for Pyodide, and places it before it imports the engine");
  assert.equal(Object.values(sources).join("\n").match(/"converter\.zip"/g)?.length, 1);
  assert.match(body(sources.convert, /^async function converter\(signal *, templates *= false\) \{$/m), /"converter\.zip"/);
  assert.deepEqual(Object.entries(sources).flatMap(([name, source]) => [...source.matchAll(/\bconverter\(/g)].map(() => name)).sort(), ["convert", "convert", "load", "translate"],
    "converter() is called in three places: a conversion, (T363.5) a checkpoint of llama.cpp's blocks where NumPy computes, whose readers are the converter's, and (T648.4) a translation model, whose vocabularies the converter reads");
  assert.match(body(sources.convert, /^async function convert\(model *, signal *, id *(?:, *prefetched *)?\) \{$/m), /if \(kept && !kept\.miss\) \{\s*return [^]*?\}\s*const keptMiss = [^]*?await converter\(signal, true\);/,
    "convert() asks for the converter only once the model is not among the kept ones");
  assert.ok(!/\.py\b[^"'`\n]*\$\{self\.location\.search\}|python\.js/.test(Object.values(sources).join("\n")), "the worker still fetches a .py or python.js");
  ok("the worker asks for an archive as a built file, says the fetch's words where it is not there, unpacks it where Pyodide is; the converter's on the first conversion alone");

  // the real Pyodide: what the worker unpacks is where `import` finds it, with the sources' bytes
  const real = await loadPyodide();
  fresh((url: string) => new Response(made[last(url).split("?")[0]] as BodyInit));
  const spent: Record<string, number> = {};
  for (const [name, module] of Object.entries(ARCHIVES)) {
    const began = performance.now();
    await run("placePython")(real, archive(name), name);
    spent[name] = performance.now() - began;
    // (the window and the package are asked for by name, which runs none of them: the parts import NumPy, which is not here)
    const found = (name: string) => real.runPython(`import importlib.util\nspec = importlib.util.find_spec(${JSON.stringify(name)})\nspec and spec.origin`);
    const home = path.posix.dirname(found(module) ?? "");
    assert.equal(found(module), `${home}/${module}.py`, `import does not find ${module} of ${name}`);
    assert.equal(found(RULE.packages[module]), `${home}/${RULE.packages[module]}/__init__.py`, `import does not find the package of ${name}`);
    const entryByName = new Map(entriesOf(made[name]).map((e) => [e.name, e.data]));
    for (const [file, expectedBytes] of entryByName) {
      assert.ok(Buffer.from(real.FS.readFile(`${home}/${file}`)).equals(expectedBytes), `${file} was unpacked to other bytes`);
    }
  }
  assert.deepEqual(requests.map(({ url }) => url.slice(url.lastIndexOf("/") + 1)), [last(asked("engine.zip")), last(asked("converter.zip"))]);
  // T432: what the real Pyodide refuses (half an archive, a page of HTML in its place) is said in the worker's sentence
  const whole = new Uint8Array(made["engine.zip"]);
  for (const [what, bytes] of [["half an archive", whole.slice(0, whole.length >> 1)], ["a page", new TextEncoder().encode("<!doctype html><title>404</title>")]] as const) {
    await assert.rejects(run("placePython")(real, Promise.resolve(bytes), "engine.zip"),
      { message: "Could not read engine.zip: the file did not arrive whole. Reload the page to try again." }, what);
  }
  ok(`in Pyodide ${real.version}: the two archives unpacked by the worker's own functions are found by import, with the sources' bytes (${Object.entries(spent).map(([name, ms]) => `${name} in ${ms.toFixed(1)} ms`).join(", ")})`);
}

fs.rmSync(work, { recursive: true, force: true });
console.log("python-archive-check: ok");
// (T384: Node may stand still in process.exit() right after heavy work; a moment first)
setTimeout(() => process.stdout.write("", () => process.exit(0)), 200);
