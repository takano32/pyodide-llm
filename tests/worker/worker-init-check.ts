// T462: the model's worker's start (src/runtime/worker/runtime.ts's init(), asked for by runtimeAsked()) run whole in
// Node, which no check did: the others set by hand what init() sets. The worker runs in tests/worker/worker-harness.ts's vm on
// its made-up network: data.jsdelivr.com answers the version of Pyodide, engine.zip is made-up bytes (the made-up Pyodide
// reads none of it, and the deploy's light suite runs before the build makes the archives), this tree's kernels
// (src/runtime/built/, `make kernels`) come from the disk, and every other request is a 404 (pyodide-lock.json: no
// wheel read ahead). The two modules a
// browser imports from elsewhere are handed in (runtimeAsked(search, starts)): a made-up Pyodide, which writes down what
// it is asked (the archive it unpacks, the files written into it, the module imported, NumPy), and forward.ts as Node
// imports it, or a forward.ts that does not come.
//   - init() reads the URL's switches, resolves the version, starts Pyodide by its loader's URL, unpacks engine.zip,
//     imports llm, writes the two kernels for Python beside it, and compiles the plain kernels of forward.ts
//     (no shared ones: the vm is not cross-origin isolated);
//   - where forward.ts does not come, the engine runs on NumPy: no kernels of forward.ts, and the console says why;
//   - runtimeAsked() starts it once: a second load is the same promise;
//   - T641.8: the two the worker began as its modules were imported, it begins in init(), with its first load: the
//     adapter asked for (none, one that cannot be asked for, one that is not what one is, one without a key: T380.2's,
//     out of tests/worker/worker-parts-check.ts), and the Cache API of an earlier version of the page deleted.
// Not held here: STARTS's own catch of forward.ts (the failure handed in is the check's: tests/contracts/updated-check.ts holds that
// catch's text), the switches but hfParts (hfConnections, wide, gpuTest, bench), the shared kernels of a cross-origin
// isolated page, the kernels of a 64-bit memory as they are kept, and blockKernels(). Pyodide's real start is trodden
// by the browsers (tests/browser/e2e.ts).
//   node tests/worker/worker-init-check.ts
import assert from "node:assert/strict";
import fs from "node:fs";
import { fileURLToPath } from "node:url";
import { workerHarness } from "./worker-harness.ts";
import { runtimeUrl } from "../tree.ts";

const VERSION = "314.0.7";
// (engine.zip's bytes as this network has them)
const ARCHIVE = new Uint8Array(4096).map((_, i) => i % 251);
const forward = await import(runtimeUrl("forward.ts"));

// a made-up Pyodide: what the worker asks of it, written down
function madeUpPyodide() {
  const asked: { loader: string[]; packages: any[]; unpacked: [number, string][]; written: [string, number][]; imported: string[] } = { loader: [], packages: [], unpacked: [], written: [], imported: [] };
  const module = { marker: "llm" };
  const loaded = {
    version: VERSION,
    loadPackage: async (names: any, options: any) => { asked.packages.push([names, options]); },
    unpackArchive: (bytes: ArrayBufferView, format: string) => { asked.unpacked.push([bytes.byteLength, format]); },
    FS: { writeFile: (path: string, data: Uint8Array) => { asked.written.push([path, data.length]); } },
    pyimport: (name: string) => { asked.imported.push(name); return module; },
  };
  const importer = async (url: string) => { asked.loader.push(url); return { loadPyodide: async () => loaded }; };
  return { asked, module, importer };
}

// a worker on the made-up network: the version, and the built files from the disk
function started(gpu: boolean | Record<string, unknown> = false) {
  const harness = workerHarness({ gpu });
  harness.fresh((url: string) => {
    if (url === "https://data.jsdelivr.com/v1/packages/npm/pyodide/resolved?specifier=latest") return Response.json({ version: VERSION });
    if (url.endsWith("/built/engine.zip")) return new Response(ARCHIVE);
    if (url.startsWith("file:")) {
      const file = fileURLToPath(url);
      return fs.existsSync(file) ? new Response(fs.readFileSync(file)) : new Response("", { status: 404 });
    }
    return new Response("", { status: 404 });
  });
  return harness;
}

// ---- the whole start, with forward.ts
{
  const { run, requests } = started();
  const { asked, module, importer } = madeUpPyodide();
  const starts = { pyodide: importer, forward: async () => forward };
  const first = run("runtimeAsked")("?hfParts=16", starts);
  assert.equal(run("runtimeAsked")("?hfParts=16", starts), first, "runtimeAsked() starts the runtime once: a second load waits on the same promise");
  await first;
  assert.deepEqual(asked.loader, [`https://cdn.jsdelivr.net/pyodide/v${VERSION}/full/pyodide.mjs`], "Pyodide's loader by its URL, of the version jsDelivr said");
  // (the options are the vm's object: compared as text)
  assert.equal(JSON.stringify(asked.packages), JSON.stringify([["numpy", { checkIntegrity: false }]]), "NumPy, fetched without integrity (the owner's choice, 2026-09-28)");
  assert.deepEqual(asked.unpacked, [[ARCHIVE.length, "zip"]], "engine.zip, unpacked whole");
  assert.deepEqual(asked.imported, ["llm"], "the engine's window imported");
  assert.deepEqual(asked.written.map(([path]) => path), ["/home/pyodide/simdkernel.so"], "the kernels for Python, beside it (T644.2: no relaxed module)");
  assert.equal(run("llm"), module);
  assert.equal(run("pythonKernels"), "/home/pyodide/simdkernel.so");
  assert.equal(run("forwardModule"), forward, "forward.ts as it was handed in");
  assert.ok(run("jsKernels")?.plain, "the plain kernels of forward.ts compiled");
  assert.ok(!run("sharedKernels"), "and no shared ones where the page is not cross-origin isolated");
  assert.equal(run("hfPartBytes"), 16 * 1024 * 1024, "the URL's switches read");
  assert.ok(typeof run("pyodideAt") === "number" && run("pyodide").version === VERSION);
  assert.ok(!requests.some(({ url }) => url.endsWith("forward.ts")), "forward.ts is not fetched: it is the one handed in");
}
console.log("worker-init-check: init() resolves Pyodide's version, starts it by its loader's URL, unpacks engine.zip, writes the kernels for Python and compiles forward.ts's");

// ---- forward.ts that does not come: the engine runs on NumPy
{
  const { run } = started();
  const { importer } = madeUpPyodide();
  const warned: string[] = [], warn = console.warn;
  console.warn = (line: unknown) => warned.push(String(line));
  try {
    await run("runtimeAsked")("", { pyodide: importer, forward: async () => { throw new TypeError("Failed to fetch dynamically imported module"); } });
  } finally {
    console.warn = warn;
  }
  assert.equal(run("jsKernels"), null, "no kernels of forward.ts");
  assert.ok(run("llm"), "and the engine's Python there, which runs on NumPy");
  assert.ok(warned.some((line) => line.startsWith("kernels: forward.js and its kernels did not start") && line.endsWith("the engine runs NumPy")),
    `the console says why: ${JSON.stringify(warned)}`);
}
console.log("worker-init-check: where forward.ts does not come, the engine runs on NumPy and the console says why");

// ---- T641.8: the adapter and the old Cache API, asked for by init() and not as the modules are imported
{
  const asked: string[] = [], deleted: string[] = [];
  const { run, context } = started({ requestAdapter: async () => { asked.push("adapter"); return null; } } as any);
  context.caches = { delete: async (name: string) => { deleted.push(name); return true; } };
  // (the worker's modules have run: nothing of the two yet)
  assert.equal(run("adapterAsked"), undefined, "no adapter is asked for as the worker's modules are imported (T641.8)");
  assert.deepEqual([asked, deleted], [[], []], "nothing asked of the GPU or the Cache API before the first load");
  const { importer } = madeUpPyodide();
  const first = run("runtimeAsked")("", { pyodide: importer, forward: async () => forward });
  // (init()'s first statements, before it awaits anything: the load that follows waits on adapterAsked)
  assert.deepEqual(asked, ["adapter"], "init() asks for the adapter before it awaits anything");
  assert.deepEqual(deleted, ["models-v1"], "and deletes what an earlier version of the page stored");
  await first;
  assert.deepEqual([asked, deleted], [["adapter"], ["models-v1"]], "once, whatever the loads after");
}

// T380.2 (out of tests/worker/worker-parts-check.ts): what fails as the adapter is asked for was silent: an adapter that cannot
// be asked for, and a device with no key (in this vm no module can be imported later, which is such a failure)
{
  const begun = async (gpu: any) => {
    const warn = console.warn, said: string[] = [];
    console.warn = (...words) => said.push(words.join(" "));
    try {
      const { run } = started(gpu);
      const { importer } = madeUpPyodide();
      await run("runtimeAsked")("", { pyodide: importer, forward: async () => forward });
      await run("adapterAsked");
      return { said, adapter: JSON.parse(JSON.stringify(run("gpuAdapter"))) };
    } finally {
      console.warn = warn;
    }
  };
  // no adapter here: nothing failed, and nothing is said
  assert.deepEqual(await begun({ requestAdapter: async () => null }), { said: [], adapter: null });
  // the asking itself fails
  assert.deepEqual(await begun({ requestAdapter: () => Promise.reject(new Error("the GPU process is gone")) }),
    { said: ["gpu: the adapter could not be asked for (Error: the GPU process is gone): no GPU on this visit"], adapter: null });
  // an adapter that is not what one is
  const odd = await begun({ requestAdapter: async () => ({}) });
  assert.equal(odd.adapter, null);
  assert.match(odd.said.join("|"), /^gpu: the adapter could not be asked for \(TypeError: [^|]+\): no GPU on this visit$/);
  // an adapter, and no key of it: the adapter stands, without one
  const keyless = await begun({ requestAdapter: async () => ({ limits: { maxStorageBufferBindingSize: 1 << 27, maxBufferSize: 1 << 28 }, info: { isFallbackAdapter: false } }) });
  assert.deepEqual(keyless.adapter, { fallback: false, limits: { maxStorageBufferBindingSize: 1 << 27, maxBufferSize: 1 << 28 }, packed: false });
  assert.match(keyless.said.join("|"), /^gpu: no key of this device \([^|]+\): what the page kept of it is not used$/);
  // a fallback adapter: said to be one
  const fallback = await begun({ requestAdapter: async () => ({ limits: { maxStorageBufferBindingSize: 1, maxBufferSize: 2 }, info: { isFallbackAdapter: true } }) });
  assert.equal(fallback.adapter.fallback, true, "a fallback adapter is taken for one");
}
console.log("worker-init-check: init() asks for the adapter and deletes the old Cache API before it awaits anything (none as the modules are imported); an adapter that cannot be asked for and a device without a key are said on the console");

// ---- T1324: runtimeAsked() transient failure clears cached promise and recovers on retry
{
  const { run } = started();
  const { importer } = madeUpPyodide();
  let attempts = 0;
  const flakyImporter = async (url: string) => {
    attempts += 1;
    if (attempts === 1) throw new Error("transient network drop");
    return importer(url);
  };
  const starts = { pyodide: flakyImporter, forward: async () => forward };
  const p1 = run("runtimeAsked")("", starts);
  const p2 = run("runtimeAsked")("", starts);
  assert.equal(p1, p2, "concurrent callers during a failing init share the same in-flight promise");
  await assert.rejects(p1, /transient network drop/);
  assert.equal(run("runtimeReady")(), undefined, "failed runtimeAsked() clears cached promise so retry can recover");
  assert.equal(run("pyodideGateLoaded")(), false, "pyodideGateLoaded remains false after failed init");

  const retry = run("runtimeAsked")("", starts);
  assert.notEqual(retry, p1, "retry creates a fresh init promise");
  await retry;
  assert.equal(attempts, 2, "flaky importer was called twice (fail then succeed)");
  assert.equal(run("pyodideGateLoaded")(), true, "pyodideGateLoaded becomes true after recovery");
  assert.equal(run("runtimeAsked")("", starts), retry, "subsequent callers coalesce onto the succeeded init promise");
}
console.log("worker-init-check: T1324 runtimeAsked() recovers cleanly from transient init failure");

// ---- T1324: rapid concurrent loadBegan() switches and rowsLetGo() idempotency state machine
{
  let releaseAdapter: (() => void) | undefined;
  const adapterGate = new Promise<null>((resolve) => {
    releaseAdapter = () => resolve(null);
  });
  const { run } = started({ requestAdapter: () => adapterGate });
  const { importer } = madeUpPyodide();
  await run("runtimeAsked")("", { pyodide: importer, forward: async () => forward });

  const modelA = { id: "model-a", label: "A", url: "https://example.test/a.gguf" };
  const modelB = { id: "model-b", label: "B", url: "https://example.test/b.gguf" };
  const modelC = { id: "model-c", label: "C", url: "https://example.test/c.gguf" };

  assert.equal(run("currentLoadGeneration")(), 0);
  const loadA = run("loadBegan")(modelA);
  const loadB = run("loadBegan")(modelB);
  const loadC = run("loadBegan")(modelC);
  assert.equal(run("currentLoadGeneration")(), 3, "rapid interleaved loadBegan() increments monotonic generation");

  if (releaseAdapter) releaseAdapter();
  const [genA, genB, genC] = await Promise.all([loadA, loadB, loadC]);
  assert.deepEqual([genA, genB, genC], [1, 2, 3]);
  assert.equal(run("isLoadCurrent")(genA), false, "superseded load A is not current");
  assert.equal(run("isLoadCurrent")(genB), false, "superseded load B is not current");
  assert.equal(run("isLoadCurrent")(genC), true, "latest load C is current");

  // tableInMemoryFromNow + tableApart transitions across rapid switches
  assert.equal(run("tableApart")(), true, "model C initially allows tableApart");
  run("tableInMemoryFromNow")(modelC);
  assert.equal(run("tableApart")(), false, "model C marked in-memory disables tableApart");
  await run("loadBegan")(modelA);
  assert.equal(run("tableApart")(), true, "switching back to model A restores tableApart");

  // concurrent rowsLetGo() calls are idempotent and never throw
  await Promise.all([run("rowsLetGo")(), run("rowsLetGo")(), run("rowsLetGo")()]);
}
console.log("worker-init-check: T1324 rapid loadBegan() state machine and rowsLetGo() idempotency verified");

// ---- T1752: placeKernels() empty/write-error fallback, URL switch bounds & retry reset, and blockKernels() retry recovery
{
  // 1) 0-byte simdkernel.so leaves pythonKernels undefined without throwing
  const hEmpty = started();
  hEmpty.fresh((url: string) => {
    if (url === "https://data.jsdelivr.com/v1/packages/npm/pyodide/resolved?specifier=latest") return Response.json({ version: VERSION });
    if (url.endsWith("/built/engine.zip")) return new Response(ARCHIVE);
    if (url.endsWith("/built/simdkernel.so")) return new Response(new Uint8Array(0));
    if (url.startsWith("file:")) {
      const file = fileURLToPath(url);
      return fs.existsSync(file) ? new Response(fs.readFileSync(file)) : new Response("", { status: 404 });
    }
    return new Response("", { status: 404 });
  });
  const pyEmpty = madeUpPyodide();
  await hEmpty.run("runtimeAsked")("?hfParts=0&hfConnections=99&wide=on&gpuTest=only&bench=1", { pyodide: pyEmpty.importer, forward: async () => forward });
  assert.equal(hEmpty.run("pythonKernels"), undefined, "0-byte simdkernel.so must not set pythonKernels");
  assert.equal(hEmpty.run("hfPartBytes"), 0, "out-of-range hfParts=0 ignored");
  assert.equal(hEmpty.run("hfConnections"), 6, "out-of-range hfConnections=99 ignored");
  assert.equal(hEmpty.run("forceWide"), true);
  assert.equal(hEmpty.run("benchPage"), true);
  assert.equal(hEmpty.run("gpuForce").only, true);

  // 2) FS.writeFile failure in placeKernels() warns and falls back to NumPy cleanly
  const hFs = started();
  const warnOrig = console.warn;
  const warned: string[] = [];
  console.warn = (...args: unknown[]) => warned.push(args.map(String).join(" "));
  try {
    const pyFs = {
      importer: async () => ({
        loadPyodide: async () => ({
          version: VERSION,
          loadPackage: async () => {},
          unpackArchive: () => {},
          FS: { writeFile: () => { throw new Error("ENOSPC"); } },
          pyimport: () => ({ marker: "llm" }),
        }),
      }),
    };
    await hFs.run("runtimeAsked")("?hfParts=8&hfConnections=12", { pyodide: pyFs.importer, forward: async () => forward });
  } finally {
    console.warn = warnOrig;
  }
  assert.equal(hFs.run("pythonKernels"), undefined, "FS.writeFile failure leaves pythonKernels undefined");
  assert.equal(hFs.run("hfPartBytes"), 8 * 1024 * 1024);
  assert.equal(hFs.run("hfConnections"), 12);
  assert.ok(warned.some((w) => w.includes("could not write simdkernel.so") && w.includes("ENOSPC")), `expected writeFile warning: ${JSON.stringify(warned)}`);

  // 3) Failed init with URL overrides resets hfPartBytes/hfConnections on retry with empty search
  const hReset = started();
  let tries = 0;
  const pyReset = madeUpPyodide();
  const flaky = async (url: string) => {
    tries += 1;
    if (tries === 1) throw new Error("first init fail");
    return pyReset.importer(url);
  };
  await assert.rejects(hReset.run("runtimeAsked")("?hfParts=32&hfConnections=16", { pyodide: flaky, forward: async () => forward }), /first init fail/);
  await hReset.run("runtimeAsked")("", { pyodide: flaky, forward: async () => forward });
  assert.equal(hReset.run("hfPartBytes"), 0, "hfPartBytes must reset on retry");
  assert.equal(hReset.run("hfConnections"), 6, "hfConnections must reset on retry");

  // 4) blockKernels() transient failure clears blocksAsked and succeeds on retry
  let blockFails = true;
  hReset.fresh((url: string) => {
    if (url.includes("blockkernel_") && blockFails) return new Response("", { status: 503 });
    if (url.startsWith("file:")) {
      const file = fileURLToPath(url);
      return fs.existsSync(file) ? new Response(fs.readFileSync(file)) : new Response("", { status: 404 });
    }
    return new Response("", { status: 404 });
  });
  await assert.rejects(hReset.run("blockKernels")(), /503|blockkernel/);
  blockFails = false;
  await hReset.run("blockKernels")();
  assert.ok(hReset.run("jsKernels")?.blocks, "blockKernels() must recover on retry after transient failure");
  // Idempotent second call when blocks are already compiled
  await hReset.run("blockKernels")();
}
console.log("worker-init-check: T1752 placeKernels fallback, URL bounds/reset, and blockKernels retry recovery verified");
