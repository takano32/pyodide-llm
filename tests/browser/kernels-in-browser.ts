// kernels-in-browser.ts (T230's review): the kernels' arithmetic in the engine of each browser, called often enough that
// the engine compiles them again. tests/kernels/ternary-check.ts and tests/smoke.ts run the kernels in V8 (Node) alone, and a
// browser's wasm engine is another compiler: JavaScriptCore on x86-64 (Playwright's WebKit on Linux, on AMD EPYCs and an Intel Xeon
// alike; Safari on an Intel Mac has the same compiler and was not tried) wrote nonsense with a ternary model because its
// optimizing tier, which a function reaches after about 2000 calls and a test of a few calls never does, folded the
// three shuffles of interleave() wrongly. Nothing else saw it: every
// end-to-end run of a model asks for an answer to appear, not for it to be right.
//
// Each engine gets the compiled kernels (src/runtime/built/*.wasm of this checkout after `make kernels`, or those of a deployed site
// with --site) in a blank page, and each kernel is called in batches (1, 400, 4000 and 30000 calls, a pause after each for
// the background compile to land) with its result held to the same arithmetic written out in JavaScript after every batch.
// The relaxed kernels are checked where the engine has relaxed SIMD (the others are not run there, as in the page).
// T233's review: and rotate and unrotate (the rotated basis of Ternary Bonsai 2 27B, T237: a token turns 2,122 blocks of
// 1024 with them, thousands of calls an answer), which only V8 had seen, a few calls at a time (tests/kernels/rotate-check.ts):
// Chrome and Firefox, the engines this model runs in, tier them up too.
// Then the 64-bit builds on a memory of more than 4 GiB (what a 27B model runs on, in Chrome and Firefox): every address
// argument low or high in every combination, the result held to the all-low one. The V8 of Node 24 on arm64 fails this
// (it reads v128.load32_splat above 4 GiB at the low 32 bits). An engine without such a memory is skipped (Playwright's
// WebKit 27.2 has one on Linux: T502).
// T314: and matmul_q8f, the int8 weights by float32 activations as they are, held to its arithmetic to the bit.
// T686: and matmul_t2x and matmul_t2x_tile (the ternary products with the sums in int16, x86's form), held to the same
// arithmetic as matmul_t2r and its tile, and through the 64-bit builds.
// T363.4: and the kernels of llama.cpp's blocks (kernels/blocks.ts, blocks_relaxed.ts: Underdog Saluki's weights), every
// type of the ten through every kernel, each held after every batch to tests/kernels/blocks-model.ts, to the bit (the model's
// text goes to the page; the codebooks are made up there, which the kernels do not mind: blocks-check.ts is where the
// reading is held to the converter's). matmul_sbw_tile where the engine's relaxed dot product multiplies signed bytes by
// signed bytes, which is said. Then the 64-bit builds with every address low or above 4 GiB.
//
//   node tests/browser/kernels-in-browser.ts [--site https://takano32.github.io/pyodide-llm/] [chromium firefox webkit chrome msedge]
// Exit 1 where a result is wrong. Needs playwright-core's browsers installed (the workflows' own step).
import fs from "node:fs";
import os from "node:os";
import * as playwright from "playwright-core";
import { blocksModel } from "../kernels/blocks-model.ts";
import { fetched } from "../lib/fetching.ts";
import { closed, leave } from "../lib/leave.ts";
import { built, runtimeUrl } from "../tree.ts";
const { ADDRESSES, RELAXED_ADDRESSES } = await import(runtimeUrl("jobs.ts"));


const args = process.argv.slice(2);
const siteAt = args.indexOf("--site");
const site = siteAt >= 0 ? args[siteAt + 1].replace(/\/?$/, "/") : null;
const engines = args.filter((arg: string, i: number) => !arg.startsWith("--") && args[i - 1] !== "--site");
const channels: Record<string, string> = { chrome: "chrome", msedge: "msedge" };

// T367.3.2: a deployed site names a built file by a hash of its bytes (_astro/simdkernel_plain.<hash>.wasm), and the
// name is written nowhere but in the worker's text: the page names its script, the script the worker, the worker the
// kernels. So the site is read as a browser reads it. (A site of before T367.3 served <name>.wasm at its root.)
let workerText: Promise<string | null> | undefined;
const textOf = async (url: string | URL) => (await fetched(url, undefined)).toString();
async function siteWorker() {
  const page = await textOf(site!);
  for (const script of new Set(page.match(/_astro\/[\w.-]+\.js/g) ?? [])) {
    const worker = /\bworker\.[\w-]{6,}\.js/.exec(await textOf(new URL(String(script), site!)))?.[0];
    if (worker) {
      const body = await textOf(new URL(`_astro/${worker}`, site!).href);
      const builtChunk = /\bworker-built\.[\w-]{6,}\.js/.exec(body)?.[0];
      return builtChunk ? `${body}\n${await textOf(new URL(`_astro/${builtChunk}`, site!).href)}` : body;
    }
  }
  return null;  // (no bundled worker: the built files are at the site's root)
}
async function wasm(name: string) {
  if (!site) return fs.readFileSync(built(`${name}.wasm`)).toString("base64");
  workerText ??= siteWorker();
  const hashed = new RegExp(`\\b${name}\\.[\\w-]{6,}\\.wasm`).exec((await workerText) ?? "")?.[0];
  return (await fetched(new URL(hashed ? `_astro/${hashed}` : `${name}.wasm`, site!), undefined)).toString("base64");
}
const modules = { plain: await wasm("simdkernel_plain"), relaxed: await wasm("simdkernel_relaxed_plain") };
const wideModules = { plain: await wasm("simdkernel_plain64"), relaxed: await wasm("simdkernel_relaxed_plain64"), addresses: ADDRESSES, relaxedAddresses: RELAXED_ADDRESSES };
// (T363.4. A site of before T363.5 serves no kernels of the blocks: they are then not checked there, and that is said)
const blocks = await (async () => {
  try {
    return { plain: await wasm("blockkernel_plain"), relaxed: await wasm("blockkernel_relaxed_plain"), plain64: await wasm("blockkernel_plain64"),
      relaxed64: await wasm("blockkernel_relaxed_plain64"), model: String(blocksModel), addresses: ADDRESSES };
  } catch (error) {
    if (!site) throw error;
    return null;
  }
})();

// runs in the page (T363.4): the kernels of llama.cpp's blocks. { relaxed, signed, results, high }
import { inPageBlocks } from "../kernels-browser/blocks.ts";
import { inPage } from "../kernels-browser/core.ts";
import { inPageHigh } from "../kernels-browser/high.ts";


let failed = false;
for (const engine of engines.length ? engines : ["chromium"]) {
  const browser = await (channels[engine] ? playwright.chromium.launch({ channel: channels[engine] }) : (playwright as any)[engine].launch());
  try {
    const page = await browser.newPage();
    await page.goto("about:blank");
    const { relaxed, results } = await page.evaluate(inPage, modules);
    console.log(`kernels-in-browser: ${engine} ${browser.version()} on ${os.cpus()[0].model} (${process.arch}), ${relaxed ? "with" : "without"} relaxed SIMD`);
    for (const { name, wrong, calls } of results) {
      console.log(`kernels-in-browser:   ${wrong ? "WRONG" : "ok"}: ${name}${wrong ? ` ${wrong}` : ` (${calls} calls)`}`);
      if (wrong) failed = true;
    }
    // a runner that cannot give a page 4 GiB of address space (the commit limit of a small Windows machine) makes the page
    // crash or throw: that is the runner, and is said, not failed
    const high = await page.evaluate(inPageHigh, wideModules).catch((error: Error) => ({ skipped: `the page could not run it (${String(error.message).split("\n")[0]})`, results: [] }));
    if (high.skipped) console.log(`kernels-in-browser:   skipped: above 4 GiB: ${high.skipped}`);
    for (const { name, wrong, calls } of high.results ?? []) {
      console.log(`kernels-in-browser:   ${wrong ? "WRONG" : "ok"}: above 4 GiB, ${name}${wrong ? ` ${wrong}` : ` (${calls} placements)`}`);
      if (wrong) failed = true;
    }
    // T363.4: the kernels of llama.cpp's blocks. A line a kernel: its ten types are named where one is wrong
    if (!blocks) {
      console.log("kernels-in-browser:   skipped: the kernels of llama.cpp's blocks: this site serves none");
    } else {
      const of = await page.evaluate(inPageBlocks, blocks);
      console.log(`kernels-in-browser:   the blocks' kernels: this engine's relaxed dot product ${!of.relaxed ? "is not there" : of.signed ? "multiplies signed bytes by signed bytes (matmul_sbw_tile is checked)" : "does not multiply signed bytes by signed bytes (matmul_sbw_tile is not called)"}`);
      for (const [where, list] of [["", of.results], ["above 4 GiB, ", of.high.results ?? []]]) {
        const kernels = [...new Set(list.map(({ name }: { name: string }) => name.split(", ")[0]))];
        for (const kernel of kernels) {
          const mine = list.filter(({ name }: { name: string }) => name.split(", ")[0] === kernel), bad = mine.filter(({ wrong }: { wrong?: string }) => wrong);
          for (const { name, wrong } of bad) console.log(`kernels-in-browser:   WRONG: ${where}${name} ${wrong}`);
          if (bad.length) failed = true;
          else console.log(`kernels-in-browser:   ok: ${where}${kernel} (${mine.length > 1 ? `${mine.length} types, ` : ""}${mine[0].calls} ${where ? "placements" : "calls"}${mine.length > 1 ? " each" : ""})`);
        }
      }
      if (of.high.skipped) console.log(`kernels-in-browser:   skipped: above 4 GiB, the blocks' kernels: ${of.high.skipped}`);
    }
  } finally {
    await closed(() => browser.close());  // (T141, T391.6: Windows' WebKit may never return from it)
  }
}
await leave(failed ? 1 : 0);
