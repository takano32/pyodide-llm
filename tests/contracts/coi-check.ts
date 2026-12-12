// T93, part 2, T1402: does public/coi-test/ become cross-origin isolated in each browser, with each COEP,
// with expected COOP/COEP headers and SharedArrayBuffer enabled, and do Pyodide from the CDN and a range of a
// Hugging Face file still load under it? Prints one Markdown table.
//
//   node tests/contracts/coi-check.ts [--strict] <site URL> [engine ...]      engines: chromium firefox webkit chrome msedge
import * as playwright from "playwright-core";
import { closed, leave } from "../lib/leave.ts";

const rawArgs = process.argv.slice(2);
const strict = rawArgs.includes("--strict");
const positional = rawArgs.filter((a) => a !== "--strict");
const [site = "https://takano32.github.io/pyodide-llm/", ...engines] = positional;
const rows: string[] = [];
let strictFailures = 0;

for (const engine of engines.length ? engines : ["chromium", "firefox", "webkit"]) {
  const type = ["chrome", "msedge"].includes(engine) ? playwright.chromium : playwright[engine as "chromium" | "firefox" | "webkit"];
  let browser;
  try {
    browser = await type.launch(["chrome", "msedge"].includes(engine) ? { channel: engine } : {});
  } catch (error) {
    rows.push(`| ${engine} | | could not start: ${error instanceof Error ? error.message : String(error).split("\n")[0]} | | | | | | |`);
    continue;
  }
  for (const coep of ["credentialless", "require-corp"]) {
    const context = await browser.newContext();
    const page = await context.newPage();
    let result: Record<string, unknown>;
    let coopHeader = "";
    let coepHeader = "";
    let sabAvailable = false;
    try {
      const response = await page.goto(`${site}coi-test/?coep=${coep}`);
      const headers = response?.headers() ?? {};
      coopHeader = headers["cross-origin-opener-policy"] ?? "";
      coepHeader = headers["cross-origin-embedder-policy"] ?? "";
      await page.waitForFunction(() => window.__coi, null, { timeout: 180000 });
      result = await page.evaluate(() => window.__coi);
      sabAvailable = await page.evaluate(() => typeof SharedArrayBuffer === "function");
    } catch (error) {
      result = { error: error instanceof Error ? error.message : String(error).split("\n")[0] };
    }
    const cell = (v: unknown) => String(v ?? "").replace(/\|/g, "\\|").slice(0, 80);
    const headerSummary = `${coopHeader || "sw"} / ${coepHeader || coep}`;
    const isolatedOk = result.crossOriginIsolated === true;
    const sharedOk = result.atomics === true && result.sharedValue === 42;
    if (strict && coep === "require-corp" && (!isolatedOk || !sabAvailable || !sharedOk)) {
      strictFailures += 1;
    }
    rows.push(
      `| ${engine} ${browser.version()} | ${coep} | ${cell(headerSummary)} | ${cell(result.error ?? result.crossOriginIsolated)} | ${sabAvailable ? "yes" : "no"} | ${cell(sharedOk ? "yes" : result.atomics)} | ${cell(result.pyodide)} | ${cell(result.huggingface)} | ${result.reloads ?? ""} |`,
    );
    await closed(() => context.close());  // (T141, T391.6: WebKit on Windows may never return from it)
  }
  await closed(() => browser.close());
}
console.log("| browser | COEP | COOP / COEP headers | crossOriginIsolated | SharedArrayBuffer | shared memory with a worker | Pyodide + NumPy from the CDN | Hugging Face range | reloads |");
console.log("|---|---|---|---|---|---|---|---|---|");
for (const row of rows) console.log(row);
await leave(strict && strictFailures > 0 ? 1 : 0);
