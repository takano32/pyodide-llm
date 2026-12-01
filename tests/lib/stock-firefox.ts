// The same check as tests/browser/e2e.ts, in the Firefox that is installed on the machine, driven by Selenium and
// geckodriver instead of Playwright. Playwright can only drive its own patched Firefox, and it drives it through the
// debugger, which makes SpiderMonkey compile WebAssembly for debugging: baseline only, 13 to 17 times slower than
// Chromium even on a bare SIMD loop with nothing of Pyodide (T59). Marionette, which geckodriver talks to, does not.
//
//   node tests/lib/stock-firefox.ts [model id = stories260K] [url of the site]
import os from "node:os";
import selenium, { Builder } from "selenium-webdriver";
const { Key } = selenium;
const firefox = (await import("selenium-webdriver/firefox.js" as string)).default;
import { closed, leave } from "./leave.ts";
import { unisolated } from "./unisolated.ts";

const [model = "stories260K", site = "https://takano32.github.io/pyodide-llm/"] = process.argv.slice(2);
const expected: Record<string, string> = { stories260K: "Once upon a time, there was a little girl named Lily. She loved to play outside in the park." };

const driver = await new Builder().forBrowser("firefox").setFirefoxOptions(new firefox.Options().addArguments("-headless")).build();
const failures = [];
try {
  const capabilities = await driver.getCapabilities();
  const until = async (script: string, seconds: number) => {
    for (const end = Date.now() + seconds * 1000; Date.now() < end; await new Promise((r) => setTimeout(r, 250))) {
      // T93: the first visit reloads once under the service worker (coi.js); a script the reload cuts off is tried again
      if (await driver.executeScript(script).catch(() => false)) {
        return;
      }
    }
    throw new Error(`timed out waiting for: ${script}`);
  };
  const started = Date.now();
  const visited = `${site}?model=${model}`;
  await driver.get(visited);
  await until('return !document.getElementById("run").disabled || !!document.querySelector(".error")', 600);
  const readySeconds = (Date.now() - started) / 1000;
  // 256 tokens, as in every other number of the documents
  await driver.executeScript('const steps = document.getElementById("steps"); steps.value = "256"; steps.dispatchEvent(new Event("input"));');
  await driver.findElement({ id: "prompt" }).sendKeys(Key.chord(Key.CONTROL, Key.ENTER));
  await until('return !!document.querySelector(".model .meta") || !!document.querySelector(".error")', 900);
  const result = await driver.executeScript(`return {
    text: document.querySelector(".model .bubble")?.textContent ?? "",
    meta: document.querySelector(".model .meta summary")?.textContent ?? "",
    error: document.querySelector(".error .bubble")?.textContent ?? "",
    status: document.getElementById("status-text")?.textContent ?? "",
    isolated: self.crossOriginIsolated }`);
  if (result.error) failures.push(`the page reported: ${result.error}`);
  if (!/tok\/s/.test(result.meta)) failures.push("no speed line under the answer");
  // T662's review: as tests/browser/e2e.ts fails a page that is not cross-origin isolated (one thread: the speed this run is for is not Firefox's)
  const notIsolated = unisolated({ isolated: result.isolated, os: `${os.platform()} ${os.arch()}`, engine: "stock-firefox", visited });
  if (notIsolated) failures.push(notIsolated);
  if (expected[model] && !result.text.startsWith(expected[model])) failures.push(`unexpected text: ${result.text.slice(0, 120)}`);
  console.log(`stock firefox ${capabilities.get("browserVersion")} (${capabilities.get("moz:geckodriverVersion")}), ${model}: ready in ${readySeconds.toFixed(1)}s, ${result.meta}`);
  console.log(`status: ${result.status}`);
  console.log(result.text.slice(0, 160).replace(/\n/g, " / "));
} finally {
  // T145: given up on after 15 s, as tests/browser/e2e.ts gives up on browser.close() (T141): the verdict is known by then
  await closed(() => driver.quit());
}
if (failures.length) {
  console.error("FAILED\n- " + failures.join("\n- "));
  await leave(1);
}
// T141: end here, as tests/browser/e2e.ts does: what the browser leaves behind must not keep the job waiting
console.log("ok");
await leave(0);
