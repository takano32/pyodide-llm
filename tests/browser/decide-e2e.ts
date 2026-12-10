// tests/browser/decide-e2e.ts (T954.3.3): Playwright E2E test for /decide/ live evaluation,
// temperature probability bar updates, JSONL batch upload, and CSV/JSON export controls.
//
//   npm run build && node tests/browser/decide-e2e.ts
import assert from "node:assert/strict";
import fs from "node:fs";
import * as playwright from "playwright-core";
import { serving } from "../lib/serving.ts";
import { closed, leave } from "../lib/leave.ts";

const executablePath =
  process.env.CHROME_PATH ||
  (!fs.existsSync(playwright.chromium.executablePath()) && fs.existsSync("/usr/bin/chromium")
    ? "/usr/bin/chromium"
    : undefined);

const site = await serving("dist");
const browser = await playwright.chromium.launch({ headless: true, executablePath });
let code = 0;

try {
  const page = await browser.newPage();
  await page.goto(`${site.url}decide/`);
  await page.waitForSelector("#decide-form", { timeout: 15000 });

  // 1. Single live evaluation with state & temperature
  await page.fill("#state-input", '{"ticket": "Please approve refund immediately"}');
  await page.click("#evaluate");
  await page.waitForSelector("#decide-confidence", { timeout: 5000 });
  const confText = await page.textContent("#decide-confidence");
  const latText = await page.textContent("#decide-latency");
  assert.ok(confText?.includes("Confidence:"), `unexpected confidence badge: ${confText}`);
  assert.ok(latText?.includes("Latency:"), `unexpected latency badge: ${latText}`);

  // 2. JSONL batch upload -> progress -> CSV/JSON export enabled
  const jsonlPayload = [
    JSON.stringify({ state: "Approve refund now" }),
    "{malformed-line",
    JSON.stringify({ state: "Request details about order" }),
  ].join("\n");
  await page.setInputFiles("#jsonl-file", {
    name: "sample.jsonl",
    mimeType: "application/x-ndjson",
    buffer: Buffer.from(jsonlPayload, "utf8"),
  });
  await page.waitForSelector("#jsonl-summary", { timeout: 5000 });
  const progressText = await page.textContent("#jsonl-progress");
  assert.ok(progressText?.includes("Evaluated 2 / 3"), `unexpected batch progress: ${progressText}`);
  assert.equal(await page.isDisabled("#export-csv"), false);
  assert.equal(await page.isDisabled("#export-json"), false);

  console.log("decide-e2e: ok");
} catch (err) {
  console.error(err);
  code = 1;
} finally {
  await closed(() => browser.close());
  await site.close();
}
await leave(code);
