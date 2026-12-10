// tests/browser/local-mirror-e2e.ts (T948.3.3): Playwright E2E test verifying
// ?hf_endpoint= custom mirror badge + reset button and local folder/file selection hooks.
//
//   npm run build && node tests/browser/local-mirror-e2e.ts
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
  await page.goto(`${site.url}?hf_endpoint=${encodeURIComponent("https://hf-mirror.com")}`);

  // Custom HF mirror badge should appear for ?hf_endpoint=
  await page.waitForSelector("#hf-mirror-badge:not([hidden])", { timeout: 15000 });
  const badgeText = await page.textContent("#hf-mirror-badge");
  assert.ok(badgeText?.includes("hf-mirror.com"), `unexpected mirror badge: ${badgeText}`);

  // Reset button clears mirror back to default huggingface.co
  await page.click("#hf-mirror-reset");
  await page.waitForSelector("#hf-mirror-badge[hidden]", { state: "attached", timeout: 5000 });

  // Local folder button and hidden webkitdirectory input are present
  await page.waitForSelector("#local-folder-btn", { state: "visible", timeout: 5000 });
  await page.waitForSelector("#local-folder-input", { state: "attached", timeout: 5000 });

  console.log("local-mirror-e2e: ok");
} catch (err) {
  console.error(err);
  code = 1;
} finally {
  await closed(() => browser.close());
  await site.close();
}
await leave(code);
