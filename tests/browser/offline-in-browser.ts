// tests/browser/offline-in-browser.ts (T914.3.3):
// Airplane-mode E2E test using Playwright `context.setOffline(true)`:
//   1. First online visit registers `public/coi.js`, caches the app shell + Pyodide runtime,
//      and loads a small model (`stories260K`) to warm the offline cache.
//   2. Switches the browser context to offline (`context.setOffline(true)`), reloads the page,
//      verifies the offline status banner (`#offline-banner`) and `crossOriginIsolated === true`,
//      and runs a short prompt generation completely offline.
//
// Usage:
//   npm run build && node tests/browser/offline-in-browser.ts [chromium|chrome]
import assert from "node:assert/strict";
import * as playwright from "playwright-core";
import { closed, leave, scratch } from "../lib/leave.ts";
import { serving } from "../lib/serving.ts";

const [engine = "chromium"] = process.argv.slice(2);
const server = await serving();
const context = await playwright.chromium.launchPersistentContext(scratch("offline-profile-"), {
  headless: true,
  channel: engine === "chrome" ? "chrome" : undefined,
});
const page = context.pages()[0] ?? await context.newPage();

const settled = async (what: string) => {
  for (let i = 0; i < 240; i++) {
    const said = await page.evaluate(() => document.querySelector("#status-text")?.textContent ?? "").catch(() => "");
    if (/ · Pyodide |Failed|Could not/.test(said)) return said;
    await new Promise((resolve) => setTimeout(resolve, 500));
  }
  throw new Error(
    `${what}: not ready in 120 s (status: "${await page.evaluate(() => document.querySelector("#status-text")?.textContent).catch(() => "?")}")`,
  );
};

let code = 0;
try {
  // 1. Online warm-up visit: install coi.js, cache app shell + Pyodide + stories260K
  await page.goto(`${server.url}?model=stories260K&steps=8&temp=0`);
  const onlineReady = await settled("online warm-up");
  assert.match(onlineReady, / · Pyodide /, `online visit must become ready (${onlineReady})`);
  assert.equal(await page.evaluate(() => self.crossOriginIsolated), true, "online visit must be cross-origin isolated");
  assert.equal(await page.evaluate(() => navigator.serviceWorker.controller !== null), true, "coi.js must control the page");

  // 2. Switch to airplane mode and reload completely offline
  await context.setOffline(true);
  await page.reload({ waitUntil: "domcontentloaded" });
  const offlineReady = await settled("offline reload");
  assert.match(offlineReady, / · Pyodide /, `offline reload must come to ready (${offlineReady})`);
  assert.equal(await page.evaluate(() => self.crossOriginIsolated), true, "offline page must remain cross-origin isolated");
  assert.equal(await page.evaluate(() => navigator.onLine), false, "browser must report navigator.onLine === false");

  const bannerVisible = await page.evaluate(() => {
    const el = document.querySelector("#offline-banner");
    return el !== null && el.getAttribute("data-offline") === "true";
  });
  assert.equal(bannerVisible, true, "offline status banner (#offline-banner) must be visible in airplane mode");

  // 3. Run inference offline and verify tokens are produced
  await page.fill("#prompt", "Once upon a time");
  await page.click("#run");
  await page.waitForFunction(
    () => {
      const btn = document.querySelector("#run");
      const replies = document.querySelectorAll(".msg.assistant, .msg.model");
      return btn instanceof HTMLButtonElement && !btn.disabled && replies.length > 0;
    },
    null,
    { timeout: 120000 },
  );
  const generated = await page.evaluate(() => {
    const replies = [...document.querySelectorAll(".msg.assistant, .msg.model")];
    return replies.at(-1)?.textContent?.trim() ?? "";
  });
  assert.ok(generated.length > 0, "offline generation must produce non-empty output");
  console.log(`offline-in-browser: ok (online=${onlineReady} | offline=${offlineReady} | generated=${generated.slice(0, 40)}...)`);
} catch (error) {
  console.log(`FAILED\n- ${(error as Error).message}`);
  code = 1;
}
await closed(() => context.close());
await server.close();
await leave(code);
