// tests/browser/offline-in-browser.ts (T914.3.3, T3158.3.1):
// Airplane-mode E2E test using Playwright `context.setOffline(true)` across Chromium, Firefox, and WebKit:
//   1. First online visit registers `public/coi.js`, caches the app shell + Pyodide runtime,
//      and loads a small model (`stories260K`) to warm the offline cache.
//   2. Switches the browser context to offline (`context.setOffline(true)` plus server-side drop
//      for Firefox's localhost bypass), reloads the page, verifies the offline status banner
//      (`#offline-banner`) and `crossOriginIsolated === true`, and runs a short prompt generation
//      completely offline.
//
// Usage:
//   npm run build && node tests/browser/offline-in-browser.ts [--browser chromium|firefox|webkit|chrome|msedge|all]
import assert from "node:assert/strict";
import { errorMessage, launchOptionsFor, parseBrowserTargets } from "../lib/browser-engine.ts";
import { closed, leave, scratch } from "../lib/leave.ts";
import { serving } from "../lib/serving.ts";

const targets = parseBrowserTargets();
let serverOffline = false;
const server = await serving(undefined, {
  instead: () => (serverOffline ? "drop" : undefined),
});

let code = 0;
try {
  for (const target of targets) {
    serverOffline = false;
    const context = await target.browserType.launchPersistentContext(
      scratch(`offline-${target.name}-`),
      launchOptionsFor(target),
    );
    try {
      const page = context.pages()[0] ?? (await context.newPage());
      const readStatus = async (fallback: string): Promise<string> => {
        try {
          return await page.evaluate(() => document.querySelector("#status-text")?.textContent ?? "");
        } catch (err) {
          if (!/destroyed|navigat|detached/i.test(errorMessage(err))) {
            console.warn(`offline(${target.name}): status probe error: ${errorMessage(err)}`);
          }
          return fallback;
        }
      };

      const settled = async (what: string): Promise<string> => {
        for (let i = 0; i < 240; i++) {
          const said = await readStatus("");
          if (/ · Pyodide |Failed|Could not/.test(said)) return said;
          await new Promise((resolve) => setTimeout(resolve, 500));
        }
        throw new Error(`${what}: not ready in 120 s (status: "${await readStatus("?")}")`);
      };

      // 1. Online warm-up visit: install coi.js, cache app shell + Pyodide + stories260K
      await page.goto(`${server.url}?model=stories260K&steps=8&temp=0`);
      const onlineReady = await settled(`[${target.name}] online warm-up`);
      assert.match(onlineReady, / · Pyodide /, `[${target.name}] online visit must become ready (${onlineReady})`);
      assert.equal(
        await page.evaluate(() => self.crossOriginIsolated),
        true,
        `[${target.name}] online visit must be cross-origin isolated`,
      );
      assert.equal(
        await page.evaluate(() => navigator.serviceWorker.controller !== null),
        true,
        `[${target.name}] coi.js must control the page`,
      );

      // 2. Switch to airplane mode and reload completely offline.
      // T441: Playwright's Firefox still reaches localhost under setOffline(true), so also drop server connections.
      await context.setOffline(true);
      serverOffline = true;
      await page.reload({ waitUntil: "domcontentloaded" });
      const offlineReady = await settled(`[${target.name}] offline reload`);
      assert.match(offlineReady, / · Pyodide /, `[${target.name}] offline reload must come to ready (${offlineReady})`);
      assert.equal(
        await page.evaluate(() => self.crossOriginIsolated),
        true,
        `[${target.name}] offline page must remain cross-origin isolated`,
      );
      assert.equal(
        await page.evaluate(() => navigator.onLine),
        false,
        `[${target.name}] browser must report navigator.onLine === false`,
      );

      const bannerVisible = await page.evaluate(() => {
        const el = document.querySelector("#offline-banner");
        return el !== null && el.getAttribute("data-offline") === "true";
      });
      assert.equal(
        bannerVisible,
        true,
        `[${target.name}] offline status banner (#offline-banner) must be visible in airplane mode`,
      );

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
      assert.ok(generated.length > 0, `[${target.name}] offline generation must produce non-empty output`);
      console.log(
        `offline-in-browser [${target.name}]: ok (online=${onlineReady} | offline=${offlineReady} | generated=${generated.slice(0, 40)}...)`,
      );
    } finally {
      serverOffline = false;
      await closed(() => context.close());
    }
  }
} catch (error) {
  console.log(`FAILED\n- ${errorMessage(error)}`);
  code = 1;
} finally {
  await server.close();
}
await leave(code);
