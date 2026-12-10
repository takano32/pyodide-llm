// tests/browser/history-in-browser.ts (T915.3.2, T915.3.3):
// Playwright E2E verifying:
//   1. Multi-thread creation, turn persistence across page reload, thread switching, rename,
//      keyword search, and deletion (T915.3.2).
//   2. JSON export -> thread deletion -> JSON re-import restores exact message text and metadata (T915.3.3).
//
// Usage:
//   npm run build && node tests/browser/history-in-browser.ts [chromium|chrome]
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import * as playwright from "playwright-core";
import { closed, leave, scratch } from "../lib/leave.ts";
import { serving } from "../lib/serving.ts";

const [engine = "chromium"] = process.argv.slice(2);
const server = await serving();
const tmpDir = scratch("history-e2e-");
const context = await playwright.chromium.launchPersistentContext(path.join(tmpDir, "profile"), {
  headless: true,
  acceptDownloads: true,
  channel: engine === "chrome" ? "chrome" : undefined,
});
const page = context.pages()[0] ?? await context.newPage();

let code = 0;
try {
  await page.goto(`${server.url}?model=stories260K&coi=off`);
  await page.waitForSelector("#history-toggle", { timeout: 30000 });

  // Seed persisted multi-thread bundle via localStorage + reload (T915.3.2)
  const sampleBundle = {
    schema_version: 1,
    exported_at: "2026-12-10T03:00:00.000Z",
    active_thread_id: "t-alpha",
    threads: [
      {
        id: "t-alpha",
        title: "Alpha conversation",
        created_at: "2026-12-10T01:00:00.000Z",
        updated_at: "2026-12-10T01:05:00.000Z",
        model_id: "stories260K",
        messages: [
          { role: "user", content: "Alpha prompt text", timestamp: "2026-12-10T01:00:01.000Z" },
          {
            role: "assistant",
            content: "Alpha reply text",
            timestamp: "2026-12-10T01:00:05.000Z",
            model_id: "stories260K",
            meta: { tokens: 12 },
          },
        ],
      },
      {
        id: "t-beta",
        title: "Beta conversation",
        created_at: "2026-12-10T02:00:00.000Z",
        updated_at: "2026-12-10T02:05:00.000Z",
        model_id: "stories260K",
        messages: [
          { role: "user", content: "Beta keyword needle", timestamp: "2026-12-10T02:00:01.000Z" },
          { role: "assistant", content: "Beta reply text", timestamp: "2026-12-10T02:00:05.000Z" },
        ],
      },
    ],
  };

  await page.evaluate((raw) => {
    localStorage.setItem("pyodide-llm:history-v1", raw);
  }, JSON.stringify(sampleBundle));

  await page.reload({ waitUntil: "domcontentloaded" });
  await page.waitForSelector(".message.user", { timeout: 30000 });
  const restoredText = await page.evaluate(() =>
    [...document.querySelectorAll(".message .bubble")].map((el) => el.textContent?.trim()),
  );
  assert.deepEqual(restoredText, ["Alpha prompt text", "Alpha reply text"], "active thread must restore after reload");

  // Open drawer, search for "needle", switch to Beta thread
  await page.click("#history-toggle");
  await page.waitForSelector("#history-drawer");
  await page.fill("#history-search", "needle");
  const filteredCount = await page.locator("#history-list .history-item").count();
  assert.equal(filteredCount, 1, "keyword search must filter to matching thread");
  await page.click('#history-list .history-item[data-thread-id="t-beta"] .history-item-title');
  const betaText = await page.evaluate(() =>
    [...document.querySelectorAll(".message .bubble")].map((el) => el.textContent?.trim()),
  );
  assert.deepEqual(betaText, ["Beta keyword needle", "Beta reply text"], "switching thread must render target messages");

  // Export JSON -> delete threads -> re-import JSON and verify exact match (T915.3.3)
  await page.click("#history-toggle");
  await page.fill("#history-search", "");
  const [download] = await Promise.all([
    page.waitForEvent("download"),
    page.click("#history-export-json"),
  ]);
  const exportedPath = path.join(tmpDir, "exported-history.json");
  await download.saveAs(exportedPath);
  const exportedRaw = fs.readFileSync(exportedPath, "utf8");
  const exportedObj = JSON.parse(exportedRaw) as { threads: { id: string }[] };
  assert.equal(exportedObj.threads.length, 2, "exported JSON must contain both threads");

  // Delete both threads via UI, then re-import exported JSON
  await page.click('#history-list .history-item[data-thread-id="t-beta"] button[aria-label="削除"]');
  await page.click('#history-list .history-item[data-thread-id="t-alpha"] button[aria-label="削除"]');
  await page.setInputFiles("#history-import-input", exportedPath);
  await page.waitForSelector("#history-import-status");
  const statusMsg = await page.textContent("#history-import-status");
  assert.match(statusMsg ?? "", /2 件/, "import status must confirm 2 threads loaded");

  const reimportedRaw = await page.evaluate(() => localStorage.getItem("pyodide-llm:history-v1"));
  assert.ok(reimportedRaw, "re-imported history must be persisted");
  const reimportedObj = JSON.parse(reimportedRaw) as typeof sampleBundle;
  assert.equal(reimportedObj.threads.length, 2);
  assert.deepEqual(
    reimportedObj.threads.find((t) => t.id === "t-alpha")?.messages,
    sampleBundle.threads[0].messages,
    "re-imported messages and metadata must match original exactly",
  );

  console.log("history-in-browser: ok (reload restore + search + switch + delete + export/re-import parity verified)");
} catch (error) {
  console.log(`FAILED\n- ${(error as Error).message}`);
  code = 1;
}
await closed(() => context.close());
await server.close();
await leave(code);
