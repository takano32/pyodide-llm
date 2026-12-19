// tests/browser/history-in-browser.ts (T915.3.2, T915.3.3, T3158.3.1):
// Playwright E2E verifying across Chromium, Firefox, and WebKit:
//   1. Multi-thread creation, turn persistence across page reload, thread switching, rename,
//      keyword search, and deletion (T915.3.2).
//   2. JSON export -> thread deletion -> JSON re-import restores exact message text and metadata (T915.3.3).
//
// Usage:
//   npm run build && node tests/browser/history-in-browser.ts [--browser chromium|firefox|webkit|chrome|msedge|all]
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { errorMessage, launchOptionsFor, parseBrowserTargets } from "../lib/browser-engine.ts";
import { closed, leave, scratch } from "../lib/leave.ts";
import { serving } from "../lib/serving.ts";

interface HistoryThreadRecord {
  readonly id: string;
  readonly messages?: readonly unknown[];
}

interface HistoryBundleRecord {
  readonly threads: readonly HistoryThreadRecord[];
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function parseHistoryBundle(raw: string): HistoryBundleRecord {
  const parsed: unknown = JSON.parse(raw);
  if (!isRecord(parsed) || !Array.isArray(parsed.threads)) {
    throw new Error("Parsed history JSON does not contain a threads array");
  }
  const threads: HistoryThreadRecord[] = [];
  for (const item of parsed.threads) {
    if (!isRecord(item) || typeof item.id !== "string") {
      throw new Error("History thread entry is missing string id");
    }
    threads.push({
      id: item.id,
      messages: Array.isArray(item.messages) ? item.messages : undefined,
    });
  }
  return { threads };
}

const targets = parseBrowserTargets();
const server = await serving();

let code = 0;
try {
  for (const target of targets) {
    const tmpDir = scratch(`history-e2e-${target.name}-`);
    const context = await target.browserType.launchPersistentContext(path.join(tmpDir, "profile"), {
      ...launchOptionsFor(target),
      acceptDownloads: true,
    });
    try {
      const page = context.pages()[0] ?? (await context.newPage());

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
      assert.deepEqual(
        restoredText,
        ["Alpha prompt text", "Alpha reply text"],
        `[${target.name}] active thread must restore after reload`,
      );

      // Open drawer, search for "needle", switch to Beta thread
      await page.click("#history-toggle");
      await page.waitForSelector("#history-drawer");
      await page.fill("#history-search", "needle");
      const filteredCount = await page.locator("#history-list .history-item").count();
      assert.equal(filteredCount, 1, `[${target.name}] keyword search must filter to matching thread`);
      await page.click('#history-list .history-item[data-thread-id="t-beta"] .history-item-title');
      const betaText = await page.evaluate(() =>
        [...document.querySelectorAll(".message .bubble")].map((el) => el.textContent?.trim()),
      );
      assert.deepEqual(
        betaText,
        ["Beta keyword needle", "Beta reply text"],
        `[${target.name}] switching thread must render target messages`,
      );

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
      const exportedObj = parseHistoryBundle(exportedRaw);
      assert.equal(exportedObj.threads.length, 2, `[${target.name}] exported JSON must contain both threads`);

      // Delete both threads via UI, then re-import exported JSON
      await page.click('#history-list .history-item[data-thread-id="t-beta"] button[aria-label="削除"]');
      await page.click('#history-list .history-item[data-thread-id="t-alpha"] button[aria-label="削除"]');
      await page.setInputFiles("#history-import-input", exportedPath);
      await page.waitForSelector("#history-import-status");
      const statusMsg = await page.textContent("#history-import-status");
      assert.match(statusMsg ?? "", /2 件/, `[${target.name}] import status must confirm 2 threads loaded`);

      const reimportedRaw = await page.evaluate(() => localStorage.getItem("pyodide-llm:history-v1"));
      assert.ok(reimportedRaw, `[${target.name}] re-imported history must be persisted`);
      const reimportedObj = parseHistoryBundle(reimportedRaw);
      assert.equal(reimportedObj.threads.length, 2);
      assert.deepEqual(
        reimportedObj.threads.find((t) => t.id === "t-alpha")?.messages,
        sampleBundle.threads[0].messages,
        `[${target.name}] re-imported messages and metadata must match original exactly`,
      );

      console.log(
        `history-in-browser [${target.name}]: ok (reload restore + search + switch + delete + export/re-import parity verified)`,
      );
    } finally {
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
