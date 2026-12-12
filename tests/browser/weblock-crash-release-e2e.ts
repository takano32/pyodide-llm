// tests/browser/weblock-crash-release-e2e.ts (T1310):
// Playwright 2-tab E2E verification that Web Locks held during OPFS/model operations
// are automatically released by the browser upon forced reload and abrupt tab close.
//
//   npm run build && node tests/browser/weblock-crash-release-e2e.ts
import assert from "node:assert/strict";
import fs from "node:fs";
import * as playwright from "playwright-core";
import { closed, leave } from "../lib/leave.ts";
import { serving } from "../lib/serving.ts";

const executablePath =
  process.env.CHROME_PATH ||
  (!fs.existsSync(playwright.chromium.executablePath()) && fs.existsSync("/usr/bin/chromium")
    ? "/usr/bin/chromium"
    : undefined);

const site = await serving("dist");
const browser = await playwright.chromium.launch({ headless: true, executablePath });
let code = 0;

try {
  const context = await browser.newContext();
  const pageA = await context.newPage();
  const pageB = await context.newPage();

  await pageA.goto(site.url);
  await pageB.goto(site.url);

  // Scenario 1: Forced reload releases an indefinitely held exclusive Web Lock
  const lockReload = "pyodide-llm:opfs-write:reload-test";
  await pageA.evaluate(
    (name) =>
      new Promise<void>((resolve) => {
        navigator.locks.request(name, { mode: "exclusive" }, () => {
          resolve();
          return new Promise<void>(() => {}); // hold until tab dies/reloads
        });
      }),
    lockReload,
  );

  const busyBeforeReload = await pageB.evaluate(
    (name) => navigator.locks.request(name, { mode: "exclusive", ifAvailable: true }, (lock) => lock === null),
    lockReload,
  );
  assert.equal(busyBeforeReload, true, "Tab B must observe lock as held before Tab A reloads");

  const acquireAfterReload = pageB.evaluate(
    (name) => navigator.locks.request(name, { mode: "exclusive" }, (lock) => Boolean(lock)),
    lockReload,
  );
  await pageA.reload({ waitUntil: "domcontentloaded" });
  const gotAfterReload = await Promise.race([
    acquireAfterReload,
    new Promise<boolean>((_, rej) => setTimeout(() => rej(new Error("Web Lock not released after reload")), 5000)),
  ]);
  assert.equal(gotAfterReload, true, "Tab B must acquire lock automatically after Tab A reload");

  // Scenario 2: Abrupt tab close (simulated crash) releases an indefinitely held exclusive Web Lock
  const lockCrash = "pyodide-llm:opfs-write:crash-test";
  await pageA.evaluate(
    (name) =>
      new Promise<void>((resolve) => {
        navigator.locks.request(name, { mode: "exclusive" }, () => {
          resolve();
          return new Promise<void>(() => {});
        });
      }),
    lockCrash,
  );

  const busyBeforeClose = await pageB.evaluate(
    (name) => navigator.locks.request(name, { mode: "exclusive", ifAvailable: true }, (lock) => lock === null),
    lockCrash,
  );
  assert.equal(busyBeforeClose, true, "Tab B must observe lock as held before Tab A closes");

  const acquireAfterClose = pageB.evaluate(
    (name) => navigator.locks.request(name, { mode: "exclusive" }, (lock) => Boolean(lock)),
    lockCrash,
  );
  await pageA.close();
  const gotAfterClose = await Promise.race([
    acquireAfterClose,
    new Promise<boolean>((_, rej) => setTimeout(() => rej(new Error("Web Lock not released after tab close")), 5000)),
  ]);
  assert.equal(gotAfterClose, true, "Tab B must acquire lock automatically after Tab A abrupt close");

  console.log("weblock-crash-release-e2e: ok (forced reload + abrupt close auto-release verified)");
} catch (err) {
  console.error(err);
  code = 1;
} finally {
  await closed(() => browser.close());
  await site.close();
}
await leave(code);
