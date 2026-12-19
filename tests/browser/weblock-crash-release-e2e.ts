// tests/browser/weblock-crash-release-e2e.ts (T1310, T3158.3.1):
// Playwright 2-tab E2E verification across Chromium, Firefox, and WebKit that Web Locks held during
// OPFS/model operations are automatically released by the browser upon forced reload and abrupt tab close.
//
//   npm run build && node tests/browser/weblock-crash-release-e2e.ts [--browser chromium|firefox|webkit|chrome|msedge|all]
import assert from "node:assert/strict";
import { launchOptionsFor, parseBrowserTargets } from "../lib/browser-engine.ts";
import { closed, leave } from "../lib/leave.ts";
import { serving } from "../lib/serving.ts";

const targets = parseBrowserTargets();
const site = await serving("dist");
let code = 0;

try {
  for (const target of targets) {
    const browser = await target.browserType.launch(launchOptionsFor(target));
    try {
      const context = await browser.newContext();
      const pageA = await context.newPage();
      const pageB = await context.newPage();

      await pageA.goto(site.url);
      await pageB.goto(site.url);

      // Scenario 1: Forced reload releases an indefinitely held exclusive Web Lock
      const lockReload = `pyodide-llm:opfs-write:reload-test:${target.name}`;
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
      assert.equal(busyBeforeReload, true, `[${target.name}] Tab B must observe lock as held before Tab A reloads`);

      const acquireAfterReload = pageB.evaluate(
        (name) => navigator.locks.request(name, { mode: "exclusive" }, (lock) => Boolean(lock)),
        lockReload,
      );
      await pageA.reload({ waitUntil: "domcontentloaded" });
      const gotAfterReload = await Promise.race([
        acquireAfterReload,
        new Promise<boolean>((_, rej) =>
          setTimeout(() => rej(new Error(`[${target.name}] Web Lock not released after reload`)), 5000),
        ),
      ]);
      assert.equal(gotAfterReload, true, `[${target.name}] Tab B must acquire lock automatically after Tab A reload`);

      // Scenario 2: Abrupt tab close (simulated crash) releases an indefinitely held exclusive Web Lock
      const lockCrash = `pyodide-llm:opfs-write:crash-test:${target.name}`;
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
      assert.equal(busyBeforeClose, true, `[${target.name}] Tab B must observe lock as held before Tab A closes`);

      const acquireAfterClose = pageB.evaluate(
        (name) => navigator.locks.request(name, { mode: "exclusive" }, (lock) => Boolean(lock)),
        lockCrash,
      );
      await pageA.close();
      const gotAfterClose = await Promise.race([
        acquireAfterClose,
        new Promise<boolean>((_, rej) =>
          setTimeout(() => rej(new Error(`[${target.name}] Web Lock not released after tab close`)), 5000),
        ),
      ]);
      assert.equal(gotAfterClose, true, `[${target.name}] Tab B must acquire lock automatically after Tab A abrupt close`);

      console.log(
        `weblock-crash-release-e2e [${target.name}]: ok (forced reload + abrupt close auto-release verified)`,
      );
    } finally {
      await closed(() => browser.close());
    }
  }
} catch (err) {
  console.error(err);
  code = 1;
} finally {
  await site.close();
}
await leave(code);
