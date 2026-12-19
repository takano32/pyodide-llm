// T507, T522, T582, T3158.3.1: ?coi=off in a browser that has the service worker (public/coi.js) already. A first visit installs it
// and is isolated; the same profile then opens ?coi=off, which unregisters it and must come to ready without it (it
// stayed at "Initializing..." before: the page came with the worker's headers, under which the model's worker did not
// start). On this tree's dist/ (npm run build first), with the site's smallest model.
//
//   node tests/browser/coi-off-in-browser.ts [--browser chromium|firefox|webkit|chrome|msedge|all]
import assert from "node:assert/strict";
import { errorMessage, launchOptionsFor, parseBrowserTargets } from "../lib/browser-engine.ts";
import { closed, leave, scratch } from "../lib/leave.ts";
import { serving } from "../lib/serving.ts";

const targets = parseBrowserTargets();
const server = await serving();

let code = 0;
try {
  for (const target of targets) {
    const context = await target.browserType.launchPersistentContext(
      scratch(`coi-off-${target.name}-`),
      launchOptionsFor(target),
    );
    try {
      const page = context.pages()[0] ?? (await context.newPage());
      const readStatus = async (fallback: string): Promise<string> => {
        try {
          return await page.evaluate(() => document.querySelector("#status-text")?.textContent ?? "");
        } catch (err) {
          if (!/destroyed|navigat|detached/i.test(errorMessage(err))) {
            console.warn(`coi-off(${target.name}): status probe error: ${errorMessage(err)}`);
          }
          return fallback;
        }
      };
      // ready: the status line says what ran (" · Pyodide "), or a failure
      const settled = async (what: string): Promise<string> => {
        for (let i = 0; i < 240; i++) {
          const said = await readStatus("");
          if (/ · Pyodide |Failed|Could not/.test(said)) return said;
          await new Promise((resolve) => setTimeout(resolve, 500));
        }
        throw new Error(`${what}: not ready in 120 s (the status line says "${await readStatus("?")}")`);
      };

      await page.goto(`${server.url}?model=stories260K`);
      const first = await settled(`[${target.name}] the first visit`);
      assert.ok(
        / · Pyodide /.test(first) && (await page.evaluate(() => self.crossOriginIsolated)),
        `[${target.name}] the first visit: isolated and ready (${first})`,
      );
      await page.goto(`${server.url}?model=stories260K&coi=off`);
      const off = await settled(`[${target.name}] ?coi=off`);
      assert.match(off, / · Pyodide /, `[${target.name}] ?coi=off comes to ready`);
      assert.equal(await page.evaluate(() => self.crossOriginIsolated), false, `[${target.name}] ?coi=off is not isolated`);
      assert.equal(
        await page.evaluate(async () => (await navigator.serviceWorker.getRegistrations()).length),
        0,
        `[${target.name}] and the worker is unregistered`,
      );
      // (the review of T507) a visit that registers it again in the same tab, then ?coi=off once more
      await page.goto(`${server.url}?model=stories260K`);
      await settled(`[${target.name}] the visit after`);
      try {
        await page.waitForFunction(() => navigator.serviceWorker.controller !== null, null, { timeout: 60000 });
      } catch (err) {
        console.warn(`coi-off(${target.name}): reloading to activate service worker (${errorMessage(err)})`);
        await page.reload();
      }
      await settled(`[${target.name}] the visit after, under the worker`);
      assert.equal(
        await page.evaluate(() => navigator.serviceWorker.controller !== null),
        true,
        `[${target.name}] the visit after is under the worker again`,
      );
      await page.goto(`${server.url}?model=stories260K&coi=off`);
      assert.match(await settled(`[${target.name}] ?coi=off again`), / · Pyodide /, `[${target.name}] ?coi=off again in the same tab comes to ready`);
      assert.equal(await page.evaluate(() => self.crossOriginIsolated), false);
      // (T582) /benchmark/'s ?coi=off, after a visit that registers the worker again: unregistered, and its sections run
      // without the headers
      await page.goto(`${server.url}?model=stories260K`);
      await settled(`[${target.name}] the visit before /benchmark/`);
      await page.waitForFunction(() => navigator.serviceWorker.controller !== null, null, { timeout: 60000 });
      const loads: string[] = [];
      const counting = (frame: { url(): string }) =>
        frame === page.mainFrame() && frame.url().includes("benchmark/") && loads.push(frame.url());
      page.on("framenavigated", counting);
      await page.goto(`${server.url}benchmark/?coi=off&run=device`);
      await page.waitForFunction(() => /done ·/.test(document.body.innerText), null, { timeout: 120000 });
      await new Promise((resolve) => setTimeout(resolve, 3000));
      page.off("framenavigated", counting);
      assert.equal(loads.length, 2, `[${target.name}] /benchmark/?coi=off loads once again, and no more: ${loads.length} loads`);
      assert.deepEqual(
        await page.evaluate(async () => [self.crossOriginIsolated, (await navigator.serviceWorker.getRegistrations()).length]),
        [false, 0],
        `[${target.name}] /benchmark/?coi=off: not isolated, the worker unregistered`,
      );
      console.log(
        `ok [${target.name}]: ?coi=off after an isolated visit in the same profile comes to ready without the service worker, and again after a visit under it, and /benchmark/'s too (${off})`,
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
