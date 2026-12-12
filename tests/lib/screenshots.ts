// The page as the owner sees it before a change to it goes out (AGENTS.md: a drawing task shows a phone-width and a
// desktop-width screenshot first). Serves dist/ like tests/browser/e2e.ts, or takes a deployed site, and saves one PNG per
// scene and width into a directory. Meant for CI (preview.yml): the development machine runs no browser.
//
//   node tests/lib/screenshots.ts <directory> [url of a deployed site]
//
// The scenes: the page with the smallest model ready; an answer's line under it, closed and open (T372); the settings sheet open at its engine switches (T75); the
// benchmark's bubble (T76); the sheet that opens any repository, and a repository the converter refuses (T88);
// /benchmark/ before a run, while "Run all" runs the CPU section (T177: its progress) and after (T134, whole pages: it is
// a page that scrolls).
import fs from "node:fs";
import path from "node:path";
import * as playwright from "playwright-core";
import { closed, leave } from "./leave.ts";
import { serving } from "./serving.ts";

const [directory = "screenshots", deployed] = process.argv.slice(2);
let server, site = deployed;
if (!site) {
  server = await serving();  // (T391.6: tests/lib/serving.ts)
  site = server.url;
}
fs.mkdirSync(directory, { recursive: true });

const browser = await playwright.chromium.launch({ headless: true });
const widths = { phone: { width: 390, height: 844 }, desktop: { width: 1280, height: 800 } };
// a wait that the first visit's reload (coi.js, T93) interrupts starts again
const acrossReload = async <T>(wait: () => Promise<T>): Promise<T> => {
  for (;;) {
    try {
      return await wait();
    } catch (error) {
      if (!/destroyed|navigat|detached/i.test(String((error as Error)?.message))) throw error;
    }
  }
};
const shot = (page: any, name: string, width: string | number) => page.screenshot({ path: path.join(directory, `${name}-${width}.png`) });

// Every scene in a context of its own: a second document in the same tab could not allocate its WebAssembly memory
// (T96's failure, seen here first with the benchmark as the second document).
const fresh = async (viewport: { width: number; height: number }) => {
  const context = await browser.newContext({ viewport });
  const page = await context.newPage();
  page.on("dialog", (dialog: { accept: () => Promise<void> }) => dialog.accept());
  return { context, page };
};
for (const [width, viewport] of Object.entries(widths)) {
  let { context, page } = await fresh(viewport);
  const ready = () => acrossReload(() => page.waitForFunction(() => (document.getElementById("run") as HTMLButtonElement | null)?.disabled === false || document.querySelector(".error"), null, { timeout: 600000 }));

  // 1. the page, the smallest model ready
  await page.goto(`${site}?model=stories260K`);
  await ready();
  await shot(page, "home", width);
  // T1401: Mobile visual regression snapshots at 375x667, 375x300 (keyboard open), and Android 412x915
  if (width === "phone") {
    const mobileRegressionViewports = [
      { label: "mobile-375x667", width: 375, height: 667 },
      { label: "mobile-375x300-kbd", width: 375, height: 300 },
      { label: "android-412x915", width: 412, height: 915 },
    ];
    for (const mv of mobileRegressionViewports) {
      await page.setViewportSize({ width: mv.width, height: mv.height });
      await page.waitForTimeout(200);
      await shot(page, "home", mv.label);
      const scrollWidth = await page.evaluate(() => document.documentElement.scrollWidth);
      console.log(`${mv.label}: scrollWidth=${scrollWidth}px in ${mv.width}x${mv.height}`);
      if (scrollWidth > mv.width) {
        console.log(`${mv.label}: WRONG: horizontal overflow (${scrollWidth} > ${mv.width})`);
        process.exitCode = 1;
      }
    }
    await page.setViewportSize(viewport);
  }
  // T128: the order of the list. A browser draws an open <select> outside the page, where a screenshot does not
  // reach, so the select is shown as a list box of every entry (the order is the same; its look is not the phone's)
  await page.evaluate(() => {
    const select = document.getElementById("model") as HTMLSelectElement;
    select.size = select.querySelectorAll("option, optgroup").length;
  });
  await page.waitForTimeout(300);
  await page.screenshot({ path: path.join(directory, `list-${width}.png`), fullPage: true });
  await page.evaluate(() => { (document.getElementById("model") as HTMLSelectElement).size = 0; });

  // T372: an answer's line, with the seed's button beside its summary (not in it): closed, after the button is pressed
  // (the line stays closed, and the next run is to use the seed), and open. By the keyboard too: Enter on the summary
  // opens the line and leaves the seed, Space on the button fixes the seed and leaves the line. (stories260K, the one
  // model preview.yml builds, is greedy, and a greedy answer has no seed: the URL sets a temperature)
  {
    const answering = await fresh(viewport);
    const at = answering.page;
    await at.goto(`${site}?model=stories260K&temperature=0.7`);
    await acrossReload(() => at.waitForFunction(() => (document.getElementById("run") as HTMLButtonElement | null)?.disabled === false || document.querySelector(".error"), null, { timeout: 600000 }));
    await at.fill("#prompt", "Once upon a time");
    await at.click("#run");
    await at.waitForFunction(() => document.querySelector(".model .meta") || document.querySelector(".error"), null, { timeout: 600000 });
    await at.waitForTimeout(300);
    await shot(at, "answer", width);
    const state = () => at.evaluate(() => ({
      open: (document.querySelector(".model .meta-line details") as HTMLDetailsElement | null)?.open, seed: (document.getElementById("seed") as HTMLInputElement).value,
      inSummary: document.querySelectorAll("summary button, summary a, summary input, summary select, summary textarea").length,
      scrolls: document.documentElement.scrollWidth > document.documentElement.clientWidth,
    }));
    const wrong = [];
    const before = await state();
    if (!(await at.$(".model .meta-line .seed"))) wrong.push("no seed's button beside the answer's line");
    else {
      await at.click(".model .meta-line .seed");
      const pressed = await state();
      await shot(at, "answer-seed", width);
      await at.click(".model .meta-line summary");
      await at.waitForTimeout(300);
      const opened = await state();
      await shot(at, "answer-open", width);
      await at.click(".model .meta-line summary");
      await at.evaluate(() => { (document.getElementById("seed") as HTMLInputElement).value = ""; });
      await at.focus(".model .meta-line summary");
      await at.keyboard.press("Enter");
      const entered = await state();
      await at.keyboard.press("Tab");
      const focused = await at.evaluate(() => document.activeElement?.className);
      await at.keyboard.press("Space");
      const spaced = await state();
      console.log(`${width}: the seed's button: line ${pressed.open ? "OPEN" : "closed"}, seed "${pressed.seed}"; the summary: ${opened.open ? "open" : "CLOSED"}; ` +
        `Enter on the summary: ${entered.open ? "open" : "CLOSED"}, seed "${entered.seed}"; Tab to "${focused}"; Space: line ${spaced.open ? "open" : "CLOSED"}, seed "${spaced.seed}"; ` +
        `interactive elements in a summary: ${before.inSummary}; the page scrolls sideways: ${opened.scrolls}`);
      if (pressed.open || !pressed.seed) wrong.push("the seed's button opened the line or fixed no seed");
      if (!opened.open) wrong.push("the summary did not open the line");
      if (!entered.open || entered.seed) wrong.push("Enter on the summary did not open the line alone");
      if (focused !== "seed" || !spaced.open || !spaced.seed) wrong.push("Space on the seed's button did not fix the seed alone");
      if (before.inSummary) wrong.push("an interactive element in a summary");
      if (before.scrolls || opened.scrolls) wrong.push("the page scrolls sideways");
    }
    for (const one of wrong) console.log(`${width}: WRONG: ${one}`);
    if (wrong.length) process.exitCode = 1;
    await closed(() => answering.context.close());
  }

  // 2. the settings sheet, the engine's switches open (T75)
  await page.click("#settings-open");
  await page.evaluate(() => { (document.getElementById("engine") as HTMLDetailsElement).open = true; });
  await page.waitForTimeout(300);
  await shot(page, "settings-engine", width);
  // T119 (5): Engine and More both open: the sheet stays under the top of the screen and scrolls
  await page.evaluate(() => { for (const part of document.querySelectorAll<HTMLDetailsElement>("#settings details")) part.open = true; });
  await page.waitForTimeout(300);
  await shot(page, "settings-both", width);
  await page.keyboard.press("Escape");

  // 3. the sheet that opens any repository, with a name typed (T88)
  await page.selectOption("#model", "hf-other");
  await page.waitForTimeout(300);
  await page.fill("#repository-name", "Qwen/Qwen2.5-0.5B-Instruct");
  await shot(page, "repository", width);
  // T119 (1): a wrong revision is marked on the revision's field, not the name's
  await page.fill("#repository-revision", "not a revision!");
  await page.click("#repository-form button[type=submit]");
  await page.waitForTimeout(300);
  await shot(page, "repository-revision", width);
  const marks = await page.evaluate(() => ["repository-name", "repository-revision"].map((id) => (document.getElementById(id) as HTMLInputElement).validationMessage));
  console.log(`${width}: the name's field says "${marks[0]}", the revision's "${marks[1]}"`);
  await page.keyboard.press("Escape");

  // 4. the benchmark's bubble (T76)
  await closed(() => context.close());
  ({ context, page } = await fresh(viewport));
  // T214: at the phone's width the browser does not say its memory, as an iPhone's Safari does not: the round without
  // the kernels must be a row that says why (and nothing measured), where the desktop's runs both
  const unsaid = width === "phone";
  if (unsaid) await page.addInitScript(() => Object.defineProperty(Navigator.prototype, "deviceMemory", { get: () => undefined, configurable: true }));
  await page.goto(`${site}?model=stories260K&bench=1`);
  await acrossReload(() => page.waitForFunction(() => window.__bench || document.querySelector(".error"), null, { timeout: 600000 }));
  await page.waitForTimeout(300);
  await shot(page, "bench", width);
  const benched = await page.evaluate(() => window.__bench?.rows ?? []);
  console.log(`${width}: ?bench=1${unsaid ? " without deviceMemory" : ""}: ${benched.map((row: any) => `${row.name} ${row.skip !== undefined ? `skipped (${row.skip})` : `${row.speed?.toFixed(1)} tok/s`}`).join(", ")}`);
  // (T590: by name: since T555 the first round runs twice at the head and once at the end, as "everything",
  // "everything, before" and "everything, after", and "without the kernels" is the third row)
  const all = benched.find((row: any) => row.name === "everything"), plain = benched.find((row: any) => row.name === "without the kernels");
  if (!(all?.speed > 0) || all.skip !== undefined || !plain || (plain.skip !== undefined) !== unsaid ||
      (unsaid ? !/does not say how much memory/.test(plain.skip) || plain.speed !== undefined : !(plain.speed > 0))) {
    throw new Error(`${width}: ?bench=1 did not ${unsaid ? "skip the round without the kernels, in words" : "run both rounds"}${all && plain ? "" : ` (no row called ${[!all && '"everything"', !plain && '"without the kernels"'].filter(Boolean).join(" nor ")}: src/benchmark/tables/rounds.ts's names)`}`);
  }

  // 5. a repository the converter refuses, in words (T88)
  await closed(() => context.close());
  ({ context, page } = await fresh(viewport));
  await page.goto(`${site}?hf=microsoft/phi-1_5`);
  await acrossReload(() => page.waitForFunction(() => document.querySelector(".error"), null, { timeout: 600000 }));
  await page.waitForTimeout(300);
  await shot(page, "refused", width);

  // T669: PLaMo 3 Translate's fields above the text field, the language and the form of the Japanese (shot as the model
  // begins to load: its 573 MB come from Hugging Face, which this scene does not wait for)
  await closed(() => context.close());
  ({ context, page } = await fresh(viewport));
  await page.goto(`${site}?model=hf-plamo-3-translate-0.8b&target=ja&form=polite`);
  await acrossReload(() => page.waitForFunction(() => document.getElementById("translate")?.hidden === false, null, { timeout: 600000 }));
  await page.waitForTimeout(300);
  await shot(page, "translate", width);
  // T670: and the fold below them open, a context and a glossary with a line it does not read
  await page.click("#translate-more");
  await page.fill("#context", "A diary.");
  await page.fill("#glossary", "# fruits\napple = 林檎\nbanana => 甘蕉\nnot a pair");
  await page.waitForTimeout(300);
  await shot(page, "translate-glossary", width);

  // T119 (2): a gated repository, in words
  await closed(() => context.close());
  ({ context, page } = await fresh(viewport));
  await page.goto(`${site}?hf=meta-llama/Llama-3.2-1B`);
  await acrossReload(() => page.waitForFunction(() => document.querySelector(".error"), null, { timeout: 600000 }));
  await page.waitForTimeout(300);
  await shot(page, "gated", width);

  // T134: /benchmark/, before a run and after every section ran (the smallest model, a small file for the storage)
  await closed(() => context.close());
  ({ context, page } = await fresh(viewport));
  await page.goto(`${site}benchmark/`);
  await acrossReload(() => page.waitForFunction(() => document.querySelector("section .head button"), null, { timeout: 120000 }));
  await page.screenshot({ path: path.join(directory, `benchmark-${width}.png`), fullPage: true });
  await page.goto(`${site}benchmark/?run=all&model=stories260K&size=64`);
  // T177: the CPU section under way, its stage counted and its seconds going (the window, not the whole page)
  await acrossReload(() => page.waitForFunction(() => {
    const box = document.querySelector('section[data-section="cpu"] .progress') as HTMLElement | null;
    return box && !box.hidden && /\/ \d+ ·/.test(box.querySelector(".stage")?.textContent ?? "")
      && box.querySelector(".elapsed")?.textContent !== "0 s";
  }, null, { timeout: 300000, polling: 100 }));
  await page.locator('section[data-section="cpu"]').scrollIntoViewIfNeeded();
  await shot(page, "benchmark-running", width);
  await acrossReload(() => page.waitForFunction(() => window.__benchmark?.done, null, { timeout: 900000 }));
  await page.waitForTimeout(300);
  await page.screenshot({ path: path.join(directory, `benchmark-done-${width}.png`), fullPage: true });
  console.log(`${width}: /benchmark/ ${await page.evaluate(() => Object.entries<any>(window.__benchmark.results).map(([n, r]) => `${n} ${r.status}`).join(", "))}`);
  // the page itself never scrolls sideways at a phone's width: a wide table scrolls inside its section
  console.log(`${width}: /benchmark/ is ${await page.evaluate(() => document.documentElement.scrollWidth)} px wide in a window of ${viewport.width}`);
  // T186: "This browser" at 360 px (a narrow Android): its table's values wrap instead of running out on the right
  if (width === "phone") {
    await page.setViewportSize({ width: 360, height: viewport.height });
    await page.locator('section[data-section="device"]').scrollIntoViewIfNeeded();
    await shot(page, "benchmark-device", 360);
    console.log(`360: "This browser"'s table is ${await page.evaluate(() => {
      const out = document.querySelector('section[data-section="device"] table');
      return out ? `${out.scrollWidth} px wide in a box of ${out.parentElement?.clientWidth}` : "not there";
    })}, the page ${await page.evaluate(() => document.documentElement.scrollWidth)} px`);
    await page.setViewportSize(viewport);
  }

  // T119 (6): a conversion under way says what has arrived, how fast, and what is converted
  await closed(() => context.close());
  ({ context, page } = await fresh(viewport));
  await page.goto(`${site}?hf=HuggingFaceTB/SmolLM2-360M-Instruct`);
  await acrossReload(() => page.waitForFunction(() => /MB\/s/.test(document.getElementById("status-text")?.textContent ?? ""), null, { timeout: 600000 }));
  await shot(page, "converting", width);
  console.log(`${width}: ${await page.evaluate(() => document.getElementById("status-text")?.textContent)}`);
  await closed(() => context.close());
}
await closed(() => browser.close());
server?.close();
console.log(fs.readdirSync(directory).join("\n"));
// (T141, T391.6: the tool ends here, whatever a browser that did not close left behind)
await leave(0);
