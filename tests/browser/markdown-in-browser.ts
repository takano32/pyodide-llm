// tests/browser/markdown-in-browser.ts (T554, T556): how the built model page draws an answer, in a real browser, with a
// made-up model worker in place of the page's (no Pyodide, no model): the worker says it is ready with a format that
// leaves the answer in <think>, and answers with tokens of Markdown that holds what must not be drawn.
//
//   npm run build && node tests/browser/markdown-in-browser.ts [chromium|firefox|webkit|chrome]
//
// Visits: the page as a visitor opens it (under the service worker: the libraries come from jsDelivr through it), the
// same with ?coi=off (no service worker), and one where jsDelivr's packages do not answer (with ?coi=off). It sees: the thinking stays
// plain text (its ** too), T520: in a fold above the answer that is open while it goes on and closed once the answer
// begins, whose line says how long the thought was (the made-up worker's stats); headings, lists, bold, italic, code and a table are drawn; the model's HTML, links, images
// and an onerror are not (no such element, no attribute but align and start, nothing ran) and are said as the text it
// wrote; a block drawn earlier is the same element at the end (only the blocks that changed are made again: T556); the
// answer is drawn far fewer times than it has tokens (T554), and whole at its end; without the libraries the answer is
// plain text, whole, with one line in the console that says so; no console error on any visit.
// (Without the libraries the answer is plain text below the same fold.)
// It does not see: a real model, offline (the service worker's copies: e2e's E2E_OFFLINE with a model that answers in a
// format), how it looks (preview.yml).
import * as playwright from "playwright-core";
import { serving } from "../lib/serving.ts";
import { closed, leave, scratch } from "../lib/leave.ts";

const engine = process.argv[2] ?? "chromium";
const channel = engine === "chrome" ? "chrome" : undefined;
const kind = (playwright as any)[channel ? "chromium" : engine];
const THOUGHT = "Let me think about **this** <b>first</b>.\n";
const ANSWER = "# Heading\n\nSome **bold**, *italic* and `code`.\nA second line.\n\n- one\n- two\n\n" +
  "| a | b |\n|:-|-:|\n| 1 | 2 |\n\n```js\nlet x = '<b>'; // a line far wider than a phone's screen, which scrolls in its block and never the page\n```\n\n" +
  "<img src=x onerror=\"window.__ran=1\"> [x](javascript:window.__ran=2) ![i](https://example.com/x.png) " +
  "<a href=\"https://example.com\">a</a> <script>window.__ran=3</script>\n\n> quoted\n\nThe end.";
const TEXT = `${THOUGHT}</think>\n\n${ANSWER}`;

/** Runs in the page before its scripts: the model's worker is a made-up one (other workers are as they were). */
function madeUpWorker(text: string) {
  const Real = window.Worker;
  (window as any).__draws = 0;
  (window as any).Worker = class extends EventTarget {
    onmessage: ((event: any) => void) | null = null;
    constructor(url: string | URL, options?: WorkerOptions) {
      if (!/\/_astro\/worker\.[\w-]+\.js/.test(String(url))) return new Real(url, options) as any;
      super();
      this.onmessage = null;
    }
    tell(data: any) {
      this.onmessage?.({ data });
    }
    postMessage(message: any) {
      if (message.type === "init" || message.type === "load") {
        setTimeout(() => this.tell({ type: "ready", load: message.load, pyodide: "0.0.0", backend: "made up", seq_len: 4096, heap: undefined, threads: 1, gpu: "",
          seconds: { pyodide: 0, download: 0, construct: 0 }, template: "<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n" }), 50);
      } else if (message.type === "generate") {
        const pieces = text.match(/[\s\S]{1,3}/g) ?? [];
        let i = 0;
        const next = () => {
          if (i === 6) {
            // T520: in the thought: its fold is open and says the model is thinking
            const fold = document.querySelector(".model .bubble > details.thought") as HTMLDetailsElement | null;
            (window as any).__thinking = fold ? { open: fold.open, line: fold.querySelector("summary")?.textContent } : null;
          }
          if (i === Math.floor(pieces.length / 2)) {
            // halfway: mark the first block drawn, which must be the same element at the end
            const first = document.querySelector(".model .bubble .markdown > div") as HTMLElement | null;
            if (first) first.dataset.mark = "halfway";
          }
          if (i < pieces.length) {
            this.tell({ type: "token", text: pieces[i++] });
            setTimeout(next, 1);
          } else {
            this.tell({ type: "done", threads: 1, gpuTokens: 0, gpuSampled: 0, gpu: undefined, tokens: pieces.length + 5, prompt_tokens: 5, sampled: pieces.length,
              tokens_per_second: 100, prompt_tokens_per_second: 100, first_token_seconds: 0.1, seconds: 1, thought: 7, thought_cut: false });
          }
        };
        next();
      }
    }
    terminate() {}
  };
  // every change of the answer's bubble, to count the draws
  new MutationObserver((records) => {
    if (records.some((record) => (record.target as Element).closest?.(".model .bubble") || record.target.parentElement?.closest(".model .bubble"))) (window as any).__draws += 1;
  }).observe(document, { subtree: true, childList: true, characterData: true });
}

const site = await serving();
const failures: string[] = [];
async function visit(query: string, { blocked = false } = {}) {
  const browser = await kind.launchPersistentContext(scratch("markdown-"), { headless: true, channel, viewport: { width: 360, height: 760 } });
  const page = browser.pages()[0] ?? await browser.newPage();
  const said: { type: string; text: string }[] = [];
  page.on("console", (message: any) => said.push({ type: message.type(), text: message.text() }));
  page.on("pageerror", (error: Error) => said.push({ type: "error", text: String(error) }));
  if (blocked) await browser.route(/cdn\.jsdelivr\.net\/npm\/|data\.jsdelivr\.com\/v1\/packages\/npm\//, (route: any) => route.abort());
  await page.addInitScript(madeUpWorker, TEXT);
  await page.goto(`${site.url}${query}`);
  for (;;) {
    try {
      await page.waitForFunction(() => !(document.getElementById("run") as HTMLButtonElement | null)?.disabled, null, { timeout: 60000 });
      break;
    } catch (error) {
      if (/context was destroyed|navigation/i.test(String(error))) continue;  // (the first visit reloads once)
      const status = await page.evaluate(() => document.getElementById("status-text")?.textContent).catch(() => "?");
      throw new Error(`${query}: the page did not come to ready (its status line: ${status}; its console: ${said.map((line) => line.text).join(" | ")})`);
    }
  }
  // the libraries are asked for at ready: give them their time, then answer
  if (!blocked) await page.waitForFunction(() => performance.getEntriesByType("resource").filter((e) => /\/\+esm$/.test(e.name)).length >= 2, null, { timeout: 60000 });
  else await page.waitForTimeout(500);
  await page.fill("#prompt", "Say something");
  await page.click("#run");
  await page.waitForFunction(() => document.querySelector(".model .meta summary"), null, { timeout: 60000 });
  const seen = await page.evaluate(() => {
    const bubble = [...document.querySelectorAll(".model .bubble")].pop()!;
    const all = [...bubble.querySelectorAll("*")];
    const details = bubble.querySelector(":scope > details.thought") as HTMLDetailsElement | null;
    return {
      text: bubble.textContent ?? "",
      thought: bubble.querySelector(":scope > details.thought > div")?.textContent ?? null,
      fold: details && { open: details.open, line: details.querySelector("summary")?.textContent ?? null },
      thinking: (window as any).__thinking ?? null,
      answer: bubble.querySelector(":scope > .answer")?.textContent ?? null,
      markdown: Boolean(bubble.querySelector(".markdown")),
      tags: [...new Set(all.map((element) => element.localName))].sort(),
      attributes: [...new Set(all.flatMap((element) => [...element.attributes].map((attribute: any) => attribute.name)))].sort(),
      inChat: [...document.querySelectorAll(".message.model :is(a, img, script, iframe, input)")].length,
      ran: (window as any).__ran ?? null,
      halfway: Boolean(bubble.querySelector("[data-mark=halfway]")),
      draws: (window as any).__draws,
      wide: document.documentElement.scrollWidth > innerWidth,
    };
  });
  await closed(() => browser.close());
  return { seen, said };
}
const tokens = TEXT.match(/[\s\S]{1,3}/g)!.length;
const check = (what: string, fact: any, why: string) => { if (!fact) failures.push(`${what}: ${why}`); };

for (const [query, name] of [["", "the page (its service worker)"], ["?coi=off", "?coi=off"]]) {
  const { seen, said } = await visit(query);
  check(name, seen.markdown, "the answer is not drawn as Markdown");
  check(name, seen.thought === THOUGHT.trim(), `the thinking is not plain text as it was written: ${JSON.stringify(seen.thought)}`);
  check(name, seen.thinking?.open === true && seen.thinking.line === "Thinking…", `the fold while it thinks: ${JSON.stringify(seen.thinking)}`);
  check(name, seen.fold?.open === false && seen.fold.line === "Thought for 7 tokens", `the fold at the end: ${JSON.stringify(seen.fold)}`);
  for (const tag of ["h1", "p", "strong", "em", "code", "pre", "ul", "li", "table", "th", "td", "br"]) check(name, seen.tags.includes(tag), `no ${tag} drawn (${seen.tags})`);
  for (const tag of seen.tags) check(name, ["details", "summary", "div", "h1", "p", "strong", "em", "code", "pre", "ul", "ol", "li", "table", "thead", "tbody", "tr", "th", "td", "br"].includes(tag), `${tag} drawn`);
  check(name, seen.attributes.every((attribute: string) => ["class", "align", "start", "data-mark"].includes(attribute)), `attributes ${seen.attributes}`);
  check(name, seen.inChat === 0 && seen.ran === null, `a link, image, script or box in the chat (${seen.inChat}), or the model's script ran (${seen.ran})`);
  for (const text of ["<img src=x onerror=\"window.__ran=1\">", "[x](javascript:window.__ran=2)", "![i](https://example.com/x.png)", "<script>window.__ran=3</script>", "> quoted", "**this** <b>first</b>"]) {
    check(name, seen.text.includes(text), `not said as written: ${text}`);
  }
  check(name, !seen.wide, "the page scrolls sideways at 360 px");
  check(name, seen.halfway, "the first block drawn halfway is not the same element at the end");
  check(name, seen.draws < tokens / 2, `drawn ${seen.draws} times for ${tokens} tokens`);
  const errors = said.filter((line) => line.type === "error");
  check(name, errors.length === 0, `console errors: ${errors.map((line) => line.text).join(" | ")}`);
  check(name, !said.some((line) => /^markdown:/.test(line.text)), "it said the libraries did not come");
  console.log(`markdown-in-browser: ${engine}, ${name}: ${seen.tags.length} kinds of elements drawn, ${seen.draws} draws for ${tokens} tokens`);
}
{
  // (without the service worker: Playwright's routes do not reach the requests a service worker makes in Firefox)
  const { seen, said } = await visit("?coi=off", { blocked: true });
  const name = "jsDelivr's packages blocked";
  check(name, !seen.markdown && seen.answer === ANSWER && seen.thought === THOUGHT.trim(), `not the plain text, whole: ${JSON.stringify(seen.text.slice(0, 80))}`);
  check(name, seen.fold?.open === false && seen.fold.line === "Thought for 7 tokens", `the fold at the end: ${JSON.stringify(seen.fold)}`);
  check(name, String(seen.tags) === "details,div,summary", `elements in the bubble: ${seen.tags}`);
  const told = said.filter((line) => /^markdown:/.test(line.text));
  check(name, told.length === 1 && told[0].type === "warning", `the console says ${told.length} times that the libraries did not come`);
  // (the browser's own line for each request it was told to drop is no error of the page's: Chromium's, Firefox's)
  const dropped = /^Failed to load resource: net::ERR_FAILED$|Cross-Origin Request Blocked: .* https:\/\/(data|cdn)\.jsdelivr\.(com|net)\//;
  const errors = said.filter((line) => line.type === "error" && !dropped.test(line.text));
  check(name, errors.length === 0, `console errors: ${errors.map((line) => line.text).join(" | ")}`);
  check(name, seen.draws < tokens / 2, `drawn ${seen.draws} times for ${tokens} tokens`);
  console.log(`markdown-in-browser: ${engine}, ${name}: plain text, ${seen.draws} draws for ${tokens} tokens; the console: ${told[0]?.text}`);
}
await site.close();
if (failures.length) {
  console.log(`FAILED\n${failures.map((failure) => `- ${failure}`).join("\n")}`);
  await leave(1);
}
console.log(`markdown-in-browser: ok (${engine})`);
await leave(0);
