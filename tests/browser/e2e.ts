// End-to-end check in a real browser: serves dist/ under the GitHub Pages base path, waits until the model is
// ready, runs the default prompt, and checks that text streams in and that the page itself never scrolls. The page
// must be cross-origin isolated too (T662), but where the query says coi=off or tests/lib/unisolated.ts knows the pair.
//
//   npm run build && node tests/browser/e2e.ts [model id] [chromium|firefox|webkit|msedge|chrome] [url of a deployed site]
//
// msedge and chrome are the browsers installed on the machine (Playwright calls them channels of chromium).
//
// The model id "local" opens stories260K.bin and tok512.bin of this directory through the folder button instead,
// as a visitor would open a model of their own disk. "hf" does the same with the files Hugging Face would publish
// for that model (tests/make/make_hf_fixture.py writes them), which the page converts in the browser. "url" reads the same
// model from huggingface.co by ?checkpoint=&tokenizer=, and an id that begins with hf- is fetched from there and
// converted (hundreds of megabytes, or gigabytes). hf:<owner>/<repository>[@<revision>] opens a repository that is in
// no list, by ?hf= (T105: to try a model before it is added). "default" opens the page with no model named, as a first
// visit does, and must open the list's DEFAULT_MODEL (T511.6: a model fetched from Hugging Face and converted).
//
// Needs a browser for playwright-core (a devDependency): `npx playwright-core install chromium` once.
// Mind the memory: a browser with Pyodide and a model takes 400 MB and more; keep `free -m` above 1 GB available.
//
// For CI (T82), three environment variables, all optional:
//   E2E_TIMEOUT    seconds this one run may take (default 900). Past it the run is recorded as timed out and the
//                  process ends, so that one stuck model never takes the rest of the job with it.
//   E2E_RESULTS    a file to append one JSON line to: the browser and its version, the model, the seconds to ready,
//                  tok/s, the backend line, and what failed. tests/lib/summary.ts turns those lines into one table.
//   E2E_ARTIFACTS  a directory: when the run fails or times out, a screenshot, the DOM and the last lines of the
//                  console go there, named after the browser and the model, and the status line as it changed (T506:
//                  what a page that no longer answers last said).
//   E2E_SILENCE    seconds (T506, default 120): a page that has answered the tool and then answers nothing for so long
//                  is taken for gone (its process ended), and the run fails there with what its status line last said.
//   E2E_BEAT       seconds (T373, default 300) between the lines that say how far a run has come and what its status
//                  line says (the first line, before the browser starts, says when it started).
//   E2E_CONSOLE    a file every line of the page's console is appended to as it comes (T380.2), whatever the run's end.
//   E2E_TWICE      when set: after the answer, the page is loaded again in the same browser, and the seconds to
//                  ready then go into the JSON line too (T99: a model converted from Hugging Face must come from what
//                  this browser kept, the origin private file system or the Cache API).
//   E2E_TWICE_QUERY with E2E_TWICE (T281): more of the second visit's URL, such as context=1024 (the context a kept
//                  conversion is read at, with nothing fetched again). The JSON line has the context of either visit.
//   E2E_OFFLINE    when set (T111): after the answer (the page as a visitor opens it: keeping copies is the default) the browser goes
//                  offline, loads the page again and must answer once more (Pyodide, NumPy and the page from the
//                  service worker's copies, the model from the worker's cache). T441: this tool's own server ends every
//                  connection as well meanwhile (Playwright's Firefox reaches localhost offline).
//   E2E_QUERY      more of the page's URL, such as hfParts=16&hfConnections=8 (T107), added to what the model needs
//                  and kept in the JSON line. With gpuTest=on (T148: the tests' flag; the page takes the GPU by default,
//                  and refuses a fallback adapter) a Chromium gets WebGPU without a GPU (SwiftShader, as
//                  tests/bench/bench-check.ts has it), the page takes it and every block of a prompt it can, and the run
//                  fails unless the prompt went through it.
//   E2E_PROMPT     a prompt to type instead of the page's own (T333)
//   E2E_TEXT       when set (T333): the whole answer as well, on a line `text: <JSON>` (what an answer ends with: a mark
//                  of the format written as text where a stop was missing)
//   E2E_GPU        swiftshader (T148): a Chromium gets SwiftShader's WebGPU without gpuTest=on, and the page must refuse
//                  it (a fallback adapter: the CPU in the GPU's place) before it compiles anything, and answer on the CPU
//                  (the status line says why: the fallback adapter, or a reason before it such as ?coi=off).
//   E2E_THEN       model ids of the list, separated by spaces: after the answer they are chosen one after another
//                  in the same page, as a visitor changes models, and each must answer too (the worker keeps one
//                  memory from model to model, T96). They write what the page sets for them, not 256 tokens.
//                  A model of Hugging Face says whether it was read from what was kept; one that shares a conversion
//                  with the first model (shares: a Qwen3's two forms, T649.5) must be.
//   E2E_QUOTA      a number of bytes (the review of T233; Chromium and the browsers of its channels): the quota of the site's
//                  origin is set to that, through the DevTools protocol (Storage.overrideQuotaForOrigin), so that a
//                  conversion larger than it must be refused where the page keeps it (T99: the origin private file
//                  system, or the Cache API): the page must say it was not kept and go on to answer. With E2E_TWICE the
//                  line "not kept for the second visit: <the reason the page gave>" says what the browser did.
//   E2E_LONG       a number of words (T115): the prompt is the numbers 1 to it, in place of the model's own, so that
//                  the keys and values grow to the end of a long context (a prompt past 2048 tokens takes the cache
//                  of 4096 positions through its last doubling, where it needs the most memory), whatever token
//                  would end the answer early. The answer may then take the whole context.
import fs from "node:fs";
import path from "node:path";
import os from "node:os";
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import * as playwright from "playwright-core";
import { DEFAULT_MODEL, MODELS } from "../../src/models.ts";
import { closed, leave, scratch } from "../lib/leave.ts";
import { serving } from "../lib/serving.ts";
import { unisolated } from "../lib/unisolated.ts";

const [model = "stories260K", engine = "chromium", deployed] = process.argv.slice(2);
// an id the list does not have opens the page's default model, and the run passed on it (T144: models.yml with a
// misspelt id answered with tiny-lm): such an id fails before a browser starts. So does one of E2E_THEN's.
for (const asked of [model, ...(process.env.E2E_THEN ?? "").split(/\s+/).filter(Boolean)]) {
  if (asked === model && /^(local|hf|url|default|hf:.+)$/.test(asked)) continue;
  if (!MODELS.some((entry) => entry.id === asked)) {
    console.error(`FAILED\n- no model ${asked} in this e2e's list, src/models.ts (the page would open its default model instead; a deployed site is to be checked with the e2e of its own commit)`);
    process.exit(1);
  }
}
// T651: the name of the model that is to answer, which the status line once ready and the line under an answer begin
// with (src/page/lines.ts: "<name> · "). An id of the list that a deployed page does not have yet (one added after
// its build) opens the page's default model, which answered, and the run passed (run 42157507542): the names tell them
// apart. "default" is the list's DEFAULT_MODEL; "local" and "url" open stories260K.bin, named by the file (a folder of
// a checkpoint and a tokenizer, as folder.ts names one without a settings file; ?checkpoint=, as address.ts names it by
// the last part of its path); "hf" is named by its settings file (tests/make/make_hf_fixture.py); hf:<owner>/<repository>
// by the repository, as address.ts's hfEntry() names one nobody listed.
const nameOf = (asked: string) => asked === "default" ? DEFAULT_MODEL.name
  : asked === "local" || asked === "url" ? "stories260K.bin"
  : asked === "hf" ? "stories260K from Hugging Face files"
  : asked.startsWith("hf:") ? asked.slice(3).split("@")[0]
  : MODELS.find((entry) => entry.id === asked)!.name;
// what a line says where it does not begin with the name asked for (the name it begins with: the part before " · ")
const namedOtherwise = (line: string, asked: string) => {
  const want = nameOf(asked);
  return line.startsWith(`${want} · `) ? null : `the model named ${JSON.stringify(line.split(" · ")[0])}, not ${JSON.stringify(want)}`;
};
// expected beginning of the greedy text, where the model is deterministic
const expected: Record<string, string> = {
  stories260K: "Once upon a time, there was a little girl named Lily. She loved to play outside in the park.",
  local: "Once upon a time, there was a little girl named Lily. She loved to play outside in the park.",
  // (T401: its files have a chat template, which writes the prompt as it is: the answer is the same text, after the
  // prompt, which a model of a template is not shown back)
  hf: ", there was a little girl named Lily. She loved to play outside in the park.",
  url: "Once upon a time, there was a little girl named Lily. She loved to play outside in the park.",
  "stories15M-f32": "Once upon a time, there was a little girl named Lily. She loved to play outside in the sunshine.",
};

let server;
let url = deployed;
// T441: while E2E_OFFLINE's visit is offline, this tool's own server ends every connection without an answer as well:
// Playwright's Firefox goes on reaching localhost when it is told it is offline (tests/browser/updated-in-browser.ts's offlineNow())
let serverOffline = false;
if (!url) {
  // plain static files and no special headers, like GitHub Pages (T391.6: tests/lib/serving.ts)
  server = await serving(undefined, { instead: () => (serverOffline ? "drop" : undefined) } as any);
  url = server.url;
}

const channel = ["msedge", "chrome"].includes(engine) ? engine : undefined;
const started = Date.now();
// The time limit is set before the browser starts: a run that hangs in launch() or newPage() (the Windows WebKit of
// T70 looked like one) must end by it too, not by the job's own limit. Until the page exists there is nothing to
// keep but the reason. (Fable's review of T82.)
let browser: any, browserVersion = "", page: any;
// (T506: the status line as it changed, kept below once there is a page; here, for the time limit to read)
const statusLines: string[] = [];
let statusNow: string | undefined;
const limit = Number(process.env.E2E_TIMEOUT ?? 900) * 1000;
// T373: a line before anything can hang, and one every five minutes until the run ends, with what the status line
// says: a run the job's own limit ends (its log is all there is then: no artifact is kept) still says how far it came.
// (One WebKit run on the site just deployed said nothing for 47 minutes and left no log, run 37955775249.)
console.log(`e2e: ${engine}, ${model}: started at ${new Date(started).toISOString()}, a limit of ${limit / 1000}s`);
const heartbeat = setInterval(() => {
  console.log(`e2e: ${engine}, ${model}: ${((Date.now() - started) / 1000).toFixed(0)}s in, the status line says ${statusNow === undefined ? "nothing yet" : JSON.stringify(statusNow)}`);
}, Number(process.env.E2E_BEAT ?? 300) * 1000);
// (and where stdout no longer drains, the process ends anyway: a stuck pipe kept no time limit)
const exitAfter = (code: number, line: string) => {
  setTimeout(() => process.exit(code), 10e3);
  process.stdout.write(line, () => process.exit(code));
};
const watchdog = setTimeout(async () => {
  const seconds = limit / 1000;
  record({ ok: false, timedOut: true, failures: [`timed out after ${seconds}s`] });
  if (page) await keepArtifacts(`timed out after ${seconds}s`);
  console.error(`FAILED\n- timed out after ${seconds}s (the status line last said: ${statusLines.at(-1) ?? "nothing"})`);
  // stdout may be a pipe (| tee): let it drain before the process ends
  exitAfter(2, `${engine} ${browserVersion}, ${model}: timed out after ${seconds}s\n`);
}, limit);
const kind = (playwright as any)[channel ? "chromium" : engine], viewport = { width: 390, height: 844 };
// T135, T148: a runner has no GPU; SwiftShader stands in (its speed means nothing), taken with ?gpuTest=on, refused without
// (T156's review: gpuTest=only too, a model the GPU can take on the GPU alone: the page's path of a model too large to
// hold twice, its weights to the GPU as they come and a conversion kept as it came)
const gpuTest = /(^|&)gpuTest=(on|only)(&|$)/.test(process.env.E2E_QUERY ?? "");
const swiftShader = gpuTest || process.env.E2E_GPU === "swiftshader";
const args = swiftShader && kind === playwright.chromium ? ["--enable-unsafe-webgpu", "--enable-features=Vulkan", "--use-webgpu-adapter=swiftshader"] : [];
if (process.env.E2E_TWICE) {
  // A profile on disk, as a visitor's browser has: Playwright's usual context is like private browsing, and WebKit
  // kept nothing across a reload there (T99)
  browser = await kind.launchPersistentContext(scratch("e2e-profile-"), { headless: true, channel, viewport, args });
  browserVersion = browser.browser()?.version() ?? "";  // Playwright says a persistent context may not know its browser
  page = browser.pages()[0] ?? await browser.newPage();
} else {
  browser = await kind.launch({ headless: true, channel, args });
  browserVersion = browser.version();
  page = await browser.newPage({ viewport });
}
const errors: string[] = [];
// every line of the console, for the artifacts of a failed run: the last ones say where it stopped
const consoleLines: string[] = [];
const remember = (line: string) => {
  // (T380.2, E2E_CONSOLE: a file every line is appended to as it comes, also of a run that passes: to hold a visit
  // where nothing failed to "nothing more on the console than before")
  if (process.env.E2E_CONSOLE) fs.appendFileSync(process.env.E2E_CONSOLE, `${line}\n`);
  consoleLines.push(`${((Date.now() - started) / 1000).toFixed(1)}s ${line}`);
  if (consoleLines.length > 200) consoleLines.shift();
};
page.on("pageerror", (error: Error) => {
  errors.push(String(error));
  remember(`[pageerror] ${error}`);
});
// T389: the parts of a model the worker said broke off and were fetched again (worker/sources.js). Firefox on Windows
// breaks a body off now and then ("Error in input stream", T97) and says so on the console in its own words too; with
// the worker's line beside it that is a break the page recovered from, and not a failure of the page.
let refetched = 0;
// (Firefox words it as `[JavaScript Error: "Failed to read data from the ReadableStream: “TypeError: Error in input stream”."]`,
// as run 38046609290 printed it: not at the start of the text)
const BROKEN_STREAM = /Failed to read data from the ReadableStream: /;
let threadsNotReached;  // (T661: the console line of worker/load.ts's startThreads(), the first of the visit)
let threadReports = 0;  // T172: the page's lines about the worker's search for the number of threads
// T397: the worker loads Pyodide's jinja2 before it first converts a model, for the model's chat template. What it
// asked the CDN for (the wheel's name, as Pyodide's lock has it)
let jinjaAsked;
// T360: what huggingface.co answered 404 of the files a conversion asks for that a repository may not have (the
// tokenizer's candidates, the template, the index of shards): the conduct takes that as "not there" and goes on, and
// WebKit says each such answer on the console as an error, which is then no failure of the page
const MAY_BE_MISSING = /^https:\/\/huggingface\.co\/[^?]+\/resolve\/[^/]+\/(tokenizer\.json|tokenizer\.model|spiece\.model|chat_template\.jinja|tokenizer_config\.json|[^/]+\.index\.json)$/;
let missingAnswered = 0;
page.context().on("response", (response: any) => {
  if (response.status() === 404 && MAY_BE_MISSING.test(response.url())) missingAnswered++;
});
page.context().on("request", (request: any) => {
  const wheel = /\/(jinja2-[^/?]+\.whl)/i.exec(request.url());
  if (wheel) jinjaAsked ??= wheel[1];
});
page.on("console", (message: any) => {
  if (message.type() === "error") errors.push(message.text());
  if (/^threads: /.test(message.text())) threadReports++;
  // T661's review: the worker's line where ?threads=N was not reached, kept in the run's JSON line (a run that passes keeps no console)
  if (/^threads: \?threads=\d+ was not reached /.test(message.text())) threadsNotReached ??= message.text();
  if (/ broke off \(.*\): fetched again$/.test(message.text())) refetched++;
  remember(`[${message.type()}] ${message.text()}`);
});

// T506: what the status line said, as it changed (asked every two seconds, the last sixty kept). A page that stops
// answering still leaves the line it last showed and when, and what led to it. And a page that has answered and then
// answers nothing for E2E_SILENCE seconds is gone: the run fails there, not at its time limit. (A WebKit whose process
// the runner ended, out of memory in the middle of a 27B's download, left "status: (no answer)", no picture and no
// "crash" from Playwright, and each such run waited ten to seventy minutes for nothing.)
const silence = Number(process.env.E2E_SILENCE ?? 120) * 1000;
let answeredAt: number | undefined, gone = false;
// the page is gone: what it last said is kept, and the process ends
const lost = async (how: string) => {
  if (gone) return;
  gone = true;
  clearTimeout(watchdog);
  const reason = `${how} after ${((Date.now() - started) / 1000).toFixed(1)}s (its status line last said: ${statusNow ?? "nothing"})`;
  remember(`[gone] ${reason}`);
  record({ ok: false, timedOut: false, failures: [reason] });
  await keepArtifacts(reason);
  console.error(`FAILED\n- ${reason}`);
  exitAfter(1, `${engine} ${browserVersion}, ${model}: ${reason}\n`);
};
const statusWatch = setInterval(async () => {
  const text = await Promise.race([page.evaluate(() => document.getElementById("status-text")?.textContent ?? ""),
    new Promise((resolve) => setTimeout(resolve, 1500))]).catch(() => undefined);
  if (text === undefined) {
    if (answeredAt && Date.now() - answeredAt > silence) await lost(`the page stopped answering (nothing for ${silence / 1000}s)`);
    return;
  }
  answeredAt = Date.now();
  if (text === statusNow) return;
  statusNow = text;
  statusLines.push(`${((Date.now() - started) / 1000).toFixed(1)}s [status] ${text}`);
  if (statusLines.length > 60) statusLines.shift();
}, 2000);
// (where the browser does tell Playwright that the page's process ended, at once)
page.on("crash", () => lost("the page crashed"));

// What is left behind when a run fails: in CI nothing else of it remains (T82)
async function keepArtifacts(reason: string) {
  const directory = process.env.E2E_ARTIFACTS;
  if (!directory) return;
  fs.mkdirSync(directory, { recursive: true });
  const name = path.join(directory, `${engine}-${model}`.replace(/[^\w.-]+/g, "_"));
  // a page that hangs may not answer these either: none of them may keep the run from ending
  const within = <T>(promise: Promise<T>): Promise<T | void> => Promise.race([promise, new Promise<void>((resolve) => setTimeout(resolve, 15000))]).catch(() => {});
  const status = await within(page.evaluate(() => document.getElementById("status-text")?.textContent ?? ""));
  await within(page.screenshot({ path: `${name}.png`, fullPage: true }));
  const html = await within<string>(page.content());
  if (html) fs.writeFileSync(`${name}.html`, html);
  fs.writeFileSync(`${name}.log`, [`${engine} ${browserVersion}, ${model}: ${reason}`, `status: ${status ?? "(no answer)"}`, "",
    ...consoleLines, "", "the status line, as it changed:", ...statusLines].join("\n") + "\n");
}

// One JSON line per run, for tests/lib/summary.ts
function record(entry: Record<string, any>) {
  const file = process.env.E2E_RESULTS;
  if (!file) return;
  const extra = process.env.E2E_QUERY ? { query: process.env.E2E_QUERY } : {};
  // (T233's review: a results file in a folder that was not there threw here, in the very handler that records what threw: the
  // handler ran again and again, 15,694 lines of "FAILED" in a log)
  fs.mkdirSync(path.dirname(file), { recursive: true });
  // (T84: the CPU's name too, since GitHub's runners differ from run to run; "unknown" on arm64, AGENTS.md)
  fs.appendFileSync(file, JSON.stringify({ engine, browserVersion, model, os: `${os.platform()} ${os.arch()}`, cpu: os.cpus()[0]?.model ?? null,
    ...extra, ...entry }) + "\n");
}

// Anything that throws (a navigation that fails, a closed page) is a failed run too, and must be recorded as one
process.on("uncaughtException", async (error: Error) => {
  console.error(`FAILED\n- ${error.message ?? error}`);
  try {
    record({ ok: false, timedOut: false, failures: [String(error.message ?? error)] });
  } catch (recording) {
    console.error(`(the run could not be recorded: ${(recording as Error).message ?? recording})`);
  }
  if (page) await keepArtifacts(String(error.message ?? error));
  process.exit(1);
});

const opens = model === "local" || model === "hf";
// (T511.6: "default" names nothing; what it opens is the list's default, and the checks of that model hold for it)
const id = model === "default" ? DEFAULT_MODEL.id : model;
// the page asks before it fetches more than 500 MB
page.on("dialog", (dialog: any) => dialog.accept());
const tinyllamas = "https://huggingface.co/karpathy/tinyllamas/resolve/main/stories260K";
const [repository, revision] = model.startsWith("hf:") ? model.slice(3).split("@") : [];
const query = model === "url" ? `checkpoint=${encodeURIComponent(`${tinyllamas}/stories260K.bin`)}&tokenizer=${encodeURIComponent(`${tinyllamas}/tok512.bin`)}`
  : repository ? `hf=${encodeURIComponent(repository)}${revision ? `&revision=${encodeURIComponent(revision)}` : ""}`
  : model === "default" ? "" : `model=${opens ? "stories3_5M" : model}`;
if (process.env.E2E_QUOTA) {
  // (the quota is per origin and stays through the reload the first visit makes; the override is taken off when the page closes)
  const protocol = await page.context().newCDPSession(page);
  const origin = new URL(url).origin;
  await protocol.send("Storage.overrideQuotaForOrigin", { origin, quotaSize: Number(process.env.E2E_QUOTA) });
  console.log(`quota of ${origin} set to ${Number(process.env.E2E_QUOTA).toLocaleString("en")} bytes`);
}
const visited = `${url}?${query}${process.env.E2E_QUERY ? `&${process.env.E2E_QUERY}` : ""}`;
await page.goto(visited);
if (process.env.E2E_QUOTA) {
  // what the page itself is told of its quota (the reload of the first visit may interrupt the question: asked again)
  for (let attempt = 0; attempt < 5; attempt++) {
    try {
      console.log(`storage estimate in the page: ${JSON.stringify(await page.evaluate(() => navigator.storage.estimate()))}`);
      break;
    } catch {
      await page.waitForTimeout(1000);
    }
  }
}
// T93: the first visit reloads once, under the service worker that makes the page cross-origin isolated (coi.js):
// a wait that the reload interrupts starts again on the new page
const acrossReload = async <T>(wait: () => Promise<T>): Promise<T> => {
  for (;;) {
    try {
      return await wait();
    } catch (error) {
      if (!/destroyed|navigat|detached/i.test(String((error as Error).message))) throw error;
    }
  }
};
// (during the reload the page may have no button yet: that is "not yet", not an error)
const idle = () => acrossReload(() => page.waitForFunction(() => (document.getElementById("run") as HTMLButtonElement | null)?.disabled === false || document.querySelector(".error"), null, { timeout: 0 }));
await idle();
if (opens) {
  const repository = fileURLToPath(new URL("../../", import.meta.url));  // (T498: a path on Windows and with spaces too)
  let chosen = [`${repository}stories260K.bin`, `${repository}tok512.bin`];
  if (model === "hf") {
    const directory = scratch("hf-fixture-");
    // (T385: stored as bfloat16, a type with a kernel's reader: the conversion is to read it on the kernel)
    execFileSync("python3", [`${repository}tests/make/make_hf_fixture.py`, directory, "BF16"]);
    chosen = fs.readdirSync(directory).map((name: string) => path.join(directory, name));
  }
  await page.setInputFiles("#files", chosen);
  await page.waitForFunction(() => /^stories260K(\.bin| from Hugging Face files) ·|^Could not/.test(document.getElementById("status-text")?.textContent ?? ""), null, { timeout: 0 });
  await idle();
}
const readySeconds = (Date.now() - started) / 1000;
// T148: the model is ready before the GPU is: where there is a GPU to see, the status line's verdict on it first (the
// layers on SwiftShader and its shaders compiled, with gpuTest=on: minutes; refused without it: at once)
let gpuVerdict = null;
if (swiftShader && kind === playwright.chromium) {
  await page.waitForFunction(() => /on WebGPU(?! where)|prompts on the CPU \(/.test(document.getElementById("status-text")?.textContent ?? ""), null, { timeout: 0 });
  gpuVerdict = { seconds: (Date.now() - started) / 1000 - readySeconds, status: await page.evaluate(() => document.getElementById("status-text")?.textContent ?? "") };
  console.log(`the GPU's verdict ${gpuVerdict.seconds.toFixed(1)}s after ready: ${gpuVerdict.status}`);
}
// T84: the worker's own breakdown (Pyodide, download, the conversion's share of it, Llama()) and its memory
const reported = await page.evaluate(() => (window as any).__ready ?? null).catch(() => null);
// By default a model writes until its context is full (4096 tokens for llm-jp-3-150m). The test, and every tok/s in
// the documents, is about 256 tokens: set that in the settings, as a visitor would. (Not with E2E_LONG: the 256
// count the prompt too, and the long prompt is there to fill the context.) T337: Agents-A1's format alone is 241
// tokens (the template's system turn), and a prompt of 259 does not fit in 256: 512 for it. T255: and for SmolLM3,
// whose template's system turn is as long where it thinks. T604: and 768 for Lumi v2, whose template's default system
// turn makes a prompt of 499.
const tokens = /^hf-lumi-v2-/.test(id) ? "768" : /^hf-(agents-a1|smollm3)-/.test(id) ? "512" : "256";
// (T577: not where the query says steps=: the page read it from the URL, models.yml's query=gpuTest=on&steps=16 for a
// GPU's steps on SwiftShader, which writes 256 tokens in more than the job's 30 minutes)
const stepsSaid = /(^|&)steps=/.test(process.env.E2E_QUERY ?? "");
const stepsAsked = Number(/(^|&)steps=(\d+)/.exec(process.env.E2E_QUERY ?? "")?.[2]);
if (!process.env.E2E_LONG && !stepsSaid) await page.evaluate((tokens: string) => {
  const steps = document.getElementById("steps") as HTMLInputElement;
  steps.value = tokens;
  steps.dispatchEvent(new Event("input"));
}, tokens);
// T333: E2E_PROMPT, a prompt of the test's instead of the entry's (a short question, whose answer ends before the
// 256 tokens: whether it stops at a stop token)
if (process.env.E2E_PROMPT) await page.fill("#prompt", process.env.E2E_PROMPT);
if (process.env.E2E_LONG) {
  await page.fill("#prompt", Array.from({ length: Number(process.env.E2E_LONG) }, (_, i) => i + 1).join(" "));
}
// T172: until an answer's speed line is there, the button stays the stop button and the model stays chosen. The
// worker's reports in the middle of a text (the search for the number of threads, which runs inside a text since T93's
// stage 2b) once read as "the worker is idle": the button went back to Run, and a press started a second text on the
// same engine. Every answer is watched (the first, E2E_THEN's, the offline one): the count of speed lines as it is
// sent is the mark of "not answered yet". Whether a report came during the answer is in the console ("threads:") and
// in the record, so that a pass without one is not taken for a pass with one.
async function watchAnswer() {
  await page.evaluate(() => {
    (window as any).__answered = document.querySelectorAll(".model .meta").length;
    (window as any).__early = [];
    if ((window as any).__watching) return;
    (window as any).__watching = true;
    const run = document.getElementById("run")!, select = document.getElementById("model") as HTMLSelectElement;
    const answered = () => document.querySelectorAll(".model .meta").length > (window as any).__answered;
    new MutationObserver(() => {
      if (!answered() && run.getAttribute("aria-label") === "Run") (window as any).__early.push("the button went back to Run");
      if (!answered() && !select.disabled) (window as any).__early.push("the choice of model came back");
    }).observe(document.body, { attributes: true, subtree: true, attributeFilter: ["aria-label", "disabled"] });
  });
  const before = threadReports;
  return async (name: string) => {
    const early = await page.evaluate(() => (window as any).__early);
    if (early.length) failures.push(`${name}before the answer ended: ${[...new Set(early)].join(", ")}`);
    // (T378.5: and once it has ended they are back: the page draws the button from what its owner says is going on,
    // and the worker's idle is said and drawn in two lines)
    const late = await page.evaluate(() => [document.getElementById("run")!.getAttribute("aria-label") !== "Run" && "the button did not go back to Run",
      (document.getElementById("model") as HTMLSelectElement).disabled && "the choice of model did not come back"].filter(Boolean));
    if (late.length) failures.push(`${name}after the answer ended: ${late.join(", ")}`);
    const count = threadReports - before;
    console.log(`${name}thread reports during the answer: ${count}`);
    return count;
  };
}
const failures: string[] = [];
const answerWatched = await watchAnswer();
// Enter alone breaks the line
await page.press("#prompt", "Control+Enter");
await page.waitForFunction(() => document.querySelector(".model .meta") || document.querySelector(".error"), null, { timeout: 0 });
const result = await page.evaluate(() => ({
  text: document.querySelector(".model .bubble")?.textContent ?? "",
  // the closed line; the breakdown below it is in the same element
  meta: document.querySelector(".model .meta summary")?.textContent ?? "",
  // the breakdown's line of the prompt (T135: "prompt 40 tokens on WebGPU · …")
  prompt: [...document.querySelectorAll(".model .meta *")].map((e) => e.textContent).find((t) => /^prompt \d/.test(t ?? "")) ?? "",
  // T152: and of the tokens written ("generated 60 tokens on WebGPU · …")
  generated: [...document.querySelectorAll(".model .meta *")].map((e) => e.textContent).find((t) => /^generated \d/.test(t ?? "")) ?? "",
  error: document.querySelector(".error .bubble")?.textContent ?? "",
  // which kernels this browser got: "SIMD kernels, int8, relaxed SIMD", or less
  status: document.getElementById("status-text")?.textContent ?? "",
  pageScrolls: document.documentElement.scrollHeight > innerHeight,
  // T93: whether the service worker made the page cross-origin isolated (the software threads need it)
  isolated: self.crossOriginIsolated,
}));
if (result.error) failures.push(`the page reported: ${result.error}`);
const recovered = errors.filter((text) => BROKEN_STREAM.test(text)).slice(0, refetched);
if (recovered.length) console.log(`parts that broke off and were fetched again: ${refetched} (the browser's ${recovered.length} lines about them are no failure)`);
// (T360: as many lines of a 404 as the files huggingface.co said a repository has not, of those it may not have)
const missing = errors.filter((text) => /Failed to load resource: the server responded with a status of 404/.test(text)).slice(0, missingAnswered);
if (missing.length) console.log(`files a repository may not have, answered 404: ${missingAnswered} (the browser's ${missing.length} lines about them are no failure)`);
recovered.push(...missing);
// (T983: index.html declares interactive-widget=resizes-content for Android Chrome; WebKit logs an ignored-key message)
const viewportHint = errors.filter((text) => /Viewport argument key "interactive-widget" not recognized and ignored/.test(text));
recovered.push(...viewportHint);
const unexplained = errors.filter((text) => !recovered.includes(text) || (recovered.splice(recovered.indexOf(text), 1), false));
if (unexplained.length) failures.push(`console errors: ${unexplained.join(" | ")}`);
if (!/tok\/s/.test(result.meta)) failures.push("no speed line under the answer");
// T651: the model that got ready and answered is the one asked for (a page without it opens its default)
// (the status line once the answer is there is the ready one again, its GPU's verdict and all: the name begins it)
for (const [where, line] of [["the status line", result.status], ["the line under the answer", result.meta]]) {
  const otherwise = !result.error && line && namedOtherwise(line, model);
  if (otherwise) failures.push(`${where} says ${otherwise} (${line})`);
}
if (result.pageScrolls) failures.push("the page itself scrolls");
// T662: a page that is not cross-origin isolated answers on one thread, and the run once passed on it: it fails, but where
// the visit asked for no isolation (?coi=off) or the system and browser are a pair known not to isolate (tests/lib/unisolated.ts)
const notIsolated = unisolated({ isolated: result.isolated, os: `${os.platform()} ${os.arch()}`, engine, visited });
if (notIsolated) failures.push(notIsolated);
// (T577: an answer the query cut short with steps= is the start of the expected text, which it does not reach)
// (and the URL's steps= stood: the page wrote no more tokens than it, the prompt's counted: a test that overrode it ran to 256)
const wrote = Number(/(\d+) tokens/.exec(result.generated ?? "")?.[1]);
if (stepsAsked > 0 && wrote > stepsAsked) failures.push(`the query says steps=${stepsAsked} and the page wrote ${wrote} tokens`);
const begins = (text: string, want: string) => text.startsWith(want) || (stepsSaid && want.startsWith(text.trim()) && text.trim().length > 0);
if (expected[model] && !begins(result.text, expected[model])) failures.push(`unexpected text: ${result.text.slice(0, 120)}`);
// T231's review: no check above says an answer is a real one. JavaScriptCore on x86-64 wrote "edListedlyedlyedList..." with a
// ternary model and the run passed: an answer, a speed line, no error. 160 characters of any language have a dozen different
// ones at the least (that one has 8); where fewer, the engine has gone wrong, or the model has fallen into a loop
if (result.text.length >= 100 && new Set(result.text.slice(0, 160)).size < 10) failures.push(`the answer looks like nonsense: ${result.text.slice(0, 80)}`);
if (gpuTest && !/on WebGPU/.test(result.prompt)) failures.push(`the prompt did not go through the GPU (${result.prompt || "no prompt line"}; ${result.status})`);
// T152: where the status says the GPU takes the answers (a model it takes them of), they went through it
if (gpuTest && /answers on WebGPU/.test(result.status) && !/on WebGPU/.test(result.generated)) {
  failures.push(`the tokens did not go through the GPU (${result.generated || "no line of the tokens"}; ${result.status})`);
}
// (refused as a fallback adapter, or before that for another reason: a page that is not cross-origin isolated)
if (swiftShader && !gpuTest && (!/prompts on the CPU \(/.test(gpuVerdict?.status ?? "") || /on WebGPU/.test(result.prompt))) {
  failures.push(`SwiftShader was not refused (${gpuVerdict?.status}; ${result.prompt})`);
}
// T397: a model converted in this visit (nothing is kept in a new profile) had jinja2 asked for (T640.14: where it did
// not come, the conversion failed, as one without NumPy does)
if (/^hf([-:]|$)/.test(id)) {
  if (!jinjaAsked) failures.push("the conversion did not ask Pyodide for jinja2");
  console.log(`jinja2: ${jinjaAsked ?? "not asked for"}`);
}
// T385: where the page runs on the SIMD kernels, a conversion widens every stored type that has a kernel's reader on
// the kernel (without it, the conversion is only slower, and nothing else says so). The ready message says how each
// was read (a conversion kept before says nothing: it is not converted again)
if (reported?.widened) {
  const read = Object.entries(reported.widened);
  console.log(`widened: ${read.map(([type, how]) => `${type} on ${how === "kernel" ? "the kernel" : how}`).join(", ") || "no stored type that has a kernel's reader"}`);
  const plain = read.filter(([, how]) => how !== "kernel").map(([type]) => type);
  if (/SIMD kernels/.test(result.status) && plain.length) failures.push(`the conversion read ${plain.join(", ")} with NumPy, where the kernels were there`);
}
console.log(`${engine} ${browserVersion}, ${model}: ready in ${readySeconds.toFixed(1)}s, ${result.meta}`);
console.log(`status: ${result.status}${result.isolated ? "" : " (not cross-origin isolated)"}`);
if (model === "default") {
  const opened = await page.evaluate(() => (document.getElementById("model") as HTMLSelectElement).value);
  console.log(`opened: ${opened} (the default)`);
  if (opened !== DEFAULT_MODEL.id) failures.push(`a visit naming no model opened ${opened}, not the default ${DEFAULT_MODEL.id}`);
}
if (repository) {
  // T505.3: which file a repository nobody listed was opened by, as the page's list and its address say (a repository of
  // GGUFs alone: the best of them, chosen by the page)
  console.log(`opened: ${await page.evaluate(() => `${(document.getElementById("model") as HTMLSelectElement).selectedOptions[0]?.textContent} (${location.search})`)}`);
}
if (result.prompt) console.log(result.prompt);
if (result.generated) console.log(result.generated);
const threadReportsSeen = await answerWatched("");
console.log(result.text.slice(0, 160).replace(/\n/g, " / "));
if (process.env.E2E_TEXT) console.log(`text: ${JSON.stringify(result.text)}`);
const then = [];
for (const next of (process.env.E2E_THEN ?? "").split(/\s+/).filter(Boolean)) {
  if (failures.length) break;
  const switched = Date.now();
  await page.evaluate(() => { (window as any).__ready = null; });
  await page.selectOption("#model", next);
  await page.waitForFunction(() => (window as any).__ready || document.querySelector(".error"), null, { timeout: 0 });
  await idle();
  const answered = await page.evaluate(() => document.querySelectorAll(".model .meta").length);
  const readySeconds = (Date.now() - switched) / 1000;
  // (T649.5: whether a model of Hugging Face was read from what this browser kept, and why not: the other entry of a
  // conversion two entries share (shares) is read from what the first kept, and not fetched again)
  const how = await page.evaluate(() => ({ fromCache: Boolean((window as any).__ready?.fromCache), keptIn: (window as any).__ready?.keptIn ?? null, miss: (window as any).__ready?.keptMiss ?? null }));
  const shared = MODELS.find((entry) => entry.id === next)?.shares?.includes(id) ?? false;
  if (/^hf[-:]/.test(next)) console.log(`then ${next}: ${how.fromCache ? `kept in ${how.keptIn}` : `not kept: ${how.miss}`}${shared ? ` (shares one conversion with ${id})` : ""}`);
  if (shared && !how.fromCache) failures.push(`then ${next}: shares one conversion with ${id}, and was not read from what was kept: ${how.miss}`);
  // the URL names the model now open, and no other (a reload, or a switch of the panel, opens what it names)
  const named = await page.evaluate(() => Object.fromEntries(new URL(location.href).searchParams));
  if (named.model !== next || named.hf || named.checkpoint) failures.push(`then ${next}: the URL names ${named.hf ?? named.checkpoint ?? named.model}`);
  const watched = await watchAnswer();
  await page.press("#prompt", "Control+Enter");
  await page.waitForFunction((count: number) => document.querySelectorAll(".model .meta").length > count || document.querySelector(".error"), answered, { timeout: 0 });
  const last = await page.evaluate(() => {
    const final = (selector: string) => [...document.querySelectorAll(selector)].pop()?.textContent ?? "";
    return { meta: final(".model .meta summary"), text: final(".model .bubble"), error: final(".error .bubble"),
             status: document.getElementById("status-text")?.textContent ?? "", heap: (window as any).__ready?.heap ?? null };
  });
  console.log(`then ${next}: ready in ${readySeconds.toFixed(1)}s, ${last.meta || last.error}`);
  console.log(`status: ${last.status}`);
  then.push({ model: next, readySeconds, ...last, threadReports: await watched(`then ${next}: `) });
  console.log(last.text.slice(0, 160).replace(/\n/g, " / "));
  if (last.error || !/tok\/s/.test(last.meta)) failures.push(`then ${next}: ${last.error || "no answer"}`);
  for (const [where, line] of [["the status line", last.status], ["the line under the answer", last.meta]]) {
    const otherwise = !last.error && line && namedOtherwise(line, next);
    if (otherwise) failures.push(`then ${next}: ${where} says ${otherwise} (${line})`);
  }
}
let again = null;
if (process.env.E2E_TWICE && !failures.length) {
  // what the browser holds, as the page lists it (src/runtime/kept.js)
  const listKept = () => page.evaluate(async () => {
    // (T367.3: kept.js is no file of the site now but a chunk of the worker's bundle, _astro/kept.<hash>.js: the page
    // that is open has its own copy of it inside its script. The worker's text names the chunk it reads.)
    const worker = performance.getEntriesByType("resource").map((entry) => entry.name).find((name) => /\/_astro\/worker\.[\w-]+\.js$/.test(name));
    const chunk = worker && /kept\.[\w-]+\.js/.exec(await (await fetch(worker)).text())?.[0];
    if (!chunk) throw new Error("no kept chunk is named by the worker");
    const module = await import(new URL(chunk, worker).href);
    return (await module.keptModels()).map(({ where, manifest }: { where: string; manifest: { name: string } }) => `${manifest.name} in ${where}`);
  }).catch((error: Error) => [`(could not list: ${error.message})`]);
  const kept = await listKept();
  // T296 (its review): where the GPU is on SwiftShader (gpuTest), what the page kept of the GPU's choices for this device before
  // the second visit (its "gpu:<model>" records, which hold a token's attention), the breakdown's line of the GPU the first
  // visit showed, and the second's after it: the page's chain from the worker's "ready" through localStorage to the next
  // visit's init, which no other run reads. The second visit's line says "(remembered)" where the worker took the
  // forms the page gave it (the attention of a token with them: gpu/tokenattention.ts, whose console is the worker's)
  const gpuLooked = () => page.evaluate(() => ({
    kept: Object.fromEntries(Object.keys(localStorage).filter((name) => /^gpu:/.test(name) && name !== "gpu:usage").map((name) => [name, localStorage.getItem(name)])),
    lines: [...document.querySelectorAll("#load-stats > div")].map((row) => row.textContent).filter((text) => /^WebGPU /.test(text)) })).catch(() => ({ kept: {}, lines: [] }));
  const gpuBefore = swiftShader && kind === playwright.chromium ? await gpuLooked() : null;
  const reloaded = Date.now();
  // (T281: E2E_TWICE_QUERY, more of the second visit's URL, such as context=1024: the page opened there in place of the
  // reload)
  if (process.env.E2E_TWICE_QUERY) await page.goto(`${visited}&${process.env.E2E_TWICE_QUERY}`, { waitUntil: "load" });
  else await page.reload({ waitUntil: "load" });
  // the new page's own report of ready: the old page's must not count
  await acrossReload(() => page.waitForFunction(() => (window as any).__ready || document.querySelector(".error"), null, { timeout: 0 }));
  const ready = await page.evaluate(() => (window as any).__ready ?? null).catch(() => null);
  let gpuAgain = null;
  if (gpuBefore?.lines.length) {
    await acrossReload(() => page.waitForFunction(() => /on WebGPU(?! where)|prompts on the CPU \(/.test(document.getElementById("status-text")?.textContent ?? ""), null, { timeout: 0 }));
    gpuAgain = await gpuLooked();
    console.log(`again, the GPU: kept before ${JSON.stringify(gpuBefore.kept)}; the first visit's line ${JSON.stringify(gpuBefore.lines)}; ` +
      `the second's ${JSON.stringify(gpuAgain.lines)}; kept after ${JSON.stringify(gpuAgain.kept)}`);
    const tokens = (gpu: any) => gpu.lines.some((line: any) => / a token by /.test(line ?? ""));
    if (tokens(gpuBefore) && !Object.values(gpuBefore.kept).some((text: any) => /"tokenAttention":/.test(String(text ?? "")))) failures.push("the first visit's GPU chose a token's attention and the page kept none of it");
    if (gpuAgain.lines.length && !gpuAgain.lines.every((line: any) => / \(remembered\) /.test(line ?? ""))) failures.push(`the second visit's GPU did not take the forms the page kept (${gpuAgain.lines.join("; ")})`);
    if (tokens(gpuAgain) && !Object.values(gpuAgain.kept).some((text: any) => /"tokenAttention":/.test(String(text ?? "")))) failures.push("the second visit's GPU chose a token's attention and the page kept none of it");
  }
  again = { readySeconds: (Date.now() - reloaded) / 1000, fromCache: Boolean(ready?.fromCache), keptIn: ready?.keptIn ?? null, context: ready?.seq_len ?? null,
    miss: ready?.keptMiss ?? null, kept, keptAfter: await listKept(),
    // T111: the worker's own breakdown of the second load (Pyodide, the model), to see what the browser's cache saved
    load: ready?.seconds ?? null };
  const parts = Object.entries(again.load ?? {}).map(([name, value]) => `${name} ${Number(value).toFixed(2)}s`).join(", ");
  console.log(`again: ready in ${again.readySeconds.toFixed(1)}s (${parts}), at a context of ${again.context}, ${again.fromCache ? `kept in ${again.keptIn}` : `not kept: ${again.miss}`} (kept before: ${kept.join(", ") || "nothing"}; after: ${again.keptAfter.join(", ") || "nothing"})`);
  // (T436: the second visit opens the model chosen last, E2E_THEN's last where there is one: that one is to be kept)
  const opened = then.at(-1)?.model ?? id;
  if (/^hf[-:]/.test(opened) && !again.fromCache) failures.push(`${opened} not kept for the second visit: ${(opened === id && reported?.notKept) || ready?.keptMiss || "no reason given"}`);
}
let offline = null;
if (process.env.E2E_OFFLINE && !failures.length) {
  serverOffline = true;
  await page.context().setOffline(true);
  const reloaded = Date.now();
  await page.reload({ waitUntil: "load" }).catch((error: Error) => failures.push(`offline, the page did not load: ${error.message}`));
  if (!failures.length) {
    // the new page's own report of ready (the button may be enabled before the page's script disables it)
    await acrossReload(() => page.waitForFunction(() => (window as any).__ready || document.querySelector(".error"), null, { timeout: 0 }));
    await idle();
    const readyOffline = (Date.now() - reloaded) / 1000;
    const watched = await watchAnswer();
    await page.press("#prompt", "Control+Enter");
    await page.waitForFunction(() => document.querySelectorAll(".model .meta").length || document.querySelector(".error"), null, { timeout: 0 });
    offline = await page.evaluate(() => ({ meta: document.querySelector(".model .meta summary")?.textContent ?? "",
      text: document.querySelector(".model .bubble")?.textContent ?? "", error: document.querySelector(".error .bubble")?.textContent ?? "" }));
    offline.readySeconds = readyOffline;
    console.log(`offline: ready in ${readyOffline.toFixed(1)}s, ${offline.meta || offline.error}`);
    offline.threadReports = await watched("offline: ");
    if (offline.error || !/tok\/s/.test(offline.meta)) failures.push(`offline: ${offline.error || "no answer"}`);
    const otherwise = !offline.error && offline.meta && namedOtherwise(offline.meta, then.at(-1)?.model ?? model);
    if (otherwise) failures.push(`offline: the line under the answer says ${otherwise} (${offline.meta})`);
  }
  await page.context().setOffline(false);
  serverOffline = false;
}
const speed = Number(result.meta.match(/([\d.]+) tok\/s/)?.[1]);
record({ ok: !failures.length, timedOut: false, readySeconds, tokPerSecond: Number.isFinite(speed) ? speed : null,
         backend: result.status, meta: result.meta, failures, isolated: result.isolated, load: reported?.seconds ?? null,
         heapMB: reported?.heap ? Math.round(reported.heap / 1e6) : null, notKept: reported?.notKept ?? null, context: reported?.seq_len ?? null, again, offline, gpuVerdict,
         threadReports: threadReportsSeen,
         threadsNotReached: threadsNotReached ?? null,
         ...(then.length ? { then } : {}) });
if (failures.length) await keepArtifacts(failures.join("; "));
clearTimeout(watchdog);
clearInterval(heartbeat);
clearInterval(statusWatch);
// T141: browser.close() of WebKit on Windows did not return (three times in CI: the answer printed, then nothing),
// the watchdog was already stopped, the next run never started and the job ran into its limit. The close is given
// fifteen seconds, and the process ends here rather than when nothing is left to wait for. (T391.6: the one way of
// tests/lib/leave.ts, as every tool that drives a browser ends.)
await closed(() => browser.close());
server?.close();
if (failures.length) {
  console.error("FAILED\n- " + failures.join("\n- "));
  await leave(1);
}
console.log("ok");
await leave(0);
