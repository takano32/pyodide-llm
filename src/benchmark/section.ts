// What every section runs on: its elements' record, Markdown as the page shows it, the stage it is at and its seconds
// (T177), a worker asked once, the watch for a section that says nothing, and the words the sections share.
// (T353: a part of /benchmark/'s script; src/pages/benchmark.astro imports the parts in the order they ran as one script)
import "./isolation.ts";
import { loadCatalogEntriesAsync } from "../models/catalog-index.ts";
import type { Site } from "../models/builders.ts";
import { $ } from "./dom.ts";
import { cellsOf, SECTIONS } from "../bench.ts";
import type { Name, Result } from "../bench.ts";
import { current, runAt, runNames, sectionAt } from "./running.ts";
import { unstarted } from "../runtime/updated.ts";
import type { Answer, Asked, Said, Staged } from "../runtime/contracts/benchmark.ts";
import type { ModelWorker } from "../runtime/contracts/messages.ts";

// ---- the sections' elements: a head with a Run button and the state, the progress while it runs (T177), and what
// the section found. T643.14: made here, once, as the page's sections are; the other parts read them (run.ts gives each
// Run button what it does)
type Progress = { box: HTMLElement; bar: HTMLElement; fill: HTMLElement; stage: HTMLElement; elapsed: HTMLElement };
type Part = { section: HTMLElement; run: HTMLButtonElement; state: HTMLElement; progress: Progress; out: HTMLElement };
function partOf(section: HTMLElement): Part {
  const head = document.createElement("div");
  head.className = "head";
  const title = section.querySelector("h2");
  if (!title) throw new Error(`missing heading in section #${section.id}`);
  const run = document.createElement("button");
  run.type = "button";
  run.textContent = "Run";
  const state = document.createElement("span");
  state.className = "state";
  head.append(title, run, state);
  section.prepend(head);
  const box = document.createElement("div");
  box.className = "progress";
  box.hidden = true;
  const bar = document.createElement("div");
  bar.className = "bar";
  bar.setAttribute("role", "progressbar");
  bar.setAttribute("aria-label", title.textContent ?? "");
  const fill = document.createElement("div");
  bar.append(fill);
  const stage = document.createElement("span");
  stage.className = "stage";
  const elapsed = document.createElement("span");
  elapsed.className = "elapsed";
  box.append(bar, stage, elapsed);
  const progress = { box, bar, fill, stage, elapsed };
  const out = document.createElement("div");
  out.className = "out";
  section.append(box, out);
  return { section, run, state, progress, out };
}
// (every name of SECTIONS has its section: tests/bench/bench.ts holds benchmark.astro's sections to SECTIONS, T643.16)
const SECTION_SET: ReadonlySet<string> = new Set(SECTIONS);
function isSectionName(name: string | undefined): name is Name {
  return name !== undefined && SECTION_SET.has(name);
}
function buildParts(): Readonly<Record<Name, Part>> {
  const found: Partial<Record<Name, Part>> = {};
  for (const section of document.querySelectorAll<HTMLElement>("section[data-section]")) {
    const name = section.dataset.section;
    if (isSectionName(name)) found[name] = partOf(section);
  }
  const need = (name: Name): Part => {
    const part = found[name];
    if (!part) throw new Error(`missing section[data-section="${name}"]`);
    return part;
  };
  return {
    device: need("device"),
    cpu: need("cpu"),
    model: need("model"),
    gpu: need("gpu"),
    nextgen: need("nextgen"),
    storage: need("storage"),
    line: need("line"),
    memory: need("memory"),
  };
}
export const parts: Readonly<Record<Name, Part>> = buildParts();

// Markdown as the page shows it: tables and paragraphs, which is all the sections write
const escape = (text: string) => text.replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" }[c] ?? c));
const inline = (text: string) => escape(text).replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>").replace(/&lt;sub&gt;(.*?)&lt;\/sub&gt;/g, "<small>$1</small>");
export function rendered(markdown: string) {
  const html: string[] = [];
  const lines = markdown.split("\n");
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    if (line.startsWith("|")) {
      const head = cellsOf(line);
      const rows: string[][] = [];
      for (i += 2; i < lines.length && lines[i].startsWith("|"); i++) rows.push(cellsOf(lines[i]));
      i--;
      html.push(`<table${head.length === 2 ? ' class="pairs"' : ""}><tr>${head.map((c) => `<th>${inline(c)}</th>`).join("")}</tr>${rows.map((r) => `<tr>${r.map((c) => `<td>${inline(c)}</td>`).join("")}</tr>`).join("")}</table>`);
    } else if (line.startsWith("#")) {
      continue;  // the section's own title is on the page already
    } else if (line.trim()) {
      html.push(`<p>${inline(line.replace(/^- /, "· "))}</p>`);
    }
  }
  return html.join("");
}

function appendInlineNodes(parent: HTMLElement, text: string): void {
  const tokenRe = /\*\*(.+?)\*\*|<sub>(.*?)<\/sub>/g;
  let lastIndex = 0;
  let match = tokenRe.exec(text);
  while (match) {
    if (match.index > lastIndex) {
      parent.appendChild(document.createTextNode(text.slice(lastIndex, match.index)));
    }
    if (match[1] !== undefined) {
      const strong = document.createElement("strong");
      strong.textContent = match[1];
      parent.appendChild(strong);
    } else if (match[2] !== undefined) {
      const small = document.createElement("small");
      small.textContent = match[2];
      parent.appendChild(small);
    }
    lastIndex = match.index + match[0].length;
    match = tokenRe.exec(text);
  }
  if (lastIndex < text.length) {
    parent.appendChild(document.createTextNode(text.slice(lastIndex)));
  }
}

export function renderMarkdownNodes(markdown: string): HTMLElement[] {
  const nodes: HTMLElement[] = [];
  const lines = markdown.split("\n");
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i] ?? "";
    if (line.startsWith("|")) {
      const head = cellsOf(line);
      const rows: string[][] = [];
      for (i += 2; i < lines.length && (lines[i] ?? "").startsWith("|"); i++) {
        rows.push(cellsOf(lines[i] ?? ""));
      }
      i--;
      const table = document.createElement("table");
      if (head.length === 2) table.className = "pairs";
      const headTr = document.createElement("tr");
      for (const cell of head) {
        const th = document.createElement("th");
        appendInlineNodes(th, cell);
        headTr.appendChild(th);
      }
      table.appendChild(headTr);
      for (const row of rows) {
        const tr = document.createElement("tr");
        for (const cell of row) {
          const td = document.createElement("td");
          appendInlineNodes(td, cell);
          tr.appendChild(td);
        }
        table.appendChild(tr);
      }
      nodes.push(table);
    } else if (line.startsWith("#")) {
      continue;
    } else if (line.trim()) {
      const p = document.createElement("p");
      appendInlineNodes(p, line.replace(/^- /, "· "));
      nodes.push(p);
    }
  }
  return nodes;
}

// ---- T177: the stage the running section is at (contracts/benchmark.ts's Staged). at / of where the section knows how many stages it has (the bar
// then fills stage by stage, and within a stage by part, 0 to 1, where that is known), else the stage's name only
export const clock = (ms: number) => {
  const s = Math.floor(ms / 1000);
  return s < 60 ? `${s} s` : `${Math.floor(s / 60)} min ${String(s % 60).padStart(2, "0")} s`;
};
let activeStage = "";
let activeFraction = 0;

export function staged(name: Name, { stage, at, of, part = 0 }: Staged) {
  const p = parts[name].progress;
  const counted = Boolean(at && of);
  const fraction = counted && at !== undefined && of !== undefined ? Math.min(1, (at - 1 + Math.min(1, part)) / of) : 0;
  p.bar.classList.toggle("unknown", !counted);
  p.fill.style.width = counted ? `${(100 * fraction).toFixed(1)}%` : "";
  if (counted && at !== undefined && of !== undefined) p.bar.setAttribute("aria-valuenow", String(Math.round((100 * (at - 1)) / of)));
  else p.bar.removeAttribute("aria-valuenow");
  const label = counted ? `${at} / ${of} · ${stage}` : stage;
  p.stage.textContent = label;
  if (name === current) {
    activeStage = label;
    activeFraction = fraction;
    ticked();
  }
}
export function ticked() {
  if (!current) return;
  const now = performance.now();
  parts[current].progress.elapsed.textContent = clock(now - sectionAt);
  if (runNames.length > 1) {
    const idx = runNames.indexOf(current);
    const title = document.querySelector(`section[data-section="${current}"] h2`)?.textContent;
    const detail = activeStage ? ` (${activeStage})` : "";
    $("overall").textContent = `Section ${idx + 1} / ${runNames.length} · ${title}${detail} · ${clock(now - runAt)} in all`;
    $("overall-fill").style.width = `${(100 * ((idx + activeFraction) / runNames.length)).toFixed(1)}%`;
  }
}

// What a section's worker that failed is said as. T367.4: one that did not load because the site was updated since
// this page was opened (its file is of the page's build, and gone) says that, and that alone. This module is the one
// that names the workers' files (WORKERS, below), so it is the one whose own address is asked for.
export const workerFailed = async (event: ErrorEvent) =>
  (await unstarted(event, import.meta.url, `the worker failed: ${event.message ?? "error"}`)).message;

// one worker, one question, one answer (the section workers answer every message once)
// (T368.7: a section's worker is known by the file it was made of (worker(), below): what it may be asked and what each
// of its steps answers are contracts/benchmark.ts's, by that file. The mark is a type's alone: a Worker has no such field)
export type Asking<File extends keyof Asked> = Worker & { readonly made?: File };
type Answers<File extends keyof Asked, Message> = Asked[File]["results"] extends infer Results ? Message extends { step: infer Step extends keyof Results } ? Results[Step] : never : never;
export function ask<File extends keyof Asked, Message extends Asked[File]["to"]>(worker: Asking<File>, message: Message): Promise<Answer<Answers<File, Message>>> {
  return new Promise((resolve) => {
    worker.onmessage = ({ data }: MessageEvent<Said<Answers<File, Message>>>) => {
      // the GPU section's device-lost notice comes on its own, and so do the line's "still reading", the GPU
      // prompt's "still at it" and a section's stages (T177)
      if (data.lost || data.alive || data.stage !== undefined) return;
      resolve(data);
    };
    worker.onerror = async (event) => resolve({ error: await workerFailed(event) });
    worker.postMessage(message);
  });
}
// the workers of the running section, and when one of them last said anything: a section that says nothing for
// STALL_MS is stopped, its workers ended, and the run goes on (T134's review: a GPU without Atomics.waitAsync in its
// worker never ended the bridge, and the storage and the line never ran)
// (T367.3: each by its literal URL, which is how the bundler is told of a worker)
type Made<File> = File extends keyof Asked ? Asking<File> : File extends "worker.js" ? ModelWorker : Worker;
const WORKERS: { [File in "worker.js" | "benchmark/waiter.js" | keyof Asked]: () => Made<File> } = {
  "worker.js": () => new Worker(new URL("../runtime/worker.ts", import.meta.url), { type: "module" }),
  "benchmark/gpu.js": () => new Worker(new URL("../runtime/benchmark/gpu.ts", import.meta.url), { type: "module" }),
  "benchmark/memory.js": () => new Worker(new URL("../runtime/benchmark/memory.ts", import.meta.url), { type: "module" }),
  "benchmark/nextgen.js": () => new Worker(new URL("../runtime/benchmark/nextgen.ts", import.meta.url), { type: "module" }),
  "benchmark/sections.js": () => new Worker(new URL("../runtime/benchmark/sections.ts", import.meta.url), { type: "module" }),
  "benchmark/storage.js": () => new Worker(new URL("../runtime/benchmark/storage.ts", import.meta.url), { type: "module" }),
  "benchmark/waiter.js": () => new Worker(new URL("../runtime/benchmark/waiter.ts", import.meta.url), { type: "module" }),
};
const live = new Set<Pick<Worker, "terminate">>();
let heard = 0;
export function worker<File extends keyof typeof WORKERS>(file: File): Made<File> {
  const w = WORKERS[file]();
  live.add(w);
  w.addEventListener("message", ({ data }) => {
    heard = performance.now();
    if (current && typeof data?.stage === "string") staged(current, data);
  });
  return w;
}
const STALL_MS = 5 * 60_000, TICK_MS = 5000;
/** The section is over: its workers are ended (its own finally has done it, unless it was stopped). */
export function endWorkers() {
  live.forEach((w) => w.terminate());
  live.clear();
}
export function stalled(): { promise: Promise<Result>; stop: () => void } {
  heard = performance.now();
  let last = heard, timer = 0;
  const promise = new Promise<Result>((resolve) => {
    timer = window.setInterval(() => {
      const now = performance.now();
      // a tick far later than asked for is a page the device stopped (a switched app, a frozen tab): the section's
      // workers were stopped with it, and that time is no silence of theirs
      if (now - last > 2 * TICK_MS) heard += now - last - TICK_MS;
      last = now;
      if (now - heard > STALL_MS) resolve({ status: "error", markdown: "stopped: nothing came from this section for 5 minutes" });
    }, TICK_MS);
  });
  return { promise, stop: () => clearInterval(timer) };
}
export const model = async (): Promise<Site> => {
  const el = $("model");
  const selected = el instanceof HTMLSelectElement ? el.value : "";
  const entries = await loadCatalogEntriesAsync();
  const found = entries.find((entry): entry is Site => entry.checkpoint !== undefined && entry.id === selected);
  if (!found) throw new Error(`unknown benchmark model: ${selected}`);
  return found;
};
