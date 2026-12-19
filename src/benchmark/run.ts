// Running sections: the sections' elements and their Run buttons, the run of one or all, the clipboard, a tab that was
// loaded again by the page-memory section, and ?run=.
// (T353: a part of /benchmark/'s script; src/pages/benchmark.astro imports the parts in the order they ran as one script)
import { forgetMark, readMark } from "./page-memory.ts";
import { copyBenchmarkMarkdownTable, cpuSpeed, CPU_SPEED_KEY, gpuMarkdown, memoryResult, STATE } from "../bench.ts";
import { $, parameters, ALL, QUICK, setQuickMode, told } from "./dom.ts";
import { SECTIONS } from "../bench.ts";
import type { Name, Result } from "../bench.ts";
import { current, gpuRewritten, results, runAt, runBegan, runEnded, sectionAt, sectionBegan, sectionEnded } from "./running.ts";
import { parts, renderMarkdownNodes, clock, staged, ticked, endWorkers, stalled } from "./section.ts";
import { device, cpu } from "./cpu.ts";
import { modelSection } from "./model.ts";
import { gpu } from "./gpu.ts";
import { nextgen } from "./nextgen.ts";
import { storage, line } from "./storage.ts";
import { tabStorage, pageMemory } from "./memory.ts";
import { report, awake, latestExport } from "./report.ts";
import { errorMessage } from "../runtime/failure.ts";
import { activeSection, completedSections, totalSections } from "./store.ts";

for (const name of SECTIONS) parts[name].run.onclick = () => runSections([name]);

const RUN: { [Section in Name]: () => Promise<Result<Section>> } = { device, cpu, model: modelSection, gpu, nextgen, storage, line, memory: pageMemory };
async function runSections(names: readonly Name[], options: { quick?: boolean } = {}) {
  if (!runBegan(names, performance.now())) return;
  setQuickMode(Boolean(options.quick));
  activeSection.value = null;
  completedSections.value = 0;
  totalSections.value = names.length;
  const buttons = [$("run-quick"), $("run-all"), ...Object.values(parts).map((p) => p.run)].filter((el): el is HTMLButtonElement => el instanceof HTMLButtonElement);
  buttons.forEach((b) => (b.disabled = true));
  told({ done: false });
  const multi = names.length > 1;
  $("overall").hidden = !multi;
  $("overall-bar").hidden = !multi;
  $("overall-jump").hidden = !multi;
  $("overall-fill").style.width = "0%";
  const tick = setInterval(ticked, 1000);
  awake.start();
  for (const name of names) {
    const { section, state, progress, out } = parts[name];
    state.className = "state";
    state.textContent = "running...";
    out.replaceChildren();
    sectionBegan(name, performance.now());
    activeSection.value = name;
    staged(name, { stage: "starting" });
    progress.box.hidden = false;
    ticked();
    if (multi) section.scrollIntoView({ behavior: "smooth", block: "start" });
    let result: Result;
    const stall = stalled();
    try {
      result = await Promise.race([RUN[name](), stall.promise]);
    } catch (error) {
      result = { status: "error", markdown: errorMessage(error) };
    } finally {
      stall.stop();
      endWorkers();
      // T173's review: a page-memory run stopped for its silence never reaches its own finally: its mark would
      // later read as a tab the browser ended
      if (name === "memory") forgetMark(tabStorage);
    }
    sectionEnded(name, result);
    completedSections.value = Math.min(totalSections.value, completedSections.value + 1);
    activeSection.value = null;
    // T156: the CPU's reading of the weights here, for the model page (a model on the GPU alone is held against it)
    const speed = name === "cpu" ? cpuSpeed(results.cpu) : undefined;
    if (speed) {
      try {
        localStorage.setItem(CPU_SPEED_KEY, JSON.stringify(speed));
      } catch {
        // no storage here: a model on the GPU alone stays there
      }
    }
    progress.box.hidden = true;
    state.className = `state ${result.status}`;
    state.textContent = `${STATE[result.status].shown} · ${clock(performance.now() - sectionAt)}`;
    out.replaceChildren(...renderMarkdownNodes(result.markdown));
    // T157: the GPU section's tables hold the GPU against the CPU section; a CPU section run after it (on its own
    // button) writes them again, and the report with them
    const g = results.gpu;
    if (name === "cpu" && g?.data?.found) {
      const rewritten = { ...g, ...gpuMarkdown(g.data.found, g.data.bridge, g.data.lost, results.cpu) };
      gpuRewritten(rewritten);
      parts.gpu.out.replaceChildren(...renderMarkdownNodes(rewritten.markdown));
    }
    report();
  }
  clearInterval(tick);
  awake.stop();
  if (multi) {
    $("overall").textContent = `${names.length} sections in ${clock(performance.now() - runAt)}`;
    $("overall-fill").style.width = "100%";
    $("overall-jump").hidden = true;
    document.querySelector(".report")?.scrollIntoView({ behavior: "smooth", block: "start" });
  }
  buttons.forEach((b) => (b.disabled = false));
  setQuickMode(false);
  runEnded();
  activeSection.value = null;
  told({ done: true });
}
$("run-quick").onclick = () => runSections(QUICK, { quick: true });
$("run-all").onclick = () => runSections(ALL, { quick: false });
$("overall-jump").onclick = () => {
  if (current) parts[current].section.scrollIntoView({ behavior: "smooth", block: "start" });
};
// T192: where the clipboard refuses (or there is none), say so and select the whole for copying by hand: on a
// device with a GPU the report is mostly too long for the link, and the issue then asks for it to be pasted
function toClipboard() {
  const said = $("clipboard");
  said.hidden = true;
  const refused = () => {
    said.hidden = false;
    const selection = getSelection();
    selection?.removeAllRanges();
    selection?.selectAllChildren($("markdown"));
    said.scrollIntoView({ block: "nearest" });
  };
  try {
    if (!navigator.clipboard?.writeText) return refused();
    navigator.clipboard.writeText($("markdown").textContent ?? "").catch(refused);
  } catch {
    refused();
  }
}
$("copy").onclick = toClipboard;
const copyMdBtn = document.getElementById("copy-markdown-table");
if (copyMdBtn instanceof HTMLButtonElement) {
  copyMdBtn.onclick = () => {
    const said = $("clipboard");
    const status = document.getElementById("copy-status");
    said.hidden = true;
    if (status instanceof HTMLElement) {
      status.hidden = true;
      status.textContent = "";
    }
    const text = latestExport.markdownTable || ($("markdown").textContent ?? "");
    void copyBenchmarkMarkdownTable(text, {
      clipboard: navigator.clipboard,
      onFallback: () => {
        said.hidden = false;
        const selection = getSelection();
        selection?.removeAllRanges();
        selection?.selectAllChildren($("markdown"));
        said.scrollIntoView({ block: "nearest" });
      },
    }).then((res) => {
      if (res.ok && status instanceof HTMLElement) {
        status.textContent = "Copied Markdown table to clipboard.";
        status.hidden = false;
      }
    });
  };
}
$("copy-json").onclick = () => {
  const said = $("clipboard");
  said.hidden = true;
  if (!navigator.clipboard?.writeText) {
    said.hidden = false;
    return;
  }
  navigator.clipboard.writeText(latestExport.json).catch((error) => {
    console.warn(`clipboard JSON copy failed (${errorMessage(error)})`);
    said.hidden = false;
  });
};
$("download-json").onclick = () => {
  const blob = new Blob([latestExport.json], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `pyodide-llm-benchmark-${latestExport.deviceKey}.json`;
  a.click();
  URL.revokeObjectURL(url);
};
// a report too long for the link goes by the clipboard, in the click itself (Safari writes only there)
$("issue").addEventListener("click", () => {
  if (!$("long").hidden || !$("longer").hidden) toClipboard();
});
// T173: a mark of the page-memory section is a tab ended (or left) while it grew: what it held is shown, and the
// section is not run again by the ?run= below (a ?run=memory would end the tab over and over)
const ended = readMark(tabStorage);
if (ended) {
  const result = memoryResult(ended);
  sectionEnded("memory", result);
  parts.memory.state.className = `state ${result.status}`;
  parts.memory.state.textContent = `${STATE[result.status].shown} · the page was loaded again`;
  parts.memory.out.replaceChildren(...renderMarkdownNodes(result.markdown));
  report();
}
told({ all: ALL });
// ?run=quick runs the fast mobile-safe subset (T900); ?run=all runs every section at once but the page memory; ?run=cpu,line those (tests/bench/bench-check.ts)
const asked = parameters.get("run");
if (asked === "quick") runSections(QUICK, { quick: true });
else if (asked) runSections((asked === "all" ? ALL : SECTIONS.filter((name) => asked.split(",").includes(name))).filter((name) => !(ended && name === "memory")));
