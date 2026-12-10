// What the parts of /benchmark/'s script stand on: the site's base, the elements by id, the URL's parameters, the
// sections the run-all runs, what the page tells the tools (window.__benchmark), and the choices the URL makes (the sections' names and what a section's result is are src/benchmark/tables/sections.ts's, T643.11).
// (T353: a part of /benchmark/'s script; src/pages/benchmark.astro imports the parts in the order they ran as one script)

export const BASE = import.meta.env.BASE_URL;
export const $ = (id: string): HTMLElement => {
  const el = document.getElementById(id);
  if (!el) throw new Error(`Missing element #${id}`);
  return el;
};
export const isChecked = (id: string): boolean => {
  const el = document.getElementById(id);
  return el instanceof HTMLInputElement && el.checked;
};
export const selectValue = (id: string): string => {
  const el = document.getElementById(id);
  return el instanceof HTMLSelectElement ? el.value : "";
};
export const parameters = new URLSearchParams(location.search);
import { SECTIONS } from "../bench.ts";
import type { Name } from "../bench.ts";
import { results } from "./running.ts";
// T173: "Run all" and ?run=all leave the page-memory section out (it may end the tab): its button or ?run=memory runs it
export const ALL = SECTIONS.filter((name) => name !== "memory");
// T900: "Run quick" and ?run=quick run a fast, mobile-safe sufficient subset (no heavy model download, 256 MB OPFS write, or 32 MB HF line test)
export const QUICK: readonly Name[] = ["device", "cpu", "gpu", "nextgen"];
let quickActive = false;
export const quickMode = () => quickActive;
export const setQuickMode = (value: boolean) => { quickActive = value; };
// T643.14: what the page tells the tools that drive it (tests/bench/bench-check.ts, page-memory-check.ts, updated-in-browser.ts,
// screenshots.ts), told here alone: the sections' results are running.ts's, read as they are now; whether a run is
// done (a tool sets it false itself before it presses a button), the sections of the run-all, and the report's Markdown
type Told = { done?: boolean; all?: readonly Name[]; markdown?: string; json?: string };
const benchmark: Told & { readonly results: typeof results } = { get results() { return results; }, done: false };
Object.assign(window, { __benchmark: benchmark });
/** Tell the tools these. */
export const told = (fields: Told) => { Object.assign(benchmark, fields); };

for (const [name, value] of [["model", parameters.get("model")], ["size", parameters.get("size")]] as const) {
  const select = $(name);
  if (!(select instanceof HTMLSelectElement)) continue;
  if (value && [...select.options].some((option) => option.value === value)) select.value = value;
  else if (name === "size" && value && Number(value) > 0) { select.add(new Option(`${value} MB`, value)); select.value = value; }
}
const largeBox = $("large");
if (parameters.has("large") && largeBox instanceof HTMLInputElement) largeBox.checked = true;
const fullBox = $("full");
if (parameters.has("full") && fullBox instanceof HTMLInputElement) fullBox.checked = true;
const gpuFullBox = $("gpu-full");
if (parameters.get("gpuFull") === "1" && gpuFullBox instanceof HTMLInputElement) gpuFullBox.checked = true;
