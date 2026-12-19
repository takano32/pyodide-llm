// Model page path table and warnings (T184, T190, T3157.2.1).
import spec from "../generated/tables_spec.json" with { type: "json" };
import { number, times, tableCell } from "./cells.ts";
import { REASONS } from "../../runtime/forward/reasons.ts";
import { threadsKey } from "./constants.ts";
import type { PathCell, PathThreads, Paths } from "../../runtime/contracts/messages.ts";
export { threadsKey };

export type PathsFound = Omit<Paths, "type" | "load">;
const C = spec.constants;
const STOPPED_WHILE_TIMED = C.stopped_while_timed;
const NO_SHARED_MEMORY = C.no_shared_memory;
const searchNotEnded = (how: PathThreads) => `the search had not ended after ${how.unfinished} s`;
const gpuStopped = (gpu: { lost?: string }) => `WebGPU stopped while timed: ${tableCell(gpu.lost)}`;

export const PATH_PROMPTS = [...C.path_prompts];
export const PATH_WRITES = C.path_writes;

export function threadsHow(how: PathThreads | undefined): string {
  if (!how) return "";
  if (how.alone) return `: ${how.alone}`;
  const stopped = how.stopped ? `; ${STOPPED_WHILE_TIMED}` : "";
  if (how.unfinished) return `: ${searchNotEnded(how)}${stopped}`;
  if (how.remembered) return `, as the model page remembers${stopped}`;
  const verdicts = (how.searched ?? []).map(([best, candidate, kept]) => `${best} or ${candidate}: ${kept}`);
  return `${verdicts.length ? `, searched here (${verdicts.join(", ")})` : ""}${stopped}`;
}

export function threadsLine(perCount: PathsFound["perCount"] = [], page?: number): string {
  if (perCount.length < 2) return "";
  const rate = (value: number | undefined) => number(value, typeof value === "number" && value >= 100 ? 0 : 1);
  const cells = perCount.map((c) => `${c.threads}${c.threads === page ? " (the page's)" : ""}: ${rate(c.speed)} tok/s (${rate(c.low)}–${rate(c.high)}${c.unsteady ? ", unsteady" : ""})`);
  return `Writing on each number of software threads (CPU only): ${cells.join(" · ")}`;
}

export function gpuSkipped(why = ""): string {
  if (why === REASONS.noWebGpu || why === REASONS.noAdapter) return "not here";
  if (why === REASONS.fallback) return "not on a fallback adapter";
  return why || "not measured";
}

export function pathTable(paths: PathsFound | undefined, name = ""): string {
  const title = `**The model page's path**${name ? ` (${name})` : ""}`;
  if (!paths || paths.error) return `${title}: failed: ${tableCell(paths?.error ?? "no answer")}`;
  const { gpu = {}, rows = [] } = paths;
  const facts = [paths.threads !== undefined && `${paths.threads} software thread${paths.threads === 1 ? "" : "s"}${threadsHow(paths.how)}`];
  if (gpu.why !== undefined) facts.push(`WebGPU: ${tableCell(gpuSkipped(gpu.why))}`);
  else if (gpu.lost) facts.push(gpuStopped(gpu));
  else {
    facts.push(`WebGPU ready in ${number(gpu.seconds)} s`, `matrices by ${tableCell(gpu.matrices ?? "?")}`, `attention by ${tableCell(gpu.attention ?? "?")}`);
    if (paths.status) facts.push(tableCell(paths.status));
  }
  const skipped = (why: string) => (why === gpu.why && gpuSkipped(why) === why ? "not used" : tableCell(gpuSkipped(why)));
  const rate = (value: number | undefined) => number(value, typeof value === "number" && value >= 100 ? 0 : 1);
  const speed = (cell: PathCell | undefined) => {
    if (!cell) return "?";
    if (cell.skip !== undefined) return skipped(cell.skip);
    if (cell.same) return "same as CPU only";
    const spread = cell.low !== undefined ? ` (${rate(cell.low)}–${rate(cell.high)}${cell.unsteady ? ", unsteady" : ""})` : "";
    return `${rate(cell.speed)} tok/s${spread}`;
  };
  const side = (cell: PathCell | undefined, tokens: number) => (cell?.gpuTokens === undefined || cell.same ? "" : cell.gpuTokens >= tokens ? ", GPU"
    : cell.gpuTokens > 0 ? `, GPU ${cell.gpuTokens} of ${tokens}` : ", CPU");
  const lines = [`${title}: ${facts.filter(Boolean).join(" · ")}`, "", ...spec.copy.path.header,
    ...rows.map((row) => {
      const what = row.what === "prompt" ? `a prompt of ${row.tokens} tokens` : `writing ${row.tokens} tokens`;
      const ratio = !gpu.lost && row.gpu?.speed && row.cpu?.speed ? times(row.gpu.speed / row.cpu.speed) : "";
      return `| ${what} | ${speed(row.chosen)}${side(row.chosen, row.tokens)} | ${speed(row.cpu)} | ${speed(row.gpu)} | ${ratio} |`;
    })];
  const counts = threadsLine(paths.perCount, paths.threads);
  if (counts) lines.push("", counts);
  return lines.join("\n");
}

export function pathWarnings(paths: PathsFound | undefined): string[] {
  if (!paths || paths.error) return [];
  const { gpu = {}, how = {} } = paths;
  const threads = how.alone ? [how.alone !== NO_SHARED_MEMORY && how.alone] : [how.unfinished && searchNotEnded(how), how.stopped && STOPPED_WHILE_TIMED];
  return [gpu.why === undefined && gpu.lost ? gpuStopped(gpu) : undefined, ...threads].filter((line): line is string => typeof line === "string" && line.length > 0);
}
