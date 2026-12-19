// "Page memory" section table and summary (T3157.2.1: static copy from tables_spec.json).
import spec from "../generated/tables_spec.json" with { type: "json" };
import { tableCell } from "./cells.ts";
import { MEMORY_MOST, MEMORY_PAUSE_MS, MEMORY_STEP, mib } from "../../benchmark/page-memory.ts";
import type { MemoryData } from "../../benchmark/page-memory.ts";
import type { Result } from "./sections.ts";

const COPY = spec.copy.memory;

function ending(d: MemoryData) {
  switch (d.stop) {
    case "reloaded": return `the tab ended while it grew to ${mib(d.trying ?? 0)} and the page was loaded again: the browser ended it, most likely for its memory`;
    case "refused": return `the browser refused to grow it to ${mib(d.trying ?? 0)} (${d.why})`;
    case "limit": return d.limit >= MEMORY_MOST ? COPY.limit_max : COPY.limit_asked;
    default: return d.why ?? d.stop;
  }
}

export function memoryResult(d: MemoryData): Result<"memory"> {
  if (d.stop === "none") return { status: "none", markdown: d.why ?? "", data: d };
  if (d.stop === "error") return { status: "error", markdown: `${d.why} (after holding ${mib(d.held)})`, data: d };
  if (d.stop === "hidden") return { status: "error", data: d, markdown: `stopped: the page was hidden or left (another app, the screen locked, or another page) while it grew to ${mib(d.trying ?? 0)}, after holding ${mib(d.held)}${COPY.hidden_tail}` };
  const room = d.maximum === null ? ` The browser refused a memory with room for ${mib(d.limit)}, so it was made without a maximum.` : "";
  return { status: "ok", data: d, markdown: [
    `One WebAssembly memory grown ${mib(MEMORY_STEP)} at a time and filled with random bytes, ${MEMORY_PAUSE_MS / 1000} s apart, up to ${mib(d.limit)}. ${COPY.before_note}${room}`, "",
    ...COPY.header, `| ${mib(d.held)} | ${tableCell(ending(d))} |`,
  ].join("\n") };
}

export function memorySummary(d: MemoryData | undefined) {
  if (!d || d.stop === "none" || d.stop === "error" || d.stop === "hidden") return [];
  return [`Page memory: held ${mib(d.held)}; ${ending(d)}`];
}
