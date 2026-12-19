// Whole /benchmark/ report assembly (T185, T192, T227, T3157.2.1).
import { tableCell } from "./cells.ts";
import { benchMarkdown } from "./rounds.ts";
import { cpuBaseline } from "./cpu.ts";
import { deviceSummary, cpuSummary, storageSummary, lineSummary, gpuSummary } from "./summary.ts";
import { warnings, warningsBlock } from "./warnings.ts";
import { shortReport, reportUrl, reportTooLong } from "./report.ts";
import { SECTIONS, STATE, TITLES } from "./sections.ts";
import { memorySummary } from "./memory.ts";
import { nextgenSummary } from "./nextgen.ts";
import type { Name, Result, Results, SectionData } from "./sections.ts";
import type { Environment } from "./rounds.ts";
import type { BenchRow } from "../../runtime/contracts/messages.ts";

export type Measured = { name: string; rows: BenchRow[]; pyodide: string; paths?: string; said?: string[] };
export type Whole = { markdown: string; summary: string; href: string; long: boolean; longer: boolean };

const SUMMARIES: { [Section in Name]?: (data: SectionData[Section], results: Results) => string[] } = {
  device: deviceSummary, cpu: cpuSummary, storage: storageSummary, line: lineSummary, memory: memorySummary,
  gpu: (data, results) => gpuSummary(data.found, cpuBaseline(results.cpu), { lost: data.lost }),
  nextgen: nextgenSummary,
};

function summaryOf<Section extends Name>(name: Section, result: Result<Section>, results: Results): string[] {
  const summary = SUMMARIES[name];
  const lines = result.data && summary ? summary(result.data, results) : [];
  if (result.status === "ok" && lines.length) return lines;
  const why = tableCell(result.markdown.split("\n")[0]).slice(0, 200);
  return [`${TITLES[name]}: ${STATE[result.status].shown}${lines.length || !why ? "" : `: ${why}`}`, ...lines];
}

export function reportOf({ results, measured, environment, hidden }:
  { results: Results; measured?: Measured; environment: Environment; hidden: string }): Whole {
  const shown = SECTIONS.flatMap((name) => {
    const res = results[name];
    return res && (name !== "model" || res.status !== "ok") ? [[name, res] as const] : [];
  });
  const sections = shown.map(([name, res]) => `#### ${TITLES[name]}${res.status === "ok" ? "" : ` (${STATE[res.status].shown})`}\n\n${res.markdown}`);
  const head = [benchMarkdown(measured?.rows ?? [], environment), ...(hidden ? [hidden] : []), ...(measured?.paths ? [measured.paths] : [])].join("\n\n");
  const warned = warnings([{ title: TITLES.model, markdown: head, said: measured?.said }, ...shown.map(([name, res]) => ({ title: TITLES[name], ...res }))]);
  const markdown = [head, warningsBlock(warned), ...sections].filter(Boolean).join("\n\n");
  const summary = shortReport(head, shown.flatMap(([name, res]) => summaryOf(name, res, results)), warned, environment);
  const long = reportTooLong(markdown, environment), longer = long && reportTooLong(summary, environment);
  return { markdown, summary, href: reportUrl(markdown, environment, summary), long, longer };
}
