// Benchmark report link, short summary, and issue parser (T91, T3157.2.1).
import spec from "../generated/tables_spec.json" with { type: "json" };
import { number, cellsOf } from "./cells.ts";
import { warningsBlock } from "./warnings.ts";
import { QUESTIONS, REPORT_LIMIT, REPOSITORY, TOO_LONG, reportBody, reportTooLong, reportUrl, throughLogin } from "./constants.ts";
import type { Environment } from "./constants.ts";
export { REPOSITORY, QUESTIONS, reportBody, REPORT_LIMIT, TOO_LONG, reportTooLong, reportUrl };

export const PASTE = spec.constants.paste;
export const loginUrl = (markdown: string, environment: Environment, summary?: string): string => throughLogin(reportUrl(markdown, environment, summary));

export function shortReport(head: string, lines: string[], warned: string[] = [], environment?: Environment): string {
  const summary = (kept: number) => [head, warningsBlock(warned, kept), "#### Summary", lines.map((line) => `- ${line}`).join("\n"), PASTE].filter(Boolean).join("\n\n");
  let kept = warned.length;
  while (kept && environment && reportTooLong(summary(kept), environment)) kept--;
  return summary(kept);
}

type Report = { device: string; os: string; browser: string; model: string; cores: string;
  rows: { name: string; speed: number; ready: string; backend: string; skip?: string }[] };

export function parseReport(body: string): Report | undefined {
  const lines = body.replace(/\r/g, "").split("\n");
  const answer = (name: string) => {
    const line = lines.find((text) => text.startsWith(`**${name}**:`));
    const value = line?.slice(`**${name}**:`.length).trim() ?? "";
    return /^\(e\.g\./.test(value) ? "" : value;
  };
  const head = lines.findIndex((line) => line.startsWith("| what ran |"));
  if (head < 0) return undefined;
  const rows: Report["rows"] = [];
  for (const line of lines.slice(head + 2)) {
    if (!line.startsWith("|")) break;
    const [name, speed, ready, backend] = cellsOf(line);
    rows.push(speed === "skipped" ? { name, speed: NaN, ready, backend: "", skip: backend } : { name, speed: Number(speed), ready, backend });
  }
  const machine = lines.find((line) => line.startsWith("**") && line.includes(" · ") && !line.includes("**:")) ?? "";
  return { device: answer("Device"), os: answer("OS"), browser: answer("Browser"),
    model: /^\*\*(.+?)\*\*/.exec(machine)?.[1] ?? "", cores: /(\d+) logical cores|(\d+) threads/.exec(machine)?.slice(1).find(Boolean) ?? "", rows };
}

export function reportsTable(issues: { number: number; url: string; body?: string | null }[]): string {
  const out = [...spec.copy.report.reports_header];
  for (const { number: id, url, body } of issues) {
    const report = parseReport(body ?? "");
    if (!report) continue;
    const row = (name: string) => report.rows.find((r) => r.name === name);
    const all = row("everything") ?? report.rows.at(-1), plain = row("without the kernels") ?? row("NumPy only");
    out.push(`| ${report.device || "?"} | ${report.os || "?"} | ${report.browser || "?"} | ${report.model || "?"} | ` +
      `${report.cores || "?"} | ${number(all?.speed)} | ${plain?.skip !== undefined ? "skipped" : number(plain?.speed)} | ${all?.backend ?? ""} | [#${id}](${url}) |`);
  }
  return out.join("\n");
}
