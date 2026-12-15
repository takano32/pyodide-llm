// The report: the issue's body and link, how long a link may be, the short report, and reading reports back (T91).
// (T353: a part of src/bench.ts, which is the window that exports every name of these)
import { number, cellsOf } from "./cells.ts";
import { warningsBlock } from "./warnings.ts";
import { QUESTIONS, REPORT_LIMIT, REPOSITORY, TOO_LONG, reportBody, reportTooLong, reportUrl, throughLogin } from "./constants.ts";
import type { Environment } from "./constants.ts";
export { REPOSITORY, QUESTIONS, reportBody, REPORT_LIMIT, TOO_LONG, reportTooLong, reportUrl };
/** T185: the last line of a summary (shortReport()), which the link holds where the whole report is too long */
export const PASTE = "The whole report is on your clipboard: please paste it below.";
/** reportUrl() as GitHub's login gets it (tests/bench/bench.ts) */
export const loginUrl = (markdown: string, environment: Environment, summary?: string): string => throughLogin(reportUrl(markdown, environment, summary));

/** T185: the report the link holds where the whole is too long: the top of the report as it is (the machine's line and
 * the rounds' table, which parseReport() reads, and T184's table of the model page's path), a line for each section,
 * and the request to paste the whole below. T227: the warnings (warnings()) between the top and the lines, as in the
 * whole report; where they make the link too long (environment: what the link is made with), the last of them are
 * left to the whole report, and a line says how many. */
export function shortReport(head: string, lines: string[], warned: string[] = [], environment?: Environment): string {
  const summary = (kept: number) => [head, warningsBlock(warned, kept), "#### Summary", lines.map((line) => `- ${line}`).join("\n"), PASTE].filter(Boolean).join("\n\n");
  let kept = warned.length;
  while (kept && environment && reportTooLong(summary(kept), environment)) kept--;
  return summary(kept);
}

// what parseReport() reads of an issue
type Report = { device: string; os: string; browser: string; model: string; cores: string;
  rows: { name: string; speed: number; ready: string; backend: string; skip?: string }[] };

/** What one issue says: the answers, the model, the logical cores, and the rows of its table. undefined when the body
 * has no table of the page's. */
export function parseReport(body: string): Report | undefined {
  const lines = body.replace(/\r/g, "").split("\n");
  const answer = (name: string) => {
    const line = lines.find((text) => text.startsWith(`**${name}**:`));
    const value = line?.slice(`**${name}**:`.length).trim() ?? "";
    return /^\(e\.g\./.test(value) ? "" : value;  // the example left in place is no answer
  };
  const head = lines.findIndex((line) => line.startsWith("| what ran |"));
  if (head < 0) return undefined;
  const rows: Report["rows"] = [];
  for (const line of lines.slice(head + 2)) {
    if (!line.startsWith("|")) break;
    const [name, speed, ready, backend] = cellsOf(line);
    // T214: a skipped round has no speed, and its last column is why
    rows.push(speed === "skipped" ? { name, speed: NaN, ready, backend: "", skip: backend } : { name, speed: Number(speed), ready, backend });
  }
  const machine = lines.find((line) => line.startsWith("**") && line.includes(" · ") && !line.includes("**:")) ?? "";
  return { device: answer("Device"), os: answer("OS"), browser: answer("Browser"),
           model: /^\*\*(.+?)\*\*/.exec(machine)?.[1] ?? "", cores: /(\d+) logical cores|(\d+) threads/.exec(machine)?.slice(1).find(Boolean) ?? "",
           rows };
}

/** The table of the visitors' reports (T83's 30-measurements.md): one row per issue, from its "everything" round. */
export function reportsTable(issues: { number: number; url: string; body?: string | null }[]): string {
  const out = ["| device | OS | browser | model | logical cores | tok/s | without the kernels | backend | report |",
               "|---|---|---|---|---:|---:|---:|---|---|"];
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
