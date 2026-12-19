// Benchmark warning extraction and block formatting (T227, T3157.2.1).
import { cellsOf } from "./cells.ts";
import { STATE } from "./sections.ts";
import type { Result } from "./sections.ts";

type Written = { title: string; status?: Result["status"]; markdown?: string; said?: string[] };

const MARKED = /\b(?:WRONG|FAILED|failed|unsteady|skipped)\b/;
const REPEATED = /\(WRONG in the check\)|The check found [^.]*WRONG\./g;
const marked = (text: string) => MARKED.test(text.replace(REPEATED, ""));
const severity = (text: string) => {
  const words = text.replace(REPEATED, "");
  return /\b(?:WRONG|FAILED|failed)\b/.test(words) ? 0 : /\bskipped\b/.test(words) ? 1 : 2;
};

export function warnings(sections: Written[]): string[] {
  const out: { rank: number; text: string }[] = [];
  for (const { title, status, markdown = "", said = [] } of sections) {
    const before = out.length;
    const add = (text: string, rank = severity(text)) => out.push({ rank, text: `${title}: ${text.replace(/\s*\n\s*/g, " ")}` });
    if (status === "error" && !said.length && !/^\|/m.test(markdown)) { add(`failed: ${markdown}`, 0); continue; }
    said.forEach((text) => add(text, 0));
    let rest = markdown;
    for (const one of said) rest = rest.split(one).join("");
    const lines = rest.split("\n");
    let head: string[] = [];
    lines.forEach((line, i) => {
      if (!line.startsWith("|")) {
        for (const sentence of line.split(/(?<=\.) (?=[A-Z"])/)) if (marked(sentence)) add(sentence.replace(/^- /, ""));
      } else if (lines[i + 1]?.startsWith("|---")) head = cellsOf(line);
      else if (marked(line)) add(cellsOf(line).map((cell, j) => cell && `${head[j] ? `${head[j]}: ` : ""}${cell}`).filter(Boolean).join("; "));
    });
    if (out.length === before && (status === "wrong" || status === "error")) add(STATE[status].shown, 0);
  }
  return [...new Set(out.sort((a, b) => a.rank - b.rank).map(({ text }) => text))];
}

export function warningsBlock(warned: string[], kept = warned.length): string {
  if (!warned.length) return "";
  const rest = warned.length - kept;
  const more = !rest ? [] : [`- ${kept ? `… and ${rest} more, in the whole report below`
    : rest === 1 ? "1 warning, in the whole report below" : `${rest} warnings, all in the whole report below`}`];
  return ["#### Warnings", "", ...warned.slice(0, kept).map((line) => `- ${line}`), ...more].join("\n");
}
