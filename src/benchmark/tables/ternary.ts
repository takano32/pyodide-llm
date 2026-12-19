// GPU ternary weights table and summary helper (T270, T313, T3157.2.1).
import spec from "../generated/tables_spec.json" with { type: "json" };
import { number, times, tableCell, unmeasured } from "./cells.ts";
import type { Ratios, Step } from "./cells.ts";
import type { GpuCeilings, TernaryFound, TernaryRow } from "../../runtime/contracts/benchmark.ts";

const T = spec.copy.ternary;
const WHAT: Record<TernaryRow["what"], string> = T.what;
const SIGNED = T.signed, SUMS = T.sums, AGAIN = `${SIGNED}, again at the end`;
export const TERNARY_OTHERS: [name: string, said: string][] = T.others.map((o) => [o.name, o.said]);

const sameTile = (int8: string, ternary: string) => int8.replace(/, int8$/, "") === ternary.replace(/, ternary$/, "");
const measured = (row: TernaryRow | undefined) => (row && !row.none && !row.wrong && !row.error && (row.ms ?? 0) > 0 ? row : undefined);
const rowOf = (rows: TernaryRow[], { what, shape }: Pick<TernaryRow, "what" | "shape">, form: (name: string) => boolean) =>
  rows.find((row) => row.what === what && row.shape === shape && form(row.form));

export function ternaryForms(r: TernaryFound | undefined, other: string = SUMS): string[] {
  const rows = r?.rows ?? [];
  return [...new Set(rows.filter((row) => row.what === "matrix").map((row) => row.shape))].flatMap((shape) => {
    const form = (name: string) => measured(rowOf(rows, { what: "matrix", shape }, (one) => one === name));
    const signed = form(SIGNED), theirs = form(other), again = form(AGAIN);
    if (!signed || !theirs || signed.unsteady || theirs.unsteady) return [];
    return [`${times((signed.ms ?? 0) / (theirs.ms ?? 1))} on ${shape}${again && !again.unsteady ? ` (the engine's form against itself ${times((signed.ms ?? 0) / (again.ms ?? 1))})` : ""}`];
  });
}

export function ternaryTable(s: Step<TernaryFound> | undefined, ceilings: GpuCeilings | undefined, gpu: Ratios = {}): string[] {
  const reads = !gpu.lost && ceilings && !ceilings.fallback && !ceilings.global?.unsteady ? ceilings.global?.GBps : undefined;
  const head = [`${T.head_prefix}${reads ? `, with its share of what a loop that only reads a buffer reads (${number(reads)} GB/s)` : ""}${T.head_suffix}`];
  if (!s || s.error) return [...head, "", tableCell(unmeasured(s?.error))];
  const r = s.result;
  if (!r) return [];
  if (r.none) return [...head, "", tableCell(r.none)];
  const cell = (row: TernaryRow) => {
    if (row.none) return [tableCell(row.none), "", "", ""];
    if (row.wrong) return [tableCell(`not timed: ${row.wrong}`), "", "", ""];
    if (row.error) return [tableCell(`failed: ${row.error}`), "", "", ""];
    const ms = row.ms ?? 0, bytes = row.bytes ?? 0, seconds = ms / 1000, GBps = bytes / seconds / 1e9;
    const base = measured(r.rows.find((one) => one.what === row.what && one.shape === row.shape && !one.ternary && (row.what !== "tile" || sameTile(one.form, row.form))));
    return [`${row.unsteady ? "unsteady: " : ""}${number(row.ms, 3)}`, number(((row.weights ?? 0) * row.tokens) / seconds / 1e9),
      `${number(GBps)}${reads ? ` (${number((100 * GBps) / reads, 0)}%)` : ""}`, row.ternary && base ? times((base.ms ?? 0) / (row.ms ?? 1)) : ""];
  };
  const lines = [...head, "", ...T.header,
    ...r.rows.map((row) => `| ${WHAT[row.what]}${row.what === "tile" ? `, ${row.tokens} tokens` : ""} | ${row.shape} | ${row.form}${row.wrong ? " (WRONG in the check)" : ""} | ${cell(row).join(" | ")} |`)];
  for (const [other, said] of TERNARY_OTHERS) {
    const forms = ternaryForms(r, other);
    lines.push("", `**${said[0].toUpperCase()}${said.slice(1)} against the engine's form** (above 1×: faster than the engine's here): ${forms.length ? forms.join(", ") : "not measured"}`);
  }
  return lines;
}
