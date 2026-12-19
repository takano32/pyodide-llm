// "Model" section result assembly (T301, T3157.2.1).
import { roundsTable, drift } from "./rounds.ts";
import { pathTable, pathWarnings } from "./path.ts";
import type { PathsFound } from "./path.ts";
import type { Result } from "./sections.ts";
import type { Measured } from "./whole.ts";
import type { BenchRow } from "../../runtime/contracts/messages.ts";

export function modelResult(name: string, pyodide: string, rows: BenchRow[], paths: PathsFound): { result: Result<"model">; measured: Measured } {
  const table = pathTable(paths, name);
  const lines = [...roundsTable(rows), ...[drift(rows)].filter(Boolean).flatMap((line) => ["", line])];
  return {
    measured: { name, rows, pyodide, paths: table, said: pathWarnings(paths) },
    result: { status: "ok", data: { rows, paths }, markdown: `${name} · Pyodide ${pyodide}\n\n${lines.join("\n")}\n\n${table}` },
  };
}
