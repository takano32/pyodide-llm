// Benchmark rounds, environment, table, and thermal drift (T45, T555, T1459, T3157.2.1).
import spec from "../generated/tables_spec.json" with { type: "json" };
import { number, tableCell } from "./cells.ts";
import type { BenchRow, Round } from "../../runtime/contracts/messages.ts";
import type { Environment } from "./constants.ts";
export type { Environment };

type Told = { model?: string; pyodide?: string; build?: string; site?: string };
const R = spec.rounds;
export const ROUNDS: Round[] = R.default.map((r) => ({ name: r.name, without: [...r.without] }));
export const FULL_ROUNDS: Round[] = R.full.map((r) => ({ name: r.name, without: [...r.without] }));
export const DRIFT_LINE = R.drift_line;
export const SEVERE_DRIFT_LINE = R.severe_drift_line;
export const MEMORY_UNSAID = R.memory_unsaid;

export function roundsHere(rounds: Round[], deviceMemory: unknown): Round[] {
  const unsaid = typeof deviceMemory !== "number";
  const widens = (round: Round) => round.without.includes("kernels") || round.without.includes("int8");
  return rounds.map((round) => (unsaid && widens(round) ? { ...round, skip: MEMORY_UNSAID } : round));
}

export function environmentOf(
  navigatorLike: { hardwareConcurrency?: unknown; deviceMemory?: unknown; userAgent?: string } | undefined = globalThis.navigator,
  extra: Told = {},
): Environment {
  const { hardwareConcurrency, deviceMemory, userAgent } = navigatorLike ?? {};
  return {
    userAgent: userAgent ?? "unknown",
    threads: typeof hardwareConcurrency === "number" ? hardwareConcurrency : undefined,
    memory: typeof deviceMemory === "number" ? deviceMemory : undefined,
    ...extra,
  };
}

export function benchMarkdown(rows: BenchRow[], environment: Environment): string {
  const machine = [
    environment.model && `**${environment.model}**`,
    environment.threads !== undefined && `${environment.threads} logical cores`,
    environment.memory !== undefined && `${environment.memory} GB or more`,
    environment.pyodide && `Pyodide ${environment.pyodide}`,
    environment.build && `site ${environment.build}`,
    environment.site,
  ].filter(Boolean).join(" · ");
  const table = rows.length ? [...roundsTable(rows), "", ...[drift(rows)].filter(Boolean).flatMap((line) => [line, ""])] : [];
  return ["### Pyodide LLM benchmark", "", machine, "", ...table, `<sub>${environment.userAgent}</sub>`].join("\n");
}

export function roundsTable(rows: BenchRow[]): string[] {
  return [...R.header, ...rows.map((row) => {
    if (!("tokens" in row) || row.skip !== undefined) return `| ${row.name} | skipped |  | ${tableCell(row.skip ?? "")} |`;
    const ready = row.seconds === undefined ? "" : `${number(row.seconds)} s`;
    return `| ${row.name} | ${number(row.speed)} | ${ready} | ${row.backend ?? ""} |`;
  })];
}

export function drift(rows: { without: string[]; speed?: number }[]): string {
  const [first, before] = rows, after = rows.at(-1);
  const same = (row: { without: string[] } | undefined) => row?.without.join() === first?.without.join();
  if (rows.length < 3 || !after || !same(before) || !same(after) || !before.speed || !after.speed) return "";
  const share = after.speed / before.speed;
  return `The last round ran the first one's switches again at ${Math.round(share * 100)}% of the speed of the second` +
    (share < DRIFT_LINE ? ": unsteady, the device was slower after the rounds between them (heat, or other work)." : ".");
}

export interface ThermalDriftMetric {
  ratio: number;
  degradationPct: number;
  severity: "none" | "warn" | "severe";
  earlySamples: number;
  lateSamples: number;
  warning: string;
}

export function evaluateThermalDrift(
  samples: readonly number[],
  options: { mode?: "higher-is-better" | "lower-is-better"; warnRatio?: number; severeRatio?: number } = {},
): ThermalDriftMetric | null {
  const valid = samples.filter((v) => typeof v === "number" && Number.isFinite(v) && v > 0);
  if (valid.length < 2) return null;
  const mid = Math.floor(valid.length / 2);
  const early = valid.slice(0, mid), late = valid.slice(mid);
  const mean = (xs: readonly number[]) => xs.reduce((sum, x) => sum + x, 0) / xs.length;
  const earlyMean = mean(early), lateMean = mean(late);
  const rawRatio = (options.mode ?? "higher-is-better") === "higher-is-better" ? lateMean / earlyMean : earlyMean / lateMean;
  const ratio = Math.round(rawRatio * 10000) / 10000;
  const degradationPct = Math.round((1 - rawRatio) * 1000) / 10;
  const severity: ThermalDriftMetric["severity"] =
    rawRatio < (options.severeRatio ?? SEVERE_DRIFT_LINE) ? "severe" : rawRatio < (options.warnRatio ?? DRIFT_LINE) ? "warn" : "none";
  const warning = severity === "none" ? "" : `unsteady: late-run thermal/battery drift detected (${severity}, late half at ${Math.round(rawRatio * 100)}% of early half, -${Math.max(0, degradationPct).toFixed(1)}%)`;
  return { ratio, degradationPct, severity, earlySamples: early.length, lateSamples: late.length, warning };
}
