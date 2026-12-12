// The rounds of the benchmark (T45: ?bench= and /benchmark/'s model section), the environment, and their table.
// (T353: a part of src/bench.ts, which is the window that exports every name of these)
import { number, tableCell } from "./cells.ts";
import type { BenchRow, Round } from "../../runtime/contracts/messages.ts";

// what environmentOf() makes: the navigator's words, and what the page adds (the model, Pyodide, the site's build and address)
export type Environment = { userAgent: string; threads?: number; memory?: number } & Told;
type Told = { model?: string; pyodide?: string; build?: string; site?: string };

/** One row per switch combination the benchmark ran. */
export const ROUNDS: Round[] = [
  { name: "everything", without: [] },
  // T555: the first round twice more, right after it and last: a device that slows as it runs (heat) says so in
  // drift(), apart from the rounds it would otherwise be mixed into (naidan's "before" and "after", MIT). The first of
  // the three is not the measure: it runs cold (stories260K's was a fifth of the last in Chromium)
  { name: "everything, before", without: [] },
  { name: "without the kernels", without: ["kernels"] },
  { name: "everything, after", without: [] },
];
/** T555: below this share of the first round's speed, the last round's is a warning */
export const DRIFT_LINE = 0.9;

/** The steps of T52, for ?bench=full: each optimization added to the one before it (T110 added the sixth). */
export const FULL_ROUNDS: Round[] = [
  { name: "NumPy only", without: ["kernels"] },
  { name: "the kernels, int8 widened", without: ["int8", "relaxed", "sampler", "kv16"] },
  { name: "int8 kept as int8", without: ["relaxed", "sampler", "kv16"] },
  { name: "relaxed SIMD", without: ["sampler", "kv16"] },
  { name: "sampling in the kernel", without: ["kv16"] },
  { name: "float16 keys and values", without: [] },
];

/** T214: why a round that widens the weights is skipped where the browser does not say how much memory the device has
 * (navigator.deviceMemory: Safari and Firefox never say). Without the kernels NumPy widens every weight to float32
 * (four bytes a weight, where the kernels keep one): with llm-jp-3 150M the worker's Pyodide grew to 958 MB and the
 * renderer by 0.81 GB in CI's Chromium, and an iPhone's tab went down in that round (T205's review). A page that is
 * not told the memory cannot tell whether it fits (the owner, 2026-09-27: such a device skips the NumPy round;
 * 2026-09-28: and the round of the kernels with int8 widened, which widens them as well). */
export const MEMORY_UNSAID = "this browser does not say how much memory the device has, and this round widens every weight " +
  "to float32 (four bytes a weight: about 1.2 GB in all with llm-jp-3 150M), which took an iPhone's tab down";

/** The rounds as this device runs them (T214): a round without the kernels carries skip (the words of its row) where
 * deviceMemory is not a number. The page decides (both ?bench= and /benchmark/), and the worker writes the row. */
export function roundsHere(rounds: Round[], deviceMemory: unknown): Round[] {
  const unsaid = typeof deviceMemory !== "number";
  // without the kernels NumPy widens them, and without int8 the kernels do (the owner, 2026-09-28: skip it too)
  const widens = (round: Round) => round.without.includes("kernels") || round.without.includes("int8");
  return rounds.map((round) => (unsaid && widens(round) ? { ...round, skip: MEMORY_UNSAID } : round));
}

/** The environment the page can see. Whatever a browser does not tell is left out, never guessed. */
export function environmentOf(navigatorLike: { hardwareConcurrency?: unknown; deviceMemory?: unknown; userAgent?: string } | undefined = globalThis.navigator,
  extra: Told = {}): Environment {
  const { hardwareConcurrency, deviceMemory, userAgent } = navigatorLike ?? {};
  return {
    userAgent: userAgent ?? "unknown",
    threads: typeof hardwareConcurrency === "number" ? hardwareConcurrency : undefined,
    memory: typeof deviceMemory === "number" ? deviceMemory : undefined,
    ...extra,
  };
}

/**
 * The Markdown of a benchmark: a line about the machine, then a row per round.
 * rows: [{ name, without, speed, backend, seconds }], environment: what environmentOf() made.
 */
export function benchMarkdown(rows: BenchRow[], environment: Environment): string {
  const machine = [
    environment.model && `**${environment.model}**`,
    // hardwareConcurrency counts logical cores: the software threads the engine used are in the backend column
    environment.threads !== undefined && `${environment.threads} logical cores`,
    environment.memory !== undefined && `${environment.memory} GB or more`,
    environment.pyodide && `Pyodide ${environment.pyodide}`,
    // T176: the site's version (the commit it was built from), so that a report says which shaders and kernels ran
    environment.build && `site ${environment.build}`,
    environment.site,
  ].filter(Boolean).join(" · ");
  // no rounds, no table: a /benchmark/ report without its model section (T134) is no row of reportsTable()
  const table = rows.length ? [...roundsTable(rows), "", ...[drift(rows)].filter(Boolean).flatMap((line) => [line, ""])] : [];
  return [`### Pyodide LLM benchmark`, "", machine, "", ...table, `<sub>${environment.userAgent}</sub>`].join("\n");
}

/** The rounds' table (its lines): a row per round; a skipped round (T214) says "skipped" for its speed, and why in
 * the last column. benchMarkdown() and /benchmark/'s model section both write it. */
export function roundsTable(rows: BenchRow[]): string[] {
  return ["| what ran | tok/s | ready | backend |", "|---|---|---|---|", ...rows.map((row) => {
    if (!("tokens" in row) || row.skip !== undefined) return `| ${row.name} | skipped |  | ${tableCell(row.skip ?? "")} |`;
    const ready = row.seconds === undefined ? "" : `${number(row.seconds)} s`;
    return `| ${row.name} | ${number(row.speed)} | ${ready} | ${row.backend ?? ""} |`;
  })];
}

/** T555: where the second round and the last run the first one's switches again, how fast the last was against the
 * second: the device's drift over the rounds (heat, other work), "" where there is no such pair. Below DRIFT_LINE the
 * word "unsteady" makes it a warning of the report (warnings()). */
export function drift(rows: { without: string[]; speed?: number }[]): string {
  const [first, before] = rows, after = rows.at(-1);
  const same = (row: { without: string[] } | undefined) => row?.without.join() === first?.without.join();
  if (rows.length < 3 || !after || !same(before) || !same(after) || !before.speed || !after.speed) return "";
  const share = after.speed / before.speed;
  return `The last round ran the first one's switches again at ${Math.round(share * 100)}% of the speed of the second` +
    (share < DRIFT_LINE ? ": unsteady, the device was slower after the rounds between them (heat, or other work)." : ".");
}

/** T1459: Severe thermal/battery throttling threshold (25%+ late-half slowdown). */
export const SEVERE_DRIFT_LINE = 0.75;

export interface ThermalDriftMetric {
  /** Ratio of late-half throughput to early-half throughput (or early/late latency); < 1.0 indicates slowdown. */
  ratio: number;
  /** Positive percentage drop from early half to late half (e.g., 16.5 means -16.5% slowdown). */
  degradationPct: number;
  /** Severity classification: "none", "warn" (< DRIFT_LINE), or "severe" (< SEVERE_DRIFT_LINE). */
  severity: "none" | "warn" | "severe";
  earlySamples: number;
  lateSamples: number;
  /** Non-empty warning string containing "unsteady" when throttling drift is detected; empty otherwise. */
  warning: string;
}

/**
 * T1459: Detect battery/thermal throttling drift across a chronological sequence of benchmark scores
 * by comparing the early half against the late half. Returns null when fewer than 2 valid positive samples exist.
 */
export function evaluateThermalDrift(
  samples: readonly number[],
  options: { mode?: "higher-is-better" | "lower-is-better"; warnRatio?: number; severeRatio?: number } = {},
): ThermalDriftMetric | null {
  const valid = samples.filter((v) => typeof v === "number" && Number.isFinite(v) && v > 0);
  if (valid.length < 2) return null;
  const mid = Math.floor(valid.length / 2);
  const early = valid.slice(0, mid);
  const late = valid.slice(mid);
  const mean = (xs: readonly number[]) => xs.reduce((sum, x) => sum + x, 0) / xs.length;
  const earlyMean = mean(early);
  const lateMean = mean(late);
  const mode = options.mode ?? "higher-is-better";
  const rawRatio = mode === "higher-is-better" ? lateMean / earlyMean : earlyMean / lateMean;
  const ratio = Math.round(rawRatio * 10000) / 10000;
  const degradationPct = Math.round((1 - rawRatio) * 1000) / 10;
  const warnRatio = options.warnRatio ?? DRIFT_LINE;
  const severeRatio = options.severeRatio ?? SEVERE_DRIFT_LINE;
  const severity: ThermalDriftMetric["severity"] =
    rawRatio < severeRatio ? "severe" : rawRatio < warnRatio ? "warn" : "none";
  const warning =
    severity === "none"
      ? ""
      : `unsteady: late-run thermal/battery drift detected (${severity}, late half at ${Math.round(rawRatio * 100)}% of early half, -${Math.max(0, degradationPct).toFixed(1)}%)`;
  return {
    ratio,
    degradationPct,
    severity,
    earlySamples: early.length,
    lateSamples: late.length,
    warning,
  };
}
