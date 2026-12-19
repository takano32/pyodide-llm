// CPU section tables, baseline, and speed helpers (T134, T157, T158, T270, T3157.2.1).
import spec from "../generated/tables_spec.json" with { type: "json" };
import { number, times, tableCell, unmeasured } from "./cells.ts";
import { STATE } from "./sections.ts";
import { CPU_SPEED_KEY, USAGE_KEY, USAGE_DECAY, usedAfter } from "./constants.ts";
import type { Answer, CpuCeilings, CpuFound, CpuKernelRow, CpuKernels, CpuRow } from "../../runtime/contracts/benchmark.ts";
import type { TernaryTimes } from "../../runtime/contracts/messages.ts";
import type { CpuMeasured, Result } from "./sections.ts";
export { CPU_SPEED_KEY, USAGE_KEY, USAGE_DECAY, usedAfter };
export type { CpuMeasured };

const C = spec.copy.cpu;
type Ceiling = { GBps?: number; GMACs?: number; unsteady?: boolean; error?: string; none?: string };
type MeasuredRow = Extract<CpuRow, { GBps: number }>;
export type Baseline = { why: string; token?: undefined; prompt?: undefined }
  | { why?: undefined; token: { threads: number; msPerToken: number; GBps: number; isolated: boolean }; prompt?: { threads: number; msPerToken: number; isolated: boolean } };

export function threadCounts(cores: number): number[] {
  const most = Number.isInteger(cores) && cores > 0 ? cores : 4;
  const counts: number[] = [];
  for (let n = 1; n <= most; n *= 2) counts.push(n);
  if (counts.at(-1) !== most) counts.push(most);
  return counts;
}

export function quickThreadCounts(cores: number): number[] {
  const most = Number.isInteger(cores) && cores > 0 ? cores : 4;
  return most > 1 ? [1, most] : [1];
}

const steadyCeiling = (ceiling: Ceiling | undefined, key: "GBps" | "GMACs"): number | undefined => {
  const value = ceiling?.[key];
  return ceiling && !ceiling.error && !ceiling.none && !ceiling.unsteady && value !== undefined && value > 0 ? value : undefined;
};

const tokenReads = (r: CpuMeasured, row: CpuRow) => (row.GBps ?? 0) * (r.tokenMegabytes ?? r.megabytes) / r.megabytes;
const promptGMACsOf = (r: Pick<CpuMeasured, "layerWeights">, row: Pick<CpuRow, "promptMsPerToken">) =>
  (r.layerWeights && row.promptMsPerToken && row.promptMsPerToken > 0 ? r.layerWeights / (row.promptMsPerToken / 1000) / 1e9 : undefined);

export function cpuTable(r: CpuMeasured): string[] {
  const c = r.ceilings ?? {};
  const share = (value: number | undefined, whole: number | undefined) => (whole && value !== undefined && Number.isFinite(value) ? ` (${number((100 * value) / whole, 0)}%)` : "");
  const readAt = (threads: number) => steadyCeiling((c.read ?? []).find((one) => one.threads === threads), "GBps");
  const dot = steadyCeiling(c.dot, "GMACs");
  const ceiling = (one: Ceiling | undefined, key: "GBps" | "GMACs", unit: string) => {
    if (!one) return "not measured";
    if (one.none) return tableCell(one.none === "no relaxed SIMD in this browser" ? "not in this browser" : one.none);
    if (one.error) return tableCell(`failed: ${one.error}`);
    return `${one.unsteady ? "unsteady: " : ""}${number(one[key])} ${unit}`;
  };
  const lines = [`${r.backend}, ${number(r.megabytes, 0)} MB a token${r.shared ? "" : " (not cross-origin isolated: one thread only)"}. ${C.intro}`, "",
    ...C.header,
    ...r.rows.map((row) => (row.none ? `| ${row.asked} | ${tableCell(`skipped: ${row.none}`)} | | | | |`
      : `| ${row.threads} | ${number(row.msPerToken)} | ${number(row.GBps)}${share(tokenReads(r, row), readAt(row.threads))} | ${number(row.msPerToken ? 1000 / row.msPerToken : undefined)} | ` +
        `${number(row.promptMsPerToken, 2)} | ${number(promptGMACsOf(r, row))}${row.threads === 1 ? share(promptGMACsOf(r, row), dot) : ""} |`))];
  lines.push("", C.ceilings_intro);
  if (c.error) lines.push("", tableCell(unmeasured(c.error)));
  else {
    lines.push("", ...C.ceilings_header,
      ...(c.read ?? []).map((one) => `| reading alone | ${one.threads} | ${ceiling(one, "GBps", "GB/s")} |`),
      `| relaxed_dot with its two loads (int8) | 1 | ${ceiling(c.dot, "GMACs", "G MAC/s")} |`,
      `| relaxed_dot, registers only | 1 | ${ceiling(c.dotRegisters, "GMACs", "G MAC/s")} |`,
      `| f32 multiply + add, registers only | 1 | ${ceiling(c.fma, "GMACs", "G MAC/s")} |`);
  }
  if (r.kernels) lines.push("", ...kernelsTable(r.kernels, readAt(1)));
  return lines;
}

export function kernelsTable(kernels: CpuKernels, read?: number): string[] {
  const [rows, n] = kernels.shape ?? [0, 0];
  const lines = ["**Kernels of ternary weights** (T270): one thread, on a matrix of Llama 3.2 1B's w1" + (rows ? ` (${rows} × ${n})` : "") +
    `${C.kernels_desc}${read ? `, with its share of reading alone on one thread (${number(read)} GB/s)` : ""}${C.kernels_tail}`, ""];
  if (kernels.error) return [...lines, tableCell(unmeasured(kernels.error))];
  const measured = (row: CpuKernelRow | undefined) => (row && row.ms !== undefined && row.ms > 0 && row.passes ? row : undefined);
  const each = (row: CpuKernelRow) => (row.ms ?? 0) / (row.passes ?? 1);
  lines.push(...C.kernels_header);
  for (const row of kernels.rows) {
    const head = `| ${row.kernel} | ${row.weights === "rotate" ? "" : row.weights} | ${row.relaxed ? "yes" : "no"} | ${row.weights === "rotate" ? "" : row.tokens}`;
    if (row.none || row.error) { lines.push(`${head} | ${tableCell(row.none ?? `failed: ${row.error}`)} | | | |`); continue; }
    const seconds = each(row) / 1000, GBps = row.bytes / seconds / 1e9;
    if (row.weights === "rotate") { lines.push(`${head} | ${row.unsteady ? "unsteady: " : ""}${number(each(row) * 1000, 2)} µs a call | | | |`); continue; }
    const int8 = measured(kernels.rows.find((one) => one.weights === "int8" && one.relaxed === row.relaxed && one.tokens === row.tokens));
    lines.push(`${head} | ${row.unsteady ? "unsteady: " : ""}${number(each(row), 3)} | ${number((row.values * row.tokens) / seconds / 1e9)} | ` +
      `${number(GBps)}${read ? ` (${number((100 * GBps) / read, 0)}%)` : ""} | ${row.weights === "ternary" && int8 ? times(each(int8) / each(row)) : ""} |`);
  }
  return lines;
}

export function cpuResult(answer: Answer<CpuFound>): Result<"cpu"> {
  if (answer.error || !answer.result) return { status: "error", markdown: answer.error ?? "no result" };
  const r = answer.result;
  if (r.none !== undefined) return { status: "none", markdown: r.none };
  const c: CpuCeilings = r.ceilings ?? {};
  const cutShort = [...(c.read ?? []), c.dot, c.dotRegisters, c.fma].some((one) => one?.cutShort);
  const notFinite = (r.rows ?? []).some((row) => row.finite === false);
  const said = [...(notFinite ? [C.not_finite] : []), ...(cutShort ? [C.cut_short] : [])];
  const measured: CpuMeasured = r;
  return { status: said.length ? "wrong" : "ok", data: measured, markdown: [...cpuTable(measured), ...said.flatMap((line) => ["", line])].join("\n"), said };
}

export function cpuBaseline(section: Result<"cpu"> | undefined): Baseline {
  if (!section) return { why: "run the CPU section for it" };
  if (section.status !== "ok") return { why: `the CPU section ${STATE[section.status].said}` };
  const rows = (section.data?.rows ?? []).filter((row): row is MeasuredRow => typeof row.msPerToken === "number" && Number.isFinite(row.msPerToken) && row.msPerToken > 0);
  const fastest = (key: "msPerToken" | "promptMsPerToken") => rows.filter((row) => Number.isFinite(row[key]) && row[key] > 0).sort((a, b) => a[key] - b[key])[0];
  const token = fastest("msPerToken"), prompt = fastest("promptMsPerToken");
  if (!token) return { why: "the CPU section measured no token" };
  const isolated = section.data?.shared !== false;
  return { token: { threads: token.threads, msPerToken: token.msPerToken, GBps: token.GBps, isolated },
    ...(prompt ? { prompt: { threads: prompt.threads, msPerToken: prompt.promptMsPerToken, isolated } } : {}) };
}

export function ternaryTimes(kernels: CpuKernels | undefined): TernaryTimes | undefined {
  const rows = kernels?.error ? [] : kernels?.rows ?? [];
  const steady = (weights: CpuKernelRow["weights"], relaxed: boolean, tokens: number) => rows.find((row): row is CpuKernelRow & { ms: number; passes: number } => row.weights === weights &&
    row.relaxed === relaxed && row.tokens === tokens && !row.none && !row.error && !row.unsteady && typeof row.ms === "number" && row.ms > 0 && typeof row.passes === "number" && row.passes > 0);
  const ratio = (relaxed: boolean, tokens: number) => {
    const int8 = steady("int8", relaxed, tokens), ternary = steady("ternary", relaxed, tokens);
    return int8 && ternary ? (int8.ms / int8.passes) / (ternary.ms / ternary.passes) : undefined;
  };
  const relaxed = rows.some((row) => row.relaxed && !row.none);
  const token = ratio(relaxed, 1), prompt = relaxed ? ratio(true, Math.max(...rows.map((row) => row.tokens))) : undefined;
  return token || prompt ? { ...(token ? { token } : {}), ...(prompt ? { prompt } : {}) } : undefined;
}

export function cpuSpeed(section: Result<"cpu"> | undefined): { GBps: number; threads: number; promptGMACs: number | undefined; ternary?: TernaryTimes } | undefined {
  const { token, prompt } = cpuBaseline(section);
  if (!token?.isolated) return undefined;
  const promptGMACs = prompt && section?.data ? promptGMACsOf(section.data, { promptMsPerToken: prompt.msPerToken }) : undefined;
  const ternary = ternaryTimes(section?.data?.kernels);
  return { GBps: token.GBps, threads: token.threads, promptGMACs, ...(ternary ? { ternary } : {}) };
}

export { steadyCeiling, tokenReads, promptGMACsOf };
