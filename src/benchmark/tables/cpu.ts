// The CPU section's table (T134, T158), and what it leaves for the model page to estimate a CPU's speed from (T157).
// (T353: a part of src/bench.ts, which is the window that exports every name of these)
import { number, times, tableCell, unmeasured } from "./cells.ts";
import type { Answer, CpuCeilings, CpuFound, CpuKernelRow, CpuKernels, CpuRow } from "../../runtime/contracts/benchmark.ts";
import type { TernaryTimes } from "../../runtime/contracts/messages.ts";
import { STATE } from "./sections.ts";
import type { Result } from "./sections.ts";

// the CPU section's result where it measured (the worker's CpuFound without its none), and what cpuBaseline() answers
// a ceiling of CpuCeilings, whichever its rate
type Ceiling = { GBps?: number; GMACs?: number; unsteady?: boolean; error?: string; none?: string };
type MeasuredRow = Extract<CpuRow, { GBps: number }>;
export type CpuMeasured = Extract<CpuFound, { rows: CpuRow[] }>;
export type Baseline = { why: string; token?: undefined; prompt?: undefined }
  | { why?: undefined; token: { threads: number; msPerToken: number; GBps: number; isolated: boolean }; prompt?: { threads: number; msPerToken: number; isolated: boolean } };

// T157: the GPU section of /benchmark/ against the CPU section's forward pass (forward.ts itself, relaxed SIMD and the
// software threads, as the model page runs it). Before T157 the CPU of the GPU's token table was one thread of
// matmul_q8 doubled, which read low: 1.44× on the owner's Android where the CPU section's numbers make about 1.0×.

/** The counts of software threads the CPU section measures: 1, 2, 4 and on, doubling, up to the logical cores, and
 * the cores themselves where they are no power of two (T157's review: the owner's Android has 8, and 2 to 4 threads
 * still gave 1.41 to 1.46 times). */
export function threadCounts(cores: number): number[] {
  const most = Number.isInteger(cores) && cores > 0 ? cores : 4;
  const counts = [];
  for (let n = 1; n <= most; n *= 2) counts.push(n);
  if (counts.at(-1) !== most) counts.push(most);
  return counts;
}

/** T900: lightweight thread sweep for quick mode — 1 thread and max logical cores only. */
export function quickThreadCounts(cores: number): number[] {
  const most = Number.isInteger(cores) && cores > 0 ? cores : 4;
  return most > 1 ? [1, most] : [1];
}

/** A CPU ceiling's value, where it was measured and steady (T163) */
const steadyCeiling = (ceiling: Ceiling | undefined, key: "GBps" | "GMACs"): number | undefined => {
  const value = ceiling?.[key];
  return ceiling && !ceiling.error && !ceiling.none && !ceiling.unsteady && value !== undefined && value > 0 ? value : undefined;
};

// what a CPU row reads a token, GB/s (before T163's review a result had no tokenMegabytes: the checkpoint's bytes),
// and a prompt's G MAC/s (a multiply-add for each weight of the layers and token)
const tokenReads = (r: CpuMeasured, row: CpuRow) => (row.GBps ?? 0) * (r.tokenMegabytes ?? r.megabytes) / r.megabytes;
const promptGMACsOf = (r: Pick<CpuMeasured, "layerWeights">, row: Pick<CpuRow, "promptMsPerToken">) => (r.layerWeights && row.promptMsPerToken && row.promptMsPerToken > 0 ? r.layerWeights / (row.promptMsPerToken / 1000) / 1e9 : undefined);

/**
 * The CPU section's Markdown (the lines), from its result r ({backend, shared, megabytes, tokenMegabytes, layerWeights,
 * rows, ceilings}): the forward pass at each count of software threads, and T163's ceilings beside it. A token's share
 * of reading alone with the same count counts all it reads (tokenMegabytes: with relaxed SIMD matmul_q8r's corrections
 * too), while its GB/s column stays the checkpoint's (T157 turns that into other models' speeds). A prompt's G MAC/s
 * with one thread is held against relaxed_dot with its two loads, on one thread; with more threads it is not (threads
 * on cores of different speeds do not add up to a count times one). That loop is the one-token kernel's form (a weight
 * and an activation loaded for each dot); a prompt's tile (T159, four rows by four tokens) loads half a vector of data
 * a dot, so the share can pass 100%, and the text says where its bound lies (T198). No share against a ceiling that
 * failed or was unsteady.
 */
export function cpuTable(r: CpuMeasured): string[] {
  const c = r.ceilings ?? {};
  const share = (value: number | undefined, whole: number | undefined) => (whole && value !== undefined && Number.isFinite(value) ? ` (${number((100 * value) / whole, 0)}%)` : "");
  const readAt = (threads: number) => steadyCeiling((c.read ?? []).find((one) => one.threads === threads), "GBps");
  const dot = steadyCeiling(c.dot, "GMACs");
  const read = (row: CpuRow) => tokenReads(r, row);
  const promptGMACs = (row: CpuRow) => promptGMACsOf(r, row);
  const ceiling = (one: Ceiling | undefined, key: "GBps" | "GMACs", unit: string) => {
    if (!one) return "not measured";
    if (one.none) return tableCell(one.none === "no relaxed SIMD in this browser" ? "not in this browser" : one.none);
    if (one.error) return tableCell(`failed: ${one.error}`);
    return `${one.unsteady ? "unsteady: " : ""}${number(one[key])} ${unit}`;
  };
  const lines = [`${r.backend}, ${number(r.megabytes, 0)} MB a token${r.shared ? "" : " (not cross-origin isolated: one thread only)"}. ` +
    "In parentheses, the share of this device's ceiling below: a token's reads (with the kernel's corrections) of reading alone with as many threads, " +
    "a prompt's G MAC/s (a multiply-add for each weight of the layers and token) of relaxed_dot with its two loads, one thread. " +
    "A token reads each weight once, so its bound is reading. A prompt's 16 tokens go through tiles of four rows by four tokens (T159): " +
    "for each group of 32 weights a tile loads the four rows' weights once for the four tokens and the four tokens' activations once for the four rows, " +
    "32 relaxed_dots on 16 loads of data (and 12 of scales and corrections), where the loop below loads two for each dot. " +
    "So a prompt can pass 100% of that loop. Its bound lies between that loop and relaxed_dot on registers alone, " +
    "and below the second by the tile's own work: each row, token and group's sum is turned, scaled and added (on arm64, 32 of the 96 vector instructions a tile spends on a group are dots).", "",
    "| software threads | ms a token | GB/s | tok/s | ms a token of a prompt, 16 at once | G MAC/s of the prompt |", "|---:|---:|---:|---:|---:|---:|",
    // (T301: a count the browser did not start is a row that was skipped, which the report's warnings list)
    ...r.rows.map((row) => (row.none ? `| ${row.asked} | ${tableCell(`skipped: ${row.none}`)} | | | | |`
      : `| ${row.threads} | ${number(row.msPerToken)} | ${number(row.GBps)}${share(read(row), readAt(row.threads))} | ${number(row.msPerToken ? 1000 / row.msPerToken : undefined)} | ` +
        `${number(row.promptMsPerToken, 2)} | ${number(promptGMACs(row))}${row.threads === 1 ? share(promptGMACs(row), dot) : ""} |`))];
  lines.push("", "**Ceilings** (T163): loops of one kind of instruction, each timed as 2n passes less n. " +
    "Reading alone reads the model's weights above, a megabyte at a time taken in turn by the threads. " +
    "relaxed_dot with its two loads reads 8 KB that stay in the first cache, a weight and an activation for each dot, as the one-token kernel (matmul_q8r) does. " +
    "On registers alone it is the instruction's own rate, which no kernel that loads its weights and tokens reaches; a prompt's tiles, with half a load of data for each dot, lie between the two.");
  if (c.error) lines.push("", tableCell(unmeasured(c.error)));
  else {
    lines.push("", "| loop | software threads | ceiling |", "|---|---:|---:|",
      ...(c.read ?? []).map((one) => `| reading alone | ${one.threads} | ${ceiling(one, "GBps", "GB/s")} |`),
      `| relaxed_dot with its two loads (int8) | 1 | ${ceiling(c.dot, "GMACs", "G MAC/s")} |`,
      `| relaxed_dot, registers only | 1 | ${ceiling(c.dotRegisters, "GMACs", "G MAC/s")} |`,
      `| f32 multiply + add, registers only | 1 | ${ceiling(c.fma, "GMACs", "G MAC/s")} |`);
  }
  if (r.kernels) lines.push("", ...kernelsTable(r.kernels, readAt(1)));
  return lines;
}

/**
 * T270: the kernels of ternary weights beside int8's, one thread (kernels: the worker's rows, each timed as a ceiling
 * is): a pass's ms, the weights it multiplies a second (times its tokens: a multiply-add each), the GB/s of the weights
 * and scales it reads with their share of reading alone on one thread (read: that ceiling, where it was steady), and how
 * many times as fast as the int8 kernel of the same tokens and SIMD; and the turn of a rotated basis, µs a call.
 */
export function kernelsTable(kernels: CpuKernels, read?: number): string[] {
  const [rows, n] = kernels.shape ?? [0, 0];
  const lines = ["**Kernels of ternary weights** (T270): one thread, on a matrix of Llama 3.2 1B's w1" + (rows ? ` (${rows} × ${n})` : "") +
    ", ternary (two bits a weight and a float16 scale a group of 128, Ternary Bonsai's) beside int8 (a byte a weight and a float32 scale a group of 32). " +
    "A token is one pass over the matrix; a prompt's tile takes 16 tokens a pass, each row read once for four tokens. " +
    "Each matrix is read from copies of it that make 64 MB in turn, as a token reads its weights once, and each row is timed as the ceilings are (2n passes less n). " +
    "G weights/s counts a multiply-add for each weight and token; GB/s the weights and scales read" +
    `${read ? `, with its share of reading alone on one thread (${number(read)} GB/s)` : ""}; × int8, how many times as fast as the int8 kernel beside it. ` +
    "The last rows turn a vector of Ternary Bonsai 2 27B's rotated basis (T237: the signs, then a Walsh-Hadamard transform of each block), once for each matrix that reads it.", ""];
  if (kernels.error) return [...lines, tableCell(unmeasured(kernels.error))];
  const measured = (row: CpuKernelRow | undefined) => (row && row.ms !== undefined && row.ms > 0 && row.passes ? row : undefined);
  const each = (row: CpuKernelRow) => (row.ms ?? 0) / (row.passes ?? 1);
  lines.push("| kernel | weights | relaxed SIMD | tokens a pass | ms a pass | G weights/s | GB/s | × int8 |", "|---|---|---|---:|---:|---:|---:|---:|");
  for (const row of kernels.rows) {
    const head = `| ${row.kernel} | ${row.weights === "rotate" ? "" : row.weights} | ${row.relaxed ? "yes" : "no"} | ${row.weights === "rotate" ? "" : row.tokens}`;
    if (row.none || row.error) {
      lines.push(`${head} | ${tableCell(row.none ?? `failed: ${row.error}`)} | | | |`);
      continue;
    }
    const seconds = each(row) / 1000, GBps = row.bytes / seconds / 1e9;
    if (row.weights === "rotate") {
      lines.push(`${head} | ${row.unsteady ? "unsteady: " : ""}${number(each(row) * 1000, 2)} µs a call | | | |`);
      continue;
    }
    const int8 = measured(kernels.rows.find((one) => one.weights === "int8" && one.relaxed === row.relaxed && one.tokens === row.tokens));
    lines.push(`${head} | ${row.unsteady ? "unsteady: " : ""}${number(each(row), 3)} | ${number((row.values * row.tokens) / seconds / 1e9)} | ` +
      `${number(GBps)}${read ? ` (${number((100 * GBps) / read, 0)}%)` : ""} | ${row.weights === "ternary" && int8 ? times(each(int8) / each(row)) : ""} |`);
  }
  return lines;
}

/** The CPU section from its worker's answer (T643.11: from the page's part, src/benchmark/cpu.ts): its table, and
 * what it says went wrong itself (T227: the logits not finite, a ceiling's loop cut short), which makes it WRONG. */
export function cpuResult(answer: Answer<CpuFound>): Result<"cpu"> {
  if (answer.error || !answer.result) return { status: "error", markdown: answer.error ?? "no result" };
  const r = answer.result;
  if (r.none) return { status: "none", markdown: r.none };
  const c: CpuCeilings = r.ceilings ?? {};
  const cutShort = [...(c.read ?? []), c.dot, c.dotRegisters, c.fma].some((one) => one?.cutShort);
  const notFinite = (r.rows ?? []).some((row) => row.finite === false);
  const said = [...(notFinite ? ["**The logits were not finite numbers: the forward pass computed something wrong.**"] : []),
    ...(cutShort ? ["**A ceiling's loop did not do its work (its checksum or its time): the compiler cut it short, and its number is no ceiling.**"] : [])];
  // (r.none was ruled out above, which TypeScript does not narrow on: a string's truth)
  const measured = r as CpuMeasured;
  const lines = [...cpuTable(measured), ...said.flatMap((line) => ["", line])];
  return { status: said.length ? "wrong" : "ok", data: measured, markdown: lines.join("\n"), said };
}

/** T156: where /benchmark/ keeps its CPU section's fastest reading of the weights (cpuBaseline().token: { GBps,
 * threads }) for the model page, which holds a model on the GPU alone against it (the same estimate as the GPU
 * section's GPU ÷ CPU, T157) */
export const CPU_SPEED_KEY = "benchmark:cpu";
/** T156: where the model page keeps how it is used (the tokens of prompts and written, each generation adding its own
 * to four fifths of what was there: the last few count most), which a model on the GPU alone is weighed by */
export const USAGE_KEY = "gpu:usage";
export const USAGE_DECAY = 0.8;
/** T156: the use kept (USAGE_KEY's value, or nothing) after a generation of prompt tokens and written ones */
export const usedAfter = (kept: { prompt?: number; written?: number } | null | undefined, prompt: number, written: number) => ({ prompt: (kept?.prompt ?? 0) * USAGE_DECAY + prompt, written: (kept?.written ?? 0) * USAGE_DECAY + written });
/**
 * The CPU the GPU is held against: of the CPU section's rows, the fastest count of software threads for a token and,
 * each on its own, for a prompt's tokens 16 at once. section: the page's result of the CPU section ({status, data}),
 * or undefined where it has not run. Where it gives nothing to hold against, { why } says so, and no estimate stands
 * in for it.
 */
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
/** T313 (C): how many times as fast the ternary kernels ran as the int8 ones beside them (kernelsTable's × int8), a
 * token's (the relaxed SIMD kernels where this browser has them, as forward.ts takes them, else the plain ones) and a
 * prompt's tile's (relaxed SIMD alone has those); a ratio only where both rows were measured and steady, and undefined
 * where neither was. One thread, the matrix alone: what the model page reads it as is forward/alone.ts's cpuOf(). */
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
/** T156: what the page keeps under CPU_SPEED_KEY of the CPU section's result: its fastest reading of the weights for a
 * token ({ GBps, threads }) and a prompt's G MAC/s at its fastest (its model's layers' multiply-adds a token, over its
 * ms), and (T313) its ternary kernels against int8's where it measured them; undefined where it measured no token or
 * was not cross-origin isolated (its one thread is no page's). */
export function cpuSpeed(section: Result<"cpu"> | undefined): { GBps: number; threads: number; promptGMACs: number | undefined; ternary?: TernaryTimes } | undefined {
  const { token, prompt } = cpuBaseline(section);
  if (!token?.isolated) return undefined;
  const promptGMACs = prompt && section?.data ? promptGMACsOf(section.data, { promptMsPerToken: prompt.msPerToken }) : undefined;
  const ternary = ternaryTimes(section?.data?.kernels);
  return { GBps: token.GBps, threads: token.threads, promptGMACs, ...(ternary ? { ternary } : {}) };
}

export { steadyCeiling, tokenReads, promptGMACsOf };
