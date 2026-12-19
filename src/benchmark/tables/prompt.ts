// GPU overhead, ceilings, and prompt tables (T135, T146, T168, T3157.2.1).
import spec from "../generated/tables_spec.json" with { type: "json" };
import { number as fixed, threadsOf, timesFaster, noRatios, tableCell, unmeasured } from "./cells.ts";
import type { Ratios, Step } from "./cells.ts";
import type { Baseline } from "./cpu.ts";
import type { Result } from "./sections.ts";
import type { CpuRow, GpuCeiling, GpuCeilings, Overhead, PromptFound, PromptRow, Verdict, Verdicts } from "../../runtime/contracts/benchmark.ts";

const P = spec.copy.prompt;
const percent = (part: number, whole: number) => `${fixed((100 * part) / whole, 1)}%`;

export function overheadMarkdown(s?: Step<Overhead>): string[] {
  if (!s || s.error) return [`**Besides the weights**: ${unmeasured(s?.error)}`];
  const o = s.result;
  if (!o) return [];
  return [...P.overhead_header,
    `| ${o.dispatches} dispatches that do nothing, one submission | ${fixed(o.emptyDispatches, 2)} |`,
    `| one submission, not waited for | ${fixed(o.submitOnly, 3)} |`,
    `| one submission, waited for | ${fixed(o.submitAndWait, 2)} |`,
    `| the token's id read back (4 bytes) | ${fixed(o.readToken, 2)} |`,
    `| every logit read back (${o.vocab} floats) | ${fixed(o.readLogits, 2)} |`];
}

export function ceilingsMarkdown(s?: Step<GpuCeilings>): string[] {
  if (!s || s.error) return [`**The device's ceilings**: ${unmeasured(s?.error)}`];
  const c = s.result;
  if (!c) return [];
  const cell = (v: GpuCeiling, key: "GFLOPS" | "GOPS" | "GBps", unit: string) => (v.none ?? (v.error ? tableCell(`failed: ${v.error}`)
    : `${v.unsteady ? "unsteady: " : ""}${(v[key] ?? 0) < 100 ? (v[key] ?? 0).toPrecision(3) : fixed(v[key], 0)} ${unit}${v.shape ? ` (${v.shape})` : ""}`));
  return [`${P.ceilings_intro}${c.fallback ? P.ceilings_fallback : ""}:`, "", ...P.ceilings_header,
    `| f32 multiply-adds | ${cell(c.f32, "GFLOPS", "GFLOPS")} |`,
    `| f16 multiply-adds | ${cell(c.f16, "GFLOPS", "GFLOPS")} |`,
    `| int8 dots (dot4I8Packed) | ${cell(c.dot4, "GOPS", "GOPS")} |`,
    `| reading the workgroup's memory (16-byte reads) | ${cell(c.shared, "GBps", "GB/s")} |`,
    `| reading a buffer${c.global.MiB ? ` (${fixed(c.global.MiB, 0)} MiB)` : ""} | ${cell(c.global, "GBps", "GB/s")} |`];
}

function ceilingOf(row: PromptRow, c?: GpuCeilings) {
  if (!c || c.fallback) return "";
  const steady = (v: GpuCeiling | undefined, key: "GFLOPS" | "GOPS" | "GBps") => (v && !v.unsteady ? v[key] : undefined);
  const [name, compute] = row.packed ? ["int8 dots", steady(c.dot4, "GOPS")] : ["f32", steady(c.f32, "GFLOPS")];
  const reads = steady(c.global, "GBps"), bound = reads && row.tokens !== undefined ? (reads * 2 * row.tokens) / 1.125 : undefined;
  const [what, v] = bound && (!compute || bound < compute) ? ["reading", bound] : [name, compute];
  if (!v) return "";
  const gflops = row.GFLOPS ?? 0;
  if (!Number.isFinite(gflops) || gflops <= 0) return "";
  return `${percent(gflops, v)} of ${what}${gflops > v ? " (past it: the ceiling read low)" : ""}`;
}

export function promptMarkdown(s?: Step<PromptFound>, check?: Verdicts, ceilings?: GpuCeilings, baseline?: Baseline, gpu?: Ratios, cpu?: Result<"cpu">): string[] {
  if (!s || s.error) return [`**A prompt all at once**: ${unmeasured(s?.error)}`];
  const r = s.result;
  if (!r) return [];
  const cpuPrompt = baseline?.prompt, none = noRatios(gpu);
  const cpuRows = (cpu?.data?.rows ?? []).filter((row: CpuRow) => row.promptMsPerToken);
  const cpuTimes = cpuRows.length ? cpuRows.map((row: CpuRow) => `${fixed(row.promptMsPerToken, 2)} ms with ${row.threads} (${fixed((2 * r.weights) / ((row.promptMsPerToken ?? 1) / 1000) / 1e9, 0)} GOPS)`).join(", ") : "run the CPU section for it";
  const verdict = (row: PromptRow): Verdict | undefined => check?.[row.shader.replace(/, again at the end$/, "")];
  const wrong = (row: PromptRow) => { const v = verdict(row); return v !== undefined && !v.ok; };
  const fastest = (tokens: number) => {
    const best = r.rows.filter((row) => row.tokens === tokens && !row.again && !wrong(row) && typeof row.msPerToken === "number" && Number.isFinite(row.msPerToken) && row.msPerToken > 0).sort((a, b) => (a.msPerToken ?? 0) - (b.msPerToken ?? 0))[0];
    return best ? `at ${tokens} tokens ${best.shader}, ${fixed(best.msPerToken, 2)} ms a token (${fixed(best.GFLOPS, 0)} GFLOPS)` : "";
  };
  const name = (row: PromptRow) => (wrong(row) ? `${row.shader} (WRONG in the check)` : row.shader);
  return [`**A prompt** (the CPU section's model: two layers of Llama 3.2 1B's width, ${fixed(r.GB, 2)} GB, ${fixed(r.weights / 1e6, 0)} million weights, no classifier); ` +
    `the CPU, 16 tokens at once: ${cpuTimes}${P.prompt_desc}` +
    (!cpuPrompt ? `GPU ÷ CPU: not measured (${baseline?.why ?? "the CPU section measured no prompt"})`
      : none ? `GPU ÷ CPU: ${none}`
      : `GPU ÷ CPU: against the CPU's ${fixed(cpuPrompt.msPerToken, 2)} ms a token with ${threadsOf(cpuPrompt)}, 16 at once (its fastest). The GPU rows are the matrices only, the CPU's the whole forward pass. Above 1× the GPU is faster`), "",
    ...P.prompt_header,
    ...r.rows.map((row) => (row.none || row.error ? `| ${name(row)} | ${tableCell(row.none ?? `failed: ${row.error}`)} | | | | | |`
      : `| ${name(row)} | ${row.tokens} | ${fixed(row.ms)} | ${fixed(row.msPerToken, 2)} | ${fixed(row.GFLOPS, 0)} | ${ceilingOf(row, ceilings)} | ${none || wrong(row) ? "" : timesFaster(cpuPrompt?.msPerToken, row.msPerToken)} |`)),
    "", `**Fastest on the GPU** (of the shaders the check found right): ${[fastest(16), fastest(64)].filter(Boolean).join("; ") || "nothing measured"}`];
}
