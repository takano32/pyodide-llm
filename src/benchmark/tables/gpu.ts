// GPU section tables: verdicts, matvec (T149), token, layer (T150, T175, T3157.2.1).
import spec from "../generated/tables_spec.json" with { type: "json" };
import { number, threadsOf, times, noRatios, tableCell, unmeasured } from "./cells.ts";
import type { Ratios, Step } from "./cells.ts";
import type { Baseline } from "./cpu.ts";
import { MODELS } from "../../runtime/benchmark/gpu/models.ts";
import type { ModelMatrix } from "../../runtime/benchmark/gpu/models.ts";
import type { Bandwidth, GpuCeilings, GpuModel, LayerFound, LayerRow, LayerVariantRow, PipelineCompileStats, TokenFound, Verdict, Verdicts } from "../../runtime/contracts/benchmark.ts";

const G = spec.copy.gpu;
export const BANDWIDTHS: [GpuModel, ModelMatrix][] = [["llm-jp-3 150M", "w1"], ["Llama 3.2 1B", "w1"], ["Llama 3.2 1B", "classifier"]];
export const bandwidthName = (model: GpuModel, matrix: ModelMatrix) => `bandwidth: ${model} ${matrix}`;
const QUANTIZED_MODEL: GpuModel = "Llama 3.2 1B";

export function layerCheckNumbers({ quantized, sameAsNormsApart: apart, stages }: Pick<Verdict, "quantized" | "sameAsNormsApart" | "stages"> = {}): string {
  const parts: string[] = [];
  if (quantized?.length) {
    const wrong = quantized.find((q) => q.wrong);
    const sum = (key: "apart" | "of") => quantized.reduce((total, q) => total + q[key], 0);
    parts.push(wrong ? `quantized: ${wrong.point} ${wrong.wrong}`
      : `quantized: scales ${Math.max(...quantized.map((q) => q.scale)).toExponential(1)}, ${sum("apart")} of ${sum("of")} off by 1`);
  }
  if (apart) parts.push(`norms apart: ${apart.bitForBit ? "bit for bit" : `${apart.ulps} ulp, ${apart.apart} off by 1, stream ${apart.stream.toExponential(1)}`}`);
  if (stages) parts.push(tableCell(stages));
  return parts.join("; ");
}

export function checkVerdict([name, v]: [string, Verdict]): string {
  if (v.error) return `${name} FAILED (${tableCell(v.error)})`;
  const verdict = `${name} ${v.ok ? "ok" : "WRONG"}`;
  if (v.tokens !== undefined) return `${verdict} (${v.tokens} tokens, ${v.edge} next to a border${v.problems ? `: ${tableCell(v.problems[0])}` : ""}${v.steps ? `; ${tableCell(v.steps)}` : ""})`;
  const apart = v.apart === undefined ? "" : `, quantized ${v.far ? "far apart" : `${number(100 * v.apart, 2)}% apart by 1`}`;
  const numbers = layerCheckNumbers(v);
  return `${verdict} (worst ${v.worstRelative.toExponential(1)}${apart}${numbers ? `; ${numbers}` : ""})`;
}

function tokenWrong(t: Pick<TokenFound, "kind" | "sample">, check: Verdicts | undefined): boolean {
  if (!check) return false;
  const bad = (key: string) => check[key] !== undefined && !check[key].ok;
  return bad(t.kind === "packed" ? "packed" : "widen") || (Boolean(t.sample) && bad("argmax"));
}

function fastestMatVec(s: Step<Bandwidth>, check: Verdicts | undefined) {
  const wrong = (row: { check: string }) => Boolean(check && check[row.check] && !check[row.check].ok);
  return (s.result?.rows ?? []).filter((row): row is typeof row & { GBps: number } => Boolean(row.GBps) && !row.again && !row.unsteady && !wrong(row)).sort((a, b) => b.GBps - a.GBps)[0];
}

export function matVecTable(bandwidths: Step<Bandwidth>[], check: Verdicts | undefined, ceilings: GpuCeilings | undefined, gpu: { lost?: string } = {}): string[] {
  if (!bandwidths.length) return [];
  const percent = (part: number, whole: number) => `${number((100 * part) / whole)}%`;
  const reads = !gpu.lost && ceilings && !ceilings.fallback && !ceilings.global?.unsteady ? ceilings.global?.GBps : undefined;
  const wrong = (row: { check: string }) => Boolean(check && check[row.check] && !check[row.check].ok);
  const shape = (s: Step<Bandwidth>) => s.name.replace(/^bandwidth: /, "");
  const shaders = [...new Map(bandwidths.flatMap((s) => (s.result?.rows ?? []).map((row) => [row.shader, row]))).values()];
  const cell = (s: Step<Bandwidth>, name: string) => {
    const row = s.result?.rows?.find((one) => one.shader === name);
    if (s.error || !row) return s.error ? tableCell(unmeasured(s.error)) : "";
    if (row.none || row.error) return tableCell(row.none ?? `failed: ${row.error}`);
    return `${row.unsteady ? "unsteady: " : ""}${number(row.GBps)} GB/s${reads ? ` (${percent(row.GBps ?? 0, reads)})` : ""}`;
  };
  const fastest = (s: Step<Bandwidth>) => { const best = fastestMatVec(s, check); return best ? `${shape(s)} ${best.shader}, ${number(best.GBps)} GB/s` : ""; };
  const quantized = bandwidths.filter((s) => typeof s.result?.quantize?.msEach === "number" && s.result.quantize.msEach > 0);
  const wideMs = quantized.find((s) => BANDWIDTHS.some(([model, matrix]) => model === QUANTIZED_MODEL && s.name === bandwidthName(model, matrix)))?.result?.quantize?.msEach;
  const { layers, hidden } = MODELS[QUANTIZED_MODEL], vectors = layers * 4 + 1;
  const quantizing = quantized.length ? "**Quantizing the vector** of a packed row (QUANTIZE, one dispatch; not in the packed rows): " +
    quantized.map((s) => `${shape(s)} ${number(s.result?.quantize?.msEach, 3)} ms`).join(", ") +
    (wideMs ? `; a token of ${QUANTIZED_MODEL} quantizes ${vectors} vectors (${layers} of them ${hidden} wide), ${number(vectors * wideMs, 2)} ms or more` : "") : "";
  return [`${G.matvec_intro}${reads ? `. In parentheses, the share of what a loop that only reads a buffer reads, ${number(reads)} GB/s below` : ""}.`,
    ...(gpu.lost ? [G.matvec_lost] : []), "",
    `| shader | ${bandwidths.map(shape).join(" | ")} |`, `|---|${bandwidths.map(() => "---:|").join("")}`,
    ...(shaders.length
      ? shaders.map((row) => `| ${row.shader}${wrong(row) ? " (WRONG in the check)" : ""} | ${bandwidths.map((s) => cell(s, row.shader)).join(" | ")} |`)
      : [`| (none) | ${bandwidths.map((s) => tableCell(unmeasured(s.error))).join(" | ")} |`]),
    `| CPU matmul_q8, one thread (not the page's forward) | ${bandwidths.map((s) => (s.result?.cpu ? `${number(s.result.cpu.GBps)} GB/s` : "")).join(" | ")} |`,
    ...(quantizing ? ["", quantizing] : []),
    "", `**Fastest on the GPU** (of the shaders the check found right): ${bandwidths.map(fastest).filter(Boolean).join("; ") || "nothing measured"}`];
}

export function tokenTable(steps: Step<TokenFound>[], baseline: Baseline, gpu: Ratios & { check?: Verdicts } = {}): string[] {
  if (!steps.length) return [];
  const cpu = baseline.token, none = noRatios(gpu);
  const lines = [cpu ? `The CPU (an estimate): each model's weights at the CPU section's fastest, ${number(cpu.GBps)} GB/s with ${threadsOf(cpu)}. ${G.token_intro_tail}`
    : `The CPU: not measured (${baseline.why}).`, ...(none && cpu ? [`GPU ÷ CPU: ${none}.`] : []), "", ...G.token_header];
  for (const s of steps) {
    const t: Partial<TokenFound> = s.result ?? {}, name = s.name.replace(/^a token of /, "");
    if (s.error || t.error) { lines.push(`| ${name} | | | ${tableCell(unmeasured(s.error ?? t.error))} | | | |`); continue; }
    const cpuTok = cpu && t.GB !== undefined && Number.isFinite(t.GB) && t.GB > 0 ? cpu.GBps / t.GB : undefined;
    const wrong = tokenWrong(t, gpu.check);
    const ratio = none || wrong || cpuTok === undefined || t.tokPerSecond === undefined ? "" : times(t.tokPerSecond / cpuTok);
    lines.push(`| ${name}${wrong ? " (WRONG in the check)" : ""} | ${number(t.GB, 2)} | ${t.dispatches} | ${number(t.msPerToken)} | ${number(t.tokPerSecond)} | ${cpuTok === undefined ? "" : number(cpuTok)} | ${ratio} |`);
  }
  return lines;
}

export function layerTable(step: Step<LayerFound> | undefined, check: Verdicts | undefined, ceilings: GpuCeilings | undefined, gpu: Ratios = {}): string[] {
  if (!step) return [];
  if (step.error || !step.result) return [`**A layer of a token**: ${tableCell(unmeasured(step.error))}`];
  const r = step.result, none = noRatios(gpu);
  const reads = !gpu.lost && ceilings && !ceilings.fallback && !ceilings.global?.unsteady ? ceilings.global?.GBps : undefined;
  const wrong = (row: LayerRow) => Boolean(check && check[row.check] && !check[row.check].ok);
  const usable = (row: LayerRow | undefined): row is LayerRow & { msPerLayer: number } =>
    Boolean(row && typeof row.msPerLayer === "number" && Number.isFinite(row.msPerLayer) && row.msPerLayer > 0 && !row.unsteady && !wrong(row));
  const faster = (row: LayerRow) => {
    if (none || !row.fused || !usable(row)) return "";
    const separate = r.rows.find((one) => !one.fused && one.subgroups === row.subgroups && one.base === row.base);
    return usable(separate) ? times(separate.msPerLayer / row.msPerLayer) : "";
  };
  const GBps = (row: LayerRow) => (typeof row.GBps === "number" && Number.isFinite(row.GBps) ? `${row.GBps < 1 ? row.GBps.toPrecision(2) : number(row.GBps)}${reads ? ` (${number((100 * row.GBps) / reads)}%)` : ""}` : "");
  const cs = formatPipelineCompile(r.compileStats);
  return [`**A layer of a token** (${r.model}'s width, at position ${r.pos}, ${number(r.GB * 1000, 1)} MB of weights)${G.layer_desc}${reads ? `; in parentheses, the share of what a loop that only reads a buffer reads, ${number(reads)} GB/s below` : ""}.`,
    ...(none ? [`Faster than the separate steps: ${none}.`] : []), ...(gpu.lost ? ["No share of the buffer's reads: the device was lost."] : []), "",
    `| a layer | dispatches | GPU ms | GB/s | its ${r.layers} layers, ms | faster than the separate steps |`, "|---|---:|---:|---:|---:|---:|",
    ...r.rows.map((row) => (row.none ? `| ${tableCell(row.form)} | ${tableCell(`not here: ${row.none}`)} | | | | |`
      : row.error ? `| ${tableCell(row.form)} | ${tableCell(`failed: ${row.error}`)} | | | | |`
      : `| ${tableCell(row.form)}${wrong(row) ? " (WRONG in the check)" : ""} | ${row.dispatches} | ${row.unsteady ? "unsteady: " : ""}${number(row.msPerLayer, 2)} | ${GBps(row)} | ${row.msPerLayer !== undefined ? number(row.msPerLayer * r.layers) : ""} | ${faster(row)} |`)),
    ...(r.variants?.rows.length ? [
      "", `**Architecture dispatch overhead** (T295, on ${tableCell(r.variants.form)}${G.variants_desc}`, "",
      `| architecture | dispatches | GPU ms | vs Llama | its ${r.layers} layers, ms |`, "|---|---:|---:|---:|---:|",
      ...r.variants.rows.map((row: LayerVariantRow) => (row.error ? `| ${tableCell(row.variant)} | ${tableCell(`failed: ${row.error}`)} | | | |`
        : `| ${tableCell(row.variant)} | ${row.dispatches}${row.added ? ` (+${row.added})` : ""} | ${row.unsteady ? "unsteady: " : ""}${number(row.msPerLayer, 2)} | ${row.deltaMs !== undefined && Number.isFinite(row.deltaMs) ? `${row.deltaMs >= 0 ? "+" : ""}${number(row.deltaMs, 2)} ms` : ""} | ${row.msPerLayer !== undefined ? number(row.msPerLayer * r.layers) : ""} |`)),
    ] : []),
    ...(cs ? ["", `**Pipeline compile** (T951.2.3): ${cs}`] : [])];
}

export function formatPipelineCompile(stats: PipelineCompileStats | undefined): string | null {
  if (!stats || !Number.isFinite(stats.compileMs) || stats.compileMs < 0 || !Number.isFinite(stats.pipelineCount) || stats.pipelineCount < 0) return null;
  const count = Math.round(stats.pipelineCount);
  const perPipe = count > 0 ? `, ${number(stats.compileMs / count, 1)} ms/pipeline` : "";
  const hits = typeof stats.layoutHits === "number" && Number.isFinite(stats.layoutHits) ? stats.layoutHits : undefined;
  const misses = typeof stats.layoutMisses === "number" && Number.isFinite(stats.layoutMisses) ? stats.layoutMisses : undefined;
  const totalLayouts = hits !== undefined && misses !== undefined ? hits + misses : 0;
  return `${number(stats.compileMs, 1)} ms (${count} pipeline${count === 1 ? "" : "s"}${perPipe}${totalLayouts > 0 ? `, layout cache ${hits}/${totalLayouts}` : ""})`;
}

export { tokenWrong, fastestMatVec };
