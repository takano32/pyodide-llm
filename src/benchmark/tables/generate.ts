// GPU generated tokens & sampling table (T151, T191, T3157.2.1).
import spec from "../generated/tables_spec.json" with { type: "json" };
import { number, times, noRatios, tableCell, unmeasured } from "./cells.ts";
import type { Ratios, Step } from "./cells.ts";
import type { GenerateFound, SamplingAlone, SamplingTimed, Verdicts } from "../../runtime/contracts/benchmark.ts";

const G = spec.copy.generate;

export function generateTable(step: Step<GenerateFound> | undefined, check: Verdicts | undefined, gpu: Ratios = {}): string[] {
  if (!step) return [];
  if (step.error || !step.result) return [`**Tokens generated on the GPU**: ${tableCell(unmeasured(step.error))}`];
  const r = step.result, none = noRatios(gpu);
  const wrong = ["sampling", "tokens on the GPU"].some((key) => check?.[key] && !check[key].ok);
  const chunksWrong = check?.["sampling in chunks"] && !check["sampling in chunks"].ok;
  const derived = !none && !wrong;
  const one = r.rows.find((row) => row.perSubmission === 1);
  const fixed = (_row: GenerateFound["rows"][number], ms: number | undefined) => (derived && typeof ms === "number" && Number.isFinite(ms) ? (ms < 0 ? "under the noise" : number(ms, 2)) : "");
  const s: Partial<GenerateFound["settings"]> = r.settings ?? {};
  return [`**Tokens generated on the GPU** (${tableCell(r.model)}: ${r.layers} layers, a vocabulary of ${r.vocab}, ${number(r.GB, 2)} GB of weights a token; ` +
    `a token is ${r.dispatches} dispatches: its row of the embedding, the layers as ${r.layer ? `the layer table's "${tableCell(r.layer)}"` : "T150's fused"}, the classifier, and the sampling on the GPU in one workgroup (T151), ` +
    `penalty ${s.penalty}, temperature ${s.temperature}, top-p ${s.topp}). The same ${r.tokens} tokens each way, the ways in turn; ${G.work_desc}` +
    `${r.chunkDispatches ? ` (${r.chunkDispatches} dispatches a token)` : ""}, the ways and the samplers in turn (T191).` +
    `${wrong ? " The check found the sampling on the GPU WRONG." : ""}${chunksWrong ? " The check found the sampling in chunks WRONG." : ""}`,
    ...(none ? [`Besides its tokens and faster: ${none}.`] : []), "",
    ...G.header,
    ...r.rows.map((row) => `| ${row.perSubmission === 1 ? "1, each read back as it comes" : `${row.perSubmission}, read back once`}${wrong ? " (WRONG in the check)" : ""} | ` +
      `${number(row.msPerToken, 2)} | ${Number.isFinite(row.chunks) ? `${number(row.chunks, 2)}${chunksWrong ? " (WRONG in the check)" : ""}` : ""} | ` +
      `${fixed(row, row.fixedMs)} | ${fixed(row, row.fixedMs !== undefined ? row.fixedMs / row.perSubmission : undefined)} | ` +
      `${derived && row !== one && one ? times(one.msPerToken / row.msPerToken) : ""} |`),
    "", `A token's work: ${r.work ? `${r.work.unsteady ? "unsteady: " : ""}${number(r.work.ms, 2)} ms` : "not measured here"}` +
    `${r.chunkWork ? ` (with the sampling in chunks ${r.chunkWork.unsteady ? "unsteady: " : ""}${number(r.chunkWork.ms, 2)} ms)` : ""}; ` +
    `the sampling alone (made-up logits of ${r.sampling?.vocab ?? "Llama 3's"} tokens, the same settings but no penalty: ` +
    `it would change them in place, sampling after sampling): ${r.sampling ? samplingCell(r.sampling) : "not measured here"}` +
    `${r.sampling?.flat ? `; on flat logits, ${samplingCell(r.sampling.flat)}` : ""}.`];
}

const samplingTime = (s: SamplingTimed) => (s.error ? `failed: ${tableCell(s.error)}` : `${s.unsteady ? "unsteady: " : ""}${number(s.msEach, 3)} ms`);
const samplingCell = (s: SamplingAlone) => `${s.chunks ? "one workgroup " : ""}${samplingTime(s)}` +
  `${Number.isFinite(s.over) ? ` (${s.over} tokens over the floor)` : ""}` +
  `${s.chunks ? `, in chunks ${samplingTime(s.chunks)}` : ""}` +
  `${s.chunks?.pick ? ` (of it the last stage, one workgroup's nucleus and draw: ${samplingTime(s.chunks.pick)})` : ""}`;
