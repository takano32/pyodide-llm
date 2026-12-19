// GPU layer step breakdown and attention-by-length tables (T202, T208, T224, T3157.2.1).
import spec from "../generated/tables_spec.json" with { type: "json" };
import { number, times, noRatios, tableCell, unmeasured } from "./cells.ts";
import type { Ratios, Step } from "./cells.ts";
import type { AttentionLengths, AttentionRow, GpuCeilings, LayerStepsFound, StepsForm, Timing, Verdicts } from "../../runtime/contracts/benchmark.ts";

const L = spec.copy.layersteps;
const stepMs = (one: Timing | undefined): number | undefined => (one && !one.error && typeof one.ms === "number" && Number.isFinite(one.ms) && one.ms > 0 ? one.ms : undefined);
const less = (a: number | undefined, b: number | undefined) => (a === undefined || b === undefined ? undefined : a - b);

function layerSplit(r: LayerStepsFound, form: StepsForm) {
  const byName = new Map(r.steps.map((one) => [one.step, one]));
  const sum = (kinds: (string | undefined)[]) => (form.steps ?? []).filter(({ step }) => kinds.includes(byName.get(step)?.kind))
    .reduce((total: number | undefined, { step, count }) => {
      const ms = stepMs(byName.get(step));
      return total === undefined || ms === undefined ? undefined : total + count * ms;
    }, 0);
  const aloneRows = r.steps.filter((one) => one.kind === "alone");
  const alone = aloneRows.length && aloneRows.every((one) => stepMs(one) !== undefined) ? aloneRows.reduce((total, one) => total + (one.ms ?? 0), 0) : undefined;
  const layer = stepMs(form), steps = sum(["matrix", "attention", "small"]);
  return { layer, steps, matrices: sum(["matrix"]), attention: sum(["attention"]), small: sum(["small"]), alone, chain: less(layer, steps) };
}

export function layerStepsTable(step: Step<LayerStepsFound> | undefined, check: Verdicts | undefined, ceilings: GpuCeilings | undefined, gpu: Ratios = {}): string[] {
  if (!step) return [];
  if (step.error || !step.result) return [`${L.title}: ${tableCell(unmeasured(step.error))}`];
  const r = step.result, none = noRatios(gpu);
  const reads = !gpu.lost && ceilings && !ceilings.fallback && !ceilings.global?.unsteady ? ceilings.global?.GBps : undefined;
  const wrong = (form: StepsForm) => Boolean(check && check[form.check] && !check[form.check].ok);
  const microseconds = (one: Timing | undefined) => {
    if (one?.error) return `failed: ${tableCell(one.error)}`;
    const ms = stepMs(one);
    return `${one?.unsteady ? "unsteady: " : ""}${ms === undefined ? "?" : number(1000 * ms, 1)}`;
  };
  const floor = r.steps.find((one) => one.kind === "floor"), forms = r.forms.filter((form) => !form.error);
  const GBps = (took: number | undefined) => (took === undefined ? "?" : `${number(r.GB / (took / 1000))} GB/s${reads ? `, ${number((100 * r.GB) / (took / 1000) / reads)}% of the buffer's reads (${number(reads)} GB/s)` : ""}`);
  const named = forms.map((form) => `"${tableCell(form.form)}"`).join(" and ");
  const which = r.chosen?.by === "layer"
    ? `the layer a token would run here: the fastest fused layer of the table above that the check found right, "${tableCell(r.chosen.fastest)}", as the engine chooses it (T152)` +
      `${forms.length > 1 ? `, and beside it the same with its norms ${forms.find((form) => form.form !== r.chosen.fastest)?.normApart ? "apart" : "folded in"}` : ""}`
    : `the layers a token would run here by the packed int8 dot alone (${r.chosen?.why ? `${tableCell(r.chosen.why)}: ` : ""}` +
      `${r.dp4a ? "ONNX Runtime's DP4A, the packed int8 dot is here" : "llama.cpp's matrix × vector, no packed int8 dot here"})`;
  const lines = [`${L.title} (T202, T208; ${r.model}'s width at position ${r.pos}, ${number(r.GB * 1000, 1)} MB of weights a layer, ${which}${named ? `: ${named}` : ""}). ${L.method_desc}` +
    `The layer reads its copies of the weights in turn, a matrix alone or a step with a matrix the ranges of its size of all of them in turn${r.spares ? ` and of ${r.spares} spare matrices of random weights` : ""}` +
    `${Number.isFinite(r.cycleMB) ? ` (none read again before ${number(r.cycleMB, 0)} MB of other weights` : " (none read again soon"}: not from the GPU's caches). ${L.chain_desc}` +
    (r.caches && r.caches.count > 1
      ? `The attention alone reads ${r.caches.count} copies of the cache (the keys and values of the positions up to this one) in turn, ${number(r.caches.MB, 0)} MB, so not from the GPU's caches, as a token's layers each read their own; ` +
        "in the whole layer it reads one cache, with a copy of the layer's weights read between two reads of it, as in the layer table."
      : L.one_cache),
  ...(none ? [`Read nothing from these times: ${none.replace(/^none:? /, "")}.`] : []), "",
  `| step | µs each | ${forms.map((form) => `in "${tableCell(form.form)}"${wrong(form) ? " (WRONG in the check)" : ""}, µs a layer`).join(" | ")} |`,
  `|---|---:|${forms.map(() => "---:|").join("")}`,
  ...r.steps.map((one) => `| ${tableCell(one.step)} | ${microseconds(one)} | ${forms.map((form) => {
    const count = (form.steps ?? []).find((s) => s.step === one.step)?.count, ms = stepMs(one);
    return count ? `${count} × = ${ms === undefined ? "?" : number(1000 * count * ms, 1)}` : "";
  }).join(" | ")} |`), ""];
  for (const form of r.forms) {
    if (form.error) { lines.push(`- "${tableCell(form.form)}": failed: ${tableCell(form.error)}`); continue; }
    const { layer, steps, matrices, attention, small, alone: aloneMs, chain } = layerSplit(r, form);
    const signed = (value: number | undefined) => (value === undefined ? "?" : `${value < 0 ? "−" : ""}${number(Math.abs(value), 2)}`);
    lines.push(`- "${tableCell(form.form)}"${wrong(form) ? " (WRONG in the check)" : ""}, ${form.dispatches} dispatches: the layer ${form.unsteady ? "(unsteady) " : ""}${signed(layer)} ms. ` +
      `Its steps one by one ${signed(steps)} ms (the matrices with what they write ${signed(matrices)}, the attention ${signed(attention)}, the norms and quantizing ${signed(small)}); ` +
      `the layer less them, what the chain costs beyond each step alone: ${signed(chain)} ms. ` +
      `The matrices alone ${signed(aloneMs)} ms (${GBps(aloneMs)}); the layer less them, ${signed(less(layer, aloneMs))} ms, is ` +
      `what fusing adds to the matrices ${signed(less(matrices, aloneMs))} + the attention ${signed(attention)} + the norms and quantizing ${signed(small)} + the chain ${signed(chain)}. ` +
      `A dispatch of one workgroup takes ${microseconds(floor)} µs: ${form.dispatches} of them ${stepMs(floor) === undefined || form.dispatches === undefined ? "?" : number(form.dispatches * (stepMs(floor) ?? 0), 2)} ms.`);
  }
  const bigSteps = (form: StepsForm) => (form.steps ?? []).filter(({ step }) => {
    const kind = r.steps.find((one) => one.step === step)?.kind;
    return kind === "matrix" || kind === "attention";
  }).map(({ step, count }) => `${step} ${count}`).sort().join("\n");
  if (forms.length === 2 && bigSteps(forms[0]) === bigSteps(forms[1])) {
    const [a, b] = forms.map((form) => { const s = layerSplit(r, form); return less(s.layer, s.small); });
    if (a !== undefined && b !== undefined) {
      lines.push("", `The two forms run the same matrices and attention and differ only in their norms and quantizing, so their layers less those should be the same: ${number(a, 2)} and ${number(b, 2)} ms, ${number(Math.abs(a - b), 2)} apart. That is about how far this run's times move: read the chain, and any part, only where it is larger.`);
    }
  }
  if (r.steps.some((one) => one.unsteady) || r.forms.some((form) => form.unsteady)) lines.push("", L.unsteady_note);
  const t = r.timestamps;
  if (t) {
    if (t.none || t.error) {
      const sourceNote = t.none && t.timingSource ? ` (timing source: ${tableCell(t.timingSource)})` : "";
      lines.push("", `${L.ts_head}: ${t.none ? "not here" : "failed"}: ${tableCell(t.none ?? t.error)}${sourceNote}.`);
    } else if (t.forms && t.layers) {
      const ms = (value: number) => (Number.isFinite(value) && value > 0 ? number(value, 2) : "?");
      const got = t.forms.map(({ form, ms: mean, span }) => {
        const above = stepMs(r.forms.find((one) => one.form === form));
        return `"${tableCell(form)}" ${ms(mean)} ms (first to last ${ms(span)}; above: ${above === undefined ? "?" : number(above, 2)})`;
      });
      lines.push("", `${L.ts_head}: ${got.join(", ")} a layer, each the median of ${t.rounds} submissions of ${t.layers} layers, each layer a compute pass that writes a timestamp as it begins and as it ends: ` +
        `the mean of the passes, and in parentheses from the first pass's beginning to the last one's end over the ${t.layers} layers. ${L.ts_chrome}` +
        `the mean of ${t.layers} by 6 µs or less where the passes start anywhere on that clock's steps, and first to last by ${number(65.5 / t.layers, 0)} µs or less whatever they do. ${L.ts_tail}` +
        (t.disjoint ? " (Some disjoint/overflow GPU timestamp samples were discarded.)" : ""));
    }
  }
  lines.push(...attentionLengthsLines(r.lengths, none, reads));
  return lines;
}

function attentionLengthsLines(lengths: AttentionLengths | undefined, none: string | undefined, reads: number | undefined): string[] {
  if (!lengths) return [];
  if (lengths.error || !lengths.rows || !lengths.positions) return ["", `${L.attn_head}: failed: ${tableCell(lengths.error ?? "no rows")}`];
  const rows = lengths.rows, positions = lengths.positions;
  const tiles = rows[lengths.base ?? 0], two = rows.filter((row) => row.tiles).length > 1;
  const cell = (one: Timing, i: number, row: AttentionRow) => {
    if (one?.none) return tableCell(`not here: ${one.none}`);
    const oneMs = one?.ms;
    if (one?.error || oneMs === undefined || !(Number.isFinite(oneMs) && oneMs > 0)) return `failed: ${tableCell(one?.error ?? "no time")}`;
    const base = tiles.times[i], baseMs = base?.ms;
    const steady = !one.unsteady && !base?.unsteady && baseMs !== undefined && Number.isFinite(baseMs) && baseMs > 0;
    const faster = row !== tiles && !row.tiles && !none && steady ? `${times(baseMs / oneMs)} the ${two ? "engine's " : ""}tiles` : "";
    const byteCount = lengths.bytes?.[i];
    const rate = byteCount !== undefined && byteCount > 0 && !one.unsteady ? byteCount / (oneMs / 1000) / 1e9 : undefined;
    const reading = rate === undefined ? "" : `${number(rate)} GB/s${reads ? `, ${number((100 * rate) / reads, 0)}% of the buffer's reads` : ""}`;
    const notes = [faster, reading].filter(Boolean).join("; ");
    return `${one.unsteady ? "unsteady: " : ""}${number(1000 * oneMs, 1)}${notes ? ` (${notes})` : ""}`;
  };
  return ["", `${L.attn_head}${L.attn_intro}(${number(lengths.MB, 0)} MB of them at the most: not from the GPU's caches, as a token's layers each read their own). ${L.attn_forms}` +
    (two ? L.attn_two : "") +
    (lengths.bytes ? `GB/s: the keys and values of the length read once over the time${reads ? `, and its share of what a loop that only reads a buffer reads (${number(reads)} GB/s)` : ""}${L.attn_rereads}` : "") +
    L.attn_tail,
  ...(none ? [`Faster than the tiles: ${none}.`] : []), "",
  `| attention | ${positions.map((p) => `${p} positions, µs`).join(" | ")} |`, `|---|${positions.map(() => "---:|").join("")}`,
  ...rows.map((row) => `| ${tableCell(row.attention)} | ${positions.map((_, i) => cell(row.times[i], i, row)).join(" | ")} |`)];
}

export { stepMs, less, layerSplit };
