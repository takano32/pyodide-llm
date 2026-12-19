// GPU NaN and infinities table & summary (T263, T3157.2.1: NAN_READINGS and copy from tables_spec.json).
import spec from "../generated/tables_spec.json" with { type: "json" };
import { tableCell, unmeasured } from "./cells.ts";
import type { Step } from "./cells.ts";
import type { NanFound, NanGot } from "../../runtime/contracts/benchmark.ts";

const NAN = spec.nan;
export const NAN_READINGS: Record<string, { wants: string[]; relied?: string }> = NAN.readings;

const shown = (value: number) => String(Number(value.toPrecision(6))).replace(/^-/, "−");

export function nanClass(kind: NanGot["kind"], word: number): string {
  if (kind === "flag") return word === 1 ? "yes" : word === 0 ? "no" : `0x${(word >>> 0).toString(16)}`;
  if (kind === "half") {
    const exponent = (word >> 10) & 31, fraction = word & 1023, negative = (word & 0x8000) !== 0;
    if (exponent === 31) return fraction ? "NaN" : negative ? "−Inf" : "+Inf";
    const value = (exponent ? (1 + fraction / 1024) * 2 ** (exponent - 15) : (fraction / 1024) * 2 ** -14) * (negative ? -1 : 1);
    return shown(value);
  }
  const magnitude = (word & 0x7fffffff) >>> 0;
  if (magnitude > 0x7f800000) return "NaN";
  if (magnitude === 0x7f800000) return word >>> 31 ? "−Inf" : "+Inf";
  return shown(new Float32Array(new Uint32Array([word >>> 0]).buffer)[0]);
}

type NanRead = { got: NanGot; made?: string; stored?: string; carries: boolean; wants: string[]; relied?: string };
const readOf = (got: NanGot): NanRead => {
  const { wants = [], relied } = NAN_READINGS[got.name] ?? {};
  if (got.got === undefined) return { got, carries: false, wants, relied };
  const made = nanClass(got.kind, got.got), stored = got.stored === undefined ? undefined : nanClass("float", got.stored);
  return { got, made, stored: stored === made ? undefined : stored, carries: wants.includes(made) && (stored === undefined || wants.includes(stored)), wants, relied };
};

export function nanBroken(found: NanFound | undefined): string[] {
  return (found?.cases ?? []).map(readOf).filter((read) => read.made !== undefined && read.relied && !read.carries)
    .map((read) => `${read.got.name} (${read.got.kind === "flag" ? "answered" : "made"} ${read.made}${read.stored ? `, stored ${read.stored}` : ""})`);
}

export function nanTable(s: Step<NanFound> | undefined): string[] {
  if (!s?.result) return [NAN.head, "", unmeasured(s?.error)];
  const lines = [NAN.head, "", ...NAN.header];
  const failed = new Map<string, string[]>();
  for (const { name, error } of s.result.cases) if (error) failed.set(error, [...(failed.get(error) ?? []), name]);
  for (const read of s.result.cases.map(readOf)) {
    const { got, made, stored, carries, wants, relied } = read;
    const shared = got.error !== undefined && (failed.get(got.error)?.length ?? 0) > 1;
    const cell = got.none ?? (got.error ? (shared ? "not run (below)" : `failed: ${got.error}`) : `${made}${stored ? ` (stored as ${stored})` : ""}`);
    const mark = made === undefined ? (relied ?? "") : relied ? (carries ? relied : `failed: ${relied} does not hold here`) : carries ? NAN.mark_none_ieee : NAN.mark_none;
    lines.push(`| ${tableCell(got.name)} | ${wants.join(" or ")} | ${tableCell(cell)} | ${tableCell(mark)} |`);
  }
  for (const [error, names] of failed) if (names.length > 1)
    lines.push("", `The ${names.length} cases from ${names[0]} to ${names.at(-1)} failed: ${tableCell(error)}`);
  return lines;
}

export function nanSummary(s: Step<NanFound> | undefined): string | undefined {
  const res = s?.result;
  const reads = (res?.cases ?? []).map(readOf).filter((read) => read.made !== undefined);
  if (!res || !reads.length) {
    const error = s?.error ?? res?.cases.find((one) => one.error)?.error;
    return error === undefined ? undefined : `GPU, NaN and infinities: not run (${tableCell(error)})`;
  }
  const relied = reads.filter((read) => read.relied), broken = nanBroken(res);
  if (!broken.length) return undefined;
  const others = reads.filter((read) => !read.relied);
  return `GPU, NaN and infinities: ${relied.length - broken.length} of the ${relied.length} cases the engine stands on carried, failed: ${broken.join(", ")}; ` +
    `of the ${others.length} others, ${others.filter((read) => read.carries).length} made what IEEE 754 makes`;
}
