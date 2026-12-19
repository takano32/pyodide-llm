// Benchmark result sharing as a one-click Markdown summary table (T2395, T3157.2.1).
import spec from "../generated/tables_spec.json" with { type: "json" };
import { errorMessage } from "../../runtime/failure.ts";
import type { BenchmarkExport } from "./export.ts";

const MD = spec.copy.markdown_table;

export type BenchmarkMarkdownRow = {
  readonly section: string;
  readonly metric: string;
  readonly value: number | string | null | undefined;
  readonly unit?: string;
  readonly notes?: string;
};

export type BenchmarkMarkdownTableOptions = {
  readonly title?: string;
  readonly device?: string;
  readonly exportedAt?: string;
  readonly emptyLabel?: string;
  readonly missingValue?: string;
  readonly decimals?: number;
};

export type ClipboardWriter = { readonly writeText: (text: string) => Promise<void> };
export type ClipboardCopyResult =
  | { readonly ok: true; readonly method: "clipboard" }
  | { readonly ok: false; readonly method: "fallback"; readonly error: string };

export function escapeMarkdownCell(raw: string): string {
  return raw.replace(/\r?\n|\r/g, " ").replace(/\|/g, "\\|").trim();
}

export function formatMetricValue(
  value: number | string | null | undefined,
  options: { readonly unit?: string; readonly missingValue?: string; readonly decimals?: number } = {},
): string {
  const missing = options.missingValue ?? MD.missing_value, decimals = options.decimals ?? MD.decimals;
  if (value === null || value === undefined) return missing;
  let formatted: string;
  if (typeof value === "number") {
    if (!Number.isFinite(value)) return missing;
    formatted = Number.isInteger(value) ? String(value) : value.toFixed(decimals);
  } else {
    formatted = escapeMarkdownCell(value);
    if (formatted.length === 0) return missing;
  }
  const unit = options.unit ? escapeMarkdownCell(options.unit) : "";
  return unit ? `${formatted} ${unit}` : formatted;
}

export function formatBenchmarkMarkdownTable(rows: readonly BenchmarkMarkdownRow[], options: BenchmarkMarkdownTableOptions = {}): string {
  const missing = options.missingValue ?? MD.missing_value, emptyLabel = options.emptyLabel ?? MD.empty_label, decimals = options.decimals ?? MD.decimals;
  const lines: string[] = [];
  if (options.title) lines.push(`### ${escapeMarkdownCell(options.title)}`);
  const meta = [options.device && `Device: \`${escapeMarkdownCell(options.device)}\``, options.exportedAt && `Exported: ${escapeMarkdownCell(options.exportedAt)}`].filter(Boolean);
  if (meta.length > 0) lines.push(meta.join(" · "));
  if (lines.length > 0) lines.push("");
  lines.push(...MD.header);
  if (rows.length === 0) {
    const m = escapeMarkdownCell(missing);
    lines.push(`| ${m} | ${m} | ${escapeMarkdownCell(emptyLabel)} | ${m} |`);
    return lines.join("\n");
  }
  for (const row of rows) {
    const section = escapeMarkdownCell(row.section) || missing;
    const metric = escapeMarkdownCell(row.metric) || missing;
    const value = formatMetricValue(row.value, { unit: row.unit, missingValue: missing, decimals });
    const notes = row.notes ? escapeMarkdownCell(row.notes) || missing : missing;
    lines.push(`| ${section} | ${metric} | ${value} | ${notes} |`);
  }
  return lines.join("\n");
}

export function rowsFromBenchmarkExport(exported: BenchmarkExport): BenchmarkMarkdownRow[] {
  const rows: BenchmarkMarkdownRow[] = [];
  if (exported.adapter?.adapter) {
    rows.push({ section: "GPU", metric: "Adapter", value: exported.adapter.adapter, notes: exported.adapter.fallback ? "fallback adapter" : "hardware" });
  }
  if (exported.measured?.rows?.length) {
    const speeds = exported.measured.rows
      .filter((r): r is Extract<typeof r, { speed: number }> => "speed" in r && typeof r.speed === "number" && Number.isFinite(r.speed))
      .map((r) => r.speed);
    if (speeds.length > 0) {
      rows.push({ section: "Model", metric: exported.measured.name || "Decode speed", value: speeds.reduce((s, v) => s + v, 0) / speeds.length, unit: "tok/s", notes: `${speeds.length} rounds` });
    }
  }
  const cpuRows = exported.results.cpu?.data?.rows;
  if (cpuRows?.length) {
    let bestGbs: number | undefined, bestThreads = 0;
    for (const r of cpuRows) {
      if (typeof r.GBps === "number" && Number.isFinite(r.GBps) && (bestGbs === undefined || r.GBps > bestGbs)) { bestGbs = r.GBps; bestThreads = r.threads; }
    }
    if (bestGbs !== undefined) rows.push({ section: "CPU", metric: "Peak bandwidth", value: bestGbs, unit: "GB/s", notes: `${bestThreads} threads` });
  }
  for (const step of exported.results.gpu?.data?.found.token ?? []) {
    const gpuToken = step.result;
    if (gpuToken && typeof gpuToken.tokPerSecond === "number" && Number.isFinite(gpuToken.tokPerSecond)) {
      rows.push({ section: "GPU", metric: gpuToken.model, value: gpuToken.tokPerSecond, unit: "tok/s", notes: typeof gpuToken.GBps === "number" && Number.isFinite(gpuToken.GBps) ? `${gpuToken.GBps.toFixed(1)} GB/s` : undefined });
    }
  }
  if (exported.pipelineCompile && Number.isFinite(exported.pipelineCompile.compileMs)) {
    rows.push({ section: "GPU", metric: "Pipeline compile", value: exported.pipelineCompile.compileMs, unit: "ms", notes: `${exported.pipelineCompile.pipelineCount} pipelines` });
  }
  if (exported.thermalDrift && Number.isFinite(exported.thermalDrift.ratio)) {
    rows.push({ section: "Thermal", metric: "Speed retention", value: exported.thermalDrift.ratio * 100, unit: "%", notes: exported.thermalDrift.severity });
  }
  const storageData = exported.results.storage?.data;
  if (storageData && "read" in storageData && storageData.read && Number.isFinite(storageData.read.seconds) && storageData.read.seconds > 0) {
    rows.push({ section: "Storage", metric: "OPFS read", value: storageData.mib / storageData.read.seconds, unit: "MiB/s", notes: storageData.read.wrong === 0 ? "verified" : `${storageData.read.wrong} mismatches` });
  }
  return rows;
}

export async function copyBenchmarkMarkdownTable(
  markdown: string,
  deps: { readonly clipboard?: ClipboardWriter | null; readonly onFallback?: () => void } = {},
): Promise<ClipboardCopyResult> {
  const writer = deps.clipboard;
  if (!writer || typeof writer.writeText !== "function") {
    deps.onFallback?.();
    return { ok: false, method: "fallback", error: "Clipboard API unavailable" };
  }
  try {
    await writer.writeText(markdown);
    return { ok: true, method: "clipboard" };
  } catch (error) {
    deps.onFallback?.();
    return { ok: false, method: "fallback", error: errorMessage(error) };
  }
}
