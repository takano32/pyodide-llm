// "Next-gen kernels" section table and summary (T895.1, T3157.2.1).
import spec from "../generated/tables_spec.json" with { type: "json" };
import { number, tableCell } from "./cells.ts";
import type { Result } from "./sections.ts";
import type { Answer, NextgenFound, NextgenRow } from "../../runtime/contracts/benchmark.ts";

const COPY = spec.copy.nextgen;

function gpuCell(row: NextgenRow): { ms: string; tok: string; gflops: string; ratio: string } {
  if (typeof row.gpuMs === "number" && row.gpuMs > 0) {
    return { ms: number(row.gpuMs, 2), tok: number(row.gpuTokPerSec, 1), gflops: number(row.gpuGflops, 2), ratio: typeof row.speedup === "number" && row.speedup > 0 ? `${number(row.speedup, 2)}×` : "" };
  }
  const reason = row.gpuError ? `failed: ${tableCell(row.gpuError)}` : row.gpuNone ? tableCell(row.gpuNone) : "none";
  return { ms: reason, tok: "", gflops: "", ratio: "" };
}

export function nextgenResult(answer: Answer<NextgenFound>): Result<"nextgen"> {
  if (answer.error) return { status: "error", markdown: answer.error };
  const found = answer.result;
  if (!found) return { status: "error", markdown: COPY.no_result };
  const head = found.adapter ? `**Adapter**: ${tableCell(found.adapter)}${found.fallback ? " (fallback)" : ""}` : found.webgpu ? "**Adapter**: WebGPU" : COPY.cpu_only;
  const rows = found.rows.map((row) => {
    const cpuMs = typeof row.cpuMs === "number" ? number(row.cpuMs, 2) : row.cpuError ? `failed: ${tableCell(row.cpuError)}` : "none";
    const cpuTok = typeof row.cpuTokPerSec === "number" ? number(row.cpuTokPerSec, 1) : "";
    const cpuGflops = typeof row.cpuGflops === "number" ? number(row.cpuGflops, 2) : "";
    const gpu = gpuCell(row);
    return `| ${tableCell(row.label)} | ${tableCell(row.shape)} | ${cpuMs} | ${cpuTok} | ${cpuGflops} | ${gpu.ms} | ${gpu.tok} | ${gpu.gflops} | ${gpu.ratio} |`;
  });
  return { status: "ok", data: found, markdown: [head, "", ...COPY.header, ...rows].join("\n") };
}

export function nextgenSummary(found: NextgenFound): string[] {
  const parts = found.rows.map((row) => {
    const cpu = typeof row.cpuTokPerSec === "number" ? `${number(row.cpuTokPerSec, 1)} tok/s CPU` : "CPU n/a";
    const gpu = typeof row.gpuTokPerSec === "number" ? `${number(row.gpuTokPerSec, 1)} tok/s GPU` : row.gpuNone ?? "no GPU";
    return `${row.kernel} (${cpu}, ${gpu})`;
  });
  return [`Next-gen kernels: ${parts.join("; ")}`];
}
