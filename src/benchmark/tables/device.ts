// "This browser" section table (T3157.2.1: headers/labels from tables_spec.json).
import spec from "../generated/tables_spec.json" with { type: "json" };
import { yes } from "./cells.ts";
import type { Result } from "./sections.ts";
import type { Answer, DeviceFound } from "../../runtime/contracts/benchmark.ts";

const { header, rows: LABELS } = spec.copy.device;

export function deviceResult(answer: Answer<DeviceFound>): Result<"device"> {
  if (answer.error || !answer.result) return { status: "error", markdown: answer.error ?? "no result" };
  const r = answer.result;
  const gb = (bytes: number | undefined) => (typeof bytes === "number" ? `${(bytes / 1e9).toFixed(1)} GB` : "?");
  const values = [
    r.cores ?? "?", r.memoryGB === null ? "not told" : `${r.memoryGB} GB or more`, yes(r.simd), yes(r.relaxedSimd),
    yes(r.memory64), yes(r.crossOriginIsolated && r.sharedMemory), yes(r.webgpu), yes(r.opfs && r.syncHandle),
    `${gb(r.usage)} used of ${gb(r.quota)}`,
  ];
  return { status: "ok", data: r, markdown: [...header, ...LABELS.map((label, i) => `| ${label} | ${values[i]} |`)].join("\n") };
}
