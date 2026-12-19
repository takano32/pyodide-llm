// "Storage" (T137) and "Line" (T118) section tables (T3157.2.1: static headers/labels from tables_spec.json).
import spec from "../generated/tables_spec.json" with { type: "json" };
import { number as fixed, tableCell, unmeasured } from "./cells.ts";
import type { Result } from "./sections.ts";
import type { Answer, LineFetched, LineFound, LinePaced, StorageInfo, StorageRun } from "../../runtime/contracts/benchmark.ts";

const COPY = spec.copy.storage;
export const DOWNLOAD_MBPS = spec.constants.download_mbps;

export function storageNone(info: Answer<StorageInfo>): Result<"storage"> | undefined {
  if (info.error) return { status: "error", markdown: info.error };
  if (!info.result?.syncHandle) return { status: "none", markdown: COPY.no_opfs };
  return undefined;
}

export function storageResult(answer: Answer<StorageRun>): Result<"storage"> {
  if (answer.error && /^NotSupportedError\b.*\(while opening the file \(createSyncAccessHandle\)\)/.test(answer.error)) {
    return { status: "none", markdown: `${COPY.no_opfs}: it refuses to open a file so (${answer.error})` };
  }
  if (answer.error) return { status: "error", markdown: answer.error };
  const r = answer.result;
  if (!r) return { status: "none", markdown: "" };
  const mb = (r.mib * 2 ** 20) / 1e6;
  const row = (name: string, t: number, flush?: number) => `| ${name} | ${fixed(t, 2)} | ${flush === undefined ? "" : fixed(flush, 2)} | ${fixed(mb / t, 0)} | ${fixed(mb / t / DOWNLOAD_MBPS, 0)}× |`;
  return { status: r.read.wrong ? "wrong" : "ok", data: r, markdown: [
    `${r.mib} MiB in ${r.pieces} pieces of 8 MiB; opening a file ${fixed(r.openSeconds * 1000)} ms; a second handle on it: ${r.secondHandle}; opened again after close: ${r.reopen}`, "",
    `| writes | s | of it flushing, s | MB/s | × a download of ${DOWNLOAD_MBPS} MB/s |`, "|---|---:|---:|---:|---:|",
    row(COPY.write_rows[0], r.sequential.seconds, r.sequential.flushSeconds),
    row(COPY.write_rows[1], r.scattered.seconds, r.scattered.flushSeconds),
    row(COPY.write_rows[2], r.scatteredFlushEach.seconds, r.scatteredFlushEach.flushSeconds),
    row(`read back in order${r.read.wrong ? ` (${r.read.wrong} pieces WRONG)` : ", every piece right"}`, r.read.seconds),
  ].join("\n") };
}

export function lineResult(answer: Answer<LineFound>): Result<"line"> {
  if (answer.error) return { status: "error", markdown: answer.error };
  const r = answer.result;
  if (!r) return { status: "none", markdown: "" };
  const fetched = (name: string, f: LineFetched | null) => f?.error ? `| ${name} | ${tableCell(unmeasured(f.error))} | | |`
    : !f ? `| ${name} | — | — | — |` : `| ${name} | ${fixed((f.bytes ?? 0) / 1e6)} MB | ${fixed(f.firstByteMs, 0)} ms | ${fixed(f.MBps)} MB/s |`;
  const lines = [...COPY.line_header, fetched(COPY.site_label, r.site), fetched(COPY.hf_label, r.hf)];
  if (r.paced.length) {
    lines.push("", ...COPY.paced_header,
      ...r.paced.map((p: LinePaced) => ("slower" in p && p.slower ? `| ${p.rate} MB/s | the line is slower | |` : "error" in p && p.error ? `| ${p.rate} MB/s | ${tableCell(unmeasured(p.error))} | |`
        : "MBps" in p && p.MBps !== undefined ? `| ${p.rate} MB/s | ${fixed(p.MBps, 2)} MB/s | ${Math.abs(p.MBps - p.rate) <= 0.1 * p.rate ? "yes" : "no"} |` : "")));
  }
  return { status: r.site?.error && r.hf?.error ? "error" : "ok", data: r, markdown: lines.join("\n") };
}
