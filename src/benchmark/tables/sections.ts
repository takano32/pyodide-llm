// /benchmark/ section names, types, titles, and state labels (T3157.2.1: sourced from tables_spec.json).
import spec from "../generated/tables_spec.json" with { type: "json" };
import type { Step } from "./cells.ts";
import type { MemoryData } from "../../benchmark/page-memory.ts";
import type { Bandwidth, BenchGpuResults, CpuFound, CpuRow, DeviceFound, LineFound, NextgenFound, StorageRun, TokenFound } from "../../runtime/contracts/benchmark.ts";
import type { PathsFound } from "./path.ts";
import type { BenchRow } from "../../runtime/contracts/messages.ts";

export type CpuMeasured = Extract<CpuFound, { rows: CpuRow[] }>;
export type Bridge = { error?: string; microseconds?: number };
type Once = Exclude<keyof BenchGpuResults, "bandwidth" | "token" | "bridge">;
export type GpuSkipped = { reason: string; steps: string[] };
export type GpuFound = { [Key in Once]?: Step<BenchGpuResults[Key]> } & { bandwidth: Step<Bandwidth>[]; token: Step<TokenFound>[]; skipped?: GpuSkipped };

export const SECTIONS = ["device", "cpu", "model", "gpu", "nextgen", "storage", "line", "memory"] as const;
export type Name = typeof SECTIONS[number];
export type SectionData = {
  device: DeviceFound; cpu: CpuMeasured; model: { rows: BenchRow[]; paths: PathsFound };
  gpu: { found: GpuFound; bridge: Bridge; lost: string | undefined }; nextgen: NextgenFound; storage: StorageRun; line: LineFound; memory: MemoryData;
};
export type Result<Section extends Name = Name> = { status: "ok" | "none" | "wrong" | "error"; markdown: string; data?: SectionData[Section]; said?: string[] };
export type Results = { [Section in Name]?: Result<Section> };

export const STATE = spec.states;
export const TITLES: Record<Name, string> = spec.titles;
