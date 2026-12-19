// Shared /benchmark/ table formatting helpers (T3157.2.1).
import spec from "../generated/tables_spec.json" with { type: "json" };

const COPY = spec.copy.cells;
export type Step<Result> = { name: string; result?: Result; error?: string };
export type Ratios = { fallback?: boolean | null; lost?: string };

const number = (value: unknown, digits = 1): string => (typeof value === "number" && Number.isFinite(value) ? value.toFixed(digits) : "?");
const yes = (value: boolean | undefined): string => (value ? "yes" : "none");

export const threadsOf = ({ threads, isolated }: { threads: number; isolated: boolean }) =>
  `${threads} software thread${threads === 1 ? "" : "s"}${isolated ? "" : " (not cross-origin isolated)"}`;

export function times(value: number): string {
  if (!Number.isFinite(value) || value <= 0) return "";
  return `${value >= 100 ? value.toFixed(0) : value >= 1 ? value.toFixed(1) : value.toPrecision(2)}×`;
}

export const timesFaster = (cpuMs: number | undefined, gpuMs: number | undefined): string =>
  (typeof cpuMs === "number" && typeof gpuMs === "number" && Number.isFinite(cpuMs) && Number.isFinite(gpuMs) && cpuMs > 0 && gpuMs > 0 ? times(cpuMs / gpuMs) : "");

export function noRatios({ fallback, lost }: Ratios = {}): string | undefined {
  if (lost) return COPY.lost_no_ratios;
  if (fallback) return COPY.fallback_no_ratios;
  return undefined;
}

export const tableCell = (text: unknown): string => String(text).replace(/\|/g, "\\|").replace(/\s*\n\s*/g, " ");
export const cellsOf = (row: string): string[] => row.split(/(?<!\\)\|/).slice(1, -1).map((cell) => cell.trim().replace(/\\\|/g, "|"));
export const unmeasured = (error: string | undefined): string => (error ? `failed: ${error}` : "not measured");

export { number, yes };
