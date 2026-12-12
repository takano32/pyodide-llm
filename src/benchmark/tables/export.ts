// Benchmark JSON export schema (T895.2): includes nextgen metrics, deviceKey, and WebGPU adapter info for T876.
import { evaluateThermalDrift } from "./rounds.ts";
import type { Environment, ThermalDriftMetric } from "./rounds.ts";
import type { Results } from "./sections.ts";
import type { Measured } from "./whole.ts";
import type { GpuAbout, NextgenFound, PipelineCompileStats } from "../../runtime/contracts/benchmark.ts";

export type BenchmarkExport = {
  schemaVersion: 1;
  exportedAt: string;
  deviceKey: string;
  environment: Environment;
  adapter: Partial<GpuAbout> | null;
  measured?: Measured;
  pipelineCompile: PipelineCompileStats | null;
  thermalDrift: ThermalDriftMetric | null;
  nextgen: NextgenFound | null;
  results: Results;
};

function slug(text: string): string {
  return text
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 48);
}

/** Build a stable, human-readable device key from WebGPU adapter and browser environment. */
export function deviceKeyOf(environment: Environment, adapter?: Partial<GpuAbout> | null): string {
  const gpuPart = adapter?.adapter ? slug(adapter.adapter) : "";
  const ua = environment.userAgent ?? "";
  const osPart = /iphone|ipad/i.test(ua)
    ? "ios"
    : /android/i.test(ua)
      ? "android"
      : /cros/i.test(ua)
        ? "chromeos"
        : /mac os x|macintosh/i.test(ua)
          ? "macos"
          : /windows/i.test(ua)
            ? "windows"
            : /linux/i.test(ua)
              ? "linux"
              : "unknown-os";
  const browserPart = /edg\//i.test(ua)
    ? "edge"
    : /chrome\//i.test(ua)
      ? "chrome"
      : /firefox\//i.test(ua)
        ? "firefox"
        : /safari\//i.test(ua)
          ? "safari"
          : "browser";
  const coresPart = typeof environment.threads === "number" ? `${environment.threads}c` : "";
  const memPart = typeof environment.memory === "number" ? `${environment.memory}gb` : "";
  return [osPart, browserPart, gpuPart || "cpu", coresPart, memPart].filter(Boolean).join("-");
}

/** Build the structured JSON export payload for /benchmark/ (T895.2, T876). */
export function benchmarkJsonOf({
  results,
  measured,
  environment,
  exportedAt = new Date().toISOString(),
}: {
  results: Results;
  measured?: Measured;
  environment: Environment;
  exportedAt?: string;
}): BenchmarkExport {
  const gpuAdapter = results.gpu?.data?.found.info?.result;
  const nextgenData = results.nextgen?.data ?? null;
  const adapter: Partial<GpuAbout> | null = gpuAdapter
    ? gpuAdapter
    : nextgenData?.adapter
      ? { adapter: nextgenData.adapter, fallback: nextgenData.fallback ?? null }
      : null;
  return {
    schemaVersion: 1,
    exportedAt,
    deviceKey: deviceKeyOf(environment, adapter),
    environment,
    adapter,
    ...(measured ? { measured } : {}),
    pipelineCompile: results.gpu?.data?.found.layer?.result?.compileStats ?? null,
    thermalDrift: measured?.rows
      ? evaluateThermalDrift(
          measured.rows
            .filter((row): row is Extract<typeof row, { speed: number }> => "speed" in row && typeof row.speed === "number")
            .map((row) => row.speed),
        )
      : null,
    nextgen: nextgenData,
    results,
  };
}
