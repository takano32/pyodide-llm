// The benchmark of T45: what this browser does with this model, as a table someone can paste into an issue.
// A plain module, so that Node can import it and test it (the page and tests/bench/bench.ts both use it).

// T353: this file is the window: every name it exported as one file, from the modules of bench/, a section each: rounds.js
// (the rounds and their table), report.js (the issue's body and link, the short report, reading reports back), warnings.js
// (what came out wrong, at the report's head), cpu.js, gpu.js, layersteps.js and generate.js (the CPU's and the GPU's
// tables; T270: ternary.js, the GPU's ternary weights; T263: nan.js, the GPU's NaN and infinities), path.js (the page's own path), model.js and memory.js (T301: the model's and the page memory's sections), summary.js (a line a section) and cells.js (what the tables share).
export { threadsOf, times, timesFaster, noRatios, tableCell, cellsOf, unmeasured } from "./benchmark/tables/cells.ts";
export { ROUNDS, FULL_ROUNDS, MEMORY_UNSAID, DRIFT_LINE, SEVERE_DRIFT_LINE, roundsHere, environmentOf, benchMarkdown, roundsTable, drift, evaluateThermalDrift } from "./benchmark/tables/rounds.ts";
export type { ThermalDriftMetric } from "./benchmark/tables/rounds.ts";
export { threadCounts, quickThreadCounts, cpuTable, kernelsTable, cpuResult, CPU_SPEED_KEY, USAGE_KEY, USAGE_DECAY, usedAfter, cpuBaseline, cpuSpeed } from "./benchmark/tables/cpu.ts";
export type { CpuMeasured, Baseline } from "./benchmark/tables/cpu.ts";
export { warnings, warningsBlock } from "./benchmark/tables/warnings.ts";
export { REPOSITORY, QUESTIONS, reportBody, REPORT_LIMIT, TOO_LONG, PASTE, reportTooLong, reportUrl, loginUrl,
  shortReport, parseReport, reportsTable } from "./benchmark/tables/report.ts";
export { layerCheckNumbers, checkVerdict, matVecTable, tokenTable, layerTable } from "./benchmark/tables/gpu.ts";
export { layerStepsTable } from "./benchmark/tables/layersteps.ts";
export { generateTable } from "./benchmark/tables/generate.ts";
export { ternaryTable, ternaryForms } from "./benchmark/tables/ternary.ts";
export { NAN_READINGS, nanClass, nanBroken, nanTable, nanSummary } from "./benchmark/tables/nan.ts";
export { threadsKey, threadsHow, threadsLine, PATH_PROMPTS, PATH_WRITES, gpuSkipped, pathTable, pathWarnings } from "./benchmark/tables/path.ts";
export { deviceSummary, cpuSummary, gpuSummary, storageSummary, lineSummary } from "./benchmark/tables/summary.ts";
export { SECTIONS, STATE, TITLES } from "./benchmark/tables/sections.ts";
export type { Name, Result, Results, SectionData } from "./benchmark/tables/sections.ts";
export { deviceResult } from "./benchmark/tables/device.ts";
export { modelResult } from "./benchmark/tables/model.ts";
export { memoryResult, memorySummary } from "./benchmark/tables/memory.ts";
export { DOWNLOAD_MBPS, storageNone, storageResult, lineResult } from "./benchmark/tables/storage.ts";
export { overheadMarkdown, ceilingsMarkdown, promptMarkdown } from "./benchmark/tables/prompt.ts";
export { BRIDGE_ROUNDS, MOBILE_GUARD_MAX_BUFFER_BYTES, gpuMobileGuardReason, gpuSkippedSteps, gpuPlan, gpuKept, gpuNone, gpuResult, gpuMarkdown } from "./benchmark/tables/gpusection.ts";
export type { Bridge, GpuFound, GpuMode, GpuPlanOptions, GpuSkipped, GpuStepKey } from "./benchmark/tables/gpusection.ts";
export type { Step } from "./benchmark/tables/cells.ts";
export { reportOf } from "./benchmark/tables/whole.ts";
export type { Measured, Whole } from "./benchmark/tables/whole.ts";
export { nextgenResult, nextgenSummary } from "./benchmark/tables/nextgen.ts";
export { deviceKeyOf, benchmarkJsonOf } from "./benchmark/tables/export.ts";
export type { BenchmarkExport } from "./benchmark/tables/export.ts";
export { escapeMarkdownCell, formatMetricValue, formatBenchmarkMarkdownTable, rowsFromBenchmarkExport, copyBenchmarkMarkdownTable } from "./benchmark/tables/markdown-table.ts";
export type { BenchmarkMarkdownRow, BenchmarkMarkdownTableOptions, ClipboardCopyResult, ClipboardWriter } from "./benchmark/tables/markdown-table.ts";
