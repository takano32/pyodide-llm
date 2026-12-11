// src/page/heard.ts (T468.1 / T1327): what the page reads of a report of the model's worker before anything is done with it:
// whether it is of the load going on (a late report of a load that another choice of model cancelled is passed over:
// the reports of a load carry its number, contracts/messages.ts), whether it ends a piece of the worker's work
// (T172: a load ends with ready, the benchmark with bench, the page's path with paths, a text with done, any of them
// with error), and T1327 domain-grouped worker event dispatching with unhandled-message detection.
// Pure: Node imports this file as it is (tests/contracts/page-parts-check.ts).
import type { FromWorker } from "../runtime/contracts/messages.ts";

const ENDS: readonly FromWorker["type"][] = ["ready", "bench", "paths", "done", "error"];

/** Whether a report is of the load going on, the page's loads-th (or of no load: the worker's own words) */
export const ofThisLoad = (data: FromWorker, loads: number) => data.load === undefined || data.load === loads;
/** Whether a report ends a piece of the worker's work: the page may ask for the next */
export const endsWork = (data: FromWorker) => ENDS.includes(data.type);

/** T1327: Logical domain of each worker-to-page message type. */
export type WorkerMessageDomain = "lifecycle" | "hardware" | "generation" | "benchmark";

/** T1327: Exhaustive compile-time map from every FromWorker["type"] to its handler domain. */
export const WORKER_MESSAGE_DOMAINS: Record<FromWorker["type"], WorkerMessageDomain> = {
  status: "lifecycle",
  progress: "lifecycle",
  ready: "lifecycle",
  updated: "lifecycle",
  error: "lifecycle",
  gpu: "hardware",
  "gpu-alone": "hardware",
  threads: "hardware",
  "threads-compared": "hardware",
  token: "generation",
  chunk: "generation",
  withdrawn: "generation",
  cut: "generation",
  done: "generation",
  bench: "benchmark",
  paths: "benchmark",
};

export type WorkerReports = { [Report in FromWorker as Report["type"]]: Report };
export type DomainHandlers<Keys extends keyof WorkerReports> = { [K in Keys]: (data: WorkerReports[K]) => "away" | void };
export type WorkerHearing = DomainHandlers<keyof WorkerReports>;

export type DomainDispatchers = {
  lifecycle: DomainHandlers<"status" | "progress" | "ready" | "updated" | "error">;
  hardware: DomainHandlers<"gpu" | "gpu-alone" | "threads" | "threads-compared">;
  generation: DomainHandlers<"token" | "chunk" | "withdrawn" | "cut" | "done">;
  benchmark: DomainHandlers<"bench" | "paths">;
};

/** T1327: Compose domain-grouped worker event handlers into a single exhaustive handler table. */
export function composeWorkerHandlers(domains: DomainDispatchers): WorkerHearing {
  return {
    ...domains.lifecycle,
    ...domains.hardware,
    ...domains.generation,
    ...domains.benchmark,
  };
}

/**
 * T1327: Dispatch a worker message through the domain-composed handler table.
 * Detects and reports unknown/unhandled message types at runtime instead of throwing TypeError.
 */
export function dispatchWorkerMessage(
  hearing: WorkerHearing,
  data: FromWorker,
  onUnhandled?: (type: string, payload: unknown) => void,
): "away" | "unhandled" | void {
  const type = data?.type;
  if (typeof type !== "string" || !Object.prototype.hasOwnProperty.call(hearing, type)) {
    onUnhandled?.(String(type), data);
    return "unhandled";
  }
  const invoke = <K extends keyof WorkerReports>(key: K, payload: WorkerReports[K]) => hearing[key](payload);
  return invoke(type, data);
}
