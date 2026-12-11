// The section "Next-gen kernels" (T895.1, T1437): asks src/runtime/benchmark/nextgen.ts and formats its table.
import { nextgenResult } from "../bench.ts";
import type { Result } from "../bench.ts";
import { quickMode } from "./dom.ts";
import { ask, worker } from "./section.ts";

export const QUICK_NEXTGEN_ROUNDS = 2;

export async function nextgen(): Promise<Result<"nextgen">> {
  const w = worker("benchmark/nextgen.js");
  try {
    const message = quickMode() ? { step: "nextgen" as const, rounds: QUICK_NEXTGEN_ROUNDS } : { step: "nextgen" as const };
    return nextgenResult(await ask(w, message));
  } finally {
    w.terminate();
  }
}
