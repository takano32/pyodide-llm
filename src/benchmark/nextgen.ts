// The section "Next-gen kernels" (T895.1): asks src/runtime/benchmark/nextgen.ts and formats its table.
import { nextgenResult } from "../bench.ts";
import type { Result } from "../bench.ts";
import { ask, worker } from "./section.ts";

export async function nextgen(): Promise<Result<"nextgen">> {
  const w = worker("benchmark/nextgen.js");
  try {
    return nextgenResult(await ask(w, { step: "nextgen" }));
  } finally {
    w.terminate();
  }
}
