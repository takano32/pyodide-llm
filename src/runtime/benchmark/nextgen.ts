// The section "Next-gen kernels" (T895.1, split in T1436): CPU vs WebGPU micro-benchmarks for MXFP4,
// Ergo Sparse MoE, Sparse Attention, and ViT (patch embed + bidirectional attention).
// Runs in its own worker (and can also be invoked directly in tests with a mock GPU).
import { errorMessage, errorName } from "../failure.ts";
import type { Answer, Failed, NextgenFound, NextgenRow, Staged, ToNextgen } from "../contracts/benchmark.ts";
import { DEFAULT_GPU_TIMEOUT_MS, normalizeRounds, openGpu } from "./nextgen-format.ts";
import type { GpuHandle } from "./nextgen-format.ts";
import {
  benchErgoMoe,
  benchMxfp4,
  benchSparseAttention,
  benchVitEncoder,
} from "./nextgen-cases.ts";
import type { NextgenCaseContext } from "./nextgen-cases.ts";

const CASES: ReadonlyArray<{
  stage: string;
  run: (ctx: NextgenCaseContext) => Promise<NextgenRow>;
}> = [
  { stage: "MXFP4 matvec", run: benchMxfp4 },
  { stage: "Ergo Sparse MoE", run: benchErgoMoe },
  { stage: "Sparse Attention", run: benchSparseAttention },
  { stage: "ViT encoder", run: benchVitEncoder },
];

export async function runNextgenBenchmarks(opts: {
  gpu?: GPU;
  rounds?: number;
  now?: () => number;
  onStage?: (stage: Staged) => void;
  timeoutMs?: number;
} = {}): Promise<NextgenFound> {
  const rounds = normalizeRounds(opts.rounds);
  const timeoutMs = opts.timeoutMs ?? DEFAULT_GPU_TIMEOUT_MS;
  const now = opts.now ?? (() => performance.now());
  const gpuApi = opts.gpu ?? (typeof navigator !== "undefined" ? navigator.gpu : undefined);
  const totalStages = 1 + CASES.length;
  const stage = (name: string, at: number, of: number) => opts.onStage?.({ stage: name, at, of });

  stage("WebGPU adapter", 1, totalStages);
  let handle: GpuHandle | undefined;
  let gpuNoneReason: string | undefined;
  try {
    const opened = await openGpu(gpuApi, timeoutMs);
    handle = opened.handle;
    gpuNoneReason = opened.none;
  } catch (error) {
    gpuNoneReason = errorMessage(error);
  }

  const ctx: NextgenCaseContext = { handle, gpuNoneReason, rounds, now, timeoutMs };
  const rows: NextgenRow[] = [];

  try {
    for (let i = 0; i < CASES.length; i++) {
      stage(CASES[i].stage, i + 2, totalStages);
      rows.push(await CASES[i].run(ctx));
    }

    return {
      webgpu: Boolean(handle),
      adapter: handle?.adapterName,
      fallback: handle?.fallback ?? null,
      rows,
    };
  } finally {
    handle?.device.destroy();
  }
}

if (typeof self !== "undefined") {
  self.onmessage = async ({ data }: MessageEvent<ToNextgen>) => {
    try {
      const result = await runNextgenBenchmarks({
        rounds: data.rounds,
        onStage: (staged) => postMessage(staged satisfies Staged),
      });
      postMessage({ step: data.step, result } satisfies Answer<NextgenFound>);
    } catch (error) {
      postMessage({
        step: data.step,
        error: `${errorName(error)}: ${errorMessage(error)}`,
      } satisfies Failed);
    }
  };
}
