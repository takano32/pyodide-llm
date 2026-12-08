// src/runtime/convert/native-converter.ts (T888.3.1): Pure-TS GGUF streaming converter orchestrator
// combining gguf-reader.ts and stream-writer.ts with OPFS tensor-boundary resume support, allowing
// supported GGUF conversions to run with zero Pyodide startup and falling back to Pyodide for unsupported formats.
import {
  type GgufMergedResult,
  type GgufShardInput,
  mergeGgufShards,
  parseSplitGgufNames,
} from "./gguf-reader.ts";
import {
  type CheckpointSinkLike,
  CheckpointWriter,
  type StreamBoundaryState,
  StreamCheckpointConverter,
  type StreamStepSpec,
} from "./stream-writer.ts";

const NATIVE_DTYPES = new Set(["int8", "int6", "float32", "float16", "ternary", "binary"]);

export type NativeConverterCandidate = {
  weights?: string | readonly string[];
  dtype?: string;
};

/** Return true if a Hugging Face weight spec is a GGUF (single or split shards) targeting a supported pure-TS dtype. */
export function canUseNativeTsConverter(candidate: NativeConverterCandidate): boolean {
  const { weights, dtype } = candidate;
  if (dtype !== undefined && !NATIVE_DTYPES.has(dtype)) return false;
  if (typeof weights === "string") {
    return weights.toLowerCase().endsWith(".gguf");
  }
  if (Array.isArray(weights) && weights.length > 0) {
    return weights.every((w) => typeof w === "string" && w.toLowerCase().endsWith(".gguf"));
  }
  return false;
}

/** Return the ordered shard list for a GGUF weight spec (single-element array for non-split GGUF). */
export function resolveGgufShardList(weights: string | readonly string[]): string[] {
  const split = parseSplitGgufNames(weights);
  if (split) return split;
  if (typeof weights === "string") return [weights];
  return [...weights];
}

export type StreamRangeFetcher = (
  shardName: string,
  start: number,
  end: number,
  signal?: AbortSignal,
) => AsyncIterable<Uint8Array> | Promise<Uint8Array>;

export type NativeGgufConvertPlan = {
  shards: readonly GgufShardInput[];
  header: readonly number[];
  steps: readonly StreamStepSpec[];
  sink: CheckpointSinkLike;
  resumeState?: StreamBoundaryState;
  onBoundary?: (state: StreamBoundaryState) => void;
  onProgress?: (done: number, total: number) => void;
  signal?: AbortSignal;
  pieceBytes?: number;
};

export type NativeGgufConvertOutcome = {
  backend: "native-ts";
  merged: GgufMergedResult;
  resumedFromStep: number;
  bytesStreamed: number;
  state: StreamBoundaryState;
};

async function* iterateRange(
  fetcher: StreamRangeFetcher,
  shardName: string,
  start: number,
  end: number,
  signal?: AbortSignal,
): AsyncGenerator<Uint8Array> {
  const res = fetcher(shardName, start, end, signal);
  if (res instanceof Promise) {
    yield await res;
    return;
  }
  for await (const chunk of res) {
    yield chunk;
  }
}

/**
 * Execute a pure-TS GGUF (single or split-shard) streaming conversion directly into a CheckpointSinkLike
 * (e.g. OPFS writable file / WASM memory), with verified tensor-boundary resume support.
 */
export async function convertGgufStreamNative(
  plan: NativeGgufConvertPlan,
  fetchRange: StreamRangeFetcher,
): Promise<NativeGgufConvertOutcome> {
  plan.signal?.throwIfAborted();
  const merged = mergeGgufShards(plan.shards);
  const writer = new CheckpointWriter(plan.header, plan.sink);
  const converter = new StreamCheckpointConverter(writer, plan.steps, {
    start: 0,
    pieceBytes: plan.pieceBytes,
  });

  let resumePos = 0;
  let resumedFromStep = 0;
  if (plan.resumeState && plan.resumeState.step > 0) {
    resumePos = converter.resume(plan.resumeState);
    resumedFromStep = plan.resumeState.step;
  }

  let lastStep = converter.state.step;
  let bytesStreamed = 0;
  const feedAndTrack = (chunk: Uint8Array) => {
    if (chunk.byteLength === 0) return;
    const { done, total } = converter.feed(chunk);
    bytesStreamed += chunk.byteLength;
    plan.onProgress?.(done, total);
    const cur = converter.state;
    if (cur.step !== lastStep) {
      lastStep = cur.step;
      plan.onBoundary?.(cur);
    }
  };

  // Virtual concatenated data stream: [0, ahead.length) followed by each shard's [start, end)
  let virtualPos = 0;
  if (merged.ahead.byteLength > 0) {
    const aheadEnd = merged.ahead.byteLength;
    if (resumePos < aheadEnd) {
      const sliceStart = Math.max(0, resumePos - virtualPos);
      feedAndTrack(merged.ahead.subarray(sliceStart));
    }
    virtualPos = aheadEnd;
  }

  for (const st of merged.streams) {
    const segLen = st.end - st.start;
    if (segLen <= 0) continue;
    const segEnd = virtualPos + segLen;
    if (resumePos >= segEnd) {
      virtualPos = segEnd;
      continue;
    }
    const skip = Math.max(0, resumePos - virtualPos);
    const fetchStart = st.start + skip;
    for await (const chunk of iterateRange(fetchRange, st.name, fetchStart, st.end, plan.signal)) {
      plan.signal?.throwIfAborted();
      feedAndTrack(chunk);
    }
    virtualPos = segEnd;
  }

  converter.finish();
  return {
    backend: "native-ts",
    merged,
    resumedFromStep,
    bytesStreamed,
    state: converter.state,
  };
}
