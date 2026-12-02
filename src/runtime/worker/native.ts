// worker/native.ts (T806.2): worker bridge to src/runtime/native-core.ts for pure-TS ZIP inspection
// (fflate), deterministic token sampling, and native generation loop execution independent of Pyodide.
// A module of worker.ts; it takes its neighbours' names by static imports, and a bundler links them (T367.3).

import type * as NativeCore from "../native-core.ts";
import type { GenerationStep, SampleParams } from "../native-core.ts";
import type { Sampled } from "../contracts/messages.ts";
import { told } from "../failure.ts";

let nativeCoreModule: Promise<typeof NativeCore> | undefined;

function loadNativeCore(): Promise<typeof NativeCore> {
  nativeCoreModule ??= import("../native-core.ts");
  return nativeCoreModule;
}

/** Map worker sampling options to native-core SampleParams. */
export function normalizeNativeSampleParams(options: Sampled = {}): SampleParams {
  return {
    temperature: options.temperature ?? 0,
    topP: options.topp ?? 1,
    topK: options.top_k ?? 0,
    repetitionPenalty: options.repetition_penalty ?? 1,
    ...(options.seed !== undefined ? { seed: options.seed } : {}),
  };
}

/** Extract all entries from a ZIP archive natively via fflate (no Pyodide required). */
export async function extractArchiveFiles(archiveBytes: Uint8Array): Promise<Record<string, Uint8Array>> {
  const mod = await loadNativeCore();
  return mod.extractZipArchive(archiveBytes);
}

/** Inspect a ZIP archive natively via fflate and return sorted entry paths, or undefined if unreadable. */
export async function inspectZipArchive(archiveBytes: Uint8Array): Promise<string[] | undefined> {
  if (archiveBytes.byteLength < 4) return undefined;
  try {
    const entries = await extractArchiveFiles(archiveBytes);
    return Object.keys(entries).sort();
  } catch (error) {
    console.warn(`native: zip archive unreadable (${told(error)})`);
    return undefined;
  }
}

/** Sample the next token natively in TypeScript via native-core.ts. */
export async function sampleTokenNative(
  logits: Float32Array,
  recentTokens: readonly number[],
  params: SampleParams,
  rand?: () => number,
): Promise<number> {
  const mod = await loadNativeCore();
  return mod.sampleNextToken(logits, recentTokens, params, rand);
}

/** Run a pure-TS token generation loop via native-core.ts. */
export async function generateTokensNative(
  promptTokens: readonly number[],
  maxNewTokens: number,
  stopTokens: ReadonlySet<number>,
  forward: (token: number, pos: number) => Float32Array,
  params: SampleParams,
): Promise<GenerationStep[]> {
  const mod = await loadNativeCore();
  return mod.runGenerationLoop(promptTokens, maxNewTokens, stopTokens, forward, params);
}
