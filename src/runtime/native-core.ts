// src/runtime/native-core.ts (T794.2): Pure TypeScript ZIP extraction (via fflate),
// deterministic token sampler, and generation loop controller independent of Pyodide.
import { unzipSync, zipSync } from "fflate";

export function extractZipArchive(archiveBytes: Uint8Array): Record<string, Uint8Array> {
  return unzipSync(archiveBytes);
}

export function createZipArchive(files: Record<string, Uint8Array>): Uint8Array {
  return zipSync(files, { level: 6 });
}

export type SampleParams = {
  temperature: number;
  topP: number;
  topK: number;
  repetitionPenalty: number;
  seed?: number;
};

export function createPrng(seed: number): () => number {
  let state = (seed >>> 0) || 0x9e3779b9;
  return () => {
    state ^= state << 13;
    state ^= state >>> 17;
    state ^= state << 5;
    return (state >>> 0) / 0x100000000;
  };
}

export function sampleNextToken(
  logits: Float32Array,
  recentTokens: readonly number[],
  params: SampleParams,
  rand: () => number = Math.random,
): number {
  const n = logits.length;
  if (n === 0) return 0;

  // Apply repetition penalty on a working copy when needed
  const scores = new Float32Array(logits);
  if (params.repetitionPenalty > 1.0 && recentTokens.length > 0) {
    const seen = new Set(recentTokens);
    for (const id of seen) {
      if (id >= 0 && id < n) {
        scores[id] = scores[id] > 0 ? scores[id] / params.repetitionPenalty : scores[id] * params.repetitionPenalty;
      }
    }
  }

  // Greedy argmax when temperature <= 0
  if (params.temperature <= 0) {
    let bestIdx = 0;
    let bestVal = scores[0];
    for (let i = 1; i < n; i++) {
      if (scores[i] > bestVal) {
        bestVal = scores[i];
        bestIdx = i;
      }
    }
    return bestIdx;
  }

  const invTemp = 1 / params.temperature;
  let maxScore = -Infinity;
  for (let i = 0; i < n; i++) {
    const s = scores[i] * invTemp;
    scores[i] = s;
    if (s > maxScore) maxScore = s;
  }

  const probs: { id: number; p: number }[] = [];
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const p = Math.exp(scores[i] - maxScore);
    sum += p;
    probs.push({ id: i, p });
  }
  for (const item of probs) item.p /= sum;
  probs.sort((a, b) => b.p - a.p);

  const k = params.topK > 0 ? Math.min(params.topK, probs.length) : probs.length;
  const topList = probs.slice(0, k);

  let cumulative = 0;
  let cutoff = topList.length;
  if (params.topP > 0 && params.topP < 1) {
    for (let i = 0; i < topList.length; i++) {
      cumulative += topList[i].p;
      if (cumulative >= params.topP) {
        cutoff = i + 1;
        break;
      }
    }
  }
  const nucleus = topList.slice(0, cutoff);
  let nucleusSum = 0;
  for (const item of nucleus) nucleusSum += item.p;

  const target = rand() * nucleusSum;
  let acc = 0;
  for (const item of nucleus) {
    acc += item.p;
    if (target <= acc) return item.id;
  }
  return nucleus[nucleus.length - 1].id;
}

export type GenerationStep = {
  token: number;
  step: number;
  done: boolean;
};

export function runGenerationLoop(
  promptTokens: readonly number[],
  maxNewTokens: number,
  stopTokens: ReadonlySet<number>,
  forward: (token: number, pos: number) => Float32Array,
  params: SampleParams,
): GenerationStep[] {
  const rand = params.seed !== undefined ? createPrng(params.seed) : Math.random;
  const generated: GenerationStep[] = [];
  const history = [...promptTokens];

  let logits: Float32Array = new Float32Array(0);
  for (let i = 0; i < promptTokens.length; i++) {
    logits = forward(promptTokens[i], i);
  }
  let pos = promptTokens.length;

  for (let step = 0; step < maxNewTokens; step++) {
    const next = sampleNextToken(logits, history, params, rand);
    const done = stopTokens.has(next);
    generated.push({ token: next, step, done });
    if (done) break;
    history.push(next);
    logits = forward(next, pos);
    pos += 1;
  }
  return generated;
}

