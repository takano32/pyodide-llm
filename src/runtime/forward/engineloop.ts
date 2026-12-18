// forward/engineloop.ts (T709): token-by-token and batched forward loop & matmul dispatch for engine.ts.

import type { Kernels } from "../jobs.ts";
import type { Product, Room } from "./kinds.ts";
import { computeResidualGatesCpu, gatedResidualReadCpu, gatedResidualWriteCpu } from "./gated-residual.ts";
import { ergoPerDimResidualAddCpu } from "./ergo.ts";
import type { keyValueCache } from "./cache.ts";
import type { GatedResidual } from "../contracts/form.ts";
import type { ForwardExtensions } from "./engine-types.ts";
import type { CheckpointNgramPle } from "./ngram-ple.ts";

type Held = NonNullable<Product[0]>;
type KeyValueCache = ReturnType<typeof keyValueCache>;

export type HyperConnectionsInput = {
  streams: number;
  rank: number;
  hcNormed: number;
  hcDown: number;
  hcGate: number;
  attnNorm: number;
  attnDownInject: Held | null;
  attnUp: Held | null;
  ffnNorm: number;
  ffnDownInject: Held | null;
  ffnUp: Held | null;
  outputNorm: number;
  outputDown: Held | null;
  outputUp: Held | null;
};

export type EngineLoopInput = {
  room: Room;
  views: () => void;
  k: Kernels;
  phase: (jobs: number[][]) => void;
  cache: KeyValueCache;
  dim: number;
  D: number;
  S: number;
  layers: number;
  promptLayers: number;
  vocab: number;
  eps: number;
  parallel: boolean;
  rotated: number;
  signs: Record<number, number> | null;
  positions: number;
  embedRow: (token: number, out: number) => void;
  norm: (out: number, input: number, w: number, b: number) => void;
  steps: ((count: number, pos0: number) => void)[];
  ffn: (l: number, count: number) => void;
  perLayered: { inputs: (tokens: number[], count: number) => void; layer: (l: number, count: number) => void } | null;
  keeping: { clear?: () => void }[];
  unroundedFirst: boolean;
  direct: boolean;
  x: number;
  xb: number;
  xb2: number;
  before: number;
  xq: number;
  xs: number;
  xr: number;
  logits: number;
  wcls: Held | null;
  attW: number;
  attB: number;
  attPost: number;
  ffnPost?: number;
  bo: number;
  ffnW: number;
  ffnB: number;
  finalW: number;
  finalB: number;
  layerScale: number;
  softcap: number;
  logitScale?: number;
  channels: number[];
  columns: number;
  picked: number;
  ownKinds: boolean;
  notHere: () => Error;
  gatedResidual?: GatedResidual | null;
  residualStreams?: number;
  hyperConnections?: HyperConnectionsInput | null;
  checkpointPle?: CheckpointNgramPle | null;
  extensions?: ForwardExtensions;
};

export function createEngineLoop(p: EngineLoopInput) {
  const {
    room, views, k, phase, cache, dim, D, S, layers, promptLayers, vocab, eps, parallel,
    rotated, signs, positions, embedRow, norm, steps, ffn, perLayered, keeping, unroundedFirst, direct,
    x, xb, xb2, before, xq, xs, xr, logits, wcls, attW, attB, attPost, ffnPost = 0, bo, ffnW, ffnB, finalW, finalB,
    layerScale, softcap, logitScale = 1, channels, columns, picked, ownKinds, notHere, gatedResidual, residualStreams = 0, hyperConnections = null, checkpointPle = null, extensions,
  } = p;

  let unrounding = false;
  let stateAt = -1;
  let onCpuWrite: ((pos0: number) => void) | null = null;
  const tokenHistory: number[] = [];

  const jobOf = (m: Held, out: number, outStride: number, input: number, l: number, count: number) => {
    const [w, s, c, last = 0] = m.layer(l);
    if (unrounding && m.unrounded !== undefined) return [m.unrounded, out, input, 0, w, s, 0, m.n, 0, m.rows, count, outStride, S, 0];
    if (m.job === undefined) throw new Error("missing kernel job");
    return m.ready ? [m.job, out, xq, xs, w, s, c, m.n, last, m.rows, count, outStride, S, S] : [m.job, out, input, 0, w, 0, 0, m.n, 0, m.rows, count, outStride, S, 0];
  };
  const readyOf = (m: Held) => (unrounding && m.unrounded !== undefined ? null : m.ready ?? null);

  function matmulsByKind(input: number, count: number, list: Product[]) {
    const helds = list.map(([m, out, outStride, l]): [Held, number, number, number] => { if (!m) throw new Error("missing matrix"); return m.layers ? [m.layers[l], out, outStride, 0] : [m, out, outStride, l]; });
    const { n } = helds[0][0];
    if (rotated) {
      if (signs) for (let t = 0; t < count; t++) k.rotate(xr + t * S, input + t * S, signs[n], n, rotated);
      input = xr;
    }
    const readied = helds.map(([m]) => readyOf(m));
    readied.forEach((ready, first) => {
      if (readied.indexOf(ready) !== first) return;
      if (ready) for (let t = 0; t < count; t++) ready(xq + t * S, xs + t * S, input + t * S, n);
      phase(helds.filter((_, i) => readied[i] === ready).map(([m, out, outStride, l]) => jobOf(m, out, outStride, input, l, count)));
    });
  }

  function matmulsAlike(input: number, count: number, list: Product[]) {
    const first = list[0][0];
    if (!first) throw new Error("missing first matrix");
    const { n } = first, ready = readyOf(first);
    if (rotated) {
      if (signs) for (let t = 0; t < count; t++) k.rotate(xr + t * S, input + t * S, signs[n], n, rotated);
      input = xr;
    }
    if (ready) for (let t = 0; t < count; t++) ready(xq + t * S, xs + t * S, input + t * S, n);
    phase(list.map(([m, out, outStride, l]) => { if (!m) throw new Error("missing matrix"); return jobOf(m, out, outStride, input, l, count); }));
  }

  function embed(tokens: number[], pos0: number, rows = x, stride = S) {
    for (let t = 0; t < tokens.length; t++) {
      embedRow(tokens[t], rows + t * stride);
      if (positions) k.add(rows + t * stride, positions + (pos0 + t) * D, dim);
      if (rotated && signs) k.unrotate(rows + t * stride, rows + t * stride, signs[dim], dim, rotated);
    }
  }

  function follow(pos: number) {
    if (pos === 0) {
      for (const part of keeping) part.clear?.();
    } else if (pos !== stateAt) {
      throw new Error(`This model keeps a state from token to token: position ${stateAt < 0 ? 0 : stateAt} comes next ` +
        `(or 0, to begin again), not ${pos}.`);
    }
    stateAt = -1;
  }

  const doMatmuls = ownKinds ? matmulsByKind : matmulsAlike;

  function runHcMix(
    F: Float32Array,
    hc: HyperConnectionsInput,
    count: number,
    layerIdx: number,
    normAddr: number,
    downMatrix: Held | null,
    upMatrix: Held | null,
    outBase: number,
    outStride: number,
    injectOut: Float32Array | null,
  ) {
    const streams = hc.streams;
    const rank = hc.rank;
    const hcDim = streams * dim;
    const invS = 1 / streams;
    const normLayerOff = layerIdx >= 0 ? layerIdx * hcDim * 4 : 0;
    const matLayer = layerIdx >= 0 ? layerIdx : 0;
    for (let t = 0; t < count; t++) {
      for (let s = 0; s < streams; s++) {
        k.rms_norm(
          hc.hcNormed + t * S + s * D,
          residualStreams + t * S + s * D,
          normAddr + normLayerOff + s * D,
          dim,
          eps,
        );
      }
    }
    doMatmuls(hc.hcNormed, count, [[downMatrix, hc.hcDown, S, matLayer]]);
    for (let t = 0; t < count; t++) {
      const downOff = (hc.hcDown + t * S) / 4;
      for (let r = 0; r < rank; r++) {
        const v = F[downOff + r] * invS;
        F[downOff + r] = v / (1 + Math.exp(-v));
      }
      if (injectOut) {
        for (let s = 0; s < streams; s++) {
          const v = F[downOff + rank + s] * invS;
          const clamped = v < -80 ? -80 : v > 80 ? 80 : v;
          injectOut[t * streams + s] = 2 / (1 + Math.exp(-clamped));
        }
      }
    }
    doMatmuls(hc.hcDown, count, [[upMatrix, hc.hcGate, S, matLayer]]);
    for (let t = 0; t < count; t++) {
      const normOff = (hc.hcNormed + t * S) / 4;
      const gateOff = (hc.hcGate + t * S) / 4;
      const outOff = (outBase + t * outStride) / 4;
      for (let d = 0; d < dim; d++) {
        let acc = 0;
        for (let s = 0; s < streams; s++) {
          const idx = s * dim + d;
          const gv = F[gateOff + idx];
          const gc = gv < -80 ? -80 : gv > 80 ? 80 : gv;
          const g = 1 / (1 + Math.exp(-gc));
          acc += g * F[normOff + idx];
        }
        F[outOff + d] = acc * invS;
      }
    }
  }

  function runHcCombine(F: Float32Array, hc: HyperConnectionsInput, count: number, subOutBase: number, inject: Float32Array) {
    const streams = hc.streams;
    for (let t = 0; t < count; t++) {
      const sOff = (residualStreams + t * S) / 4;
      const subOff = (subOutBase + t * S) / 4;
      for (let s = 0; s < streams; s++) {
        const w = inject[t * streams + s];
        const dst = sOff + s * dim;
        for (let d = 0; d < dim; d++) F[dst + d] += w * F[subOff + d];
      }
    }
  }

  function through(tokens: number[], pos0: number, needLogits: boolean, hiddenOut?: Float32Array, embeds?: Float32Array) {
    const count = embeds ? embeds.length / dim : tokens.length;
    unrounding = pos0 === 0 && unroundedFirst;
    if (pos0 + count - 1 >= cache.capacity) cache.grow(pos0 + count - 1);
    views();
    const F = room.F;
    onCpuWrite?.(pos0);
    cache.written(pos0);
    if (keeping.length) follow(pos0);
    if (embeds) {
      for (let t = 0; t < count; t++) {
        F.set(embeds.subarray(t * dim, (t + 1) * dim), (x + t * S) / 4);
      }
    } else {
      embed(tokens, pos0);
    }
    if (pos0 === 0) {
      tokenHistory.length = 0;
      checkpointPle?.reset();
    }
    else if (tokenHistory.length > pos0) tokenHistory.length = pos0;
    for (let t = 0; t < count; t++) tokenHistory.push(embeds ? 0 : tokens[t]);
    const ple = extensions?.ngramPle ?? null;
    const grSpec = gatedResidual ?? null;
    const grW = extensions?.gatedResidual ?? null;
    const ergo = extensions?.ergo ?? null;
    const classic = extensions?.classic ?? null;
    const postNorm = Boolean(classic?.postNorm);
    const nonParametricLn = Boolean(classic?.nonParametricLayerNorm);
    const hc = hyperConnections;
    const useHyperConnections = Boolean(hc && residualStreams);
    const useGatedResidual = Boolean(grSpec && !useHyperConnections && grW && residualStreams);
    if ((useGatedResidual || useHyperConnections) && grSpec) {
      for (let t = 0; t < count; t++) {
        const xOff = (x + t * S) / 4;
        const sOff = (residualStreams + t * S) / 4;
        for (let s = 0; s < grSpec.streams; s++) {
          F.copyWithin(sOff + s * dim, xOff, xOff + dim);
        }
      }
    }
    if (perLayered) perLayered.inputs(embeds ? new Array(count).fill(0) : tokens, count);
    for (let l = 0, stop = needLogits || hiddenOut ? layers : promptLayers; l < stop; l++) {
      if (useHyperConnections && hc) {
        const attnInject = new Float32Array(count * hc.streams);
        runHcMix(F, hc, count, l, hc.attnNorm, hc.attnDownInject, hc.attnUp, xb, S, attnInject);
        steps[l](count, pos0);
        for (let t = 0; t < count; t++) {
          if (attPost) k.rms_norm(xb2 + t * S, xb2 + t * S, attPost + l * D, dim, eps);
          if (bo) k.add(xb2 + t * S, bo + l * D, dim);
        }
        runHcCombine(F, hc, count, xb2, attnInject);
        const ffnInject = new Float32Array(count * hc.streams);
        runHcMix(F, hc, count, l, hc.ffnNorm, hc.ffnDownInject, hc.ffnUp, xb, S, ffnInject);
        for (let t = 0; t < count; t++) F.fill(0, (x + t * S) / 4, (x + t * S) / 4 + dim);
        ffn(l, count);
        runHcCombine(F, hc, count, x, ffnInject);
        if (checkpointPle && checkpointPle.hasLayer(l)) {
          const hcDim = hc.streams * dim;
          for (let t = 0; t < count; t++) {
            const end = pos0 + t + 1;
            const sOff = (residualStreams + t * S) / 4;
            checkpointPle.applyLayer(F.subarray(sOff, sOff + hcDim), tokenHistory.slice(0, end), l);
          }
        }
        if (extensions?.expertCache && l + 1 < stop) {
          const hot = extensions.expertCache.hotExperts(l + 1);
          if (hot.length > 0) extensions.expertCache.prefetchLayer(l + 1, hot);
        }
        continue;
      }
      const layerGates = useGatedResidual && grSpec && grW && grW.wDown[l] ? new Array<ReturnType<typeof computeResidualGatesCpu>>(count) : null;
      const savedX = layerGates ? new Array<Float32Array>(count) : null;
      if (layerGates && savedX && grSpec && grW) {
        for (let t = 0; t < count; t++) {
          const sOff = (residualStreams + t * S) / 4;
          const streamsView = F.subarray(sOff, sOff + grSpec.streams * dim);
          const gates = computeResidualGatesCpu({
            streams: streamsView,
            wDown: grW.wDown[l],
            wRead: grW.wRead[l],
            wWrite: grW.wWrite[l],
            wMix: grW.wMix[l],
            numStreams: grSpec.streams,
            dim,
            rank: grSpec.rank,
          });
          layerGates[t] = gates;
          const collapsed = gatedResidualReadCpu(streamsView, gates.alpha, grSpec.streams, dim);
          F.set(collapsed, (x + t * S) / 4);
          savedX[t] = collapsed;
        }
      }
      for (let t = 0; t < count; t++) {
        if (!postNorm && (attW || nonParametricLn)) norm(xb + t * S, x + t * S, attW ? attW + l * D : 0, attB ? attB + l * D : 0);
        else F.copyWithin((xb + t * S) / 4, (x + t * S) / 4, (x + t * S) / 4 + dim);
        if (parallel) F.copyWithin((before + t * S) / 4, (x + t * S) / 4, (x + t * S) / 4 + dim);
      }
      steps[l](count, pos0);
      const ergoNorm = ergo?.residualNorms?.[l] ?? null;
      const ergoGate = ergo?.residualGates?.[l] ?? null;
      for (let t = 0; t < count; t++) {
        if (ergoNorm && ergoGate) {
          const xOff = (x + t * S) / 4;
          const xb2Off = (xb2 + t * S) / 4;
          const updated = ergoPerDimResidualAddCpu(
            F.subarray(xOff, xOff + dim),
            F.subarray(xb2Off, xb2Off + dim),
            ergoNorm,
            ergoGate,
            eps,
            ergo?.useSigmoid ?? true,
          );
          F.set(updated, xOff);
        } else {
          if (attPost && !postNorm) k.rms_norm(xb2 + t * S, xb2 + t * S, attPost + l * D, dim, eps);
          k.add(x + t * S, xb2 + t * S, dim);
        }
      }
      for (let t = 0; t < count; t++) {
        if (bo) k.add(x + t * S, bo + l * D, dim);
        if (postNorm) {
          const postAttW = attPost ? attPost + l * D : attW ? attW + l * D : 0;
          if (postAttW || nonParametricLn) norm(x + t * S, x + t * S, postAttW, attB ? attB + l * D : 0);
          F.copyWithin((xb + t * S) / 4, ((parallel ? before : x) + t * S) / 4, ((parallel ? before : x) + t * S) / 4 + dim);
        } else if (ffnW || nonParametricLn) {
          norm(xb + t * S, (parallel ? before : x) + t * S, ffnW ? ffnW + l * D : 0, ffnB ? ffnB + l * D : 0);
        } else {
          F.copyWithin((xb + t * S) / 4, ((parallel ? before : x) + t * S) / 4, ((parallel ? before : x) + t * S) / 4 + dim);
        }
      }
      ffn(l, count);
      if (postNorm) {
        const postFfnW = ffnPost ? ffnPost + l * D : ffnW ? ffnW + l * D : 0;
        if (postFfnW || nonParametricLn) {
          for (let t = 0; t < count; t++) norm(x + t * S, x + t * S, postFfnW, ffnB ? ffnB + l * D : 0);
        }
      }
      // T885.2.2: Prefetch next layer's hot experts into ExpertLruCache while stepping through layers
      if (extensions?.expertCache && l + 1 < stop) {
        const hot = extensions.expertCache.hotExperts(l + 1);
        if (hot.length > 0) extensions.expertCache.prefetchLayer(l + 1, hot);
      }
      if (layerGates && savedX && grSpec) {
        const subOut = new Float32Array(dim);
        for (let t = 0; t < count; t++) {
          const xOff = (x + t * S) / 4;
          const sOff = (residualStreams + t * S) / 4;
          const prev = savedX[t];
          for (let d = 0; d < dim; d++) subOut[d] = F[xOff + d] - prev[d];
          const nextStreams = gatedResidualWriteCpu(
            F.subarray(sOff, sOff + grSpec.streams * dim),
            subOut,
            layerGates[t].beta,
            layerGates[t].mix,
            grSpec.streams,
            dim,
          );
          F.set(nextStreams, sOff);
          const invS = 1 / grSpec.streams;
          for (let d = 0; d < dim; d++) {
            let acc = 0;
            for (let s = 0; s < grSpec.streams; s++) acc += nextStreams[s * dim + d];
            F[xOff + d] = acc * invS;
          }
        }
      }
      if (checkpointPle && checkpointPle.hasLayer(l)) {
        for (let t = 0; t < count; t++) {
          const end = pos0 + t + 1;
          const xOff = (x + t * S) / 4;
          checkpointPle.applyLayer(F.subarray(xOff, xOff + dim), tokenHistory.slice(0, end), l);
        }
      }
      if (ple && l === ple.targetLayer) {
        for (let t = 0; t < count; t++) {
          const end = pos0 + t + 1;
          const start = Math.max(0, end - ple.n);
          const xOff = (x + t * S) / 4;
          ple.addToLayer(F.subarray(xOff, xOff + dim), tokenHistory.slice(start, end), l);
        }
      }
      if (perLayered) perLayered.layer(l, count);
      if (layerScale) {
        const scale = F[layerScale / 4 + l];
        for (let t = 0; t < count; t++) for (let i = (x + t * S) / 4, end = i + dim; i < end; i++) F[i] *= scale;
      }
    }
    if (keeping.length) stateAt = pos0 + count;
    if (hiddenOut) {
      if (useHyperConnections && hc) {
        runHcMix(F, hc, count, -1, hc.outputNorm, hc.outputDown, hc.outputUp, xb, S, null);
        for (let t = 0; t < count; t++) {
          const xbOff = (xb + t * S) / 4;
          hiddenOut.set(F.subarray(xbOff, xbOff + dim), t * dim);
        }
      } else {
        for (let t = 0; t < count; t++) {
          norm(xb, x + t * S, finalW, finalB);
          hiddenOut.set(F.subarray(xb / 4, xb / 4 + dim), t * dim);
        }
      }
      return;
    }
    if (!needLogits) return;
    if (useHyperConnections && hc) {
      if (count > 1) {
        const lastOff = (residualStreams + (count - 1) * S) / 4;
        F.copyWithin(residualStreams / 4, lastOff, lastOff + hc.streams * dim);
      }
      runHcMix(F, hc, 1, -1, hc.outputNorm, hc.outputDown, hc.outputUp, xb, S, null);
    } else {
      const last = x + (count - 1) * S;
      norm(xb, last, finalW, finalB);
    }
    channels.forEach((c, i) => {
      F[picked / 4 + i] = F[xb / 4 + c];
      F[xb / 4 + c] = 0;
    });
    (ownKinds ? matmulsByKind : matmulsAlike)(xb, 1, [[wcls, logits, 0, 0]]);
    if (channels.length) k.add_columns(logits, columns, picked, channels.length, vocab);
    if (logitScale !== 1) {
      const s = Math.fround(logitScale);
      for (let i = logits / 4, end = i + vocab; i < end; i++) F[i] = Math.fround(F[i] * s);
    }
    if (softcap) {
      for (let i = logits / 4, end = i + vocab; i < end; i++) F[i] = Math.fround(softcap * Math.fround(Math.tanh(Math.fround(F[i] / softcap))));
    }
    if (cache.unfiniteBy(pos0 + count - 1)) F.fill(NaN, logits / 4, logits / 4 + vocab);
  }

  function runCpu(tokens: number[], pos0: number, needLogits: boolean, hiddenOut?: Float32Array) {
    if (pos0 > 0 || !unroundedFirst || tokens.length === 1) return through(tokens, pos0, needLogits, hiddenOut);
    through(tokens.slice(0, 1), 0, false, hiddenOut ? hiddenOut.subarray(0, dim) : undefined);
    through(tokens.slice(1), 1, needLogits, hiddenOut ? hiddenOut.subarray(dim) : undefined);
  }

  function run(tokens: number[], pos0: number, needLogits: boolean, hiddenOut?: Float32Array) {
    if (direct) throw notHere();
    return runCpu(tokens, pos0, needLogits, hiddenOut);
  }

  return {
    matmuls: ownKinds ? matmulsByKind : matmulsAlike,
    embed,
    through,
    run,
    follows: (pos: number) => !keeping.length || pos === 0 || pos === stateAt,
    setStateAt: (next: number) => { if (keeping.length) stateAt = next; },
    setOnCpuWrite: (fn: (pos0: number) => void) => { onCpuWrite = fn; },
  };
}
