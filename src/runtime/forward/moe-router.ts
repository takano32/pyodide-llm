// forward/moe-router.ts (T3116): DeepSeek-V3 / Moonlight sigmoid group-limited Top-K MoE router
// and routed_scaling_factor helper matching src/python/engine/moe.py (T3067).

export type MoeRouterAct = "softmax" | "sigmoid";

export type MoeRouteOptions = {
  /** Scoring function: `"softmax"` (default) or `"sigmoid"` (DeepSeek-V3 / Moonlight / Llama 4 / Ergo). */
  routerAct?: MoeRouterAct;
  /** Optional per-expert bias `[nExperts]` (additive logit bias by default, or selection-only `e_score_correction_bias` when `selectionBias` is true). */
  routerBias?: Float32Array | null;
  /** Apply `routerBias` strictly to selection scores while computing output weights from unbiased probabilities. */
  selectionBias?: boolean;
  /** Normalize selected Top-K weights to sum to 1 before applying `routedScalingFactor`. Default `true`. */
  normTopK?: boolean;
  /** Positive finite multiplier applied to selected Top-K weights (e.g., 2.5 for DeepSeek-V3, 2.446 for Moonlight). Default `1`. */
  routedScalingFactor?: number;
  /** Optional number of expert groups for group-limited Top-K routing (`nExperts % nGroup === 0`). */
  nGroup?: number | null;
  /** Optional number of top groups kept before final Top-K selection (`1 <= topkGroup <= nGroup`). */
  topkGroup?: number | null;
};

export type MoeRouteResult = {
  indices: Int32Array;
  weights: Float32Array;
};

function sigmoidF32(x: number): number {
  let neg = -x;
  if (neg > 80) neg = 80;
  else if (neg < -80) neg = -80;
  return Math.fround(1 / (1 + Math.exp(neg)));
}

function assertPositiveInt(value: number, name: string): void {
  if (!Number.isInteger(value) || value <= 0) {
    throw new Error(`${name} must be a positive integer, got ${value}.`);
  }
}

function assertPositiveFinite(value: number, name: string): void {
  if (!Number.isFinite(value) || value <= 0) {
    throw new Error(`${name} must be a positive finite number, got ${value}.`);
  }
}

function assertAllFinite(buf: Float32Array, len: number, name: string): void {
  for (let i = 0; i < len; i++) {
    if (!Number.isFinite(buf[i])) {
      throw new Error(`${name}[${i}] must be finite, got ${buf[i]}.`);
    }
  }
}

function validateGroupParams(
  nExperts: number,
  nGroup: number | null | undefined,
  topkGroup: number | null | undefined,
): { nGroup: number | null; topkGroup: number | null } {
  if (nGroup == null && topkGroup == null) {
    return { nGroup: null, topkGroup: null };
  }
  if (nGroup == null || !Number.isInteger(nGroup) || nGroup <= 0) {
    throw new Error(`nGroup must be a positive integer when group routing is used, got ${String(nGroup)}.`);
  }
  if (topkGroup == null || !Number.isInteger(topkGroup) || topkGroup <= 0) {
    throw new Error(`topkGroup must be a positive integer when group routing is used, got ${String(topkGroup)}.`);
  }
  if (nExperts % nGroup !== 0) {
    throw new Error(`nExperts (${nExperts}) must be divisible by nGroup (${nGroup}).`);
  }
  if (topkGroup > nGroup) {
    throw new Error(`topkGroup (${topkGroup}) must be <= nGroup (${nGroup}).`);
  }
  return { nGroup, topkGroup };
}

/**
 * Mask expert selection scores to retain only experts in the top `topkGroup` groups.
 * Matches `src/python/engine/moe.py:_group_mask_scores`:
 * - When `sumTop2 && groupSize >= 2`, each group is scored by the sum of its top-2 expert scores.
 * - Otherwise, each group is scored by its maximum expert score.
 * - Ties between groups break deterministically by lowest group index.
 */
export function groupMaskScoresCpu(
  scores: Float32Array,
  nGroup: number,
  topkGroup: number,
  sumTop2: boolean,
): Float32Array {
  const nExperts = scores.length;
  if (nExperts === 0) {
    throw new Error("scores must not be empty.");
  }
  validateGroupParams(nExperts, nGroup, topkGroup);
  const groupSize = nExperts / nGroup;
  const groupScores = new Float32Array(nGroup);

  for (let g = 0; g < nGroup; g++) {
    const start = g * groupSize;
    if (sumTop2 && groupSize >= 2) {
      let best1 = -Infinity;
      let best2 = -Infinity;
      for (let j = 0; j < groupSize; j++) {
        const v = scores[start + j];
        if (v > best1) {
          best2 = best1;
          best1 = v;
        } else if (v > best2) {
          best2 = v;
        }
      }
      groupScores[g] = Math.fround(best1 + best2);
    } else {
      let best = scores[start];
      for (let j = 1; j < groupSize; j++) {
        const v = scores[start + j];
        if (v > best) best = v;
      }
      groupScores[g] = best;
    }
  }

  const groupUsed = new Uint8Array(nGroup);
  const masked = new Float32Array(nExperts);
  masked.fill(-Infinity);

  for (let pick = 0; pick < topkGroup; pick++) {
    let found = false;
    let bestG = 0;
    let bestS = -Infinity;
    for (let g = 0; g < nGroup; g++) {
      if (groupUsed[g] !== 0) continue;
      const s = groupScores[g];
      if (!found || s > bestS) {
        bestS = s;
        bestG = g;
        found = true;
      }
    }
    groupUsed[bestG] = 1;
    const start = bestG * groupSize;
    for (let j = 0; j < groupSize; j++) {
      masked[start + j] = scores[start + j];
    }
  }

  return masked;
}

/** Deterministic Top-K selection descending by `scores`, tie-breaking by lowest index. */
function selectTopKStable(scores: Float32Array, kCount: number): Int32Array {
  const n = scores.length;
  const used = new Uint8Array(n);
  const indices = new Int32Array(kCount);
  for (let k = 0; k < kCount; k++) {
    let found = false;
    let bestE = 0;
    let bestS = -Infinity;
    for (let e = 0; e < n; e++) {
      if (used[e] !== 0) continue;
      const s = scores[e];
      if (!found || s > bestS) {
        bestS = s;
        bestE = e;
        found = true;
      }
    }
    indices[k] = bestE;
    used[bestE] = 1;
  }
  return indices;
}

/**
 * Route one token's router logits `[nExperts]` using softmax or DeepSeek-V3 / Moonlight sigmoid routing.
 * Supports selection-only `e_score_correction_bias`, group-limited Top-K (`nGroup` / `topkGroup`),
 * `normTopK`, and `routedScalingFactor`, matching `src/python/engine/moe.py:topk_route`.
 */
export function routeMoeLogitsCpu(
  logits: Float32Array,
  topK: number,
  opts: MoeRouteOptions = {},
): MoeRouteResult {
  const {
    routerAct = "softmax",
    routerBias = null,
    selectionBias = false,
    normTopK = true,
    routedScalingFactor = 1,
    nGroup = null,
    topkGroup = null,
  } = opts;

  assertPositiveInt(topK, "topK");
  if (routerAct !== "softmax" && routerAct !== "sigmoid") {
    throw new Error(`routerAct must be "softmax" or "sigmoid", got ${String(routerAct)}.`);
  }
  assertPositiveFinite(routedScalingFactor, "routedScalingFactor");

  const nExperts = logits.length;
  if (nExperts === 0) {
    throw new Error("logits must not be empty.");
  }
  assertAllFinite(logits, nExperts, "logits");

  const groups = validateGroupParams(nExperts, nGroup, topkGroup);

  if (routerBias !== null) {
    if (routerBias.length !== nExperts) {
      throw new Error(`routerBias length (${routerBias.length}) must match logits length (${nExperts}).`);
    }
    assertAllFinite(routerBias, nExperts, "routerBias");
  }

  let effLogits = logits;
  if (routerBias !== null && !selectionBias) {
    effLogits = new Float32Array(nExperts);
    for (let e = 0; e < nExperts; e++) {
      const v = Math.fround(logits[e] + routerBias[e]);
      if (!Number.isFinite(v)) {
        throw new Error(`router logits overflowed at index ${e}.`);
      }
      effLogits[e] = v;
    }
  }

  const kCount = Math.min(topK, nExperts);
  let indices: Int32Array;
  const weights = new Float32Array(kCount);

  if (routerAct === "sigmoid") {
    if (selectionBias || groups.nGroup !== null) {
      const probs = new Float32Array(nExperts);
      for (let e = 0; e < nExperts; e++) probs[e] = sigmoidF32(effLogits[e]);
      let selScores: Float32Array = probs;
      if (selectionBias && routerBias !== null) {
        selScores = new Float32Array(nExperts);
        for (let e = 0; e < nExperts; e++) selScores[e] = Math.fround(probs[e] + routerBias[e]);
      }
      if (groups.nGroup !== null && groups.topkGroup !== null) {
        selScores = groupMaskScoresCpu(
          selScores,
          groups.nGroup,
          groups.topkGroup,
          Boolean(selectionBias && routerBias !== null),
        );
      }
      indices = selectTopKStable(selScores, kCount);
      for (let k = 0; k < kCount; k++) weights[k] = probs[indices[k]];
    } else {
      indices = selectTopKStable(effLogits, kCount);
      for (let k = 0; k < kCount; k++) weights[k] = sigmoidF32(effLogits[indices[k]]);
    }
  } else {
    let maxLogit = effLogits[0];
    for (let e = 1; e < nExperts; e++) {
      if (effLogits[e] > maxLogit) maxLogit = effLogits[e];
    }
    const probs = new Float32Array(nExperts);
    let sumExp = 0;
    for (let e = 0; e < nExperts; e++) {
      const ex = Math.exp(effLogits[e] - maxLogit);
      probs[e] = ex;
      sumExp += ex;
    }
    const invSum = sumExp > 0 ? 1 / sumExp : 0;
    for (let e = 0; e < nExperts; e++) probs[e] = Math.fround(probs[e] * invSum);

    let selScores: Float32Array = probs;
    if (selectionBias && routerBias !== null) {
      selScores = new Float32Array(nExperts);
      for (let e = 0; e < nExperts; e++) selScores[e] = Math.fround(probs[e] + routerBias[e]);
    }
    if (groups.nGroup !== null && groups.topkGroup !== null) {
      selScores = groupMaskScoresCpu(selScores, groups.nGroup, groups.topkGroup, false);
    }
    indices = selectTopKStable(selScores, kCount);
    for (let k = 0; k < kCount; k++) weights[k] = probs[indices[k]];
  }

  if (normTopK) {
    let denom = 0;
    for (let k = 0; k < kCount; k++) denom += weights[k];
    if (denom > 0) {
      const denomF32 = Math.fround(denom);
      for (let k = 0; k < kCount; k++) weights[k] = Math.fround(weights[k] / denomF32);
    }
  }
  if (routedScalingFactor !== 1) {
    const scaleF32 = Math.fround(routedScalingFactor);
    for (let k = 0; k < kCount; k++) weights[k] = Math.fround(weights[k] * scaleF32);
  }

  return { indices, weights };
}

/**
 * Compute router logits `routerWeight @ x` and run `routeMoeLogitsCpu`.
 * `routerWeight` is row-major `[nExperts, dim]` matching `src/python/engine/moe.py:topk_route`.
 */
export function topkRouteCpu(
  x: Float32Array,
  routerWeight: Float32Array,
  nExperts: number,
  topK: number,
  opts: MoeRouteOptions = {},
): MoeRouteResult {
  assertPositiveInt(nExperts, "nExperts");
  const dim = x.length;
  if (dim === 0) {
    throw new Error("x must not be empty.");
  }
  if (routerWeight.length !== nExperts * dim) {
    throw new Error(`routerWeight length (${routerWeight.length}) must equal nExperts * dim (${nExperts * dim}).`);
  }
  assertAllFinite(x, dim, "x");
  assertAllFinite(routerWeight, routerWeight.length, "routerWeight");

  const logits = new Float32Array(nExperts);
  for (let e = 0; e < nExperts; e++) {
    const row = e * dim;
    let acc = 0;
    for (let d = 0; d < dim; d++) acc += routerWeight[row + d] * x[d];
    const logit = Math.fround(acc);
    if (!Number.isFinite(logit)) {
      throw new Error(`router logits overflowed at expert ${e}.`);
    }
    logits[e] = logit;
  }
  return routeMoeLogitsCpu(logits, topK, opts);
}
