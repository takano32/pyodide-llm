// forward/ffn.ts (T375.3): the FFNs a layer ends with, one of which the engine takes as it is made (the plan's
// gated_ffn, as engine/layout.py's Layout names the fact, or T836's plan.moe). Neither keeps a state: each is made of
// what the engine hands a kind of layer (kinds.ts's Core) and is the function a token's path calls for layer l: count
// tokens from at.xb (the norm of the stream) through the FFN, added to the stream (at.x). A module of src/runtime/forward.ts.
import { KIND, packingOf } from "../jobs.ts";
import { reglu2InPlace, relu2InPlace, xieluGatedInPlace, xieluInPlace } from "./classic-ops.ts";
import { routeMoeLogitsCpu } from "./moe-router.ts";
import type { Core, Held } from "./kinds.ts";

export type Ffn = (l: number, count: number) => void;

/** T3007.2: Default slope factor for clipped gpt-oss SwiGLU. */
export const GPT_OSS_SWIGLU_ALPHA = 1.702;

/** T3007.2: Clipped gpt-oss SwiGLU in-place on `F[gateOff .. gateOff+len)`:
 * gate_c = min(gate, limit), up_c = clamp(up, -limit, limit),
 * out = (up_c + 1.0) * gate_c * sigmoid(alpha * gate_c). */
export function gptOssSwigluInPlace(
  F: Float32Array,
  gateOff: number,
  upOff: number,
  len: number,
  limit: number,
  alpha = GPT_OSS_SWIGLU_ALPHA,
): void {
  for (let j = 0; j < len; j++) {
    const gRaw = F[gateOff + j];
    const uRaw = F[upOff + j];
    const g = gRaw > limit ? limit : gRaw;
    const u = uRaw > limit ? limit : uRaw < -limit ? -limit : uRaw;
    let z = -alpha * g;
    if (z > 80) z = 80;
    else if (z < -80) z = -80;
    F[gateOff + j] = (u + 1.0) * g / (1.0 + Math.exp(z));
  }
}

/** w2(act(w1 x) * w3 x): every architecture but GPT-2's two. The activation of the gate is the plan's (a SiLU, or
 * T261 a Gemma's GELU, or T342 a Spark-X2.5's exact GELU), and what the FFN gives is normalized before it joins the stream where the model has the norm
 * for that (rms_ffn_post_weight: a Gemma's), and what w2 reads where it has the norm for that (T283: rms_ffn_sub_weight,
 * a BitNet's, whose gate is the square of a ReLU). T331: a layer's FFN may be twice as wide, its matrices in stacks of their
 * own (the plan's facts of the layer: double, and its place among those, ffn) */
export function gatedFfn({ plan, eps, k, room, floats, matrix, at, S, matmuls, extensions }: Core): Ffn {
  const { dim, hidden_dim: inside } = plan, { x, xb, xb2, hb, hb2 } = at, D = dim * 4;
  const classic = extensions?.classic ?? null;
  const act: string = classic?.activation ?? plan.activation;
  const useXielu = act === "xielu";
  const useCpuRelu2 = classic?.activation === "relu2" || (act === "relu2" && typeof k?.reglu2 !== "function");
  if (!useXielu && !useCpuRelu2 && !isGateAct(act)) throw new Error(`This engine has no gated FFN whose activation is ${JSON.stringify(act)}.`);
  const gate = useXielu || useCpuRelu2 ? null : isGateAct(act) ? k[GATES[act]] : null;
  const post = classic?.postNorm ? 0 : floats("rms_ffn_post_weight");
  // T283: the norm of what w2 reads (a BitNet's: hidden_dim weights a layer; 0: none)
  const sub = floats("rms_ffn_sub_weight"), HD = inside * 4;
  // every layer's matrices, its place in their stacks and its width, chosen here once
  const single = [matrix("w1"), matrix("w2"), matrix("w3")] as const;
  const double = plan.layers.some(({ double }) => double) ? [matrix("w1_double"), matrix("w2_double"), matrix("w3_double")] as const : null;
  if (sub && double) throw new Error("This engine has no norm in front of w2 of an FFN twice as wide.");
  const layers = plan.layers.map(({ double: twice, ffn }) => {
    if (twice && !double) throw new Error("The plan has a double-width FFN layer and no double FFN tensors.");
    return { m: twice && double ? double : single, at: ffn, hidden: twice ? 2 * inside : inside };
  });
  return (l, count) => {
    const { m: [w1, w2, w3], at: a, hidden } = layers[l];
    matmuls(xb, count, [[w1, hb, S, a], [w3, hb2, S, a]]);
    for (let t = 0; t < count; t++) {
      if (useXielu) xieluGatedInPlace(room.F, (hb + t * S) / 4, (hb2 + t * S) / 4, hidden, classic?.xielu ?? null);
      else if (useCpuRelu2) reglu2InPlace(room.F, (hb + t * S) / 4, (hb2 + t * S) / 4, hidden);
      else gate?.(hb + t * S, hb + t * S, hb2 + t * S, hidden);
    }
    if (sub) for (let t = 0; t < count; t++) k.rms_norm(hb + t * S, hb + t * S, sub + l * HD, hidden, eps);
    matmuls(hb, count, [[w2, xb2, S, a]]);
    for (let t = 0; t < count; t++) {
      if (post) k.rms_norm(xb2 + t * S, xb2 + t * S, post + l * D, dim, eps);
      k.add(x + t * S, xb2 + t * S, dim);
    }
  };
}
// the kernel of a gated FFN's gate, by the activation's name (engine/layout.py's SILU, GELU, GELU_ERF and RELU2)
const GATES = { silu: "swiglu", gelu: "geglu", gelu_erf: "geglu_erf", relu2: "reglu2" } as const;
function isGateAct(act: string): act is keyof typeof GATES {
  return Object.hasOwn(GATES, act);
}
/** GPT-2's and GPT-NeoX's: w2(gelu(w1 x + b1)) + b2 */
export function plainFfn({ plan, k, room, floats, matrix, at, S, matmuls, extensions }: Core): Ffn {
  const { dim, hidden_dim: hidden } = plan, { x, xb, xb2, hb } = at, D = dim * 4, HD = hidden * 4;
  const classic = extensions?.classic ?? null;
  const act: string = classic?.activation ?? plan.activation;
  if (act !== "gelu" && act !== "relu" && act !== "relu2" && act !== "xielu") throw new Error(`This engine has no FFN without a gate whose activation is ${JSON.stringify(act)}.`);
  const w1 = matrix("w1"), w2 = matrix("w2"), b1 = floats("b1"), b2 = floats("b2");
  return (l, count) => {
    matmuls(xb, count, [[w1, hb, S, l]]);
    for (let t = 0; t < count; t++) {
      if (act === "gelu") {
        k.gelu(hb + t * S, hb + t * S, b1 + l * HD, hidden);
      } else {
        if (b1) k.add(hb + t * S, b1 + l * HD, hidden);
        if (act === "relu") {
          const base = (hb + t * S) / 4;
          for (let i = 0; i < hidden; i++) if (room.F[base + i] < 0) room.F[base + i] = 0;
        } else if (act === "relu2") relu2InPlace(room.F, (hb + t * S) / 4, hidden);
        else xieluInPlace(room.F, (hb + t * S) / 4, hidden, classic?.xielu ?? null);
      }
    }
    matmuls(hb, count, [[w2, xb2, S, l]]);
    for (let t = 0; t < count; t++) {
      k.add(x + t * S, xb2 + t * S, dim);
      if (b2) k.add(x + t * S, b2 + l * D, dim);
    }
  };
}

/** T836.3: Sparse Top-K MoE FFN with optional shared expert. */
export function moeFfn({ plan, eps, k, room, floats, matrix, at, S, matmuls, extensions }: Core): Ffn {
  const moe = plan.moe;
  if (!moe) throw new Error("moeFfn requires plan.moe.");
  const classic = extensions?.classic ?? null;
  const act: string = classic?.activation ?? plan.activation;
  const useXielu = act === "xielu";
  const useCpuRelu2 = classic?.activation === "relu2" || (act === "relu2" && typeof k?.reglu2 !== "function");
  const gate = useXielu || useCpuRelu2 ? null : isGateAct(act) ? k[GATES[act]] : null;
  if (!useXielu && !useCpuRelu2 && !gate) throw new Error(`This engine has no MoE FFN whose activation is ${JSON.stringify(act)}.`);
  const xieluParams = classic?.xielu ?? null;
  const applyGate = (gateByte: number, upByte: number, len: number): void => {
    if (useXielu) xieluGatedInPlace(room.F, gateByte / 4, upByte / 4, len, xieluParams);
    else if (useCpuRelu2) reglu2InPlace(room.F, gateByte / 4, upByte / 4, len);
    else gate?.(gateByte, gateByte, upByte, len);
  };
  const { dim } = plan, { x, xb, xb2, hb, hb2, moeLogits, moeOut } = at, D = dim * 4;
  const {
    experts, top_k: topK, shared, expert_dim: expertDim, shared_dim: sharedDim, norm_topk: normTopK,
    router: routerKind = "softmax", routed_scaling_factor: scalingFactor = 1,
    n_group: nGroup, topk_group: topkGroup, selection_bias: selectionBiasFlag = false,
  } = moe;
  const hasGroupRouting = nGroup !== undefined || topkGroup !== undefined;
  const swigluLimit = moe.swiglu_limit ?? 0;
  const swigluAlpha = moe.swiglu_alpha ?? GPT_OSS_SWIGLU_ALPHA;
  const router = floats("moe_router"), routerBiasTensor = floats("moe_router_bias");
  const post = classic?.postNorm ? 0 : floats("rms_ffn_post_weight");
  const w1 = matrix("moe_w1"), w2 = matrix("moe_w2"), w3 = matrix("moe_w3");
  const b1Tensor = floats("moe_b1"), b2Tensor = floats("moe_b2"), b3Tensor = floats("moe_b3");
  const expertCache = extensions?.expertCache ?? null;
  if (!router || (!expertCache && (!w1 || !w2 || !w3))) throw new Error("moeFfn requires moe_router and either expertCache or moe_w1..3.");
  const sharedW1 = shared > 0 ? matrix("moe_shared_w1") : null;
  const sharedW2 = shared > 0 ? matrix("moe_shared_w2") : null;
  const sharedW3 = shared > 0 ? matrix("moe_shared_w3") : null;
  const sharedGate = shared > 0 ? floats("moe_shared_gate") : 0;
  if (shared > 0 && (!sharedW1 || !sharedW2 || !sharedW3)) throw new Error("moeFfn with shared > 0 requires moe_shared_w1..3.");
  const denseSet = new Set(moe.dense_layers ?? []);
  const denseW1 = denseSet.size > 0 ? matrix("w1") : null;
  const denseW2 = denseSet.size > 0 ? matrix("w2") : null;
  const denseW3 = denseSet.size > 0 ? matrix("w3") : null;
  const ergo = extensions?.ergo ?? null;

  // Scratch buffers for softmax/sigmoid probabilities and selected Top-K indices/weights
  const probs = new Float32Array(experts);
  const pickedIdx = new Int32Array(topK);
  const pickedW = new Float32Array(topK);
  const routerLayerBytes = experts * D;

  const expertOf = (m: Held, l: number, eid: number): [Held, number] =>
    m.layers ? [m.layers[l], eid] : [m, l * experts + eid];

  // T885.1.1: lightweight Held adapters backed directly by ExpertLruCache Wasm linear memory addresses
  const useCacheAddrs = Boolean(expertCache && (!w1 || !w2 || !w3 || expertCache.isBackedBy(room)));
  const int8Packing = useCacheAddrs ? packingOf("int8") : null;
  const int8Ready = int8Packing ? int8Packing.ready(k, false) : null;
  const makeCachedHeld = (rows: number, n: number) => {
    let wAddr = 0;
    let sAddr = 0;
    const f32View: Held = { rows, n, kind: "f32", job: KIND.matmul_f32, ready: null, layer: () => [wAddr] };
    const q8View: Held | null = int8Packing
      ? { rows, n, kind: "int8", group: int8Packing.group, job: int8Packing.jobs.plain, ready: int8Ready, layer: () => [wAddr, sAddr, 0] }
      : null;
    return (addr: number, scalesAddr: number): Held => {
      wAddr = addr;
      sAddr = scalesAddr;
      return scalesAddr > 0 && q8View ? q8View : f32View;
    };
  };
  const cachedW1 = useCacheAddrs ? makeCachedHeld(expertDim, dim) : null;
  const cachedW2 = useCacheAddrs ? makeCachedHeld(dim, expertDim) : null;
  const cachedW3 = useCacheAddrs ? makeCachedHeld(expertDim, dim) : null;

  return (l, count) => {
    // T873.3.1: Ergo dense_layers dispatch to dense gated FFN when dense weights exist
    if (denseSet.has(l) && denseW1 && denseW2 && denseW3) {
      matmuls(xb, count, [[denseW1, hb, S, l], [denseW3, hb2, S, l]]);
      for (let t = 0; t < count; t++) applyGate(hb + t * S, hb2 + t * S, plan.hidden_dim);
      matmuls(hb, count, [[denseW2, xb2, S, l]]);
      for (let t = 0; t < count; t++) {
        if (post) k.rms_norm(xb2 + t * S, xb2 + t * S, post + l * D, dim, eps);
        k.add(x + t * S, xb2 + t * S, dim);
      }
      return;
    }

    const F = room.F;
    const routerAt = router + l * routerLayerBytes;
    const routerBias = ergo?.routerBias?.[l] ?? null;
    const expertNorm = moe.expert_norm ? (ergo?.expertNorms?.[l] ?? null) : null;

    // 1. Router logits + Top-K selection + active expert FFN per token
    for (let t = 0; t < count; t++) {
      const xbT = xb + t * S;
      const logitsT = moeLogits + t * S;
      const outT = moeOut + t * S;
      k.mul_mat_vec_f32(logitsT, xbT, routerAt, dim, 0, experts);

      const logitsOff = logitsT / 4;
      if (routerBiasTensor && !selectionBiasFlag) {
        const rbOff = routerBiasTensor / 4 + l * experts;
        for (let e = 0; e < experts; e++) F[logitsOff + e] += F[rbOff + e];
      }
      const selectionBiasVec = routerBias ?? (selectionBiasFlag && routerBiasTensor
        ? F.subarray(routerBiasTensor / 4 + l * experts, routerBiasTensor / 4 + (l + 1) * experts)
        : null);
      if (routerKind === "sigmoid" || selectionBiasVec !== null || hasGroupRouting || selectionBiasFlag) {
        const routed = routeMoeLogitsCpu(F.subarray(logitsOff, logitsOff + experts), topK, {
          routerAct: routerKind,
          routerBias: selectionBiasVec,
          selectionBias: selectionBiasVec !== null || selectionBiasFlag,
          normTopK,
          routedScalingFactor: scalingFactor,
          nGroup: nGroup ?? null,
          topkGroup: topkGroup ?? null,
        });
        pickedIdx.set(routed.indices);
        pickedW.set(routed.weights);
      } else {
        let maxLogit = F[logitsOff];
        for (let e = 1; e < experts; e++) {
          const v = F[logitsOff + e];
          if (v > maxLogit) maxLogit = v;
        }
        let sum = 0;
        for (let e = 0; e < experts; e++) {
          const p = Math.exp(F[logitsOff + e] - maxLogit);
          probs[e] = p;
          sum += p;
        }
        const invSum = sum > 0 ? 1 / sum : 0;
        for (let e = 0; e < experts; e++) probs[e] *= invSum;

        // Deterministic Top-K selection (tie-break by lower expert index, matching np.argsort(-probs, kind="stable"))
        for (let i = 0; i < topK; i++) {
          let bestE = -1;
          let bestP = -1;
          for (let e = 0; e < experts; e++) {
            const p = probs[e];
            if (p > bestP) {
              bestP = p;
              bestE = e;
            }
          }
          pickedIdx[i] = bestE;
          pickedW[i] = bestP;
          probs[bestE] = -2;
        }

        if (normTopK) {
          let denom = 0;
          for (let i = 0; i < topK; i++) denom += pickedW[i];
          if (denom > 0) {
            for (let i = 0; i < topK; i++) pickedW[i] /= denom;
          }
        }
        if (scalingFactor !== 1) {
          for (let i = 0; i < topK; i++) pickedW[i] *= scalingFactor;
        }
      }

      if (expertCache) expertCache.recordPicked(l, pickedIdx);
      const outOff = outT / 4;
      F.fill(0, outOff, outOff + dim);

      for (let i = 0; i < topK; i++) {
        const eid = pickedIdx[i];
        const w = pickedW[i];
        let eb1At = b1Tensor ? b1Tensor + (l * experts + eid) * expertDim * 4 : 0;
        let eb2At = b2Tensor ? b2Tensor + (l * experts + eid) * D : 0;
        let eb3At = b3Tensor ? b3Tensor + (l * experts + eid) * expertDim * 4 : 0;
        if (expertCache && useCacheAddrs && cachedW1 && cachedW2 && cachedW3) {
          const addrs = expertCache.get(l, eid);
          if (addrs.b1) eb1At = addrs.b1;
          if (addrs.b2) eb2At = addrs.b2;
          if (addrs.b3) eb3At = addrs.b3;
          const m1 = cachedW1(addrs.w1, addrs.w1Scales);
          const m3 = cachedW3(addrs.w3, addrs.w3Scales);
          const m2 = cachedW2(addrs.w2, addrs.w2Scales);
          matmuls(xbT, 1, [[m1, hb, S, 0], [m3, hb2, S, 0]]);
          if (eb1At) k.add(hb, eb1At, expertDim);
          if (eb3At) k.add(hb2, eb3At, expertDim);
          if (swigluLimit > 0) gptOssSwigluInPlace(F, hb / 4, hb2 / 4, expertDim, swigluLimit, swigluAlpha);
          else applyGate(hb, hb2, expertDim);
          matmuls(hb, 1, [[m2, xb2, S, 0]]);
          if (eb2At) k.add(xb2, eb2At, dim);
        } else if (w1 && w2 && w3) {
          if (expertCache) expertCache.get(l, eid);
          const [m1, s1] = expertOf(w1, l, eid);
          const [m3, s3] = expertOf(w3, l, eid);
          const [m2, s2] = expertOf(w2, l, eid);
          matmuls(xbT, 1, [[m1, hb, S, s1], [m3, hb2, S, s3]]);
          if (eb1At) k.add(hb, eb1At, expertDim);
          if (eb3At) k.add(hb2, eb3At, expertDim);
          if (swigluLimit > 0) gptOssSwigluInPlace(F, hb / 4, hb2 / 4, expertDim, swigluLimit, swigluAlpha);
          else applyGate(hb, hb2, expertDim);
          matmuls(hb, 1, [[m2, xb2, S, s2]]);
          if (eb2At) k.add(xb2, eb2At, dim);
        }
        const xb2Off = xb2 / 4;
        if (expertNorm) {
          let ss = 0;
          for (let j = 0; j < dim; j++) {
            const v = F[xb2Off + j];
            ss += v * v;
          }
          const inv = 1 / Math.sqrt(ss / dim + eps);
          const nOff = eid * dim;
          for (let j = 0; j < dim; j++) F[outOff + j] += w * Math.fround(F[xb2Off + j] * inv * expertNorm[nOff + j]);
        } else {
          for (let j = 0; j < dim; j++) F[outOff + j] += w * F[xb2Off + j];
        }
      }
    }

    // 2. Optional shared expert (batched over all count tokens, with optional sigmoid gate ffn_gate_inp_shexp)
    if (shared > 0 && sharedW1 && sharedW2 && sharedW3) {
      matmuls(xb, count, [[sharedW1, hb, S, l], [sharedW3, hb2, S, l]]);
      for (let t = 0; t < count; t++) applyGate(hb + t * S, hb2 + t * S, sharedDim);
      matmuls(hb, count, [[sharedW2, xb2, S, l]]);
      if (sharedGate) {
        const sgOff = sharedGate / 4 + l * dim;
        for (let t = 0; t < count; t++) {
          const xbOff = (xb + t * S) / 4;
          let dot = 0;
          for (let j = 0; j < dim; j++) dot += F[sgOff + j] * F[xbOff + j];
          const clamped = dot > 80 ? 80 : dot < -80 ? -80 : dot;
          const g = 1 / (1 + Math.exp(-clamped));
          const outOff = (moeOut + t * S) / 4;
          const xb2Off = (xb2 + t * S) / 4;
          for (let j = 0; j < dim; j++) F[outOff + j] += g * F[xb2Off + j];
        }
      } else {
        for (let t = 0; t < count; t++) k.add(moeOut + t * S, xb2 + t * S, dim);
      }
    }

    // 3. Optional post-FFN norm and residual add
    for (let t = 0; t < count; t++) {
      if (post) k.rms_norm(moeOut + t * S, moeOut + t * S, post + l * D, dim, eps);
      k.add(x + t * S, moeOut + t * S, dim);
    }
  };
}
