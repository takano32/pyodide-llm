// gpu/attention.ts (T568.2): the attending layers on the GPU, a kind of gpu/kinds.ts's table: in a block q, k and v of
// the normed stream (T153: Qwen2's biases, Qwen3's norms of the heads; T271.2: a Qwen3.5's gate of the output, of the
// same stream; T344: a Spark-X2.5's gate of each head of it, the same way), RoPE into the GPU's own keys and values (block.ts's cache, an attending layer's by its place), the flash
// attention, the gate, o; a token's step the same in a fused form (T152, T226), and the check of an attending first
// layer. What they keep is the keys and values, which go back and forth with the CPU's as they are (block.ts's keysIn,
// keysOut; tokens.ts's runTokens): no state is staged.
// (a module of the model's GPU worker, gpu.ts, which a bundler links it into)
import { COPY_DST, STORAGE, within, buffer, uniform, normShape, copyIn, validated, pipelineOf, bind, dispatch, angleHeadsOf, widestHead } from "./device.ts";
import { attentionPasses } from "./tokenattention.ts";
import { FLASH_Q_TILE, flashParams } from "../shaders/attention.ts";
import { ENGINE } from "../shaders/engine.ts";
import type { GpuKind, Added } from "./kinds.ts";
import type { Entry } from "./tokens.ts";
import type { Pass } from "./device.ts";
import type { Started, Vectors } from "../contracts/gpu/protocol.ts";

// (the norm of every head of q or of k, HEAD_NORM's bind group and the heads)
type HeadNorm = { group: GPUBindGroup; heads: number };
// The gate of the attention's output, a matrix of the normed stream as q, k and v are, where the model has one: a
// Qwen3.5's wg (T271.2), a value of the output each (OUTPUT_GATE), or T344 a Spark-X2.5's head_gate, a value a head
// (HEAD_GATE: each head of the output by its value). Its matrix, its shader, its rows (the values a token) and the
// shader's Size (the output's values a token, and those a value of the gate is of)
const gateOf = (plan: Pick<Started, "matrices" | "heads" | "headSize">) => {
  const qDim = plan.heads * plan.headSize;
  return plan.matrices.wg ? { name: "wg" as const, code: ENGINE.OUTPUT_GATE, rows: qDim, size: [qDim, 0, 0, 0] }
    : plan.matrices.head_gate ? { name: "head_gate" as const, code: ENGINE.HEAD_GATE, rows: plan.heads, size: [qDim, plan.headSize, 0, 0] } : null;
};

export const attention: GpuKind = {
  cached: true,
  // (T271.3: a Qwen3.5's gate of the output, a matrix of the normed stream written as it is; T344: a Spark-X2.5's of
  // its heads too)
  // (T334.2: a Gemma 4's of its wide heads too)
  matrices: (plan) => ({ qkv: ["wq", "wk", "wv", "wq_wide", "wk_wide", "wv_wide"], ...(plan.matrices.wg ? { mix: ["wg"] } : plan.matrices.head_gate ? { mix: ["head_gate"] } : {}),
    join: ["wo", "wo_wide"] }),
  async block(m) {
    const { plan } = m, B = plan.batch, qDim = plan.heads * plan.headSize;
    // T271.2: the gate of a Qwen3.5's full-attention layers' output (T344: or of a Spark-X2.5's heads)
    const gating = gateOf(plan);
    const outputGate = gating ? { ...gating, pipeline: await within(pipelineOf(m, gating.code), "the output's gate"), gated: buffer(m, B * gating.rows * 4) } : null;
    return {
      states: [],
      // a layer's bind groups: q, k and v (T153: a bias of each, Qwen2's, or the norm of every head of q and of k,
      // Qwen3's, where the model has them; T154: GPT-2's biases), the gate of the output, o and its bias
      layer({ l, place, product, out, added }) {
        const b = m.block, V = m.weights.vectors;
        if (!V) throw new Error("missing vectors");
        // T334.1: the layer's heads (a Gemma 4's: of their own size, the wide ones' of the stacks named _wide, each layer at
        // its places in them; k and v of the layer whose keys and values it reads, where it is not its own)
        const { head, kvHeads, wide, stack, kept } = plan.shapes[l], named = <Name extends string>(name: Name) => (wide ? `${name}_wide` : name);
        // (T545: a layer's at its place among the attending layers, an LFM2's, which is its place in the stacks of q and k)
        const headNorm = (of: GPUBuffer, name: keyof Vectors, heads: number, at: number) =>
          (V[name] ? { group: bind(m, b.headNorm, [of, V[name], normShape(m, head, at * head, plan.eps), b.step]), heads } : null);
        const q = product(named("wq"), b.xb, b.q, false, stack), k = product(named("wk"), b.xb, b.k, false, kept), v = product(named("wv"), b.xb, b.v, false, kept);
        const biases = [added(b.q, "bq"), added(b.k, "bk"), added(b.v, "bv")].filter((x): x is Added => Boolean(x));
        // (T334.1: and a Gemma 4's norm of v's heads, by weights of ones)
        const headNorms = [headNorm(b.q, wide ? "qNormWide" : "qNorm", plan.heads, stack), headNorm(b.k, wide ? "kNormWide" : "kNorm", kvHeads, kept),
          b.ones && { group: bind(m, b.headNorm, [b.v, b.ones, normShape(m, head, 0, plan.eps), b.step]), heads: kvHeads }].filter((x): x is HeadNorm => Boolean(x));
        const gate = outputGate ? { into: product(outputGate.name, b.xb, outputGate.gated),
          group: bind(m, outputGate.pipeline, [b.xb, outputGate.gated, uniform(m, new Uint32Array(outputGate.size)), b.step]) } : null;
        const o = out(named("wo"), b.xb, stack), oBias = added(b.x, "bo"), flash = m.forms.attention.pipelines[head], quantizeAttention = b.quantizeHeads[head];
        // T153: as the CPU has it (forward.ts), the biases, then the norms of the heads, then RoPE; the attention over the
        // cache (block.ts's, as it is at the block: it grows), the gate, o
        return ({ pass, count, last, multiplied, quantized, biased, ffnNorm }) => {
          const cache = b.cache;
          if (!cache) throw new Error("missing cache");
          multiplied(q);
          multiplied(k);
          multiplied(v);
          if (gate) multiplied(gate.into);  // (T271.2: a Qwen3.5's gate of the output; T344: a Spark-X2.5's of its heads)
          biases.forEach(biased);
          for (const head of headNorms) dispatch(pass, b.headNorm, head.group, head.heads, count);
          dispatch(pass, b.rope, cache.rope[place], count);
          if (last) return true;  // the keys and values are all a prompt's token leaves
          // T154: GPT-NeoX's parallel residual: the FFN's norm of the layer's input, before o adds to it
          if (plan.parallel) ffnNorm();
          dispatch(pass, flash, cache.attention[place], plan.heads * Math.ceil(count / FLASH_Q_TILE));
          if (gate && outputGate) dispatch(pass, outputGate.pipeline, gate.group, Math.ceil(qDim / 64), count);
          quantized(quantizeAttention);
          multiplied(o);
          biased(oBias);
          return false;
        };
      },
      // T226: a token's. A model whose q, k and v are not ready for RoPE as their matrix leaves them (T153: Qwen2's
      // biases, Qwen3's norms of the heads) has the matrix write the three as they are into qkv (q's rows, then k's, then
      // v's), the prompt's ADD and HEAD_NORM change them there, and TOKEN_ROPE turns them into q and the cache. The biases
      // of a layer are one vector then, in the rows' order (one ADD for the three); k's heads are the rows after q's
      // T334.2: each layer of its own heads (a Gemma 4's: its wide ones' of the stacks named _wide, at their places in them;
      // and none of k and v where it reads another layer's keys and values, whose rows of q alone its matrix writes and
      // TOKEN_ROPE turns, the attention reading that layer's cache), and v's heads normed where the model has them so
      async tokens({ params, norm, layers }) {
        const { bq, bk, bv, qNorm } = plan.vectors, widest = widestHead(plan), kvDim = plan.kvHeads * plan.headSize;
        // (a layer's rows of q and of k and v, and of the three: q's alone where it reads another's keys and values)
        const sizes = layers.map((_, l) => {
          const { head, kvHeads, kept } = plan.shapes[l], qRows = plan.heads * head, kvRows = kept < 0 ? 0 : kvHeads * head;
          return { head, kvHeads, qRows, kvRows, rows: qRows + 2 * kvRows };
        });
        const byHead = (make: (head: number) => GPUBuffer) => Object.fromEntries([...new Set(sizes.map(({ head }) => head))].map((head) => [head, make(head)] as const));
        // (T261.4.2: the tiles' Params of each window the layers attend: 0 for every position, a Gemma 3's local layers'; T334.2:
        // and of each size of heads)
        const hasSinks = Boolean(plan.vectors.attnSinks);
        const flashes = new Map<string, GPUBuffer>();
        const flashOf = (window: number, head: number, kvHeads: number, sinkOffset = 0) => {
          const key = `${window} ${head} ${kvHeads} ${sinkOffset}`;
          let got = flashes.get(key);
          if (!got) {
            got = uniform(m, flashParams(plan.heads, kvHeads, head, window, plan.scoreSoftcap ?? 0, sinkOffset));
            flashes.set(key, got);
          }
          return got;
        };
        // (T547.2.4: split, v apart from q and k, of two packings: written after them into qkv, weights.ts's tokensLayout;
        // T547.3.2: and k apart from q, written after it, where the two are of two packings too)
        const vAt = m.weights.together?.vAt ?? 0, kAt = m.weights.together?.kAt ?? 0, split = vAt > 0;
        const u = { flash: layers.map((_, l) => flashOf(plan.windows[l] ?? 0, sizes[l].head, sizes[l].kvHeads, hasSinks ? plan.places[l] * plan.heads : 0)), o: byHead((head) => params(plan.dim, plan.heads * head)),
          qkv: layers.map((at, l) => params(sizes[l].rows, plan.dim, 0, at, plan.shapes[l].turned, sizes[l].head, sizes[l].kvHeads)),
          qk: split && !kAt ? layers.map((at) => params(qDim + kvDim, plan.dim, 0, at)) : [], kv: split ? layers.map((at) => params(kvDim, plan.dim, 0, at)) : [],
          q: kAt ? layers.map((at) => params(qDim, plan.dim, 0, at)) : [],
          // QUANTIZE's (n, xStride) of the attention's output
          quantizeAttention: byHead((head) => uniform(m, new Uint32Array([plan.heads * head, plan.heads * head, 0, 0]))) };
        let rope: GPUComputePipeline | null = null, qkv: GPUBuffer | null = null, qkvBias: GPUBuffer | null = null, biasShapes: GPUBuffer[] | null = null;
        if (bq || bk || bv || qNorm || split || plan.valueNorm) {
          rope = await within(validated(m, () => pipelineOf(m, ENGINE.TOKEN_ROPE)), "compiling a token's RoPE");
          qkv = buffer(m, (plan.heads + 2 * plan.kvHeads) * widest * 4);
        }
        if (bq || bk || bv) {
          const qkvRows = qDim + 2 * kvDim;
          qkvBias = buffer(m, plan.layers * qkvRows * 4, STORAGE | COPY_DST);
          const qkvParts: [{ at: number; size: number } | undefined, number][] = [[bq, qDim], [bk, kvDim], [bv, kvDim]];
          for (let l = 0; l < plan.layers; l++) {
            let at = l * qkvRows * 4;
            for (const [bias, rows] of qkvParts) {
              if (bias) copyIn(m, qkvBias, bias.at + l * bias.size * 4, bias.size * 4, at);
              at += rows * 4;
            }
          }
          biasShapes = layers.map((_, l) => uniform(m, new Uint32Array([qkvRows, l * qkvRows, 0, 0])));
        }
        // (T545.2: a layer's at its place among the attending layers, an LFM2's: its place in its stacks, stack and kept;
        // T334.2: of the layer's heads, and none of k's where it reads another's keys and values; v's by weights of ones)
        const headNorms = qNorm || plan.valueNorm ? layers.map((_, l) => {
          const { head, kvHeads, stack, kept } = plan.shapes[l];
          return { q: qNorm ? norm(stack * head, head, 0) : null, k: qNorm && kept >= 0 ? norm(kept * head, head, plan.heads) : null,
            v: plan.valueNorm && kept >= 0 ? norm(0, head, plan.heads + kvHeads) : null };
        }) : null;
        // (T271.3: a Qwen3.5's gate of its attending layers' output, from the normed stream: wg's Params a layer with its
        // norm, OUTPUT_GATE's size; T344: a Spark-X2.5's of its heads, head_gate's and HEAD_GATE's)
        const gated = outputGate ? { name: outputGate.name, rows: outputGate.rows, buffer: buffer(m, outputGate.rows * 4),
          params: layers.map((at) => params(outputGate.rows, plan.dim, 0, at)), size: uniform(m, new Uint32Array(outputGate.size)) } : null;
        return {
          // an attending layer l, at its place among the attending layers: q, k and v, RoPE into the cache, the attention, o
          step({ l, place, matrix, plain, joining, normed, ffnNorm, biased, bindAt, positions }) {
            const g = m.tokens, t = m.tokenAttention, b = m.block, W = m.weights, V = W.vectors, cache = b.cache;
            if (!g || !t || !V || !cache) throw new Error("missing token attention state");
            const { head, kvHeads, wide, stack } = plan.shapes[l], { qRows, rows } = sizes[l], named = <Name extends string>(name: Name) => (wide ? `${name}_wide` as const : name);
            const wo = W.matrices[named("wo")], angleTable = plan.local.includes(l) ? W.localAngleTable : W.angleTable;
            if (!wo || !angleTable) throw new Error("missing attention weights");
            const o = wo.pieces[0].layers[stack], attended = plain(g.att, u.quantizeAttention[head], qRows);
            const added = (to: GPUBuffer, bias: GPUBuffer, shape: GPUBuffer, n: number): Pass => [b.add, bind(m, b.add, [to, bias, shape, g.step]), Math.ceil(n / 64), 1];
            // where q, k and v go turned: q, and the cache at the Step's position (T261.4.2: a local layer by its own table)
            const turned: Entry[] = [[5, g.q], [6, cache.keys[place]], [7, cache.values[place]], [8, angleTable], [9, g.step]];
            const norms = headNorms?.[l];
            const splitPasses = (): Pass[] => {
              const { wq, wk, wv } = W.matrices;
              if (!qkv || !wv) throw new Error("missing split qkv buffers");
              const qkPasses = kAt
                ? (() => {
                    if (!wq || !wk) throw new Error("missing split wq/wk");
                    return [matrix("qkv", wq.pieces[0].layers[place], normed.input, u.q[l], qDim, [[5, { buffer: qkv, offset: 0, size: qDim * 4 }]]),
                      matrix("qkv", wk.pieces[0].layers[place], normed.input, u.kv[l], kvDim, [[5, { buffer: qkv, offset: kAt, size: kvDim * 4 }]])];
                  })()
                : [matrix("qkv", W.joined[l].qk, normed.input, u.qk[l], qDim + kvDim, [[5, qkv]])];
              return [...qkPasses, matrix("qkv", wv.pieces[0].layers[place], normed.input, u.kv[l], kvDim, [[5, { buffer: qkv, offset: vAt, size: kvDim * 4 }]])];
            };
            const gateMatrix = gated ? W.matrices[gated.name] : undefined;
            return [...normed.norm, ...normed.quantize,
              // T226: turned on the matrix's write (Llama: one dispatch), or written as they are where something comes before
              // RoPE: as the CPU has it and a prompt's block (T153), the biases, the norms of the heads of q and of k, RoPE
              ...(split ? splitPasses()
                : [matrix("qkv", W.joined[l][wide ? "qkvWide" : "qkv"], normed.input, u.qkv[l], rows, qkv ? [[5, qkv]] : turned)]),
              // (T271.3: a Qwen3.5's gate of the output, of the same normed stream; T344: a Spark-X2.5's of its heads)
              ...(gated && gateMatrix ? [matrix("mix", gateMatrix.pieces[0].layers[place], normed.input, gated.params[l], gated.rows, [[5, gated.buffer]])] : []),
              ...(qkv && qkvBias && biasShapes ? [added(qkv, qkvBias, biasShapes[l], qDim + 2 * kvDim)] : []),
              // (T334.2: a Gemma 4's norms of q's and k's heads of its wide ones' where they are, and of v's heads by ones)
              ...(qkv && norms ? ([[V[wide ? "qNormWide" : "qNorm"], norms.q, plan.heads], [V[wide ? "kNormWide" : "kNorm"], norms.k, kvHeads], [b.ones, norms.v, kvHeads]] satisfies
                [GPUBuffer | null | undefined, GPUBuffer | null, number][]).flatMap(([weights, shape, heads]): Pass[] =>
                (weights && shape ? [[b.headNorm, bind(m, b.headNorm, [qkv, weights, shape, g.step]), heads, 1]] : [])) : []),
              ...(qkv && rope ? [[rope, bindAt(rope, [[2, qkv], [3, u.qkv[l]], ...turned]), 1, 1]] satisfies Pass[] : []),
              // T154: GPT-NeoX's parallel residual: the FFN's norm of the layer's input, before o adds to it (into xb, which
              // q, k and v have read by now; a norm on the matrix's read would come too late: chooseTokens refuses the pair)
              ...(plan.parallel ? ffnNorm : []),
              ...attentionPasses(m, t.attention, { q: g.q, keys: cache.keys[place], values: cache.values[place], out: g.att, parts: t.parts, params: t.params,
                flash: u.flash[l], window: plan.windows[l] ?? 0, step: g.step, head, kvHeads, ...(V.attnSinks ? { sinks: V.attnSinks, sinkOffset: place * plan.heads } : {}) }, plan.heads, positions),
              ...(gated && outputGate ? [[outputGate.pipeline, bind(m, outputGate.pipeline, [g.att, gated.buffer, gated.size, g.step]), Math.ceil(qDim / 64), 1]] satisfies Pass[] : []),
              ...attended.quantize, ...joining(V.attentionPost, o, attended.input, u.o[head]), ...biased(g.h, "bo", l)];
          },
        };
      },
      // T545.2: an attending first layer: its q, k and v, its attention over position 0 (the cache's row 0, random) and
      // its own, o. As the CPU has it (forward.ts), the biases (Qwen2's; T154's), then the norms of the heads of q and k
      // (Qwen3's), then RoPE (all of a head, T154: a part of it, or none); the first layer's of each, where the model has them
      first() {
        return {
          copies() {},
          async then({ xn, pos, matmul, vectorOf, plus, rms, behind, row0, got, held }) {
            // (T334.2: of the first layer's heads, which a Gemma 4's are the model's: its first layer is a narrow one; the
            // angles of its table by the heads of that table's layers, device.ts's angleHeadsOf)
            const { headSize } = plan, local = plan.local.includes(0), half = angleHeadsOf(plan)[local ? 1 : 0] / 2, { turned } = plan.shapes[0];
            const floats = (address: number, n: number) => Float64Array.from(new Float32Array(m.memory.buffer, address, n));
            const [q, k, v] = ([["wq", "bq"], ["wk", "bk"], ["wv", "bv"]] satisfies [string, keyof Vectors][]).map(([name, bias]) => plus(matmul(name, xn), bias));
            // (T334.2: and a Gemma 4's v's heads normed by ones)
            const norms: [keyof Vectors | null, Float64Array][] = [["qNorm", q], ["kNorm", k], ...(plan.valueNorm ? [[null, v] satisfies [null, Float64Array]] : [])];
            for (const [name, x] of norms) {
              const weights = name ? vectorOf(name) : new Float64Array(headSize).fill(1);
              for (let at = 0; weights && at < x.length; at += headSize) x.set(rms(x.subarray(at, at + headSize), weights), at);
            }
            // (T261.4.2: a local layer's angles are of its own tables)
            const [cosAt, sinAt] = local ? [plan.localCos, plan.localSin] : [plan.cos, plan.sin];
            const cos = floats(cosAt + pos * half * 4, half), sin = floats(sinAt + pos * half * 4, half);
            const turn = (vector: Float64Array) => {
              for (let at = 0; at < vector.length; at += 2) {
                const i = (at % headSize) / 2;
                if (at % headSize >= turned) continue;
                const [x, y] = [vector[at], vector[at + 1]];
                vector[at] = x * cos[i] - y * sin[i];
                vector[at + 1] = x * sin[i] + y * cos[i];
              }
            };
            turn(q);
            turn(k);
            const keys = [row0[0], held(k, got[0])], values = [row0[1], held(v, got[1])];
            const sinks = vectorOf("attnSinks");
            const att = new Float64Array(qDim), group = plan.heads / plan.kvHeads;
            for (let head = 0; head < plan.heads; head++) {
              const kvAt = Math.floor(head / group) * headSize, at = head * headSize;
              const scores = keys.map((key) => {
                let sum = 0;
                for (let d = 0; d < headSize; d++) sum += q[at + d] * key[kvAt + d];
                return sum / Math.sqrt(headSize);
              });
              const sink = sinks ? sinks[head] : -Infinity;
              const top = Math.max(...scores, sink), weights = scores.map((score) => Math.exp(score - top));
              const total = weights[0] + weights[1] + (sinks ? Math.exp(sink - top) : 0);
              for (let d = 0; d < headSize; d++) att[at + d] = (weights[0] * values[0][kvAt + d] + weights[1] * values[1][kvAt + d]) / total;
            }
            // (T271.3: a Qwen3.5's gate of the output, of the normed stream; T344: a Spark-X2.5's of its heads, a value
            // a head)
            const gating = gateOf(plan);
            if (gating) {
              const gate = matmul(gating.name, xn), per = gating.size[1] || 1;
              att.forEach((value, i) => { att[i] = value / (1 + Math.exp(-gate[Math.floor(i / per)])); });
            }
            return { o: behind(plus(matmul("wo", att), "bo"), "attentionPost"), k, v, wrong: null };
          },
        };
      },
    };
  },
};
