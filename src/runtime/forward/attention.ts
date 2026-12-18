// forward/attention.ts (T375.3): the layers that attend over every position before them, and keep keys and values
// (cache.ts): every layer of a Llama, a Qwen2, a Qwen3, a GPT-2 and a GPT-NeoX, the full-attention layers of a Qwen3.5
// and the attention layers of an LFM2. A kind of layer of forward/kinds.ts's table; a module of src/runtime/forward.ts.
//
// What one of them has beside q, k, v and the output is read off the model's tensors: Qwen2's biases of q, k and v
// (bq), Qwen3's norms of every head of q and k (q_norm), a Qwen3.5's gate of the output (wg). Whether RoPE turns a
// layer's q and k is the plan's fact of that layer (T255: none of a GPT-2's, not the ones a SmolLM3 leaves alone).
// T261: and so are two more, which a Gemma 3's sliding-attention layers have: how many of the last positions a layer
// attends (window; 0: all of them), and whether RoPE turns it by the model's local tables. A layer with a window is
// handed the cache from its window's first position on, and the kernels that attend know of no window. T510.1: where
// the context is long enough, such a layer keeps only its window's positions, in a ring of the cache (cache.ts: each
// position twice, so that a window is one run of the ring, oldest first), and is handed that run.
// T331: a layer's heads may be of a size of their own (a Gemma 4's full-attention layers: 512 where the others' are
// 256), with its q, k, v, o and the norms of its heads in stacks of their own (the plan's facts of the layer: head,
// rotary, wide, stack), and the heads of v may be normalized (the plan's value_norm: an RMSNorm of a weight of ones).
// T330: a layer may compute no keys and values of its own and attend over another's (a Gemma 4's last layers: the
// plan's kept, -1, and reads, that layer's place): it multiplies by wq alone, and is handed that layer's ring or block
// of the cache, where it holds a place of no width. That layer comes before it, and has written this token's keys and
// values (and a block's: the layers take a block in turn).
// T342: a layer may gate each head of its output by a value of its own (a Spark-X2.5's head_gate: a matrix of a row a
// head, multiplied with q, k and v). The values go to the first of the frame's gate, are spread there over their heads
// (the last head's first, so that none is written over before it is read), and the kernel that gates a Qwen3.5's
// output value by value then gates every value of a head by the same one.
// T283: what wo reads may be normalized first (a BitNet b1.58's rms_att_sub_weight, of the attention's width).
import { BATCH, KIND } from "../jobs.ts";
import { alibiAttentionCpu, clipQkvInPlace, resolveAlibiSlopes } from "./classic-ops.ts";
import { aggregateKeyBlocksCpu, createCheckpointSparseIndexer, selectSparseBlocksCpu, sparseAttentionCpu } from "./sparse-attn.ts";
import type { Core, Kind, Layers, Product } from "./kinds.ts";
import type { Footprint } from "./memory.ts";
import type { Sizes } from "./sizes.ts";
import type { Layer } from "../contracts/plan.ts";

// T641.6: where a layer keeps its keys and values in the cache (cache.ts's hold()), of what the plan says of it: the
// values of a position's key, as many as of its value (T331: its own heads' kvHeads times; T330, 0: it reads another
// layer's and keeps none), and how many of the last positions it attends (T510.1, 0: all of them; a ring holds them
// where the context is long enough, memory.ts's ringPositions()). make() holds its places by it, of the plan's facts,
// and footprint() counts it (cached() below), of the facts the form says
const placeOf = ({ window, head, kv_heads, kept }: Pick<Layer, "window" | "head" | "kv_heads" | "kept">, fallback = 0) => ({ width: kept < 0 ? 0 : (kv_heads ?? fallback) * head, window });
// what the form says of a layer that attends, as the plan would (Python's engine/plan.py's layer_facts()): its window,
// one of the local layers' (T510.1); the size of its heads, the wide ones' (T331) or the form's (T124: dim / heads where
// it says none); whether it reads another's keys and values (T330: kept is -1 then, and any other number here)
export type CacheForm = Pick<Footprint, "head_dim" | "local" | "wide" | "kv_shared">;
const factOf = ({ head_dim, local, wide, kv_shared }: CacheForm, { dim, heads, kvHeads }: Sizes, l: number) => ({
  window: local?.layers.includes(l) ? local.window : 0,
  head: wide?.layers.includes(l) ? wide.head_dim : head_dim || dim / heads,
  kv_heads: wide?.layers.includes(l) ? (wide.kv_heads ?? kvHeads) : kvHeads,
  kept: kv_shared?.layers.includes(l) ? -1 : 0,
});

export const attention: Kind = {
  // T568.4: on the GPU (gpu/attention.ts): its matrices and vectors are an attending layer's (an LFM2's and a Qwen3.5's
  // are some of its layers), and a Qwen3.5's gate of the output is a matrix of them besides. T641.3: on the GPU alone
  // too, its q, k, v and o (and the gate) a layer (its keys and values are the cache's, which alone.ts counts apart).
  // T334.4: of the layer's own heads (a Gemma 4's wide ones), and no k nor v where it reads another's keys and values.
  // T344: a Spark-X2.5's gate of each head of the output is a matrix of them too, a row a head
  gpu: { names: ["wq", "wk", "wv", "wo", "wg", "head_gate", "bq", "bk", "bv", "qNorm", "kNorm", "attnSinks"], matrices: ["wg", "head_gate"],
    vectors: ({ heads }) => ({ attnSinks: ["attn_sinks", heads] }),
    alone: { matrices: (sizes, form, l) => {
      const { head, kv_heads, kept } = factOf(form, sizes, l), { dim, gate, headGate, heads } = sizes, q = heads * head, kv = kept < 0 ? 0 : kv_heads * head;
      return { wq: q * dim, wk: kv * dim, wv: kv * dim, wo: q * dim, ...(!gate ? {} : headGate ? { head_gate: heads * dim } : { wg: q * dim }) };
    } } },
  // a Qwen3.5's gate of the output beside q; and the scores of one token's attention, apart from its frame (tokens run
  // at once, each with scores of its own)
  frame: ({ gate, widths, seqLen, heads }) => ({ arrays: gate ? [["gate", widths.q * 4]] : [], apart: [["att", seqLen * heads * 4]] }),
  // the places of its layers (l: every one's number among the model's layers) in the cache, as the form says them
  cached: (sizes, form, layers) => {
    const places = layers.map((l) => placeOf(factOf(form, sizes, l)));
    return { widths: places.map(({ width }) => width), windows: places.map(({ window }) => window) };
  },
  make({ plan, eps, k, room, floats, matrix, at, S, matmuls, phase, cache, extensions }: Core, count: number, facts: Layer[] = []): Layers {
    const { n_heads: heads, n_kv_heads: defaultKvHeads, seq_len: seqLen } = plan, { q: qDim, kv: kvDim } = plan.widths;
    // kNow, vNow: this token's key and value in float32, before they go into the cache
    const { xb, xb2, q, kNow, vNow, gate, att, sparseQIndex, sparseSelected } = at;
    const A = seqLen * heads * 4, KF = kvDim * 4, QF = qDim * 4;
    // (T331: the tensors of the layers of the narrower heads, and of the wider, by the names of their stacks)
    // (T124: Qwen3 normalizes every head of q and k)
    const narrow = { wq: matrix("wq"), wk: matrix("wk"), wv: matrix("wv"), wo: matrix("wo"), qNorm: floats("q_norm"), kNorm: floats("k_norm") };
    const wider = facts.some(({ wide }) => wide)
      ? { wq: matrix("wq_wide"), wk: matrix("wk_wide"), wv: matrix("wv_wide"), wo: matrix("wo_wide"), qNorm: floats("q_norm_wide"), kNorm: floats("k_norm_wide") } : null;
    const bq = floats("bq"), bk = floats("bk"), bv = floats("bv");
    // T331: the weight of the norm of v's heads, ones, as wide as the widest head (0: no such norm)
    let ones = 0;
    if (plan.value_norm) {
      const widest = Math.max(...facts.map(({ head }) => head));
      ones = room.alloc(widest * 4);
      room.F.fill(1, ones / 4, ones / 4 + widest);
    }
    const cosTable = floats("freq_cis_real"), sinTable = floats("freq_cis_imag");
    const wg = matrix("wg");  // T229
    const headGate = matrix("head_gate");  // T342
    // T283: the norm of what wo reads (a BitNet's: the attention's width a layer; 0: none)
    const sub = floats("rms_att_sub_weight");
    if (sub && wider) throw new Error("This engine has no norm in front of wo of layers whose heads are wide.");
    // T261: the tables of the local layers (0: the model has none, and no layer of its plan says it is one)
    const localCos = floats("local_cis_real"), localSin = floats("local_cis_imag");
    // T3009.3: Optional Qwen4 Sparse Attention Indexer checkpoint weight stacks (0: absent)
    const indexerQ = floats("indexer_q"), indexerK = floats("indexer_k");
    const indexerQNorm = floats("indexer_q_norm"), indexerKNorm = floats("indexer_k_norm");
    const checkpointIndexer = plan.sparse_attn && indexerQ && indexerK
      ? createCheckpointSparseIndexer({
          getMemoryF32: () => room.F,
          qProjOff: indexerQ,
          kProjOff: indexerK,
          qNormOff: indexerQNorm,
          kNormOff: indexerKNorm,
          attendingLayers: count,
          seqLen,
          dim: plan.dim,
          indexHeads: plan.sparse_attn.index_heads,
          indexDim: plan.sparse_attn.index_dim,
          eps,
        })
      : null;
    // where these layers' keys and values are in the cache: the place-th layer's are the (first + place)-th (T510.1:
    // with each one's window, which a ring may hold)
    // (T331: and with each one's width of keys and values)
    const windows: number[] = [], widths: number[] = [];
    for (const fact of facts) {
      const { window, width } = placeOf(fact, defaultKvHeads);
      windows[fact.place] = window;
      widths[fact.place] = width;
    }
    const first = cache.hold(count, windows, widths);
    // the job (jobs.ts) of the attention of token t of a run, at position pos (T110: over float16 keys and values, or
    // float32; T612: with the scores capped, a Gemma 2's, the cap its ninth argument)
    const attnSinks = floats("attn_sinks");
    const cap = plan.score_softcap;
    const clipQkv = extensions?.classic?.clipQkv ?? plan.clip_qkv ?? 0;
    const alibiSlopesVec = resolveAlibiSlopes(extensions?.classic?.alibi, heads);
    const scores = attnSinks ? (cache.half ? KIND.attention_f16_sinks : KIND.attention_sinks)
      : cap ? (cache.half ? KIND.attention_f16_capped : KIND.attention_capped) : cache.half ? KIND.attention_f16 : KIND.attention;
    return {
      layer(a, { rope, window, local, head: headSize, kv_heads: kvHeads = defaultKvHeads, rotary, wide, stack, kept, reads }) {
        if (local && !localCos) throw new Error("The plan has a local layer and no RoPE tables of the local layers.");
        const cosOf = local ? localCos : cosTable, sinOf = local ? localSin : sinTable;
        // (T331: this layer's tensors, its place in their stacks, and its widths)
        if (wide && !wider) throw new Error("The plan has a wide layer and no wide attention tensors.");
        const { wq, wk, wv, wo, qNorm, kNorm } = wide && wider ? wider : narrow;
        const HS = headSize * 4, kvWidth = kvHeads * headSize;
        // (a Qwen3.5's gate of the attention's output is one more matrix of the same input)
        // (T330: a layer that reads another's keys and values multiplies by wq alone)
        const own = kept >= 0;
        const into: Product[] = !own ? [[wq, q, S, stack]]
          : wg ? [[wq, q, S, stack], [wk, kNow, S, kept], [wv, vNow, S, kept], [wg, gate, S, a]]
          : headGate ? [[wq, q, S, stack], [wk, kNow, S, kept], [wv, vNow, S, kept], [headGate, gate, S, a]] : [[wq, q, S, stack], [wk, kNow, S, kept], [wv, vNow, S, kept]];
        // (T342: the gates of count tokens' heads spread over the heads, and the attention's output gated by them)
        const gateHeads = (count: number) => {
          for (let t = 0; t < count; t++) {
            const F = room.F, g = (gate + t * S) / 4;
            for (let h = heads - 1; h >= 0; h--) F.fill(F[g + h], g + h * headSize, g + (h + 1) * headSize);
            k.gate(xb + t * S, xb + t * S, gate + t * S, qDim);
          }
        };
        const out: Product[] = [[wo, xb2, S, stack]];
        // this layer's ring (T510.1), or its index among the blocks of the cache that keep every position; and (T331)
        // the bytes of a position of its keys and values there
        // (T330: of the layer whose keys and values it reads)
        const ring = cache.ring(first + reads), index = cache.index(first + reads), KV = cache.row(first + reads);
        // token t's q, key and value at position pos, after the matmuls: biases, norms of the heads, RoPE
        const ready = (t: number, pos: number) => {
          const qt = q + t * S, kt = kNow + t * S, vt = vNow + t * S;
          if (bq) k.add(qt, bq + a * QF, qDim);
          if (bk && own) k.add(kt, bk + a * KF, kvDim);
          if (bv && own) k.add(vt, bv + a * KF, kvDim);
          if (clipQkv > 0) {
            clipQkvInPlace(room.F, qt / 4, qDim, clipQkv);
            if (own) {
              clipQkvInPlace(room.F, kt / 4, kvWidth, clipQkv);
              clipQkvInPlace(room.F, vt / 4, kvWidth, clipQkv);
            }
          }
          if (qNorm) {
            for (let h = 0; h < heads; h++) k.rms_norm(qt + h * HS, qt + h * HS, qNorm + stack * HS, headSize, eps);
            if (own) for (let h = 0; h < kvHeads; h++) k.rms_norm(kt + h * HS, kt + h * HS, kNorm + kept * HS, headSize, eps);
          }
          if (ones && own) for (let h = 0; h < kvHeads; h++) k.rms_norm(vt + h * HS, vt + h * HS, ones, headSize, eps);
          if (rope) {
            const cos = cosOf + pos * (headSize / 2) * 4, sin = sinOf + pos * (headSize / 2) * 4;
            k.rope(qt, cos, sin, heads, headSize, rotary);
            if (own) k.rope(kt, cos, sin, kvHeads, headSize, rotary);
          }
        };
        // T641.12: where a run's keys and values are, the one thing a ring and a block of the cache differ in. begun():
        // the first bytes of the keys and of the values (a ring's, which the cache places after make(), or the
        // block's, which moves as the cache grows); slotOf(): the bytes from them to position pos's; twice: the bytes
        // from that to its second place, where a ring holds every position twice (0: a block holds it once).
        // T510.1: the positions of the ring: position p at p mod size and at p mod size + size. A run may begin at 0,
        // or where the window of its first token is still in the ring: no further back than a block before the last
        // position written (what came after it has written over the ones before). T261.4: the last one the ring's own
        // (ring.latest), which the GPU's blocks write as well
        const size = ring ? ring.size : 0, twice = size * KV, offset = ring ? 0 : cache.offset(index);
        const slotOf = ring ? (pos: number) => (pos % size) * KV : (pos: number) => pos * KV;
        const begun = ring ? (count: number, pos0: number) => {
          if (pos0 !== 0 && pos0 < ring.latest - BATCH) {
            throw new Error(`A layer of this model keeps the keys and values of its last ${window} positions alone: position ${pos0} is too far back after ${ring.latest}.`);
          }
          ring.latest = pos0 === 0 ? pos0 + count - 1 : Math.max(ring.latest, pos0 + count - 1);
          return ring;
        } : () => {
          const { capacity } = cache;
          return { keys: cache.keys + capacity * offset, values: cache.values + capacity * offset };
        };
        return (count, pos0) => {
          const { keys, values } = begun(count, pos0);
          matmuls(xb, count, into);
          for (let t = 0; t < count; t++) {
            const pos = pos0 + t;
            ready(t, pos);
            if (!own) continue;
            // into the cache, at this token's position (and a ring's second place of it)
            const slot = slotOf(pos);
            cache.put(pos, keys + slot, values + slot, kNow + t * S, vNow + t * S, kvWidth);
            if (twice) cache.put(pos, keys + slot + twice, values + slot + twice, kNow + t * S, vNow + t * S, kvWidth);
          }
          // the keys and values of positions up to each token's are all there now: its own and the ones before it (a
          // ring's: every token's window, from where its first position is). The heads of every token go out as one
          // phase (T109).
          const sa = plan.sparse_attn;
          const saHook = extensions?.sparseAttn ?? null;
          if (sa && (saHook || checkpointIndexer) && !cache.half && !ring) {
            const F = room.F;
            const totalLen = pos0 + count;
            const kHeadMajor = new Float32Array(kvHeads * totalLen * headSize);
            const vHeadMajor = new Float32Array(kvHeads * totalLen * headSize);
            for (let p = 0; p < totalLen; p++) {
              const kBase = (keys + p * KV) / 4;
              const vBase = (values + p * KV) / 4;
              for (let kvh = 0; kvh < kvHeads; kvh++) {
                const dstOff = kvh * totalLen * headSize + p * headSize;
                const srcOff = kvh * headSize;
                for (let d = 0; d < headSize; d++) {
                  kHeadMajor[dstOff + d] = F[kBase + srcOff + d];
                  vHeadMajor[dstOff + d] = F[vBase + srcOff + d];
                }
              }
            }
            for (let t = 0; t < count; t++) {
              const pos = pos0 + t;
              const xbSlice = F.subarray((xb + t * S) / 4, (xb + t * S) / 4 + plan.dim);
              let qIdx: Float32Array;
              let kIdx: Float32Array;
              if (saHook) {
                qIdx = saHook.qIndex(a, xbSlice);
                kIdx = saHook.kIndex(a, pos);
              } else {
                if (!checkpointIndexer) throw new Error("missing checkpoint sparse indexer");
                const projected = checkpointIndexer.projectAndCache(a, pos, xbSlice);
                qIdx = projected.qIndex;
                kIdx = projected.kCache;
              }
              if (sparseQIndex) F.set(qIdx, (sparseQIndex + t * S) / 4);
              const kBlocks = aggregateKeyBlocksCpu(kIdx, pos, sa.index_dim, sa.block_size);
              const numBlocks = Math.ceil((pos + 1) / sa.block_size);
              const selected = selectSparseBlocksCpu(qIdx, kBlocks, numBlocks, sa.index_heads, sa.index_dim, sa.top_blocks);
              if (sparseSelected) {
                const selView = new Int32Array(room.U.buffer, sparseSelected + t * S, selected.length);
                selView.set(selected);
              }
              const qSlice = F.subarray((q + t * S) / 4, (q + t * S) / 4 + heads * headSize);
              const spOut = sparseAttentionCpu({
                q: qSlice,
                keys: kHeadMajor,
                values: vHeadMajor,
                selectedBlocks: selected,
                pos,
                seqLen: totalLen,
                nHeads: heads,
                nKvHeads: kvHeads,
                headSize,
                blockSize: sa.block_size,
              });
              F.set(spOut, (xb + t * S) / 4);
            }
          } else if (alibiSlopesVec && !cache.half) {
            const F = room.F;
            const sinksAt = attnSinks ? (attnSinks + a * heads * 4) / 4 : 0;
            for (let t = 0; t < count; t++) {
              const pos = pos0 + t;
              const from = window ? Math.max(0, pos + 1 - window) : 0;
              alibiAttentionCpu({
                out: F,
                outOff: (xb + t * S) / 4,
                q: F,
                qOff: (q + t * S) / 4,
                keys: F,
                values: F,
                keyOffOf: (p) => (keys + slotOf(p)) / 4,
                valOffOf: (p) => (values + slotOf(p)) / 4,
                from,
                pos,
                nHeads: heads,
                nKvHeads: kvHeads,
                headSize,
                slopes: alibiSlopesVec,
                scoreSoftcap: cap,
                attnSinks: attnSinks ? F : null,
                attnSinksOff: sinksAt,
              });
            }
          } else {
            const jobs = [];
            for (let t = 0; t < count; t++) {
              // (the first position this token attends: 0, or where its window begins; a ring's layers have a window)
              const from = window ? Math.max(0, pos0 + t + 1 - window) : 0, slot = slotOf(from);
              const sinksAt = attnSinks ? attnSinks + a * heads * 4 : 0;
              jobs.push([scores, xb + t * S, q + t * S, keys + slot, values + slot, att + t * A, pos0 + t - from, kvHeads, headSize, heads, 1, cap, sinksAt, 0]);
            }
            phase(jobs);
          }
          if (wg) for (let t = 0; t < count; t++) k.gate(xb + t * S, xb + t * S, gate + t * S, qDim);
          if (headGate) gateHeads(count);
          if (sub) for (let t = 0; t < count; t++) k.rms_norm(xb + t * S, xb + t * S, sub + a * QF, qDim, eps);
          matmuls(xb, count, out);
        };
      },
    };
  },
};
