// tests/gpu/token-extensions-dispatch-check.ts (T884.1.2):
// Mock-GPU verification that gpu/tokenrun.ts tokenPass() dispatches MoE (with dense_layers fallback),
// MXFP4 matvec, Sparse Attention, Gated Residuals, and Ergo per-dim residual passes accurately.
import assert from "node:assert/strict";
import fs from "node:fs";
import { runtime } from "../tree.ts";
import { tokenPass } from "../../src/runtime/gpu/tokenrun.ts";
import type { Model } from "../../src/runtime/gpu/device.ts";
import type { TokenForm } from "../../src/runtime/gpu/tokens.ts";

function fakeBuf(label: string): GPUBuffer {
  return { label, destroy() {} } as unknown as GPUBuffer;
}

function fakePipe(label: string): GPUComputePipeline {
  return {
    label,
    getBindGroupLayout() {
      return { label: `${label}:layout` } as unknown as GPUBindGroupLayout;
    },
  } as unknown as GPUComputePipeline;
}

function makeMockModel(opts: {
  withMoe?: boolean;
  withMxfp4?: boolean;
  withSparseAttn?: boolean;
  withGatedResidual?: boolean;
  withErgoResidual?: boolean;
}): { m: Model; form: TokenForm } {
  const createdUniforms: number[] = [];
  const device = {
    limits: { maxComputeWorkgroupsPerDimension: 65535 },
    createBuffer(desc: { size: number }) {
      createdUniforms.push(desc.size);
      return fakeBuf(`u:${desc.size}`);
    },
    createBindGroup(desc: { layout: unknown; entries: unknown[] }) {
      return { layout: desc.layout, entries: desc.entries } as unknown as GPUBindGroup;
    },
    queue: {
      writeBuffer() {},
    },
  } as unknown as GPUDevice;

  const pNorm = fakePipe("norm");
  const pAdd = fakePipe("add");
  const pQuant = fakePipe("quantize");
  const pAct = fakePipe("activation");
  const pEmbed = fakePipe("embed");
  const pSample = fakePipe("sample");
  const pGlu = fakePipe("glu");
  const pAddMat = fakePipe("addMat");
  const pRouter = fakePipe("moe_router");
  const pGateUp = fakePipe("moe_gate_up");
  const pDown = fakePipe("moe_down_accum");
  const pMxfp4 = fakePipe("mxfp4_matvec");
  const pIdx = fakePipe("sparse_indexer");
  const pSparse = fakePipe("sparse_attn");
  const pGatedRes = fakePipe("gated_residual");
  const pErgoRes = fakePipe("ergo_residual");

  const bufH = fakeBuf("h");
  const bufXb = fakeBuf("xb");
  const bufQ = fakeBuf("q");
  const bufAtt = fakeBuf("att");
  const bufGate = fakeBuf("gate");
  const bufFfnVec = fakeBuf("v_ffn");
  const bufAttVec = fakeBuf("v_att");

  const m = {
    device,
    owned: [],
    plan: {
      layers: 2,
      dim: 64,
      hidden: 128,
      heads: 4,
      kvHeads: 2,
      headSize: 16,
      seqLen: 64,
      eps: 1e-5,
      parallel: false,
      layerNorm: false,
      places: [0, 1],
      kinds: ["attention", "attention"],
      shapes: [{ double: false }, { double: false }],
      matrices: {
        w1: { rows: 128 },
        w2: { rows: 64 },
        w3: { rows: 128 },
      },
      vectors: {},
    },
    weights: {
      tables: {
        embedding: [{ values: fakeBuf("emb_v"), scales: null, first: 0, rows: 16 }],
        classifier: [{ values: fakeBuf("cls_v"), scales: null, first: 0, rows: 16 }],
      },
      vectors: {
        attention: bufAttVec,
        ffn: bufFfnVec,
      },
      matrices: {
        w1: { pieces: [{ layers: [[fakeBuf("w1_0"), null], [fakeBuf("w1_1"), null]] }] },
        w2: { pieces: [{ layers: [[fakeBuf("w2_0"), null], [fakeBuf("w2_1"), null]] }] },
        w3: { pieces: [{ layers: [[fakeBuf("w3_0"), null], [fakeBuf("w3_1"), null]] }] },
        ...(opts.withMoe
          ? {
              moe_router: { pieces: [{ layers: [[fakeBuf("moe_router"), null]] }] },
              moe_w1: { pieces: [{ layers: [[fakeBuf("moe_w1"), null]] }] },
              moe_w2: { pieces: [{ layers: [[fakeBuf("moe_w2"), null]] }] },
              moe_w3: { pieces: [{ layers: [[fakeBuf("moe_w3"), null]] }] },
            }
          : {}),
      },
      joined: [
        { gateUp: [fakeBuf("gu_0"), null] },
        { gateUp: [fakeBuf("gu_1"), null] },
      ],
    },
    block: {
      norm: pNorm,
      add: pAdd,
      quantize: pQuant,
      activation: pAct,
      cache: {
        capacity: 16,
        keys: [fakeBuf("k0"), fakeBuf("k1")],
        values: [fakeBuf("v0"), fakeBuf("v1")],
      },
      moe: opts.withMoe
        ? {
            moe: { experts: 4, top_k: 2, shared: 0, expert_dim: 64, shared_dim: 0, norm_topk: true, dense_layers: [0] },
            dim: 64,
            batch: 4,
            routerPipe: pRouter,
            ergoRouter: false,
            emptyBias: fakeBuf("empty_bias"),
            gateUpPipe: pGateUp,
            downAccumPipe: pDown,
            topkIdx: fakeBuf("topk_idx"),
            topkWeight: fakeBuf("topk_w"),
            expertHidden: fakeBuf("exp_h"),
            moeOut: fakeBuf("moe_out"),
          }
        : undefined,
      extensions:
        opts.withMxfp4 || opts.withSparseAttn || opts.withGatedResidual || opts.withErgoResidual
          ? {
              mxfp4: opts.withMxfp4 ? { matvecPipe: pMxfp4, matmulPipe: fakePipe("mxfp4_matmul") } : undefined,
              sparseAttn: opts.withSparseAttn
                ? {
                    spec: { block_size: 4, top_blocks: 2, index_heads: 2, index_dim: 8 },
                    blockIndexerPipe: pIdx,
                    sparseAttnPipe: pSparse,
                    blockScores: fakeBuf("b_scores"),
                    selectedBlocks: fakeBuf("b_sel"),
                    maxBlocks: 16,
                  }
                : undefined,
              gatedResidual: opts.withGatedResidual
                ? {
                    spec: { streams: 4, init_gate: 0.1 },
                    mixPipe: pGatedRes,
                    streamsOut: fakeBuf("streams_out"),
                  }
                : undefined,
              ergoResidual: opts.withErgoResidual ? { residualPipe: pErgoRes } : undefined,
              bindings: {
                mxfp4: opts.withMxfp4
                  ? { blocksBuf: fakeBuf("mx_b"), scalesBuf: fakeBuf("mx_s"), rows: 64, cols: 64, addResidual: true }
                  : undefined,
                sparseAttn: opts.withSparseAttn
                  ? { qIndexBuf: fakeBuf("qi"), kBlocksBuf: fakeBuf("kb") }
                  : undefined,
                gatedResidual: opts.withGatedResidual
                  ? { streamsIn: fakeBuf("s_in"), betaBuf: fakeBuf("beta"), mixBuf: fakeBuf("mix") }
                  : undefined,
                ergoResidual: opts.withErgoResidual
                  ? { normOutBuf: fakeBuf("ergo_norm"), gateBuf: fakeBuf("ergo_gate"), useSigmoid: true }
                  : undefined,
              },
            }
          : undefined,
    },
    tokens: {
      embed: pEmbed,
      sample: pSample,
      h: bufH,
      xb: bufXb,
      q: bufQ,
      att: bufAtt,
      gate: bufGate,
      up: null,
      xq: fakeBuf("xq"),
      xs: fakeBuf("xs"),
      step: fakeBuf("step"),
      state: fakeBuf("state"),
      logits: fakeBuf("logits"),
      probs: fakeBuf("probs"),
      order: fakeBuf("order"),
      chosen: fakeBuf("chosen"),
      randoms: fakeBuf("randoms"),
      settings: fakeBuf("settings"),
      u: {
        embed: [fakeBuf("u_emb")],
        norm: [fakeBuf("u_n0"), fakeBuf("u_n1")],
        gateUp: [fakeBuf("u_gu0"), fakeBuf("u_gu1")],
        down: { 128: fakeBuf("u_down") },
        quantizeGate: { 128: fakeBuf("u_qg") },
        quantizeNormed: fakeBuf("u_qn"),
        hidden: { 128: fakeBuf("u_hid") },
      },
      kinds: {
        attention: {
          step() {
            return [];
          },
        },
      },
    },
  } as unknown as Model;

  const form = {
    name: "mock-float",
    dp4a: false,
    subgroups: false,
    pipes: { glu: pGlu, add: pAddMat },
  } as unknown as TokenForm;

  return { m, form };
}

function labelsOf(passes: ReturnType<typeof tokenPass>): string[] {
  return passes.map(([pipe]) => (pipe as unknown as { label: string }).label);
}

// 1. Standard dense model -> 0 extension passes
{
  const { m, form } = makeMockModel({});
  const labels = labelsOf(tokenPass(m, form, { head: false, embed: false, positions: 16 }));
  assert.deepEqual(labels, ["glu", "addMat", "glu", "addMat"], "dense 2-layer FFN passes");
}

// 2. MoE with dense_layers=[0] -> layer 0 dense, layer 1 MoE (norm + router + gateUp + downAccum)
{
  const { m, form } = makeMockModel({ withMoe: true });
  const labels = labelsOf(tokenPass(m, form, { head: false, embed: false, positions: 16 }));
  assert.deepEqual(
    labels,
    ["glu", "addMat", "norm", "moe_router", "moe_gate_up", "moe_down_accum"],
    "MoE dense_layers=[0] must dispatch dense on L0 and 3-pass MoE on L1",
  );
}

// 3. MXFP4 decode matvec + Sparse Attn + Gated Residuals + Ergo per-dim residual
{
  const { m, form } = makeMockModel({
    withMxfp4: true,
    withSparseAttn: true,
    withGatedResidual: true,
    withErgoResidual: true,
  });
  const passes = tokenPass(m, form, { from: 0, to: 1, head: false, embed: false, positions: 16 });
  const labels = labelsOf(passes);
  assert.deepEqual(
    labels,
    ["sparse_indexer", "sparse_attn", "norm", "mxfp4_matvec", "gated_residual", "ergo_residual"],
    "Single-layer decode must dispatch Sparse Attn -> MXFP4 matvec -> Gated Residual -> Ergo Residual",
  );
  // Check workgroup dimensions for gated_residual (dy = streams = 4) and ergo_residual (1, 1)
  const gatedPass = passes[4];
  assert.equal(gatedPass[2], 1, "gated_residual dx = ceil(64/64)");
  assert.equal(gatedPass[3], 4, "gated_residual dy = streams");
  const ergoPass = passes[5];
  assert.equal(ergoPass[2], 1, "ergo_residual dx = 1");
  assert.equal(ergoPass[3], 1, "ergo_residual dy = 1");
}


// 4. T884.2: Verify gpufit.ts / engine.ts allow routed MoE & extensions on GPU, and block.ts dispatches extensions
{
  const engineSrc = fs.readFileSync(runtime("forward/engine.ts"), "utf8");
  assert.ok(!engineSrc.includes("|| plan.moe"), "engine.ts must no longer block all plan.moe via extras");
  const gpufitSrc = fs.readFileSync(runtime("forward/gpufit.ts"), "utf8");
  assert.ok(gpufitSrc.includes("shape.moe.shared > 0"), "gpufit.ts must gate only unsupported shared-expert MoE");
  const blockSrc = fs.readFileSync(runtime("gpu/block.ts"), "utf8");
  assert.ok(!blockSrc.includes("void extensions"), "block.ts must not contain dead void extensions");
  assert.ok(blockSrc.includes("sparseAttnPasses(") && blockSrc.includes("gatedResidualPass(") && blockSrc.includes("ergoResidualPass(") && blockSrc.includes("mxfp4MatmulPass("),
    "block.ts must dispatch sparseAttnPasses, gatedResidualPass, ergoResidualPass, and mxfp4MatmulPass");
}

console.log("token-extensions-dispatch-check: ok (dense, MoE dense_layers, MXFP4 matvec, Sparse Attn, Gated Residuals, Ergo residual decode dispatches verified)");
