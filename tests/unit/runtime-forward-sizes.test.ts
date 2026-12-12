// tests/unit/runtime-forward-sizes.test.ts (T1733): Unit & resilience tests for src/runtime/forward/sizes.ts.
import { describe, expect, it } from "vitest";
import type { Layer, Plan } from "../../src/runtime/contracts/plan.ts";
import { LAYER_KINDS } from "../../src/runtime/forward/kinds.ts";
import { ATTENTION, type Formed, kindsHad, sizesOfForm, sizesOfPlan } from "../../src/runtime/forward/sizes.ts";

function makeLayer(overrides: Partial<Layer> = {}): Layer {
  return {
    kind: "attention",
    place: 0,
    rope: true,
    window: 0,
    local: false,
    head: 16,
    kv_heads: 2,
    rotary: 16,
    wide: false,
    stack: 0,
    double: false,
    ffn: 0,
    kept: 0,
    reads: 0,
    ...overrides,
  };
}

function makePlan(overrides: Partial<Plan> = {}): Plan {
  return {
    arch: "llama",
    dim: 64,
    hidden_dim: 128,
    n_layers: 2,
    n_heads: 4,
    n_kv_heads: 2,
    head_size: 16,
    vocab_size: 256,
    seq_len: 128,
    rotary: 16,
    parallel_residual: false,
    kv_start: 0,
    rms_norm_eps: 1e-5,
    shared_classifier: true,
    int8: true,
    relaxed: false,
    tensors: {},
    derived: {},
    outliers: [],
    linear: null,
    unturned: [],
    convolution: null,
    rotated: 0,
    half_kv: false,
    tiled: false,
    own_kinds: false,
    layers: [makeLayer({ place: 0, stack: 0, ffn: 0, kept: 0, reads: 0 }), makeLayer({ place: 1, stack: 1, ffn: 1, kept: 1, reads: 1 })],
    widths: { q: 64, kv: 32, linear: null, rotated: [64, 128] },
    activation: "silu",
    layer_norm: false,
    gated_ffn: true,
    value_norm: false,
    softcap: 0,
    score_softcap: 0,
    moe: null,
    sparse_attn: null,
    gated_residual: null,
    ngram_ple: null,
    ...overrides,
  };
}

describe("sizesOfForm & kindsHad", () => {
  it("computes standard attention sizes, rotated widths, and architecture gate flags", () => {
    const header = [64, 128, 3, 4, 2, 256, 512];
    const sizes = sizesOfForm(header, {}, LAYER_KINDS);

    expect(sizes.dim).toBe(64);
    expect(sizes.hidden).toBe(128);
    expect(sizes.heads).toBe(4);
    expect(sizes.kvHeads).toBe(2);
    expect(sizes.seqLen).toBe(512);
    expect(sizes.kinds).toEqual([ATTENTION, ATTENTION, ATTENTION]);
    expect(sizes.widths.q).toBe(64);
    expect(sizes.widths.kv).toBe(32);
    expect(sizes.widths.rotated).toEqual([64, 128]);
    expect(sizes.gate).toBe(false);
    expect(sizes.headGate).toBe(false);
    expect(kindsHad(sizes, LAYER_KINDS)).toEqual([{ kind: ATTENTION, count: 3 }]);

    // head_dim=0 falls back cleanly to dim / heads
    const zeroHeadDim = sizesOfForm(header, { head_dim: 0 }, LAYER_KINDS);
    expect(zeroHeadDim.widths.q).toBe(64);
    expect(zeroHeadDim.widths.kv).toBe(32);

    // Architecture gating flags
    const qwen35 = sizesOfForm(header, { arch: "qwen35" }, LAYER_KINDS);
    expect(qwen35.gate).toBe(true);
    expect(qwen35.headGate).toBe(false);

    const spark = sizesOfForm(header, { arch: "spark" }, LAYER_KINDS);
    expect(spark.gate).toBe(true);
    expect(spark.headGate).toBe(true);

    // Unknown arch falls back safely without throwing
    const unknownArch = sizesOfForm(header, { arch: "nonexistent-arch" }, LAYER_KINDS);
    expect(unknownArch.gate).toBe(false);
    expect(unknownArch.headGate).toBe(false);
  });

  it("handles wide heads, double FFN, MoE dims, and zero layers", () => {
    const header = [64, 128, 4, 4, 2, 256, 256];
    const form: Formed = {
      head_dim: 16,
      wide: { layers: [1, 3], head_dim: 32, kv_heads: 4 },
      double: [2],
      moe: {
        num_experts: 8,
        top_k: 2,
        expert_dim: 300,
        shared_dim: 384,
      },
    };
    const sizes = sizesOfForm(header, form, LAYER_KINDS);
    expect(sizes.widths.q).toBe(4 * 32); // 128
    expect(sizes.widths.kv).toBe(4 * 32); // 128
    expect(sizes.hidden).toBe(384); // max(2*128, 300, 384)
    expect(sizes.widths.rotated).toEqual([64, 128, 384]);

    // Zero layers edge case
    const zeroLayers = sizesOfForm([64, 128, 0, 4, 2, 256, 256], {}, LAYER_KINDS);
    expect(zeroLayers.kinds).toEqual([]);
    expect(kindsHad(zeroLayers, LAYER_KINDS)).toEqual([]);
  });

  it("rejects malformed headers and invalid form numeric bounds", () => {
    const goodHeader = [64, 128, 2, 4, 2, 256, 128];

    // Short header
    expect(() => sizesOfForm([64, 128, 2, 4, 2, 256], {}, LAYER_KINDS)).toThrow("at least 7 entries");
    // Non-positive dim or heads
    expect(() => sizesOfForm([0, 128, 2, 4, 2, 256, 128], {}, LAYER_KINDS)).toThrow("header.dim");
    expect(() => sizesOfForm([64, 128, 2, 0, 2, 256, 128], {}, LAYER_KINDS)).toThrow("header.heads");
    // Negative layers / hidden / kvHeads / seqLen
    expect(() => sizesOfForm([64, -1, 2, 4, 2, 256, 128], {}, LAYER_KINDS)).toThrow("header.hidden");
    expect(() => sizesOfForm([64, 128, -1, 4, 2, 256, 128], {}, LAYER_KINDS)).toThrow("header.layers");
    expect(() => sizesOfForm([64, 128, 2, 4, -1, 256, 128], {}, LAYER_KINDS)).toThrow("header.kvHeads");
    expect(() => sizesOfForm([64, 128, 2, 4, 2, 256, -1], {}, LAYER_KINDS)).toThrow("header.seqLen");

    // Invalid form.head_dim
    expect(() => sizesOfForm(goodHeader, { head_dim: -8 }, LAYER_KINDS)).toThrow("form.head_dim");
    expect(() => sizesOfForm(goodHeader, { head_dim: Number.NaN }, LAYER_KINDS)).toThrow("form.head_dim");
    expect(() => sizesOfForm(goodHeader, { head_dim: Number.POSITIVE_INFINITY }, LAYER_KINDS)).toThrow("form.head_dim");

    // Invalid form.wide
    expect(() =>
      sizesOfForm(goodHeader, { wide: { layers: [0], head_dim: 0 } }, LAYER_KINDS),
    ).toThrow("form.wide.head_dim");
    expect(() =>
      sizesOfForm(goodHeader, { wide: { layers: [0], head_dim: 32, kv_heads: -1 } }, LAYER_KINDS),
    ).toThrow("form.wide.kv_heads");

    // Invalid form.moe
    expect(() =>
      sizesOfForm(
        goodHeader,
        { moe: { num_experts: 4, top_k: 2, expert_dim: -16 } },
        LAYER_KINDS,
      ),
    ).toThrow("moe.expert_dim");
    expect(() =>
      sizesOfForm(
        goodHeader,
        { moe: { num_experts: 4, top_k: 2, expert_dim: 64, shared_dim: Number.NaN } },
        LAYER_KINDS,
      ),
    ).toThrow("moe.shared_dim");
  });
});

describe("sizesOfPlan", () => {
  it("matches sizesOfForm for equivalent configs and reflects double FFN, MoE, and gate tensors", () => {
    const plan = makePlan();
    const fromPlan = sizesOfPlan(plan);
    const fromForm = sizesOfForm([64, 128, 2, 4, 2, 256, 128], {}, LAYER_KINDS);

    expect(fromPlan.dim).toBe(fromForm.dim);
    expect(fromPlan.hidden).toBe(fromForm.hidden);
    expect(fromPlan.heads).toBe(fromForm.heads);
    expect(fromPlan.kvHeads).toBe(fromForm.kvHeads);
    expect(fromPlan.seqLen).toBe(fromForm.seqLen);
    expect(fromPlan.kinds).toEqual(fromForm.kinds);
    expect(fromPlan.widths).toEqual(fromForm.widths);

    // Double FFN + MoE + head_gate
    const gatedPlan = makePlan({
      layers: [makeLayer({ double: true }), makeLayer({ place: 1, stack: 1, ffn: 1 })],
      moe: { num_experts: 4, top_k: 2, expert_dim: 200, shared_dim: 320 },
      tensors: {
        head_gate: { kind: "float32", offset: 0, scales: 0, group: 0, shape: [2, 4] },
      },
    });
    const gatedSizes = sizesOfPlan(gatedPlan);
    expect(gatedSizes.hidden).toBe(320); // max(2*128, 200, 320)
    expect(gatedSizes.gate).toBe(true);
    expect(gatedSizes.headGate).toBe(true);

    // wg tensor enables gate without headGate
    const wgPlan = makePlan({
      tensors: {
        wg: { kind: "int8", offset: 0, scales: 64, group: 32, shape: [2, 64, 64] },
      },
    });
    const wgSizes = sizesOfPlan(wgPlan);
    expect(wgSizes.gate).toBe(true);
    expect(wgSizes.headGate).toBe(false);
  });

  it("rejects invalid numeric bounds in Plan", () => {
    expect(() => sizesOfPlan(makePlan({ dim: 0 }))).toThrow("plan.dim");
    expect(() => sizesOfPlan(makePlan({ hidden_dim: -4 }))).toThrow("plan.hidden_dim");
    expect(() => sizesOfPlan(makePlan({ n_heads: 0 }))).toThrow("plan.n_heads");
    expect(() => sizesOfPlan(makePlan({ n_kv_heads: -1 }))).toThrow("plan.n_kv_heads");
    expect(() => sizesOfPlan(makePlan({ seq_len: Number.NaN }))).toThrow("plan.seq_len");
    expect(() =>
      sizesOfPlan(makePlan({ moe: { num_experts: 4, top_k: 2, expert_dim: -1 } })),
    ).toThrow("moe.expert_dim");
  });
});
