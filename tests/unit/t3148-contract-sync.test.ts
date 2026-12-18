// T3148.1.1: Automated contract & boundary tests for ffn.ts (!isGateAct across Norm x activation matrix),
// ARCHITECTURES <-> ffn.ts compatibility, and isPinnedRevision / findPartial revision boundaries.
import { describe, expect, it } from "vitest";
import { ARCHITECTURES } from "../../src/runtime/forward/architectures.ts";
import { gatedFfn, moeFfn, plainFfn } from "../../src/runtime/forward/ffn.ts";
import type { Core, Held } from "../../src/runtime/forward/kinds.ts";
import { findPartial, isPinnedRevision } from "../../src/runtime/kept/opfs.ts";

const VALID_SHA = "0123456789abcdef0123456789abcdef01234567";

function makeStubCore(opts: {
  activation: unknown;
  layerNorm?: boolean;
  gatedFfn?: boolean;
  hasPostNorm?: boolean;
  hasSubNorm?: boolean;
  classicActivation?: unknown;
  classicPostNorm?: boolean;
  omitReglu2?: boolean;
  moe?: boolean;
}) {
  const dim = 8;
  const hidden = 16;
  const S = 128;
  const F = new Float32Array(4096);
  const calls: string[] = [];
  const k: Record<string, (...args: number[]) => void> = {
    swiglu: () => { calls.push("swiglu"); },
    geglu: () => { calls.push("geglu"); },
    geglu_erf: () => { calls.push("geglu_erf"); },
    gelu: () => { calls.push("gelu"); },
    add: () => { calls.push("add"); },
    rms_norm: () => { calls.push("rms_norm"); },
    mul_mat_vec_f32: () => { calls.push("mul_mat_vec_f32"); },
  };
  if (!opts.omitReglu2) {
    k.reglu2 = () => { calls.push("reglu2"); };
  }
  const held = (name: string): Held => ({ rows: hidden, n: dim, kind: "f32", job: 0, ready: null, layer: () => [0], name } as unknown as Held);
  const floats = (name: string) => {
    if (name === "rms_ffn_post_weight") return opts.hasPostNorm ? 1024 : 0;
    if (name === "rms_ffn_sub_weight") return opts.hasSubNorm ? 2048 : 0;
    if (name === "b1") return 3072;
    if (name === "b2") return 3584;
    if (name === "moe_router") return opts.moe ? 512 : 0;
    return 0;
  };
  const core = {
    plan: {
      dim,
      hidden_dim: hidden,
      activation: opts.activation,
      layer_norm: Boolean(opts.layerNorm),
      gated_ffn: opts.gatedFfn ?? true,
      layers: [{ double: false, ffn: 0 }],
      moe: opts.moe
        ? { experts: 2, top_k: 1, shared: 0, expert_dim: hidden, shared_dim: 0, norm_topk: true }
        : null,
    },
    eps: 1e-5,
    k,
    room: { F },
    floats,
    matrix: (name: string) => held(name),
    at: { x: 0, xb: 32, xb2: 64, hb: 128, hb2: 256, moeLogits: 384, moeOut: 448 },
    S,
    matmuls: () => { calls.push("matmuls"); },
    extensions:
      opts.classicActivation !== undefined || opts.classicPostNorm !== undefined
        ? {
            classic: {
              ...(opts.classicActivation !== undefined ? { activation: opts.classicActivation } : {}),
              ...(opts.classicPostNorm !== undefined ? { postNorm: opts.classicPostNorm } : {}),
            },
          }
        : undefined,
  } as unknown as Core;
  return { core, calls };
}

describe("T3148.1.1: ffn.ts !isGateAct and Norm x activation matrix", () => {
  const normVariants = [
    { name: "rms_norm", layerNorm: false, hasPostNorm: false, hasSubNorm: false },
    { name: "layer_norm", layerNorm: true, hasPostNorm: false, hasSubNorm: false },
    { name: "post_norm", layerNorm: false, hasPostNorm: true, hasSubNorm: false },
    { name: "sub_norm", layerNorm: false, hasPostNorm: false, hasSubNorm: true },
    { name: "classic_post_norm", layerNorm: false, hasPostNorm: true, hasSubNorm: false, classicPostNorm: true },
  ] as const;

  it("accepts all supported gatedFfn activations across every norm variant and executes cleanly", () => {
    for (const norm of normVariants) {
      for (const act of ["silu", "gelu", "gelu_erf", "relu2", "xielu"] as const) {
        const { core, calls } = makeStubCore({
          activation: act,
          layerNorm: norm.layerNorm,
          hasPostNorm: norm.hasPostNorm,
          hasSubNorm: norm.hasSubNorm,
          classicPostNorm: "classicPostNorm" in norm ? norm.classicPostNorm : undefined,
        });
        const run = gatedFfn(core);
        run(0, 1);
        expect(calls).toContain("matmuls");
        expect(calls).toContain("add");
        if (norm.hasSubNorm) expect(calls).toContain("rms_norm");
        if (norm.hasPostNorm && !("classicPostNorm" in norm && norm.classicPostNorm)) {
          expect(calls).toContain("rms_norm");
        }
      }
    }
  });

  it("falls back to CPU reglu2InPlace in gatedFfn when act is relu2 and k.reglu2 is absent", () => {
    const { core, calls } = makeStubCore({ activation: "relu2", omitReglu2: true });
    core.room.F[core.at.hb / 4] = 3.0;
    core.room.F[core.at.hb2 / 4] = 2.0;
    const run = gatedFfn(core);
    run(0, 1);
    expect(calls).not.toContain("reglu2");
    expect(core.room.F[core.at.hb / 4]).toBeCloseTo(18.0, 5);
  });

  it("rejects every !isGateAct activation (including classic.activation override and Object.prototype keys) in gatedFfn and moeFfn", () => {
    const invalidActs = ["relu", "quick_gelu", "unknown", "", undefined, "toString", "constructor", "__proto__"];
    for (const norm of normVariants) {
      for (const bad of invalidActs) {
        expect(() =>
          gatedFfn(
            makeStubCore({
              activation: bad,
              layerNorm: norm.layerNorm,
              hasPostNorm: norm.hasPostNorm,
              hasSubNorm: norm.hasSubNorm,
            }).core,
          ),
        ).toThrow(/This engine has no gated FFN whose activation is /);

        expect(() =>
          moeFfn(
            makeStubCore({
              activation: bad,
              layerNorm: norm.layerNorm,
              hasPostNorm: norm.hasPostNorm,
              moe: true,
            }).core,
          ),
        ).toThrow(/This engine has no MoE FFN whose activation is /);
      }
    }

    // Regression guard: classic.activation override must be validated & dispatched, not ignored in favor of plan.activation
    expect(() =>
      gatedFfn(makeStubCore({ activation: "silu", classicActivation: "quick_gelu" }).core),
    ).toThrow(/This engine has no gated FFN whose activation is "quick_gelu"\./);
    expect(() =>
      gatedFfn(makeStubCore({ activation: "silu", classicActivation: "relu" }).core),
    ).toThrow(/This engine has no gated FFN whose activation is "relu"\./);

    const overrideOk = makeStubCore({ activation: "silu", classicActivation: "gelu" });
    gatedFfn(overrideOk.core)(0, 1);
    expect(overrideOk.calls).toContain("geglu");
    expect(overrideOk.calls).not.toContain("swiglu");
  });

  it("enforces plainFfn activation boundaries across supported and unsupported activations", () => {
    for (const okAct of ["gelu", "relu", "relu2", "xielu"] as const) {
      const { core, calls } = makeStubCore({ activation: okAct, gatedFfn: false, layerNorm: true });
      plainFfn(core)(0, 1);
      expect(calls).toContain("matmuls");
    }
    for (const badAct of ["silu", "gelu_erf", "quick_gelu", "toString", undefined]) {
      expect(() =>
        plainFfn(makeStubCore({ activation: badAct, gatedFfn: false, layerNorm: true }).core),
      ).toThrow(/This engine has no FFN without a gate whose activation is /);
    }
  });

  it("accepts every (layerNorm, gatedFfn, activation) combination declared in ARCHITECTURES", () => {
    for (const [arch, spec] of Object.entries(ARCHITECTURES)) {
      const { core } = makeStubCore({
        activation: spec.activation,
        layerNorm: spec.layerNorm,
        gatedFfn: spec.gatedFfn,
      });
      const make = spec.gatedFfn ? gatedFfn : plainFfn;
      expect(() => make(core), `ARCHITECTURES.${arch} (${spec.activation}, gated=${spec.gatedFfn})`).not.toThrow();
    }
  });
});

describe("T3148.1.1: isPinnedRevision & findPartial boundary contract", () => {
  it("accepts exact 40-character hexadecimal commit SHAs (lower, upper, mixed case)", () => {
    expect(isPinnedRevision(VALID_SHA)).toBe(true);
    expect(isPinnedRevision(VALID_SHA.toUpperCase())).toBe(true);
    expect(isPinnedRevision("aAbBcCdDeEfF01234567890123456789abcdef01")).toBe(true);
    expect(isPinnedRevision("0".repeat(40))).toBe(true);
    expect(isPinnedRevision("f".repeat(40))).toBe(true);
  });

  it("rejects branches, tags, short/long SHAs, non-hex chars, whitespace, query params, fragments, and paths", () => {
    const rejected = [
      "",
      "main",
      "master",
      "HEAD",
      "refs/heads/main",
      "refs/pr/42",
      "v1.0.0",
      "release-2026-12",
      VALID_SHA.slice(0, 7),
      VALID_SHA.slice(0, 8),
      VALID_SHA.slice(0, 39),
      `${VALID_SHA}0`,
      "a".repeat(64),
      `g${VALID_SHA.slice(1)}`,
      `${VALID_SHA.slice(0, 39)}z`,
      ` ${VALID_SHA}`,
      `${VALID_SHA} `,
      `${VALID_SHA}\n`,
      `\t${VALID_SHA}`,
      `${VALID_SHA}?download=true`,
      `${VALID_SHA}&raw=1`,
      `${VALID_SHA}#section`,
      `${VALID_SHA}/model.safetensors`,
      `../${VALID_SHA}`,
      `https://huggingface.co/owner/model/resolve/${VALID_SHA}/model.safetensors`,
    ];
    for (const rev of rejected) {
      expect(isPinnedRevision(rev), `expected reject for ${JSON.stringify(rev)}`).toBe(false);
    }
  });

  it("rejects non-string runtime values safely (including objects with spoofed toString)", () => {
    for (const value of [undefined, null, 0, 123, true, {}, [], { toString: () => VALID_SHA }]) {
      expect(isPinnedRevision(value as unknown as string)).toBe(false);
    }
  });

  it("short-circuits findPartial immediately for any unpinned revision", async () => {
    for (const rev of ["main", "v1.0.0", `${VALID_SHA}?x=1`, VALID_SHA.slice(0, 39)]) {
      const result = await findPartial("test-model", {
        converter: 1,
        repo: "owner/model",
        revision: rev,
        max_seq_len: 1024,
      });
      expect(result).toBeUndefined();
    }
  });
});
