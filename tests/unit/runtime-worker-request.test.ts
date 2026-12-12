import { describe, expect, it, vi } from "vitest";
import type { Asked, OfThisSite } from "../../src/runtime/contracts/messages.ts";

const STUB_MODEL: OfThisSite = {
  id: "tiny-lm",
  name: "Tiny LM",
  checkpoint: "tiny.bin",
  tokenizer: "tiny.tokenizer.bin",
  bytes: 1024,
  options: {},
};

function makeAsked(overrides: Partial<Asked> = {}): Asked {
  return {
    search: "",
    model: STUB_MODEL,
    load: 1,
    ...overrides,
  };
}

async function freshRequest() {
  vi.resetModules();
  return import("../../src/runtime/worker/request.ts");
}

describe("worker/request", () => {
  it("starts with clean defaults and exact expected runtime export surface", async () => {
    const req = await freshRequest();
    expect(req.threadsRequest).toBeUndefined();
    expect(req.gpuRequest).toBeUndefined();
    expect(req.root).toBeUndefined();
    expect(req.loadsAhead).toBeUndefined();
    expect(req.benching).toBe(false);
    expect(req.switchesNow()).toEqual([]);
    expect(req.activationsNow()).toBeUndefined();
    expect(Object.keys(req).sort()).toEqual([
      "activationsNow",
      "benching",
      "gpuRequest",
      "loadAsked",
      "loadsAhead",
      "root",
      "roundBegan",
      "roundsBegan",
      "roundsEnded",
      "switchesNow",
      "threadsFound",
      "threadsRequest",
    ]);
  });

  it("parses page switches, deduplicates entries, handles kernel=off, and stores request metadata", async () => {
    const req = await freshRequest();
    const ahead = [["kernels"], []];
    req.loadAsked(
      makeAsked({
        search: "?model=tiny-lm&without=relaxed,%20sampler,relaxed,,&kernel=off",
        threads: { fixed: 0, remembered: 2, hint: 8 },
        gpu: { remembered: { matrices: "DP4A" } },
        root: "https://site.test/app/",
        ahead,
      }),
    );

    expect(req.switchesNow()).toEqual(["relaxed", "sampler", "kernels"]);
    expect(req.threadsRequest).toEqual({ fixed: 0, remembered: 2, hint: 8 });
    expect(req.gpuRequest).toEqual({ remembered: { matrices: "DP4A" } });
    expect(req.root).toBe("https://site.test/app/");
    expect(req.loadsAhead).toEqual([["kernels"], []]);

    // Defensive copy prevents external mutation of loadsAhead
    ahead[0]?.push("mutated");
    expect(req.loadsAhead).toEqual([["kernels"], []]);
  });

  it("does not duplicate kernels when both without=kernels and kernel=off are present", async () => {
    const req = await freshRequest();
    req.loadAsked(makeAsked({ search: "?without=kernels&kernel=off" }));
    expect(req.switchesNow()).toEqual(["kernels"]);
  });

  it("parses valid activation modes on first load and ignores unknown modes", async () => {
    for (const mode of ["7", "7-out", "7-down", "8"] as const) {
      const req = await freshRequest();
      req.loadAsked(makeAsked({ search: `?activations=${mode}` }));
      expect(req.activationsNow()).toBe(mode);
    }

    const unknown = await freshRequest();
    unknown.loadAsked(makeAsked({ search: "?activations=99" }));
    expect(unknown.activationsNow()).toBeUndefined();
  });

  it("keeps first-load page switches and activations frozen while updating per-load fields", async () => {
    const req = await freshRequest();
    req.loadAsked(
      makeAsked({
        search: "?without=sampler&activations=7-out",
        threads: { hint: 4 },
        gpu: { remembered: { tokens: "gpu" } },
        root: "https://site.test/app/",
        ahead: [["int8"]],
      }),
    );

    req.loadAsked(
      makeAsked({
        search: "?without=int8&activations=8",
        load: 2,
      }),
    );
    expect(req.switchesNow()).toEqual(["sampler"]);
    expect(req.activationsNow()).toBe("7-out");
    expect(req.threadsRequest).toBeUndefined();
    expect(req.gpuRequest).toBeUndefined();
    expect(req.loadsAhead).toBeUndefined();
    expect(req.root).toBe("https://site.test/app/");

    // Empty root does not clobber existing root; non-empty root updates it
    req.loadAsked(makeAsked({ root: "", load: 3 }));
    expect(req.root).toBe("https://site.test/app/");
    req.loadAsked(makeAsked({ root: "https://other.test/", load: 4 }));
    expect(req.root).toBe("https://other.test/");
  });

  it("records threadsFound without mutating prior threadsRequest and rejects invalid counts", async () => {
    const req = await freshRequest();
    req.threadsFound(4);
    expect(req.threadsRequest).toEqual({ remembered: 4 });

    const initial = { fixed: 0, remembered: 0, hint: 8 };
    req.loadAsked(makeAsked({ threads: initial, gpu: { cpu: { GBps: 12 } } }));
    req.threadsFound(2);
    expect(req.threadsRequest).toEqual({ fixed: 0, remembered: 2, hint: 8 });
    expect(initial).toEqual({ fixed: 0, remembered: 0, hint: 8 });
    expect(req.gpuRequest).toEqual({ cpu: { GBps: 12 } });

    for (const bad of [0, -1, 1.5, Number.NaN, Number.POSITIVE_INFINITY]) {
      expect(() => req.threadsFound(bad)).toThrow(/positive integer/);
    }
  });

  it("manages benchmark round transitions, defensive copying, and idempotent cleanup", async () => {
    const req = await freshRequest();
    req.loadAsked(makeAsked({ search: "?without=sampler" }));
    const pageSwitchesRef = req.switchesNow();

    req.roundsBegan();
    expect(req.benching).toBe(true);
    expect(req.switchesNow()).toEqual(["sampler"]);

    const roundInput = [" kernels ", "", "int8"];
    req.roundBegan(roundInput);
    roundInput.push("mutated");
    expect(req.switchesNow()).toEqual(["kernels", "int8"]);

    // Empty round overrides non-empty page switches
    req.roundBegan([]);
    expect(req.switchesNow()).toEqual([]);

    // Mid-benchmark loadAsked does not clear benching or round switches
    req.loadAsked(makeAsked({ search: "?without=relaxed", threads: { fixed: 1 }, load: 2 }));
    expect(req.benching).toBe(true);
    expect(req.switchesNow()).toEqual([]);

    // Cleanup restores benching=false and exact page switches reference
    req.roundsEnded();
    expect(req.benching).toBe(false);
    expect(req.switchesNow()).toBe(pageSwitchesRef);

    // Calling roundsEnded again is idempotent
    req.roundsEnded();
    expect(req.benching).toBe(false);
    expect(req.switchesNow()).toBe(pageSwitchesRef);
  });
});
