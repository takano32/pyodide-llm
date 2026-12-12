import { afterEach, describe, expect, it, vi } from "vitest";
import {
  endSearch,
  PATH_ROUNDS,
  SEARCH_SECONDS,
  type SearchEngine,
  type TimedEngine,
  timedCell,
  timePrompts,
} from "../../src/runtime/forward/paths.ts";
import { REASONS } from "../../src/runtime/forward/reasons.ts";
import type { Side } from "../../src/runtime/forward/gpuside.ts";

type CallRecord = {
  tokens: number[];
  pos: number;
  side: Side;
  round: number;
};

type MockEngineOptions = {
  gpuReady: boolean;
  gpuWhyNot?: string | null;
  initialSide?: Side;
  ms: (side: Side, round: number) => number;
  took?: (side: Side, count: number, round: number) => number;
  failAt?: number;
  onClockAdvance: (delta: number) => void;
};

function createMockTimedEngine(options: MockEngineOptions): TimedEngine & { calls: CallRecord[] } {
  const { gpuReady, gpuWhyNot = null, initialSide = null, ms, took = () => 0, failAt = -1, onClockAdvance } = options;
  const calls: CallRecord[] = [];
  const roundsByKey = new Map<string, number>();
  let side: Side = initialSide;
  let gpuTokens = 0;

  return {
    calls,
    get gpuReady() {
      return gpuReady;
    },
    get gpuWhyNot() {
      return gpuWhyNot;
    },
    get gpuSide() {
      return side;
    },
    set gpuSide(value: Side) {
      side = value;
    },
    get gpuTokens() {
      return gpuTokens;
    },
    forwardMany(tokens: number[], pos: number) {
      const key = `${tokens.length}:${String(side)}`;
      const round = roundsByKey.get(key) ?? 0;
      roundsByKey.set(key, round + 1);
      calls.push({ tokens: [...tokens], pos, side, round });
      if (calls.length - 1 === failAt) {
        throw new Error("forwardMany boom");
      }
      onClockAdvance(ms(side, round));
      gpuTokens += took(side, tokens.length, round);
    },
  };
}

describe("forward/paths", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  describe("timedCell", () => {
    it("computes lower median, slowest, fastest, gpuTokens, and unsteady flag without mutating input", () => {
      const input = [
        { ms: 30, gpuTokens: 2 },
        { ms: 10, gpuTokens: 4 },
        { ms: 40, gpuTokens: 1 },
        { ms: 20, gpuTokens: 3 },
      ];
      const snapshot = input.map((r) => ({ ...r }));

      const cell = timedCell(input, 8);
      expect(cell).toEqual({
        speed: 400,
        low: 200,
        high: 800,
        gpuTokens: 3,
        unsteady: true,
      });
      expect(input).toEqual(snapshot);
    });

    it("handles single run and steady vs unsteady margins around BETTER (0.95)", () => {
      const single = timedCell([{ ms: 25, gpuTokens: 10 }], 5);
      expect(single).toEqual({
        speed: 200,
        low: 200,
        high: 200,
        gpuTokens: 10,
        unsteady: false,
      });

      const steady = timedCell(
        [
          { ms: 10, gpuTokens: 0 },
          { ms: 10.4, gpuTokens: 0 },
          { ms: 10.2, gpuTokens: 0 },
        ],
        8,
      );
      expect(steady.unsteady).toBe(false);

      const unsteady = timedCell(
        [
          { ms: 10, gpuTokens: 0 },
          { ms: 10.6, gpuTokens: 0 },
        ],
        8,
      );
      expect(unsteady.unsteady).toBe(true);
    });

    it("accepts zero ms boundary cleanly", () => {
      const cell = timedCell([{ ms: 0, gpuTokens: 0 }], 4);
      expect(cell.speed).toBe(Number.POSITIVE_INFINITY);
      expect(cell.unsteady).toBe(false);
    });

    it("rejects empty runs, invalid count, and malformed run metrics", () => {
      expect(() => timedCell([], 4)).toThrow(/at least one run/);
      for (const badCount of [0, -1, Number.NaN, Number.POSITIVE_INFINITY]) {
        expect(() => timedCell([{ ms: 10, gpuTokens: 0 }], badCount)).toThrow(/count must be a positive finite number/);
      }
      for (const badMs of [-0.1, Number.NaN, Number.POSITIVE_INFINITY]) {
        expect(() => timedCell([{ ms: badMs, gpuTokens: 0 }], 4)).toThrow(/run\.ms must be a non-negative finite number/);
      }
      for (const badTokens of [-1, Number.NaN, Number.POSITIVE_INFINITY]) {
        expect(() => timedCell([{ ms: 10, gpuTokens: badTokens }], 4)).toThrow(
          /run\.gpuTokens must be a non-negative finite number/,
        );
      }
    });
  });

  describe("timePrompts", () => {
    it("times CPU-only path when GPU is not ready and cycles words from position 0", () => {
      let now = 0;
      vi.spyOn(performance, "now").mockImplementation(() => now);
      const engine = createMockTimedEngine({
        gpuReady: false,
        gpuWhyNot: "no WebGPU adapter",
        ms: (_side, round) => (round === 0 ? 500 : 5),
        onClockAdvance: (delta) => {
          now += delta;
        },
      });

      const rows = timePrompts(engine, { words: [11, 22, 33], counts: [2, 5], rounds: 2 });
      expect(engine.calls).toHaveLength(2 * 3);
      expect(engine.calls.every((call) => call.side === "cpu" && call.pos === 0)).toBe(true);
      expect(engine.calls[engine.calls.length - 1]?.tokens).toEqual([11, 22, 33, 11, 22]);
      expect(rows).toHaveLength(2);
      expect(rows[0]).toMatchObject({
        what: "prompt",
        tokens: 2,
        chosen: { same: "cpu" },
        gpu: { skip: "no WebGPU adapter" },
      });
      expect(rows[1]?.cpu.speed).toBe(1000);
      expect(engine.gpuSide).toBeNull();
    });

    it("falls back to REASONS.notReady when GPU is not ready and engine gives no reason", () => {
      let now = 0;
      vi.spyOn(performance, "now").mockImplementation(() => now);
      const engine = createMockTimedEngine({
        gpuReady: false,
        gpuWhyNot: undefined,
        ms: () => 5,
        onClockAdvance: (delta) => {
          now += delta;
        },
      });

      const rows = timePrompts(engine, { words: [1], counts: [1], rounds: 1 });
      expect(rows[0]?.gpu).toEqual({ skip: REASONS.notReady });
    });

    it("interleaves chosen, cpu, and gpu sides across warm-up and PATH_ROUNDS when GPU is ready", () => {
      let now = 0;
      vi.spyOn(performance, "now").mockImplementation(() => now);
      const engine = createMockTimedEngine({
        gpuReady: true,
        ms: (side, round) => (round === 0 ? 900 : side === "cpu" ? 10 : 4),
        took: (side, count) => (side === "cpu" ? 0 : count),
        onClockAdvance: (delta) => {
          now += delta;
        },
      });

      const rows = timePrompts(engine, { words: [42], counts: [16] });
      expect(engine.calls).toHaveLength(3 * (PATH_ROUNDS + 1));
      expect(engine.calls.slice(0, 6).map((c) => c.side)).toEqual([null, "cpu", "gpu", null, "cpu", "gpu"]);
      expect(rows[0]?.chosen?.speed).toBe(4000);
      expect(rows[0]?.cpu.speed).toBe(1600);
      expect(rows[0]?.gpu.speed).toBe(4000);
      expect(rows[0]?.gpu.gpuTokens).toBe(16);
      expect(engine.gpuSide).toBeNull();
    });

    it("skips GPU cell when any measured GPU run takes fewer than count tokens, but ignores warm-up", () => {
      let now = 0;
      vi.spyOn(performance, "now").mockImplementation(() => now);

      const partial = createMockTimedEngine({
        gpuReady: true,
        gpuWhyNot: null,
        ms: () => 4,
        took: (side, count, round) => (side === "gpu" && round === 2 ? count - 1 : side === "cpu" ? 0 : count),
        onClockAdvance: (delta) => {
          now += delta;
        },
      });
      expect(timePrompts(partial, { words: [1], counts: [8], rounds: 3 })[0]?.gpu).toEqual({
        skip: REASONS.notEveryBlock,
      });

      const lost = createMockTimedEngine({
        gpuReady: true,
        gpuWhyNot: "device lost",
        ms: () => 4,
        took: (side, count, round) => (side === "gpu" && round === 1 ? 0 : side === "cpu" ? 0 : count),
        onClockAdvance: (delta) => {
          now += delta;
        },
      });
      expect(timePrompts(lost, { words: [1], counts: [8], rounds: 2 })[0]?.gpu).toEqual({
        skip: "device lost",
      });

      const warmOnly = createMockTimedEngine({
        gpuReady: true,
        ms: () => 4,
        took: (side, count, round) => (side === "gpu" && round === 0 ? 0 : side === "cpu" ? 0 : count),
        onClockAdvance: (delta) => {
          now += delta;
        },
      });
      expect(timePrompts(warmOnly, { words: [1], counts: [8], rounds: 2 })[0]?.gpu.skip).toBeUndefined();
    });

    it("handles empty counts and always resets gpuSide to null", () => {
      let now = 0;
      vi.spyOn(performance, "now").mockImplementation(() => now);
      const engine = createMockTimedEngine({
        gpuReady: false,
        initialSide: "gpu",
        ms: () => 5,
        onClockAdvance: (delta) => {
          now += delta;
        },
      });

      expect(timePrompts(engine, { words: [1], counts: [] })).toEqual([]);
      expect(engine.calls).toHaveLength(0);
      expect(engine.gpuSide).toBeNull();
    });

    it("restores gpuSide to null when forwardMany throws midway through a run", () => {
      let now = 0;
      vi.spyOn(performance, "now").mockImplementation(() => now);
      const engine = createMockTimedEngine({
        gpuReady: true,
        ms: () => 4,
        failAt: 4,
        onClockAdvance: (delta) => {
          now += delta;
        },
      });

      expect(() => timePrompts(engine, { words: [1], counts: [4], rounds: 2 })).toThrow("forwardMany boom");
      expect(engine.gpuSide).toBeNull();
    });

    it("clamps negative clock skew and gpuTokens counter resets safely", () => {
      let now = 100;
      vi.spyOn(performance, "now").mockImplementation(() => now);
      const engine = createMockTimedEngine({
        gpuReady: true,
        ms: () => -5,
        took: () => -10,
        onClockAdvance: (delta) => {
          now += delta;
        },
      });

      const rows = timePrompts(engine, { words: [1], counts: [4], rounds: 1 });
      expect(rows[0]?.cpu.gpuTokens).toBe(0);
      expect(rows[0]?.gpu).toEqual({ skip: REASONS.notEveryBlock });
    });

    it("fails fast on invalid words, rounds, or counts without executing forwardMany", () => {
      const engine = createMockTimedEngine({
        gpuReady: false,
        ms: () => 5,
        onClockAdvance: () => {},
      });

      expect(() => timePrompts(engine, { words: [], counts: [4] })).toThrow(/non-empty words/);
      for (const badRounds of [0, -1, 1.5, Number.NaN, Number.POSITIVE_INFINITY]) {
        expect(() => timePrompts(engine, { words: [1], counts: [4], rounds: badRounds })).toThrow(
          /rounds must be a positive integer/,
        );
      }
      for (const badCount of [0, -2, 2.5, Number.NaN]) {
        expect(() => timePrompts(engine, { words: [1], counts: [4, badCount] })).toThrow(
          /count must be a positive integer/,
        );
      }
      expect(engine.calls).toHaveLength(0);
    });
  });

  describe("endSearch", () => {
    it("exports SEARCH_SECONDS and runs write until search ends, then applies found threads", async () => {
      expect(SEARCH_SECONDS).toBe(120);
      let writes = 0;
      let applied: number | undefined;
      const engine: SearchEngine = {
        get searching() {
          return writes < 3;
        },
        threads: 4,
        async setThreads(count: number) {
          applied = count;
          return count;
        },
      };

      const result = await endSearch(engine, () => {
        writes += 1;
      });
      expect(result).toEqual({ threads: 4, found: 4, ended: true, generations: 3 });
      expect(applied).toBe(4);
    });

    it("returns immediately with zero generations when search is already complete", async () => {
      let writes = 0;
      const engine: SearchEngine = {
        searching: false,
        threads: 6,
        async setThreads(count: number) {
          return count - 1;
        },
      };

      const result = await endSearch(engine, () => {
        writes += 1;
      });
      expect(writes).toBe(0);
      expect(result).toEqual({ threads: 5, found: 6, ended: true, generations: 0 });
    });

    it("stops when the seconds budget is exhausted and reports ended: false", async () => {
      let now = 1000;
      vi.spyOn(performance, "now").mockImplementation(() => now);
      const engine: SearchEngine = {
        searching: true,
        threads: 2,
        async setThreads(count: number) {
          return count;
        },
      };

      const result = await endSearch(
        engine,
        () => {
          now += 1000;
        },
        { seconds: 2 },
      );
      expect(result).toEqual({ threads: 2, found: 2, ended: false, generations: 2 });
    });

    it("supports a zero-second budget without running any generation", async () => {
      let writes = 0;
      const engine: SearchEngine = {
        searching: true,
        threads: 3,
        async setThreads(count: number) {
          return count;
        },
      };

      const result = await endSearch(
        engine,
        () => {
          writes += 1;
        },
        { seconds: 0 },
      );
      expect(writes).toBe(0);
      expect(result).toEqual({ threads: 3, found: 3, ended: false, generations: 0 });
    });

    it("propagates errors from write and rejections from setThreads", async () => {
      let setCalls = 0;
      const engine: SearchEngine = {
        searching: true,
        threads: 4,
        async setThreads(count: number) {
          setCalls += 1;
          return count;
        },
      };

      await expect(
        endSearch(engine, () => {
          throw new Error("write failed");
        }),
      ).rejects.toThrow("write failed");
      expect(setCalls).toBe(0);

      const failingSetThreads: SearchEngine = {
        searching: false,
        threads: 4,
        async setThreads() {
          throw new Error("setThreads failed");
        },
      };
      await expect(endSearch(failingSetThreads, () => {})).rejects.toThrow("setThreads failed");
    });

    it("rejects invalid seconds values", async () => {
      const engine: SearchEngine = {
        searching: false,
        threads: 1,
        async setThreads(count: number) {
          return count;
        },
      };
      for (const badSeconds of [-1, Number.NaN, Number.POSITIVE_INFINITY]) {
        await expect(endSearch(engine, () => {}, { seconds: badSeconds })).rejects.toThrow(
          /seconds must be a non-negative finite number/,
        );
      }
    });
  });
});
