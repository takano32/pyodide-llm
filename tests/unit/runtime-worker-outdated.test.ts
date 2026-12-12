// tests/unit/runtime-worker-outdated.test.ts (T1747): Unit & contract tests for src/runtime/worker/outdated.ts.
import { afterEach, describe, expect, it, vi } from "vitest";
import { updated } from "../../src/runtime/updated.ts";

const ORIGIN = "https://takano32.github.io";
const HERE = { origin: ORIGIN };
const WORKER_URL = `${ORIGIN}/pyodide-llm/_astro/worker.BwFFQ8AO.js`;

type FetchCall = { url: string; init: RequestInit };

async function loadFreshOutdated() {
  vi.resetModules();
  return import("../../src/runtime/worker/outdated.ts");
}

function makeProbe(
  handler: (url: string, init: RequestInit, index: number) => Promise<{ status: number }>,
  seconds?: number,
) {
  const calls: FetchCall[] = [];
  const fetch = (url: string, init: RequestInit) => {
    calls.push({ url, init });
    return handler(url, init, calls.length - 1);
  };
  return {
    calls,
    probe: seconds === undefined ? { fetch, here: HERE } : { fetch, here: HERE, seconds },
  };
}

function stubPostMessage() {
  const posted: unknown[] = [];
  vi.stubGlobal("postMessage", (message: unknown) => {
    posted.push(message);
  });
  return posted;
}

afterEach(() => {
  vi.unstubAllGlobals();
  vi.resetModules();
});

describe("runtime/worker/outdated built-file and module notifications", () => {
  it("notifies once on updated() failure without issuing any HEAD request", async () => {
    const posted = stubPostMessage();
    const { wentWithout, workerWentWithout } = await loadFreshOutdated();
    const { calls, probe } = makeProbe(async () => ({ status: 404 }));

    for (const nonUpdated of [new Error("500"), null, undefined, "updated", { kind: "other" }]) {
      expect(await wentWithout(nonUpdated, undefined, probe)).toBe(false);
    }
    expect(posted).toEqual([]);
    expect(calls).toHaveLength(0);

    expect(await wentWithout(updated(), undefined, probe)).toBe(true);
    expect(posted).toEqual([{ type: "updated" }]);
    expect(calls).toHaveLength(0);

    // Latched for the visit: subsequent calls return true without posting or probing again
    expect(await wentWithout(updated(), undefined, probe)).toBe(true);
    expect(await wentWithout(new Error("import failed"), WORKER_URL, probe)).toBe(true);
    expect(await workerWentWithout(undefined, WORKER_URL, probe)).toBe(true);
    expect(posted).toEqual([{ type: "updated" }]);
    expect(calls).toHaveLength(0);
  });

  it("notifies on 404 HEAD for _astro build URL and stays quiet for non-404, network errors, timeouts, or non-build URLs", async () => {
    const nonGoneStatuses = [200, 403, 500, 503];
    for (const status of nonGoneStatuses) {
      const posted = stubPostMessage();
      const { wentWithout } = await loadFreshOutdated();
      const { calls, probe } = makeProbe(async () => ({ status }));
      expect(await wentWithout(new Error("import failed"), WORKER_URL, probe)).toBe(false);
      expect(posted).toEqual([]);
      expect(calls).toHaveLength(1);
      expect(calls[0].init.method).toBe("HEAD");
      expect(calls[0].init.cache).toBe("no-store");
    }

    // Network rejection
    {
      const posted = stubPostMessage();
      const { wentWithout } = await loadFreshOutdated();
      const { calls, probe } = makeProbe(async () => {
        throw new Error("network down");
      });
      expect(await wentWithout(new Error("import failed"), WORKER_URL, probe)).toBe(false);
      expect(posted).toEqual([]);
      expect(calls).toHaveLength(1);
    }

    // Hanging request aborts on timeout
    {
      const posted = stubPostMessage();
      const { wentWithout } = await loadFreshOutdated();
      let seenSignal: AbortSignal | null | undefined = null;
      const { calls, probe } = makeProbe(
        (_url, init) =>
          new Promise((_resolve, reject) => {
            seenSignal = init.signal;
            init.signal?.addEventListener("abort", () => reject(new Error("aborted")), { once: true });
          }),
        0.02,
      );
      expect(await wentWithout(new Error("import failed"), WORKER_URL, probe)).toBe(false);
      expect(calls).toHaveLength(1);
      expect(seenSignal?.aborted).toBe(true);
      expect(posted).toEqual([]);
    }

    // Non-build URLs and empty/whitespace namers do not issue any fetch
    {
      const posted = stubPostMessage();
      const { wentWithout } = await loadFreshOutdated();
      const { calls, probe } = makeProbe(async () => ({ status: 404 }));
      for (const ignored of [
        "",
        "   ",
        "https://other.example.com/pyodide-llm/_astro/worker.js",
        `${ORIGIN}/src/runtime/worker/runtime.ts`,
        "file:///home/user/worker.js",
      ]) {
        expect(await wentWithout(new Error("import failed"), ignored, probe)).toBe(false);
      }
      expect(calls).toHaveLength(0);
      expect(posted).toEqual([]);
    }

    // 404 on matching _astro build URL notifies once
    {
      const posted = stubPostMessage();
      const { wentWithout } = await loadFreshOutdated();
      const { calls, probe } = makeProbe(async () => ({ status: 404 }));
      expect(await wentWithout(new Error("import failed"), WORKER_URL, probe)).toBe(true);
      expect(calls).toHaveLength(1);
      expect(posted).toEqual([{ type: "updated" }]);
    }
  });
});

describe("runtime/worker/outdated worker errors, deduplication, and cleanup", () => {
  it("ignores worker error events with a script message and probes when message is absent or empty", async () => {
    const posted = stubPostMessage();
    const { workerWentWithout } = await loadFreshOutdated();
    const { calls, probe } = makeProbe(async () => ({ status: 404 }));

    expect(await workerWentWithout({ message: "ReferenceError: x is not defined" }, WORKER_URL, probe)).toBe(false);
    expect(calls).toHaveLength(0);
    expect(posted).toEqual([]);

    expect(await workerWentWithout({}, "   ", probe)).toBe(false);
    expect(calls).toHaveLength(0);

    expect(await workerWentWithout({ message: "" }, WORKER_URL, probe)).toBe(true);
    expect(calls).toHaveLength(1);
    expect(posted).toEqual([{ type: "updated" }]);
  });

  it("deduplicates concurrent HEAD requests for the same namer and does not cache false results", async () => {
    const posted = stubPostMessage();
    const { wentWithout, workerWentWithout } = await loadFreshOutdated();
    let releaseFirst: ((res: { status: number }) => void) | null = null;
    const { calls, probe } = makeProbe((_url, _init, index) => {
      if (index === 0) {
        return new Promise((resolve) => {
          releaseFirst = resolve;
        });
      }
      return Promise.resolve({ status: 404 });
    });

    const p1 = workerWentWithout({}, WORKER_URL, probe);
    const p2 = workerWentWithout(undefined, WORKER_URL, probe);
    const p3 = wentWithout(new Error("import failed"), WORKER_URL, probe);
    expect(calls).toHaveLength(1);

    if (releaseFirst) releaseFirst({ status: 200 });
    expect(await Promise.all([p1, p2, p3])).toEqual([false, false, false]);
    expect(posted).toEqual([]);

    // In-flight entry was cleaned up and negative result was not cached -> next call probes again
    expect(await workerWentWithout({}, WORKER_URL, probe)).toBe(true);
    expect(calls).toHaveLength(2);
    expect(posted).toEqual([{ type: "updated" }]);
  });

  it("caps concurrent distinct in-flight probes and cleans them up after settlement", async () => {
    const posted = stubPostMessage();
    const { wentWithout } = await loadFreshOutdated();
    const resolvers: Array<(res: { status: number }) => void> = [];
    const { calls, probe } = makeProbe((_url, _init, index) => {
      if (index < 64) {
        return new Promise((resolve) => {
          resolvers.push(resolve);
        });
      }
      return Promise.resolve({ status: 404 });
    });

    const pending: Array<Promise<boolean>> = [];
    for (let i = 0; i < 65; i++) {
      pending.push(wentWithout(new Error("fail"), `${ORIGIN}/pyodide-llm/_astro/chunk.${i}.js`, probe));
    }

    // 65th distinct concurrent probe is dropped by MAX_IN_FLIGHT cap without starting a 65th fetch
    expect(calls).toHaveLength(64);
    expect(await pending[64]).toBe(false);

    for (const resolve of resolvers) resolve({ status: 200 });
    const first64 = await Promise.all(pending.slice(0, 64));
    expect(first64.every((v) => v === false)).toBe(true);
    expect(posted).toEqual([]);

    // After cleanup, a new probe is accepted and notifies on 404
    expect(await wentWithout(new Error("fail"), `${ORIGIN}/pyodide-llm/_astro/chunk.after.js`, probe)).toBe(true);
    expect(calls).toHaveLength(65);
    expect(posted).toEqual([{ type: "updated" }]);
  });
});

describe("runtime/worker/outdated postMessage and synchronous failure resilience", () => {
  it("handles missing or throwing postMessage without throwing or falsely latching noticed", async () => {
    const { wentWithout } = await loadFreshOutdated();

    // Missing postMessage
    vi.stubGlobal("postMessage", undefined);
    expect(await wentWithout(updated())).toBe(false);

    // Throwing postMessage
    vi.stubGlobal("postMessage", () => {
      throw new Error("worker closing");
    });
    expect(await wentWithout(updated())).toBe(false);

    // Once postMessage works again, notification succeeds
    const posted = stubPostMessage();
    expect(await wentWithout(updated())).toBe(true);
    expect(posted).toEqual([{ type: "updated" }]);
  });

  it("handles synchronous throws from probe fetch cleanly and cleans up in-flight tracking", async () => {
    const posted = stubPostMessage();
    const { wentWithout } = await loadFreshOutdated();
    let shouldThrow = true;
    const { calls, probe } = makeProbe(async () => {
      if (shouldThrow) throw new Error("sync-like failure");
      return { status: 404 };
    });

    // Also test a genuinely synchronous throw in fetch
    const syncProbe = {
      here: HERE,
      fetch: (_url: string, _init: RequestInit): Promise<{ status: number }> => {
        throw new Error("synchronous fetch failure");
      },
    };
    expect(await wentWithout(new Error("import failed"), WORKER_URL, syncProbe)).toBe(false);
    expect(posted).toEqual([]);

    shouldThrow = false;
    expect(await wentWithout(new Error("import failed"), WORKER_URL, probe)).toBe(true);
    expect(calls).toHaveLength(1);
    expect(posted).toEqual([{ type: "updated" }]);
  });
});
