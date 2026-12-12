// tests/unit/rag-worker-nonblocking.test.ts (T1290): Web Worker async RAG search & 0ms main-thread block check
import { describe, expect, it } from "vitest";
import {
  LocalRagStore,
  type RagWorkerSearchRequest,
  type RagWorkerTransport,
  searchOffMainThread,
} from "../../src/page/rag-panel.ts";

function buildLargeCorpusStore(docCount = 40, repeatsPerDoc = 12): LocalRagStore {
  const store = new LocalRagStore();
  for (let d = 0; d < docCount; d += 1) {
    const lines: string[] = [];
    for (let r = 0; r < repeatsPerDoc; r += 1) {
      lines.push(
        `Document ${d} section ${r}: WebGPU matrix kernel dispatch and OPFS checkpoint caching details.`,
      );
    }
    if (d === Math.floor(docCount / 2)) {
      lines.push("Unique target needle: subgroup reduction accelerates Q4_K matvec on Vulkan and Metal.");
    }
    store.addDocument(`manual_${d}.md`, lines.join("\n"), { chunkSize: 180, overlap: 30 });
  }
  return store;
}

describe("T1290 large-document RAG non-blocking worker execution", () => {
  it("dispatches large corpus search off the main thread with near-0ms synchronous dispatch latency", async () => {
    const workerStore = buildLargeCorpusStore(40, 10);
    expect(workerStore.getTotalStats().chunkCount).toBeGreaterThan(200);

    const listeners = new Set<(event: { data: unknown }) => void>();
    const transport: RagWorkerTransport = {
      postMessage(req: RagWorkerSearchRequest) {
        // Simulate asynchronous Web Worker execution off the main thread
        setTimeout(() => {
          const citations = workerStore.search(req.query, req.topK, req.mode);
          const payload = {
            data: {
              type: "rag_search_result" as const,
              requestId: req.requestId,
              citations,
            },
          };
          for (const fn of [...listeners]) fn(payload);
        }, 12);
      },
      addEventListener(_type, fn) {
        listeners.add(fn);
      },
      removeEventListener(_type, fn) {
        listeners.delete(fn);
      },
    };

    const dispatchStart = performance.now();
    const searchPromise = searchOffMainThread(transport, "subgroup reduction Q4_K matvec", {
      topK: 3,
      mode: "hybrid",
    });
    const syncDispatchMs = performance.now() - dispatchStart;

    // Main-thread synchronous dispatch must remain non-blocking (< 5ms)
    expect(syncDispatchMs).toBeLessThan(5);

    // Event loop remains responsive while worker search is in flight
    let heartbeatTicks = 0;
    const timer = setInterval(() => {
      heartbeatTicks += 1;
    }, 3);
    const hits = await searchPromise;
    clearInterval(timer);

    expect(heartbeatTicks).toBeGreaterThanOrEqual(1);
    expect(hits.length).toBe(3);
    expect(hits[0]?.snippet).toContain("subgroup reduction");
    expect(listeners.size).toBe(0);
  });

  it("supports AbortSignal cancellation without leaking worker listeners", async () => {
    const listeners = new Set<(event: { data: unknown }) => void>();
    const transport: RagWorkerTransport = {
      postMessage() {
        // Never responds
      },
      addEventListener(_type, fn) {
        listeners.add(fn);
      },
      removeEventListener(_type, fn) {
        listeners.delete(fn);
      },
    };
    const ac = new AbortController();
    const promise = searchOffMainThread(transport, "never resolves", { signal: ac.signal });
    expect(listeners.size).toBe(1);
    ac.abort();
    await expect(promise).rejects.toThrow("aborted");
    expect(listeners.size).toBe(0);
  });

  it("yields cooperatively across batches in searchChunkedAsync on large stores", async () => {
    const store = buildLargeCorpusStore(25, 10);
    let yields = 0;
    const hits = await store.searchChunkedAsync("subgroup reduction Q4_K matvec", 3, {
      batchSize: 32,
      yieldFn: async () => {
        yields += 1;
        await new Promise<void>((r) => setTimeout(r, 0));
      },
    });
    expect(yields).toBeGreaterThanOrEqual(2);
    expect(hits.length).toBe(3);
    expect(hits[0]?.snippet).toContain("subgroup reduction");
  });
});
