import { afterEach, beforeAll, describe, expect, it, vi } from "vitest";

let rangesMod: typeof import("../../src/runtime/worker/ranges.ts");

beforeAll(async () => {
  if (typeof globalThis.self === "undefined") {
    Object.defineProperty(globalThis, "self", { value: globalThis, configurable: true });
  }
  rangesMod = await import("../../src/runtime/worker/ranges.ts");
});

afterEach(() => {
  vi.restoreAllMocks();
});

function makeStream(chunks: Uint8Array[], onCancel?: () => void): ReadableStream<Uint8Array> {
  let index = 0;
  return new ReadableStream<Uint8Array>({
    pull(controller) {
      if (index < chunks.length) {
        controller.enqueue(chunks[index++]);
      } else {
        controller.close();
      }
    },
    cancel() {
      onCancel?.();
    },
  });
}

describe("worker/ranges.ts", () => {
  const HF_URL = "https://huggingface.co/org/model/resolve/main/model.safetensors";
  const CUSTOM_URL = "https://cdn.example.com/model.safetensors";

  it("innerAbort propagates outer abort, handles pre-aborted signals, and detaches on done()", () => {
    const outer1 = new AbortController();
    const inner1 = rangesMod.innerAbort(outer1.signal);
    expect(inner1.signal.aborted).toBe(false);
    outer1.abort("cancelled");
    expect(inner1.signal.aborted).toBe(true);
    expect(inner1.signal.reason).toBe("cancelled");

    const outer2 = new AbortController();
    outer2.abort("already-stopped");
    const inner2 = rangesMod.innerAbort(outer2.signal);
    expect(inner2.signal.aborted).toBe(true);
    expect(inner2.signal.reason).toBe("already-stopped");

    const outer3 = new AbortController();
    const inner3 = rangesMod.innerAbort(outer3.signal);
    inner3.done();
    inner3.done();
    outer3.abort("after-done");
    expect(inner3.signal.aborted).toBe(false);
  });

  it("worthRetrying accepts 408 and integer 5xx only", () => {
    for (const status of [408, 500, 502, 503, 504, 599]) {
      expect(rangesMod.worthRetrying(status)).toBe(true);
    }
    for (const status of [200, 206, 400, 401, 404, 416, 429, 600, 500.5, Number.NaN, Number.POSITIVE_INFINITY, -500]) {
      expect(rangesMod.worthRetrying(status)).toBe(false);
    }
  });

  it("refused maps Hugging Face error codes, HTTP statuses, and custom URLs accurately", () => {
    const gated = rangesMod.refused(HF_URL, new Response("", { status: 401, headers: { "X-Error-Code": "GatedRepo" } }));
    expect(gated.kind).toBe("refused");
    expect(gated.again).toBe(false);
    expect(gated.message).toContain("is gated on huggingface.co");

    const badRev = rangesMod.refused(
      HF_URL,
      new Response("", { status: 404, headers: { "X-Error-Code": "RevisionNotFound" } }),
    );
    expect(badRev.message).toContain("has no revision main");
    expect(badRev.again).toBe(false);

    const commitUrl =
      "https://huggingface.co/org/model/resolve/0123456789abcdef0123456789abcdef01234567/weights.bin";
    const badCommit = rangesMod.refused(
      commitUrl,
      new Response("", { status: 404, headers: { "X-Error-Code": "EntryNotFound" } }),
    );
    expect(badCommit.message).toContain("or has no commit 0123456789abcdef0123456789abcdef01234567.");

    const badEntry = rangesMod.refused(
      HF_URL,
      new Response("", { status: 404, headers: { "X-Error-Code": "EntryNotFound" } }),
    );
    expect(badEntry.message).toContain("has no model.safetensors at main on huggingface.co.");

    const missingRepo = rangesMod.refused(HF_URL, new Response("", { status: 404 }));
    expect(missingRepo.message).toContain("has no public repository org/model");
    expect(missingRepo.again).toBe(false);

    const rateLimit = rangesMod.refused(HF_URL, new Response("", { status: 429 }));
    expect(rateLimit.message).toContain("fewer requests");
    expect(rateLimit.again).toBe(false);

    const serverErr = rangesMod.refused(HF_URL, new Response("", { status: 503 }));
    expect(serverErr.message).toContain("answered 503");
    expect(serverErr.again).toBe(true);

    const customErr = rangesMod.refused(CUSTOM_URL, new Response("", { status: 403 }));
    expect(customErr.message).toBe(`Could not fetch ${CUSTOM_URL}: 403`);
    expect(customErr.again).toBe(false);
  });

  it("fileSize and sized validate URL, status, and Content-Length boundaries", async () => {
    const ac = new AbortController();
    const fetchSpy = vi.spyOn(globalThis, "fetch");

    await expect(rangesMod.fileSize("   ", ac.signal)).rejects.toThrow("fileSize: url must be non-empty");
    expect(fetchSpy).not.toHaveBeenCalled();

    fetchSpy.mockResolvedValueOnce(new Response(null, { status: 200, headers: { "Content-Length": "4096" } }));
    await expect(rangesMod.fileSize(CUSTOM_URL, ac.signal)).resolves.toBe(4096);

    fetchSpy.mockResolvedValueOnce(new Response(null, { status: 500 }));
    await expect(rangesMod.fileSize(CUSTOM_URL, ac.signal)).rejects.toThrow(`Could not learn the size of ${CUSTOM_URL}: 500`);

    fetchSpy.mockResolvedValueOnce(new Response(null, { status: 405 }));
    await expect(rangesMod.fileSize(CUSTOM_URL, ac.signal)).rejects.toThrow(/rejected HTTP Range requests/);

    fetchSpy.mockResolvedValueOnce(new Response(null, { status: 200, headers: { "Content-Length": "12.5" } }));
    await expect(rangesMod.fileSize(CUSTOM_URL, ac.signal)).rejects.toThrow(/Content-Length via CORS/);

    // sized() reuses positive integer total without calling fetch, and queries fileSize() otherwise
    const already = { bytes: new Uint8Array([1, 2]), total: 100 };
    const kept = await rangesMod.sized(CUSTOM_URL, already, ac.signal);
    expect(kept).toBe(already);

    fetchSpy.mockResolvedValueOnce(new Response(null, { status: 200, headers: { "Content-Length": "256" } }));
    const resolved = await rangesMod.sized(CUSTOM_URL, { bytes: new Uint8Array([1]), total: Number.NaN }, ac.signal);
    expect(resolved.total).toBe(256);
  });

  it("fetchRange validates bounds/signal, handles 206 & 200 slicing with stream cancel, and retries transient errors", async () => {
    const fetchSpy = vi.spyOn(globalThis, "fetch");
    const ac = new AbortController();

    await expect(rangesMod.fetchRange("", 0, 10, ac.signal)).rejects.toThrow("fetchRange: url must be non-empty");
    await expect(rangesMod.fetchRange(CUSTOM_URL, -1, 10, ac.signal)).rejects.toThrow("invalid byte range");
    await expect(rangesMod.fetchRange(CUSTOM_URL, 10, 10, ac.signal)).rejects.toThrow("invalid byte range");
    await expect(rangesMod.fetchRange(CUSTOM_URL, 0, 1.5, ac.signal)).rejects.toThrow("invalid byte range");

    const aborted = new AbortController();
    aborted.abort(new Error("already-aborted"));
    await expect(rangesMod.fetchRange(CUSTOM_URL, 0, 10, aborted.signal)).rejects.toThrow("already-aborted");
    expect(fetchSpy).not.toHaveBeenCalled();

    // 206 Partial Content across multiple chunks
    const seenCounts: number[] = [];
    fetchSpy.mockResolvedValueOnce(
      new Response(makeStream([new Uint8Array([10, 11]), new Uint8Array([12, 13, 14])]), {
        status: 206,
        headers: { "Content-Range": "bytes 0-4/100" },
      }),
    );
    const part = await rangesMod.fetchRange(CUSTOM_URL, 0, 5, ac.signal, (n) => seenCounts.push(n));
    expect(Array.from(part.bytes)).toEqual([10, 11, 12, 13, 14]);
    expect(part.total).toBe(100);
    expect(seenCounts).toEqual([2, 3]);

    // 200 OK (server ignored Range): slices [3, 6) and cancels remainder
    const warnSpy = vi.spyOn(console, "warn").mockImplementation(() => {});
    let cancelled = false;
    const wholeStream = makeStream(
      [new Uint8Array([0, 1, 2, 3, 4]), new Uint8Array([5, 6, 7, 8, 9]), new Uint8Array([10, 11, 12])],
      () => {
        cancelled = true;
      },
    );
    fetchSpy.mockResolvedValueOnce(new Response(wholeStream, { status: 200, headers: { "Content-Length": "13" } }));
    const sliced = await rangesMod.fetchRange(CUSTOM_URL, 3, 6, ac.signal);
    expect(Array.from(sliced.bytes)).toEqual([3, 4, 5]);
    expect(sliced.total).toBe(13);
    expect(cancelled).toBe(true);
    expect(warnSpy).toHaveBeenCalledTimes(1);

    // Mid-stream failure rolls back counted bytes, then retries and succeeds
    const deltaLog: number[] = [];
    let attemptNum = 0;
    fetchSpy.mockImplementation(async () => {
      attemptNum++;
      if (attemptNum === 1) {
        let pulled = 0;
        const flaky = new ReadableStream<Uint8Array>({
          pull(controller) {
            if (pulled === 0) {
              pulled++;
              controller.enqueue(new Uint8Array([1, 2, 3]));
            } else {
              controller.error(new Error("connection reset"));
            }
          },
        });
        return new Response(flaky, { status: 206, headers: { "Content-Range": "bytes 0-3/10" } });
      }
      return new Response(makeStream([new Uint8Array([1, 2, 3, 4])]), {
        status: 206,
        headers: { "Content-Range": "bytes 0-3/10" },
      });
    });
    const retried = await rangesMod.fetchRange(CUSTOM_URL, 0, 4, ac.signal, (c) => deltaLog.push(c));
    expect(Array.from(retried.bytes)).toEqual([1, 2, 3, 4]);
    expect(deltaLog).toEqual([3, -3, 4]);
    expect(attemptNum).toBe(2);

    // Non-retryable 404 fails immediately on attempt 0
    let notFoundCalls = 0;
    fetchSpy.mockImplementation(async () => {
      notFoundCalls++;
      return new Response("", { status: 404 });
    });
    await expect(rangesMod.fetchRange(CUSTOM_URL, 0, 4, ac.signal)).rejects.toThrow(/404/);
    expect(notFoundCalls).toBe(1);

    // Null body throws explicit Error
    fetchSpy.mockResolvedValue(new Response(null, { status: 200 }));
    await expect(rangesMod.fetchRange(CUSTOM_URL, 0, 4, ac.signal)).rejects.toThrow("response has no body");
  });

  it("inOrder validates bounds, handles empty ranges, orders chunks, and aborts siblings on feed/short-part errors", async () => {
    const fetchSpy = vi.spyOn(globalThis, "fetch");
    const ac = new AbortController();

    await expect(rangesMod.inOrder("", 0, 10, () => {}, ac.signal)).rejects.toThrow("inOrder: url must be non-empty");
    await expect(rangesMod.inOrder(CUSTOM_URL, -1, 10, () => {}, ac.signal)).rejects.toThrow("invalid byte bounds");
    await expect(rangesMod.inOrder(CUSTOM_URL, 10, 5, () => {}, ac.signal)).rejects.toThrow("invalid byte bounds");

    // Empty range (start === size) returns without fetching
    const fedEmpty: Uint8Array[] = [];
    await rangesMod.inOrder(CUSTOM_URL, 16, 16, (b) => fedEmpty.push(b), ac.signal);
    expect(fedEmpty).toHaveLength(0);
    expect(fetchSpy).not.toHaveBeenCalled();

    // Normal single-part delivery with progress reporting
    const payload = new Uint8Array([10, 20, 30, 40, 50, 60]);
    fetchSpy.mockImplementation(async (_input, init) => {
      const rangeHeader = init?.headers && "Range" in init.headers ? String(init.headers.Range) : "";
      const match = /^bytes=(\d+)-(\d+)$/.exec(rangeHeader);
      const from = match ? Number(match[1]) : 0;
      const to = match ? Number(match[2]) + 1 : payload.length;
      return new Response(makeStream([payload.slice(from, to)]), {
        status: 206,
        headers: { "Content-Range": `bytes ${from}-${to - 1}/${payload.length}` },
      });
    });

    const received: number[] = [];
    const progress: number[] = [];
    await rangesMod.inOrder(
      CUSTOM_URL,
      2,
      6,
      (chunk) => {
        for (const b of chunk) received.push(b);
      },
      ac.signal,
      (total) => progress.push(total),
    );
    expect(received).toEqual([30, 40, 50, 60]);
    expect(progress).toEqual([6]);

    // Short part throws explicit Error
    fetchSpy.mockResolvedValueOnce(
      new Response(makeStream([new Uint8Array([1, 2])]), {
        status: 206,
        headers: { "Content-Range": "bytes 0-1/6" },
      }),
    );
    await expect(rangesMod.inOrder(CUSTOM_URL, 0, 6, () => {}, ac.signal)).rejects.toThrow(
      "gave 2 of the 6 bytes asked for at 0",
    );

    // Feed error aborts inner signal and propagates the converter's own error
    let capturedSignal: AbortSignal | undefined;
    fetchSpy.mockImplementationOnce(async (_input, init) => {
      if (init?.signal) capturedSignal = init.signal;
      return new Response(makeStream([new Uint8Array([1, 2, 3, 4])]), {
        status: 206,
        headers: { "Content-Range": "bytes 0-3/4" },
      });
    });
    await expect(
      rangesMod.inOrder(
        CUSTOM_URL,
        0,
        4,
        () => {
          throw new Error("converter rejected chunk");
        },
        ac.signal,
      ),
    ).rejects.toThrow("converter rejected chunk");
    expect(capturedSignal?.aborted).toBe(true);
  });

  it("diagnoseRangeError classifies refused and generic network errors", () => {
    const refused = rangesMod.refused(HF_URL, new Response("", { status: 404 }));
    const diagRefused = rangesMod.diagnoseRangeError(HF_URL, refused);
    expect(diagRefused.kind).toBe("refused");
    expect(diagRefused.message).toContain("org/model");

    const diagNet = rangesMod.diagnoseRangeError(CUSTOM_URL, new Error("socket hang up"));
    expect(diagNet.kind).toBe("network");
    expect(diagNet.message).toBe("socket hang up");

    const diagUnknown = rangesMod.diagnoseRangeError(CUSTOM_URL, null);
    expect(diagUnknown.kind).toBe("network");
    expect(diagUnknown.message).toContain(CUSTOM_URL);
  });
});
