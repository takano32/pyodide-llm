// tests/unit/runtime-worker-head.test.ts (T1743): Unit & contract tests for src/runtime/worker/head.ts.
import { describe, expect, it } from "vitest";
import { fetchHead, type HeadSource, hfResolveUrl, MAX_HEAD_BYTES } from "../../src/runtime/worker/head.ts";

function makeSource(overrides: Partial<HeadSource> = {}): HeadSource {
  return {
    repo: "org/model-v1",
    revision: "abc1234",
    head: { file: "joint_head.safetensors", config: "joint_head_config.json" },
    ...overrides,
  };
}

function makeTrackedResponse(bodyBytes: Uint8Array<ArrayBuffer>, status: number, headers?: Record<string, string>) {
  let cancelled = false;
  const stream = new ReadableStream<Uint8Array>({
    start(controller) {
      if (bodyBytes.byteLength > 0) controller.enqueue(bodyBytes);
      controller.close();
    },
    cancel() {
      cancelled = true;
    },
  });
  return {
    response: new Response(stream, { status, headers }),
    get cancelled() {
      return cancelled;
    },
  };
}

describe("hfResolveUrl validation", () => {
  it("builds canonical Hugging Face resolve URLs for valid inputs", () => {
    expect(hfResolveUrl("org/model", "main", "joint_head.safetensors")).toBe(
      "https://huggingface.co/org/model/resolve/main/joint_head.safetensors",
    );
    expect(hfResolveUrl("org/model", "a1b2c3", "heads/v1/joint_head.safetensors")).toBe(
      "https://huggingface.co/org/model/resolve/a1b2c3/heads/v1/joint_head.safetensors",
    );
    expect(MAX_HEAD_BYTES).toBe(1024 * 1024 * 1024);
  });

  it("rejects malformed repos, revisions, and path-traversal file paths", () => {
    for (const badRepo of ["", "noslash", "a/b/c", "../evil", "org/bad repo", "org/model?x=1"]) {
      expect(() => hfResolveUrl(badRepo, "main", "head.bin")).toThrow("Invalid Hugging Face repo");
    }
    for (const badRev of ["", ".", "..", "main/branch", "rev#frag", "rev space"]) {
      expect(() => hfResolveUrl("org/model", badRev, "head.bin")).toThrow("Invalid Hugging Face revision");
    }
    for (const badFile of ["", "/abs.bin", "../secret.bin", "sub/../head.bin", "a\\b.bin", "f.bin?x=1", "a//b.bin"]) {
      expect(() => hfResolveUrl("org/model", "main", badFile)).toThrow("Invalid head file path");
    }
  });
});

describe("fetchHead normal paths and AbortSignal handling", () => {
  it("fetches weights only when config is omitted", async () => {
    const payload = new Uint8Array([1, 2, 3, 4]);
    const requested: string[] = [];
    const fetchStub: typeof fetch = async (input) => {
      requested.push(String(input));
      return new Response(payload, { status: 200 });
    };

    const result = await fetchHead(makeSource({ head: { file: "head.safetensors" } }), fetchStub);
    expect(requested).toEqual(["https://huggingface.co/org/model-v1/resolve/abc1234/head.safetensors"]);
    expect(result.bytes).toEqual(payload);
    expect(result.meta).toEqual({ file: "head.safetensors", bytes: 4 });
  });

  it("fetches weights and JSON config and forwards AbortSignal", async () => {
    const payload = new Uint8Array([10, 20, 30]);
    const controller = new AbortController();
    const seenSignals: Array<AbortSignal | null | undefined> = [];
    const fetchStub: typeof fetch = async (input, init) => {
      seenSignals.push(init?.signal);
      if (String(input).endsWith(".json")) {
        return new Response(JSON.stringify({ width: 512, layers: 2 }), { status: 200 });
      }
      return new Response(payload, { status: 200 });
    };

    const result = await fetchHead(makeSource(), fetchStub, controller.signal);
    expect(result.bytes).toEqual(payload);
    expect(result.meta).toEqual({
      file: "joint_head.safetensors",
      bytes: 3,
      config: { width: 512, layers: 2 },
    });
    expect(seenSignals).toEqual([controller.signal, controller.signal]);
  });

  it("aborts cleanly before weights fetch or between weights and config fetch", async () => {
    const preAborted = new AbortController();
    preAborted.abort();
    let calls = 0;
    const countFetch: typeof fetch = async () => {
      calls++;
      return new Response(new Uint8Array([1]), { status: 200 });
    };
    await expect(fetchHead(makeSource(), countFetch, preAborted.signal)).rejects.toThrow("aborted");
    expect(calls).toBe(0);

    const midController = new AbortController();
    let midCalls = 0;
    const midFetch: typeof fetch = async () => {
      midCalls++;
      midController.abort();
      return new Response(new Uint8Array([1, 2]), { status: 200 });
    };
    await expect(fetchHead(makeSource(), midFetch, midController.signal)).rejects.toThrow("aborted");
    expect(midCalls).toBe(1);
  });
});

describe("fetchHead boundaries, resource cleanup, and abnormal responses", () => {
  it("rejects invalid maxBytes and empty or oversized weight payloads", async () => {
    const okFetch: typeof fetch = async () => new Response(new Uint8Array([1, 2, 3, 4]), { status: 200 });
    await expect(fetchHead(makeSource(), okFetch, undefined, { maxBytes: 0 })).rejects.toThrow("maxBytes");
    await expect(fetchHead(makeSource(), okFetch, undefined, { maxBytes: -10 })).rejects.toThrow("maxBytes");
    await expect(fetchHead(makeSource(), okFetch, undefined, { maxBytes: 1.5 })).rejects.toThrow("maxBytes");

    const emptyFetch: typeof fetch = async () => new Response(new Uint8Array(0), { status: 200 });
    await expect(fetchHead(makeSource(), emptyFetch)).rejects.toThrow("empty (0 bytes)");

    // Declared Content-Length exceeds maxBytes -> cancels body before buffering
    const bigDeclared = makeTrackedResponse(new Uint8Array([1, 2, 3, 4, 5]), 200, { "content-length": "100" });
    await expect(
      fetchHead(makeSource(), async () => bigDeclared.response, undefined, { maxBytes: 16 }),
    ).rejects.toThrow("exceeds limit");
    expect(bigDeclared.cancelled).toBe(true);

    // Actual payload exceeds maxBytes when Content-Length is absent
    await expect(
      fetchHead(makeSource({ head: { file: "head.bin" } }), okFetch, undefined, { maxBytes: 3 }),
    ).rejects.toThrow("exceeds limit");
  });

  it("cancels response bodies on HTTP errors for both weights and config", async () => {
    const failedWeights = makeTrackedResponse(new Uint8Array([9, 9]), 404);
    await expect(fetchHead(makeSource(), async () => failedWeights.response)).rejects.toThrow(
      "Fetching head weights joint_head.safetensors failed (404)",
    );
    expect(failedWeights.cancelled).toBe(true);

    const failedConfig = makeTrackedResponse(new Uint8Array([9, 9]), 503);
    const fetchStub: typeof fetch = async (input) => {
      if (String(input).endsWith(".json")) return failedConfig.response;
      return new Response(new Uint8Array([1, 2]), { status: 200 });
    };
    await expect(fetchHead(makeSource(), fetchStub)).rejects.toThrow(
      "Fetching head config joint_head_config.json failed (503)",
    );
    expect(failedConfig.cancelled).toBe(true);
  });

  it("rejects malformed or non-object JSON config payloads", async () => {
    const makeCfgFetch =
      (cfgBody: string): typeof fetch =>
      async (input) => {
        if (String(input).endsWith(".json")) return new Response(cfgBody, { status: 200 });
        return new Response(new Uint8Array([1, 2]), { status: 200 });
      };

    await expect(fetchHead(makeSource(), makeCfgFetch("{not valid json"))).rejects.toThrow("Invalid JSON");
    for (const nonObj of ["[]", "null", '"hello"', "42"]) {
      await expect(fetchHead(makeSource(), makeCfgFetch(nonObj))).rejects.toThrow("must be a JSON object");
    }
  });
});
