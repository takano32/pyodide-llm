// tests/page/hf-mirror-retry.test.ts (T1129):
// Integration tests for TypeScript HF 429/502/503 retry and mirror failover.

import assert from "node:assert/strict";
import { test } from "node:test";
import { DEFAULT_HF_ENDPOINT, fetchHfWithMirrorRetry } from "../../src/page/hf-mirror.ts";

function makeResp(status: number, body: string, retryAfter?: string) {
  const bytes = new TextEncoder().encode(body);
  return {
    ok: status >= 200 && status < 300,
    status,
    headers: {
      get(name: string): string | null {
        if (name.toLowerCase() === "retry-after" && retryAfter !== undefined) return retryAfter;
        return null;
      },
    },
    async arrayBuffer(): Promise<ArrayBuffer> {
      return bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
    },
  };
}

test("429 respects Retry-After and succeeds on retry", async () => {
  const sleeps: number[] = [];
  const queue = [makeResp(429, "", "0.5"), makeResp(200, "ok-429")];
  const res = await fetchHfWithMirrorRetry("org/model", "model.gguf", {
    endpoints: [DEFAULT_HF_ENDPOINT],
    maxRetries: 2,
    fetchFn: async () => {
      const next = queue.shift();
      if (!next) throw new Error("unexpected extra fetch");
      return next;
    },
    sleepFn: async (ms) => {
      sleeps.push(ms);
    },
  });
  assert.equal(new TextDecoder().decode(res.data), "ok-429");
  assert.equal(res.endpoint, DEFAULT_HF_ENDPOINT);
  assert.deepEqual(sleeps, [500]);
});

test("502/503 on primary fails over to secondary mirror", async () => {
  const calls: string[] = [];
  const sleeps: number[] = [];
  const mirror = "https://hf-mirror.example";
  const res = await fetchHfWithMirrorRetry("org/model", "config.json", {
    endpoints: [DEFAULT_HF_ENDPOINT, mirror],
    maxRetries: 1,
    baseDelayMs: 25,
    fetchFn: async (url) => {
      calls.push(url);
      if (url.startsWith(DEFAULT_HF_ENDPOINT)) {
        return makeResp(calls.length === 1 ? 503 : 502, "err");
      }
      return makeResp(200, "mirror-hit");
    },
    sleepFn: async (ms) => {
      sleeps.push(ms);
    },
  });
  assert.equal(new TextDecoder().decode(res.data), "mirror-hit");
  assert.equal(res.endpoint, mirror);
  assert.equal(calls.length, 3);
  assert.deepEqual(sleeps, [25]);
});

test("non-retryable 404 fails immediately without sleeping", async () => {
  const sleeps: number[] = [];
  await assert.rejects(
    () =>
      fetchHfWithMirrorRetry("org/missing", "model.gguf", {
        fetchFn: async () => makeResp(404, "not found"),
        sleepFn: async (ms) => {
          sleeps.push(ms);
        },
      }),
    /non-retryable HTTP 404/,
  );
  assert.deepEqual(sleeps, []);
});

test("exhausted mirrors throw descriptive error", async () => {
  const sleeps: number[] = [];
  await assert.rejects(
    () =>
      fetchHfWithMirrorRetry("org/model", "model.gguf", {
        endpoints: [DEFAULT_HF_ENDPOINT, "https://backup.example"],
        maxRetries: 1,
        baseDelayMs: 10,
        fetchFn: async () => makeResp(503, "down"),
        sleepFn: async (ms) => {
          sleeps.push(ms);
        },
      }),
    /exhausting mirrors.*last HTTP 503/,
  );
  assert.equal(sleeps.length, 2);
});
