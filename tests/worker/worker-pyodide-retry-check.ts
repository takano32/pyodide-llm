// tests/worker/worker-pyodide-retry-check.ts (T1784):
// Exponential-backoff retry and clear error reporting for Pyodide CDN 503 / transient network drops.
//   node tests/worker/worker-pyodide-retry-check.ts
import assert from "node:assert/strict";
import { fetchPyodideWithBackoff } from "../../src/runtime/worker/pyodide.ts";
import { workerHarness } from "./worker-harness.ts";

// ---- 1. fetchPyodideWithBackoff: 503x2 -> 200 with exponential delays ----
{
  let calls = 0;
  const retries: Array<{ attempt: number; delayMs: number; reason: string }> = [];
  const fetcher = (async () => {
    calls++;
    if (calls <= 2) return new Response("Service Unavailable", { status: 503, statusText: "Service Unavailable" });
    return new Response(JSON.stringify({ version: "0.29.4" }), { status: 200 });
  }) as unknown as typeof fetch;

  const res = await fetchPyodideWithBackoff(fetcher, "https://example.test/pyodide", undefined, {
    delaysMs: [5, 10],
    onRetry: (attempt, delayMs, reason) => retries.push({ attempt, delayMs, reason }),
  });
  assert.equal(res.status, 200);
  assert.equal(calls, 3);
  assert.deepEqual(retries, [
    { attempt: 1, delayMs: 5, reason: "HTTP 503" },
    { attempt: 2, delayMs: 10, reason: "HTTP 503" },
  ]);
}

// ---- 2. fetchPyodideWithBackoff: transient network error -> 200 ----
{
  let calls = 0;
  const fetcher = (async () => {
    calls++;
    if (calls === 1) throw new TypeError("Failed to fetch");
    return new Response("ok", { status: 200 });
  }) as unknown as typeof fetch;

  const res = await fetchPyodideWithBackoff(fetcher, "https://example.test/net", undefined, { delaysMs: [5, 10] });
  assert.equal(res.status, 200);
  assert.equal(calls, 2);
}

// ---- 3. Retry-After respected and capped; 404 and POST not retried; AbortSignal aborts wait ----
{
  let calls = 0;
  const delays: number[] = [];
  const fetcher = (async () => {
    calls++;
    if (calls === 1) return new Response("", { status: 503, headers: { "Retry-After": "9" } });
    return new Response("ok", { status: 200 });
  }) as unknown as typeof fetch;
  const res = await fetchPyodideWithBackoff(fetcher, "https://example.test/ra", undefined, {
    delaysMs: [5],
    maxRetryAfterMs: 15,
    onRetry: (_a, d) => delays.push(d),
  });
  assert.equal(res.status, 200);
  assert.deepEqual(delays, [15]);

  let notFoundCalls = 0;
  const res404 = await fetchPyodideWithBackoff((async () => { notFoundCalls++; return new Response("missing", { status: 404 }); }) as unknown as typeof fetch, "https://example.test/404", undefined, { delaysMs: [5, 10] });
  assert.equal(res404.status, 404);
  assert.equal(notFoundCalls, 1);

  let postCalls = 0;
  const resPost = await fetchPyodideWithBackoff((async () => { postCalls++; return new Response("busy", { status: 503 }); }) as unknown as typeof fetch, "https://example.test/post", { method: "POST" }, { delaysMs: [5, 10] });
  assert.equal(resPost.status, 503);
  assert.equal(postCalls, 1);

  const ac = new AbortController();
  const abortFetcher = (async () => new Response("busy", { status: 503 })) as unknown as typeof fetch;
  const p = fetchPyodideWithBackoff(abortFetcher, "https://example.test/abort", { signal: ac.signal }, {
    delaysMs: [5000],
    onRetry: () => setTimeout(() => ac.abort(new Error("user cancelled")), 10),
  });
  await assert.rejects(p, /user cancelled/);
}
console.log("ok: fetchPyodideWithBackoff exponential delays, Retry-After cap, non-retryable 404/POST, and abort verified");

// ---- 4. Worker resolvePyodideVersion: recovers from CDN 503 and gives clear error on persistent 503 ----
{
  const { context, fresh } = workerHarness();
  let n = 0;
  fresh(() => {
    n++;
    if (n <= 2) return new Response("<html>503</html>", { status: 503, statusText: "Service Unavailable" });
    return new Response(JSON.stringify({ version: "0.29.4" }), { status: 200 });
  });
  const ver = await context.resolvePyodideVersion("");
  assert.equal(ver, "0.29.4");
  assert.equal(n, 3);

  // Persistent 503 -> clear HTTP 503 error (never SyntaxError from HTML body)
  let persistentCalls = 0;
  fresh(() => {
    persistentCalls++;
    return new Response("<html>503 Bad Gateway</html>", { status: 503, statusText: "Service Unavailable" });
  });
  await assert.rejects(
    context.resolvePyodideVersion(""),
    /Could not resolve the latest Pyodide version: data\.jsdelivr\.com returned HTTP 503.*Check your connection and reload/,
  );
  assert.equal(persistentCalls, 3);
}
console.log("ok: resolvePyodideVersion recovers from transient CDN 503 and reports clear HTTP 503 error when exhausted");

// ---- 5. Worker pyodideSteps: recovers from transient CDN 503 on watched fetches ----
{
  const { context, fresh, run } = workerHarness();
  let wheelCalls = 0;
  const base = "https://cdn.jsdelivr.net/pyodide/v0.29.4/full/";
  fresh((url: string) => {
    if (url.endsWith("pyodide-lock.json")) {
      return new Response(JSON.stringify({ packages: { numpy: { file_name: "numpy.whl" } } }), { status: 200 });
    }
    if (url.endsWith("numpy.whl")) {
      wheelCalls++;
      if (wheelCalls === 1) return new Response("Service Unavailable", { status: 503 });
      return new Response(new Uint8Array([1, 2, 3, 4]), { status: 200 });
    }
    return new Response("ok", { status: 200 });
  });
  const loaded = await run("pyodideSteps")("0.29.4", async () => ({
    loadPyodide: async () => ({
      version: "0.29.4",
      loadPackage: async () => {
        const res = await context.self.fetch(`${base}numpy.whl`);
        assert.equal(res.status, 200);
      },
    }),
  }));
  assert.equal(loaded.version, "0.29.4");
  assert.ok(wheelCalls >= 2, `expected retry on 503 wheel fetch, got ${wheelCalls} calls`);
}
console.log("ok: pyodideSteps watched fetch retries transient CDN 503 cleanly");
console.log("worker-pyodide-retry-check: ok");
