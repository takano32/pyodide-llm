// Contract test for T930.3.2: browser OpenAI-compatible client streaming, AbortSignal, and error normalization.
import assert from "node:assert/strict";
import {
  OpenAICompatError,
  createLocalClient,
  normalizeOpenAIError,
  type ChatCompletionChunk,
  type WorkerLike,
} from "../../src/page/openai-client.ts";
import type { FromWorker, ToWorker } from "../../src/runtime/contracts/messages.ts";

class MockWorker implements WorkerLike {
  posted: ToWorker[] = [];
  private listeners = new Set<(event: MessageEvent<FromWorker>) => void>();

  postMessage(message: ToWorker): void {
    this.posted.push(message);
  }

  addEventListener(_type: "message", listener: (event: MessageEvent<FromWorker>) => void): void {
    this.listeners.add(listener);
  }

  removeEventListener(_type: "message", listener: (event: MessageEvent<FromWorker>) => void): void {
    this.listeners.delete(listener);
  }

  emit(data: FromWorker): void {
    const event = { data } as MessageEvent<FromWorker>;
    for (const listener of [...this.listeners]) listener(event);
  }

  listenerCount(): number {
    return this.listeners.size;
  }
}

// 1. Non-streaming completion
{
  const worker = new MockWorker();
  const client = createLocalClient({ worker, model: "tiny-lm" });
  const promise = client.chat.completions.create({
    messages: [{ role: "user", content: "Hi" }],
    max_tokens: 32,
  });
  assert.equal(worker.posted[0]?.type, "generate");
  worker.emit({ type: "token", text: "Hello " });
  worker.emit({ type: "token", text: "world" });
  worker.emit({
    type: "done",
    tokens: 2,
    seconds: 0.1,
    tokens_per_second: 20,
    sampled: 2,
    prompt_tokens: 5,
    prompt_seconds: 0.02,
    prompt_tokens_per_second: 250,
    first_token_seconds: 0.03,
    thought: null,
    thought_cut: false,
    threads: 4,
    gpuTokens: 0,
    gpuSampled: 0,
    gpu: undefined,
  });
  const resp = await promise;
  assert.equal(resp.object, "chat.completion");
  assert.equal(resp.model, "tiny-lm");
  assert.equal(resp.choices[0]?.message.content, "Hello world");
  assert.equal(resp.choices[0]?.finish_reason, "stop");
  assert.deepEqual(resp.usage, { prompt_tokens: 5, completion_tokens: 2, total_tokens: 7 });
  assert.equal(worker.listenerCount(), 0);
}

// 2. Streaming AsyncIterable chunks
{
  const worker = new MockWorker();
  const client = createLocalClient({ worker, model: "tiny-lm" });
  const stream = client.chat.completions.create({
    messages: [{ role: "user", content: "Stream" }],
    stream: true,
    max_tokens: 2,
  });
  const chunks: ChatCompletionChunk[] = [];
  const consumer = (async () => {
    for await (const chunk of stream) chunks.push(chunk);
  })();
  await Promise.resolve();
  worker.emit({ type: "token", text: "A" });
  worker.emit({ type: "token", text: "B" });
  worker.emit({
    type: "done",
    tokens: 2,
    seconds: 0.1,
    tokens_per_second: 20,
    sampled: 2,
    prompt_tokens: 4,
    prompt_seconds: 0.01,
    prompt_tokens_per_second: 400,
    first_token_seconds: 0.02,
    thought: null,
    thought_cut: false,
    threads: 4,
    gpuTokens: 0,
    gpuSampled: 0,
    gpu: undefined,
  });
  await consumer;
  assert.equal(chunks.length, 4);
  assert.equal(chunks[0]?.choices[0]?.delta.role, "assistant");
  assert.equal(chunks[1]?.choices[0]?.delta.content, "A");
  assert.equal(chunks[2]?.choices[0]?.delta.content, "B");
  assert.equal(chunks[3]?.choices[0]?.finish_reason, "length");
  assert.equal(worker.listenerCount(), 0);
}

// 3. AbortSignal cancellation sends { type: "stop" } and throws request_aborted
{
  const worker = new MockWorker();
  const client = createLocalClient({ worker, model: "tiny-lm" });
  const controller = new AbortController();
  const promise = client.chat.completions.create({
    messages: [{ role: "user", content: "Cancel me" }],
    signal: controller.signal,
  });
  controller.abort();
  await assert.rejects(promise, (err: unknown) => {
    return err instanceof OpenAICompatError && err.code === "request_aborted";
  });
  assert.equal(worker.posted.at(-1)?.type, "stop");
  assert.equal(worker.listenerCount(), 0);
}

// 4. OpenAI error normalization
{
  const e1 = normalizeOpenAIError("Context length exceeded: seq_len 2048");
  assert.equal(e1.code, "context_length_exceeded");
  assert.equal(e1.status, 400);
  const e2 = normalizeOpenAIError("The model is not ready.");
  assert.equal(e2.code, "model_not_ready");
  assert.equal(e2.toJSON().error.code, "model_not_ready");
}

console.log("openai-client-check: ok");
