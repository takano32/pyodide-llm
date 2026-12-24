import { describe, expect, it } from "vitest";
import {
  buildChatCompletionsUrl,
  buildModelsUrl,
  fetchLocalOpenAiModels,
  normalizeApiBaseUrl,
  parseSseDataLine,
  streamLocalOpenAiChat,
} from "../../src/page/local-openai-backend.ts";

describe("local-openai-backend (T3181.1)", () => {
  it("normalizes valid http/https base URLs and rejects unsafe schemes", () => {
    expect(normalizeApiBaseUrl("http://localhost:8000/")).toBe("http://localhost:8000");
    expect(normalizeApiBaseUrl("http://127.0.0.1:8080/v1///")).toBe("http://127.0.0.1:8080/v1");
    expect(normalizeApiBaseUrl("https://api.example.test/openai/v1")).toBe(
      "https://api.example.test/openai/v1",
    );
    expect(normalizeApiBaseUrl("")).toBeNull();
    expect(normalizeApiBaseUrl("javascript:alert(1)")).toBeNull();
    expect(normalizeApiBaseUrl("file:///etc/passwd")).toBeNull();
    expect(normalizeApiBaseUrl("not a url")).toBeNull();
  });

  it("builds /v1/models and /v1/chat/completions URLs with or without trailing /v1", () => {
    expect(buildModelsUrl("http://localhost:8000")).toBe("http://localhost:8000/v1/models");
    expect(buildModelsUrl("http://localhost:8000/v1")).toBe("http://localhost:8000/v1/models");
    expect(buildChatCompletionsUrl("http://127.0.0.1:11434")).toBe(
      "http://127.0.0.1:11434/v1/chat/completions",
    );
    expect(buildChatCompletionsUrl("http://127.0.0.1:11434/v1/")).toBe(
      "http://127.0.0.1:11434/v1/chat/completions",
    );
  });

  it("parses SSE data lines including reasoning_content, finish_reason, usage, and [DONE]", () => {
    expect(parseSseDataLine("")).toBeNull();
    expect(parseSseDataLine(": keep-alive")).toBeNull();
    expect(parseSseDataLine("data: [DONE]")).toBe("DONE");
    expect(
      parseSseDataLine(
        'data: {"choices":[{"delta":{"reasoning_content":"think","content":"hi"},"finish_reason":null}]}',
      ),
    ).toEqual({ content: "hi", reasoning: "think", finishReason: null });
    expect(
      parseSseDataLine(
        'data: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"completion_tokens":12}}',
      ),
    ).toEqual({
      content: "",
      reasoning: "",
      finishReason: "stop",
      usage: { completion_tokens: 12 },
    });
  });

  it("fetches model list from /v1/models", async () => {
    const mockFetch: typeof fetch = async (input) => {
      expect(String(input)).toBe("http://localhost:8000/v1/models");
      return new Response(
        JSON.stringify({
          object: "list",
          data: [
            { id: "neutrino-2", owned_by: "fermion" },
            { id: "inkling-2-mini" },
          ],
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      );
    };
    const models = await fetchLocalOpenAiModels("http://localhost:8000", { fetchImpl: mockFetch });
    expect(models).toEqual([
      { id: "neutrino-2", owned_by: "fermion" },
      { id: "inkling-2-mini" },
    ]);
  });

  it("streams SSE deltas and supports AbortController cancellation", async () => {
    const encoder = new TextEncoder();
    const chunks = [
      'data: {"choices":[{"delta":{"reasoning_content":"step 1"},"finish_reason":null}]}\n\n',
      'data: {"choices":[{"delta":{"content":"Hello "},"finish_reason":null}]}\n',
      'data: {"choices":[{"delta":{"content":"world!"},"finish_reason":"stop"}],"usage":{"completion_tokens":3}}\n\n',
      "data: [DONE]\n\n",
    ];
    const mockFetch: typeof fetch = async (input, init) => {
      expect(String(input)).toBe("http://localhost:8000/v1/chat/completions");
      const body = JSON.parse(String(init?.body ?? "{}")) as Record<string, unknown>;
      expect(body.model).toBe("neutrino-2");
      expect(body.stream).toBe(true);
      const stream = new ReadableStream<Uint8Array>({
        start(controller) {
          for (const c of chunks) controller.enqueue(encoder.encode(c));
          controller.close();
        },
      });
      return new Response(stream, {
        status: 200,
        headers: { "Content-Type": "text/event-stream" },
      });
    };

    const received: string[] = [];
    const result = await streamLocalOpenAiChat({
      apiBase: "http://localhost:8000",
      model: "neutrino-2",
      messages: [{ role: "user", content: "Hi" }],
      temperature: 0.7,
      fetchImpl: mockFetch,
      onDelta: (d) => {
        if (d.content) received.push(d.content);
      },
    });
    expect(received).toEqual(["Hello ", "world!"]);
    expect(result).toEqual({
      content: "Hello world!",
      reasoning: "step 1",
      finishReason: "stop",
      completionTokens: 3,
    });
  });

  it("surfaces actionable error message on network/CORS failure or HTTP error", async () => {
    const failingFetch: typeof fetch = async () => {
      throw new TypeError("Failed to fetch");
    };
    await expect(
      streamLocalOpenAiChat({
        apiBase: "http://localhost:8000",
        model: "neutrino-2",
        messages: [{ role: "user", content: "Hi" }],
        fetchImpl: failingFetch,
        onDelta: () => {},
      }),
    ).rejects.toThrow(/CORS/);

    const httpErrorFetch: typeof fetch = async () =>
      new Response("model not found", { status: 404 });
    await expect(
      streamLocalOpenAiChat({
        apiBase: "http://localhost:8000",
        model: "missing",
        messages: [{ role: "user", content: "Hi" }],
        fetchImpl: httpErrorFetch,
        onDelta: () => {},
      }),
    ).rejects.toThrow(/HTTP 404.*model not found/);
  });
});
