import { describe, expect, it } from "vitest";
import {
  createFrameMessageDispatcher,
  createHostBridge,
  EMBED_MAX_ID_CHARS,
  EMBED_MAX_PROMPT_CHARS,
  EMBED_PROTOCOL,
  EMBED_PROTOCOL_VERSION,
  validateEmbedMessage,
} from "../../src/page/embed-bridge.ts";

describe("T2807: <pyodide-llm> / embed-bridge.ts postMessage security", () => {
  it("validates postMessage schema strictly and rejects malformed/oversized payloads", () => {
    const invalidPayloads: unknown[] = [
      null,
      undefined,
      "string",
      42,
      [],
      { protocol: "other", version: EMBED_PROTOCOL_VERSION, type: "ready" },
      { protocol: EMBED_PROTOCOL, version: 99, type: "ready" },
      { protocol: EMBED_PROTOCOL, version: EMBED_PROTOCOL_VERSION, type: "exec" },
      { protocol: EMBED_PROTOCOL, version: EMBED_PROTOCOL_VERSION, type: "prompt", id: "", prompt: "hi" },
      {
        protocol: EMBED_PROTOCOL,
        version: EMBED_PROTOCOL_VERSION,
        type: "prompt",
        id: "x".repeat(EMBED_MAX_ID_CHARS + 1),
        prompt: "hi",
      },
      {
        protocol: EMBED_PROTOCOL,
        version: EMBED_PROTOCOL_VERSION,
        type: "prompt",
        id: "req-1",
        prompt: "a".repeat(EMBED_MAX_PROMPT_CHARS + 1),
      },
      {
        protocol: EMBED_PROTOCOL,
        version: EMBED_PROTOCOL_VERSION,
        type: "prompt",
        id: "req-1",
        prompt: "hi",
        max_tokens: -5,
      },
      {
        protocol: EMBED_PROTOCOL,
        version: EMBED_PROTOCOL_VERSION,
        type: "prompt",
        id: "req-1",
        prompt: "hi",
        max_tokens: 1.5,
      },
      {
        protocol: EMBED_PROTOCOL,
        version: EMBED_PROTOCOL_VERSION,
        type: "config",
        theme: "neon",
      },
    ];
    for (const payload of invalidPayloads) {
      expect(validateEmbedMessage(payload).ok).toBe(false);
    }

    const ok = validateEmbedMessage({
      protocol: EMBED_PROTOCOL,
      version: EMBED_PROTOCOL_VERSION,
      type: "prompt",
      id: "req-1",
      prompt: "Hello",
      max_tokens: 64,
    });
    expect(ok.ok).toBe(true);
  });

  it("enforces origin allowlist, source matching, direction check, and rejects wildcard host target", () => {
    const rejected: Array<{ reason: string; origin: string }> = [];
    const prompts: string[] = [];
    const expectedParent = {} as MessageEventSource;
    const otherParent = {} as MessageEventSource;

    const dispatch = createFrameMessageDispatcher(
      ["https://trusted.example.com"],
      {
        onPrompt: (msg) => prompts.push(msg.id),
        onRejected: (reason, origin) => rejected.push({ reason, origin }),
      },
      expectedParent,
    );

    const validMsg = {
      protocol: EMBED_PROTOCOL,
      version: EMBED_PROTOCOL_VERSION,
      type: "prompt",
      id: "p1",
      prompt: "Hi",
    };

    // Wrong origin
    expect(dispatch({ origin: "https://evil.example.com", data: validMsg, source: expectedParent })).toBe(false);
    expect(dispatch({ origin: "http://trusted.example.com", data: validMsg, source: expectedParent })).toBe(false);
    expect(dispatch({ origin: "null", data: validMsg, source: expectedParent })).toBe(false);
    // Wrong source
    expect(dispatch({ origin: "https://trusted.example.com", data: validMsg, source: otherParent })).toBe(false);
    // Unexpected direction (frame->host message sent to frame)
    expect(
      dispatch({
        origin: "https://trusted.example.com",
        data: { protocol: EMBED_PROTOCOL, version: EMBED_PROTOCOL_VERSION, type: "token", id: "p1", text: "x" },
        source: expectedParent,
      }),
    ).toBe(false);
    // Valid message
    expect(dispatch({ origin: "https://trusted.example.com", data: validMsg, source: expectedParent })).toBe(true);

    expect(prompts).toEqual(["p1"]);
    expect(rejected.map((r) => r.reason)).toEqual([
      "origin_not_allowed",
      "origin_not_allowed",
      "origin_not_allowed",
      "source_mismatch",
      "unexpected_direction",
    ]);

    expect(() =>
      createHostBridge(
        { postMessage: () => {} },
        "*",
        {},
      ),
    ).toThrow();
  });

  it("enforces sliding-window rate limiting and recovers after window elapses", () => {
    let clock = 1_000;
    const rejected: string[] = [];
    let accepted = 0;

    const dispatch = createFrameMessageDispatcher(
      ["https://trusted.example.com"],
      {
        onPrompt: () => {
          accepted += 1;
        },
        onRejected: (reason) => rejected.push(reason),
      },
      null,
      { maxMessages: 3, windowMs: 1_000, now: () => clock },
    );

    const makeEv = (id: string) => ({
      origin: "https://trusted.example.com",
      data: {
        protocol: EMBED_PROTOCOL,
        version: EMBED_PROTOCOL_VERSION,
        type: "prompt",
        id,
        prompt: "hi",
      },
    });

    expect(dispatch(makeEv("1"))).toBe(true);
    expect(dispatch(makeEv("2"))).toBe(true);
    expect(dispatch(makeEv("3"))).toBe(true);
    expect(dispatch(makeEv("4"))).toBe(false);
    expect(rejected).toEqual(["rate_limited"]);

    // Advance past sliding window
    clock += 1_001;
    expect(dispatch(makeEv("5"))).toBe(true);
    expect(accepted).toBe(4);
  });
});
