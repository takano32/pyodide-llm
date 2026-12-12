import { readdirSync, readFileSync, statSync } from "node:fs";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { createLocalClient, type WorkerLike } from "../../src/page/openai-client.ts";
import type { FromWorker, ToWorker } from "../../src/runtime/contracts/messages.ts";

function collectTsFiles(dir: string): string[] {
  const out: string[] = [];
  for (const name of readdirSync(dir)) {
    const full = join(dir, name);
    const st = statSync(full);
    if (st.isDirectory()) out.push(...collectTsFiles(full));
    else if (name.endsWith(".ts") || name.endsWith(".tsx")) out.push(full);
  }
  return out;
}

describe("T2805: Strict local-only inference network isolation guarantee", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("has zero outbound network API calls across inference forward/gpu/openai-client modules", () => {
    const inferenceDirs = ["src/runtime/forward", "src/runtime/gpu"];
    const files = [
      ...inferenceDirs.flatMap((d) => collectTsFiles(d)),
      "src/page/openai-client.ts",
    ];
    expect(files.length).toBeGreaterThan(10);

    const networkCallRe = /\b(?:fetch\s*\(|new\s+XMLHttpRequest\b|sendBeacon\s*\(|new\s+WebSocket\b|new\s+EventSource\b)/;
    for (const file of files) {
      const src = readFileSync(file, "utf-8");
      const stripped = src.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/[^\n]*/g, "");
      expect(networkCallRe.test(stripped), `unexpected network call in ${file}`).toBe(false);
    }
  });

  it("emits zero fetch/XHR/Beacon calls during non-streaming and streaming chat inference", async () => {
    const fetchSpy = vi.fn(() => {
      throw new Error("Outbound network access is forbidden during local inference");
    });
    vi.stubGlobal("fetch", fetchSpy);

    const listeners = new Set<(ev: MessageEvent<FromWorker>) => void>();
    const emit = (data: FromWorker) => {
      for (const fn of listeners) fn({ data } as MessageEvent<FromWorker>);
    };
    const posted: ToWorker[] = [];
    const worker: WorkerLike = {
      postMessage(msg: ToWorker) {
        posted.push(msg);
        if (msg.type === "generate") {
          queueMicrotask(() => {
            emit({ type: "token", text: "Local ", step: 1, load: 1 } as FromWorker);
            emit({ type: "token", text: "answer.", step: 2, load: 1 } as FromWorker);
            emit({
              type: "done",
              load: 1,
              text: "Local answer.",
              prompt_tokens: 12,
              sampled: 2,
              decode_ms: 40,
              prefill_ms: 15,
            } as FromWorker);
          });
        }
      },
      addEventListener(_type, fn) {
        listeners.add(fn);
      },
      removeEventListener(_type, fn) {
        listeners.delete(fn);
      },
    };

    const client = createLocalClient({ worker, model: "local-test-model" });
    const res = await client.chat.completions.create({
      messages: [
        { role: "system", content: "Private system prompt" },
        { role: "user", content: "Confidential attachment text: SECRET-DOC-42" },
      ],
      max_tokens: 32,
    });
    expect(res.choices[0]?.message.content).toBe("Local answer.");
    expect(fetchSpy).not.toHaveBeenCalled();

    const stream = client.chat.completions.create({
      stream: true,
      messages: [{ role: "user", content: "Streaming private prompt" }],
      max_tokens: 32,
    });
    let combined = "";
    for await (const chunk of stream) {
      combined += chunk.choices[0]?.delta.content ?? "";
    }
    expect(combined).toBe("Local answer.");
    expect(fetchSpy).not.toHaveBeenCalled();
    expect(posted.filter((m) => m.type === "generate")).toHaveLength(2);
  });
});
