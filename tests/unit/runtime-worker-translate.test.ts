// tests/unit/runtime-worker-translate.test.ts (T1755): Unit & contract tests for src/runtime/worker/translate.ts.
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { OfTranslation } from "../../src/runtime/contracts/messages.ts";
import type { Answering, Bytes, Proxy } from "../../src/runtime/contracts/python.ts";

interface MockDownload {
  checkpoint: string;
  bytes: number;
  progress: boolean;
  seconds: number | null;
  into: ReturnType<typeof vi.fn>;
  stop: ReturnType<typeof vi.fn>;
}

interface TrackedProxy extends Bytes {
  label: string;
  destroyed: boolean;
}

const mocks = vi.hoisted(() => {
  const destroyedOrder: string[] = [];
  const downloads: MockDownload[] = [];
  const statusMessages: unknown[] = [];
  const timings: Array<[string, number]> = [];
  const adoptedCalls: Array<{ llama: Answering }> = [];
  let onGpuAloneValue = false;
  let pyodideAtValue = 0;
  let switchesValue: string[] = [];
  let destroyFailLabel: string | null = null;
  let callKwargsImpl: ((...args: unknown[]) => Answering) | null = null;
  let pageTranslationImpl: ((...args: unknown[]) => unknown) | null = null;
  let adoptedImpl: ((loaded: { llama: Answering }) => void) | null = null;
  let downloadIntoImpl: ((dl: MockDownload, write: (at: number, bytes: Uint8Array) => void) => Promise<void>) | null =
    null;

  const makeProxy = (label: string): TrackedProxy => {
    const proxy: TrackedProxy = {
      label,
      destroyed: false,
      getBuffer() {
        return { data: new Uint8Array(new ArrayBuffer(0)), release() {} };
      },
      destroy() {
        proxy.destroyed = true;
        destroyedOrder.push(label);
        if (destroyFailLabel === label) {
          throw new Error(`Simulated destroy failure on ${label}`);
        }
      },
    };
    return proxy;
  };

  const makeAnswering = (label = "llama"): Answering => ({
    backend: "cpu",
    seq_len: 512,
    generate: {
      callKwargs() {
        return {
          [Symbol.iterator]() {
            return { next: () => ({ done: true, value: undefined }) };
          },
          destroy() {},
        };
      },
    },
    stats() {
      return { toJs: () => ({}), destroy() {} };
    },
    release() {},
    destroy() {
      destroyedOrder.push(label);
    },
  });

  const runtimeReady = vi.fn(async () => {});
  const converter = vi.fn(async () => {});
  const tokenizerAt = vi.fn(async (_url: URL, _name: string, _signal: AbortSignal) => new ArrayBuffer(16));
  const download = vi.fn(
    (entry: { checkpoint: string; bytes: number }, _signal: AbortSignal, _id: number, progress = true) => {
      const dl: MockDownload = {
        checkpoint: entry.checkpoint,
        bytes: entry.bytes,
        progress,
        seconds: 0.42,
        into: vi.fn(async (write: (at: number, bytes: Uint8Array) => void) => {
          if (downloadIntoImpl) {
            await downloadIntoImpl(dl, write);
          }
        }),
        stop: vi.fn(),
      };
      downloads.push(dl);
      return dl;
    },
  );
  const pythonBuffer = vi.fn((bytes: number) => {
    const buf = makeProxy(`buffer:${bytes}`);
    const written: Array<{ at: number; size: number }> = [];
    return {
      buffer: buf,
      write(at: number, chunk: Uint8Array) {
        written.push({ at, size: chunk.byteLength });
      },
      written,
    };
  });
  const adopted = vi.fn((loaded: { llama: Answering }) => {
    adoptedCalls.push(loaded);
    if (adoptedImpl) adoptedImpl(loaded);
  });
  const took = vi.fn((phase: string, secs: number) => {
    timings.push([phase, secs]);
  });
  const pyimport = vi.fn((name: string) => {
    if (name === "engine.translating") {
      const mod: Proxy & { translation: { callKwargs: (...args: unknown[]) => Answering } } = {
        destroy() {
          destroyedOrder.push("mod:engine.translating");
          if (destroyFailLabel === "mod:engine.translating") {
            throw new Error("Simulated destroy failure on mod:engine.translating");
          }
        },
        translation: {
          callKwargs(...args: unknown[]) {
            if (callKwargsImpl) return callKwargsImpl(...args);
            return makeAnswering("llama");
          },
        },
      };
      return mod;
    }
    if (name === "engine.document") {
      const mod: Proxy & { page_translation: { callKwargs: (...args: unknown[]) => unknown } } = {
        destroy() {
          destroyedOrder.push("mod:engine.document");
        },
        page_translation: {
          callKwargs(...args: unknown[]) {
            if (pageTranslationImpl) return pageTranslationImpl(...args);
            return { gen: true, args };
          },
        },
      };
      return mod;
    }
    throw new Error(`Unexpected pyimport(${name})`);
  });

  return {
    destroyedOrder,
    downloads,
    statusMessages,
    timings,
    adoptedCalls,
    runtimeReady,
    converter,
    tokenizerAt,
    download,
    pythonBuffer,
    adopted,
    took,
    pyimport,
    makeAnswering,
    get onGpuAloneValue() {
      return onGpuAloneValue;
    },
    set onGpuAloneValue(v: boolean) {
      onGpuAloneValue = v;
    },
    get pyodideAtValue() {
      return pyodideAtValue;
    },
    set pyodideAtValue(v: number) {
      pyodideAtValue = v;
    },
    get switchesValue() {
      return switchesValue;
    },
    set switchesValue(v: string[]) {
      switchesValue = v;
    },
    set destroyFailLabel(v: string | null) {
      destroyFailLabel = v;
    },
    set callKwargsImpl(fn: ((...args: unknown[]) => Answering) | null) {
      callKwargsImpl = fn;
    },
    set pageTranslationImpl(fn: ((...args: unknown[]) => unknown) | null) {
      pageTranslationImpl = fn;
    },
    set adoptedImpl(fn: ((loaded: { llama: Answering }) => void) | null) {
      adoptedImpl = fn;
    },
    set downloadIntoImpl(
      fn: ((dl: MockDownload, write: (at: number, bytes: Uint8Array) => void) => Promise<void>) | null,
    ) {
      downloadIntoImpl = fn;
    },
    reset() {
      destroyedOrder.length = 0;
      downloads.length = 0;
      statusMessages.length = 0;
      timings.length = 0;
      adoptedCalls.length = 0;
      onGpuAloneValue = false;
      pyodideAtValue = 0;
      switchesValue = [];
      destroyFailLabel = null;
      callKwargsImpl = null;
      pageTranslationImpl = null;
      adoptedImpl = null;
      downloadIntoImpl = null;
      runtimeReady.mockReset().mockImplementation(async () => {});
      converter.mockReset().mockImplementation(async () => {});
      tokenizerAt.mockReset().mockImplementation(async () => new ArrayBuffer(16));
      download.mockClear();
      pythonBuffer.mockClear();
      adopted.mockClear();
      took.mockClear();
      pyimport.mockClear();
    },
  };
});

vi.mock("../../src/runtime/worker/runtime.ts", () => ({
  pyodide: { pyimport: mocks.pyimport },
  get pyodideAt() {
    return mocks.pyodideAtValue;
  },
  pythonKernels: "/simdkernel.so",
  runtimeReady: mocks.runtimeReady,
}));
vi.mock("../../src/runtime/worker/request.ts", () => ({
  root: "https://example.test/app/",
  switchesNow: () => mocks.switchesValue,
}));
vi.mock("../../src/runtime/worker/loaded.ts", () => ({
  adopted: mocks.adopted,
}));
vi.mock("../../src/runtime/worker/clock.ts", () => ({
  since: (start: number) => Math.max(0, (performance.now() - start) / 1000),
  took: mocks.took,
}));
vi.mock("../../src/runtime/worker/weights.ts", () => ({
  pythonBuffer: mocks.pythonBuffer,
}));
vi.mock("../../src/runtime/worker/sources.ts", () => ({
  download: mocks.download,
  tokenizerAt: mocks.tokenizerAt,
}));
vi.mock("../../src/runtime/worker/convert.ts", () => ({
  converter: mocks.converter,
}));
vi.mock("../../src/runtime/worker/alone.ts", () => ({
  onGpuAlone: () => mocks.onGpuAloneValue,
}));

import { sentencesOf, translated, translating } from "../../src/runtime/worker/translate.ts";

function makeModel(overrides?: Partial<OfTranslation>): OfTranslation {
  return {
    name: "en-ja-tiny",
    bytes: 1024,
    translation: {
      folder: "en-ja",
      model: "model.intgemm.alphas.bin",
      source: "vocab.enja.spm",
      target: "vocab.enja.spm",
      from: "en",
      to: "ja",
    },
    ...overrides,
  };
}

let restorePostMessage: (() => void) | null = null;
let restoreSegmenter: (() => void) | null = null;

beforeEach(() => {
  mocks.reset();
  const prevDesc = Object.getOwnPropertyDescriptor(globalThis, "postMessage");
  Object.defineProperty(globalThis, "postMessage", {
    configurable: true,
    writable: true,
    value: (msg: unknown) => {
      mocks.statusMessages.push(msg);
    },
  });
  restorePostMessage = () => {
    if (prevDesc) Object.defineProperty(globalThis, "postMessage", prevDesc);
  };
});

afterEach(() => {
  restorePostMessage?.();
  restorePostMessage = null;
  restoreSegmenter?.();
  restoreSegmenter = null;
});

describe("T1755: runtime/worker/translate.ts guards, state transitions, and cleanup", () => {
  describe("sentencesOf()", () => {
    it("splits sentences with Intl.Segmenter and returns [] for empty input", () => {
      const splitEn = sentencesOf("en");
      expect(splitEn("Hello world. How are you?")).toEqual(["Hello world. ", "How are you?"]);
      expect(splitEn("")).toEqual([]);
    });

    it("falls back cleanly when Intl.Segmenter is unavailable", () => {
      const desc = Object.getOwnPropertyDescriptor(Intl, "Segmenter");
      Object.defineProperty(Intl, "Segmenter", { configurable: true, value: undefined });
      restoreSegmenter = () => {
        if (desc) Object.defineProperty(Intl, "Segmenter", desc);
      };

      const splitJa = sentencesOf("ja");
      expect(splitJa("テストです。")).toEqual(["テストです。"]);
      expect(splitJa("")).toEqual([]);
    });

    it("rejects empty or invalid language tags", () => {
      expect(() => sentencesOf("")).toThrowError(/non-empty string/);
      expect(() => sentencesOf("   ")).toThrowError(/non-empty string/);
      expect(() => sentencesOf("not_a_valid_bcp47!!!")).toThrowError(/Invalid language tag/);
    });
  });

  describe("translated() normal paths", () => {
    it("loads model with shared vocabulary, adopts llama, and destroys intermediate proxies", async () => {
      const ac = new AbortController();
      const model = makeModel();
      mocks.pyodideAtValue = performance.now() + 5000;
      mocks.switchesValue = ["relaxed"];

      let receivedArgs: unknown[] = [];
      mocks.callKwargsImpl = (...args) => {
        receivedArgs = args;
        return mocks.makeAnswering("llama-shared");
      };

      const res = await translated(model, ac.signal, 7);
      expect(res).toEqual({ overlapped: true, gpu: "" });
      expect(mocks.statusMessages).toEqual([{ type: "status", load: 7, text: "Downloading en-ja-tiny..." }]);
      expect(mocks.downloads).toHaveLength(1);
      expect(mocks.downloads[0].checkpoint).toBe("translations/en-ja/model.intgemm.alphas.bin");
      expect(mocks.tokenizerAt).toHaveBeenCalledTimes(1);
      expect(mocks.adoptedCalls).toHaveLength(1);
      // Shared vocab: words and others are the same proxy
      expect(receivedArgs[1]).toBe(receivedArgs[2]);
      expect(receivedArgs[3]).toBe("ja");
      // All temporary proxies destroyed in LIFO order
      expect(mocks.destroyedOrder).toEqual(["mod:engine.translating", "buffer:16", "buffer:1024"]);
      expect(mocks.timings.map(([k]) => k)).toEqual(["download", "construct"]);
    });

    it("loads model with distinct vocabularies and shortlist, passing shortlist buffer and destroying all proxies", async () => {
      const ac = new AbortController();
      const model = makeModel({
        translation: {
          folder: "en-de",
          model: "model.bin",
          source: "src.spm",
          target: "tgt.spm",
          from: "en",
          to: "de",
          shortlist: { file: "lex.s2t.bin", bytes: 256 },
        },
      });
      mocks.tokenizerAt
        .mockResolvedValueOnce(new ArrayBuffer(20))
        .mockResolvedValueOnce(new ArrayBuffer(24));

      let capturedOptions: Record<string, unknown> = {};
      mocks.callKwargsImpl = (...args) => {
        const opts = args[4];
        if (opts && typeof opts === "object") {
          capturedOptions = Object.fromEntries(Object.entries(opts));
        }
        return mocks.makeAnswering("llama-shortlist");
      };

      const res = await translated(model, ac.signal, 3);
      expect(res.gpu).toBe("");
      expect(mocks.downloads).toHaveLength(2);
      expect(mocks.downloads[1].checkpoint).toBe("translations/en-de/lex.s2t.bin");
      expect(mocks.downloads[1].progress).toBe(false);
      expect(mocks.tokenizerAt).toHaveBeenCalledTimes(2);
      expect(capturedOptions.shortlist).toBeDefined();
      expect(mocks.destroyedOrder).toEqual([
        "mod:engine.translating",
        "buffer:24",
        "buffer:20",
        "buffer:256",
        "buffer:1024",
      ]);
    });
  });

  describe("translated() boundary guards and error cleanup", () => {
    it("rejects already-aborted signal, bad id, bad bytes, and unsafe paths before downloading", async () => {
      const aborted = new AbortController();
      aborted.abort(new Error("user cancelled"));
      await expect(translated(makeModel(), aborted.signal, 1)).rejects.toThrowError("user cancelled");
      expect(mocks.statusMessages).toHaveLength(0);
      expect(mocks.downloads).toHaveLength(0);

      const ac = new AbortController();
      await expect(translated(makeModel(), ac.signal, -1)).rejects.toThrowError(/load id/);
      await expect(translated(makeModel({ name: "  " }), ac.signal, 1)).rejects.toThrowError(/model\.name/);
      await expect(translated(makeModel({ bytes: 0 }), ac.signal, 1)).rejects.toThrowError(/model\.bytes/);
      await expect(
        translated(
          makeModel({
            translation: { ...makeModel().translation, folder: "../escape" },
          }),
          ac.signal,
          1,
        ),
      ).rejects.toThrowError(/unsafe path characters/);
      await expect(
        translated(
          makeModel({
            translation: { ...makeModel().translation, shortlist: { file: "lex.bin", bytes: 0 } },
          }),
          ac.signal,
          1,
        ),
      ).rejects.toThrowError(/shortlist\.bytes/);
      expect(mocks.downloads).toHaveLength(0);
    });

    it("stops both downloads when runtimeReady or converter fails", async () => {
      const ac = new AbortController();
      const model = makeModel({
        translation: { ...makeModel().translation, shortlist: { file: "lex.bin", bytes: 128 } },
      });
      mocks.converter.mockRejectedValueOnce(new Error("converter archive failed"));

      await expect(translated(model, ac.signal, 2)).rejects.toThrowError("converter archive failed");
      expect(mocks.downloads).toHaveLength(2);
      expect(mocks.downloads[0].stop).toHaveBeenCalledTimes(1);
      expect(mocks.downloads[1].stop).toHaveBeenCalledTimes(1);
    });

    it("stops downloads, rejects empty vocabulary, and destroys all allocated proxies on failure", async () => {
      const ac = new AbortController();
      const model = makeModel({
        translation: { ...makeModel().translation, shortlist: { file: "lex.bin", bytes: 128 } },
      });
      mocks.tokenizerAt.mockResolvedValueOnce(new ArrayBuffer(0));

      await expect(translated(model, ac.signal, 4)).rejects.toThrowError(/Empty source vocabulary/);
      expect(mocks.downloads[0].stop).toHaveBeenCalledTimes(1);
      expect(mocks.downloads[1].stop).toHaveBeenCalledTimes(1);
      expect(mocks.destroyedOrder).toEqual(["buffer:128", "buffer:1024"]);
    });

    it("destroys llama proxy if adopted() throws, without leaking intermediate proxies", async () => {
      const ac = new AbortController();
      mocks.adoptedImpl = () => {
        throw new Error("adopt rejected");
      };

      await expect(translated(makeModel(), ac.signal, 5)).rejects.toThrowError("adopt rejected");
      expect(mocks.destroyedOrder).toEqual(["llama", "mod:engine.translating", "buffer:16", "buffer:1024"]);
    });

    it("destroys remaining proxies even if one proxy.destroy() throws, without masking primary errors", async () => {
      const ac = new AbortController();
      // Case 1: primary succeeds, one proxy destroy fails -> all proxies still destroyed, cleanup error surfaced
      mocks.destroyFailLabel = "buffer:16";
      await expect(translated(makeModel(), ac.signal, 6)).rejects.toThrowError("Simulated destroy failure on buffer:16");
      expect(mocks.destroyedOrder).toEqual(["mod:engine.translating", "buffer:16", "buffer:1024"]);

      // Case 2: primary fails AND proxy destroy fails -> all proxies still destroyed, primary error preserved
      mocks.reset();
      mocks.destroyFailLabel = "buffer:1024";
      mocks.downloadIntoImpl = async () => {
        throw new Error("primary download error");
      };
      await expect(translated(makeModel(), ac.signal, 8)).rejects.toThrowError("primary download error");
      expect(mocks.destroyedOrder).toEqual(["buffer:1024"]);
    });
  });

  describe("translating()", () => {
    it("strips steps/echo/thinking, passes sampling + translate + alone, and always destroys document proxy", () => {
      const llama = mocks.makeAnswering("plamo");
      mocks.onGpuAloneValue = true;
      let captured: unknown[] = [];
      mocks.pageTranslationImpl = (...args) => {
        captured = args;
        return { stream: "ok" };
      };

      const out = translating(
        llama,
        "Hello world",
        { target: "Japanese", context: "greeting" },
        { steps: 100, echo: true, thinking: true, temperature: 0.2, topp: 0.9 },
      );
      expect(out).toEqual({ stream: "ok" });
      expect(captured[0]).toBe(llama);
      expect(captured[1]).toBe("Hello world");
      expect(captured[2]).toEqual({
        temperature: 0.2,
        topp: 0.9,
        target: "Japanese",
        context: "greeting",
        alone: true,
      });
      expect(mocks.destroyedOrder).toEqual(["mod:engine.document"]);
    });

    it("destroys document proxy on error and rejects empty translate.target", () => {
      const llama = mocks.makeAnswering("plamo");
      expect(() => translating(llama, "hi", { target: "  " }, {})).toThrowError(/translate\.target/);

      mocks.pageTranslationImpl = () => {
        throw new Error("page_translation failed");
      };
      expect(() => translating(llama, "hi", { target: "English" }, {})).toThrowError("page_translation failed");
      expect(mocks.destroyedOrder).toEqual(["mod:engine.document"]);
    });
  });
});
