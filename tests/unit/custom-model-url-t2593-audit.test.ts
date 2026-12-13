// T2593: Audit & regression tests for custom model URL registration —
// user-supplied Hugging Face repo / GGUF file / mirror URL validation,
// scheme & path-traversal rejection, local storage persistence / reload /
// delete round-trip, and corrupt JSON resilience.

import { afterEach, describe, expect, it, vi } from "vitest";
import {
  DEFAULT_HF_ENDPOINT,
  isCustomMirror,
  mirrorBadgeText,
  mountHfMirrorUI,
  readMirrorFromUrl,
  resolveHfUrl,
  validateHfEndpoint,
} from "../../src/page/hf-mirror.ts";
import { classifyLocalSelection } from "../../src/page/local-loader.ts";
import {
  bestGguf,
  noteOf,
  REPOSITORY,
  REVISION,
  SAFETENSORS,
  settled,
  unlisted,
} from "../../src/page/repository.ts";
import { parseJson, RememberedModelSchema } from "../../src/runtime/schemas.ts";

class MemoryStorage implements Storage {
  private readonly store = new Map<string, string>();

  get length(): number {
    return this.store.size;
  }

  clear(): void {
    this.store.clear();
  }

  getItem(key: string): string | null {
    return this.store.get(key) ?? null;
  }

  key(index: number): string | null {
    return [...this.store.keys()][index] ?? null;
  }

  removeItem(key: string): void {
    this.store.delete(key);
  }

  setItem(key: string, value: string): void {
    this.store.set(key, value);
  }
}

class ThrowingStorage implements Storage {
  readonly length = 0;

  clear(): void {
    throw new Error("SecurityError: storage unavailable");
  }

  getItem(): string | null {
    throw new Error("SecurityError: storage unavailable");
  }

  key(): string | null {
    throw new Error("SecurityError: storage unavailable");
  }

  removeItem(): void {
    throw new Error("SecurityError: storage unavailable");
  }

  setItem(): void {
    throw new Error("QuotaExceededError: storage full");
  }
}

async function importAddressWithSearch(search: string) {
  vi.resetModules();
  vi.stubGlobal("location", { search });
  vi.stubGlobal("navigator", { deviceMemory: 8, hardwareConcurrency: 4 });
  return import("../../src/page/address.ts");
}

async function importRememberedWithStorage(storage: Storage, search = "") {
  vi.resetModules();
  vi.stubGlobal("location", { search });
  vi.stubGlobal("navigator", { deviceMemory: 8, hardwareConcurrency: 4 });
  vi.stubGlobal("localStorage", storage);
  return import("../../src/page/remembered.ts");
}

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe("T2593: custom model URL & Hugging Face repo / GGUF validation", () => {
  it("accepts valid HF repo IDs, revisions, GGUF file paths, and HTTPS/localhost mirror URLs", async () => {
    expect(REPOSITORY.test("bartowski/SmolLM2-135M-Instruct-GGUF")).toBe(true);
    expect(REPOSITORY.test("Qwen/Qwen3-0.6B")).toBe(true);
    expect(REVISION.test("main")).toBe(true);
    expect(REVISION.test("09816acd5d99df7be770d85ea30822623dab342c")).toBe(true);
    expect(REVISION.test("v1.2.3-rc1")).toBe(true);

    const address = await importAddressWithSearch(
      "?hf=bartowski/SmolLM2-135M-Instruct-GGUF&revision=09816acd5d99df7be770d85ea30822623dab342c&file=SmolLM2-135M-Instruct-Q8_0.gguf",
    );
    expect(address.FILE.test("SmolLM2-135M-Instruct-Q8_0.gguf")).toBe(true);
    expect(address.FILE.test("subdir/model.Q4_K_M.gguf")).toBe(true);
    expect(address.fromUrl).toBeDefined();

    const entry = unlisted(address.fromUrl);
    expect(entry).toBeDefined();
    if (!entry) return;
    expect(entry.id).toBe("local");
    expect(entry.hf.repo).toBe("bartowski/SmolLM2-135M-Instruct-GGUF");
    expect(entry.hf.revision).toBe("09816acd5d99df7be770d85ea30822623dab342c");
    expect(entry.hf.weights).toBe("SmolLM2-135M-Instruct-Q8_0.gguf");
    expect(entry.note).toBe(noteOf(entry.hf.revision, entry.hf.weights));

    // Mirror endpoint & GGUF resolve URL construction
    expect(validateHfEndpoint("https://hf-mirror.com/")).toBe("https://hf-mirror.com");
    expect(validateHfEndpoint("https://mirror.example.org/hf///")).toBe(
      "https://mirror.example.org/hf",
    );
    expect(validateHfEndpoint("http://localhost:8080/")).toBe("http://localhost:8080");
    expect(validateHfEndpoint("http://127.0.0.1:9000")).toBe("http://127.0.0.1:9000");
    expect(
      resolveHfUrl(
        "bartowski/SmolLM2-135M-Instruct-GGUF",
        "SmolLM2-135M-Instruct-Q8_0.gguf",
        "09816acd5d99df7be770d85ea30822623dab342c",
        "https://hf-mirror.com/",
      ),
    ).toBe(
      "https://hf-mirror.com/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/09816acd5d99df7be770d85ea30822623dab342c/SmolLM2-135M-Instruct-Q8_0.gguf",
    );
    expect(readMirrorFromUrl("?hf_endpoint=https://hf-mirror.com/")).toBe("https://hf-mirror.com");
    expect(mirrorBadgeText("https://hf-mirror.com")).toBe("HF Mirror: hf-mirror.com");
  });

  it("accepts valid HTTPS checkpoint + tokenizer URL pairs and rejects non-HTTPS, javascript:, data:, and malformed URLs", async () => {
    const valid = await importAddressWithSearch(
      "?checkpoint=https://cdn.example.org/models/tiny.bin&tokenizer=https://cdn.example.org/models/tokenizer.bin",
    );
    expect(valid.fromUrl).toBeDefined();
    expect(valid.fromUrl?.id).toBe("local");
    expect(valid.fromUrl?.url).toEqual({
      checkpoint: "https://cdn.example.org/models/tiny.bin",
      tokenizer: "https://cdn.example.org/models/tokenizer.bin",
    });

    const rejectedQueryStrings = [
      "?checkpoint=javascript:alert(1)&tokenizer=https://cdn.example.org/tok.bin",
      "?checkpoint=https://cdn.example.org/m.bin&tokenizer=data:text/plain,evil",
      "?checkpoint=http://insecure.example.org/m.bin&tokenizer=https://cdn.example.org/tok.bin",
      "?checkpoint=file:///etc/passwd&tokenizer=https://cdn.example.org/tok.bin",
      "?checkpoint=not-a-url&tokenizer=https://cdn.example.org/tok.bin",
      "?hf=../escape/repo",
      "?hf=owner/..",
      "?hf=only-one-segment",
      "?hf=javascript:alert(1)/repo",
      "?hf=owner/repo&revision=../main",
      "?hf=owner/repo&file=../secret.gguf",
      "?hf=owner/repo&file=dir/../secret.gguf",
      `?hf=owner/repo&file=${"a".repeat(257)}.gguf`,
    ];

    for (const search of rejectedQueryStrings) {
      const mod = await importAddressWithSearch(search);
      expect(mod.fromUrl, `expected fromUrl to reject ${search}`).toBeUndefined();
    }

    const rejectedEndpoints = [
      "javascript:alert(1)",
      "data:text/html,<script>alert(1)</script>",
      "file:///etc/passwd",
      "ftp://mirror.example.org",
      "http://mirror.example.org",
      "https://169.254.169.254",
      "https://metadata.google.internal",
      "https://0.0.0.0",
      "https://user:pass@hf-mirror.com",
      "https://hf-mirror.com?token=leak",
      "https://hf-mirror.com#frag",
      "https://hf-mirror.com/\r\nInjected: 1",
      "://malformed",
    ];
    for (const bad of rejectedEndpoints) {
      expect(() => validateHfEndpoint(bad), `expected validateHfEndpoint to reject ${bad}`).toThrow();
    }

    expect(() => resolveHfUrl("../evil/repo", "model.gguf")).toThrow(/Invalid repoId/);
    expect(() => resolveHfUrl("owner/repo", "../model.gguf")).toThrow(/Invalid filename/);
    expect(() => resolveHfUrl("owner/repo", "sub\\model.gguf")).toThrow(/Invalid filename/);
    expect(() => resolveHfUrl("owner/repo", "model.gguf", "main/../other")).toThrow(
      /Invalid revision/,
    );
  });

  it("selects the best readable GGUF from custom HF repo listings while ignoring mmproj/imatrix and validating local selections", async () => {
    const address = await importAddressWithSearch("");
    const baseEntry = address.hfEntry("custom-org/test-model-gguf", "main");
    expect(baseEntry.hf.weights).toBe(SAFETENSORS);

    const files = [
      { path: "imatrix.gguf", size: 1_000_000 },
      { path: "mmproj-model-f16.gguf", size: 200_000_000 },
      { path: "model-Q4_K_M.gguf", size: 500_000_000 },
      { path: "model-Q8_0.gguf", size: 900_000_000 },
    ];
    expect(bestGguf(files)).toEqual({ path: "model-Q8_0.gguf", size: 900_000_000 });

    const resolved = settled(baseEntry, files);
    expect(resolved.hf.weights).toBe("model-Q8_0.gguf");
    expect(resolved.download).toBe(900_000_000);
    expect(resolved.note).toBe("Hugging Face · model-Q8_0.gguf");

    expect(() => settled(baseEntry, [{ path: "README.md", size: 1024 }])).toThrow(
      /has no model\.safetensors and no GGUF file/,
    );

    const ggufPlan = classifyLocalSelection([{ name: "custom-Q4_K_M.gguf", size: 512_000_000 }]);
    expect(ggufPlan.mode).toBe("gguf");
    expect(ggufPlan.modelName).toBe("custom-Q4_K_M");
    expect(ggufPlan.totalBytes).toBe(512_000_000);

    expect(() => classifyLocalSelection([{ name: "notes.txt", size: 128 }])).toThrow(
      /Select a \.gguf file or an HF model folder/,
    );
  });
});

describe("T2593: local persistence, reload, delete flow, and corrupt JSON resilience", () => {
  it("persists, reloads, and deletes custom HF mirror URLs via localStorage and falls back safely on corrupt stored values", () => {
    const storage = new MemoryStorage();
    const warnSpy = vi.spyOn(console, "warn").mockImplementation(() => {});
    vi.stubGlobal("localStorage", storage);

    // 1. Register custom mirror via URL query -> persisted to localStorage
    vi.stubGlobal("window", { location: { search: "?hf_endpoint=https://hf-mirror.example.org/" } });
    const first = mountHfMirrorUI();
    expect(first.getEndpoint()).toBe("https://hf-mirror.example.org");
    expect(isCustomMirror(first.getEndpoint())).toBe(true);
    expect(storage.getItem("pyodide-llm:hf-endpoint")).toBe("https://hf-mirror.example.org");

    // 2. Reload without query param -> restored from localStorage
    vi.stubGlobal("window", { location: { search: "" } });
    const reloaded = mountHfMirrorUI();
    expect(reloaded.getEndpoint()).toBe("https://hf-mirror.example.org");

    // 3. Reset to default endpoint -> removes key from localStorage (delete flow)
    vi.stubGlobal("window", { location: { search: `?hf_endpoint=${DEFAULT_HF_ENDPOINT}` } });
    const reset = mountHfMirrorUI();
    expect(reset.getEndpoint()).toBe(DEFAULT_HF_ENDPOINT);
    expect(storage.getItem("pyodide-llm:hf-endpoint")).toBeNull();

    // 4. Corrupt / malicious stored endpoint -> falls back to DEFAULT_HF_ENDPOINT without throwing
    storage.setItem("pyodide-llm:hf-endpoint", "javascript:alert(1)");
    vi.stubGlobal("window", { location: { search: "" } });
    const recovered = mountHfMirrorUI();
    expect(recovered.getEndpoint()).toBe(DEFAULT_HF_ENDPOINT);
    expect(warnSpy).toHaveBeenCalled();
  });

  it("round-trips save, recall, legacy promotion, and deletion in remembered storage and survives corrupt JSON", async () => {
    const storage = new MemoryStorage();
    const remembered = await importRememberedWithStorage(storage);

    const payload = JSON.stringify({ id: "hf-smollm2-135m-instruct", kept: true });
    expect(remembered.keep("pyodide-llm:model", payload)).toBe(true);
    expect(
      remembered.recall(
        "pyodide-llm:model",
        (text) => parseJson(RememberedModelSchema, text),
        undefined,
      ),
    ).toEqual({ id: "hf-smollm2-135m-instruct", kept: true });

    // Delete flow (null removes item)
    expect(remembered.keep("pyodide-llm:model", null)).toBe(true);
    expect(storage.getItem("pyodide-llm:model")).toBeNull();
    expect(
      remembered.recall(
        "pyodide-llm:model",
        (text) => parseJson(RememberedModelSchema, text),
        undefined,
      ),
    ).toBeUndefined();

    // Legacy key promotion into canonical key
    storage.setItem("model", JSON.stringify({ id: "hf-smollm2-135m", kept: false }));
    const promoted = remembered.recallWithLegacyFallback(
      "pyodide-llm:model",
      "model",
      (text) => parseJson(RememberedModelSchema, text),
      undefined,
    );
    expect(promoted).toEqual({ id: "hf-smollm2-135m", kept: false });
    expect(storage.getItem("pyodide-llm:model")).toBe(
      JSON.stringify({ id: "hf-smollm2-135m", kept: false }),
    );

    // Corrupt JSON and invalid schema payloads must degrade gracefully to undefined
    const corruptValues = [
      "{not-valid-json",
      "null",
      "[]",
      JSON.stringify({ id: 12345 }),
      JSON.stringify({ id: "hf-smollm2-135m", kept: "yes" }),
    ];
    for (const corrupt of corruptValues) {
      storage.setItem("pyodide-llm:model", corrupt);
      expect(
        remembered.recall(
          "pyodide-llm:model",
          (text) => parseJson(RememberedModelSchema, text),
          undefined,
        ),
        `expected corrupt payload ${corrupt} to return undefined`,
      ).toBeUndefined();
    }

    // Extra unknown keys are stripped by RememberedModelSchema rather than leaking through
    storage.setItem(
      "pyodide-llm:model",
      JSON.stringify({ id: "hf-smollm2-135m", unexpected: true }),
    );
    expect(
      remembered.recall(
        "pyodide-llm:model",
        (text) => parseJson(RememberedModelSchema, text),
        undefined,
      ),
    ).toEqual({ id: "hf-smollm2-135m" });

    // Distinct persistence keys for unlisted custom HF GGUF entries
    const keyA = remembered.keptAs({
      id: "local",
      hf: { repo: "owner/repo", revision: "main", weights: "model-Q4_K_M.gguf" },
    });
    const keyB = remembered.keptAs({
      id: "local",
      hf: { repo: "owner/repo", revision: "main", weights: "model-Q8_0.gguf" },
    });
    expect(keyA).toBe("hf:owner/repo@main/model-Q4_K_M.gguf");
    expect(keyB).toBe("hf:owner/repo@main/model-Q8_0.gguf");
    expect(keyA).not.toBe(keyB);
    expect(remembered.gpuKey({ id: "local", hf: { repo: "owner/repo", revision: "main", weights: "model-Q8_0.gguf" } })).toBe(
      "gpu:hf:owner/repo@main/model-Q8_0.gguf",
    );
  });

  it("handles unavailable or quota-throwing storage without crashing", async () => {
    const broken = new ThrowingStorage();
    const remembered = await importRememberedWithStorage(broken);

    expect(remembered.keep("pyodide-llm:model", '{"id":"x"}')).toBe(false);
    expect(remembered.keep("pyodide-llm:model", null)).toBe(false);
    expect(
      remembered.recall(
        "pyodide-llm:model",
        (text) => parseJson(RememberedModelSchema, text),
        undefined,
      ),
    ).toBeUndefined();
  });
});
