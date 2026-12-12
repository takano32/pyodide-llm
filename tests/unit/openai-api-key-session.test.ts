import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  buildOpenAiAuthHeaders,
  clearOpenAiApiKey,
  createLocalClient,
  createOpenAiApiKeyStore,
  getSessionApiKey,
  normalizeOpenAiApiKey,
  OPENAI_API_KEY_STORAGE_KEY,
  setSessionApiKey,
  type WorkerLike,
} from "../../src/page/openai-client.ts";

class MemoryStorage implements Storage {
  private readonly data = new Map<string, string>();

  get length(): number {
    return this.data.size;
  }

  clear(): void {
    this.data.clear();
  }

  getItem(key: string): string | null {
    return this.data.get(key) ?? null;
  }

  key(index: number): string | null {
    return [...this.data.keys()][index] ?? null;
  }

  removeItem(key: string): void {
    this.data.delete(key);
  }

  setItem(key: string, value: string): void {
    this.data.set(key, String(value));
  }
}

function makeNoopWorker(): WorkerLike {
  return {
    postMessage() {
      return;
    },
    addEventListener() {
      return;
    },
    removeEventListener() {
      return;
    },
  };
}

describe("T1489: OpenAI-compatible mode session-only API key and clear-key security", () => {
  let localStorageMock: MemoryStorage;
  let sessionStorageMock: MemoryStorage;

  beforeEach(() => {
    localStorageMock = new MemoryStorage();
    sessionStorageMock = new MemoryStorage();
    vi.stubGlobal("localStorage", localStorageMock);
    vi.stubGlobal("sessionStorage", sessionStorageMock);
    clearOpenAiApiKey();
  });

  afterEach(() => {
    clearOpenAiApiKey();
    vi.unstubAllGlobals();
  });

  it("keeps session-only API keys strictly in memory and never writes to localStorage or sessionStorage", () => {
    const localSetSpy = vi.spyOn(localStorageMock, "setItem");
    const sessionSetSpy = vi.spyOn(sessionStorageMock, "setItem");

    const stored = setSessionApiKey("sk-session-only-secret-123");
    expect(stored).toBe("sk-session-only-secret-123");
    expect(getSessionApiKey()).toBe("sk-session-only-secret-123");

    expect(localSetSpy).not.toHaveBeenCalled();
    expect(sessionSetSpy).not.toHaveBeenCalled();
    expect(localStorageMock.getItem(OPENAI_API_KEY_STORAGE_KEY)).toBeNull();
    expect(sessionStorageMock.getItem(OPENAI_API_KEY_STORAGE_KEY)).toBeNull();

    const headers = buildOpenAiAuthHeaders({ extraHeaders: { "Content-Type": "application/json" } });
    expect(headers).toEqual({
      "Content-Type": "application/json",
      Authorization: "Bearer sk-session-only-secret-123",
    });

    // Also verify createLocalClient defaults to persistKey: false (in-memory only)
    const client = createLocalClient({
      worker: makeNoopWorker(),
      apiKey: "sk-client-memory-456",
    });
    expect(client.auth.get()).toBe("sk-client-memory-456");
    expect(localSetSpy).not.toHaveBeenCalled();
    expect(sessionSetSpy).not.toHaveBeenCalled();
    expect(client.auth.buildAuthHeaders()).toEqual({
      Authorization: "Bearer sk-client-memory-456",
    });
  });

  it("clears the key from memory and both Web Storage backends and prevents reuse in subsequent request headers", () => {
    // Opt-in persistence writes to localStorage, and simulate a stray sessionStorage copy too
    setSessionApiKey("sk-persisted-secret-789", { persistKey: true });
    sessionStorageMock.setItem(OPENAI_API_KEY_STORAGE_KEY, "sk-stray-session-copy");

    expect(getSessionApiKey()).toBe("sk-persisted-secret-789");
    expect(localStorageMock.getItem(OPENAI_API_KEY_STORAGE_KEY)).toBe("sk-persisted-secret-789");
    expect(buildOpenAiAuthHeaders().Authorization).toBe("Bearer sk-persisted-secret-789");

    clearOpenAiApiKey();

    expect(getSessionApiKey()).toBeNull();
    expect(getSessionApiKey({ allowPersistedFallback: true })).toBeNull();
    expect(localStorageMock.getItem(OPENAI_API_KEY_STORAGE_KEY)).toBeNull();
    expect(sessionStorageMock.getItem(OPENAI_API_KEY_STORAGE_KEY)).toBeNull();

    // Subsequent headers must omit Authorization even if caller passes a stale Authorization header
    const nextHeaders = buildOpenAiAuthHeaders({
      extraHeaders: {
        "Content-Type": "application/json",
        Authorization: "Bearer stale-should-not-leak",
      },
    });
    expect(nextHeaders).toEqual({ "Content-Type": "application/json" });
    expect("Authorization" in nextHeaders).toBe(false);

    // Verify dedicated client store clear also prevents reuse
    const client = createLocalClient({
      worker: makeNoopWorker(),
      apiKey: "sk-client-ephemeral",
      persistKey: false,
    });
    expect(client.auth.buildAuthHeaders().Authorization).toBe("Bearer sk-client-ephemeral");
    client.auth.clear();
    expect(client.auth.get()).toBeNull();
    expect(client.auth.buildAuthHeaders()).toEqual({});
  });

  it("normalizes empty, null, undefined, and whitespace-only keys cleanly", () => {
    expect(normalizeOpenAiApiKey(undefined)).toBeNull();
    expect(normalizeOpenAiApiKey(null)).toBeNull();
    expect(normalizeOpenAiApiKey("")).toBeNull();
    expect(normalizeOpenAiApiKey("   \t\n  ")).toBeNull();
    expect(normalizeOpenAiApiKey("  sk-trimmed-key  \n")).toBe("sk-trimmed-key");

    const store = createOpenAiApiKeyStore({ persistKey: false });
    expect(store.set("  sk-padded-123\t")).toBe("sk-padded-123");
    expect(store.get()).toBe("sk-padded-123");
    expect(store.buildAuthHeaders()).toEqual({ Authorization: "Bearer sk-padded-123" });

    // Setting empty or whitespace-only key clears memory and produces no Authorization header
    expect(store.set("   ")).toBeNull();
    expect(store.get()).toBeNull();
    expect(store.buildAuthHeaders()).toEqual({});

    expect(store.set("")).toBeNull();
    expect(store.get()).toBeNull();
    expect(buildOpenAiAuthHeaders({ apiKey: "   \n\t " })).toEqual({});
  });
});
