// src/page/hf-mirror.ts (T948.2.1, T948.2.2, T948.2.3):
import { getDomElement } from "./dom-registry.ts";
// Custom Hugging Face mirror (?hf_endpoint= & settings input) with strict scheme validation,
// source badge display, and one-click reset back to default huggingface.co.

export const DEFAULT_HF_ENDPOINT = "https://huggingface.co";
const STORAGE_KEY = "pyodide-llm:hf-endpoint";
const LOCAL_HOSTS = new Set(["localhost", "127.0.0.1", "[::1]", "::1"]);
const BLOCKED_METADATA_HOSTS = new Set(["169.254.169.254", "metadata.google.internal", "0.0.0.0"]);
const CONTROL_CHAR_RE = /[\u0000-\u001f\u007f]/;

/** Validate and normalize a custom HF mirror base URL (https:// or http://localhost only) */
export function validateHfEndpoint(raw: string | null | undefined): string {
  if (!raw) return DEFAULT_HF_ENDPOINT;
  const cleaned = raw.trim();
  if (!cleaned) return DEFAULT_HF_ENDPOINT;
  if (CONTROL_CHAR_RE.test(cleaned)) {
    throw new Error("HF mirror endpoint must not contain control characters");
  }

  let parsed: URL;
  try {
    parsed = new URL(cleaned);
  } catch {
    throw new Error(`Invalid HF mirror endpoint: ${raw}`);
  }

  const scheme = parsed.protocol.toLowerCase();
  const host = parsed.hostname.toLowerCase();
  if (!host) {
    throw new Error(`Invalid HF mirror endpoint (missing host): ${raw}`);
  }
  if (BLOCKED_METADATA_HOSTS.has(host)) {
    throw new Error(`Disallowed HF mirror host ${host}: metadata/unspecified addresses are forbidden`);
  }
  if (parsed.username || parsed.password) {
    throw new Error("HF mirror endpoint must not contain embedded credentials");
  }
  if (parsed.search || parsed.hash) {
    throw new Error("HF mirror endpoint must not contain query parameters or fragments");
  }

  const allowed = scheme === "https:" || (scheme === "http:" && LOCAL_HOSTS.has(host));
  if (!allowed) {
    throw new Error(
      `Disallowed HF mirror scheme/host ${scheme}//${host}: only https:// or http://localhost is permitted`,
    );
  }

  const path = parsed.pathname.replace(/\/+$/, "");
  return `${parsed.origin}${path}`;
}

export function isCustomMirror(endpoint: string | null | undefined): boolean {
  return validateHfEndpoint(endpoint) !== DEFAULT_HF_ENDPOINT;
}

function checkSegment(value: string, label: string): string {
  const cleaned = value.trim().replace(/^\/+|\/+$/g, "");
  if (!cleaned || cleaned.split("/").includes("..") || cleaned.includes("\\")) {
    throw new Error(`Invalid ${label}: ${value}`);
  }
  return cleaned;
}

export function resolveHfUrl(
  repoId: string,
  filename: string,
  revision = "main",
  endpoint?: string | null,
): string {
  const base = validateHfEndpoint(endpoint);
  const repo = checkSegment(repoId, "repoId");
  const rev = checkSegment(revision, "revision");
  const file = checkSegment(filename, "filename");
  return `${base}/${repo}/resolve/${rev}/${file}`;
}

export function readMirrorFromUrl(search: string): string | null {
  const params = new URLSearchParams(search);
  const raw = params.get("hf_endpoint");
  if (!raw) return null;
  return validateHfEndpoint(raw);
}

export function mirrorBadgeText(endpoint: string): string {
  if (!isCustomMirror(endpoint)) return "";
  const parsed = new URL(endpoint);
  return `HF Mirror: ${parsed.host}`;
}

function safeReadStorage(): string | null {
  try {
    return typeof localStorage !== "undefined" ? localStorage.getItem(STORAGE_KEY) : null;
  } catch {
    return null;
  }
}

function safeWriteStorage(value: string | null): void {
  try {
    if (typeof localStorage === "undefined") return;
    if (value) localStorage.setItem(STORAGE_KEY, value);
    else localStorage.removeItem(STORAGE_KEY);
  } catch {
    // ignore storage quota / privacy mode errors
  }
}

/** T948.2.2 & T948.2.3: Mount custom HF mirror input, source badge, and reset button */
export function mountHfMirrorUI(): { getEndpoint: () => string } {
  let current = DEFAULT_HF_ENDPOINT;
  if (typeof window !== "undefined") {
    try {
      const fromUrl = readMirrorFromUrl(window.location.search);
      if (fromUrl) {
        current = fromUrl;
        safeWriteStorage(isCustomMirror(fromUrl) ? fromUrl : null);
      } else {
        const stored = safeReadStorage();
        if (stored) current = validateHfEndpoint(stored);
      }
    } catch (error) {
      console.warn(`hf-mirror: saved mirror URL invalid (${String(error)}): using default Hugging Face endpoint`);
      current = DEFAULT_HF_ENDPOINT;
    }
  }

  if (typeof document === "undefined") {
    return { getEndpoint: () => current };
  }

  const input = getDomElement("hf-endpoint");
  const badge = getDomElement("hf-mirror-badge");
  const resetBtn = getDomElement("hf-mirror-reset");
  const errEl = getDomElement("hf-mirror-error");

  const render = (): void => {
    const custom = isCustomMirror(current);
    if (input instanceof HTMLInputElement) {
      input.value = custom ? current : "";
    }
    if (badge) {
      const text = mirrorBadgeText(current);
      badge.textContent = text;
      badge.hidden = !text;
    }
    if (resetBtn instanceof HTMLButtonElement) {
      resetBtn.hidden = !custom;
    }
    if (errEl) {
      errEl.textContent = "";
      errEl.hidden = true;
    }
  };

  if (input instanceof HTMLInputElement) {
    input.addEventListener("change", () => {
      try {
        current = validateHfEndpoint(input.value);
        safeWriteStorage(isCustomMirror(current) ? current : null);
        render();
      } catch (err) {
        if (errEl) {
          errEl.textContent = err instanceof Error ? err.message : String(err);
          errEl.hidden = false;
        }
      }
    });
  }

  if (resetBtn instanceof HTMLButtonElement) {
    resetBtn.addEventListener("click", () => {
      current = DEFAULT_HF_ENDPOINT;
      safeWriteStorage(null);
      render();
    });
  }

  render();
  return { getEndpoint: () => current };
}

export const RETRYABLE_HF_STATUSES = new Set([429, 502, 503, 504]);

export type HfRetryFetchResult = {
  ok: boolean;
  status: number;
  headers?: { get(name: string): string | null };
  arrayBuffer(): Promise<ArrayBuffer>;
};

export type HfRetryOptions = {
  revision?: string;
  endpoints?: readonly string[];
  maxRetries?: number;
  baseDelayMs?: number;
  signal?: AbortSignal;
  timeoutMs?: number;
  fetchFn?: (url: string, init?: { signal?: AbortSignal }) => Promise<HfRetryFetchResult>;
  sleepFn?: (ms: number) => Promise<void>;
};

function parseRetryAfterMs(headers?: { get(name: string): string | null }): number | null {
  const raw = headers?.get("retry-after");
  if (!raw) return null;
  const sec = Number(raw.trim());
  if (!Number.isFinite(sec) || sec < 0) return null;
  return Math.min(sec * 1000, 5000);
}

function abortError(signal: AbortSignal): Error {
  if (signal.reason instanceof Error) return signal.reason;
  return new DOMException(
    typeof signal.reason === "string" && signal.reason ? signal.reason : "The operation was aborted.",
    "AbortError",
  );
}

function createAttemptSignal(
  callerSignal?: AbortSignal,
  timeoutMs?: number,
): { signal?: AbortSignal; cleanup: () => void } {
  const hasTimeout = typeof timeoutMs === "number" && Number.isFinite(timeoutMs) && timeoutMs > 0;
  if (!callerSignal && !hasTimeout) {
    return { signal: undefined, cleanup: () => {} };
  }
  if (callerSignal && !hasTimeout) {
    return { signal: callerSignal, cleanup: () => {} };
  }
  if (!callerSignal && hasTimeout && typeof AbortSignal !== "undefined" && typeof AbortSignal.timeout === "function") {
    return { signal: AbortSignal.timeout(timeoutMs), cleanup: () => {} };
  }
  const controller = new AbortController();
  const onCallerAbort = (): void => {
    controller.abort(callerSignal?.reason);
  };
  if (callerSignal) {
    if (callerSignal.aborted) {
      controller.abort(callerSignal.reason);
    } else {
      callerSignal.addEventListener("abort", onCallerAbort, { once: true });
    }
  }
  const timer = hasTimeout
    ? setTimeout(() => {
        controller.abort(new DOMException(`HF fetch timed out after ${timeoutMs}ms`, "TimeoutError"));
      }, timeoutMs)
    : undefined;
  return {
    signal: controller.signal,
    cleanup: () => {
      if (timer !== undefined) clearTimeout(timer);
      if (callerSignal) callerSignal.removeEventListener("abort", onCallerAbort);
    },
  };
}

/** T1129: Fetch a Hugging Face file with 429/502/503/504 backoff retry, network/timeout failover, and abort support. */
export async function fetchHfWithMirrorRetry(
  repoId: string,
  filename: string,
  options: HfRetryOptions = {},
): Promise<{ data: Uint8Array; endpoint: string }> {
  if (options.signal?.aborted) {
    throw abortError(options.signal);
  }

  const revision = options.revision ?? "main";
  const maxRetries = options.maxRetries ?? 2;
  const baseDelayMs = options.baseDelayMs ?? 50;
  const fetchFn =
    options.fetchFn ??
    ((url: string, init?: { signal?: AbortSignal }) => (init?.signal ? fetch(url, { signal: init.signal }) : fetch(url)));
  const sleepFn = options.sleepFn ?? ((ms: number) => new Promise<void>((r) => setTimeout(r, ms)));

  const rawEndpoints = options.endpoints && options.endpoints.length > 0 ? options.endpoints : [DEFAULT_HF_ENDPOINT];
  const validated: string[] = [];
  for (const ep of rawEndpoints) {
    const norm = validateHfEndpoint(ep);
    if (!validated.includes(norm)) validated.push(norm);
  }

  let lastStatus = 0;
  let lastError: unknown = null;
  for (const ep of validated) {
    const url = resolveHfUrl(repoId, filename, revision, ep);
    for (let attempt = 0; attempt <= maxRetries; attempt++) {
      if (options.signal?.aborted) {
        throw abortError(options.signal);
      }
      let resp: HfRetryFetchResult | null = null;
      let retryDelayMs: number | null = null;
      const { signal: attemptSignal, cleanup } = createAttemptSignal(options.signal, options.timeoutMs);
      try {
        resp = attemptSignal ? await fetchFn(url, { signal: attemptSignal }) : await fetchFn(url);
        if (resp.ok || resp.status === 200 || resp.status === 206) {
          return { data: new Uint8Array(await resp.arrayBuffer()), endpoint: ep };
        }
      } catch (err) {
        if (options.signal?.aborted) {
          throw err;
        }
        resp = null;
        lastError = err;
        lastStatus = 0;
        if (attempt < maxRetries) {
          retryDelayMs = baseDelayMs * 2 ** attempt;
        }
      } finally {
        cleanup();
      }

      if (resp === null) {
        if (retryDelayMs !== null) {
          await sleepFn(retryDelayMs);
        }
        continue;
      }

      lastStatus = resp.status;
      lastError = null;
      if (!RETRYABLE_HF_STATUSES.has(resp.status)) {
        throw new Error(`HF fetch failed with non-retryable HTTP ${resp.status} for ${url}`);
      }
      if (attempt < maxRetries) {
        const ra = parseRetryAfterMs(resp.headers);
        const delay = ra !== null ? ra : baseDelayMs * 2 ** attempt;
        await sleepFn(delay);
      }
    }
  }

  const detail =
    lastError !== null
      ? `last error: ${lastError instanceof Error ? lastError.message : String(lastError)}`
      : `last HTTP ${lastStatus}`;
  throw new Error(`HF fetch failed after exhausting mirrors [${validated.join(", ")}] (${detail})`);
}
