// Thin OpenAI-compatible chat.completions browser client wrapping the inference Worker (T930.2, T1489).
import type { FromWorker, Sampled, Stats, ToWorker } from "../runtime/contracts/messages.ts";

export const OPENAI_API_KEY_STORAGE_KEY = "pyodide-llm:openai-api-key";

export type OpenAiApiKeyOptions = {
  /**
   * When `false` (default), the API key stays strictly in memory for the current
   * session and is never written to `localStorage` or `sessionStorage`.
   * Set to `true` only to explicitly opt in to `localStorage` persistence.
   */
  persistKey?: boolean;
  /** Optional custom Web Storage key name (defaults to `OPENAI_API_KEY_STORAGE_KEY`). */
  storageKey?: string;
};

export type OpenAiApiKeyReadOptions = {
  /** Allow falling back to `localStorage` if no in-memory key is set. Defaults to the store's `persistKey` setting. */
  allowPersistedFallback?: boolean;
  /** Optional custom Web Storage key name. */
  storageKey?: string;
};

export interface OpenAiApiKeyStore {
  set(rawKey: string | null | undefined, options?: OpenAiApiKeyOptions): string | null;
  get(options?: OpenAiApiKeyReadOptions): string | null;
  clear(storageKey?: string): void;
  buildAuthHeaders(extraHeaders?: Record<string, string>): Record<string, string>;
}

type StorageLike = Pick<Storage, "getItem" | "setItem" | "removeItem">;

export function normalizeOpenAiApiKey(rawKey: string | null | undefined): string | null {
  if (typeof rawKey !== "string") return null;
  const trimmed = rawKey.trim();
  return trimmed.length > 0 ? trimmed : null;
}

function getBrowserStorage(kind: "localStorage" | "sessionStorage"): StorageLike | null {
  try {
    const storage = kind === "localStorage" ? globalThis.localStorage : globalThis.sessionStorage;
    if (
      storage &&
      typeof storage.getItem === "function" &&
      typeof storage.setItem === "function" &&
      typeof storage.removeItem === "function"
    ) {
      return storage;
    }
    return null;
  } catch (_err: unknown) {
    return null;
  }
}

function safeStorageGet(storage: StorageLike | null, key: string): string | null {
  if (!storage) return null;
  try {
    return normalizeOpenAiApiKey(storage.getItem(key));
  } catch (_err: unknown) {
    return null;
  }
}

function safeStorageSet(storage: StorageLike | null, key: string, value: string): boolean {
  if (!storage) return false;
  try {
    storage.setItem(key, value);
    return true;
  } catch (_err: unknown) {
    return false;
  }
}

function safeStorageRemove(storage: StorageLike | null, key: string): boolean {
  if (!storage) return false;
  try {
    storage.removeItem(key);
    return true;
  } catch (_err: unknown) {
    return false;
  }
}

function copyHeadersWithoutAuth(extraHeaders?: Record<string, string>): Record<string, string> {
  const headers: Record<string, string> = {};
  if (!extraHeaders) return headers;
  for (const [name, value] of Object.entries(extraHeaders)) {
    if (name.toLowerCase() !== "authorization") {
      headers[name] = value;
    }
  }
  return headers;
}

export function createOpenAiApiKeyStore(defaultOptions: OpenAiApiKeyOptions = {}): OpenAiApiKeyStore {
  let memoryKey: string | null = null;
  const defaultPersist = defaultOptions.persistKey ?? false;
  const defaultStorageKey = defaultOptions.storageKey ?? OPENAI_API_KEY_STORAGE_KEY;

  return {
    set(rawKey: string | null | undefined, options?: OpenAiApiKeyOptions): string | null {
      const normalized = normalizeOpenAiApiKey(rawKey);
      const persist = options?.persistKey ?? defaultPersist;
      const storageKey = options?.storageKey ?? defaultStorageKey;

      memoryKey = normalized;

      if (normalized === null) {
        if (persist) {
          safeStorageRemove(getBrowserStorage("localStorage"), storageKey);
          safeStorageRemove(getBrowserStorage("sessionStorage"), storageKey);
        }
        return null;
      }

      if (persist) {
        safeStorageSet(getBrowserStorage("localStorage"), storageKey, normalized);
      }

      return normalized;
    },

    get(options?: OpenAiApiKeyReadOptions): string | null {
      if (memoryKey !== null) return memoryKey;
      const allowPersisted = options?.allowPersistedFallback ?? defaultPersist;
      if (!allowPersisted) return null;
      const storageKey = options?.storageKey ?? defaultStorageKey;
      return safeStorageGet(getBrowserStorage("localStorage"), storageKey);
    },

    clear(storageKey?: string): void {
      memoryKey = null;
      const keyName = storageKey ?? defaultStorageKey;
      safeStorageRemove(getBrowserStorage("localStorage"), keyName);
      safeStorageRemove(getBrowserStorage("sessionStorage"), keyName);
    },

    buildAuthHeaders(extraHeaders?: Record<string, string>): Record<string, string> {
      const headers = copyHeadersWithoutAuth(extraHeaders);
      const activeKey = this.get();
      if (activeKey !== null) {
        headers.Authorization = `Bearer ${activeKey}`;
      }
      return headers;
    },
  };
}

const defaultSessionKeyStore = createOpenAiApiKeyStore({ persistKey: false });

export function setSessionApiKey(
  rawKey: string | null | undefined,
  options?: OpenAiApiKeyOptions,
): string | null {
  return defaultSessionKeyStore.set(rawKey, options);
}

export function getSessionApiKey(options?: OpenAiApiKeyReadOptions): string | null {
  return defaultSessionKeyStore.get(options);
}

export function clearOpenAiApiKey(storageKey?: string): void {
  defaultSessionKeyStore.clear(storageKey);
}

export function buildOpenAiAuthHeaders(options?: {
  apiKey?: string | null;
  extraHeaders?: Record<string, string>;
}): Record<string, string> {
  const headers = copyHeadersWithoutAuth(options?.extraHeaders);
  const resolvedKey =
    options && "apiKey" in options
      ? normalizeOpenAiApiKey(options.apiKey)
      : defaultSessionKeyStore.get();
  if (resolvedKey !== null) {
    headers.Authorization = `Bearer ${resolvedKey}`;
  }
  return headers;
}

export type ChatRole = "system" | "user" | "assistant" | "tool";

export type ChatCompletionMessage = {
  role: ChatRole;
  content: string;
  name?: string;
};

export type ChatCompletionCreateParamsBase = {
  model?: string;
  messages: ChatCompletionMessage[];
  temperature?: number;
  top_p?: number;
  max_tokens?: number;
  stop?: string | string[];
  seed?: number;
  presence_penalty?: number;
  frequency_penalty?: number;
  logit_bias?: Record<string, number>;
  signal?: AbortSignal;
};

export type ChatCompletionCreateParamsNonStreaming = ChatCompletionCreateParamsBase & {
  stream?: false;
};

export type ChatCompletionCreateParamsStreaming = ChatCompletionCreateParamsBase & {
  stream: true;
};

export type ChatCompletionCreateParams =
  | ChatCompletionCreateParamsNonStreaming
  | ChatCompletionCreateParamsStreaming;

export type ChatCompletionUsage = {
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
};

export type ChatCompletionResponse = {
  id: string;
  object: "chat.completion";
  created: number;
  model: string;
  choices: Array<{
    index: number;
    message: { role: "assistant"; content: string };
    finish_reason: "stop" | "length";
  }>;
  usage: ChatCompletionUsage;
};

export type ChatCompletionChunk = {
  id: string;
  object: "chat.completion.chunk";
  created: number;
  model: string;
  choices: Array<{
    index: number;
    delta: { role?: "assistant"; content?: string };
    finish_reason: "stop" | "length" | null;
  }>;
};

export type OpenAIErrorCode =
  | "invalid_request_error"
  | "context_length_exceeded"
  | "request_aborted"
  | "model_not_ready"
  | "internal_error";

export type OpenAIErrorPayload = {
  error: {
    message: string;
    type: string;
    param: string | null;
    code: OpenAIErrorCode;
  };
};

export class OpenAICompatError extends Error {
  readonly code: OpenAIErrorCode;
  readonly type: string;
  readonly param: string | null;
  readonly status: number;

  constructor(
    message: string,
    options: { code?: OpenAIErrorCode; type?: string; param?: string | null; status?: number } = {},
  ) {
    super(message);
    this.name = "OpenAICompatError";
    this.code = options.code ?? "internal_error";
    this.type = options.type ?? (this.code === "invalid_request_error" ? "invalid_request_error" : "api_error");
    this.param = options.param ?? null;
    this.status = options.status ?? (this.code === "invalid_request_error" ? 400 : this.code === "request_aborted" ? 499 : 500);
  }

  toJSON(): OpenAIErrorPayload {
    return {
      error: {
        message: this.message,
        type: this.type,
        param: this.param,
        code: this.code,
      },
    };
  }
}

export type WorkerLike = {
  postMessage(message: ToWorker): void;
  addEventListener(type: "message", listener: (event: MessageEvent<FromWorker>) => void): void;
  removeEventListener(type: "message", listener: (event: MessageEvent<FromWorker>) => void): void;
};

export type LocalClientOptions = {
  worker: WorkerLike;
  model?: string;
  defaultOptions?: Sampled;
  apiKey?: string | null;
  /**
   * When `false` (default), `apiKey` is held in memory only and never written to
   * `localStorage` or `sessionStorage`.
   */
  persistKey?: boolean;
  apiKeyStorageKey?: string;
};

export interface LocalOpenAIClient {
  chat: {
    completions: {
      create(params: ChatCompletionCreateParamsNonStreaming): Promise<ChatCompletionResponse>;
      create(params: ChatCompletionCreateParamsStreaming): AsyncIterable<ChatCompletionChunk>;
      create(params: ChatCompletionCreateParams): Promise<ChatCompletionResponse> | AsyncIterable<ChatCompletionChunk>;
    };
  };
  auth: OpenAiApiKeyStore;
}

export function normalizeOpenAIError(err: unknown): OpenAICompatError {
  if (err instanceof OpenAICompatError) return err;
  const message = err instanceof Error ? err.message : String(err);
  if (/abort/i.test(message)) {
    return new OpenAICompatError(message, { code: "request_aborted", type: "aborted", status: 499 });
  }
  if (/context|seq_len|too long/i.test(message)) {
    return new OpenAICompatError(message, { code: "context_length_exceeded", type: "invalid_request_error", status: 400 });
  }
  if (/not ready|no model/i.test(message)) {
    return new OpenAICompatError(message, { code: "model_not_ready", type: "invalid_request_error", status: 400 });
  }
  return new OpenAICompatError(message, { code: "internal_error", type: "api_error", status: 500 });
}

function messagesToPrompt(messages: ChatCompletionMessage[]): string {
  if (!Array.isArray(messages) || messages.length === 0) {
    throw new OpenAICompatError("'messages' must be a non-empty array", {
      code: "invalid_request_error",
      param: "messages",
      status: 400,
    });
  }
  const lines = messages.map((m, i) => {
    if (!m || typeof m.role !== "string" || typeof m.content !== "string") {
      throw new OpenAICompatError(`messages[${i}] must have string role and content`, {
        code: "invalid_request_error",
        param: "messages",
        status: 400,
      });
    }
    return `${m.role}: ${m.content}`;
  });
  lines.push("assistant:");
  return lines.join("\n");
}

function buildGeneratePayload(params: ChatCompletionCreateParams, defaults: Sampled): ToWorker {
  const prompt = messagesToPrompt(params.messages);
  const stop = typeof params.stop === "string"
    ? (params.stop ? [params.stop] : undefined)
    : Array.isArray(params.stop)
      ? params.stop
      : defaults.stop;
  return {
    type: "generate",
    prompt,
    echo: false,
    ...defaults,
    ...(params.max_tokens !== undefined ? { steps: params.max_tokens } : {}),
    ...(params.temperature !== undefined ? { temperature: params.temperature } : {}),
    ...(params.top_p !== undefined ? { topp: params.top_p } : {}),
    ...(params.seed !== undefined ? { seed: params.seed } : {}),
    ...(params.presence_penalty !== undefined ? { presence_penalty: params.presence_penalty } : {}),
    ...(params.frequency_penalty !== undefined ? { frequency_penalty: params.frequency_penalty } : {}),
    ...(params.logit_bias !== undefined ? { logit_bias: params.logit_bias } : {}),
    ...(stop ? { stop } : {}),
  };
}

function makeCompletionId(): string {
  return `chatcmpl-${Math.random().toString(36).slice(2, 12)}${Date.now().toString(36)}`;
}

function finishReasonOf(stats: Stats, maxTokens: number | undefined): "stop" | "length" {
  if (maxTokens !== undefined && maxTokens > 0 && stats.sampled >= maxTokens) return "length";
  return "stop";
}

function createStreamingIterable(
  worker: WorkerLike,
  modelName: string,
  params: ChatCompletionCreateParamsStreaming,
  defaults: Sampled,
): AsyncIterable<ChatCompletionChunk> {
  return {
    [Symbol.asyncIterator](): AsyncIterator<ChatCompletionChunk> {
      const id = makeCompletionId();
      const created = Math.floor(Date.now() / 1000);
      const queue: Array<ChatCompletionChunk | Error> = [];
      let done = false;
      let started = false;
      let waiting: ((res: IteratorResult<ChatCompletionChunk>) => void) | null = null;
      let waitingReject: ((err: unknown) => void) | null = null;

      const push = (item: ChatCompletionChunk | Error) => {
        if (waiting && waitingReject) {
          const resolve = waiting;
          const reject = waitingReject;
          waiting = null;
          waitingReject = null;
          if (item instanceof Error) reject(item);
          else resolve({ value: item, done: false });
          return;
        }
        queue.push(item);
      };

      const finish = () => {
        done = true;
        cleanup();
        if (waiting) {
          const resolve = waiting;
          waiting = null;
          waitingReject = null;
          resolve({ value: undefined, done: true });
        }
      };

      const onAbort = () => {
        worker.postMessage({ type: "stop" });
        push(new OpenAICompatError("Request aborted by AbortSignal", { code: "request_aborted", type: "aborted", status: 499 }));
        done = true;
        cleanup();
      };

      const onMessage = (event: MessageEvent<FromWorker>) => {
        const msg = event.data;
        if (msg.type === "token") {
          if (msg.text) {
            push({
              id,
              object: "chat.completion.chunk",
              created,
              model: modelName,
              choices: [{ index: 0, delta: { content: msg.text }, finish_reason: null }],
            });
          }
        } else if (msg.type === "done") {
          push({
            id,
            object: "chat.completion.chunk",
            created,
            model: modelName,
            choices: [{ index: 0, delta: {}, finish_reason: finishReasonOf(msg, params.max_tokens) }],
          });
          finish();
        } else if (msg.type === "error") {
          push(normalizeOpenAIError(msg.message));
          done = true;
          cleanup();
        }
      };

      const cleanup = () => {
        worker.removeEventListener("message", onMessage);
        params.signal?.removeEventListener("abort", onAbort);
      };

      const start = () => {
        if (started) return;
        started = true;
        if (params.signal?.aborted) {
          onAbort();
          return;
        }
        push({
          id,
          object: "chat.completion.chunk",
          created,
          model: modelName,
          choices: [{ index: 0, delta: { role: "assistant" }, finish_reason: null }],
        });
        worker.addEventListener("message", onMessage);
        params.signal?.addEventListener("abort", onAbort, { once: true });
        worker.postMessage(buildGeneratePayload(params, defaults));
      };

      return {
        next(): Promise<IteratorResult<ChatCompletionChunk>> {
          start();
          if (queue.length > 0) {
            const nextItem = queue.shift();
            if (nextItem instanceof Error) return Promise.reject(nextItem);
            if (nextItem !== undefined) return Promise.resolve({ value: nextItem, done: false });
          }
          if (done) return Promise.resolve({ value: undefined, done: true });
          return new Promise<IteratorResult<ChatCompletionChunk>>((resolve, reject) => {
            waiting = resolve;
            waitingReject = reject;
          });
        },
        return(): Promise<IteratorResult<ChatCompletionChunk>> {
          if (!done) {
            worker.postMessage({ type: "stop" });
            done = true;
          }
          cleanup();
          return Promise.resolve({ value: undefined, done: true });
        },
      };
    },
  };
}

function createNonStreamingCompletion(
  worker: WorkerLike,
  modelName: string,
  params: ChatCompletionCreateParamsNonStreaming,
  defaults: Sampled,
): Promise<ChatCompletionResponse> {
  return new Promise<ChatCompletionResponse>((resolve, reject) => {
    if (params.signal?.aborted) {
      reject(new OpenAICompatError("Request aborted by AbortSignal", { code: "request_aborted", type: "aborted", status: 499 }));
      return;
    }
    const id = makeCompletionId();
    const created = Math.floor(Date.now() / 1000);
    const pieces: string[] = [];

    const cleanup = () => {
      worker.removeEventListener("message", onMessage);
      params.signal?.removeEventListener("abort", onAbort);
    };

    const onAbort = () => {
      cleanup();
      worker.postMessage({ type: "stop" });
      reject(new OpenAICompatError("Request aborted by AbortSignal", { code: "request_aborted", type: "aborted", status: 499 }));
    };

    const onMessage = (event: MessageEvent<FromWorker>) => {
      const msg = event.data;
      if (msg.type === "token") {
        pieces.push(msg.text);
      } else if (msg.type === "done") {
        cleanup();
        const promptTokens = msg.prompt_tokens ?? 0;
        const completionTokens = msg.sampled ?? msg.tokens ?? 0;
        resolve({
          id,
          object: "chat.completion",
          created,
          model: modelName,
          choices: [
            {
              index: 0,
              message: { role: "assistant", content: pieces.join("") },
              finish_reason: finishReasonOf(msg, params.max_tokens),
            },
          ],
          usage: {
            prompt_tokens: promptTokens,
            completion_tokens: completionTokens,
            total_tokens: promptTokens + completionTokens,
          },
        });
      } else if (msg.type === "error") {
        cleanup();
        reject(normalizeOpenAIError(msg.message));
      }
    };

    worker.addEventListener("message", onMessage);
    params.signal?.addEventListener("abort", onAbort, { once: true });
    try {
      worker.postMessage(buildGeneratePayload(params, defaults));
    } catch (err) {
      cleanup();
      reject(normalizeOpenAIError(err));
    }
  });
}

export function createLocalClient(options: LocalClientOptions): LocalOpenAIClient {
  const defaultModel = options.model ?? "local";
  const defaults: Sampled = options.defaultOptions ?? {};
  const auth = createOpenAiApiKeyStore({
    persistKey: options.persistKey ?? false,
    storageKey: options.apiKeyStorageKey,
  });
  if (options.apiKey !== undefined) {
    auth.set(options.apiKey, { persistKey: options.persistKey ?? false });
  }

  function create(params: ChatCompletionCreateParamsNonStreaming): Promise<ChatCompletionResponse>;
  function create(params: ChatCompletionCreateParamsStreaming): AsyncIterable<ChatCompletionChunk>;
  function create(params: ChatCompletionCreateParams): Promise<ChatCompletionResponse> | AsyncIterable<ChatCompletionChunk>;
  function create(params: ChatCompletionCreateParams): Promise<ChatCompletionResponse> | AsyncIterable<ChatCompletionChunk> {
    const modelName = params.model ?? defaultModel;
    if (params.stream) {
      return createStreamingIterable(options.worker, modelName, params, defaults);
    }
    return createNonStreamingCompletion(options.worker, modelName, params, defaults);
  }

  return {
    chat: {
      completions: {
        create,
      },
    },
    auth,
  };
}
