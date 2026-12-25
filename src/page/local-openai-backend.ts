// src/page/local-openai-backend.ts (T3181.1): Optional external OpenAI-compatible HTTP backend
// (e.g. `fermion serve neutrino-2`, `llama-server`, Ollama) with SSE streaming & AbortSignal.
// Pure module (no DOM access) so Node unit/contract tests can import it directly.
import { buildOpenAiAuthHeaders } from "./openai-client.ts";

export interface LocalOpenAiMessage {
  role: "system" | "user" | "assistant";
  content: string;
}

export interface LocalOpenAiModelInfo {
  id: string;
  owned_by?: string;
}

export interface LocalOpenAiUsage {
  prompt_tokens?: number;
  completion_tokens?: number;
  total_tokens?: number;
}

export interface LocalOpenAiStreamDelta {
  content: string;
  reasoning: string;
  finishReason: string | null;
  usage?: LocalOpenAiUsage;
}

export interface LocalOpenAiStreamOptions {
  apiBase: string;
  model: string;
  messages: LocalOpenAiMessage[];
  temperature?: number;
  top_p?: number;
  max_tokens?: number;
  stop?: string[];
  seed?: number;
  apiKey?: string | null;
  signal?: AbortSignal;
  fetchImpl?: typeof fetch;
  onDelta: (delta: LocalOpenAiStreamDelta) => void;
}

export interface LocalOpenAiStreamResult {
  content: string;
  reasoning: string;
  finishReason: string | null;
  completionTokens: number;
}

function isOpenAiRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

function parseOpenAiUsage(value: unknown): LocalOpenAiUsage | undefined {
  if (!isOpenAiRecord(value)) return undefined;
  const usage: LocalOpenAiUsage = {};
  if (typeof value.prompt_tokens === "number") usage.prompt_tokens = value.prompt_tokens;
  if (typeof value.completion_tokens === "number") usage.completion_tokens = value.completion_tokens;
  if (typeof value.total_tokens === "number") usage.total_tokens = value.total_tokens;
  return Object.keys(usage).length > 0 ? usage : undefined;
}

/**
 * Normalize and validate a user-supplied OpenAI-compatible base URL.
 * Accepts `http://` and `https://` URLs (stripping trailing slashes) and rejects
 * unsafe schemes (`javascript:`, `data:`, etc.) or malformed URLs.
 */
export function normalizeApiBaseUrl(raw: string | null | undefined): string | null {
  if (typeof raw !== "string") return null;
  const trimmed = raw.trim();
  if (!trimmed) return null;
  let parsed: URL;
  try {
    parsed = new URL(trimmed);
  } catch (error) {
    console.warn(`local-openai-backend: invalid API base URL (${String(error)})`);
    return null;
  }
  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
    return null;
  }
  if (!parsed.hostname) return null;
  const cleanPath = parsed.pathname.replace(/\/+$/, "");
  return `${parsed.origin}${cleanPath}`;
}

/** Build the `/models` endpoint URL from a normalized base URL (appends `/v1` if omitted). */
export function buildModelsUrl(apiBase: string): string {
  const normalized = normalizeApiBaseUrl(apiBase);
  if (!normalized) {
    throw new Error(`Invalid OpenAI-compatible API base URL: ${apiBase}`);
  }
  return normalized.endsWith("/v1") ? `${normalized}/models` : `${normalized}/v1/models`;
}

/** Build the `/chat/completions` endpoint URL from a normalized base URL (appends `/v1` if omitted). */
export function buildChatCompletionsUrl(apiBase: string): string {
  const normalized = normalizeApiBaseUrl(apiBase);
  if (!normalized) {
    throw new Error(`Invalid OpenAI-compatible API base URL: ${apiBase}`);
  }
  return normalized.endsWith("/v1")
    ? `${normalized}/chat/completions`
    : `${normalized}/v1/chat/completions`;
}

/** Fetch available models from an OpenAI-compatible `/v1/models` endpoint. */
export async function fetchLocalOpenAiModels(
  apiBase: string,
  options?: { apiKey?: string | null; signal?: AbortSignal; fetchImpl?: typeof fetch },
): Promise<LocalOpenAiModelInfo[]> {
  const fetchFn = options?.fetchImpl ?? globalThis.fetch;
  const url = buildModelsUrl(apiBase);
  const headers = buildOpenAiAuthHeaders(
    options && "apiKey" in options ? { apiKey: options.apiKey } : undefined,
  );
  const res = await fetchFn(url, { method: "GET", headers, signal: options?.signal });
  if (!res.ok) {
    throw new Error(`Failed to fetch models from ${url} (HTTP ${res.status})`);
  }
  const body: unknown = await res.json();
  if (!isOpenAiRecord(body)) return [];
  const data = body.data;
  if (!Array.isArray(data)) return [];
  const models: LocalOpenAiModelInfo[] = [];
  for (const item of data) {
    if (isOpenAiRecord(item) && typeof item.id === "string") {
      const id = item.id.trim();
      if (!id) continue;
      const ownedBy = typeof item.owned_by === "string" ? item.owned_by : undefined;
      models.push(ownedBy ? { id, owned_by: ownedBy } : { id });
    }
  }
  return models;
}

/**
 * Parse a single SSE `data: ...` payload line from an OpenAI-compatible chat completion stream.
 * Returns `null` for `[DONE]`, empty lines, comments, or non-JSON lines.
 */
export function parseSseDataLine(line: string): LocalOpenAiStreamDelta | "DONE" | null {
  const trimmed = line.trim();
  if (!trimmed || trimmed.startsWith(":")) return null;
  if (!trimmed.startsWith("data:")) return null;
  const payload = trimmed.slice(5).trim();
  if (!payload) return null;
  if (payload === "[DONE]") return "DONE";
  let parsed: unknown;
  try {
    parsed = JSON.parse(payload);
  } catch (error) {
    console.warn(`local-openai-backend: ignoring non-JSON SSE payload (${String(error)})`);
    return null;
  }
  if (!isOpenAiRecord(parsed)) return null;
  const firstChoice = Array.isArray(parsed.choices) ? parsed.choices[0] : undefined;
  const choice = isOpenAiRecord(firstChoice) ? firstChoice : undefined;
  const delta = choice && isOpenAiRecord(choice.delta) ? choice.delta : undefined;
  const content = delta && typeof delta.content === "string" ? delta.content : "";
  const reasoning =
    delta && typeof delta.reasoning_content === "string"
      ? delta.reasoning_content
      : delta && typeof delta.reasoning === "string"
        ? delta.reasoning
        : "";
  const finishReason =
    choice && typeof choice.finish_reason === "string" ? choice.finish_reason : null;
  const usage = parseOpenAiUsage(parsed.usage);
  return {
    content,
    reasoning,
    finishReason,
    ...(usage ? { usage } : {}),
  };
}

/** Stream chat completion deltas from a local OpenAI-compatible `/v1/chat/completions` server. */
export async function streamLocalOpenAiChat(
  options: LocalOpenAiStreamOptions,
): Promise<LocalOpenAiStreamResult> {
  const fetchFn = options.fetchImpl ?? globalThis.fetch;
  const url = buildChatCompletionsUrl(options.apiBase);
  const headers = buildOpenAiAuthHeaders({
    ...("apiKey" in options ? { apiKey: options.apiKey } : {}),
    extraHeaders: { "Content-Type": "application/json", Accept: "text/event-stream" },
  });
  const payload: Record<string, unknown> = {
    model: options.model || "default",
    messages: options.messages,
    stream: true,
  };
  if (typeof options.temperature === "number" && Number.isFinite(options.temperature)) {
    payload.temperature = options.temperature;
  }
  if (typeof options.top_p === "number" && Number.isFinite(options.top_p)) {
    payload.top_p = options.top_p;
  }
  if (typeof options.max_tokens === "number" && options.max_tokens > 0) {
    payload.max_tokens = Math.floor(options.max_tokens);
  }
  if (Array.isArray(options.stop) && options.stop.length > 0) {
    payload.stop = options.stop;
  }
  if (typeof options.seed === "number" && Number.isInteger(options.seed)) {
    payload.seed = options.seed;
  }

  let res: Response;
  try {
    res = await fetchFn(url, {
      method: "POST",
      headers,
      body: JSON.stringify(payload),
      signal: options.signal,
    });
  } catch (err) {
    if (options.signal?.aborted) throw err;
    const detail = err instanceof Error ? err.message : String(err);
    throw new Error(
      `Could not reach local OpenAI-compatible API at ${url} (check server status and CORS): ${detail}`,
    );
  }

  if (!res.ok) {
    let errBody = "";
    try {
      errBody = (await res.text()).slice(0, 300);
    } catch (error) {
      console.warn(`local-openai-backend: could not read error response body (${String(error)})`);
      errBody = "";
    }
    throw new Error(
      `Local API returned HTTP ${res.status}${errBody ? `: ${errBody}` : ""}`,
    );
  }

  let fullContent = "";
  let fullReasoning = "";
  let finishReason: string | null = null;
  let completionTokens = 0;

  if (!res.body) {
    const text = await res.text();
    for (const line of text.split(/\r?\n/)) {
      const parsed = parseSseDataLine(line);
      if (parsed === "DONE") break;
      if (parsed) {
        fullContent += parsed.content;
        fullReasoning += parsed.reasoning;
        if (parsed.finishReason) finishReason = parsed.finishReason;
        if (parsed.usage?.completion_tokens) completionTokens = parsed.usage.completion_tokens;
        options.onDelta(parsed);
      }
    }
    return { content: fullContent, reasoning: fullReasoning, finishReason, completionTokens };
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split(/\r?\n/);
      buffer = lines.pop() ?? "";
      for (const line of lines) {
        const parsed = parseSseDataLine(line);
        if (parsed === "DONE") {
          return { content: fullContent, reasoning: fullReasoning, finishReason, completionTokens };
        }
        if (parsed) {
          fullContent += parsed.content;
          fullReasoning += parsed.reasoning;
          if (parsed.finishReason) finishReason = parsed.finishReason;
          if (parsed.usage?.completion_tokens) {
            completionTokens = parsed.usage.completion_tokens;
          } else if (parsed.content || parsed.reasoning) {
            completionTokens += 1;
          }
          options.onDelta(parsed);
        }
      }
    }
    if (buffer.trim()) {
      const parsed = parseSseDataLine(buffer);
      if (parsed && parsed !== "DONE") {
        fullContent += parsed.content;
        fullReasoning += parsed.reasoning;
        if (parsed.finishReason) finishReason = parsed.finishReason;
        if (parsed.usage?.completion_tokens) completionTokens = parsed.usage.completion_tokens;
        options.onDelta(parsed);
      }
    }
  } finally {
    reader.releaseLock();
  }

  return { content: fullContent, reasoning: fullReasoning, finishReason, completionTokens };
}
