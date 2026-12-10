// src/page/embed-bridge.ts (T950.2.2, T950.2.3):
// Strict event.origin-validated postMessage bridge matching src/python/engine/embed_protocol.py.

export const EMBED_PROTOCOL = "pyodide-llm-embed" as const;
export const EMBED_PROTOCOL_VERSION = 1 as const;

export type EmbedTheme = "light" | "dark" | "auto";

export type EmbedEnvelopeBase = {
  protocol: typeof EMBED_PROTOCOL;
  version: typeof EMBED_PROTOCOL_VERSION;
};

export type HostToFrameMessage =
  | (EmbedEnvelopeBase & {
      type: "prompt";
      id: string;
      prompt: string;
      model?: string;
      system_prompt?: string;
      max_tokens?: number;
    })
  | (EmbedEnvelopeBase & { type: "abort"; id: string })
  | (EmbedEnvelopeBase & {
      type: "config";
      model?: string;
      system_prompt?: string;
      theme?: EmbedTheme;
      max_tokens?: number;
    })
  | (EmbedEnvelopeBase & { type: "ready-ack" });

export type FrameToHostMessage =
  | (EmbedEnvelopeBase & { type: "ready" })
  | (EmbedEnvelopeBase & { type: "token"; id: string; text: string })
  | (EmbedEnvelopeBase & { type: "done"; id: string; text: string })
  | (EmbedEnvelopeBase & { type: "aborted"; id: string })
  | (EmbedEnvelopeBase & { type: "error"; id?: string; code: string; message: string });

export type EmbedMessage = HostToFrameMessage | FrameToHostMessage;

export type MessageValidationResult =
  | { ok: true; message: EmbedMessage }
  | { ok: false; code: string; error: string };

export function normalizeOrigin(origin: string): string {
  const raw = origin.trim();
  if (!raw || raw.toLowerCase() === "null") return "";
  if (raw === "*") return "*";
  try {
    const parsed = new URL(raw);
    if (parsed.protocol !== "http:" && parsed.protocol !== "https:") return "";
    return `${parsed.protocol}//${parsed.host}`.toLowerCase();
  } catch {
    return "";
  }
}

export function isOriginAllowed(origin: string, allowedOrigins: readonly string[]): boolean {
  const norm = normalizeOrigin(origin);
  if (!norm || norm === "*") return false;
  for (const entry of allowedOrigins) {
    const allowed = normalizeOrigin(entry);
    if (!allowed) continue;
    if (allowed === "*" || allowed === norm) return true;
  }
  return false;
}

function isBridgeRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function isPositiveInt(value: unknown): value is number {
  return typeof value === "number" && Number.isInteger(value) && value > 0;
}

function isNonEmptyString(value: unknown): value is string {
  return typeof value === "string" && value.trim().length > 0;
}

export function validateEmbedMessage(payload: unknown): MessageValidationResult {
  if (!isBridgeRecord(payload)) {
    return { ok: false, code: "not_object", error: "Message payload must be an object." };
  }
  if (payload.protocol !== EMBED_PROTOCOL) {
    return { ok: false, code: "wrong_protocol", error: `Expected protocol ${EMBED_PROTOCOL}.` };
  }
  if (payload.version !== EMBED_PROTOCOL_VERSION) {
    return { ok: false, code: "unsupported_version", error: "Unsupported protocol version." };
  }
  const type = payload.type;
  if (typeof type !== "string") {
    return { ok: false, code: "unknown_type", error: "Missing message type." };
  }
  if (type === "ready" || type === "ready-ack") {
    return { ok: true, message: { protocol: EMBED_PROTOCOL, version: EMBED_PROTOCOL_VERSION, type } };
  }
  if (type === "prompt") {
    if (!isNonEmptyString(payload.id)) {
      return { ok: false, code: "missing_id", error: "prompt message requires non-empty string id." };
    }
    if (typeof payload.prompt !== "string") {
      return { ok: false, code: "invalid_prompt", error: "prompt message requires string prompt." };
    }
    if (payload.max_tokens !== undefined && !isPositiveInt(payload.max_tokens)) {
      return { ok: false, code: "invalid_max_tokens", error: "max_tokens must be a positive integer." };
    }
    return {
      ok: true,
      message: {
        protocol: EMBED_PROTOCOL,
        version: EMBED_PROTOCOL_VERSION,
        type: "prompt",
        id: payload.id,
        prompt: payload.prompt,
        ...(typeof payload.model === "string" ? { model: payload.model } : {}),
        ...(typeof payload.system_prompt === "string" ? { system_prompt: payload.system_prompt } : {}),
        ...(isPositiveInt(payload.max_tokens) ? { max_tokens: payload.max_tokens } : {}),
      },
    };
  }
  if (type === "abort" || type === "aborted") {
    if (!isNonEmptyString(payload.id)) {
      return { ok: false, code: "missing_id", error: `${type} message requires non-empty string id.` };
    }
    return { ok: true, message: { protocol: EMBED_PROTOCOL, version: EMBED_PROTOCOL_VERSION, type, id: payload.id } };
  }
  if (type === "token" || type === "done") {
    if (!isNonEmptyString(payload.id) || typeof payload.text !== "string") {
      return { ok: false, code: `invalid_${type}`, error: `${type} message requires string id and text.` };
    }
    return {
      ok: true,
      message: { protocol: EMBED_PROTOCOL, version: EMBED_PROTOCOL_VERSION, type, id: payload.id, text: payload.text },
    };
  }
  if (type === "error") {
    if (typeof payload.code !== "string" || typeof payload.message !== "string") {
      return { ok: false, code: "invalid_error", error: "error message requires string code and message." };
    }
    return {
      ok: true,
      message: {
        protocol: EMBED_PROTOCOL,
        version: EMBED_PROTOCOL_VERSION,
        type: "error",
        ...(typeof payload.id === "string" ? { id: payload.id } : {}),
        code: payload.code,
        message: payload.message,
      },
    };
  }
  if (type === "config") {
    const theme = payload.theme;
    if (theme !== undefined && theme !== "light" && theme !== "dark" && theme !== "auto") {
      return { ok: false, code: "invalid_theme", error: "theme must be light, dark, or auto." };
    }
    if (payload.max_tokens !== undefined && !isPositiveInt(payload.max_tokens)) {
      return { ok: false, code: "invalid_max_tokens", error: "max_tokens must be a positive integer." };
    }
    return {
      ok: true,
      message: {
        protocol: EMBED_PROTOCOL,
        version: EMBED_PROTOCOL_VERSION,
        type: "config",
        ...(typeof payload.model === "string" ? { model: payload.model } : {}),
        ...(typeof payload.system_prompt === "string" ? { system_prompt: payload.system_prompt } : {}),
        ...(theme === "light" || theme === "dark" || theme === "auto" ? { theme } : {}),
        ...(isPositiveInt(payload.max_tokens) ? { max_tokens: payload.max_tokens } : {}),
      },
    };
  }
  return { ok: false, code: "unknown_type", error: `Unknown message type: ${type}.` };
}

export interface BridgeMessageEventLike {
  origin: string;
  data: unknown;
  source?: MessageEventSource | null;
}

export interface PostTargetLike {
  postMessage(message: unknown, targetOrigin: string): void;
}

export interface FrameBridgeHandlers {
  onPrompt?: (msg: Extract<HostToFrameMessage, { type: "prompt" }>, replyOrigin: string) => void;
  onAbort?: (msg: Extract<HostToFrameMessage, { type: "abort" }>, replyOrigin: string) => void;
  onConfig?: (msg: Extract<HostToFrameMessage, { type: "config" }>, replyOrigin: string) => void;
  onRejected?: (reason: string, origin: string) => void;
}

export function createFrameMessageDispatcher(
  allowedParentOrigins: readonly string[],
  handlers: FrameBridgeHandlers,
): (event: BridgeMessageEventLike) => boolean {
  return (event: BridgeMessageEventLike): boolean => {
    if (!isOriginAllowed(event.origin, allowedParentOrigins)) {
      handlers.onRejected?.("origin_not_allowed", event.origin);
      return false;
    }
    const checked = validateEmbedMessage(event.data);
    if (!checked.ok) {
      handlers.onRejected?.(checked.code, event.origin);
      return false;
    }
    const msg = checked.message;
    if (msg.type === "prompt") {
      handlers.onPrompt?.(msg, event.origin);
      return true;
    }
    if (msg.type === "abort") {
      handlers.onAbort?.(msg, event.origin);
      return true;
    }
    if (msg.type === "config") {
      handlers.onConfig?.(msg, event.origin);
      return true;
    }
    return msg.type === "ready-ack";
  };
}

export interface HostBridgeHandlers {
  onReady?: () => void;
  onToken?: (id: string, text: string) => void;
  onDone?: (id: string, text: string) => void;
  onAborted?: (id: string) => void;
  onError?: (code: string, message: string, id?: string) => void;
  onRejected?: (reason: string, origin: string) => void;
}

export function createHostBridge(
  target: PostTargetLike,
  targetOrigin: string,
  handlers: HostBridgeHandlers,
  allowedOrigins: readonly string[] = [targetOrigin],
) {
  const normalizedTarget = normalizeOrigin(targetOrigin);
  if (!normalizedTarget || normalizedTarget === "*") {
    throw new Error(`Invalid targetOrigin for embed bridge: ${targetOrigin}`);
  }

  const handleEvent = (event: BridgeMessageEventLike): boolean => {
    if (!isOriginAllowed(event.origin, allowedOrigins)) {
      handlers.onRejected?.("origin_not_allowed", event.origin);
      return false;
    }
    if (event.source && event.source !== target) {
      handlers.onRejected?.("source_mismatch", event.origin);
      return false;
    }
    const checked = validateEmbedMessage(event.data);
    if (!checked.ok) {
      handlers.onRejected?.(checked.code, event.origin);
      return false;
    }
    const msg = checked.message;
    if (msg.type === "ready") {
      handlers.onReady?.();
      target.postMessage({ protocol: EMBED_PROTOCOL, version: EMBED_PROTOCOL_VERSION, type: "ready-ack" }, normalizedTarget);
      return true;
    }
    if (msg.type === "token") {
      handlers.onToken?.(msg.id, msg.text);
      return true;
    }
    if (msg.type === "done") {
      handlers.onDone?.(msg.id, msg.text);
      return true;
    }
    if (msg.type === "aborted") {
      handlers.onAborted?.(msg.id);
      return true;
    }
    if (msg.type === "error") {
      handlers.onError?.(msg.code, msg.message, msg.id);
      return true;
    }
    return false;
  };

  return {
    handleEvent,
    sendPrompt(id: string, prompt: string, opts?: { model?: string; system_prompt?: string; max_tokens?: number }): void {
      const msg: HostToFrameMessage = {
        protocol: EMBED_PROTOCOL,
        version: EMBED_PROTOCOL_VERSION,
        type: "prompt",
        id,
        prompt,
        ...(opts?.model ? { model: opts.model } : {}),
        ...(opts?.system_prompt ? { system_prompt: opts.system_prompt } : {}),
        ...(opts?.max_tokens && isPositiveInt(opts.max_tokens) ? { max_tokens: opts.max_tokens } : {}),
      };
      target.postMessage(msg, normalizedTarget);
    },
    sendAbort(id: string): void {
      const msg: HostToFrameMessage = { protocol: EMBED_PROTOCOL, version: EMBED_PROTOCOL_VERSION, type: "abort", id };
      target.postMessage(msg, normalizedTarget);
    },
    sendConfig(cfg: { model?: string; system_prompt?: string; theme?: EmbedTheme; max_tokens?: number }): void {
      const msg: HostToFrameMessage = {
        protocol: EMBED_PROTOCOL,
        version: EMBED_PROTOCOL_VERSION,
        type: "config",
        ...cfg,
      };
      target.postMessage(msg, normalizedTarget);
    },
  };
}
