/**
 * Local LoRA adapter (.safetensors) URL/file selection & OPFS cache key isolation (T937.2).
 */

const MAX_LORA_PARAM_LEN = 1024;

export interface LoraAttachmentState {
  sourceLabel: string;
  cacheKeySuffix: string;
  url?: string;
  file?: File;
}

export class LoraParamError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "LoraParamError";
  }
}

/** Validate ?lora= URL query value; returns null if absent or throws LoraParamError if unsafe. */
export function parseLoraQueryParam(search: string): string | null {
  const params = new URLSearchParams(search);
  const raw = params.get("lora");
  if (raw === null) return null;
  const trimmed = raw.trim();
  if (!trimmed) {
    throw new LoraParamError("?lora= parameter must not be empty");
  }
  if (trimmed.length > MAX_LORA_PARAM_LEN) {
    throw new LoraParamError("?lora= parameter exceeds maximum length");
  }
  if (/[\u0000-\u001f\u007f]/.test(trimmed)) {
    throw new LoraParamError("?lora= parameter must not contain control characters");
  }
  if (trimmed.startsWith("//") || trimmed.includes("\\")) {
    throw new LoraParamError(`Unsafe ?lora= path: ${trimmed}`);
  }
  if (/^[a-z][a-z0-9+.-]*:/i.test(trimmed)) {
    let parsed: URL;
    try {
      parsed = new URL(trimmed);
    } catch {
      throw new LoraParamError(`Invalid ?lora= URL: ${trimmed}`);
    }
    const scheme = parsed.protocol.toLowerCase();
    const host = parsed.hostname.toLowerCase();
    const localHosts = new Set(["localhost", "127.0.0.1", "[::1]", "::1"]);
    const blockedHosts = new Set(["169.254.169.254", "metadata.google.internal", "0.0.0.0"]);
    if (parsed.username || parsed.password) {
      throw new LoraParamError("?lora= URL must not contain embedded credentials");
    }
    if (!host || blockedHosts.has(host)) {
      throw new LoraParamError(`Disallowed ?lora= host: ${host || "(empty)"}`);
    }
    const allowed = scheme === "https:" || (scheme === "http:" && localHosts.has(host));
    if (!allowed) {
      throw new LoraParamError(`Disallowed ?lora= URI scheme: ${trimmed}`);
    }
  }
  if (trimmed.includes("..")) {
    throw new LoraParamError(`Unsafe path traversal in ?lora= parameter: ${trimmed}`);
  }
  return trimmed;
}

/** Compute SHA-256 hex digest for LoRA safetensors bytes or string identifier. */
export async function hashLoraSource(input: Uint8Array | string): Promise<string> {
  const raw = typeof input === "string" ? new TextEncoder().encode(input) : input;
  const copy = new Uint8Array(raw.byteLength);
  copy.set(raw);
  const digest = await crypto.subtle.digest("SHA-256", copy.buffer);
  const bytes = new Uint8Array(digest);
  let hex = "";
  for (let i = 0; i < bytes.length; i += 1) {
    const b = bytes[i];
    if (b !== undefined) hex += b.toString(16).padStart(2, "0");
  }
  return hex;
}

/** Build an OPFS cache key isolated from the unadapted base model checkpoint. */
export function computeLoraCacheKey(baseModelId: string, loraHashHex: string): string {
  const cleanBase = baseModelId.trim();
  const shortHash = loraHashHex.trim().toLowerCase().slice(0, 16);
  if (!cleanBase || !/^[0-9a-f]{8,64}$/.test(shortHash)) {
    throw new LoraParamError("Invalid baseModelId or loraHashHex for OPFS cache key");
  }
  return `${cleanBase}__lora_${shortHash}`;
}

let activeLora: LoraAttachmentState | null = null;

export function getActiveLoraState(): LoraAttachmentState | null {
  return activeLora;
}

export function clearActiveLoraState(): void {
  activeLora = null;
}

export async function activateLoraFromFile(file: File): Promise<LoraAttachmentState> {
  if (!file.name.toLowerCase().endsWith(".safetensors")) {
    throw new LoraParamError(`LoRA file must be a .safetensors adapter: ${file.name}`);
  }
  const head = new Uint8Array(await file.slice(0, Math.min(file.size, 1024 * 1024)).arrayBuffer());
  const hash = await hashLoraSource(head);
  activeLora = {
    sourceLabel: file.name,
    cacheKeySuffix: hash.slice(0, 16),
    file,
  };
  return activeLora;
}

export async function activateLoraFromUrl(loraUrl: string): Promise<LoraAttachmentState> {
  const hash = await hashLoraSource(loraUrl);
  activeLora = {
    sourceLabel: loraUrl,
    cacheKeySuffix: hash.slice(0, 16),
    url: loraUrl,
  };
  return activeLora;
}

export function mountLoraUI(): void {
  const fileInput = document.getElementById("lora-file");
  const clearBtn = document.getElementById("lora-clear");
  const statusEl = document.getElementById("lora-status");

  if (!(fileInput instanceof HTMLInputElement) || !(clearBtn instanceof HTMLButtonElement) || !statusEl) {
    return;
  }

  const sync = (): void => {
    if (!activeLora) {
      statusEl.textContent = "";
      clearBtn.hidden = true;
    } else {
      statusEl.textContent = `LoRA active: ${activeLora.sourceLabel} (cache #${activeLora.cacheKeySuffix})`;
      clearBtn.hidden = false;
    }
  };

  if (typeof window !== "undefined" && window.location.search) {
    try {
      const fromUrl = parseLoraQueryParam(window.location.search);
      if (fromUrl) {
        void activateLoraFromUrl(fromUrl).then(sync);
      }
    } catch (err: unknown) {
      statusEl.textContent = `Invalid ?lora= ignored: ${err instanceof Error ? err.message : String(err)}`;
    }
  }

  fileInput.addEventListener("change", () => {
    const file = fileInput.files?.[0];
    if (!file) return;
    void activateLoraFromFile(file)
      .then(sync)
      .catch((err: unknown) => {
        statusEl.textContent = err instanceof Error ? err.message : String(err);
      });
  });

  clearBtn.addEventListener("click", () => {
    clearActiveLoraState();
    fileInput.value = "";
    sync();
  });
}
