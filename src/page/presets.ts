/**
 * Custom generation preset management, URL sharing, and JSON import/export (T932.2).
 * Mirrors validation rules of src/python/engine/presets.py.
 */

export const PRESET_SCHEMA_VERSION = 1;
const MAX_NAME_LENGTH = 120;
const MAX_MODEL_LENGTH = 200;
const MAX_SYSTEM_PROMPT_LENGTH = 8192;
const MAX_ENCODED_QUERY_LENGTH = 16384;
const PRESETS_STORAGE_KEY = "pyodide-llm:presets:v1";

const ALLOWED_KEYS = new Set([
  "schema_version",
  "name",
  "model",
  "system_prompt",
  "temperature",
  "top_p",
  "top_k",
  "max_tokens",
  "repeat_penalty",
  "seed",
]);

export interface PresetConfig {
  schema_version: number;
  name: string;
  model: string;
  system_prompt: string;
  temperature: number;
  top_p: number;
  top_k: number;
  max_tokens: number;
  repeat_penalty: number;
  seed?: number;
}

export class PresetValidationError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "PresetValidationError";
  }
}

function isPresetRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function requireStr(
  raw: Record<string, unknown>,
  key: string,
  maxLen: number,
  allowEmpty: boolean,
): string {
  const val = raw[key];
  if (typeof val !== "string") {
    throw new PresetValidationError(`${key} must be a string`);
  }
  const cleaned = allowEmpty ? val : val.trim();
  if (!allowEmpty && cleaned.length === 0) {
    throw new PresetValidationError(`${key} must not be empty`);
  }
  if (cleaned.length > maxLen) {
    throw new PresetValidationError(`${key} exceeds max length ${maxLen}`);
  }
  return cleaned;
}

function requireFloat(
  raw: Record<string, unknown>,
  key: string,
  fallback: number,
  lo: number,
  hi: number,
  loInclusive: boolean,
): number {
  const val = key in raw ? raw[key] : fallback;
  if (typeof val !== "number" || !Number.isFinite(val)) {
    throw new PresetValidationError(`${key} must be a finite number`);
  }
  if ((loInclusive ? val < lo : val <= lo) || val > hi) {
    throw new PresetValidationError(`${key} out of range (${lo}..${hi})`);
  }
  return val;
}

function requireInt(
  raw: Record<string, unknown>,
  key: string,
  fallback: number,
  lo: number,
  hi: number,
): number {
  const val = key in raw ? raw[key] : fallback;
  if (typeof val !== "number" || !Number.isInteger(val)) {
    throw new PresetValidationError(`${key} must be an integer`);
  }
  if (val < lo || val > hi) {
    throw new PresetValidationError(`${key} out of range (${lo}..${hi})`);
  }
  return val;
}

export function validatePreset(raw: unknown): PresetConfig {
  if (!isPresetRecord(raw)) {
    throw new PresetValidationError("preset must be a JSON object");
  }
  for (const key of Object.keys(raw)) {
    if (!ALLOWED_KEYS.has(key)) {
      throw new PresetValidationError(`unknown preset key: ${key}`);
    }
  }

  const schema_version = requireInt(raw, "schema_version", PRESET_SCHEMA_VERSION, 1, PRESET_SCHEMA_VERSION);
  const name = requireStr(raw, "name", MAX_NAME_LENGTH, false);
  const model = requireStr(raw, "model", MAX_MODEL_LENGTH, false);
  const system_prompt =
    "system_prompt" in raw ? requireStr(raw, "system_prompt", MAX_SYSTEM_PROMPT_LENGTH, true) : "";
  const temperature = requireFloat(raw, "temperature", 0.7, 0.0, 5.0, true);
  const top_p = requireFloat(raw, "top_p", 0.9, 0.0, 1.0, false);
  const top_k = requireInt(raw, "top_k", 40, 0, 10000);
  const max_tokens = requireInt(raw, "max_tokens", 512, 1, 65536);
  const repeat_penalty = requireFloat(raw, "repeat_penalty", 1.1, 0.5, 3.0, true);

  const preset: PresetConfig = {
    schema_version,
    name,
    model,
    system_prompt,
    temperature,
    top_p,
    top_k,
    max_tokens,
    repeat_penalty,
  };

  if ("seed" in raw && raw.seed !== undefined && raw.seed !== null) {
    const seed = requireInt(raw, "seed", 0, 0, 2147483647);
    preset.seed = seed;
  }

  return preset;
}

export function serializePresetJson(preset: PresetConfig): string {
  const valid = validatePreset(preset);
  const ordered: Record<string, unknown> = {
    max_tokens: valid.max_tokens,
    model: valid.model,
    name: valid.name,
    repeat_penalty: valid.repeat_penalty,
    schema_version: valid.schema_version,
    ...(valid.seed !== undefined ? { seed: valid.seed } : {}),
    system_prompt: valid.system_prompt,
    temperature: valid.temperature,
    top_k: valid.top_k,
    top_p: valid.top_p,
  };
  return JSON.stringify(ordered);
}

export function deserializePresetJson(text: string): PresetConfig {
  if (typeof text !== "string" || !text.trim()) {
    throw new PresetValidationError("preset JSON must be a non-empty string");
  }
  if (text.length > MAX_ENCODED_QUERY_LENGTH) {
    throw new PresetValidationError("preset JSON exceeds maximum allowed size");
  }
  let parsed: unknown;
  try {
    parsed = JSON.parse(text);
  } catch {
    throw new PresetValidationError("invalid preset JSON");
  }
  return validatePreset(parsed);
}

function bytesToBase64Url(bytes: Uint8Array): string {
  let binary = "";
  for (let i = 0; i < bytes.length; i += 1) {
    const b = bytes[i];
    if (b !== undefined) {
      binary += String.fromCharCode(b);
    }
  }
  return btoa(binary).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/g, "");
}

function base64UrlToBytes(token: string): Uint8Array {
  const cleaned = token.trim();
  if (!cleaned || cleaned.length > MAX_ENCODED_QUERY_LENGTH) {
    throw new PresetValidationError("preset query token length invalid");
  }
  if (!/^[A-Za-z0-9_-]+$/.test(cleaned)) {
    throw new PresetValidationError("invalid base64url characters in preset token");
  }
  const padded = cleaned.replace(/-/g, "+").replace(/_/g, "/") + "=".repeat((4 - (cleaned.length % 4)) % 4);
  let binary: string;
  try {
    binary = atob(padded);
  } catch {
    throw new PresetValidationError("invalid base64 preset token");
  }
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) {
    bytes[i] = binary.charCodeAt(i);
  }
  return bytes;
}

export function encodePresetQuery(preset: PresetConfig): string {
  const json = serializePresetJson(preset);
  const encoded = bytesToBase64Url(new TextEncoder().encode(json));
  if (encoded.length > MAX_ENCODED_QUERY_LENGTH) {
    throw new PresetValidationError("encoded preset exceeds maximum URL query length");
  }
  return encoded;
}

export function decodePresetQuery(token: string): PresetConfig {
  const bytes = base64UrlToBytes(token);
  let text: string;
  try {
    text = new TextDecoder("utf-8", { fatal: true }).decode(bytes);
  } catch {
    throw new PresetValidationError("preset token is not valid UTF-8");
  }
  return deserializePresetJson(text);
}

export function buildPresetShareUrl(baseUrl: string, preset: PresetConfig): string {
  const url = new URL(baseUrl);
  url.searchParams.set("preset", encodePresetQuery(preset));
  return url.toString();
}

export function readPresetFromSearch(search: string): PresetConfig | null {
  const params = new URLSearchParams(search);
  const raw = params.get("preset");
  if (raw === null) return null;
  return decodePresetQuery(raw);
}

export function loadSavedPresets(): PresetConfig[] {
  try {
    const raw = localStorage.getItem(PRESETS_STORAGE_KEY);
    if (!raw) return [];
    const parsed: unknown = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    const list: PresetConfig[] = [];
    for (const item of parsed) {
      try {
        list.push(validatePreset(item));
      } catch {
        // Ignore corrupted entries safely
      }
    }
    return list;
  } catch (error) {
    console.warn(`presets: saved presets JSON invalid (${String(error)}): using built-in presets only`);
    return [];
  }
}

export function savePresetToStorage(preset: PresetConfig): PresetConfig[] {
  const valid = validatePreset(preset);
  const existing = loadSavedPresets().filter((p) => p.name !== valid.name);
  const next = [valid, ...existing];
  try {
    localStorage.setItem(PRESETS_STORAGE_KEY, JSON.stringify(next));
  } catch {
    // Storage quota unavailable
  }
  return next;
}

function readCurrentFormPreset(name: string): PresetConfig {
  const modelEl = document.getElementById("model");
  const sysEl = document.getElementById("system");
  const tempEl = document.getElementById("temperature");
  const topPEl = document.getElementById("top-p");
  const topKEl = document.getElementById("top-k");
  const maxEl = document.getElementById("max-tokens");
  const repEl = document.getElementById("repeat-penalty");

  const model = modelEl instanceof HTMLSelectElement && modelEl.value ? modelEl.value : "tiny-lm";
  const system_prompt = sysEl instanceof HTMLTextAreaElement ? sysEl.value : "";
  const temperature = tempEl instanceof HTMLInputElement ? Number(tempEl.value) : 0.7;
  const top_p = topPEl instanceof HTMLInputElement ? Number(topPEl.value) : 0.9;
  const top_k = topKEl instanceof HTMLInputElement ? Math.round(Number(topKEl.value)) : 40;
  const max_tokens = maxEl instanceof HTMLInputElement ? Math.round(Number(maxEl.value)) : 512;
  const repeat_penalty = repEl instanceof HTMLInputElement ? Number(repEl.value) : 1.1;

  return validatePreset({
    schema_version: PRESET_SCHEMA_VERSION,
    name,
    model,
    system_prompt,
    temperature,
    top_p,
    top_k,
    max_tokens,
    repeat_penalty,
  });
}

function applyPresetToForm(preset: PresetConfig): void {
  const setInput = (id: string, value: string): void => {
    const el = document.getElementById(id);
    if (el instanceof HTMLInputElement || el instanceof HTMLTextAreaElement || el instanceof HTMLSelectElement) {
      el.value = value;
      el.dispatchEvent(new Event("input", { bubbles: true }));
      el.dispatchEvent(new Event("change", { bubbles: true }));
    }
  };
  setInput("model", preset.model);
  setInput("system", preset.system_prompt);
  setInput("temperature", String(preset.temperature));
  setInput("top-p", String(preset.top_p));
  setInput("top-k", String(preset.top_k));
  setInput("max-tokens", String(preset.max_tokens));
  setInput("repeat-penalty", String(preset.repeat_penalty));
}

export function mountPresetsUI(): void {
  const selectEl = document.getElementById("preset-select");
  const nameEl = document.getElementById("preset-name");
  const saveBtn = document.getElementById("preset-save");
  const copyUrlBtn = document.getElementById("preset-copy-url");
  const importJsonBtn = document.getElementById("preset-import-json");
  const statusEl = document.getElementById("preset-status");

  if (
    !(selectEl instanceof HTMLSelectElement) ||
    !(nameEl instanceof HTMLInputElement) ||
    !(saveBtn instanceof HTMLButtonElement) ||
    !(copyUrlBtn instanceof HTMLButtonElement) ||
    !(importJsonBtn instanceof HTMLButtonElement) ||
    !statusEl
  ) {
    return;
  }

  const refreshSelect = (presets: PresetConfig[]): void => {
    selectEl.innerHTML = "";
    const placeholder = document.createElement("option");
    placeholder.value = "";
    placeholder.textContent = presets.length > 0 ? "Select saved preset..." : "No saved presets";
    selectEl.appendChild(placeholder);
    for (const preset of presets) {
      const opt = document.createElement("option");
      opt.value = preset.name;
      opt.textContent = `${preset.name} (${preset.model})`;
      selectEl.appendChild(opt);
    }
  };

  refreshSelect(loadSavedPresets());

  // Auto-restore preset from ?preset=... on startup
  if (typeof window !== "undefined" && window.location.search) {
    try {
      const fromUrl = readPresetFromSearch(window.location.search);
      if (fromUrl) {
        applyPresetToForm(fromUrl);
        nameEl.value = fromUrl.name;
        statusEl.textContent = `Restored preset from URL: ${fromUrl.name}`;
      }
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : String(err);
      statusEl.textContent = `Ignored invalid URL preset: ${msg}`;
    }
  }

  selectEl.addEventListener("change", () => {
    const targetName = selectEl.value;
    if (!targetName) return;
    const found = loadSavedPresets().find((p) => p.name === targetName);
    if (found) {
      applyPresetToForm(found);
      nameEl.value = found.name;
      statusEl.textContent = `Applied preset: ${found.name}`;
    }
  });

  saveBtn.addEventListener("click", () => {
    try {
      const preset = readCurrentFormPreset(nameEl.value || "Custom preset");
      const list = savePresetToStorage(preset);
      refreshSelect(list);
      selectEl.value = preset.name;
      statusEl.textContent = `Saved preset: ${preset.name}`;
    } catch (err: unknown) {
      statusEl.textContent = `Save failed: ${err instanceof Error ? err.message : String(err)}`;
    }
  });

  copyUrlBtn.addEventListener("click", () => {
    try {
      const preset = readCurrentFormPreset(nameEl.value || "Shared preset");
      const shareUrl = buildPresetShareUrl(window.location.href, preset);
      if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
        void navigator.clipboard.writeText(shareUrl);
      }
      statusEl.textContent = `Copied share URL for "${preset.name}".`;
    } catch (err: unknown) {
      statusEl.textContent = `URL copy failed: ${err instanceof Error ? err.message : String(err)}`;
    }
  });

  importJsonBtn.addEventListener("click", () => {
    const raw = window.prompt("Paste preset JSON:");
    if (!raw) return;
    try {
      const preset = deserializePresetJson(raw);
      const list = savePresetToStorage(preset);
      refreshSelect(list);
      applyPresetToForm(preset);
      nameEl.value = preset.name;
      selectEl.value = preset.name;
      statusEl.textContent = `Imported preset: ${preset.name}`;
    } catch (err: unknown) {
      statusEl.textContent = `Import failed: ${err instanceof Error ? err.message : String(err)}`;
    }
  });
}
