// src/page/settings.ts (T355): the generation settings and their sheet, the engine's switches and bits in it, and
import { getDomElement } from "./dom-registry.ts";
// what the page shows of a model as it is chosen.
import { $, $el, fit, prompt, select } from "./dom.ts";
import { parameters } from "./address.ts";
import { addressWith, parseCpuFfnLayersParam, parseSpecNgramIntParam, parseSpecTypeParam } from "./parameters.ts";
import { normalizeApiBaseUrl } from "./local-openai-backend.ts";
import "./opening.ts";
import { type Model, longest, model } from "./model.ts";
import { type Settings, FIELDS, changedFrom, defaults, linkSettings, parseStopStrings } from "./fields.ts";
import { showTarget } from "./target.ts";
import { showVision } from "./image.ts";
import { activeModelId, activeModelName } from "./store.ts";
export const MCP_CONNECTION_STATES = ["connected", "disconnected", "error"] as const;
export type McpConnectionState = (typeof MCP_CONNECTION_STATES)[number];

export interface McpServerStatus {
  state: McpConnectionState;
  serverName?: string;
  detail?: string;
  toolCount?: number;
}

export interface McpStatusDisplay {
  state: McpConnectionState;
  badgeText: string;
  label: string;
  ariaLabel: string;
  className: string;
  detailText: string;
}

const MCP_STATE_META: Record<
  McpConnectionState,
  { badgeText: string; label: string; className: string; fallbackDetail: string }
> = {
  connected: {
    badgeText: "接続中",
    label: "Connected",
    className: "mcp-status-badge is-connected",
    fallbackDetail: "MCP server ready",
  },
  disconnected: {
    badgeText: "切断",
    label: "Disconnected",
    className: "mcp-status-badge is-disconnected",
    fallbackDetail: "No active MCP server",
  },
  error: {
    badgeText: "エラー",
    label: "Error",
    className: "mcp-status-badge is-error",
    fallbackDetail: "MCP connection error",
  },
};

let currentMcpStatus: McpServerStatus = { state: "disconnected" };

export function formatMcpStatus(status: McpServerStatus): McpStatusDisplay {
  const meta = MCP_STATE_META[status.state];
  const server = status.serverName?.trim() ?? "";
  const detail = status.detail?.trim() ?? "";
  const parts: string[] = [];
  if (server) parts.push(server);
  if (status.state === "connected" && typeof status.toolCount === "number" && status.toolCount >= 0) {
    parts.push(`${status.toolCount} tools`);
  }
  if (detail) {
    parts.push(detail);
  } else if (parts.length === 0) {
    parts.push(meta.fallbackDetail);
  }
  const detailText = parts.join(" · ");
  const ariaLabel = `MCP server status: ${meta.badgeText} (${meta.label}) — ${detailText}`;
  return {
    state: status.state,
    badgeText: meta.badgeText,
    label: meta.label,
    ariaLabel,
    className: meta.className,
    detailText,
  };
}

export function getMcpStatus(): McpServerStatus {
  return { ...currentMcpStatus };
}

export function updateMcpStatusIndicator(
  status: McpServerStatus,
  root?: ParentNode,
): HTMLElement | null {
  const scope: ParentNode | null = root ?? (typeof document !== "undefined" ? document : null);
  if (!scope || typeof scope.querySelector !== "function") return null;

  let container = scope.querySelector("#mcp-status-indicator");
  if (!container && typeof document !== "undefined" && typeof document.createElement === "function") {
    const settingsPanel = scope.querySelector("#settings");
    if (!settingsPanel) return null;
    const row = document.createElement("div");
    row.id = "mcp-status-indicator";
    row.className = "mcp-status-row";
    const titleEl = document.createElement("span");
    titleEl.className = "mcp-status-title";
    titleEl.textContent = "MCP server";
    const badgeEl = document.createElement("span");
    badgeEl.className = "mcp-status-badge";
    const detailEl = document.createElement("span");
    detailEl.className = "mcp-status-detail";
    row.appendChild(titleEl);
    row.appendChild(badgeEl);
    row.appendChild(detailEl);
    settingsPanel.appendChild(row);
    container = row;
  }
  if (!(container instanceof HTMLElement)) return null;

  const display = formatMcpStatus(status);
  container.dataset.mcpState = display.state;
  container.setAttribute("role", "status");
  container.setAttribute("aria-live", "polite");
  container.setAttribute("aria-label", display.ariaLabel);

  const badge = container.querySelector(".mcp-status-badge");
  if (badge instanceof HTMLElement) {
    badge.className = display.className;
    badge.textContent = display.badgeText;
  }
  const detail = container.querySelector(".mcp-status-detail");
  if (detail instanceof HTMLElement) {
    detail.textContent = display.detailText;
  }
  return container;
}

export function setMcpStatus(status: McpServerStatus, root?: ParentNode): McpStatusDisplay {
  currentMcpStatus = { ...status };
  updateMcpStatusIndicator(currentMcpStatus, root);
  return formatMcpStatus(currentMcpStatus);
}

export const REASONING_EFFORTS = ["off", "low", "medium", "high"] as const;
export type ReasoningEffort = (typeof REASONING_EFFORTS)[number];

// The generation settings. They start as the model's own and go back to them with every change of model, except
// the seed: "tap the seed of an answer, change the model, send" is how int8 is compared with the original.
// What the link sets (fields.ts) survives a change of model, like the seed: the link said what to run with.
const fromLink = linkSettings(parameters);
const defaultsWithLink = (current: Model): Settings => ({ ...defaults(current), ...fromLink });
export let settings = defaultsWithLink(model);
const field = (id: string) => $el(id, HTMLInputElement);
export function showSettings() {
  field("steps").max = String(longest);
  for (const { id, key, said, shown } of FIELDS) {
    const value = shown ? shown(settings[key], longest) : settings[key];
    field(id).value = String(value);
    $(`${id}-value`).textContent = said(value);
  }
  if (document.activeElement !== field("seed")) {
    field("seed").value = settings.seed === undefined ? "" : String(settings.seed);
  }
  const mirostatBox = getDomElement("mirostat-mode");
  if (mirostatBox instanceof HTMLInputElement) {
    mirostatBox.checked = settings.mirostat_mode === 2;
  }
  const stopInput = getDomElement("stop-strings");
  if (stopInput instanceof HTMLInputElement && document.activeElement !== stopInput) {
    stopInput.value = settings.stop?.join(", ") ?? "";
  }
  $("settings-open").classList.toggle("changed", changedFrom(settings, defaults(model), longest));
  updateMcpStatusIndicator(currentMcpStatus);
}
export function fixSeed(seed: number) {
  settings.seed = seed;
  showSettings();
}
for (const { id, key, taken } of FIELDS) {
  field(id).oninput = () => {
    const value = Number(field(id).value);
    settings[key] = taken ? taken(value, longest) : value;
    showSettings();
  };
}
field("seed").oninput = () => {
  // what the engine's generator takes: a whole number of 32 bits. Anything else means a random one.
  const text = field("seed").value.trim();
  settings.seed = /^\d{1,10}$/.test(text) && Number(text) <= 0xffffffff ? Number(text) : undefined;
  showSettings();
};
field("seed").onblur = showSettings;
$("seed-clear").onclick = () => {
  settings.seed = undefined;
  showSettings();
};
const mirostatEl = getDomElement("mirostat-mode");
if (mirostatEl instanceof HTMLInputElement) {
  mirostatEl.onchange = () => {
    settings.mirostat_mode = mirostatEl.checked ? 2 : undefined;
    showSettings();
  };
}
const stopEl = getDomElement("stop-strings");
if (stopEl instanceof HTMLInputElement) {
  stopEl.oninput = () => {
    const parsed = parseStopStrings(stopEl.value);
    settings.stop = parsed.length > 0 ? parsed : undefined;
    showSettings();
  };
  stopEl.onblur = showSettings;
}
$("settings-reset").onclick = () => {
  settings = defaults(model);
  showSettings();
};
// T75: the engine's switches. They are read from the URL (?without=, and ?kernel=off as it always was) and written
// back to it: the page reloads with the model it has, and the worker starts from the new URL.
const without = new Set((parameters.get("without") ?? "").split(",").map((name) => name.trim()).filter(Boolean));
if (parameters.get("kernel") === "off") {
  without.add("kernels");
}
// (the model of the list the page has, which the reload opens: the address of one of no list says it already)
const namedModel = () => (model.id !== "local" ? { model: model.id } : {});
const switches = [...document.querySelectorAll<HTMLInputElement>("#engine input[data-switch]")];
for (const box of switches) {
  const name = box.dataset.switch;
  if (!name) continue;
  box.checked = !without.has(name);
  box.disabled = name !== "kernels" && without.has("kernels");  // the other three are ways of using the kernels
  box.onchange = () => {
    box.checked ? without.delete(name) : without.add(name);
    // the panel's four first, in their order, then whatever else the URL had (kv16, for measuring)
    const names = [...switches.map((each) => each.dataset.switch).filter((each): each is string => typeof each === "string" && without.has(each)),
                   ...[...without].filter((each) => !switches.some((box) => box.dataset.switch === each))];
    // (T119: the reload is to run with the switches, not to measure again)
    location.assign(addressWith(location.href, { kernel: null, without: names.length ? names.join(",") : null, bench: null, ...namedModel() }));
  };
}
function bindRadioParam(param: "bits" | "activations", allowed: readonly string[]) {
  const raw = parameters.get(param) ?? "";
  const current = allowed.includes(raw) ? raw : "";
  for (const choice of document.querySelectorAll<HTMLInputElement>(`#engine input[name="${param}"]`)) {
    choice.checked = choice.value === current;
    choice.onchange = () => {
      location.assign(addressWith(location.href, { [param]: choice.value || null, bench: null, ...namedModel() }));
    };
  }
}
// T98 & T292: bits (?bits=) and activation rounding mode (?activations=)
bindRadioParam("bits", ["6", "8"]);
bindRadioParam("activations", ["7", "7-out", "7-down", "8"]);
// T3175.3: hybrid CPU FFN offload (?cpuFfnLayers=auto|<N>) + 32 GB RAM recommendation
const cpuFfnModeEl = getDomElement("cpu-ffn-mode");
const cpuFfnLayersEl = getDomElement("cpu-ffn-layers");
const cpuFfnWarnEl = getDomElement("cpu-ffn-ram-warning");
if (cpuFfnModeEl instanceof HTMLSelectElement && cpuFfnLayersEl instanceof HTMLInputElement) {
  const initialCpuFfn = parseCpuFfnLayersParam(parameters.get("cpuFfnLayers"));
  const syncCpuFfnUi = (modeVal: string, countVal: string) => {
    const isManual = modeVal === "manual";
    cpuFfnLayersEl.hidden = !isManual;
    if (cpuFfnWarnEl instanceof HTMLElement) {
      const parsedCount = Number(countVal);
      const active = modeVal === "auto" || (isManual && Number.isInteger(parsedCount) && parsedCount > 0);
      cpuFfnWarnEl.hidden = !active;
    }
  };
  if (initialCpuFfn === "auto") {
    cpuFfnModeEl.value = "auto";
    cpuFfnLayersEl.value = "";
  } else if (typeof initialCpuFfn === "number" && initialCpuFfn > 0) {
    cpuFfnModeEl.value = "manual";
    cpuFfnLayersEl.value = String(initialCpuFfn);
  } else {
    cpuFfnModeEl.value = "";
    cpuFfnLayersEl.value = "";
  }
  syncCpuFfnUi(cpuFfnModeEl.value, cpuFfnLayersEl.value);
  cpuFfnModeEl.onchange = () => {
    const modeVal = cpuFfnModeEl.value;
    syncCpuFfnUi(modeVal, cpuFfnLayersEl.value);
    if (modeVal === "manual") {
      if (!cpuFfnLayersEl.value) cpuFfnLayersEl.value = "40";
      syncCpuFfnUi(modeVal, cpuFfnLayersEl.value);
      location.assign(addressWith(location.href, { cpuFfnLayers: cpuFfnLayersEl.value, bench: null, ...namedModel() }));
    } else {
      location.assign(addressWith(location.href, { cpuFfnLayers: modeVal || null, bench: null, ...namedModel() }));
    }
  };
  cpuFfnLayersEl.onchange = () => {
    const parsed = parseCpuFfnLayersParam(cpuFfnLayersEl.value);
    syncCpuFfnUi(cpuFfnModeEl.value, cpuFfnLayersEl.value);
    if (typeof parsed === "number") {
      location.assign(addressWith(location.href, { cpuFfnLayers: parsed > 0 ? String(parsed) : null, bench: null, ...namedModel() }));
    }
  };
}
// T841.3.2: reasoning effort (?reasoning=off|low|high|xhigh)
const reasoningEl = getDomElement("reasoning-effort");
const reasoningSelect = reasoningEl instanceof HTMLSelectElement ? reasoningEl : null;
const parseEffort = (raw: string | null): ReasoningEffort | undefined =>
  raw ? REASONING_EFFORTS.find((value) => value === raw) : undefined;
let currentReasoning: ReasoningEffort | undefined = parseEffort(parameters.get("reasoning") ?? parameters.get("reasoning_effort"));
if (reasoningSelect) {
  reasoningSelect.value = currentReasoning ?? "";
  reasoningSelect.onchange = () => {
    currentReasoning = parseEffort(reasoningSelect.value);
    history.replaceState(null, "", addressWith(location.href, { reasoning: currentReasoning ?? null, reasoning_effort: null }));
  };
}
export function reasoningEffort(): ReasoningEffort | undefined {
  return currentReasoning;
}
const panel = $("settings");
panel.addEventListener("beforetoggle", (event) => {
  if ("newState" in event && event.newState !== "open") {
    return;
  }
  // a phone would keep its keyboard up, over the sheet
  prompt.blur();
  const button = $("settings-open").getBoundingClientRect();
  panel.style.left = `${button.left}px`;
  panel.style.bottom = `${innerHeight - button.top + 10}px`;
  // T119: no taller than the room above the button: with Engine and More both open, a phone lost its top
  panel.style.maxHeight = `${button.top - 26}px`;
});
panel.addEventListener("toggle", (event) => {
  if ("newState" in event && event.newState === "closed") {
    $("settings-open").focus({ preventScroll: true });
  }
});

export function show(current: Model) {
  settings = { ...defaultsWithLink(current), ...(settings.seed === undefined ? {} : { seed: settings.seed }) };
  showSettings();
  select.value = current.id;
  activeModelId.value = current.id;
  activeModelName.value = current.name;
  prompt.value = current.prompt;
  fit();
  prompt.placeholder = current.placeholder;
  showTarget(current);  // (T669: the language a translation goes into, of a model that has the field)
  showVision(current);  // (T284: image attachment bar for models with an mmproj vision tower)
}
show(model);

// T3178.2: draft-free n-gram speculative decoding (?specType=ngram-map-k,ngram-mod)
const specTypeEl = getDomElement("spec-type");
const specParamsEl = getDomElement("spec-ngram-params");
const specMatchEl = getDomElement("spec-ngram-match");
const specMinEl = getDomElement("spec-ngram-min");
const specMaxEl = getDomElement("spec-ngram-max");
if (specTypeEl instanceof HTMLSelectElement) {
  const initialSpec = parseSpecTypeParam(parameters.get("specType"));
  specTypeEl.value = initialSpec ?? "";
  const initMatch = parseSpecNgramIntParam(parameters.get("specNgramMatch"), 1, 32);
  const initMin = parseSpecNgramIntParam(parameters.get("specNgramMin"), 1, 64);
  const initMax = parseSpecNgramIntParam(parameters.get("specNgramMax"), 1, 128);
  if (specMatchEl instanceof HTMLInputElement && initMatch !== undefined) specMatchEl.value = String(initMatch);
  if (specMinEl instanceof HTMLInputElement && initMin !== undefined) specMinEl.value = String(initMin);
  if (specMaxEl instanceof HTMLInputElement && initMax !== undefined) specMaxEl.value = String(initMax);
  if (specParamsEl instanceof HTMLElement) specParamsEl.hidden = !specTypeEl.value;
  const applySpec = () => {
    const mode = parseSpecTypeParam(specTypeEl.value);
    if (specParamsEl instanceof HTMLElement) specParamsEl.hidden = !mode;
    const matchV = specMatchEl instanceof HTMLInputElement ? parseSpecNgramIntParam(specMatchEl.value, 1, 32) : undefined;
    const minV = specMinEl instanceof HTMLInputElement ? parseSpecNgramIntParam(specMinEl.value, 1, 64) : undefined;
    const maxV = specMaxEl instanceof HTMLInputElement ? parseSpecNgramIntParam(specMaxEl.value, 1, 128) : undefined;
    location.assign(
      addressWith(location.href, {
        specType: mode ?? null,
        specNgramMatch: mode && matchV !== undefined && matchV !== 4 ? String(matchV) : null,
        specNgramMin: mode && minV !== undefined && minV !== 4 ? String(minV) : null,
        specNgramMax: mode && maxV !== undefined && maxV !== 16 ? String(maxV) : null,
        bench: null,
        ...namedModel(),
      }),
    );
  };
  specTypeEl.onchange = applySpec;
  if (specMatchEl instanceof HTMLInputElement) specMatchEl.onchange = applySpec;
  if (specMinEl instanceof HTMLInputElement) specMinEl.onchange = applySpec;
  if (specMaxEl instanceof HTMLInputElement) specMaxEl.onchange = applySpec;
}

// T3181.2: optional local OpenAI-compatible API backend (?apiBase= & ?apiModel=)
let currentApiBase: string | null = normalizeApiBaseUrl(parameters.get("apiBase"));
let currentApiModel: string = (parameters.get("apiModel") ?? "").trim();
const localApiBaseEl = getDomElement("local-api-base");
const localApiModelEl = getDomElement("local-api-model");
const localApiStatusEl = getDomElement("local-api-status");
const syncLocalApiStatus = () => {
  if (!(localApiStatusEl instanceof HTMLElement)) return;
  if (currentApiBase) {
    localApiStatusEl.hidden = false;
    localApiStatusEl.textContent = `External API active: ${currentApiBase}${currentApiModel ? ` (${currentApiModel})` : ""}`;
  } else {
    localApiStatusEl.hidden = true;
    localApiStatusEl.textContent = "";
  }
};
if (localApiBaseEl instanceof HTMLInputElement) {
  localApiBaseEl.value = currentApiBase ?? "";
  localApiBaseEl.onchange = () => {
    currentApiBase = normalizeApiBaseUrl(localApiBaseEl.value);
    localApiBaseEl.value = currentApiBase ?? "";
    history.replaceState(null, "", addressWith(location.href, { apiBase: currentApiBase }));
    syncLocalApiStatus();
  };
}
if (localApiModelEl instanceof HTMLInputElement) {
  localApiModelEl.value = currentApiModel;
  localApiModelEl.onchange = () => {
    currentApiModel = localApiModelEl.value.trim();
    history.replaceState(null, "", addressWith(location.href, { apiModel: currentApiModel || null }));
    syncLocalApiStatus();
  };
}
syncLocalApiStatus();
export function localApiBase(): string | null {
  return currentApiBase;
}
export function localApiModel(): string {
  return currentApiModel;
}
