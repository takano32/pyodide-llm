// src/page/public-api.ts (T3141.2.2):
import { getDomElement } from "./dom-registry.ts";
// Public browser entry point for OpenAI-compatible local client, model capability badges
// (aligned with convert/support_report.py), and offline Marian translation panel wiring.
import {
  buildOpenAiAuthHeaders,
  clearOpenAiApiKey,
  createLocalClient,
  getSessionApiKey,
  normalizeOpenAIError,
  OpenAICompatError,
  setSessionApiKey,
} from "./openai-client.ts";

export {
  buildOpenAiAuthHeaders,
  clearOpenAiApiKey,
  createLocalClient,
  getSessionApiKey,
  normalizeOpenAIError,
  OpenAICompatError,
  setSessionApiKey,
};

export type CapabilityBadge = {
  id: string;
  label: string;
};

const BADGE_LABELS: Readonly<Record<string, string>> = {
  text: "Text",
  vision: "Vision",
  audio: "Audio",
  tools: "Tools",
  reasoning: "Reasoning",
  embed: "Embed",
  rerank: "Rerank",
  seq2seq: "Seq2Seq",
  translate: "Translate",
};

/** Format capability tags from support_report.py into normalized UI badge descriptors. */
export function formatCapabilityBadges(capabilities: readonly string[]): CapabilityBadge[] {
  const seen = new Set<string>();
  const out: CapabilityBadge[] = [];
  for (const raw of capabilities) {
    const id = String(raw).trim().toLowerCase();
    if (!id || seen.has(id)) continue;
    seen.add(id);
    out.push({ id, label: BADGE_LABELS[id] ?? id.toUpperCase() });
  }
  return out;
}

/** Render capability badges into a container element (no-op if container is null). */
export function renderCapabilityBadges(
  doc: Document,
  container: HTMLElement | null,
  capabilities: readonly string[],
): HTMLElement | null {
  if (!container) return null;
  container.replaceChildren();
  for (const badge of formatCapabilityBadges(capabilities)) {
    const span = doc.createElement("span");
    span.className = `capability-badge capability-badge-${badge.id}`;
    span.dataset.capability = badge.id;
    span.textContent = badge.label;
    container.append(span);
  }
  return container;
}

/** Mount lightweight offline Marian translation launcher into settings/host when present. */
export function mountMarianTranslationUI(host?: HTMLElement | null): HTMLElement | null {
  if (typeof document === "undefined") return null;
  const target = host ?? getDomElement("settings");
  if (!target) return null;
  const existing = target.querySelector<HTMLElement>("[data-marian-panel]");
  if (existing) return existing;
  const section = document.createElement("section");
  section.className = "marian-panel";
  section.dataset.marianPanel = "true";
  section.setAttribute("aria-label", "Offline Marian translation");
  const title = document.createElement("h3");
  title.textContent = "Offline Translation (Marian)";
  const badgeHost = document.createElement("div");
  badgeHost.className = "capability-badges";
  renderCapabilityBadges(document, badgeHost, ["translate", "seq2seq"]);
  section.append(title, badgeHost);
  target.append(section);
  return section;
}
