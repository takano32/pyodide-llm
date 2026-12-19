/**
 * Shared Japanese / English i18n catalog with per-locale dynamic import (T927.1, T1013),
 * automatic locale detection, manual toggle with localStorage persistence, and placeholder interpolation.
 */
import { en, type MessageKey } from "./locales/en.ts";
import { getDomElement } from "./dom-registry.ts";

export type { MessageKey };
export type Locale = "ja" | "en";

const I18N_STORAGE_KEY = "pyodide-llm:locale";

const loadedCatalogs: Partial<Record<Locale, Record<MessageKey, string>>> = {
  en,
};

export async function loadLocaleCatalog(locale: Locale): Promise<Record<MessageKey, string>> {
  const cached = loadedCatalogs[locale];
  if (cached) return cached;
  if (locale === "ja") {
    const mod = await import("./locales/ja.ts");
    loadedCatalogs.ja = mod.ja;
    return mod.ja;
  }
  return en;
}

export const MESSAGES: Partial<Record<Locale, Record<MessageKey, string>>> = loadedCatalogs;

type LocaleListener = (locale: Locale) => void;
const localeListeners = new Set<LocaleListener>();

export function detectInitialLocale(
  saved?: string | null,
  browserLang?: string | null,
): Locale {
  if (saved === "ja" || saved === "en") return saved;
  const lang = (browserLang ?? "").toLowerCase();
  return lang.startsWith("ja") ? "ja" : "en";
}

function readStoredLocale(): string | null {
  try {
    if (typeof localStorage !== "undefined") {
      return localStorage.getItem(I18N_STORAGE_KEY);
    }
  } catch {
    // storage unavailable
  }
  return null;
}

let currentLocale: Locale = detectInitialLocale(
  readStoredLocale(),
  typeof navigator !== "undefined" ? navigator.language : "en",
);

export function getLocale(): Locale {
  return currentLocale;
}

export function t(
  key: MessageKey,
  params?: Record<string, string | number>,
  locale: Locale = currentLocale,
): string {
  const dict = loadedCatalogs[locale] ?? en;
  let template: string = dict[key];
  if (params) {
    for (const [name, value] of Object.entries(params)) {
      template = template.replaceAll(`{${name}}`, String(value));
    }
  }
  return template;
}

function isMessageKey(value: string): value is MessageKey {
  return value in en;
}

export function applyTranslations(root: ParentNode = document): void {
  if (typeof document !== "undefined" && document.documentElement) {
    document.documentElement.lang = currentLocale;
  }
  if (typeof root.querySelectorAll !== "function") return;

  for (const el of Array.from(root.querySelectorAll("[data-i18n]"))) {
    const key = el.getAttribute("data-i18n");
    if (key && isMessageKey(key)) {
      el.textContent = t(key);
    }
  }
  for (const el of Array.from(root.querySelectorAll("[data-i18n-placeholder]"))) {
    const key = el.getAttribute("data-i18n-placeholder");
    if (key && isMessageKey(key) && (el instanceof HTMLInputElement || el instanceof HTMLTextAreaElement)) {
      el.placeholder = t(key);
    }
  }
  for (const el of Array.from(root.querySelectorAll("[data-i18n-aria]"))) {
    const key = el.getAttribute("data-i18n-aria");
    if (key && isMessageKey(key)) {
      el.setAttribute("aria-label", t(key));
    }
  }
}

function notifyLocaleListeners(locale: Locale): void {
  if (typeof document !== "undefined") {
    applyTranslations(document);
  }
  for (const listener of localeListeners) {
    listener(locale);
  }
}

export function setLocale(next: Locale): void {
  currentLocale = next;
  try {
    if (typeof localStorage !== "undefined") {
      localStorage.setItem(I18N_STORAGE_KEY, next);
    }
  } catch {
    // storage unavailable
  }
  if (loadedCatalogs[next]) {
    notifyLocaleListeners(next);
    return;
  }
  void loadLocaleCatalog(next).then(() => {
    if (currentLocale === next) {
      notifyLocaleListeners(next);
    }
  });
}

export function toggleLocale(): Locale {
  const next: Locale = currentLocale === "ja" ? "en" : "ja";
  setLocale(next);
  return next;
}

export function onLocaleChange(listener: LocaleListener): () => void {
  localeListeners.add(listener);
  return () => {
    localeListeners.delete(listener);
  };
}

export function mountLocaleToggle(header?: Element | null): void {
  if (typeof document === "undefined") return;
  const host = header ?? document.querySelector("header");
  if (!host) return;

  const existing = getDomElement("lang-toggle");
  let btn: HTMLButtonElement;
  if (existing instanceof HTMLButtonElement) {
    btn = existing;
  } else {
    btn = document.createElement("button");
    btn.id = "lang-toggle";
    btn.type = "button";
    btn.className = "lang-toggle";
    host.appendChild(btn);
  }

  const syncButton = (): void => {
    btn.textContent = t("lang.toggle");
    btn.setAttribute("aria-label", t("lang.toggleAria"));
    btn.setAttribute("aria-pressed", currentLocale === "ja" ? "true" : "false");
  };

  btn.addEventListener("click", () => {
    toggleLocale();
  });
  onLocaleChange(syncButton);
  if (loadedCatalogs[currentLocale]) {
    applyTranslations(document);
    syncButton();
  } else {
    void loadLocaleCatalog(currentLocale).then(() => {
      notifyLocaleListeners(currentLocale);
    });
  }
}
