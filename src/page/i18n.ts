/**
 * Shared Japanese / English i18n catalog, automatic locale detection,
 * manual toggle with localStorage persistence, and placeholder interpolation (T927.1).
 */

export type Locale = "ja" | "en";

const I18N_STORAGE_KEY = "pyodide-llm:locale";

export const MESSAGES = {
  en: {
    "nav.chat": "Chat",
    "nav.benchmark": "Benchmark",
    "nav.decide": "Decide",
    "lang.toggle": "日本語",
    "lang.toggleAria": "Switch language to Japanese",
    "chat.send": "Send",
    "chat.stop": "Stop",
    "chat.clear": "New chat",
    "chat.promptPlaceholder": "Type a message... (Ctrl+Enter to send, ? for shortcuts)",
    "chat.settings": "Settings",
    "chat.compareToggle": "2-model comparison mode",
    "chat.diagnosticsToggle": "Diagnostics mode (Top-5 logprobs & layers)",
    "chat.attachMedia": "Attach image / video (paste or drop supported)",
    "bench.title": "Pyodide LLM · Benchmark",
    "bench.runQuick": "Run quick (mobile-safe)",
    "bench.runAll": "Run all",
    "bench.modelLabel": "model",
    "bench.storageLabel": "storage",
    "decide.title": "Pyodide LLM · Decision Probabilities",
    "decide.run": "Evaluate choices",
    "status.loadingModel": "Loading {model}...",
    "status.ready": "Ready ({model})",
    "status.generating": "Generating ({toks} tok/s)...",
    "status.progress": "Progress: {done} / {total}",
    "status.error": "Error: {error}",
    "shortcuts.title": "Keyboard Shortcuts",
    "shortcuts.close": "Close",
    "shortcuts.send": "Send prompt",
    "shortcuts.stop": "Stop generation / close dialog",
    "shortcuts.searchModel": "Open model selector",
    "shortcuts.newChat": "Start new conversation",
    "shortcuts.help": "Show keyboard shortcuts",
  },
  ja: {
    "nav.chat": "チャット",
    "nav.benchmark": "ベンチマーク",
    "nav.decide": "判定確率",
    "lang.toggle": "EN",
    "lang.toggleAria": "英語へ切り替え",
    "chat.send": "送信",
    "chat.stop": "停止",
    "chat.clear": "新規会話",
    "chat.promptPlaceholder": "メッセージを入力... (Ctrl+Enter で送信・? でショートカット一覧)",
    "chat.settings": "設定",
    "chat.compareToggle": "2 モデル比較モード",
    "chat.diagnosticsToggle": "診断モード（Top-5 確率・層統計）",
    "chat.attachMedia": "画像・動画を添付（貼付・ドロップ対応）",
    "bench.title": "Pyodide LLM · ベンチマーク",
    "bench.runQuick": "クイック計測（モバイル安全）",
    "bench.runAll": "全項目を計測",
    "bench.modelLabel": "モデル",
    "bench.storageLabel": "ストレージ",
    "decide.title": "Pyodide LLM · 選択肢確率",
    "decide.run": "選択肢を評価",
    "status.loadingModel": "{model} を読み込み中...",
    "status.ready": "準備完了（{model}）",
    "status.generating": "生成中（{toks} tok/s）...",
    "status.progress": "進捗: {done} / {total}",
    "status.error": "エラー: {error}",
    "shortcuts.title": "キーボードショートカット",
    "shortcuts.close": "閉じる",
    "shortcuts.send": "プロンプトを送信",
    "shortcuts.stop": "生成停止・ダイアログを閉じる",
    "shortcuts.searchModel": "モデル選択を開く",
    "shortcuts.newChat": "新しい会話を開始",
    "shortcuts.help": "ショートカット一覧を表示",
  },
};

export type MessageKey = keyof typeof MESSAGES.en;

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
  const dict = MESSAGES[locale];
  let template: string = dict[key];
  if (params) {
    for (const [name, value] of Object.entries(params)) {
      template = template.replaceAll(`{${name}}`, String(value));
    }
  }
  return template;
}

function isMessageKey(value: string): value is MessageKey {
  return value in MESSAGES.en;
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

export function setLocale(next: Locale): void {
  currentLocale = next;
  try {
    if (typeof localStorage !== "undefined") {
      localStorage.setItem(I18N_STORAGE_KEY, next);
    }
  } catch {
    // storage unavailable
  }
  if (typeof document !== "undefined") {
    applyTranslations(document);
  }
  for (const listener of localeListeners) {
    listener(next);
  }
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

  const existing = document.getElementById("lang-toggle");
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
  applyTranslations(document);
  syncButton();
}
