// src/page/dom-registry.ts (T3163.2.2): Typed DOM element registry for src/page/.
// Consolidates raw document.getElementById lookups behind strict element-type guards
// (zero `any`, zero `!`, zero `as` casts — runtime narrowing via `instanceof`).

export interface DomElementMap {
  // Header & model selection
  "model": HTMLSelectElement;
  "files": HTMLInputElement;
  "local-folder-btn": HTMLButtonElement;
  "local-folder-input": HTMLInputElement;
  "local-folder-unsupported-hint": HTMLElement;
  "local-convert-progress": HTMLElement;
  "model-picker-trigger": HTMLElement;
  "lang-toggle": HTMLElement;
  "history-toggle": HTMLElement;

  // Main conversation & composer
  "chat": HTMLElement;
  "messages": HTMLElement;
  "composer": HTMLElement;
  "prompt": HTMLTextAreaElement;
  "run": HTMLButtonElement;
  "send": HTMLElement;
  "stop": HTMLElement;
  "clear": HTMLElement;
  "scroll-to-bottom": HTMLElement;

  // Status & load indicators
  "status": HTMLElement;
  "load": HTMLDetailsElement;
  "status-text": HTMLElement;
  "load-stats": HTMLElement;
  "progress": HTMLProgressElement;
  "cancel-load": HTMLElement;
  "thermal-badge": HTMLElement;
  "hf-mirror-badge": HTMLElement;

  // Settings & sampling controls
  "settings": HTMLElement;
  "settings-open": HTMLElement;
  "settings-reset": HTMLElement;
  "temperature": HTMLInputElement;
  "steps": HTMLInputElement;
  "topp": HTMLInputElement;
  "top-p": HTMLInputElement;
  "top-k": HTMLInputElement;
  "max-tokens": HTMLInputElement;
  "repeat-penalty": HTMLInputElement;
  "penalty": HTMLInputElement;
  "frequency-penalty": HTMLInputElement;
  "mirostat-mode": HTMLInputElement;
  "mirostat-tau": HTMLInputElement;
  "stop-strings": HTMLInputElement;
  "reasoning-effort": HTMLSelectElement;
  "cpu-ffn-mode": HTMLSelectElement;
  "cpu-ffn-layers": HTMLInputElement;
  "cpu-ffn-ram-warning": HTMLElement;
  "spec-type": HTMLSelectElement;
  "spec-ngram-params": HTMLElement;
  "spec-ngram-match": HTMLInputElement;
  "spec-ngram-min": HTMLInputElement;
  "spec-ngram-max": HTMLInputElement;
  "local-api-base": HTMLInputElement;
  "local-api-model": HTMLInputElement;
  "local-api-status": HTMLElement;
  "system": HTMLElement;

  // JSON Schema UI
  "json-schema-preset": HTMLSelectElement;
  "json-schema-input": HTMLTextAreaElement;
  "json-schema-error": HTMLElement;
  "json-schema-sample": HTMLTextAreaElement;
  "json-schema-infer-btn": HTMLButtonElement;

  // Templates & presets
  "template-select": HTMLSelectElement;
  "template-name": HTMLInputElement;
  "template-save": HTMLButtonElement;
  "template-delete": HTMLButtonElement;
  "preset-select": HTMLSelectElement;
  "preset-name": HTMLInputElement;
  "preset-save": HTMLButtonElement;
  "preset-copy-url": HTMLButtonElement;
  "preset-import-json": HTMLButtonElement;
  "preset-status": HTMLElement;

  // OPFS checkpoint transfer & repair
  "opfs-export-btn": HTMLButtonElement;
  "opfs-import-file": HTMLInputElement;
  "opfs-transfer-cancel": HTMLButtonElement;
  "opfs-transfer-progress": HTMLProgressElement;
  "opfs-transfer-status": HTMLElement;
  "opfs-repair-btn": HTMLButtonElement;
  "opfs-refetch-btn": HTMLButtonElement;
  "storage-banner-text": HTMLElement;
  "ephemeral-storage-banner": HTMLElement;

  // LoRA adapter
  "lora-file": HTMLInputElement;
  "lora-clear": HTMLButtonElement;
  "lora-status": HTMLElement;

  // HF mirror & repository sheet
  "hf-endpoint": HTMLInputElement;
  "hf-mirror-reset": HTMLButtonElement;
  "hf-mirror-error": HTMLElement;

  // Attach sheet, vision & audio
  "attach-open": HTMLElement;
  "attach-sheet": HTMLElement;
  "attach-sheet-body": HTMLElement;
  "vision": HTMLElement;
  "image-file": HTMLInputElement;
  "image-camera-file": HTMLInputElement;
  "image-name": HTMLElement;
  "image-error": HTMLElement;
  "image-previews": HTMLElement;
  "audio-attach-bar": HTMLElement;
  "audio-preview": HTMLElement;
  "audio-error": HTMLElement;
  "audio-pick-btn": HTMLElement;
  "audio-rec-btn": HTMLElement;

  // Translation & structured document tools
  "target": HTMLSelectElement;
  "glossary": HTMLTextAreaElement;
  "glossary-file": HTMLInputElement;
  "structured-drop": HTMLElement;
  "structured-file": HTMLInputElement;
  "structured-format": HTMLElement;
  "structured-preview": HTMLElement;
  "structured-download": HTMLButtonElement;

  // Multi-tab sync & branching
  "multitab-banner": HTMLElement;
  "multitab-banner-text": HTMLElement;
  "multitab-unload-btn": HTMLButtonElement;
  "branch-bar": HTMLElement;
  "branch-edit-btn": HTMLButtonElement;
  "branch-regen-btn": HTMLButtonElement;
  "branch-prev-btn": HTMLButtonElement;
  "branch-next-btn": HTMLButtonElement;
  "branch-counter": HTMLElement;

  // Voice & TTS
  "voice-mic": HTMLButtonElement;
  "voice-status": HTMLElement;
  "voice-tts-row": HTMLElement;
  "voice-tts-controls": HTMLElement;
  "voice-tts-toggle": HTMLInputElement;
  "voice-tts-rate": HTMLInputElement;
  "voice-tts-rate-value": HTMLElement;
  "voice-tts-voice": HTMLSelectElement;

  // Diagnostics & compare
  "diagnostics-toggle": HTMLInputElement;
  "diagnostics-panel": HTMLElement;
  "diagnostics-tokens": HTMLElement;
  "diagnostics-popover": HTMLElement;
  "diagnostics-layers": HTMLElement;
  "diagnostics-copy-json": HTMLButtonElement;
  "diagnostics-copy-md": HTMLButtonElement;
  "diagnostics-copy-env": HTMLButtonElement;
  "diagnostics-env-status": HTMLElement;
  "compare-toggle": HTMLInputElement;
  "compare-panel": HTMLElement;
  "compare-badge": HTMLElement;
  "compare-pane-a": HTMLElement;
  "compare-pane-b": HTMLElement;
  "compare-copy-md": HTMLButtonElement;
  "compare-cancel": HTMLButtonElement;

  // RAG panel
  "rag-bar": HTMLElement;
  "rag-file": HTMLInputElement;
  "rag-progress": HTMLElement;
  "rag-doc-list": HTMLElement;
  "rag-citations": HTMLElement;
  "rag-search-mode": HTMLElement;
  "rag-pdf-mode": HTMLElement;

  // Context meter
  "context-meter": HTMLElement;
  "context-meter-bar": HTMLElement;
  "context-meter-label": HTMLElement;
  "context-toast": HTMLElement;

  // Code interpreter approval dialog
  "code-approval-dialog": HTMLDialogElement;
  "code-approval-code": HTMLElement;
  "code-approval-allow": HTMLButtonElement;
  "code-approval-deny": HTMLButtonElement;
  "code-interpreter-toggle": HTMLInputElement;

  // Shortcuts, support report & decide page
  "shortcuts-modal": HTMLElement;
  "shortcuts-close": HTMLElement;
  "shortcuts-open": HTMLElement;
  "support-report-section": HTMLElement;
  "recovery-toast": HTMLElement;
  "decide-root": HTMLElement;
}

export type DomId = keyof DomElementMap;

export type DomLookupRoot = {
  getElementById(id: string): HTMLElement | null;
};

const asHTMLElement = (el: HTMLElement | null): HTMLElement | null =>
  el && (typeof HTMLElement === "undefined" || el instanceof HTMLElement) ? el : null;

const asInput = (el: HTMLElement | null): HTMLInputElement | null =>
  typeof HTMLInputElement !== "undefined" && el instanceof HTMLInputElement ? el : null;

const asSelect = (el: HTMLElement | null): HTMLSelectElement | null =>
  typeof HTMLSelectElement !== "undefined" && el instanceof HTMLSelectElement ? el : null;

const asTextArea = (el: HTMLElement | null): HTMLTextAreaElement | null =>
  typeof HTMLTextAreaElement !== "undefined" && el instanceof HTMLTextAreaElement ? el : null;

const asButton = (el: HTMLElement | null): HTMLButtonElement | null =>
  typeof HTMLButtonElement !== "undefined" && el instanceof HTMLButtonElement ? el : null;

const asProgress = (el: HTMLElement | null): HTMLProgressElement | null =>
  typeof HTMLProgressElement !== "undefined" && el instanceof HTMLProgressElement ? el : null;

const asDialog = (el: HTMLElement | null): HTMLDialogElement | null =>
  typeof HTMLDialogElement !== "undefined" && el instanceof HTMLDialogElement ? el : null;

const asDetails = (el: HTMLElement | null): HTMLDetailsElement | null =>
  typeof HTMLDetailsElement !== "undefined" && el instanceof HTMLDetailsElement ? el : null;

const DOM_GUARDS: { readonly [K in DomId]: (el: HTMLElement | null) => DomElementMap[K] | null } = {
  "model": asSelect,
  "files": asInput,
  "local-folder-btn": asButton,
  "local-folder-input": asInput,
  "local-folder-unsupported-hint": asHTMLElement,
  "local-convert-progress": asHTMLElement,
  "model-picker-trigger": asHTMLElement,
  "lang-toggle": asHTMLElement,
  "history-toggle": asHTMLElement,

  "chat": asHTMLElement,
  "messages": asHTMLElement,
  "composer": asHTMLElement,
  "prompt": asTextArea,
  "run": asButton,
  "send": asHTMLElement,
  "stop": asHTMLElement,
  "clear": asHTMLElement,
  "scroll-to-bottom": asHTMLElement,

  "status": asHTMLElement,
  "load": asDetails,
  "status-text": asHTMLElement,
  "load-stats": asHTMLElement,
  "progress": asProgress,
  "cancel-load": asHTMLElement,
  "thermal-badge": asHTMLElement,
  "hf-mirror-badge": asHTMLElement,

  "settings": asHTMLElement,
  "settings-open": asHTMLElement,
  "settings-reset": asHTMLElement,
  "temperature": asInput,
  "steps": asInput,
  "topp": asInput,
  "top-p": asInput,
  "top-k": asInput,
  "max-tokens": asInput,
  "repeat-penalty": asInput,
  "penalty": asInput,
  "frequency-penalty": asInput,
  "mirostat-mode": asInput,
  "mirostat-tau": asInput,
  "stop-strings": asInput,
  "reasoning-effort": asSelect,
  "cpu-ffn-mode": (el) => (el instanceof HTMLSelectElement ? el : null),
  "cpu-ffn-layers": (el) => (el instanceof HTMLInputElement ? el : null),
  "cpu-ffn-ram-warning": asHTMLElement,
  "spec-type": asSelect,
  "spec-ngram-params": asHTMLElement,
  "spec-ngram-match": asInput,
  "spec-ngram-min": asInput,
  "spec-ngram-max": asInput,
  "local-api-base": asInput,
  "local-api-model": asInput,
  "local-api-status": asHTMLElement,
  "system": asHTMLElement,

  "json-schema-preset": asSelect,
  "json-schema-input": asTextArea,
  "json-schema-error": asHTMLElement,
  "json-schema-sample": asTextArea,
  "json-schema-infer-btn": asButton,

  "template-select": asSelect,
  "template-name": asInput,
  "template-save": asButton,
  "template-delete": asButton,
  "preset-select": asSelect,
  "preset-name": asInput,
  "preset-save": asButton,
  "preset-copy-url": asButton,
  "preset-import-json": asButton,
  "preset-status": asHTMLElement,

  "opfs-export-btn": asButton,
  "opfs-import-file": asInput,
  "opfs-transfer-cancel": asButton,
  "opfs-transfer-progress": asProgress,
  "opfs-transfer-status": asHTMLElement,
  "opfs-repair-btn": asButton,
  "opfs-refetch-btn": asButton,
  "storage-banner-text": asHTMLElement,
  "ephemeral-storage-banner": asHTMLElement,

  "lora-file": asInput,
  "lora-clear": asButton,
  "lora-status": asHTMLElement,

  "hf-endpoint": asInput,
  "hf-mirror-reset": asButton,
  "hf-mirror-error": asHTMLElement,

  "attach-open": asHTMLElement,
  "attach-sheet": asHTMLElement,
  "attach-sheet-body": asHTMLElement,
  "vision": asHTMLElement,
  "image-file": asInput,
  "image-camera-file": asInput,
  "image-name": asHTMLElement,
  "image-error": asHTMLElement,
  "image-previews": asHTMLElement,
  "audio-attach-bar": asHTMLElement,
  "audio-preview": asHTMLElement,
  "audio-error": asHTMLElement,
  "audio-pick-btn": asHTMLElement,
  "audio-rec-btn": asHTMLElement,

  "target": asSelect,
  "glossary": asTextArea,
  "glossary-file": asInput,
  "structured-drop": asHTMLElement,
  "structured-file": asInput,
  "structured-format": asHTMLElement,
  "structured-preview": asHTMLElement,
  "structured-download": asButton,

  "multitab-banner": asHTMLElement,
  "multitab-banner-text": asHTMLElement,
  "multitab-unload-btn": asButton,
  "branch-bar": asHTMLElement,
  "branch-edit-btn": asButton,
  "branch-regen-btn": asButton,
  "branch-prev-btn": asButton,
  "branch-next-btn": asButton,
  "branch-counter": asHTMLElement,

  "voice-mic": asButton,
  "voice-status": asHTMLElement,
  "voice-tts-row": asHTMLElement,
  "voice-tts-controls": asHTMLElement,
  "voice-tts-toggle": asInput,
  "voice-tts-rate": asInput,
  "voice-tts-rate-value": asHTMLElement,
  "voice-tts-voice": asSelect,

  "diagnostics-toggle": asInput,
  "diagnostics-panel": asHTMLElement,
  "diagnostics-tokens": asHTMLElement,
  "diagnostics-popover": asHTMLElement,
  "diagnostics-layers": asHTMLElement,
  "diagnostics-copy-json": asButton,
  "diagnostics-copy-md": asButton,
  "diagnostics-copy-env": asButton,
  "diagnostics-env-status": asHTMLElement,
  "compare-toggle": asInput,
  "compare-panel": asHTMLElement,
  "compare-badge": asHTMLElement,
  "compare-pane-a": asHTMLElement,
  "compare-pane-b": asHTMLElement,
  "compare-copy-md": asButton,
  "compare-cancel": asButton,

  "rag-bar": asHTMLElement,
  "rag-file": asInput,
  "rag-progress": asHTMLElement,
  "rag-doc-list": asHTMLElement,
  "rag-citations": asHTMLElement,
  "rag-search-mode": asHTMLElement,
  "rag-pdf-mode": asHTMLElement,

  "context-meter": asHTMLElement,
  "context-meter-bar": asHTMLElement,
  "context-meter-label": asHTMLElement,
  "context-toast": asHTMLElement,

  "code-approval-dialog": asDialog,
  "code-approval-code": asHTMLElement,
  "code-approval-allow": asButton,
  "code-approval-deny": asButton,
  "code-interpreter-toggle": asInput,

  "shortcuts-modal": asHTMLElement,
  "shortcuts-close": asHTMLElement,
  "shortcuts-open": asHTMLElement,
  "support-report-section": asHTMLElement,
  "recovery-toast": asHTMLElement,
  "decide-root": asHTMLElement,
};

function lookupRaw(id: string, doc?: DomLookupRoot): HTMLElement | null {
  const root = doc ?? (typeof document !== "undefined" ? document : null);
  if (!root || typeof root.getElementById !== "function") return null;
  return root.getElementById(id);
}

/** Look up a known DOM element by registry ID with runtime `instanceof` type narrowing. */
export function getDomElement<K extends DomId>(id: K, doc?: DomLookupRoot): DomElementMap[K] | null {
  return DOM_GUARDS[id](lookupRaw(id, doc));
}

/** Look up a dynamic/runtime DOM element by arbitrary ID with `HTMLElement` guard. */
export function getDynamicElement(id: string, doc?: DomLookupRoot): HTMLElement | null {
  return asHTMLElement(lookupRaw(id, doc));
}
