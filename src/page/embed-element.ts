// src/page/embed-element.ts (T950.1.1, T1482, T1490):
// Lightweight <pyodide-llm-chat> Custom Element with isolated Shadow DOM styling (CSP-safe),
// reactive attributes (model, system-prompt, theme, max-tokens, lazy, boot), and strict postMessage iframe bridge.
import {
  EMBED_MAX_MODEL_CHARS,
  EMBED_MAX_PROMPT_CHARS,
  EMBED_MAX_SYSTEM_PROMPT_CHARS,
  EMBED_MAX_TOKENS_CAP,
  type EmbedTheme,
  createHostBridge,
  parseAllowedOrigins,
  validateEmbedSrc,
} from "./embed-bridge.ts";

const SHADOW_CSS = `
:host {
  display: block;
  font-family: system-ui, -apple-system, "Segoe UI", "Hiragino Sans", "Noto Sans JP", sans-serif;
  color-scheme: light dark;
  --pl-bg: #ffffff;
  --pl-panel: #f4f4f5;
  --pl-text: #18181b;
  --pl-muted: #52525b;
  --pl-line: #e4e4e7;
  --pl-accent: #2563eb;
  --pl-accent-text: #ffffff;
  --pl-err: #dc2626;
}
:host([theme="dark"]) {
  --pl-bg: #0f0f11;
  --pl-panel: #1c1c1f;
  --pl-text: #ededf0;
  --pl-muted: #9a9aa3;
  --pl-line: #2c2c31;
  --pl-accent: #60a5fa;
  --pl-accent-text: #ffffff;
  --pl-err: #f87171;
}
@media (prefers-color-scheme: dark) {
  :host(:not([theme="light"])) {
    --pl-bg: #0f0f11;
    --pl-panel: #1c1c1f;
    --pl-text: #ededf0;
    --pl-muted: #9a9aa3;
    --pl-line: #2c2c31;
    --pl-accent: #60a5fa;
    --pl-accent-text: #ffffff;
    --pl-err: #f87171;
  }
}
* { box-sizing: border-box; }
.wrap {
  display: flex;
  flex-direction: column;
  background: var(--pl-bg);
  color: var(--pl-text);
  border: 1px solid var(--pl-line);
  border-radius: 12px;
  overflow: hidden;
  min-height: 280px;
}
.head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  padding: 8px 12px;
  border-bottom: 1px solid var(--pl-line);
  background: var(--pl-panel);
  font-size: 0.85rem;
}
.model-badge { font-weight: 600; }
.status { color: var(--pl-muted); font-size: 0.78rem; }
.log {
  flex: 1 1 auto;
  padding: 12px;
  display: flex;
  flex-direction: column;
  gap: 8px;
  overflow-y: auto;
  max-height: 360px;
}
.msg {
  padding: 8px 10px;
  border-radius: 10px;
  font-size: 0.9rem;
  line-height: 1.5;
  white-space: pre-wrap;
  overflow-wrap: anywhere;
}
.msg.user { align-self: flex-end; background: var(--pl-accent); color: var(--pl-accent-text); max-width: 85%; }
.msg.assistant { align-self: flex-start; background: var(--pl-panel); color: var(--pl-text); max-width: 90%; }
.msg.error { align-self: flex-start; color: var(--pl-err); border: 1px solid var(--pl-err); }
.form {
  display: flex;
  gap: 8px;
  padding: 8px 12px;
  border-top: 1px solid var(--pl-line);
  background: var(--pl-bg);
}
.input {
  flex: 1 1 auto;
  font: inherit;
  font-size: 0.9rem;
  padding: 6px 10px;
  border-radius: 8px;
  border: 1px solid var(--pl-line);
  background: var(--pl-panel);
  color: var(--pl-text);
}
.btn {
  font: inherit;
  font-size: 0.85rem;
  padding: 6px 12px;
  border-radius: 8px;
  border: 1px solid var(--pl-accent);
  background: var(--pl-accent);
  color: var(--pl-accent-text);
  cursor: pointer;
}
.btn.stop { background: var(--pl-err); border-color: var(--pl-err); }
.frame { display: none; width: 0; height: 0; border: 0; }
`;

function parseTheme(val: string | null): EmbedTheme {
  if (val === "light" || val === "dark" || val === "auto") return val;
  return "auto";
}

function parseMaxTokens(val: string | null): number | undefined {
  if (!val) return undefined;
  const n = Number.parseInt(val, 10);
  return Number.isInteger(n) && n > 0 && n <= EMBED_MAX_TOKENS_CAP ? n : undefined;
}

export function isLazyBootEnabled(el: Pick<Element, "hasAttribute" | "getAttribute">): boolean {
  if (el.hasAttribute("lazy")) {
    const raw = el.getAttribute("lazy")?.trim().toLowerCase();
    if (raw !== "false" && raw !== "0") return true;
  }
  const boot = el.getAttribute("boot")?.trim().toLowerCase();
  return boot === "visible";
}

export function observeLazyBoot(
  el: Element,
  onVisible: () => void,
  options?: IntersectionObserverInit,
): () => void {
  const ObserverCtor =
    typeof globalThis.IntersectionObserver === "function"
      ? globalThis.IntersectionObserver
      : undefined;

  if (!ObserverCtor) {
    onVisible();
    return () => undefined;
  }

  let fired = false;
  let disposed = false;
  let observer: IntersectionObserver | null = null;

  observer = new ObserverCtor((entries, obs) => {
    if (fired || disposed) return;
    const isVisible = entries.some((entry) => entry.isIntersecting);
    if (!isVisible) return;
    fired = true;
    (obs ?? observer)?.disconnect();
    onVisible();
  }, options);

  observer.observe(el);

  return () => {
    if (disposed) return;
    disposed = true;
    observer?.disconnect();
  };
}

function applyShadowStyles(root: ShadowRoot, css: string, nonce: string | null): void {
  if (
    typeof CSSStyleSheet === "function" &&
    typeof CSSStyleSheet.prototype.replaceSync === "function" &&
    Array.isArray(root.adoptedStyleSheets)
  ) {
    const sheet = new CSSStyleSheet();
    sheet.replaceSync(css);
    root.adoptedStyleSheets = [sheet];
    return;
  }
  const style = document.createElement("style");
  if (nonce) style.setAttribute("nonce", nonce);
  style.textContent = css;
  root.append(style);
}

export class PyodideLlmChatElement extends HTMLElement {
  static observedAttributes = [
    "model",
    "system-prompt",
    "theme",
    "max-tokens",
    "src",
    "allowed-origins",
    "lazy",
    "boot",
  ];

  private readonly root: ShadowRoot;
  private readonly modelEl: HTMLSpanElement;
  private readonly statusEl: HTMLSpanElement;
  private readonly logEl: HTMLDivElement;
  private readonly inputEl: HTMLInputElement;
  private readonly sendBtn: HTMLButtonElement;
  private readonly frameEl: HTMLIFrameElement;

  private bridge: ReturnType<typeof createHostBridge> | null = null;
  private messageListener: ((ev: MessageEvent) => void) | null = null;
  private lazyBootCleanup: (() => void) | null = null;
  private booted = false;
  private activeId: string | null = null;
  private activeNode: HTMLDivElement | null = null;
  private reqSeq = 0;

  constructor() {
    super();
    this.root = this.attachShadow({ mode: "open" });
    applyShadowStyles(this.root, SHADOW_CSS, this.getAttribute("nonce"));

    const wrap = document.createElement("div");
    wrap.className = "wrap";

    const head = document.createElement("div");
    head.className = "head";
    this.modelEl = document.createElement("span");
    this.modelEl.className = "model-badge";
    this.statusEl = document.createElement("span");
    this.statusEl.className = "status";
    this.statusEl.textContent = "Ready";
    head.append(this.modelEl, this.statusEl);

    this.logEl = document.createElement("div");
    this.logEl.className = "log";
    this.logEl.setAttribute("role", "log");
    this.logEl.setAttribute("aria-live", "polite");

    const form = document.createElement("form");
    form.className = "form";
    this.inputEl = document.createElement("input");
    this.inputEl.className = "input";
    this.inputEl.type = "text";
    this.inputEl.maxLength = EMBED_MAX_PROMPT_CHARS;
    this.inputEl.placeholder = "Ask anything...";
    this.inputEl.setAttribute("aria-label", "Chat prompt");

    this.sendBtn = document.createElement("button");
    this.sendBtn.className = "btn";
    this.sendBtn.type = "submit";
    this.sendBtn.textContent = "Send";
    form.append(this.inputEl, this.sendBtn);

    this.frameEl = document.createElement("iframe");
    this.frameEl.className = "frame";
    this.frameEl.setAttribute("title", "pyodide-llm inference runtime");
    this.frameEl.setAttribute("sandbox", "allow-scripts allow-same-origin");
    this.frameEl.setAttribute("referrerpolicy", "no-referrer");

    wrap.append(head, this.logEl, form, this.frameEl);
    this.root.append(wrap);

    form.addEventListener("submit", (ev) => {
      ev.preventDefault();
      if (this.activeId) {
        this.abort();
        return;
      }
      const text = this.inputEl.value.trim();
      if (!text) return;
      this.inputEl.value = "";
      this.sendPrompt(text);
    });
  }

  connectedCallback(): void {
    this.syncUI();
    this.scheduleMount();
  }

  disconnectedCallback(): void {
    this.teardownLazyObserver();
    this.teardownBridge();
  }

  attributeChangedCallback(name: string): void {
    this.syncUI();
    if (!this.isConnected) return;
    if (name === "src" || name === "allowed-origins") {
      if (this.booted || !isLazyBootEnabled(this)) {
        this.booted = true;
        this.mountBridge();
      }
    } else if (name === "lazy" || name === "boot") {
      if (!this.booted && !isLazyBootEnabled(this)) {
        this.scheduleMount();
      }
    } else if (this.bridge) {
      this.bridge.sendConfig(this.currentConfig());
    }
  }

  private currentConfig() {
    const rawModel = this.getAttribute("model") ?? "tiny-lm";
    const model = rawModel.slice(0, EMBED_MAX_MODEL_CHARS);
    const rawSystemPrompt = this.getAttribute("system-prompt");
    const systemPrompt = rawSystemPrompt ? rawSystemPrompt.slice(0, EMBED_MAX_SYSTEM_PROMPT_CHARS) : undefined;
    const theme = parseTheme(this.getAttribute("theme"));
    const maxTokens = parseMaxTokens(this.getAttribute("max-tokens"));
    return {
      model,
      ...(systemPrompt ? { system_prompt: systemPrompt } : {}),
      theme,
      ...(maxTokens ? { max_tokens: maxTokens } : {}),
    };
  }

  private syncUI(): void {
    const cfg = this.currentConfig();
    this.modelEl.textContent = cfg.model;
    this.root.host.setAttribute("data-theme", cfg.theme);
  }

  private teardownLazyObserver(): void {
    if (this.lazyBootCleanup) {
      this.lazyBootCleanup();
      this.lazyBootCleanup = null;
    }
  }

  private scheduleMount(): void {
    this.teardownLazyObserver();
    if (this.booted || !isLazyBootEnabled(this)) {
      this.booted = true;
      this.mountBridge();
      return;
    }
    this.statusEl.textContent = "Waiting for viewport";
    this.lazyBootCleanup = observeLazyBoot(this, () => {
      this.lazyBootCleanup = null;
      this.booted = true;
      this.mountBridge();
    });
  }

  private teardownBridge(): void {
    if (this.messageListener) {
      window.removeEventListener("message", this.messageListener);
      this.messageListener = null;
    }
    this.bridge = null;
  }

  private mountBridge(): void {
    this.teardownBridge();
    const src = this.getAttribute("src");
    if (!src) return;
    const validatedSrc = validateEmbedSrc(src);
    if (!validatedSrc.ok) {
      this.statusEl.textContent = "Invalid src origin";
      this.dispatchEvent(new CustomEvent("bridge-rejected", { detail: { reason: validatedSrc.reason, origin: "" } }));
      return;
    }
    const targetOrigin = validatedSrc.origin;
    if (this.frameEl.src !== validatedSrc.href) {
      this.frameEl.src = validatedSrc.href;
    }
    const allowedOrigins = parseAllowedOrigins(this.getAttribute("allowed-origins"), targetOrigin);

    const attach = () => {
      const win = this.frameEl.contentWindow;
      if (!win) return;
      this.teardownBridge();
      this.bridge = createHostBridge(
        win,
        targetOrigin,
        {
          onReady: () => {
            this.statusEl.textContent = "Connected";
            this.bridge?.sendConfig(this.currentConfig());
          },
          onToken: (id, text) => {
            if (id !== this.activeId || !this.activeNode) return;
            this.activeNode.textContent = `${this.activeNode.textContent ?? ""}${text}`;
          },
          onDone: (id, text) => {
            if (id !== this.activeId) return;
            if (this.activeNode && text) this.activeNode.textContent = text;
            this.finishRun("Ready");
          },
          onAborted: (id) => {
            if (id !== this.activeId) return;
            this.finishRun("Stopped");
          },
          onError: (_code, message) => {
            this.appendBubble("error", message);
            this.finishRun("Error");
          },
          onRejected: (reason, origin) => {
            this.dispatchEvent(new CustomEvent("bridge-rejected", { detail: { reason, origin } }));
          },
        },
        allowedOrigins,
      );
      this.messageListener = (ev: MessageEvent) => {
        this.bridge?.handleEvent({ origin: ev.origin, data: ev.data, source: ev.source });
      };
      window.addEventListener("message", this.messageListener);
    };

    this.frameEl.onload = attach;
    if (this.frameEl.contentWindow) attach();
  }

  private appendBubble(role: "user" | "assistant" | "error", text: string): HTMLDivElement {
    const div = document.createElement("div");
    div.className = `msg ${role}`;
    div.textContent = text;
    this.logEl.appendChild(div);
    this.logEl.scrollTop = this.logEl.scrollHeight;
    return div;
  }

  private finishRun(status: string): void {
    this.activeId = null;
    this.activeNode = null;
    this.statusEl.textContent = status;
    this.sendBtn.textContent = "Send";
    this.sendBtn.classList.remove("stop");
  }

  sendPrompt(prompt: string): string {
    const safePrompt = prompt.slice(0, EMBED_MAX_PROMPT_CHARS);
    this.appendBubble("user", safePrompt);
    const id = `req-${++this.reqSeq}`;
    this.activeId = id;
    this.activeNode = this.appendBubble("assistant", "");
    this.statusEl.textContent = "Generating...";
    this.sendBtn.textContent = "Stop";
    this.sendBtn.classList.add("stop");

    if (this.bridge) {
      const cfg = this.currentConfig();
      this.bridge.sendPrompt(id, safePrompt, {
        model: cfg.model,
        system_prompt: cfg.system_prompt,
        max_tokens: cfg.max_tokens,
      });
    } else {
      this.statusEl.textContent = "No runtime src configured";
      this.finishRun("Ready");
    }
    return id;
  }

  abort(): void {
    if (!this.activeId) return;
    const id = this.activeId;
    if (this.bridge) {
      this.bridge.sendAbort(id);
    } else {
      this.finishRun("Stopped");
    }
  }
}

export function registerPyodideLlmChat(): void {
  if (typeof customElements !== "undefined" && !customElements.get("pyodide-llm-chat")) {
    customElements.define("pyodide-llm-chat", PyodideLlmChatElement);
  }
}

registerPyodideLlmChat();
