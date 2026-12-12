/**
 * Global keyboard shortcuts, accessible shortcut help modal with focus trap,
 * settings trigger, and focus restoration (T927.2, T1474).
 */

import { type MessageKey, onLocaleChange, t } from "./i18n.ts";

export interface ShortcutEntry {
  keys: string;
  labelKey: MessageKey;
}

export const SHORTCUTS: readonly ShortcutEntry[] = [
  { keys: "Ctrl+Enter / Cmd+Enter", labelKey: "shortcuts.send" },
  { keys: "Esc", labelKey: "shortcuts.stop" },
  { keys: "/", labelKey: "shortcuts.searchModel" },
  { keys: "Alt+N", labelKey: "shortcuts.newChat" },
  { keys: "Alt+H", labelKey: "shortcuts.toggleHistory" },
  { keys: "Alt+E", labelKey: "shortcuts.editLast" },
  { keys: "?", labelKey: "shortcuts.help" },
];

export function shouldIgnorePlainKey(target: EventTarget | null): boolean {
  if (typeof HTMLElement === "undefined" || !(target instanceof HTMLElement)) return false;
  const tag = target.tagName;
  if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return true;
  return target.isContentEditable;
}

/**
 * Trigger re-editing of the last user message: prefers the active branch-edit
 * button when available, otherwise copies the latest user turn text into `#prompt`.
 */
export function triggerEditLastMessage(doc: Document): boolean {
  const editBtn = doc.getElementById("branch-edit-btn");
  if (editBtn instanceof HTMLButtonElement && !editBtn.disabled && !editBtn.hidden) {
    editBtn.click();
    return true;
  }
  const prompt = doc.getElementById("prompt");
  if (!(prompt instanceof HTMLTextAreaElement) || prompt.disabled) return false;
  const userNodes = doc.querySelectorAll('#chat .msg.user, #chat [data-role="user"]');
  const lastUser = userNodes.length > 0 ? userNodes[userNodes.length - 1] : null;
  const text = lastUser?.textContent?.trim() ?? "";
  if (!text) return false;
  prompt.value = text;
  prompt.focus();
  prompt.dispatchEvent(new Event("input", { bubbles: true }));
  return true;
}

function getFocusable(container: HTMLElement): HTMLElement[] {
  const nodes = container.querySelectorAll(
    'button:not([disabled]), [href], input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])',
  );
  const out: HTMLElement[] = [];
  for (const node of Array.from(nodes)) {
    if (node instanceof HTMLElement && !node.hidden) {
      out.push(node);
    }
  }
  return out;
}

export function mountKeyboardShortcuts(): () => void {
  if (typeof document === "undefined") return () => {};
  const ac = new AbortController();
  const { signal } = ac;

  let modal = document.getElementById("shortcuts-modal");
  if (!(modal instanceof HTMLElement)) {
    modal = document.createElement("div");
    modal.id = "shortcuts-modal";
    modal.className = "shortcuts-modal";
    modal.setAttribute("role", "dialog");
    modal.setAttribute("aria-modal", "true");
    modal.setAttribute("aria-labelledby", "shortcuts-title");
    modal.hidden = true;
    document.body.appendChild(modal);
  }

  let previousFocus: HTMLElement | null = null;

  const renderModal = (): void => {
    if (!(modal instanceof HTMLElement)) return;
    modal.innerHTML = "";

    const card = document.createElement("div");
    card.className = "shortcuts-card";

    const header = document.createElement("div");
    header.className = "shortcuts-header";
    const title = document.createElement("h2");
    title.id = "shortcuts-title";
    title.textContent = t("shortcuts.title");
    const closeBtn = document.createElement("button");
    closeBtn.id = "shortcuts-close";
    closeBtn.type = "button";
    closeBtn.textContent = t("shortcuts.close");
    closeBtn.addEventListener("click", closeModal, { signal });
    header.appendChild(title);
    header.appendChild(closeBtn);
    card.appendChild(header);

    const list = document.createElement("dl");
    list.className = "shortcuts-list";
    for (const item of SHORTCUTS) {
      const dt = document.createElement("dt");
      const kbd = document.createElement("kbd");
      kbd.textContent = item.keys;
      dt.appendChild(kbd);
      const dd = document.createElement("dd");
      dd.textContent = t(item.labelKey);
      list.appendChild(dt);
      list.appendChild(dd);
    }
    card.appendChild(list);
    modal.appendChild(card);
  };

  const openModal = (): void => {
    if (!(modal instanceof HTMLElement) || !modal.hidden) return;
    previousFocus = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    renderModal();
    modal.hidden = false;
    const closeBtn = document.getElementById("shortcuts-close");
    if (closeBtn instanceof HTMLElement) {
      closeBtn.focus();
    }
  };

  const closeModal = (): void => {
    if (!(modal instanceof HTMLElement) || modal.hidden) return;
    modal.hidden = true;
    if (previousFocus) {
      previousFocus.focus();
      previousFocus = null;
    }
  };

  const settingsEl = document.getElementById("settings");
  let settingsTrigger = document.getElementById("shortcuts-open");
  if (settingsEl && !(settingsTrigger instanceof HTMLButtonElement)) {
    const btn = document.createElement("button");
    btn.id = "shortcuts-open";
    btn.type = "button";
    btn.className = "shortcuts-open-btn";
    btn.textContent = t("shortcuts.openFromSettings");
    const resetBtn = document.getElementById("settings-reset");
    if (resetBtn?.parentElement === settingsEl) {
      resetBtn.insertAdjacentElement("afterend", btn);
    } else {
      settingsEl.appendChild(btn);
    }
    settingsTrigger = btn;
  }
  if (settingsTrigger instanceof HTMLButtonElement) {
    settingsTrigger.addEventListener("click", openModal, { signal });
  }

  modal.addEventListener(
    "click",
    (ev) => {
      if (ev.target === modal) closeModal();
    },
    { signal },
  );

  onLocaleChange(() => {
    if (settingsTrigger instanceof HTMLButtonElement) {
      settingsTrigger.textContent = t("shortcuts.openFromSettings");
    }
    if (modal instanceof HTMLElement && !modal.hidden) {
      renderModal();
    }
  });

  document.addEventListener(
    "keydown",
    (ev) => {
      // Modal focus trap & Escape close
      if (modal instanceof HTMLElement && !modal.hidden) {
        if (ev.key === "Escape") {
          ev.preventDefault();
          closeModal();
          return;
        }
        if (ev.key === "Tab") {
          const focusable = getFocusable(modal);
          if (focusable.length === 0) return;
          const first = focusable[0];
          const last = focusable[focusable.length - 1];
          if (ev.shiftKey && document.activeElement === first && last) {
            ev.preventDefault();
            last.focus();
          } else if (!ev.shiftKey && document.activeElement === last && first) {
            ev.preventDefault();
            first.focus();
          }
        }
        return;
      }

      if (ev.key === "Escape") {
        const stopBtn = document.getElementById("stop") ?? document.getElementById("run");
        if (stopBtn instanceof HTMLButtonElement && !stopBtn.disabled && !stopBtn.hidden) {
          ev.preventDefault();
          stopBtn.click();
        }
        return;
      }

      if ((ev.ctrlKey || ev.metaKey) && ev.key === "Enter") {
        const sendBtn = document.getElementById("send") ?? document.getElementById("run");
        if (sendBtn instanceof HTMLButtonElement && !sendBtn.disabled) {
          ev.preventDefault();
          sendBtn.click();
        }
        return;
      }

      if (ev.altKey && ev.key.toLowerCase() === "n") {
        const clearBtn = document.getElementById("clear");
        if (clearBtn instanceof HTMLButtonElement && !clearBtn.disabled) {
          ev.preventDefault();
          clearBtn.click();
        }
        return;
      }

      if (ev.altKey && ev.key.toLowerCase() === "h") {
        const historyBtn = document.getElementById("history-toggle");
        if (historyBtn instanceof HTMLButtonElement && !historyBtn.disabled) {
          ev.preventDefault();
          historyBtn.click();
        }
        return;
      }

      if (ev.altKey && ev.key.toLowerCase() === "e") {
        if (triggerEditLastMessage(document)) {
          ev.preventDefault();
        }
        return;
      }

      if (shouldIgnorePlainKey(ev.target)) return;

      if (ev.key === "?") {
        ev.preventDefault();
        openModal();
        return;
      }

      if (ev.key === "/") {
        const pickerBtn = document.querySelector<HTMLElement>('[aria-haspopup="dialog"]');
        const modelSelect = document.getElementById("model");
        if (pickerBtn) {
          ev.preventDefault();
          pickerBtn.click();
        } else if (modelSelect instanceof HTMLElement) {
          ev.preventDefault();
          modelSelect.focus();
        }
      }
    },
    { signal },
  );
  return () => ac.abort();
}
