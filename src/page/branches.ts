/**
 * Conversation message edit/regenerate branching (< 1/2 >) and
 * system prompt template manager (T949.2).
 */

import { hasActiveTextSelection, shouldSuppressTouchGesture } from "./mobile-ui.ts";

export interface SystemPromptTemplate {
  id: string;
  name: string;
  prompt: string;
}

export interface BranchNode {
  id: string;
  parentId: string | null;
  role: "user" | "assistant" | "system";
  content: string;
  childrenIds: string[];
}

export const TEMPLATES_STORAGE_KEY = "pyodide-llm:system-templates:v1";

export const DEFAULT_SYSTEM_TEMPLATES: readonly SystemPromptTemplate[] = [
  {
    id: "builtin-translate",
    name: "Translation (JA <-> EN)",
    prompt: "Translate accurately between Japanese and English while preserving tone and technical terms.",
  },
  {
    id: "builtin-summarize",
    name: "Concise Summary",
    prompt: "Summarize the provided text into clear, concise bullet points with key takeaways.",
  },
  {
    id: "builtin-review",
    name: "Code Review",
    prompt: "Review the code for correctness, edge cases, security, and performance concisely.",
  },
];

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

export function loadSystemTemplates(): SystemPromptTemplate[] {
  const custom: SystemPromptTemplate[] = [];
  try {
    const raw = localStorage.getItem(TEMPLATES_STORAGE_KEY);
    if (raw) {
      const parsed: unknown = JSON.parse(raw);
      if (Array.isArray(parsed)) {
        for (const item of parsed) {
          if (
            isRecord(item) &&
            typeof item.id === "string" &&
            typeof item.name === "string" &&
            typeof item.prompt === "string" &&
            item.name.trim()
          ) {
            custom.push({ id: item.id, name: item.name, prompt: item.prompt });
          }
        }
      }
    }
  } catch (error) {
    console.warn(`branches: storage unavailable (${String(error)})`);
  }
  return [...DEFAULT_SYSTEM_TEMPLATES, ...custom];
}

export function saveCustomTemplate(name: string, prompt: string): SystemPromptTemplate[] {
  const cleanName = name.trim();
  if (!cleanName) {
    throw new Error("Template name must not be empty");
  }
  const custom = loadSystemTemplates().filter((t) => !t.id.startsWith("builtin-") && t.name !== cleanName);
  const created: SystemPromptTemplate = {
    id: `custom-${Date.now()}`,
    name: cleanName,
    prompt,
  };
  const nextCustom = [created, ...custom];
  try {
    localStorage.setItem(TEMPLATES_STORAGE_KEY, JSON.stringify(nextCustom));
  } catch (error) {
    console.warn(`branches: storage unavailable (${String(error)})`);
  }
  return [...DEFAULT_SYSTEM_TEMPLATES, ...nextCustom];
}

export function deleteCustomTemplate(id: string): SystemPromptTemplate[] {
  const custom = loadSystemTemplates().filter((t) => !t.id.startsWith("builtin-") && t.id !== id);
  try {
    localStorage.setItem(TEMPLATES_STORAGE_KEY, JSON.stringify(custom));
  } catch (error) {
    console.warn(`branches: storage unavailable (${String(error)})`);
  }
  return [...DEFAULT_SYSTEM_TEMPLATES, ...custom];
}

export class BranchSession {
  readonly nodes = new Map<string, BranchNode>();
  readonly rootIds: string[] = [];
  readonly activeChildByParent = new Map<string | null, string>();
  activeLeafId: string | null = null;
  private seq = 0;

  addMessage(parentId: string | null, role: "user" | "assistant" | "system", content: string): BranchNode {
    this.seq += 1;
    const id = `n${this.seq}`;
    const node: BranchNode = { id, parentId, role, content, childrenIds: [] };
    this.nodes.set(id, node);
    if (parentId === null) {
      this.rootIds.push(id);
    } else {
      this.nodes.get(parentId)?.childrenIds.push(id);
    }
    this.activeChildByParent.set(parentId, id);
    this.activeLeafId = id;
    return node;
  }

  editOrRegenerate(targetId: string, newContent: string): BranchNode {
    const target = this.nodes.get(targetId);
    if (!target) {
      throw new Error(`Unknown branch node: ${targetId}`);
    }
    return this.addMessage(target.parentId, target.role, newContent);
  }

  getSiblingInfo(nodeId: string): { index: number; total: number } {
    const node = this.nodes.get(nodeId);
    if (!node) return { index: 0, total: 0 };
    const siblings = node.parentId === null ? this.rootIds : (this.nodes.get(node.parentId)?.childrenIds ?? []);
    const idx = siblings.indexOf(nodeId);
    return { index: idx + 1, total: siblings.length };
  }

  switchSibling(nodeId: string, delta: number): BranchNode | null {
    const node = this.nodes.get(nodeId);
    if (!node) return null;
    const siblings = node.parentId === null ? this.rootIds : (this.nodes.get(node.parentId)?.childrenIds ?? []);
    if (siblings.length === 0) return null;
    const curIdx = siblings.indexOf(nodeId);
    const nextIdx = (curIdx + delta + siblings.length) % siblings.length;
    const chosenId = siblings[nextIdx];
    if (!chosenId) return null;
    this.activeChildByParent.set(node.parentId, chosenId);
    let leaf = chosenId;
    while (true) {
      const curNode = this.nodes.get(leaf);
      if (!curNode || curNode.childrenIds.length === 0) break;
      const child = this.activeChildByParent.get(leaf) ?? curNode.childrenIds[curNode.childrenIds.length - 1];
      if (!child) break;
      leaf = child;
    }
    this.activeLeafId = leaf;
    return this.nodes.get(chosenId) ?? null;
  }

  getActivePath(): BranchNode[] {
    const path: BranchNode[] = [];
    let curId = this.activeLeafId;
    while (curId !== null) {
      const node = this.nodes.get(curId);
      if (!node) break;
      path.push(node);
      curId = node.parentId;
    }
    path.reverse();
    return path;
  }
}

export function mountBranchesAndTemplatesUI(): void {
  const tplSelect = document.getElementById("template-select");
  const tplName = document.getElementById("template-name");
  const tplSave = document.getElementById("template-save");
  const tplDelete = document.getElementById("template-delete");
  const systemInput = document.getElementById("system");

  if (
    tplSelect instanceof HTMLSelectElement &&
    tplName instanceof HTMLInputElement &&
    tplSave instanceof HTMLButtonElement &&
    tplDelete instanceof HTMLButtonElement
  ) {
    const refreshTemplates = (list: SystemPromptTemplate[]): void => {
      tplSelect.innerHTML = "";
      const placeholder = document.createElement("option");
      placeholder.value = "";
      placeholder.textContent = "System prompt templates...";
      tplSelect.appendChild(placeholder);
      for (const item of list) {
        const opt = document.createElement("option");
        opt.value = item.id;
        opt.textContent = item.name;
        tplSelect.appendChild(opt);
      }
    };

    refreshTemplates(loadSystemTemplates());

    tplSelect.addEventListener("change", () => {
      const selected = loadSystemTemplates().find((item) => item.id === tplSelect.value);
      if (!selected) {
        tplDelete.disabled = true;
        return;
      }
      tplDelete.disabled = selected.id.startsWith("builtin-");
      if (systemInput instanceof HTMLTextAreaElement) {
        systemInput.value = selected.prompt;
        systemInput.dispatchEvent(new Event("input", { bubbles: true }));
      }
    });

    tplSave.addEventListener("click", () => {
      const promptText = systemInput instanceof HTMLTextAreaElement ? systemInput.value : "";
      const nameText = tplName.value.trim();
      if (!nameText) return;
      const next = saveCustomTemplate(nameText, promptText);
      refreshTemplates(next);
      const created = next.find((item) => item.name === nameText);
      if (created) {
        tplSelect.value = created.id;
        tplDelete.disabled = false;
      }
      tplName.value = "";
    });

    tplDelete.addEventListener("click", () => {
      const id = tplSelect.value;
      if (!id || id.startsWith("builtin-")) return;
      const next = deleteCustomTemplate(id);
      refreshTemplates(next);
      tplDelete.disabled = true;
    });
  }

  const branchSession = new BranchSession();
  const branchBar = document.getElementById("branch-bar");
  const editBtn = document.getElementById("branch-edit-btn");
  const regenBtn = document.getElementById("branch-regen-btn");
  const prevBtn = document.getElementById("branch-prev-btn");
  const nextBtn = document.getElementById("branch-next-btn");
  const counterEl = document.getElementById("branch-counter");
  const promptEl = document.getElementById("prompt");
  const chatEl = document.getElementById("chat");

  if (
    !(editBtn instanceof HTMLButtonElement) ||
    !(regenBtn instanceof HTMLButtonElement) ||
    !(prevBtn instanceof HTMLButtonElement) ||
    !(nextBtn instanceof HTMLButtonElement) ||
    !counterEl
  ) {
    return;
  }

  const syncBranchBar = (): void => {
    const leafId = branchSession.activeLeafId;
    const hasModelMsg = Boolean(chatEl?.querySelector(".message.model"));
    if (!leafId) {
      counterEl.textContent = "1 / 1";
      prevBtn.disabled = true;
      nextBtn.disabled = true;
      if (branchBar) {
        branchBar.dataset.hasResponse = hasModelMsg ? "true" : "false";
        branchBar.dataset.multiBranch = "false";
      }
      return;
    }
    const { index, total } = branchSession.getSiblingInfo(leafId);
    counterEl.textContent = `${index} / ${total}`;
    prevBtn.disabled = total <= 1;
    nextBtn.disabled = total <= 1;
    if (branchBar) {
      branchBar.dataset.hasResponse = "true";
      branchBar.dataset.multiBranch = total > 1 ? "true" : "false";
    }
  };

  syncBranchBar();
  if (chatEl && typeof MutationObserver === "function") {
    const chatObserver = new MutationObserver(() => {
      syncBranchBar();
    });
    chatObserver.observe(chatEl, { childList: true });
  }

  editBtn.addEventListener("click", () => {
    const text = promptEl instanceof HTMLTextAreaElement && promptEl.value.trim() ? promptEl.value.trim() : "Edited prompt";
    if (!branchSession.activeLeafId) {
      branchSession.addMessage(null, "user", text);
    }
    const targetId = branchSession.activeLeafId;
    if (targetId) {
      branchSession.editOrRegenerate(targetId, text);
      syncBranchBar();
    }
  });

  regenBtn.addEventListener("click", () => {
    if (!branchSession.activeLeafId) {
      branchSession.addMessage(null, "assistant", "Response v1");
    }
    const targetId = branchSession.activeLeafId;
    if (targetId) {
      const info = branchSession.getSiblingInfo(targetId);
      branchSession.editOrRegenerate(targetId, `Response v${info.total + 1}`);
      syncBranchBar();
    }
  });

  prevBtn.addEventListener("click", () => {
    if (!branchSession.activeLeafId) return;
    branchSession.switchSibling(branchSession.activeLeafId, -1);
    syncBranchBar();
  });

  nextBtn.addEventListener("click", () => {
    if (!branchSession.activeLeafId) return;
    branchSession.switchSibling(branchSession.activeLeafId, 1);
    syncBranchBar();
  });

  // T996: Horizontal swipe gesture on #branch-bar to switch sibling branches on touch screens
  if (branchBar) {
    let swipeStartX = 0;
    let swipeStartY = 0;
    branchBar.addEventListener("touchstart", (ev) => {
      if (shouldSuppressTouchGesture({ hasSelection: hasActiveTextSelection(), isMultiTouch: ev.touches.length !== 1 })) return;
      const touch = ev.touches[0];
      if (!touch) return;
      swipeStartX = touch.clientX;
      swipeStartY = touch.clientY;
    }, { passive: true });
    branchBar.addEventListener("touchend", (ev) => {
      if (shouldSuppressTouchGesture({ hasSelection: hasActiveTextSelection() })) return;
      const touch = ev.changedTouches[0];
      if (!touch || !branchSession.activeLeafId) return;
      const dir = detectBranchSwipeDirection(touch.clientX - swipeStartX, touch.clientY - swipeStartY);
      if (dir !== 0) {
        branchSession.switchSibling(branchSession.activeLeafId, dir);
        syncBranchBar();
      }
    }, { passive: true });
  }
}

/**
 * T996: Classify horizontal swipe across `#branch-bar` into previous (-1), next (+1), or none (0).
 */
export function detectBranchSwipeDirection(dx: number, dy: number, thresholdPx = 40): -1 | 0 | 1 {
  if (Math.abs(dx) < thresholdPx) return 0;
  if (Math.abs(dx) <= Math.abs(dy) * 1.5) return 0;
  return dx > 0 ? -1 : 1;
}
