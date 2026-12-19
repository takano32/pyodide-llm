import { describe, expect, it } from "vitest";
import {
  formatRagByteSize,
  formatRagDocSummary,
  handleRagDocListKeydown,
  LocalRagStore,
  localRagStore,
  mountRagPanelUI,
  type RagDocumentSummary,
  renderRagDocChips,
} from "../../src/page/rag-panel.ts";

describe("T2830: RAG attached document list keyboard a11y, bulk clear, and total size summary", () => {
  it("formats byte sizes and aggregate doc/chunk/byte/token summaries accurately", () => {
    expect(formatRagByteSize(0)).toBe("0 B");
    expect(formatRagByteSize(-10)).toBe("0 B");
    expect(formatRagByteSize(Number.NaN)).toBe("0 B");
    expect(formatRagByteSize(512)).toBe("512 B");
    expect(formatRagByteSize(1536)).toBe("1.5 KB");
    expect(formatRagByteSize(2 * 1024 * 1024 + 256 * 1024)).toBe("2.3 MB");

    expect(formatRagDocSummary([])).toBe("");

    const single: RagDocumentSummary[] = [
      { docId: "doc_1", filename: "readme.md", chunkCount: 1, byteSize: 420, estimatedTokens: 105 },
    ];
    expect(formatRagDocSummary(single)).toBe("1 doc · 1 chunk · 420 B · ~105 tok");

    const multi: RagDocumentSummary[] = [
      { docId: "doc_1", filename: "a.md", chunkCount: 2, byteSize: 1024, estimatedTokens: 200 },
      { docId: "doc_2", filename: "b.txt", chunkCount: 3, byteSize: 2048, estimatedTokens: 300 },
    ];
    expect(formatRagDocSummary(multi)).toBe("2 docs · 5 chunks · 3.0 KB · ~500 tok");

    // Omitting byteSize/estimatedTokens still renders doc & chunk totals cleanly
    const minimal: RagDocumentSummary[] = [{ docId: "doc_3", filename: "c.txt", chunkCount: 2 }];
    expect(formatRagDocSummary(minimal)).toBe("1 doc · 2 chunks");
  });

  it("renders ARIA listitem roles, remove keyshortcuts, live summary, and bulk clear button", () => {
    const store = new LocalRagStore();
    const docA = store.addDocument('spec<"1">.md', "WebGPU kernel dispatch and memory layout. ".repeat(12));
    const docB = store.addDocument("notes.txt", "日本語のドキュメント要約テストです。".repeat(10));

    const stats = store.getTotalStats();
    expect(stats.docCount).toBe(2);
    expect(stats.totalBytes).toBe((docA.byteSize ?? 0) + (docB.byteSize ?? 0));
    expect(stats.totalBytes).toBeGreaterThan(500);

    const html = renderRagDocChips(store.listDocuments());
    expect(html).toContain('role="listitem"');
    expect(html).toContain('aria-label="Remove spec&lt;&quot;1&quot;&gt;.md"');
    expect(html).toContain('aria-keyshortcuts="Delete Backspace"');
    expect(html).toContain('role="status"');
    expect(html).toContain('aria-live="polite"');
    expect(html).toContain('aria-label="Attached documents summary"');
    expect(html).toContain("2 docs ·");
    expect(html).toContain(formatRagByteSize(stats.totalBytes));
    expect(html).toContain('data-rag-clear-all="1"');
    expect(html).toContain('aria-label="Clear all attached documents"');
    expect(html).toContain('title="Clear all 2 attached documents"');
    expect(html).not.toContain("<script>");

    // Bulk clear empties store and rendered markup
    expect(store.clearAll()).toBe(stats.chunkCount);
    expect(store.getTotalStats()).toEqual({
      docCount: 0,
      chunkCount: 0,
      estimatedTokens: 0,
      totalBytes: 0,
    });
    expect(renderRagDocChips(store.listDocuments())).toBe("");
  });

  it("handles Arrow, Home/End, and Delete/Backspace keyboard navigation deterministically", () => {
    // 2 doc remove buttons (indices 0, 1) + 1 Clear all button (index 2)
    expect(handleRagDocListKeydown("ArrowRight", 0, 3, true)).toEqual({
      handled: true,
      action: "focus",
      targetIndex: 1,
    });
    expect(handleRagDocListKeydown("ArrowDown", 2, 3, false)).toEqual({
      handled: true,
      action: "focus",
      targetIndex: 0,
    });
    expect(handleRagDocListKeydown("ArrowLeft", 0, 3, true)).toEqual({
      handled: true,
      action: "focus",
      targetIndex: 2,
    });
    expect(handleRagDocListKeydown("ArrowUp", 2, 3, false)).toEqual({
      handled: true,
      action: "focus",
      targetIndex: 1,
    });
    expect(handleRagDocListKeydown("Home", 2, 3, false)).toEqual({
      handled: true,
      action: "focus",
      targetIndex: 0,
    });
    expect(handleRagDocListKeydown("End", 0, 3, true)).toEqual({
      handled: true,
      action: "focus",
      targetIndex: 2,
    });

    // Delete/Backspace deletes only when focused on a document remove button
    expect(handleRagDocListKeydown("Delete", 1, 3, true)).toEqual({
      handled: true,
      action: "remove",
      targetIndex: 1,
    });
    expect(handleRagDocListKeydown("Backspace", 0, 3, true)).toEqual({
      handled: true,
      action: "remove",
      targetIndex: 0,
    });
    expect(handleRagDocListKeydown("Delete", 2, 3, false)).toEqual({
      handled: false,
      action: "none",
    });

    // Unhandled keys or invalid bounds are ignored safely
    expect(handleRagDocListKeydown("Enter", 0, 3, true)).toEqual({ handled: false, action: "none" });
    expect(handleRagDocListKeydown("ArrowRight", -1, 3, true)).toEqual({
      handled: false,
      action: "none",
    });
    expect(handleRagDocListKeydown("ArrowRight", 0, 0, true)).toEqual({
      handled: false,
      action: "none",
    });
  });

  it("mounts list ARIA attributes, keyboard Delete removal, and bulk Clear all focus behavior", () => {
    type Listener = (event: unknown) => void;

    class MockElement {
      tagName: string;
      className = "";
      title = "";
      textContent = "";
      type = "";
      attrs = new Map<string, string>();
      listeners = new Map<string, Listener[]>();
      children: MockElement[] = [];
      hidden = false;
      focused = false;
      value = "";

      constructor(tagName = "div") {
        this.tagName = tagName.toLowerCase();
      }

      get buttons(): MockButton[] {
        const out: MockButton[] = [];
        const walk = (el: MockElement): void => {
          if (el instanceof MockButton) out.push(el);
          for (const child of el.children) walk(child);
        };
        for (const child of this.children) walk(child);
        return out;
      }
      append(...nodes: MockElement[]): void {
        for (const n of nodes) this.children.push(n);
      }
      appendChild(node: MockElement): MockElement {
        this.children.push(node);
        return node;
      }
      replaceChildren(...nodes: MockElement[]): void {
        this.children = [...nodes];
      }
      setAttribute(name: string, value: string): void {
        this.attrs.set(name, value);
      }
      hasAttribute(name: string): boolean {
        return this.attrs.has(name);
      }
      getAttribute(name: string): string | null {
        return this.attrs.get(name) ?? null;
      }
      addEventListener(type: string, fn: Listener): void {
        const list = this.listeners.get(type) ?? [];
        list.push(fn);
        this.listeners.set(type, list);
      }
      dispatch(type: string, event: unknown): void {
        for (const fn of this.listeners.get(type) ?? []) {
          fn(event);
        }
      }
      querySelectorAll(): MockButton[] {
        return this.buttons;
      }
      focus(): void {
        this.focused = true;
      }
    }

    class MockButton extends MockElement {
      constructor(attrs: Record<string, string> = {}) {
        super("button");
        for (const [k, v] of Object.entries(attrs)) {
          this.attrs.set(k, v);
        }
      }
    }

    class MockInput extends MockElement {}

    const prevDocument = globalThis.document;
    const prevButton = globalThis.HTMLButtonElement;
    const prevInput = globalThis.HTMLInputElement;

    const fileInput = new MockInput();
    const progressEl = new MockElement();
    const listEl = new MockElement();
    const citationsEl = new MockElement();

    const byId = new Map<string, MockElement>([
      ["rag-file", fileInput],
      ["rag-progress", progressEl],
      ["rag-doc-list", listEl],
      ["rag-citations", citationsEl],
    ]);

    try {
      localRagStore.clearAll();
      localRagStore.addDocument("alpha.md", "Alpha document content for RAG test.", { byteSize: 512 });
      localRagStore.addDocument("beta.md", "Beta document content for RAG test.", { byteSize: 1024 });

      Object.defineProperty(globalThis, "HTMLButtonElement", { value: MockButton, configurable: true });
      Object.defineProperty(globalThis, "HTMLInputElement", { value: MockInput, configurable: true });
      Object.defineProperty(globalThis, "document", {
        value: {
          getElementById: (id: string) => byId.get(id) ?? null,
          createElement: (tag: string) => (tag.toLowerCase() === "button" ? new MockButton() : new MockElement(tag)),
        },
        configurable: true,
      });

      mountRagPanelUI();
      expect(listEl.getAttribute("role")).toBe("list");
      expect(listEl.getAttribute("aria-label")).toBe("Attached documents");

      // Populate initial list state by triggering remove buttons matching current docs
      const initialDocs = localRagStore.listDocuments();
      listEl.replaceChildren(
        ...initialDocs.map((d) => new MockButton({ "data-rag-remove": d.docId })),
        new MockButton({ "data-rag-clear-all": "1" }),
      );
      expect(listEl.buttons).toHaveLength(3);

      // Press Delete on first remove button -> removes alpha.md and focuses remaining button
      let prevented = false;
      listEl.dispatch("keydown", {
        key: "Delete",
        target: listEl.buttons[0],
        preventDefault: () => {
          prevented = true;
        },
      });
      expect(prevented).toBe(true);
      expect(localRagStore.listDocuments().map((d) => d.filename)).toEqual(["beta.md"]);
      expect(listEl.buttons).toHaveLength(2);
      expect(listEl.buttons[0]?.focused).toBe(true);

      // Click Clear all -> clears remaining doc and returns focus to fileInput
      listEl.dispatch("click", { target: listEl.buttons[1] });
      expect(localRagStore.listDocuments()).toEqual([]);
      expect(listEl.hidden).toBe(true);
      expect(listEl.children).toHaveLength(0);
      expect(fileInput.focused).toBe(true);
    } finally {
      localRagStore.clearAll();
      Object.defineProperty(globalThis, "document", { value: prevDocument, configurable: true });
      Object.defineProperty(globalThis, "HTMLButtonElement", { value: prevButton, configurable: true });
      Object.defineProperty(globalThis, "HTMLInputElement", { value: prevInput, configurable: true });
    }
  });
});
