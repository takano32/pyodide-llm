// src/page/components/HistoryDrawer.tsx (T915.1.3, T915.1.4, T915.2.3):
// Responsive sidebar/mobile drawer for multi-thread history switching, keyword search,
// thread create/rename/delete, and JSON / Markdown export & import.
import { render } from "preact";
import { useEffect, useRef, useState } from "preact/hooks";
import { told } from "../../runtime/failure.ts";
import { chat } from "../dom.ts";
import { message } from "../draw.ts";
import { historyStore, type PersistedThread } from "../history.ts";
import { model } from "../model.ts";
import { isGenerating } from "../store.ts";
import { shouldSwipeDismiss } from "../mobile-ui.ts";

/** Replace rendered chat bubbles with the given thread's persisted messages. */
export function renderThreadToChat(thread: PersistedThread | undefined): void {
  for (const el of [...chat.querySelectorAll(".message")]) {
    el.remove();
  }
  if (!thread || thread.messages.length === 0) return;
  for (const msg of thread.messages) {
    const kind = msg.role === "assistant" ? "model" : msg.role;
    message(kind, msg.content);
  }
}

function triggerDownload(filename: string, content: string, mime: string): void {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function HistoryDrawer(props: { readonly initialOpen?: boolean } = {}) {
  const [open, setOpen] = useState(Boolean(props.initialOpen));
  const [query, setQuery] = useState("");
  const [editingId, setEditingId] = useState<string | null>(null);
  const [editTitle, setEditTitle] = useState("");
  const [notice, setNotice] = useState<string>("");
  const fileInputRef = useRef<HTMLInputElement>(null);
  const swipeStart = useRef<{ x: number; y: number } | null>(null);
  const toggleRef = useRef<HTMLButtonElement | null>(null);
  const closeDrawer = () => {
    setOpen(false);
    toggleRef.current?.focus();
  };

  useEffect(() => {
    document.body.classList.toggle("drawer-scroll-lock", open);
    return () => {
      document.body.classList.remove("drawer-scroll-lock");
    };
  }, [open]);

  const threads = historyStore.search(query);
  const activeId = historyStore.activeThreadId.value;
  const busy = isGenerating.value;

  useEffect(() => {
    void historyStore.init().then(() => {
      const current = historyStore.activeThread();
      if (current && current.messages.length > 0 && chat.querySelectorAll(".message").length === 0) {
        renderThreadToChat(current);
      }
    });
  }, []);

  const handleNewThread = async () => {
    if (busy) return;
    const created = await historyStore.createThread(undefined, model.id);
    renderThreadToChat(created);
    setNotice("");
  };

  const handleSelectThread = async (id: string) => {
    if (busy) return;
    const selected = await historyStore.selectThread(id);
    renderThreadToChat(selected);
    setOpen(false);
  };

  const startRename = (thread: PersistedThread) => {
    setEditingId(thread.id);
    setEditTitle(thread.title);
  };

  const commitRename = async (id: string) => {
    if (editTitle.trim()) {
      await historyStore.renameThread(id, editTitle);
    }
    setEditingId(null);
  };

  const handleDelete = async (id: string) => {
    if (busy) return;
    await historyStore.deleteThread(id);
    renderThreadToChat(historyStore.activeThread());
  };

  const handleExportJson = () => {
    const json = historyStore.exportJson();
    triggerDownload("pyodide-llm-history.json", json, "application/json;charset=utf-8");
    setNotice("JSON を書き出しました");
  };

  const handleExportMarkdown = () => {
    const active = historyStore.activeThread();
    const md = historyStore.exportMarkdown(active?.id);
    const slug = (active?.title || "conversation").replace(/[^\w\u3040-\u30ff\u4e00-\u9fff-]+/g, "-").slice(0, 40);
    triggerDownload(`${slug || "conversation"}.md`, md, "text/markdown;charset=utf-8");
    setNotice("Markdown を書き出しました");
  };

  const handleImportFile = async (event: Event) => {
    const input = event.currentTarget;
    if (!(input instanceof HTMLInputElement) || !input.files?.[0]) return;
    const file = input.files[0];
    input.value = "";
    try {
      const raw = await file.text();
      const bundle = await historyStore.importJson(raw);
      renderThreadToChat(historyStore.activeThread());
      setNotice(`${bundle.threads.length} 件のスレッドを読み込みました`);
    } catch (error) {
      setNotice(`読込エラー: ${told(error)}`);
    }
  };

  return (
    <>
      <button
        ref={toggleRef}
        id="history-toggle"
        type="button"
        class="history-toggle"
        aria-expanded={open}
        aria-controls="history-drawer"
        onClick={() => setOpen((v) => !v)}
      >
        履歴 ({historyStore.threads.value.length})
      </button>

      {open && (
        <aside
          id="history-drawer"
          class="history-drawer"
          aria-label="会話履歴"
          onKeyDown={(e) => { if (e.key === "Escape") { e.preventDefault(); closeDrawer(); } }}
          onTouchStart={(e) => {
            if (e.touches.length === 1 && e.touches[0]) {
              swipeStart.current = { x: e.touches[0].clientX, y: e.touches[0].clientY };
            } else {
              swipeStart.current = null;
            }
          }}
          onTouchEnd={(e) => {
            const start = swipeStart.current;
            swipeStart.current = null;
            const touch = e.changedTouches[0];
            if (start && touch && shouldSwipeDismiss(touch.clientX - start.x, touch.clientY - start.y, "right")) {
              setOpen(false);
            }
          }}
        >
          <div class="history-drawer-head">
            <h2>会話履歴</h2>
            <button
              id="history-new"
              type="button"
              class="history-btn"
              disabled={busy}
              onClick={handleNewThread}
            >
              + 新規会話
            </button>
            <button
              type="button"
              class="history-close"
              aria-label="閉じる"
              onClick={closeDrawer}
            >
              ✕
            </button>
          </div>

          <input
            id="history-search"
            type="search"
            class="history-search"
            placeholder="スレッド・本文を検索…"
            value={query}
            onInput={(e) => {
              if (e.currentTarget instanceof HTMLInputElement) setQuery(e.currentTarget.value);
            }}
          />

          <ul id="history-list" class="history-list">
            {threads.map((thread) => (
              <li
                key={thread.id}
                class={thread.id === activeId ? "history-item active" : "history-item"}
                data-thread-id={thread.id}
              >
                {editingId === thread.id ? (
                  <form
                    class="history-rename-form"
                    onSubmit={(e) => {
                      e.preventDefault();
                      void commitRename(thread.id);
                    }}
                  >
                    <input
                      type="text"
                      class="history-rename-input"
                      value={editTitle}
                      onInput={(e) => {
                        if (e.currentTarget instanceof HTMLInputElement) setEditTitle(e.currentTarget.value);
                      }}
                    />
                    <button type="submit" class="history-icon-btn" aria-label="保存">✓</button>
                  </form>
                ) : (
                  <>
                    <button
                      type="button"
                      class="history-item-title"
                      disabled={busy}
                      onClick={() => void handleSelectThread(thread.id)}
                    >
                      <span>{thread.title}</span>
                      <small>{thread.messages.length} 件</small>
                    </button>
                    <button
                      type="button"
                      class="history-icon-btn"
                      aria-label="タイトル変更"
                      onClick={() => startRename(thread)}
                    >
                      ✎
                    </button>
                    <button
                      type="button"
                      class="history-icon-btn"
                      aria-label="削除"
                      disabled={busy}
                      onClick={() => void handleDelete(thread.id)}
                    >
                      ✕
                    </button>
                  </>
                )}
              </li>
            ))}
          </ul>

          <div class="history-actions">
            <button id="history-export-json" type="button" class="history-btn" onClick={handleExportJson}>
              JSON 書出
            </button>
            <button id="history-export-md" type="button" class="history-btn" onClick={handleExportMarkdown}>
              Markdown 書出
            </button>
            <button
              id="history-import-json"
              type="button"
              class="history-btn"
              disabled={busy}
              onClick={() => fileInputRef.current?.click()}
            >
              JSON 読込
            </button>
            <input
              id="history-import-input"
              ref={fileInputRef}
              type="file"
              accept=".json,application/json"
              hidden
              onChange={(e) => void handleImportFile(e)}
            />
          </div>

          {notice && (
            <p id="history-import-status" class="history-notice" role="status" aria-live="polite">
              {notice}
            </p>
          )}
        </aside>
      )}
    </>
  );
}

export function mountHistoryDrawer(
  header: HTMLElement | null,
  options?: { readonly initialOpen?: boolean; readonly existingHost?: HTMLElement | null },
): void {
  if (!header) return;
  const host = options?.existingHost ?? document.createElement("div");
  host.className = "history-host";
  if (!host.parentElement) header.append(host);
  host.replaceChildren();
  render(<HistoryDrawer initialOpen={options?.initialOpen} />, host);
}
