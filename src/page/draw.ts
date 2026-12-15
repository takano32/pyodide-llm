// src/page/draw.ts (T355): what the page draws: the bubbles, the lines under an answer, the benchmark's table, the
// status line, the round button.
import { reportUrl } from "../benchmark/tables/constants.ts";
import type { Environment } from "../benchmark/tables/constants.ts";
import { chat, run, status, statusText } from "./dom.ts";
import { parameters } from "./address.ts";
import { benchmarking, gpuNote, gpuSaid, model, outdated, readyLine } from "./model.ts";
import { generating, undrawn } from "./answer.ts";
import { activeModelId, isGenerating, streamedTokens } from "./store.ts";
import { thoughtLine, thoughtOf } from "./thought.ts";
import { markdownBroke } from "./markdown.ts";
import type { Markdown } from "./markdown.ts";
const BLOCK_MATH_RE = /\$\$([\s\S]+?)\$\$/;
const INLINE_MATH_RE = /(^|[^\\$])\$([^\n$]+?)\$(?!\$)/;
const FENCED_CODE_RE = /```[a-zA-Z0-9_+-]*\n[\s\S]+?```/;
const needsMarkdownEnhancement = (text: string) => BLOCK_MATH_RE.test(text) || INLINE_MATH_RE.test(text) || FENCED_CODE_RE.test(text);
import { fixSeed } from "./settings.ts";
import { readyStatus } from "./lines.ts";
import type { BenchRow } from "../runtime/contracts/messages.ts";
import type { RecoveryAction, RecoveryActionKind } from "./recovery.ts";
import { told } from "../runtime/failure.ts";
import { t } from "./i18n.ts";
import { hasActiveTextSelection, isNearChatBottom, syncScrollToBottomButton } from "./mobile-ui.ts";

// The round button is the only control: an arrow that sends, a square that stops the run that is going on.
const RUN_ICON = "M3 20.5 21 12 3 3.5v6.6L15 12 3 13.9z", STOP_ICON = "M7 7h10v10H7z";
export function showRun() {
  const current = generating;
  const wasGenerating = isGenerating.value;
  isGenerating.value = current;
  if (current && !wasGenerating) streamedTokens.value = 0;
  run.querySelector("path")?.setAttribute("d", current ? STOP_ICON : RUN_ICON);
  run.setAttribute("aria-label", current ? "Stop" : "Run");
  run.dataset.state = current ? "stop" : "send";
  run.setAttribute("aria-pressed", current ? "true" : "false");
  // T1462: Suppress per-token screen-reader interruptions during streaming; announce cleanly on completion.
  const busyAttr = current ? "true" : "false";
  chat.setAttribute("aria-busy", busyAttr);
  status.setAttribute("aria-busy", busyAttr);
}

export function message(kind: string, text = "") {
  const element = document.createElement("div");
  element.className = `message ${kind}`;
  const bubble = document.createElement("div");
  bubble.className = "bubble";
  bubble.textContent = text;
  element.append(bubble);
  chat.append(element);
  chat.scrollTop = chat.scrollHeight;
  syncScrollToBottomButton();
  return element;
}

/** T893.3.1: Render an error message bubble with cause-specific recovery action buttons. */
export function messageWithActions(
  kind: string,
  text: string,
  actions: readonly RecoveryAction[],
  onAction: (action: RecoveryActionKind) => void,
) {
  const element = message(kind, text);
  if (actions.length > 0) {
    const bar = document.createElement("div");
    bar.className = "error-actions";
    for (const action of actions) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "recovery-btn";
      btn.dataset.recoveryAction = action.kind;
      btn.textContent = action.label;
      btn.onclick = () => onAction(action.kind);
      bar.append(btn);
    }
    element.querySelector(".bubble")?.append(bar);
  }
  chat.scrollTop = chat.scrollHeight;
  return element;
}
/** T554: the answer's bubble says `text`, all that was written so far, and the chat follows it only while the reader is
 * at its bottom. As plain text, the new part is added to its text node (the text before it is not made again). T556: as
 * Markdown where the answer is drawn so and the libraries came: the thinking stays plain text, and of the rest only
 * the blocks that changed are made again (the last one as it grows). */
export function drawAnswer(bubble: Element, text: string, shape?: { markdown: boolean; thinking: boolean }, markdown?: Markdown, enhance = !generating) {
  if (generating) {
    isGenerating.value = true;
    if (undrawn > 0) streamedTokens.value += undrawn;
  }
  const pinned = isNearChatBottom(chat) && !hasActiveTextSelection();
  if (shape?.markdown) drawShaped(bubble, text, shape.thinking, markdown, enhance);
  else plainly(bubble, text);
  if (pinned) chat.scrollTop = chat.scrollHeight;
  syncScrollToBottomButton();
}
/** `text` as the one text node of `element` (what it held before is taken away where it was something else), the new
 * part added to it where the text before it is the same. */
function plainly(element: Element, text: string) {
  const first = element.firstChild;
  let node = first instanceof CharacterData ? first : null;
  if (node?.nodeType !== 3 || element.childNodes.length > 1) {  // (3: a text node)
    element.textContent = "";
    element.append(node = document.createTextNode(""));
  }
  if (!node) return;
  if (text.startsWith(node.data)) node.appendData(text.slice(node.length));
  else node.data = text;
}
// T520: the folds of thoughts that have closed, and those a reader opened or closed: the page leaves those as they are
const folded = new WeakSet<Element>(), touched = new WeakSet<Element>();
const enhanced = new WeakMap<Element, string>();
/** An answer in a format: T520, its thought (if any) in a fold above it, open while the model thinks and closed once
 * it answers (unless the reader opened or closed it), and the answer itself, as Markdown where the libraries came. */
function drawShaped(bubble: Element, text: string, opened: boolean, markdown?: Markdown, enhance = true) {
  const { thought, closed, answer } = thoughtOf(text, opened);
  const rawFold = bubble.querySelector(":scope > details.thought");
  let fold = rawFold instanceof HTMLDetailsElement ? rawFold : null;
  const rawSaid = bubble.querySelector(":scope > div.answer");
  let said = rawSaid instanceof HTMLElement ? rawSaid : null;
  if (!said) {
    bubble.textContent = "";
    bubble.append(said = document.createElement("div"));
    said.className = "answer";
  }
  if (thought !== null) {
    if (!fold) {
      fold = document.createElement("details");
      fold.className = "thought";
      const line = document.createElement("summary"), words = document.createElement("div");
      line.textContent = thoughtLine(false);
      const target = fold;
    line.onclick = () => touched.add(target);
      fold.append(line, words);
      fold.open = !closed;
      bubble.prepend(fold);
    }
    if (fold.lastElementChild) plainly(fold.lastElementChild, thought);
    if (closed && !folded.has(fold)) {
      folded.add(fold);
      if (fold.firstElementChild) fold.firstElementChild.textContent = thoughtLine(true);
      if (!touched.has(fold)) fold.open = false;
    }
  }
  let drawn = false;
  if (markdown) {
    try {
      drawMarkdown(said, answer, markdown);
      drawn = true;
    } catch (error) {
      markdownBroke(error);
    }
  }
  if (!drawn) {
    said.classList.remove("markdown");
    plainly(said, answer);
  } else if (enhance && needsMarkdownEnhancement(answer) && enhanced.get(said) !== answer) {
    enhanced.set(said, answer);
    void import("./markdown-enhance.ts")
      .then(({ enhanceRenderedMarkdown }) => enhanceRenderedMarkdown(said, answer))
      .catch((error) => { console.warn(`markdown enhancement skipped (${told(error)})`); });
  }
}
/** T520: the line of an answer's fold, at its end: how long the thought was, by the engine's count. */
export function thoughtSaid(bubble: Element, stats: { thought: number | null | undefined; thought_cut: boolean }) {
  const line = bubble.querySelector(":scope > details.thought > summary");
  if (line && line.parentElement) line.textContent = thoughtLine(folded.has(line.parentElement), stats);
}
// the source of each block drawn, by its element
const sources = new WeakMap<Element, string>();
/** T990: Wrap rendered <pre> code blocks with a sticky copy toolbar (min 36px touch target). */
export function attachCodeCopyButtons(root: ParentNode): void {
  for (const pre of root.querySelectorAll("pre")) {
    if (pre.parentElement?.classList.contains("code-block-wrap")) continue;
    const wrap = document.createElement("div");
    wrap.className = "code-block-wrap";
    const toolbar = document.createElement("div");
    toolbar.className = "code-toolbar";
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "code-copy-btn";
    btn.textContent = t("code.copy");
    btn.setAttribute("aria-label", t("code.copy"));
    let copyResetTimer: number | undefined;
    btn.onclick = async () => {
      const codeText = wrap.querySelector("pre")?.textContent ?? "";
      try {
        await navigator.clipboard.writeText(codeText);
        btn.textContent = t("code.copied");
      } catch (error) {
        console.warn(`code-copy: clipboard write failed (${error instanceof Error ? error.message : String(error)})`);
        btn.textContent = t("code.copyFailed");
      }
      if (copyResetTimer !== undefined) window.clearTimeout(copyResetTimer);
      copyResetTimer = window.setTimeout(() => {
        copyResetTimer = undefined;
        btn.textContent = t("code.copy");
      }, 1500);
    };
    toolbar.append(btn);
    pre.parentNode?.insertBefore(wrap, pre);
    wrap.append(toolbar, pre);
  }
}

function drawMarkdown(list: Element, text: string, markdown: Markdown) {
  if (!list.classList.contains("markdown")) {
    list.textContent = "";  // (it was plain text until the libraries came)
    list.classList.add("markdown");
  }
  const all = markdown.blocks(text), links = all.links;  // (marked's references, which a block may name)
  const blocks = all.filter((block) => block.type !== "space");
  const drawnBlocks = [...list.children];
  let same = 0;
  while (same < blocks.length && same < drawnBlocks.length && sources.get(drawnBlocks[same]) === blocks[same].raw) same += 1;
  for (const gone of drawnBlocks.slice(same)) gone.remove();
  for (const block of blocks.slice(same)) {
    const element = document.createElement("div");
    element.append(markdown.html(block, links));
    attachCodeCopyButtons(element);
    sources.set(element, block.raw);
    list.append(element);
  }
}
// The numbers are the point of this experiment, so they stay on the page: a short line under the answer that
// opens into the breakdown. Tapping the summary is the only interaction, and closed it reads as one line.
export function rows(element: Element, lines: string[]) {
  for (const text of lines) {
    const row = document.createElement("div");
    row.textContent = text;
    element.append(row);
  }
}
// T76: the benchmark's bubble. The table is the Markdown's; the buttons under it are the way to send it on.
export function showBench(benchRows: BenchRow[], environment: Environment, markdown: string) {
  const element = message("model bench");
  const bubble = element.firstElementChild;
  if (!bubble) return;
  bubble.textContent = "";
  const title = document.createElement("div");
  title.className = "bench-title";
  title.textContent = [environment.model, environment.threads !== undefined && `${environment.threads} logical cores`,
    environment.pyodide && `Pyodide ${environment.pyodide}`].filter(Boolean).join(" · ");
  const table = document.createElement("table");
  const head = table.createTHead().insertRow();
  for (const text of ["what ran", "tok/s", "backend"]) {
    const cell = document.createElement("th");
    cell.textContent = text;
    head.append(cell);
  }
  const body = table.createTBody();
  for (const row of benchRows) {
    const line = body.insertRow();
    const skipped = row.skip !== undefined;  // T214: its speed is "skipped", and the last column says why
    for (const text of [row.name, skipped ? "skipped" : Number.isFinite(row.speed) ? row.speed.toFixed(1) : "?", skipped ? row.skip : row.backend ?? ""]) {
      line.insertCell().textContent = text;
    }
  }
  bubble.append(title, table);
  const line = document.createElement("div");
  line.className = "meta bench-actions";
  const copy = document.createElement("button");
  copy.type = "button";
  copy.className = "seed";
  copy.textContent = "copy as Markdown";
  let mdCopyTimer: number | undefined;
  copy.onclick = async () => {
    try {
      await navigator.clipboard.writeText(markdown);
      copy.textContent = "copied";
    } catch {
      copy.textContent = "could not copy";
    }
    if (mdCopyTimer !== undefined) clearTimeout(mdCopyTimer);
    mdCopyTimer = window.setTimeout(() => { mdCopyTimer = undefined; copy.textContent = "copy as Markdown"; }, 1500);
  };
  // T91: the issue template's questions (device, OS, browser) above the Markdown
  const report = document.createElement("a");
  report.href = reportUrl(markdown, environment);
  report.target = "_blank";
  report.rel = "noopener";
  report.textContent = "report it as an issue";
  line.append(copy, " · ", report);
  element.append(line);
  chat.scrollTop = chat.scrollHeight;
}
export function meta(element: Element, text: string, breakdown: string[], seed?: number) {
  const line = document.createElement("details");
  line.className = "meta";
  const head = document.createElement("summary");
  head.textContent = text;
  line.append(head);
  rows(line, breakdown);
  if (seed === undefined) element.append(line);
  else {
    // the seed is a button: the next run, of this model or another, uses it again. It stands beside the line and not
    // in its summary (T372: a button inside a <summary> opened the breakdown too, and is no interactive content there)
    const again = document.createElement("button");
    again.className = "seed";
    again.type = "button";
    again.title = "Use this seed for the next run";
    again.textContent = `seed ${seed}`;
    again.onclick = () => fixSeed(seed);
    const beside = document.createElement("span");
    beside.className = "seed-beside";
    beside.append("· ", again);
    const both = document.createElement("div");
    both.className = "meta-line";
    both.append(line, beside);
    element.append(both);
  }
  chat.scrollTop = chat.scrollHeight;
}
export function showStatus(note?: string) {
  if (gpuSaid(note)) console.info(`gpu: ${note}`);
  if (!readyLine || benchmarking) return;
  // (lines.ts: the words)
  const line = readyStatus({ name: model.name, ...readyLine, gpuNote, gpuTest: parameters.get("gpuTest") === "on", outdated });
  if (statusText.textContent !== line) statusText.textContent = line;
  activeModelId.value = model.id;
}

/** T1457: Append a subtle 1-line accessible execution-mode hint to the first assistant answer bubble. */
export function showFirstInferenceHint(element: Element, text: string): void {
  if (!text) return;
  const hint = document.createElement("p");
  hint.className = "first-inference-hint";
  hint.setAttribute("role", "status");
  hint.textContent = text;
  element.append(hint);
}
