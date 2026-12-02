import { told } from "../failure.ts";
// worker/template.ts (T806.1): native TypeScript HF chat_template rendering via src/runtime/jinja.ts
// with fallback to the existing template path when a raw Jinja template is absent or unsupported.
// A module of worker.ts; it takes its neighbours' names by static imports, and a bundler links them (T367.3).

import type * as Jinja from "../jinja.ts";
import type { ChatMessage, RenderOptions } from "../jinja.ts";

const TEMPLATE_PROMPT_MARK = "\u0000prompt\u0000";
let jinjaModule: Promise<typeof Jinja> | undefined;

function loadJinja(): Promise<typeof Jinja> {
  jinjaModule ??= import("../jinja.ts");
  return jinjaModule;
}

/** Render a Hugging Face Jinja chat_template natively in TypeScript; returns undefined on failure. */
export async function renderNativeChatTemplate(
  templateSource: string,
  messages: readonly ChatMessage[],
  options?: RenderOptions,
): Promise<string | undefined> {
  if (!templateSource.trim()) return undefined;
  try {
    const mod = await loadJinja();
    return mod.renderChatTemplate(templateSource, messages, options);
  } catch (error) {
    console.warn(`template: native render skipped (${told(error)})`);
    return undefined;
  }
}

/** Render one user turn from a raw HF chat_template into the page's `{prompt}` format, or undefined on failure. */
export async function renderOneTurnNative(
  templateSource: string,
  options?: RenderOptions,
): Promise<string | undefined> {
  const rendered = await renderNativeChatTemplate(
    templateSource,
    [{ role: "user", content: TEMPLATE_PROMPT_MARK }],
    options,
  );
  if (!rendered) return undefined;
  const first = rendered.indexOf(TEMPLATE_PROMPT_MARK);
  if (first < 0 || rendered.indexOf(TEMPLATE_PROMPT_MARK, first + TEMPLATE_PROMPT_MARK.length) >= 0) {
    return undefined;
  }
  return rendered.replace(TEMPLATE_PROMPT_MARK, "{prompt}");
}

/** Prefer native TS chat_template rendering when a raw HF template is provided, falling back to the existing template. */
export async function resolveChatTemplate(
  templateSource: string | undefined,
  fallback: string | undefined,
  options?: RenderOptions,
): Promise<string | undefined> {
  if (!templateSource) return fallback;
  const native = await renderOneTurnNative(templateSource, options);
  return native ?? fallback;
}
