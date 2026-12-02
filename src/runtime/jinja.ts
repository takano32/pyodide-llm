// src/runtime/jinja.ts (T794.1): Pure TypeScript chat template rendering via @huggingface/jinja,
// supporting all 20 model families without loading Pyodide.
import { Template } from "@huggingface/jinja";

export type ChatMessage = {
  role: "system" | "user" | "assistant" | "tool";
  content: string;
};

export type RenderOptions = {
  addGenerationPrompt?: boolean;
  bosToken?: string;
  eosToken?: string;
  enableThinking?: boolean;
  extra?: Record<string, unknown>;
};

export function renderChatTemplate(
  templateSource: string,
  messages: readonly ChatMessage[],
  options: RenderOptions = {},
): string {
  const tpl = new Template(templateSource);
  return tpl.render({
    messages: messages.map((m) => ({ role: m.role, content: m.content })),
    add_generation_prompt: options.addGenerationPrompt ?? true,
    bos_token: options.bosToken ?? "",
    eos_token: options.eosToken ?? "",
    enable_thinking: options.enableThinking ?? false,
    ...(options.extra ?? {}),
  });
}
