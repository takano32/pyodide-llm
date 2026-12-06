// src/runtime/jinja.ts (T794.1, T841.3.1): Pure TypeScript chat template rendering via @huggingface/jinja,
// supporting all model families without loading Pyodide, including reasoning_effort and preserve_thinking.
import { Template } from "@huggingface/jinja";

export const REASONING_EFFORTS = ["off", "low", "high", "xhigh"] as const;
export type ReasoningEffort = (typeof REASONING_EFFORTS)[number];

export type ChatMessage = {
  role: "system" | "user" | "assistant" | "tool";
  content: string;
};

export type RenderOptions = {
  addGenerationPrompt?: boolean;
  bosToken?: string;
  eosToken?: string;
  enableThinking?: boolean;
  reasoningEffort?: ReasoningEffort;
  preserveThinking?: boolean;
  extra?: Record<string, unknown>;
};

export function renderChatTemplate(
  templateSource: string,
  messages: readonly ChatMessage[],
  options: RenderOptions = {},
): string {
  const tpl = new Template(templateSource);
  const effort: ReasoningEffort =
    options.reasoningEffort ?? (options.enableThinking ? "high" : "off");
  const enableThinking =
    options.enableThinking ?? effort !== "off";
  return tpl.render({
    messages: messages.map((m) => ({ role: m.role, content: m.content })),
    add_generation_prompt: options.addGenerationPrompt ?? true,
    bos_token: options.bosToken ?? "",
    eos_token: options.eosToken ?? "",
    enable_thinking: enableThinking,
    reasoning_effort: effort,
    preserve_thinking: options.preserveThinking ?? false,
    ...(options.extra ?? {}),
  });
}
