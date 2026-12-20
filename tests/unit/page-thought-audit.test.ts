import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { opensThought, thoughtLine, thoughtOf } from "../../src/page/thought.ts";

const ROOT = path.resolve(new URL("../..", import.meta.url).pathname);

function readFile(relPath: string): string {
  return fs.readFileSync(path.join(ROOT, relPath), "utf8");
}

const THOUGHT_SRC = readFile("src/page/thought.ts");
const DRAW_SRC = readFile("src/page/draw.ts");
const MESSAGES_CSS = readFile("src/styles/chat/messages.css");

describe("Page module audit: src/page/thought.ts (T2069)", () => {
  it("satisfies strict TypeScript cleanliness with zero imports and zero DOM globals", () => {
    const codeOnly = THOUGHT_SRC.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/.*$/gm, "");
    expect(codeOnly).not.toMatch(/:\s*any\b|\bany\[\]|<any>/);
    expect(THOUGHT_SRC).not.toContain("@ts-ignore");
    expect(THOUGHT_SRC).not.toContain("@ts-expect-error");
    expect(codeOnly).not.toMatch(/\bas\s+(?!const\b)[A-Za-z_]/);
    expect(codeOnly).not.toMatch(/\bimport\b/);
    expect(codeOnly).not.toMatch(/\b(?:window|document|location|localStorage)\b/);
  });

  it("detects opening thinking marks across XML, Harmony, and PLaMo 3 formats", () => {
    expect(opensThought("User: hi\nAssistant: <think>  \n")).toBe(true);
    expect(opensThought("<|channel|>analysis<|message|>")).toBe(true);
    expect(opensThought("prompt <|plamo:begin_think:plamo|> ")).toBe(true);
    expect(opensThought("Assistant: Hello")).toBe(false);
    expect(opensThought("")).toBe(false);
  });

  it("parses streaming, closed, duplicate-closed, Harmony, PLaMo 3, and plain answers safely", () => {
    // Plain answer with no thinking marks
    expect(thoughtOf("Just an answer.", false)).toEqual({
      thought: null,
      closed: false,
      answer: "Just an answer.",
    });

    // Streaming unclosed <think>
    expect(thoughtOf("  <think>step 1\nstep 2", false)).toEqual({
      thought: "step 1\nstep 2",
      closed: false,
      answer: "",
    });

    // Closed <think> with duplicate closing tag from budget cutoff
    expect(thoughtOf("<think>reasoning</think></think> Final answer.", false)).toEqual({
      thought: "reasoning",
      closed: true,
      answer: "Final answer.",
    });

    // Harmony channel format with spaces and partial header suppression during streaming
    expect(
      thoughtOf(
        "plan<|end|><|start|> assistant<|channel|> final<|message|> Ready.",
        true,
      ),
    ).toEqual({
      thought: "plan",
      closed: true,
      answer: "Ready.",
    });
    expect(thoughtOf("plan<|end|><|start|>assistant<|chan", true)).toEqual({
      thought: "plan",
      closed: true,
      answer: "",
    });

    // PLaMo 3 thinking format
    expect(
      thoughtOf("<|plamo:begin_think:plamo|>考える<|plamo:end_think:plamo|> 答え", false),
    ).toEqual({
      thought: "考える",
      closed: true,
      answer: "答え",
    });

    // T3169: Meta Muse Glimmer 1.5 recipient/thinking protocol
    expect(
      thoughtOf(" to=self<|message|>We need to interpret<|eom|><|start|>assistant to=user<|message|> 答え", false),
    ).toEqual({
      thought: "We need to interpret",
      closed: true,
      answer: "答え",
    });
    expect(thoughtOf(" to=self<|message|>thinking...", false)).toEqual({
      thought: "thinking...",
      closed: false,
      answer: "",
    });
    expect(thoughtOf(" to=self<|message|>plan<|eom|><|start|>assistant to=", false)).toEqual({
      thought: "plan",
      closed: true,
      answer: "",
    });
    expect(thoughtOf(" to=user<|message|>Direct answer.", false)).toEqual({
      thought: null,
      closed: false,
      answer: "Direct answer.",
    });
  });

  it("formats thoughtLine() summary labels with singular/plural grammar and cut/unfinished states", () => {
    expect(thoughtLine(false)).toBe("Thinking…");
    expect(thoughtLine(true)).toBe("Thought");
    expect(thoughtLine(true, { thought: null, thought_cut: false })).toBe("Thought");
    expect(thoughtLine(false, { thought: undefined, thought_cut: false })).toBe("Thinking…");
    expect(thoughtLine(true, { thought: 1, thought_cut: false })).toBe("Thought for 1 token");
    expect(thoughtLine(true, { thought: 42, thought_cut: false })).toBe("Thought for 42 tokens");
    expect(thoughtLine(true, { thought: 128, thought_cut: true })).toBe("Thought for 128 tokens, up to its limit");
    expect(thoughtLine(false, { thought: 15, thought_cut: false })).toBe("Thought for 15 tokens, not finished");
  });

  it("preserves semantic <details>/<summary> accessibility, XSS-safe text rendering, lazy enhancement, and mobile-safe CSS", () => {
    // Semantic native <details class="thought"><summary>...</summary><div>...</div></details> in draw.ts
    expect(DRAW_SRC).toContain('bubble.querySelector(":scope > details.thought")');
    expect(DRAW_SRC).toContain('fold = document.createElement("details")');
    expect(DRAW_SRC).toContain('fold.className = "thought"');
    expect(DRAW_SRC).toContain('document.createElement("summary")');
    expect(DRAW_SRC).toContain("line.textContent = thoughtLine(false);");
    expect(DRAW_SRC).toContain("if (!touched.has(fold)) fold.open = false;");
    expect(DRAW_SRC).toContain("plainly(fold.lastElementChild, thought);");

    // Lazy-load boundary: heavy markdown enhancement stays dynamically imported in draw.ts
    expect(DRAW_SRC).toContain('import("./markdown-enhance.ts")');

    // Mobile-safe compact thought CSS with no fixed overflowing widths
    expect(MESSAGES_CSS).toContain(".thought > summary");
    expect(MESSAGES_CSS).toContain(".thought > div");
    expect(MESSAGES_CSS).toContain("padding-left: 8px;");
    expect(MESSAGES_CSS).not.toMatch(/\.thought[^{]*\{[^}]*width:\s*\d{3,}px/);
  });
});
