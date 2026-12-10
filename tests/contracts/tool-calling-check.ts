// tests/contracts/tool-calling-check.ts (T944.3.3): Contract test for collapsible tool-call UI cards,
// multi-turn trace rendering, error recovery display, and zero-innerHTML XSS safety.
import assert from "node:assert/strict";
import { formatToolPayload, renderToolCallCard, renderToolTrace, type ToolCallRecord } from "../../src/page/tool-card.ts";

class FakeElement {
  tagName: string;
  className = "";
  textContent = "";
  dataset: Record<string, string> = {};
  children: FakeElement[] = [];
  constructor(tag: string) {
    this.tagName = tag.toUpperCase();
  }
  appendChild(child: FakeElement): FakeElement {
    this.children.push(child);
    return child;
  }
  allText(): string {
    return this.textContent + this.children.map((c) => c.allText()).join("");
  }
}

const fakeDoc = {
  createElement: (tag: string) => new FakeElement(tag),
} as unknown as Document;

// 1. Payload formatting
assert.equal(formatToolPayload("plain"), "plain");
assert.equal(formatToolPayload({ expression: "2+2" }), '{\n  "expression": "2+2"\n}');

// 2. Multi-turn trace with error recovery + XSS payload safely placed in textContent
const trace: ToolCallRecord[] = [
  {
    call_id: "call_1",
    name: "calculate",
    arguments: { expression: "<img src=x onerror=alert(1)>" },
    ok: false,
    error: "Disallowed expression syntax",
  },
  {
    call_id: "call_2",
    name: "calculate",
    arguments: { expression: "21 * 2" },
    ok: true,
    output: 42,
  },
];

const card1 = renderToolCallCard(fakeDoc, trace[0]) as unknown as FakeElement;
assert.equal(card1.tagName, "DETAILS");
assert.equal(card1.className, "tool-call-card tool-error");
assert.equal(card1.dataset.toolName, "calculate");
assert.ok(card1.allText().includes("ERR"));
assert.ok(card1.allText().includes("Disallowed expression syntax"));
assert.ok(card1.allText().includes("<img src=x onerror=alert(1)>"));

const wrap = renderToolTrace(fakeDoc, trace) as unknown as FakeElement;
assert.equal(wrap.className, "tool-call-trace");
assert.equal(wrap.children.length, 2);
assert.equal(wrap.children[1].className, "tool-call-card tool-ok");
assert.ok(wrap.children[1].allText().includes("OK"));
assert.ok(wrap.children[1].allText().includes("42"));

console.log("tool-calling-check: ok (collapsible tool cards, multi-turn error recovery, and XSS-safe textContent verified)");
