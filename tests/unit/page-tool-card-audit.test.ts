// T2070: Audit & behavioral unit tests for src/page/tool-card.ts — native <details>/<summary>
// accessibility, zero-innerHTML XSS safety, lazy-load boundary, mobile style cleanliness,
// payload formatting resilience, and strict TypeScript compliance.

import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import {
  type ToolCallRecord,
  formatToolPayload,
  renderToolCallCard,
  renderToolTrace,
} from "../../src/page/tool-card.ts";

const SOURCE_PATH = path.resolve(process.cwd(), "src/page/tool-card.ts");
const SOURCE = fs.readFileSync(SOURCE_PATH, "utf8");

function stripComments(code: string): string {
  return code.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/[^\n]*/g, "");
}

interface FakeElement {
  tagName: string;
  className: string;
  textContent: string;
  dataset: Record<string, string>;
  children: FakeElement[];
  appendChild(child: FakeElement): FakeElement;
}

function makeFakeElement(tag: string): FakeElement {
  const el: FakeElement = {
    tagName: tag.toUpperCase(),
    className: "",
    textContent: "",
    dataset: {},
    children: [],
    appendChild(child: FakeElement) {
      el.children.push(child);
      return child;
    },
  };
  return el;
}

function isDocumentLike(value: unknown): value is Document {
  return typeof value === "object" && value !== null;
}

function isFakeElement(value: unknown): value is FakeElement {
  return typeof value === "object" && value !== null && "tagName" in value && "children" in value;
}

function createFakeDocument(): Document {
  const stub: unknown = {
    createElement(tag: string) {
      return makeFakeElement(tag);
    },
  };
  if (!isDocumentLike(stub)) throw new Error("unreachable");
  return stub;
}

describe("src/page/tool-card.ts static audit contracts (T2070)", () => {
  it("has zero imports (strict lazy-load boundary) and satisfies strict TypeScript cleanliness", () => {
    const clean = stripComments(SOURCE);
    expect(clean).not.toMatch(/^\s*import\s+/m);
    expect(clean).not.toMatch(/:\s*any\b/);
    expect(clean).not.toMatch(/\bas\s+[A-Z]/);
    expect(SOURCE).not.toContain("@ts-ignore");
    expect(SOURCE).not.toContain("@ts-expect-error");
    expect(clean).not.toMatch(/\w+!\./);
    expect(clean).not.toMatch(/\w+!\)/);
  });

  it("uses native <details>/<summary>, textContent-only XSS safety, and zero fixed-width inline styles", () => {
    const clean = stripComments(SOURCE);
    expect(clean).toContain('doc.createElement("details")');
    expect(clean).toContain('doc.createElement("summary")');
    expect(clean).not.toContain("innerHTML");
    expect(clean).not.toContain("outerHTML");
    expect(clean).not.toContain("insertAdjacentHTML");
    expect(clean).not.toMatch(/\.style\./);
  });
});

describe("formatToolPayload() resilience (T2070)", () => {
  it("formats strings, objects, undefined, circular objects, and BigInt safely without throwing", () => {
    expect(formatToolPayload("plain text")).toBe("plain text");
    expect(formatToolPayload({ a: 1, b: [true, "x"] })).toBe('{\n  "a": 1,\n  "b": [\n    true,\n    "x"\n  ]\n}');
    expect(formatToolPayload(undefined)).toBe("undefined");
    expect(formatToolPayload(null)).toBe("null");

    const circular: Record<string, unknown> = { name: "loop" };
    circular.self = circular;
    expect(typeof formatToolPayload(circular)).toBe("string");
    expect(formatToolPayload(123n)).toBe("123");
  });
});

describe("renderToolCallCard() and renderToolTrace() DOM & XSS behavior (T2070)", () => {
  it("renders an accessible ok card with status badge, dataset attributes, Arguments, and Result", () => {
    const doc = createFakeDocument();
    const record: ToolCallRecord = {
      call_id: "call_1",
      name: "search_docs",
      arguments: { query: "webgpu" },
      ok: true,
      output: { hits: 3 },
    };

    const raw: unknown = renderToolCallCard(doc, record);
    expect(isFakeElement(raw)).toBe(true);
    if (!isFakeElement(raw)) return;

    expect(raw.tagName).toBe("DETAILS");
    expect(raw.className).toBe("tool-call-card tool-ok");
    expect(raw.dataset.toolName).toBe("search_docs");
    expect(raw.dataset.callId).toBe("call_1");

    const [summary, body] = raw.children;
    expect(summary.tagName).toBe("SUMMARY");
    expect(summary.children[0].textContent).toBe("OK");
    expect(summary.children[1].textContent).toBe(" search_docs");

    expect(body.className).toBe("tool-call-body");
    expect(body.children[0].textContent).toBe("Arguments");
    expect(body.children[1].textContent).toContain('"query": "webgpu"');
    expect(body.children[2].textContent).toBe("Result");
    expect(body.children[3].textContent).toContain('"hits": 3');
  });

  it("renders error cards with fallback text and neutralizes HTML/XSS payloads via textContent", () => {
    const doc = createFakeDocument();
    const xss = '<img src=x onerror="alert(1)">';
    const errCardRaw: unknown = renderToolCallCard(doc, {
      call_id: "call_err",
      name: xss,
      arguments: { payload: xss },
      ok: false,
      error: null,
    });
    expect(isFakeElement(errCardRaw)).toBe(true);
    if (!isFakeElement(errCardRaw)) return;

    expect(errCardRaw.className).toBe("tool-call-card tool-error");
    const [summary, body] = errCardRaw.children;
    expect(summary.children[0].textContent).toBe("ERR");
    expect(summary.children[1].textContent).toBe(` ${xss}`);
    expect(summary.children[1].children).toHaveLength(0);
    expect(body.children[2].textContent).toBe("Error");
    expect(body.children[3].textContent).toBe("Unknown error");
  });

  it("renders empty and multi-turn traces via renderToolTrace()", () => {
    const doc = createFakeDocument();
    const emptyRaw: unknown = renderToolTrace(doc, []);
    expect(isFakeElement(emptyRaw)).toBe(true);
    if (isFakeElement(emptyRaw)) {
      expect(emptyRaw.tagName).toBe("DIV");
      expect(emptyRaw.className).toBe("tool-call-trace");
      expect(emptyRaw.children).toHaveLength(0);
    }

    const traceRaw: unknown = renderToolTrace(doc, [
      { call_id: "c1", name: "step_a", arguments: {}, ok: true, output: "done" },
      { call_id: "c2", name: "step_b", arguments: {}, ok: false, error: "timeout" },
    ]);
    expect(isFakeElement(traceRaw)).toBe(true);
    if (isFakeElement(traceRaw)) {
      expect(traceRaw.children).toHaveLength(2);
      expect(traceRaw.children[0].dataset.callId).toBe("c1");
      expect(traceRaw.children[1].dataset.callId).toBe("c2");
      expect(traceRaw.children[1].children[1].children[3].textContent).toBe("timeout");
    }
  });
});
