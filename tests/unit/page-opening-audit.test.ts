// tests/unit/page-opening-audit.test.ts (T2049): Audit & unit/contract tests for src/page/opening.ts
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";

const ROOT = process.cwd();
const OPENING_PATH = resolve(ROOT, "src/page/opening.ts");
const MAIN_PATH = resolve(ROOT, "src/page/main.ts");
const SOURCE = readFileSync(OPENING_PATH, "utf8");
const MAIN_SOURCE = readFileSync(MAIN_PATH, "utf8");

afterEach(() => {
  vi.resetModules();
  vi.doUnmock("../../src/models.ts");
  vi.doUnmock("../../src/page/address.ts");
  vi.doUnmock("../../src/page/remembered.ts");
  vi.doUnmock("../../src/page/model.ts");
});

async function runOpeningWith(opts: {
  fromUrl: { id: string } | null | undefined;
  requested: string | null;
  entryForRequested: { id: string } | undefined;
  recalled: { id: string } | null | undefined;
  defaultModel: { id: string };
}): Promise<unknown> {
  vi.resetModules();
  const opensWith = vi.fn();
  const entryOf = vi.fn(() => opts.entryForRequested);

  vi.doMock("../../src/models.ts", () => ({
    DEFAULT_MODEL: opts.defaultModel,
    entryOf,
  }));
  vi.doMock("../../src/page/address.ts", () => ({
    fromUrl: opts.fromUrl,
    requested: opts.requested,
  }));
  vi.doMock("../../src/page/remembered.ts", () => ({
    recalled: opts.recalled,
  }));
  vi.doMock("../../src/page/model.ts", () => ({
    opensWith,
  }));

  await import("../../src/page/opening.ts");
  expect(opensWith).toHaveBeenCalledTimes(1);
  return opensWith.mock.calls[0]?.[0];
}

describe("opening.ts runtime 4-tier initial model precedence", () => {
  const defaultModel = { id: "default-model" };
  const recalledModel = { id: "recalled-model" };
  const catalogModel = { id: "catalog-model" };
  const urlModel = { id: "custom-url-model" };

  it("prefers fromUrl over catalog entry, recalled model, and DEFAULT_MODEL", async () => {
    const chosen = await runOpeningWith({
      fromUrl: urlModel,
      requested: "catalog-model",
      entryForRequested: catalogModel,
      recalled: recalledModel,
      defaultModel,
    });
    expect(chosen).toBe(urlModel);
  });

  it("falls back to entryOf(requested) when fromUrl is nullish", async () => {
    const chosen = await runOpeningWith({
      fromUrl: null,
      requested: "catalog-model",
      entryForRequested: catalogModel,
      recalled: recalledModel,
      defaultModel,
    });
    expect(chosen).toBe(catalogModel);
  });

  it("falls back to recalled when URL specifies no model", async () => {
    const chosen = await runOpeningWith({
      fromUrl: null,
      requested: null,
      entryForRequested: undefined,
      recalled: recalledModel,
      defaultModel,
    });
    expect(chosen).toBe(recalledModel);
  });

  it("falls back to DEFAULT_MODEL when URL and remembered model are absent", async () => {
    const chosen = await runOpeningWith({
      fromUrl: undefined,
      requested: null,
      entryForRequested: undefined,
      recalled: null,
      defaultModel,
    });
    expect(chosen).toBe(defaultModel);
  });
});

describe("opening.ts lazy-load boundary, bootstrap ordering, and strict TypeScript audit", () => {
  it("imports only lightweight model/address/state modules (zero worker/Pyodide/WebGPU/DOM coupling)", () => {
    const imports = [...SOURCE.matchAll(/from\s+["']([^"']+)["']/g)].map((m) => m[1] ?? "");
    expect(imports).toEqual(["../models.ts", "./address.ts", "./remembered.ts", "./model.ts"]);
    expect(SOURCE).not.toMatch(/\b(document|window|HTMLElement|style\s*=|pyodide|WebAssembly|Worker)\b/);
    expect(SOURCE).toContain("opensWith(fromUrl ?? entryOf(requested) ?? recalled ?? DEFAULT_MODEL);");
  });

  it("is imported in src/page/main.ts before settings.ts and stays strictly typed", () => {
    const openingIdx = MAIN_SOURCE.indexOf('import "./opening.ts"');
    const settingsIdx = MAIN_SOURCE.indexOf('import "./settings.ts"');
    expect(openingIdx).toBeGreaterThanOrEqual(0);
    if (settingsIdx >= 0) {
      expect(openingIdx).toBeLessThan(settingsIdx);
    }

    expect(SOURCE).not.toMatch(/:\s*any\b|\bas\s+any\b/);
    expect(SOURCE).not.toContain("@ts-ignore");
    expect(SOURCE).not.toContain("@ts-expect-error");
    expect(SOURCE).not.toMatch(/\bas\s+[A-Z]/);
  });
});
