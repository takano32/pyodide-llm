import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { DEFAULT_MODEL, MODELS } from "../../src/models.ts";
import {
  CELLULAR_WARN_BYTES,
  OTHER,
  askedFirst,
  cellularDownloadWarning,
  chosenOf,
  chosenOfAsync,
  isMeteredOrSlowConnection,
  keptOf,
  sheetSays,
  shownForOther,
} from "../../src/page/choosing.ts";
import type { Model } from "../../src/page/model.ts";
import { CONVERTER, type Converted, type Kept, keptName } from "../../src/runtime/kept.ts";

const ROOT = process.cwd();
const CHOOSING_PATH = join(ROOT, "src/page/choosing.ts");

function makeLocalModel(overrides: Partial<Model> = {}): Model {
  return {
    ...DEFAULT_MODEL,
    id: "local",
    name: "Local Test Model",
    download: 200 * 1024 * 1024,
    ...overrides,
  };
}

function stripCommentsAndStrings(src: string): string {
  return src
    .replace(/\/\*[\s\S]*?\*\//g, "")
    .replace(/(^|[^:\\])\/\/.*$/gm, "$1")
    .replace(/"(?:\\.|[^"\\])*"/g, '""')
    .replace(/'(?:\\.|[^'\\])*'/g, "''")
    .replace(/`(?:\\.|[^`\\])*`/g, "``");
}

describe("T2008: src/page/choosing.ts audit (mobile, lazy-boundary, a11y, i18n, strict TS)", () => {
  it("enforces DOM-free lazy-load boundary, mobile neutrality, and strict TS cleanliness", () => {
    const src = readFileSync(CHOOSING_PATH, "utf8");
    const codeOnly = stripCommentsAndStrings(src);

    // Strict TypeScript guardrails: zero any, @ts-ignore/@ts-expect-error, or `as` casts
    expect(codeOnly).not.toMatch(/\bany\b/);
    expect(src).not.toContain("@ts-ignore");
    expect(src).not.toContain("@ts-expect-error");
    expect(codeOnly).not.toMatch(/\bas\s+[A-Za-z_{[]/);

    // Pure decision boundary: no DOM/browser globals or heavy worker/WebGPU imports
    expect(codeOnly).not.toMatch(/\b(document|window|navigator|localStorage|sessionStorage|HTMLElement)\b/);
    expect(src).not.toMatch(/from\s+["'][^"']*(worker|webgpu|gpu\/|shaders)/);

    // Mobile 375px safety: no hardcoded pixel widths or inline HTML markup
    expect(src).not.toMatch(/\d+px/);
    expect(src).not.toMatch(/<(div|span|p|a|button|input|select|option|form|style|script)[\s>]/i);
  });

  it("handles OTHER sentinel, shownForOther, and chosenOf edge cases", async () => {
    expect(OTHER).toBe("hf-other");

    const local = makeLocalModel();
    expect(shownForOther(local, false)).toBe(DEFAULT_MODEL.id);
    expect(shownForOther(local, true)).toBe("local");
    expect(shownForOther(DEFAULT_MODEL, false)).toBe(DEFAULT_MODEL.id);
    expect(shownForOther(DEFAULT_MODEL, true)).toBe(DEFAULT_MODEL.id);

    expect(chosenOf(DEFAULT_MODEL.id, undefined).id).toBe(DEFAULT_MODEL.id);
    expect(await chosenOfAsync(DEFAULT_MODEL.id, undefined)).toEqual(DEFAULT_MODEL);
    expect(chosenOf("local", local)).toBe(local);
    expect(() => chosenOf("local", undefined)).toThrow("Unknown model: local");
    expect(() => chosenOf("nonexistent-model-id", local)).toThrow("Unknown model: nonexistent-model-id");
    expect(MODELS.length).toBeGreaterThan(0);
  });

  it("identifies kept conversions via keptOf without relying on UI label strings", () => {
    const entryA: Converted & { id: string } = {
      id: "a-match",
      hf: { repo: "org/model-a", revision: "main" },
      conversion: { dtype: "int8" },
    };
    const entryADiffDtype: Converted & { id: string } = {
      id: "a-diff-dtype",
      hf: { repo: "org/model-a", revision: "main" },
      conversion: { dtype: "float16" },
    };
    const entryBMiss: Converted & { id: string } = {
      id: "b-miss",
      hf: { repo: "org/model-b", revision: "main" },
      conversion: { dtype: "int8" },
    };

    const stored: Kept[] = [
      {
        name: keptName(entryA),
        manifest: {
          converter: CONVERTER,
          model: { bytes: 123_456 },
          tokenizer: { bytes: 1_024 },
          options: { dtype: "int8" },
        },
        bytes: 124_480,
      },
    ];

    const kept = keptOf(stored, [entryA, entryADiffDtype, entryBMiss]);
    expect(kept.has("a-match")).toBe(true);
    expect(kept.has("a-diff-dtype")).toBe(false);
    expect(kept.has("b-miss")).toBe(false);
    expect(kept.size).toBe(1);
  });

  it("detects metered/slow mobile connections and formats cellular warnings accurately", () => {
    expect(CELLULAR_WARN_BYTES).toBe(100 * 1024 * 1024);

    expect(isMeteredOrSlowConnection(undefined)).toBe(false);
    expect(isMeteredOrSlowConnection({})).toBe(false);
    expect(isMeteredOrSlowConnection({ saveData: false, type: "wifi", effectiveType: "4g" })).toBe(false);

    expect(isMeteredOrSlowConnection({ saveData: true })).toBe(true);
    expect(isMeteredOrSlowConnection({ type: "cellular" })).toBe(true);
    expect(isMeteredOrSlowConnection({ effectiveType: "slow-2g" })).toBe(true);
    expect(isMeteredOrSlowConnection({ effectiveType: "2g" })).toBe(true);
    expect(isMeteredOrSlowConnection({ effectiveType: "3g" })).toBe(true);

    // Below threshold or on fast Wi-Fi: no warning
    expect(cellularDownloadWarning("Tiny", CELLULAR_WARN_BYTES - 1, { saveData: true })).toBeUndefined();
    expect(cellularDownloadWarning("Big", 500 * 1024 * 1024, { type: "wifi", effectiveType: "4g" })).toBeUndefined();

    // MB label (< 1e9) and Data Saver priority
    const saveDataMsg = cellularDownloadWarning("ModelX", 250 * 1024 * 1024, {
      saveData: true,
      type: "cellular",
      effectiveType: "2g",
    });
    expect(saveDataMsg).toBe("ModelX: 250 MB download detected while Data Saver mode is enabled. Wi-Fi is recommended.");

    // GB label (>= 1e9) and cellular reason
    const cellularMsg = cellularDownloadWarning("ModelY", 1_500_000_000, { type: "cellular" });
    expect(cellularMsg).toBe(
      "ModelY: 1.5 GB download detected while you are on a cellular connection. Wi-Fi is recommended.",
    );

    // Slow effectiveType reason
    const slowMsg = cellularDownloadWarning("ModelZ", 150 * 1024 * 1024, { effectiveType: "3g" });
    expect(slowMsg).toBe("ModelZ: 150 MB download detected while your network is slow (3g). Wi-Fi is recommended.");
  });

  it("composes askedFirst confirmation prompts and suppresses download/cellular warnings when kept", () => {
    const model = makeLocalModel({ name: "MobileModel", download: 2_000_000_000 });

    const unkeptPrompt = askedFirst(model, false, 16, true, { type: "cellular" });
    expect(unkeptPrompt).toBeDefined();
    expect(unkeptPrompt).toContain("MobileModel:");
    expect(unkeptPrompt).toContain("huggingface.co");
    expect(unkeptPrompt).toContain("Wi-Fi is recommended.");
    expect(unkeptPrompt?.endsWith(" Go on?")).toBe(true);
    // Plain text only (no embedded HTML)
    expect(unkeptPrompt).not.toMatch(/<[a-z]+[\s>]/i);

    // Kept conversion zeroes download, suppressing both fetch and cellular warnings on ample RAM
    const keptPrompt = askedFirst(model, true, 16, true, { saveData: true, type: "cellular" });
    expect(keptPrompt).toBeUndefined();
  });

  it("normalizes Hugging Face URLs and returns field-targeted validation errors in sheetSays", () => {
    expect(sheetSays("  https://huggingface.co/Qwen/Qwen2.5-0.5B/tree/main  ", "", "")).toEqual({
      repository: "Qwen/Qwen2.5-0.5B",
      revision: "main",
      file: undefined,
    });

    expect(sheetSays("http://huggingface.co/org/model-gguf/blob/v2/weights.gguf/", "  v2  ", " weights.gguf ")).toEqual({
      repository: "org/model-gguf",
      revision: "v2",
      file: "weights.gguf",
    });

    expect(sheetSays("org/repo///", "", "  ")).toEqual({
      repository: "org/repo",
      revision: "main",
      file: undefined,
    });

    // Accessible field-targeted error reporting for invalid repository names
    for (const badName of ["", "just-owner", "../escape", "owner/..", "owner/bad name"]) {
      const res = sheetSays(badName, "main", "");
      expect(res.wrong).toBe("name");
      if (res.wrong === "name") {
        expect(res.words.length).toBeGreaterThan(0);
      }
    }

    // Accessible field-targeted error reporting for invalid revisions
    for (const badRev of ["..", "branch with space", "bad/slash"]) {
      const res = sheetSays("org/valid-repo", badRev, "");
      expect(res.wrong).toBe("revision");
      if (res.wrong === "revision") {
        expect(res.words.length).toBeGreaterThan(0);
      }
    }
  });
});
