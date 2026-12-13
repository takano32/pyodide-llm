// tests/unit/page-local-loader-audit.test.ts (T2038):
// Audit & contract tests for src/page/local-loader.ts covering mobile 375px fallback,
// lazy-load boundary, ARIA accessibility, i18n locale keys, file/shard/index validation,
// chunked OPFS streaming, permission re-authorization, and strict TypeScript compliance.
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import {
  classifyLocalSelection,
  detectLocalFolderSupport,
  detectMissingShards,
  ensureDirectoryReadPermission,
  type LocalStreamProgress,
  type PermissionedDirectoryHandle,
  pickDirectoryWithFallback,
  readDirectoryWithReauth,
  streamLocalToOpfs,
  validateLocalIndexJson,
} from "../../src/page/local-loader.ts";

const LOCAL_LOADER_SRC = readFileSync("src/page/local-loader.ts", "utf-8");
const MAIN_SRC = readFileSync("src/page/main.ts", "utf-8");
const INDEX_HTML = readFileSync("index.html", "utf-8");
const EN_LOCALE = readFileSync("src/page/locales/en.ts", "utf-8");
const JA_LOCALE = readFileSync("src/page/locales/ja.ts", "utf-8");

function stripComments(src: string): string {
  return src.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/[^\n]*/g, "");
}

describe("src/page/local-loader.ts (T2038 static audit)", () => {
  it("enforces strict TypeScript compliance (zero any, zero ts-ignore/expect-error, zero as casts)", () => {
    const code = stripComments(LOCAL_LOADER_SRC);
    expect(code).not.toMatch(/\bany\b/);
    expect(LOCAL_LOADER_SRC).not.toContain("@ts-ignore");
    expect(LOCAL_LOADER_SRC).not.toContain("@ts-expect-error");
    expect(code).not.toMatch(/\bas\s+[A-Za-z_]/);
    expect(code).toContain("folderInput instanceof HTMLInputElement");
    expect(code).toContain("folderBtn instanceof HTMLButtonElement");
  });

  it("preserves the lazy-load boundary and i18n locale keys", () => {
    const code = stripComments(LOCAL_LOADER_SRC);
    const imports = code.match(/^\s*import\s+.*$/gm) ?? [];
    expect(imports).toEqual(['import { onLocaleChange, t } from "./i18n.ts";']);

    expect(MAIN_SRC).toContain('import("./local-loader.ts")');
    expect(MAIN_SRC).not.toMatch(/^\s*import\s+.*from\s+["']\.\/local-loader\.ts["']/m);

    expect(EN_LOCALE).toContain('"localFolder.unsupportedHint"');
    expect(JA_LOCALE).toContain('"localFolder.unsupportedHint"');
  });

  it("declares ARIA labels, polite progress live region, and unsupported-folder note semantics", () => {
    expect(INDEX_HTML).toContain('id="local-folder-btn"');
    expect(INDEX_HTML).toContain('aria-label="Open local model folder"');
    expect(INDEX_HTML).toContain('id="local-folder-input"');
    expect(INDEX_HTML).toContain('aria-label="Open local HF model folder"');
    expect(INDEX_HTML).toContain('id="local-convert-progress"');
    expect(INDEX_HTML).toContain('aria-live="polite"');

    expect(LOCAL_LOADER_SRC).toContain('folderBtn.setAttribute("aria-hidden", "true")');
    expect(LOCAL_LOADER_SRC).toContain('fallbackHint.setAttribute("role", "note")');
    expect(LOCAL_LOADER_SRC).toContain('t("localFolder.unsupportedHint")');
    expect(LOCAL_LOADER_SRC).toContain("onLocaleChange(syncHint)");
  });
});

describe("src/page/local-loader.ts (T2038 mobile fallback, validation, streaming, and reauth)", () => {
  it("selects fsa, webkitdirectory, or mobile unsupported mode cleanly", async () => {
    expect(detectLocalFolderSupport({ hasShowDirectoryPicker: true, hasWebkitDirectory: false, isMobileUa: true })).toEqual({
      mode: "fsa",
      canPickDirectory: true,
    });
    expect(detectLocalFolderSupport({ hasShowDirectoryPicker: false, hasWebkitDirectory: true, isMobileUa: false })).toEqual({
      mode: "webkitdirectory",
      canPickDirectory: true,
    });
    // Mobile 375px browsers without showDirectoryPicker must fall back to unsupported
    expect(detectLocalFolderSupport({ hasShowDirectoryPicker: false, hasWebkitDirectory: true, isMobileUa: true })).toEqual({
      mode: "unsupported",
      canPickDirectory: false,
    });

    let fallbackTriggered = false;
    const fb = await pickDirectoryWithFallback(undefined, () => {
      fallbackTriggered = true;
    });
    expect(fallbackTriggered).toBe(true);
    expect(fb).toEqual({ method: "webkitdirectory", files: [] });

    const fsa = await pickDirectoryWithFallback(
      async () => [{ name: "demo.gguf", size: 128 }],
      () => {
        throw new Error("fallback should not be invoked when FSA picker is present");
      },
    );
    expect(fsa.method).toBe("fsa");
    expect(fsa.files).toHaveLength(1);
  });

  it("validates .gguf and HF safetensors selections, missing shards, and index.json weight_map", () => {
    const ggufPlan = classifyLocalSelection([{ name: "models/qwen-1.5b.GGUF", size: 4096 }]);
    expect(ggufPlan.mode).toBe("gguf");
    expect(ggufPlan.modelName).toBe("qwen-1.5b");
    expect(ggufPlan.totalBytes).toBe(4096);

    const hfPlan = classifyLocalSelection([
      { name: "my-model/model-00002-of-00002.safetensors", size: 2048 },
      { name: "my-model/model-00001-of-00002.safetensors", size: 2048 },
      { name: "my-model/config.json", size: 128 },
      { name: "my-model/tokenizer.json", size: 256 },
    ]);
    expect(hfPlan.mode).toBe("hf_safetensors");
    expect(hfPlan.modelName).toBe("my-model");
    expect(hfPlan.primaryFiles).toHaveLength(2);
    expect(hfPlan.configFile?.name).toBe("my-model/config.json");
    expect(hfPlan.tokenizerFile?.name).toBe("my-model/tokenizer.json");

    expect(() => classifyLocalSelection([])).toThrow(/Select a \.gguf file/);
    expect(() =>
      classifyLocalSelection([{ name: "my-model/model.safetensors", size: 1024 }]),
    ).toThrow(/missing config\.json/);
    expect(() =>
      classifyLocalSelection([
        { name: "my-model/config.json", size: 64 },
        { name: "my-model/model-00001-of-00003.safetensors", size: 1024 },
      ]),
    ).toThrow(/missing safetensors shard/);

    expect(detectMissingShards(["dir/model-00001-of-00003.safetensors", "dir/model-00003-of-00003.safetensors"])).toEqual([
      "model-00002-of-00003.safetensors",
    ]);
    expect(detectMissingShards(["model-00000-of-00002.safetensors"])).toEqual(["model-00000-of-00002.safetensors"]);

    const okIndex = validateLocalIndexJson(
      JSON.stringify({ weight_map: { "a.weight": "model-00001-of-00002.safetensors", "b.weight": "model-00002-of-00002.safetensors" } }),
      ["sub/model-00001-of-00002.safetensors", "sub/model-00002-of-00002.safetensors"],
    );
    expect(okIndex).toEqual({
      ok: true,
      shards: ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"],
    });

    const badJson = validateLocalIndexJson("{not json", []);
    expect(badJson.ok).toBe(false);

    const missingShardIdx = validateLocalIndexJson(
      JSON.stringify({ weight_map: { "a.weight": "model-00001-of-00002.safetensors", "b.weight": "model-00002-of-00002.safetensors" } }),
      ["model-00001-of-00002.safetensors"],
    );
    expect(missingShardIdx.ok).toBe(false);
    if (!missingShardIdx.ok) {
      expect(missingShardIdx.missingShards).toEqual(["model-00002-of-00002.safetensors"]);
    }
  });

  it("streams chunks to OPFS with bounded progress and exits cleanly on 0-byte reads", async () => {
    const plan = classifyLocalSelection([
      {
        name: "m/model.safetensors",
        size: 10,
        readChunk: (off, len) => new Uint8Array(len).fill(off + 1),
      },
      {
        name: "m/config.json",
        size: 4,
        readChunk: () => new Uint8Array(0), // simulates truncated/empty read: must not loop forever
      },
    ]);

    const writes: [string, number, number][] = [];
    const progress: LocalStreamProgress[] = [];
    const res = await streamLocalToOpfs(
      plan,
      {
        writeChunk: (rel, off, chunk) => {
          writes.push([rel, off, chunk.byteLength]);
        },
      },
      (p) => progress.push(p),
      4,
    );

    expect(res.filesWritten).toEqual(["m/model.safetensors", "m/config.json"]);
    expect(res.totalBytes).toBe(10);
    expect(writes).toEqual([
      ["m/model.safetensors", 0, 4],
      ["m/model.safetensors", 4, 4],
      ["m/model.safetensors", 8, 2],
      ["m/config.json", 0, 0],
    ]);
    expect(progress.every((p) => p.fraction >= 0 && p.fraction <= 1)).toBe(true);
  });

  it("handles directory read permission checks and one-shot reauth retry on NotAllowedError", async () => {
    const noQuery: PermissionedDirectoryHandle = { name: "legacy" };
    expect((await ensureDirectoryReadPermission(noQuery)).ok).toBe(true);

    const expiredNoRequest: PermissionedDirectoryHandle = {
      name: "weights",
      queryPermission: async () => "prompt",
    };
    const resNoReq = await ensureDirectoryReadPermission(expiredNoRequest, { allowRequest: false });
    expect(resNoReq.ok).toBe(false);
    expect(resNoReq.needsUserGesture).toBe(true);

    // One-shot reauth retry when reader throws NotAllowedError mid-session
    let reqCalls = 0;
    let readCalls = 0;
    const revokingHandle: PermissionedDirectoryHandle = {
      name: "llama",
      queryPermission: async () => (reqCalls === 0 && readCalls === 0 ? "granted" : "prompt"),
      requestPermission: async () => {
        reqCalls += 1;
        return "granted";
      },
    };
    const out = await readDirectoryWithReauth(revokingHandle, async () => {
      readCalls += 1;
      if (readCalls === 1) {
        const err = new Error("revoked");
        err.name = "NotAllowedError";
        throw err;
      }
      return "ok-after-reauth";
    });
    expect(out).toEqual({ ok: true, value: "ok-after-reauth" });
    expect(reqCalls).toBe(1);
    expect(readCalls).toBe(2);
  });
});
