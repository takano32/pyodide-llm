import { spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import {
  applyCatalogEntryUpdate,
  CATALOG_PATH,
  type CatalogDocument,
  type CatalogModelEntry,
  CliArgumentError,
  fetchHubModelInfo,
  parseCliArgs,
  USAGE,
  updateCatalogEntry,
} from "../../scripts/update_catalog_entry.ts";

const VALID_SHA_A = "0123456789abcdef0123456789abcdef01234567";
const VALID_SHA_B = "fedcba9876543210fedcba9876543210fedcba98";
const SCRIPT_PATH = path.resolve(process.cwd(), "scripts/update_catalog_entry.ts");

const createdTempDirs: string[] = [];

function createTempCatalog(doc: CatalogDocument): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "t2623-update-catalog-"));
  createdTempDirs.push(dir);
  const filePath = path.join(dir, "models.json");
  fs.writeFileSync(filePath, `${JSON.stringify(doc, null, 2)}\n`, "utf8");
  return filePath;
}

function makeMockFetch(
  handler: (url: string, init?: RequestInit) => Response | Promise<Response>,
): typeof fetch {
  const fn: typeof fetch = (input, init) => {
    const url = typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
    return Promise.resolve(handler(url, init));
  };
  return fn;
}

afterEach(() => {
  while (createdTempDirs.length > 0) {
    const dir = createdTempDirs.pop();
    if (dir) {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  }
});

describe("T2623: scripts/update_catalog_entry.ts audit", () => {
  describe("CLI argument validation", () => {
    it("parses valid CLI options with defaults and = syntax", () => {
      expect(parseCliArgs(["--id", "hf-tinyllama-1.1b-chat"])).toEqual({
        help: false,
        id: "hf-tinyllama-1.1b-chat",
        revision: "main",
        dryRun: false,
        catalogPath: CATALOG_PATH,
      });

      expect(
        parseCliArgs([
          "--id=hf-demo",
          "--revision=v1.2",
          "--catalog=/tmp/custom.json",
          "--dry-run",
        ]),
      ).toEqual({
        help: false,
        id: "hf-demo",
        revision: "v1.2",
        dryRun: true,
        catalogPath: "/tmp/custom.json",
      });

      expect(parseCliArgs(["--help"])).toEqual({ help: true });
      expect(parseCliArgs(["-h"])).toEqual({ help: true });
    });

    it("rejects missing required --id, missing flag values, unknown flags, and positional args", () => {
      expect(() => parseCliArgs([])).toThrow(CliArgumentError);
      expect(() => parseCliArgs(["--dry-run"])).toThrow(/Missing required option '--id/);
      expect(() => parseCliArgs(["--id"])).toThrow(/requires a non-empty value/);
      expect(() => parseCliArgs(["--id", "--dry-run"])).toThrow(/requires a non-empty value/);
      expect(() => parseCliArgs(["--id="])).toThrow(/requires a non-empty value/);
      expect(() => parseCliArgs(["--id", "hf-demo", "--revision"])).toThrow(/requires a non-empty value/);
      expect(() => parseCliArgs(["--id", "hf-demo", "--revision", "--dry-run"])).toThrow(
        /requires a non-empty value/,
      );
      expect(() => parseCliArgs(["--id", "hf-demo", "--catalog"])).toThrow(/requires a non-empty value/);
      expect(() => parseCliArgs(["--id", "hf-demo", "--unknown-flag"])).toThrow(/Unknown option/);
      expect(() => parseCliArgs(["--id", "hf-demo", "extra-positional"])).toThrow(
        /Unexpected positional argument/,
      );
    });

    it("exits deterministically from the CLI subprocess on --help, bad flags, and missing catalog", () => {
      const helpRun = spawnSync(process.execPath, [SCRIPT_PATH, "--help"], { encoding: "utf8" });
      expect(helpRun.status).toBe(0);
      expect(helpRun.stdout.trim()).toBe(USAGE);
      expect(helpRun.stderr).toBe("");

      const badFlagRun = spawnSync(process.execPath, [SCRIPT_PATH, "--unknown"], { encoding: "utf8" });
      expect(badFlagRun.status).toBe(2);
      expect(badFlagRun.stderr).toContain("Unknown option '--unknown'");
      expect(badFlagRun.stderr).toContain(USAGE);

      const missingIdRun = spawnSync(process.execPath, [SCRIPT_PATH, "--dry-run"], { encoding: "utf8" });
      expect(missingIdRun.status).toBe(2);
      expect(missingIdRun.stderr).toContain("Missing required option '--id");

      const dir = fs.mkdtempSync(path.join(os.tmpdir(), "t2623-missing-cat-"));
      createdTempDirs.push(dir);
      const missingCatalog = path.join(dir, "nope.json");
      const missingCatalogRun = spawnSync(
        process.execPath,
        [SCRIPT_PATH, "--id", "hf-demo", "--catalog", missingCatalog, "--dry-run"],
        { encoding: "utf8" },
      );
      expect(missingCatalogRun.status).toBe(1);
      expect(missingCatalogRun.stderr).toContain("Catalog file not found");
    });
  });

  describe("fetchHubModelInfo and applyCatalogEntryUpdate error handling", () => {
    it("rejects empty repo/revision, HTTP errors, non-object JSON, and invalid SHAs", async () => {
      const unusedFetch = makeMockFetch(() => new Response("{}", { status: 200 }));
      await expect(fetchHubModelInfo("   ", "main", unusedFetch)).rejects.toThrow(/non-empty/);
      await expect(fetchHubModelInfo("org/repo", "   ", unusedFetch)).rejects.toThrow(/non-empty/);

      const http404 = makeMockFetch(() => new Response("not found", { status: 404 }));
      await expect(fetchHubModelInfo("org/repo", "main", http404)).rejects.toThrow(/HTTP 404/);

      const nonObject = makeMockFetch(
        () => new Response(JSON.stringify(["not-an-object"]), { status: 200 }),
      );
      await expect(fetchHubModelInfo("org/repo", "main", nonObject)).rejects.toThrow(
        /non-object JSON payload/,
      );

      const badSha = makeMockFetch(
        () => new Response(JSON.stringify({ sha: "short-sha", siblings: [] }), { status: 200 }),
      );
      await expect(fetchHubModelInfo("org/repo", "main", badSha)).rejects.toThrow(/invalid commit sha/);
    });

    it("encodes revision, sends User-Agent, and filters malformed siblings", async () => {
      let seenUrl = "";
      let seenUa = "";
      const okFetch = makeMockFetch((url, init) => {
        seenUrl = url;
        const headers = new Headers(init?.headers);
        seenUa = headers.get("user-agent") ?? "";
        return new Response(
          JSON.stringify({
            sha: VALID_SHA_A,
            siblings: [
              { rfilename: "model.gguf", lfs: { size: 5000 } },
              { rfilename: "config.json", size: 120 },
              { rfilename: 42 },
              null,
            ],
          }),
          { status: 200 },
        );
      });

      const info = await fetchHubModelInfo("org/repo", "refs/pr/1", okFetch);
      expect(seenUrl).toBe("https://huggingface.co/api/models/org/repo/revision/refs%2Fpr%2F1?blobs=true");
      expect(seenUa).toContain("Google-Agent");
      expect(info.sha).toBe(VALID_SHA_A);
      expect(info.siblings).toEqual([
        { rfilename: "model.gguf", lfs: { size: 5000 } },
        { rfilename: "config.json", size: 120 },
      ]);
    });

    it("recalculates multi-file bytes (preferring LFS size), preserves fallback download, and never mutates input", () => {
      const entry: CatalogModelEntry = {
        id: "hf-multi",
        download: 999,
        hf: {
          repo: "org/multi",
          revision: VALID_SHA_A,
          weights: ["part-01.safetensors", "part-02.safetensors"],
          config: "config.json",
          tokenizer: "tokenizer.json",
        },
      };
      const snapshot = structuredClone(entry);

      const { updated, matchedFiles, nextDownload } = applyCatalogEntryUpdate(entry, {
        sha: VALID_SHA_B,
        siblings: [
          { rfilename: "part-01.safetensors", size: 10, lfs: { size: 1000 } },
          { rfilename: "part-02.safetensors", lfs: { size: 2000 } },
          { rfilename: "config.json", size: 300 },
          { rfilename: "tokenizer.json", size: -50 }, // invalid negative size ignored
        ],
      });

      expect(entry).toEqual(snapshot);
      expect(updated.hf?.revision).toBe(VALID_SHA_B);
      expect(matchedFiles).toEqual(["part-01.safetensors", "part-02.safetensors", "config.json"]);
      expect(nextDownload).toBe(3300);
      expect(updated.download).toBe(3300);

      // When no files match, previous download byte count is preserved
      const fallback = applyCatalogEntryUpdate(entry, {
        sha: VALID_SHA_B,
        siblings: [{ rfilename: "README.md", size: 42 }],
      });
      expect(fallback.matchedFiles).toEqual([]);
      expect(fallback.nextDownload).toBe(999);
      expect(fallback.updated.download).toBe(999);

      // Missing hf.repo or invalid SHA throws
      expect(() => applyCatalogEntryUpdate({ id: "local-only" }, { sha: VALID_SHA_B, siblings: [] })).toThrow(
        /no hf\.repo/,
      );
      expect(() => applyCatalogEntryUpdate(entry, { sha: "not-a-sha", siblings: [] })).toThrow(
        /Invalid commit sha/,
      );
    });
  });

  describe("updateCatalogEntry determinism, idempotency, and file error handling", () => {
    it("rejects empty ID, missing catalog, invalid JSON, malformed schema, unknown model ID, and non-HF entry", async () => {
      const dummyFetch = makeMockFetch(() => new Response("{}", { status: 200 }));
      await expect(updateCatalogEntry("  ", { fetchImpl: dummyFetch })).rejects.toThrow(/non-empty/);

      const dir = fs.mkdtempSync(path.join(os.tmpdir(), "t2623-errors-"));
      createdTempDirs.push(dir);

      await expect(
        updateCatalogEntry("hf-demo", { catalogPath: path.join(dir, "missing.json"), fetchImpl: dummyFetch }),
      ).rejects.toThrow(/Catalog file not found/);

      const badJsonPath = path.join(dir, "bad.json");
      fs.writeFileSync(badJsonPath, "{ not valid json", "utf8");
      await expect(
        updateCatalogEntry("hf-demo", { catalogPath: badJsonPath, fetchImpl: dummyFetch }),
      ).rejects.toThrow(/Failed to parse catalog JSON/);

      const badSchemaPath = path.join(dir, "bad-schema.json");
      fs.writeFileSync(badSchemaPath, JSON.stringify({ version: 1 }), "utf8");
      await expect(
        updateCatalogEntry("hf-demo", { catalogPath: badSchemaPath, fetchImpl: dummyFetch }),
      ).rejects.toThrow(/Invalid catalog document schema/);

      const validPath = createTempCatalog({
        version: 1,
        models: [{ id: "local-model", download: 123 }],
      });
      await expect(
        updateCatalogEntry("does-not-exist", { catalogPath: validPath, fetchImpl: dummyFetch }),
      ).rejects.toThrow(/not found/);
      await expect(
        updateCatalogEntry("local-model", { catalogPath: validPath, fetchImpl: dummyFetch }),
      ).rejects.toThrow(/has no hf\.repo/);
    });

    it("supports non-mutating dry-run and deterministic, idempotent writes on temporary catalog copies", async () => {
      const catalogPath = createTempCatalog({
        version: 1,
        models: [
          {
            id: "hf-demo-model",
            name: "Demo Model",
            download: 100,
            hf: {
              repo: "example/demo-gguf",
              revision: VALID_SHA_A,
              weights: "demo.Q8_0.gguf",
            },
          },
          {
            id: "hf-untouched",
            name: "Untouched Model",
            download: 200,
            hf: {
              repo: "example/other",
              revision: VALID_SHA_A,
              weights: "other.gguf",
            },
          },
        ],
      });

      const originalText = fs.readFileSync(catalogPath, "utf8");
      const mockFetch = makeMockFetch(() =>
        new Response(
          JSON.stringify({
            sha: VALID_SHA_B,
            siblings: [{ rfilename: "demo.Q8_0.gguf", lfs: { size: 424242 } }],
          }),
          { status: 200 },
        ),
      );

      // 1. Dry run leaves file untouched
      const dry = await updateCatalogEntry("hf-demo-model", {
        catalogPath,
        dryRun: true,
        fetchImpl: mockFetch,
      });
      expect(dry.result).toEqual({
        id: "hf-demo-model",
        repo: "example/demo-gguf",
        previousRevision: VALID_SHA_A,
        nextRevision: VALID_SHA_B,
        previousDownload: 100,
        nextDownload: 424242,
        matchedFiles: ["demo.Q8_0.gguf"],
        dryRun: true,
      });
      expect(fs.readFileSync(catalogPath, "utf8")).toBe(originalText);

      // 2. First write updates target entry and leaves unrelated model intact
      const firstWrite = await updateCatalogEntry("hf-demo-model", {
        catalogPath,
        dryRun: false,
        fetchImpl: mockFetch,
      });
      const textAfterFirst = fs.readFileSync(catalogPath, "utf8");
      expect(textAfterFirst.endsWith("\n")).toBe(true);
      expect(firstWrite.result.dryRun).toBe(false);
      expect(firstWrite.catalog.models[0]?.hf?.revision).toBe(VALID_SHA_B);
      expect(firstWrite.catalog.models[0]?.download).toBe(424242);
      expect(firstWrite.catalog.models[1]?.hf?.revision).toBe(VALID_SHA_A);
      expect(firstWrite.catalog.models[1]?.download).toBe(200);

      // 3. Second write with identical HF response is strictly idempotent (byte-for-byte identical)
      const secondWrite = await updateCatalogEntry("hf-demo-model", {
        catalogPath,
        dryRun: false,
        fetchImpl: mockFetch,
      });
      const textAfterSecond = fs.readFileSync(catalogPath, "utf8");
      expect(textAfterSecond).toBe(textAfterFirst);
      expect(secondWrite.result.previousRevision).toBe(VALID_SHA_B);
      expect(secondWrite.result.nextRevision).toBe(VALID_SHA_B);
      expect(secondWrite.result.previousDownload).toBe(424242);
      expect(secondWrite.result.nextDownload).toBe(424242);
      expect(secondWrite.catalog).toEqual(firstWrite.catalog);
    });
  });
});
