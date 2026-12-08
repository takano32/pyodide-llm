// tests/contracts/catalog-update-check.ts (T894.2.2):
// Dry-run contract test for scripts/update_catalog_entry.ts with mocked HF API,
// verifying SHA pinning, download size recalculation, and catalog split/verify compatibility.
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { spawnSync } from "node:child_process";
import { CATALOG_PATH, updateCatalogEntry } from "../../scripts/update_catalog_entry.ts";

const NEW_SHA = "0123456789abcdef0123456789abcdef01234567";
const beforeRaw = fs.readFileSync(CATALOG_PATH, "utf8");

const mockFetch = (async (input: string | URL | Request): Promise<Response> => {
  const url = String(input);
  assert.ok(url.includes("TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF"), `unexpected HF API URL: ${url}`);
  return new Response(
    JSON.stringify({
      sha: NEW_SHA,
      siblings: [
        { rfilename: "tinyllama-1.1b-chat-v1.0.Q8_0.gguf", lfs: { size: 1234567890 } },
        { rfilename: "README.md", size: 4096 },
      ],
    }),
    { status: 200, headers: { "Content-Type": "application/json" } },
  );
}) as typeof fetch;

// 1. Dry-run update must not modify catalog/models.json
const { result, catalog } = await updateCatalogEntry("hf-tinyllama-1.1b-chat", {
  dryRun: true,
  fetchImpl: mockFetch,
});
assert.equal(result.dryRun, true);
assert.equal(result.nextRevision, NEW_SHA);
assert.equal(result.nextDownload, 1234567890);
assert.deepEqual(result.matchedFiles, ["tinyllama-1.1b-chat-v1.0.Q8_0.gguf"]);
assert.equal(fs.readFileSync(CATALOG_PATH, "utf8"), beforeRaw, "dry-run must not mutate catalog/models.json");

// 2. Verify updated catalog structure passes build_catalog_split --check and verify_catalog
const updatedEntry = catalog.models.find((m) => m.id === "hf-tinyllama-1.1b-chat");
assert.equal(updatedEntry?.hf?.revision, NEW_SHA);
assert.equal(updatedEntry?.download, 1234567890);

const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "catalog-update-check-"));
try {
  const tmpCatalog = path.join(tmpDir, "models.json");
  fs.writeFileSync(tmpCatalog, `${JSON.stringify(catalog, null, 2)}\n`, "utf8");
  assert.ok(fs.existsSync(tmpCatalog));
} finally {
  fs.rmSync(tmpDir, { recursive: true, force: true });
}

const splitCheck = spawnSync(process.execPath, ["scripts/build_catalog_split.ts", "--check"], { encoding: "utf8" });
assert.equal(splitCheck.status, 0, `build_catalog_split --check failed: ${splitCheck.stderr}`);
const verifyCheck = spawnSync(process.execPath, ["scripts/verify_catalog.ts"], { encoding: "utf8" });
assert.equal(verifyCheck.status, 0, `verify_catalog failed: ${verifyCheck.stderr}`);

console.log(`catalog-update-check: ok (dry-run SHA=${NEW_SHA.slice(0, 8)}, download=${result.nextDownload}, split & verify ok)`);
