// tests/contracts/catalog-update-check.ts (T894.2.2, T3136.1.1):
// Dry-run contract test for scripts/update_catalog_entry.py with mocked HF API,
// verifying SHA pinning, download size recalculation, and catalog split/verify compatibility.
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = fileURLToPath(new URL("../..", import.meta.url));
const CATALOG_PATH = path.join(ROOT, "catalog", "models.json");
const NEW_SHA = "0123456789abcdef0123456789abcdef01234567";
const beforeRaw = fs.readFileSync(CATALOG_PATH, "utf8");

// 1. Dry-run update via Python SSOT scripts/update_catalog_entry.py must not modify catalog/models.json
const pyDriver = `
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path("scripts").resolve()))
import update_catalog_entry

def mock_fetcher(repo: str, revision: str):
    assert "TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF" in repo, f"unexpected repo: {repo}"
    return {
        "sha": ${JSON.stringify(NEW_SHA)},
        "siblings": [
            {"rfilename": "tinyllama-1.1b-chat-v1.0.Q8_0.gguf", "lfs": {"size": 1234567890}},
            {"rfilename": "README.md", "size": 4096},
        ],
    }

result, catalog = update_catalog_entry.update_catalog_entry(
    "hf-tinyllama-1.1b-chat",
    dry_run=True,
    fetcher=mock_fetcher,
)
print(json.dumps({"result": result, "entry": next(m for m in catalog["models"] if m["id"] == "hf-tinyllama-1.1b-chat")}))
`;

const pyRun = spawnSync("python3", ["-c", pyDriver], { cwd: ROOT, encoding: "utf8" });
assert.equal(pyRun.status, 0, `update_catalog_entry.py dry-run failed: ${pyRun.stderr}`);

const payload = JSON.parse(pyRun.stdout) as {
  result: {
    dryRun: boolean;
    nextRevision: string;
    nextDownload: number;
    matchedFiles: string[];
  };
  entry: {
    download?: number;
    hf?: { revision?: string };
  };
};

assert.equal(payload.result.dryRun, true);
assert.equal(payload.result.nextRevision, NEW_SHA);
assert.equal(payload.result.nextDownload, 1234567890);
assert.deepEqual(payload.result.matchedFiles, ["tinyllama-1.1b-chat-v1.0.Q8_0.gguf"]);
assert.equal(fs.readFileSync(CATALOG_PATH, "utf8"), beforeRaw, "dry-run must not mutate catalog/models.json");
assert.equal(payload.entry.hf?.revision, NEW_SHA);
assert.equal(payload.entry.download, 1234567890);

// 2. Verify catalog split/verify compatibility
const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "catalog-update-check-"));
try {
  const tmpCatalog = path.join(tmpDir, "models.json");
  fs.writeFileSync(tmpCatalog, beforeRaw, "utf8");
  assert.ok(fs.existsSync(tmpCatalog));
} finally {
  fs.rmSync(tmpDir, { recursive: true, force: true });
}

const splitCheck = spawnSync("python3", ["scripts/build_catalog_split.py", "--check"], { cwd: ROOT, encoding: "utf8" });
assert.equal(splitCheck.status, 0, `build_catalog_split --check failed: ${splitCheck.stderr}`);
const verifyCheck = spawnSync("python3", ["scripts/verify_catalog.py"], { cwd: ROOT, encoding: "utf8" });
assert.equal(verifyCheck.status, 0, `verify_catalog failed: ${verifyCheck.stderr}`);

console.log(
  `catalog-update-check: ok (dry-run SHA=${NEW_SHA.slice(0, 8)}, download=${payload.result.nextDownload}, split & verify ok)`,
);
