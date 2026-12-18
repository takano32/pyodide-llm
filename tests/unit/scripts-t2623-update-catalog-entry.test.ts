// T2623 / T3136.1.1: CLI audit tests for Python SSOT scripts/update_catalog_entry.py.
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterEach, describe, expect, it } from "vitest";

const SCRIPT_PATH = path.resolve(process.cwd(), "scripts/update_catalog_entry.py");
const USAGE =
  "Usage: python3 scripts/update_catalog_entry.py --id <model-id> [--revision main] [--catalog <path>] [--dry-run] [--rebuild-split]";

const createdTempDirs: string[] = [];

afterEach(() => {
  while (createdTempDirs.length > 0) {
    const dir = createdTempDirs.pop();
    if (dir) {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  }
});

describe("T2623: scripts/update_catalog_entry.py CLI audit", () => {
  it("exits deterministically from the CLI subprocess on --help, -h, bad flags, and missing catalog", () => {
    for (const flag of ["--help", "-h"]) {
      const helpRun = spawnSync("python3", [SCRIPT_PATH, flag], { encoding: "utf8" });
      expect(helpRun.status).toBe(0);
      expect(helpRun.stdout.trim()).toBe(USAGE);
      expect(helpRun.stderr).toBe("");
    }

    const badFlagRun = spawnSync("python3", [SCRIPT_PATH, "--unknown"], { encoding: "utf8" });
    expect(badFlagRun.status).toBe(2);
    expect(badFlagRun.stderr).toContain("Unknown option '--unknown'");
    expect(badFlagRun.stderr).toContain(USAGE);

    const missingIdRun = spawnSync("python3", [SCRIPT_PATH, "--dry-run"], { encoding: "utf8" });
    expect(missingIdRun.status).toBe(2);
    expect(missingIdRun.stderr).toContain("Missing required option '--id");

    const dir = fs.mkdtempSync(path.join(os.tmpdir(), "t2623-missing-cat-"));
    createdTempDirs.push(dir);
    const missingCatalog = path.join(dir, "nope.json");
    const missingCatalogRun = spawnSync(
      "python3",
      [SCRIPT_PATH, "--id", "hf-demo", "--catalog", missingCatalog, "--dry-run"],
      { encoding: "utf8" },
    );
    expect(missingCatalogRun.status).toBe(1);
    expect(missingCatalogRun.stderr).toContain("Catalog file not found");
    expect(missingCatalogRun.stderr).not.toContain("Traceback");
  });
});
