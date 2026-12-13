// T2614: Audit & resilience tests for scripts/export_catalog.ts — CLI argument
// validation, error handling, deterministic/idempotent output, and valid JSON export.

import { spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import {
  buildCatalogDocument,
  CATALOG_PATH,
  exportCatalog,
  parseCliArgs,
  stripUndefined,
} from "../../scripts/export_catalog.ts";

const ROOT = process.cwd();
const SCRIPT_PATH = path.resolve(ROOT, "scripts/export_catalog.ts");

const tempDirs: string[] = [];

function makeTempDir(): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "pyodide-llm-t2614-"));
  tempDirs.push(dir);
  return dir;
}

function runCli(args: readonly string[]) {
  return spawnSync(process.execPath, [SCRIPT_PATH, ...args], {
    cwd: ROOT,
    encoding: "utf8",
  });
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

afterEach(() => {
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop();
    if (dir && fs.existsSync(dir)) {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  }
});

describe("T2614: scripts/export_catalog.ts audit", () => {
  it("supports --help and -h without writing files", () => {
    for (const flag of ["--help", "-h"]) {
      const res = runCli([flag]);
      expect(res.status).toBe(0);
      expect(res.stderr).toBe("");
      expect(res.stdout).toContain("Usage: node scripts/export_catalog.ts");
      expect(res.stdout).toContain("--output");
      expect(res.stdout).toContain("--help");
    }
  });

  it("rejects unknown flags, positional args, and missing --output values cleanly", () => {
    const badInvocations: readonly (readonly string[])[] = [
      ["--unknown-flag"],
      ["unexpected-positional"],
      ["--output"],
      ["-o"],
      ["--output="],
      ["--output", "--help"],
    ];

    for (const args of badInvocations) {
      const res = runCli(args);
      expect(res.status).toBe(1);
      expect(res.stdout).toBe("");
      expect(res.stderr).toContain("export_catalog: error:");
      expect(res.stderr).not.toContain("    at ");
    }
  });

  it("parses valid CLI arguments with parseCliArgs()", () => {
    expect(parseCliArgs([])).toEqual({ help: false, outputPath: CATALOG_PATH });
    expect(parseCliArgs(["--help"])).toEqual({ help: true, outputPath: CATALOG_PATH });
    const custom = path.join(makeTempDir(), "custom.json");
    expect(parseCliArgs(["-o", custom])).toEqual({ help: false, outputPath: path.resolve(custom) });
    expect(parseCliArgs([`--output=${custom}`])).toEqual({
      help: false,
      outputPath: path.resolve(custom),
    });
  });

  it("exports valid, UTF-8, byte-identical deterministic JSON across repeated CLI runs", () => {
    const dir = makeTempDir();
    const outPath = path.join(dir, "nested", "models.json");

    const first = runCli(["--output", outPath]);
    expect(first.status).toBe(0);
    expect(first.stderr).toBe("");
    expect(first.stdout).toContain("export_catalog: wrote ");
    const firstBytes = fs.readFileSync(outPath);

    const second = runCli([`--output=${outPath}`]);
    expect(second.status).toBe(0);
    expect(second.stderr).toBe("");
    const secondBytes = fs.readFileSync(outPath);

    expect(firstBytes.equals(secondBytes)).toBe(true);

    const text = firstBytes.toString("utf8");
    expect(text.endsWith("\n")).toBe(true);
    const parsed: unknown = JSON.parse(text);
    expect(isRecord(parsed)).toBe(true);
    if (!isRecord(parsed)) return;

    expect(parsed.$schema).toBe("./schema.json");
    expect(parsed.version).toBe(1);
    expect(typeof parsed.defaultModel).toBe("string");
    expect(isRecord(parsed.groups)).toBe(true);
    expect(isRecord(parsed.formerIds)).toBe(true);
    expect(isRecord(parsed.licenses)).toBe(true);
    expect(isRecord(parsed.notices)).toBe(true);
    expect(isRecord(parsed.licenseTexts)).toBe(true);
    expect(Array.isArray(parsed.models)).toBe(true);
    if (!Array.isArray(parsed.models)) return;
    expect(parsed.models.length).toBeGreaterThan(0);

    // Exported JSON matches current checked-in catalog/models.json structurally
    const checkedIn: unknown = JSON.parse(fs.readFileSync(CATALOG_PATH, "utf8"));
    expect(parsed).toEqual(checkedIn);
  });

  it("exports deterministic summaries via exportCatalog() and strips undefined keys recursively", () => {
    expect(
      stripUndefined({
        keep: 1,
        drop: undefined,
        nested: { a: "x", b: undefined },
        list: [{ c: true, d: undefined }],
      }),
    ).toEqual({
      keep: 1,
      nested: { a: "x" },
      list: [{ c: true }],
    });

    const dir = makeTempDir();
    const outPath = path.join(dir, "api-models.json");
    const s1 = exportCatalog(outPath);
    const s2 = exportCatalog(outPath);

    expect(s1).toEqual(s2);
    expect(s1.targetPath).toBe(outPath);
    expect(s1.bytes).toBeGreaterThan(0);
    expect(s1.totalModels).toBe(buildCatalogDocument().models.length);
    expect(s1.hfModels).toBeGreaterThan(0);
    expect(s1.licenses).toBeGreaterThan(0);
    expect(s1.groups).toBeGreaterThan(0);
  });

  it("fails cleanly when output path is an existing directory, empty, or has a file as parent", () => {
    const dir = makeTempDir();
    const blockingFile = path.join(dir, "blocker");
    fs.writeFileSync(blockingFile, "not a directory", "utf8");

    expect(() => exportCatalog("")).toThrow("Output path must not be empty");
    expect(() => exportCatalog("   ")).toThrow("Output path must not be empty");
    expect(() => exportCatalog(dir)).toThrow("Output path is a directory");

    const dirRes = runCli(["--output", dir]);
    expect(dirRes.status).toBe(1);
    expect(dirRes.stdout).toBe("");
    expect(dirRes.stderr).toContain("export_catalog: error: Output path is a directory");
    expect(dirRes.stderr).not.toContain("    at ");

    const fileParentRes = runCli(["--output", path.join(blockingFile, "models.json")]);
    expect(fileParentRes.status).toBe(1);
    expect(fileParentRes.stdout).toBe("");
    expect(fileParentRes.stderr).toContain("export_catalog: error:");
    expect(fileParentRes.stderr).not.toContain("    at ");
  });
});
