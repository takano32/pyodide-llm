import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { buildBenchJsonReport, emitBenchJson, parseBenchCliArgs } from "../bench/cli-common.ts";

const ROOT = path.resolve(import.meta.dirname, "../..");

describe("T1451 benchmark CLI common args and JSON report", () => {
  it("parses unified flags, defaults, positional args, and rejects invalid numbers", () => {
    const parsed = parseBenchCliArgs(
      ["model-dir", "int8", "--rounds", "4", "--turns", "9", "--megabytes", "0", "--json", "--out", "/tmp/out.json", "--numpy"],
      { rounds: 2, turns: 5, megabytes: 512 },
    );
    expect(parsed.positional).toEqual(["model-dir", "int8"]);
    expect(parsed.rounds).toBe(4);
    expect(parsed.turns).toBe(9);
    expect(parsed.megabytes).toBe(0);
    expect(parsed.json).toBe(true);
    expect(parsed.out).toBe("/tmp/out.json");
    expect(parsed.extraFlags.numpy).toBe(true);

    expect(() => parseBenchCliArgs(["--rounds", "0"])).toThrow(/positive number/);
    expect(() => parseBenchCliArgs(["--megabytes", "-1"])).toThrow(/non-negative number/);
  });

  it("builds schemaVersion=1 JSON report and writes --out file", () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "bench-cli-test-"));
    const outPath = path.join(tmpDir, "nested", "report.json");
    try {
      const report = buildBenchJsonReport(
        "tile-bench",
        { rounds: 2, turns: 5 },
        [{ name: "2048x2048_t4", value: 18.4, unit: "GMAC/s" }],
      );
      expect(report.schemaVersion).toBe(1);
      expect(report.benchmark).toBe("tile-bench");
      expect(report.metrics).toHaveLength(1);

      emitBenchJson(report, { json: false, out: outPath });
      const written = JSON.parse(fs.readFileSync(outPath, "utf8")) as { schemaVersion: number; benchmark: string };
      expect(written.schemaVersion).toBe(1);
      expect(written.benchmark).toBe("tile-bench");
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it("all 4 benchmark scripts wire cli-common.ts for unified args and JSON output", () => {
    for (const file of ["profile-convert.ts", "six-bench.ts", "ternary-bench.ts", "tile-bench.ts"]) {
      const text = fs.readFileSync(path.join(ROOT, "tests/bench", file), "utf8");
      expect(text).toContain("./cli-common.ts");
      expect(text).toContain("parseBenchCliArgs");
      expect(text).toContain("emitBenchJson");
    }
  });
});
