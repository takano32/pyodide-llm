// Unified CLI argument parser and JSON report formatter for benchmark scripts (T1451):
// shared by tests/bench/{profile-convert,six-bench,ternary-bench,tile-bench}.ts.
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

export type BenchMetric = {
  readonly name: string;
  readonly value: number;
  readonly unit: string;
  readonly meta?: Record<string, string | number | boolean>;
};

export type BenchJsonReport = {
  readonly schemaVersion: 1;
  readonly benchmark: string;
  readonly timestamp: string;
  readonly host: {
    readonly platform: string;
    readonly arch: string;
    readonly cpuModel: string;
    readonly cpus: number;
    readonly node: string;
  };
  readonly options: Record<string, unknown>;
  readonly metrics: readonly BenchMetric[];
};

export type BenchCliOptions = {
  readonly rounds: number;
  readonly turns: number;
  readonly megabytes: number;
  readonly shapes: string | null;
  readonly json: boolean;
  readonly out: string | null;
  readonly help: boolean;
  readonly positional: readonly string[];
  readonly extraFlags: Readonly<Record<string, string | boolean>>;
};

export type BenchCliDefaults = {
  readonly rounds?: number;
  readonly turns?: number;
  readonly megabytes?: number;
  readonly shapes?: string | null;
};

const VALUE_FLAGS = new Set(["--rounds", "--turns", "--megabytes", "--shapes", "--out", "--forms"]);

export function parseBenchCliArgs(argv: readonly string[], defaults: BenchCliDefaults = {}): BenchCliOptions {
  let rounds = defaults.rounds ?? 2;
  let turns = defaults.turns ?? 5;
  let megabytes = defaults.megabytes ?? 256;
  let shapes: string | null = defaults.shapes ?? null;
  let json = false;
  let out: string | null = null;
  let help = false;
  const positional: string[] = [];
  const extraFlags: Record<string, string | boolean> = {};

  const parsePositiveNumber = (flag: string, raw: string | undefined, allowZero = false): number => {
    const num = Number(raw);
    if (!Number.isFinite(num) || (allowZero ? num < 0 : num <= 0)) {
      throw new Error(`${flag} requires a ${allowZero ? "non-negative" : "positive"} number (got: ${String(raw)})`);
    }
    return num;
  };

  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === "--json") {
      json = true;
    } else if (arg === "--help" || arg === "-h") {
      help = true;
    } else if (arg === "--rounds") {
      rounds = parsePositiveNumber("--rounds", argv[++i]);
    } else if (arg === "--turns") {
      turns = parsePositiveNumber("--turns", argv[++i]);
    } else if (arg === "--megabytes") {
      megabytes = parsePositiveNumber("--megabytes", argv[++i], true);
    } else if (arg === "--shapes") {
      shapes = argv[++i] ?? null;
    } else if (arg === "--out") {
      out = argv[++i] ?? null;
    } else if (arg.startsWith("--")) {
      if (VALUE_FLAGS.has(arg) && i + 1 < argv.length && !argv[i + 1].startsWith("--")) {
        extraFlags[arg.slice(2)] = argv[++i];
      } else {
        extraFlags[arg.slice(2)] = true;
      }
    } else {
      positional.push(arg);
    }
  }

  return { rounds, turns, megabytes, shapes, json, out, help, positional, extraFlags };
}

export function buildBenchJsonReport(
  benchmark: string,
  options: Record<string, unknown>,
  metrics: readonly BenchMetric[],
): BenchJsonReport {
  const cpuList = os.cpus();
  return {
    schemaVersion: 1,
    benchmark,
    timestamp: new Date().toISOString(),
    host: {
      platform: os.platform(),
      arch: os.arch(),
      cpuModel: cpuList[0]?.model ?? "unknown",
      cpus: cpuList.length,
      node: process.version,
    },
    options,
    metrics,
  };
}

export function emitBenchJson(report: BenchJsonReport, cli: Pick<BenchCliOptions, "json" | "out">): void {
  const serialized = `${JSON.stringify(report, null, 2)}\n`;
  if (cli.out) {
    fs.mkdirSync(path.dirname(path.resolve(cli.out)), { recursive: true });
    fs.writeFileSync(cli.out, serialized, "utf8");
  }
  if (cli.json) {
    process.stdout.write(serialized);
  }
}
