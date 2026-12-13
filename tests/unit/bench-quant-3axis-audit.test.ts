import { readdirSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import type { GpuPacking } from "../../src/runtime/contracts/gpu/protocol.ts";
import { PACKINGS } from "../../src/runtime/gpu/packings.ts";

const ROOT = resolve(import.meta.dirname, "../..");
const PACKINGS_SCHEMA_PATH = resolve(ROOT, "schema/packings.json");
const CATALOG_PATH = resolve(ROOT, "catalog/models.json");
const QUANT_DOC_PATH = resolve(ROOT, "docs/quantization.md");
const PERF_DOC_PATH = resolve(ROOT, "docs/performance.md");
const BENCH_NOTES_DIR = resolve(ROOT, "docs/notes/benchmarks");

interface PackingSchemaEntry {
  name: string;
  category: string;
  block_size: number;
  data_bytes_per_block: number;
  scale_bytes: number;
  bytes_per_block: number;
  bits_per_weight: number;
  gpu: {
    as: string;
    alone: boolean;
    dot: boolean;
  };
}

interface PackingsSchemaFile {
  version: number;
  constants: {
    superblock_weights: number;
    codebook_bytes: number;
    block_tables_bytes: number;
  };
  packings: PackingSchemaEntry[];
}

interface CatalogModelEntry {
  id: string;
  name: string;
  note?: string;
  weights?: string;
}

interface CatalogFile {
  models: CatalogModelEntry[];
}

interface BenchmarkArchiveJson {
  schemaVersion: number;
  exportedAt: string;
  deviceKey: string;
  environment: Record<string, unknown>;
  results: Record<string, unknown>;
}

const SEVEN_FORMATS = ["f16", "int8", "int6", "Q6_K", "Q4_K", "ternary", "binary"] as const;
const SIX_RUNTIME_PACKINGS: readonly GpuPacking[] = ["int8", "int6", "Q6_K", "Q4_K", "ternary", "binary"];

function loadPackingsMap(): Map<string, PackingSchemaEntry> {
  const parsed: PackingsSchemaFile = JSON.parse(readFileSync(PACKINGS_SCHEMA_PATH, "utf8"));
  const map = new Map<string, PackingSchemaEntry>();
  for (const entry of parsed.packings) {
    map.set(entry.name, entry);
  }
  return map;
}

function effectiveBitsPerWeight(format: (typeof SEVEN_FORMATS)[number], map: Map<string, PackingSchemaEntry>): number {
  if (format === "f16") return 16.0;
  const entry = map.get(format);
  if (!entry) throw new Error(`Missing packing entry in schema/packings.json: ${format}`);
  return entry.bits_per_weight;
}

function estimateWeightBytes(paramsCount: number, bitsPerWeight: number): number {
  return (paramsCount * bitsPerWeight) / 8;
}

describe("Quantization 7-format 3-axis (speed/memory/quality) 1.5B-3B audit (T2396)", () => {
  it("verifies strict bit-width & memory monotonicity across all 7 formats (f16 -> binary)", () => {
    const schemaMap = loadPackingsMap();

    const expectedBits: Record<(typeof SEVEN_FORMATS)[number], number> = {
      f16: 16.0,
      int8: 9.0,
      int6: 7.0,
      Q6_K: 6.5625,
      Q4_K: 4.5,
      ternary: 2.125,
      binary: 1.125,
    };

    const orderedBits = SEVEN_FORMATS.map((fmt) => {
      const bits = effectiveBitsPerWeight(fmt, schemaMap);
      expect(bits).toBeCloseTo(expectedBits[fmt], 6);
      return bits;
    });

    // Strictly monotonically decreasing bits/weight from f16 down to binary.
    for (let i = 1; i < orderedBits.length; i += 1) {
      expect(orderedBits[i]).toBeLessThan(orderedBits[i - 1]);
    }

    // Verify schema/packings.json arithmetic matches runtime PACKINGS table 1:1.
    for (const name of SIX_RUNTIME_PACKINGS) {
      const schemaEntry = schemaMap.get(name);
      expect(schemaEntry).toBeDefined();
      if (!schemaEntry) continue;

      const runtimeEntry = PACKINGS[name];
      const computedBlockBytes =
        runtimeEntry.stored(schemaEntry.block_size) +
        runtimeEntry.scales(schemaEntry.block_size) * runtimeEntry.scale;
      expect(computedBlockBytes).toBe(schemaEntry.bytes_per_block);
      expect((schemaEntry.bytes_per_block * 8) / schemaEntry.block_size).toBeCloseTo(schemaEntry.bits_per_weight, 6);
      expect(runtimeEntry.on).toBe(schemaEntry.gpu.as);
      expect(runtimeEntry.dot).toBe(schemaEntry.gpu.dot);
    }
  });

  it("validates 1.5B-3B weight footprint budgets and bandwidth-bound decode speed ordering", () => {
    const schemaMap = loadPackingsMap();
    const WASM32_HEAP_LIMIT = 4 * 1024 ** 3; // 4 GiB 32-bit WASM ceiling
    const MOBILE_SAFE_WEIGHT_BUDGET = 1.8 * 1024 ** 3; // Safe 1.5B-3B mobile weight envelope

    const sizes15B = SEVEN_FORMATS.map((fmt) => estimateWeightBytes(1.5e9, effectiveBitsPerWeight(fmt, schemaMap)));
    const sizes3B = SEVEN_FORMATS.map((fmt) => estimateWeightBytes(3.0e9, effectiveBitsPerWeight(fmt, schemaMap)));

    // Monotonic memory reduction across all 7 formats at both 1.5B and 3B.
    for (let i = 1; i < SEVEN_FORMATS.length; i += 1) {
      expect(sizes15B[i]).toBeLessThan(sizes15B[i - 1]);
      expect(sizes3B[i]).toBeLessThan(sizes3B[i - 1]);
      // Exact 2x scaling from 1.5B to 3.0B for every format.
      expect(sizes3B[i] / sizes15B[i]).toBeCloseTo(2.0, 6);
    }

    // 3B f16 exceeds 4 GiB 32-bit WASM heap, while all 6 quantized formats stay below 4 GiB.
    expect(sizes3B[0]).toBeGreaterThan(WASM32_HEAP_LIMIT);
    for (let i = 1; i < SEVEN_FORMATS.length; i += 1) {
      expect(sizes3B[i]).toBeLessThan(WASM32_HEAP_LIMIT);
    }

    // At 3B, Q4_K / ternary / binary fit inside mobile-safe weight budget (<1.8 GiB).
    expect(estimateWeightBytes(3.0e9, effectiveBitsPerWeight("Q4_K", schemaMap))).toBeLessThan(
      MOBILE_SAFE_WEIGHT_BUDGET,
    );
    expect(estimateWeightBytes(3.0e9, effectiveBitsPerWeight("ternary", schemaMap))).toBeLessThan(
      MOBILE_SAFE_WEIGHT_BUDGET,
    );
    expect(estimateWeightBytes(3.0e9, effectiveBitsPerWeight("binary", schemaMap))).toBeLessThan(
      MOBILE_SAFE_WEIGHT_BUDGET,
    );

    // Under bandwidth-bound decode (tok/s ≈ BW / weight_bytes), theoretical throughput gain vs f16 is >= 1.77x for int8 and >= 3.55x for Q4_K.
    const gainInt8 = effectiveBitsPerWeight("f16", schemaMap) / effectiveBitsPerWeight("int8", schemaMap);
    const gainQ4K = effectiveBitsPerWeight("f16", schemaMap) / effectiveBitsPerWeight("Q4_K", schemaMap);
    const gainTernary = effectiveBitsPerWeight("f16", schemaMap) / effectiveBitsPerWeight("ternary", schemaMap);
    const gainBinary = effectiveBitsPerWeight("f16", schemaMap) / effectiveBitsPerWeight("binary", schemaMap);
    expect(gainInt8).toBeGreaterThan(1.75);
    expect(gainQ4K).toBeGreaterThan(3.5);
    expect(gainTernary).toBeGreaterThan(7.5);
    expect(gainBinary).toBeGreaterThan(14.0);
  });

  it("verifies catalog/models.json 1.5B-3B representation and benchmark JSON schema alignment", () => {
    const catalog: CatalogFile = JSON.parse(readFileSync(CATALOG_PATH, "utf8"));
    const byId = new Map<string, CatalogModelEntry>();
    for (const model of catalog.models) {
      byId.set(model.id, model);
    }

    // Representative 1.5B-3B models cover int8, Q4_K, ternary, and binary tiers with consistent notes.
    const qwen15 = byId.get("hf-qwen2.5-1.5b-instruct");
    const llama3b = byId.get("hf-llama-3.2-3b-instruct");
    const plamo2b = byId.get("hf-plamo-3-translate-2b");
    const ternary17 = byId.get("hf-ternary-bonsai-1.7b");
    const binary17 = byId.get("hf-bonsai-1.7b");

    expect(qwen15?.note).toContain("int8");
    expect(llama3b?.note).toContain("int8");
    expect(llama3b?.note).toContain("desktop only");
    expect(plamo2b?.note).toContain("4-bit");
    expect(ternary17?.weights).toBe("ternary");
    expect(binary17?.weights).toBe("binary");

    // Verify every benchmark archive JSON in docs/notes/benchmarks/ adheres to schemaVersion: 1.
    const jsonFiles = readdirSync(BENCH_NOTES_DIR).filter((f) => f.endsWith(".json"));
    expect(jsonFiles.length).toBeGreaterThanOrEqual(2);
    for (const file of jsonFiles) {
      const archive: BenchmarkArchiveJson = JSON.parse(readFileSync(resolve(BENCH_NOTES_DIR, file), "utf8"));
      expect(archive.schemaVersion).toBe(1);
      expect(typeof archive.exportedAt).toBe("string");
      expect(typeof archive.deviceKey).toBe("string");
      expect(archive.environment).toBeTypeOf("object");
      expect(archive.results).toBeTypeOf("object");
    }
  });

  it("verifies quantization selection & quality policy invariants in docs and runtime", () => {
    const quantDoc = readFileSync(QUANT_DOC_PATH, "utf8");
    const perfDoc = readFileSync(PERF_DOC_PATH, "utf8");

    // Quality & selection rules documented in docs/quantization.md and docs/performance.md.
    expect(quantDoc).toContain("`int8`");
    expect(quantDoc).toContain("`int6`");
    expect(quantDoc).toContain("`Q6_K`");
    expect(quantDoc).toContain("`Q4_K`");
    expect(quantDoc).toContain("`ternary`");
    expect(quantDoc).toContain("`binary`");
    expect(quantDoc).toContain("memory64");
    expect(perfDoc).toContain("Decode is memory-bandwidth bound");
    expect(perfDoc).toContain("PTQ1_0");

    // Runtime GPU execution policy invariants:
    // - int6 widens to int8 on GPU upload; binary spreads to ternary on GPU upload.
    expect(PACKINGS.int6.up).toBe("widen");
    expect(PACKINGS.int6.on).toBe("int8");
    expect(PACKINGS.binary.up).toBe("spread");
    expect(PACKINGS.binary.on).toBe("ternary");
    // - Q4_K / Q6_K / ternary / binary require DP4A packed dot on GPU; int8 does not.
    expect(PACKINGS.int8.dot).toBe(false);
    expect(PACKINGS.Q4_K.dot).toBe(true);
    expect(PACKINGS.Q6_K.dot).toBe(true);
    expect(PACKINGS.ternary.dot).toBe(true);
    expect(PACKINGS.binary.dot).toBe(true);
  });
});
